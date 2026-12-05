"""Fixed-weight CPU CAM replay with current and historical normalization; no label files."""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
import zipfile
import numpy as np
from audit_server import sha256
from region_checks import require, scalar_labels
from check_pseudolabel_inputs import (ROOT, BASELINE, BRANCH, git_value, load_external_lock,
    index_files, equal_ids, checked_bytes, fresh_output, snapshot, write_json)
from cam_diagnostics import describe_cam, to_cpu_array, threshold_indices, combine_confidence
from cam_spatial import spatial_statistics
from frozen_cam_replay import normalizer_from_source, build_frozen_cam, compare_arrays, frozen_postprocess


def tensor_stats(value):
    return {"shape": list(value.shape), "min": float(value.min()), "max": float(value.max()),
            "mean": float(value.float().mean()), "positive_elements": int((value > 0).sum())}


def montage(cv2, out, sid, rgb, scribble, saved_high, saved_conf, recipe_arrays):
    image = rgb[:, :, ::-1].copy()
    def heat(value, seeds=False):
        colors = cv2.applyColorMap((np.clip(value,0,1)*255).astype(np.uint8),cv2.COLORMAP_JET)
        result = cv2.addWeighted(image,.45,colors,.55,0)
        if seeds:
            result[scribble==1],result[scribble==2]=(0,0,255),(0,255,0)
        return result
    def confidence(value):
        canvas=image.copy()
        for code,color in {0:(0,255,0),1:(0,0,255),255:(150,150,150)}.items():
            canvas[value==code]=color
        return cv2.addWeighted(image,.4,canvas,.6,0)
    seeds=image.copy();seeds[scribble==1],seeds[scribble==2]=(0,0,255),(0,255,0)
    current,legacy=recipe_arrays["current_normfix"],recipe_arrays["historical_raw_scale_probe"]
    panels=[image,seeds,heat(saved_high),heat(current["max"]),heat(legacy["max"]),
            confidence(saved_conf),confidence(current["confidence"]),confidence(legacy["confidence"]),
            heat(current["max"],True),heat(legacy["max"],True)]
    titles=["RGB","Original seeds","Saved CAM [0,1]","Current recipe CAM","Historical recipe probe",
            "Saved confidence","Current no-CRF diagnostic","Historical no-CRF diagnostic","Current CAM + seeds","Historical CAM + seeds"]
    canvas=np.full((588,1280,3),245,np.uint8)
    for i,(panel,title) in enumerate(zip(panels,titles)):
        row,col=divmod(i,5);y,x=row*294,col*256
        cv2.putText(canvas,title,(x+4,y+24),cv2.FONT_HERSHEY_SIMPLEX,.38,(0,0,0),1)
        canvas[y+38:y+294,x:x+256]=cv2.resize(panel,(256,256),interpolation=cv2.INTER_NEAREST)
    ok,encoded=cv2.imencode(".png",canvas);require(ok,"Cannot encode diagnostic montage")
    path=out/"visuals"/(sid+".png")
    with path.open("xb") as stream:stream.write(encoded.tobytes())
    return {"id":sid,"path":"visuals/"+sid+".png","sha256":sha256(path),"native_hw":list(scribble.shape),
            "display_cam_range":[0,1],"standalone_supervision":False}


def replay():
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    os.environ["PYTHONDONTWRITEBYTECODE"]="1"
    require(Path(git_value(ROOT,"rev-parse","--show-toplevel")).resolve()==ROOT,"Unexpected Git root")
    require(git_value(ROOT,"branch","--show-current")==BRANCH,"Unexpected branch")
    require(not git_value(ROOT,"status","--porcelain=v1","--untracked-files=all"),"Commit source before replay")
    config_path=ROOT/"config/namlab/cam_replay.json"
    cfg=json.loads(config_path.read_text(encoding="utf-8"))
    require(cfg["diagnostic_only"] and not cfg["training_allowed"] and not cfg["source_cam_overwrite_allowed"],
            "Unexpected replay permissions")
    require([r["name"] for r in cfg["recipes"]]==["current_normfix","historical_raw_scale_probe"],"Unexpected recipes")
    inputs=json.loads((ROOT/"config/namlab/input_candidates.json").read_text(encoding="utf-8"))
    original=Path(inputs["baseline_directory"])
    require(ROOT.parent.resolve()==original.parent.resolve() and ROOT.resolve()!=original.resolve(),"Expected sibling checkout")
    expected=dict(inputs["baseline_source_sha256"],**cfg["source_hashes"])
    before=snapshot(original,expected)
    for rel,digest in expected.items():
        require(before["source_sha256"][rel]==digest and sha256(ROOT/rel)==digest,"Frozen source changed: "+rel)
    source_recipes={}
    for recipe in cfg["recipes"]:
        raw=subprocess.check_output(["git","--no-optional-locks","-C",str(ROOT),"show",recipe["commit"]+":"+recipe["path"]])
        require(hashlib.sha256(raw).hexdigest()==recipe["sha256"],"Recipe source hash mismatch")
        source_recipes[recipe["name"]]=raw.decode("utf-8-sig")
    source_records,_=checked_bytes(ROOT/cfg["sample_records"],cfg["sample_records_sha256"])
    locked=json.loads(source_records)
    require([r["id"] for r in locked]==cfg["sample_ids"],"Paired sample IDs changed")
    lock=load_external_lock(inputs["peer_input_source"])
    name="cam_replay_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_")+uuid.uuid4().hex[:8]
    out=fresh_output(ROOT,name);(out/"visuals").mkdir()
    flags={"diagnostic_only":True,"training_started":False,"checkpoint_weights_loaded":False,
           "network_forward_run":False,"source_cam_files_modified":False,"labels_written":False,
           "CAM_arrays_exported":False,"production_acceptance":False}
    rows,visuals=[],[]
    print("CAM_REPLAY_OUTPUT:",out,flush=True)
    started=time.monotonic()
    try:
        import torch
        import cv2
        import scipy
        from scipy.io import loadmat
        import imageio
        torch.set_num_threads(cfg["cpu_threads"])
        torch.manual_seed(5)
        checkpoint=Path(cfg["checkpoint"]["path"])
        raw,_=checked_bytes(checkpoint,cfg["checkpoint"]["sha256"])
        require(len(raw)==cfg["checkpoint"]["bytes"],"Checkpoint byte size changed")
        # Exact bytes were hashed above; no other checkpoint is accepted or downloaded.
        state=torch.load(io.BytesIO(raw),map_location="cpu")
        del raw
        require(isinstance(state,dict) and state and all(isinstance(k,str) and torch.is_tensor(v) for k,v in state.items()),
                "Expected a plain frozen state_dict; no key rewriting or partial loading")
        require("classifier.weight" in state and tuple(state["classifier.weight"].shape)==(17,2048,1,1),
                "Checkpoint is not the expected 17-class CAM")
        for key,value in state.items():
            require(value.device.type=="cpu","Checkpoint tensor not on CPU")
            if value.is_floating_point():
                require(bool(torch.isfinite(value).all()),"Nonfinite checkpoint value: "+key)
        model=build_frozen_cam(torch,(ROOT/"model/backbone/ResNet50.py").read_text(encoding="utf-8-sig"),
                                (ROOT/"model/networks/resnet50_cam.py").read_text(encoding="utf-8-sig"))
        require(set(model.state_dict())==set(state),"State keys differ from frozen CAM class")
        model.load_state_dict(state,strict=True)
        for key,value in model.state_dict().items():
            require(value.dtype==state[key].dtype and torch.equal(value,state[key]),"Loaded tensor/alias mismatch: "+key)
        model.eval()
        require(not any(module.training for module in model.modules()),"Model did not enter eval mode")
        flags["checkpoint_weights_loaded"]=True
        buffers={key:value.clone() for key,value in model.named_buffers()}
        classifier=model.classifier.weight.detach()
        write_json(out/"weight_statistics.json",{
            "strict_load":True,"all_loaded_state_keys_and_aliases_equal":True,"checkpoint":cfg["checkpoint"],
            "classifier_rows":[dict(class_key=i,**tensor_stats(classifier[i])) for i in range(17)],
            "bn1_running_mean":tensor_stats(model.resnet50.bn1.running_mean),
            "bn1_running_var":tensor_stats(model.resnet50.bn1.running_var),
            "pretrained_download_disabled_in_memory":True,"all_parameters_loaded_from_locked_checkpoint":True})
        manifest,_=checked_bytes(Path(lock["train_manifest"]["path"]),lock["train_manifest"]["sha256"])
        ids=[Path(x.strip()).stem for x in manifest.decode("utf-8-sig").splitlines() if x.strip()]
        require(len(ids)==len(set(ids))==1400,"Training manifest changed")
        source={r["kind"]:r for r in lock["inputs"]}
        maps={"image":index_files(source["image"]["path"],".jpg"),"scribble":index_files(source["scribble"]["path"],".png"),
              "confidence":index_files(inputs["confidence_directory_candidate"],".png"),
              "cam":index_files(inputs["cam_directory_candidate"],".npy")}
        for kind,mapping in maps.items():equal_ids(mapping,ids,kind)
        class_path=Path(lock["dataset_root"])/"train/cls_labels.npy"
        class_raw,class_hash=checked_bytes(class_path,"460f024e7ddae77553de404cea3550bc2686db1114cadea7c8411011019d67e6")
        classes=np.load(io.BytesIO(class_raw),allow_pickle=False)
        require(classes.shape==(1400,17) and classes.dtype.kind in "biuf" and np.isfinite(classes).all()
                and (classes>=0).all(),"Invalid image-level class rows")
        class_map={sid:np.flatnonzero(classes[i]>0).tolist() for i,sid in enumerate(ids)}
        mean_raw,mean_hash=checked_bytes(Path(lock["mean_std"]["path"]),lock["mean_std"]["sha256"])
        norm=loadmat(io.BytesIO(mean_raw),variable_names=["mean","std"])
        mean,std=np.asarray(norm["mean"]).ravel(),np.asarray(norm["std"]).ravel()
        require(mean.size==std.size==3 and np.isfinite(mean).all() and np.isfinite(std).all() and (std>0).all(),"Invalid normalization")
        normalizers={name:normalizer_from_source(text)(mean,std) for name,text in source_recipes.items()}
        write_json(out/"resolved_replay.json",dict(flags,code_commit=git_value(ROOT,"rev-parse","HEAD"),
            baseline_commit=BASELINE,config=cfg,config_sha256=sha256(config_path),source_hashes=expected,
            mean=mean.tolist(),std=std.tolist(),mean_std_sha256=mean_hash,class_labels_sha256=class_hash,
            python=sys.executable,torch=torch.__version__,numpy=np.__version__,opencv=cv2.__version__,
            scipy=scipy.__version__,imageio=imageio.__version__,cuda_visible_devices="",
            inference="frozen CAM.infer, original+horizontal flip, single scale, eval, CPU no_grad",
            initialization_override="only pretrained=True -> False in in-memory constructor; strict complete state load",
            annotation_conflict_0881_unmodified=True))
        for old in locked:
            sid=old["id"];data,hashes={},{}
            for kind in maps:
                data[kind],hashes[kind]=checked_bytes(maps[kind][sid],old["input_sha256"][kind])
                if kind in ("image","scribble"):
                    require(hashes[kind]==source[kind]["per_file_sha256"][maps[kind][sid].name],"Peer input mismatch")
            rgb=np.asarray(imageio.imread(io.BytesIO(data["image"])))
            require(rgb.dtype==np.uint8 and rgb.shape==tuple(old["native_hw"])+(3,),"Unexpected original RGB decode")
            scribble=scalar_labels(cv2.imdecode(np.frombuffer(data["scribble"],np.uint8),cv2.IMREAD_COLOR),[0,1,2],"scribble")
            saved_conf=scalar_labels(cv2.imdecode(np.frombuffer(data["confidence"],np.uint8),cv2.IMREAD_COLOR),[0,1,255],"confidence")
            saved_dict=np.load(io.BytesIO(data["cam"]),allow_pickle=True).item()
            description,keys,saved_high=describe_cam(saved_dict,scribble.shape)
            saved_low=to_cpu_array(saved_dict["cam"])
            require(description["keys"]==class_map[sid],"Saved CAM keys and current class row disagree")
            record={"id":sid,"input_sha256":hashes,"native_hw":list(scribble.shape),"keys":description["keys"],
                    "original_background_flag":description["is_background"],"recipes":{}}
            rows.append(record);shown={}
            for recipe in cfg["recipes"]:
                name=recipe["name"];print("CAM_REPLAY_START:",sid,name,flush=True)
                if description["is_background"]:
                    result={"network_forward_skipped":"frozen is_background branch; no class override"}
                    raw_max=np.zeros(scribble.shape,np.float32);conf=np.zeros(scribble.shape,np.uint8)
                else:
                    normalized=np.asarray(normalizers[name](rgb)).astype(np.float32,copy=False)
                    require(normalized.shape==rgb.shape and np.isfinite(normalized).all(),"Invalid normalized input")
                    chw=normalized.transpose(2,0,1)
                    pair=torch.from_numpy(np.stack([chw,np.flip(chw,-1)],axis=0))
                    captured=[]
                    def capture(module,args,output):
                        captured.append(torch.nn.functional.conv2d(output,model.classifier.weight).detach())
                    handle=model.stage4.register_forward_hook(capture)
                    try:
                        with torch.no_grad():
                            output=model.infer(pair)
                    finally:
                        handle.remove()
                    flags["network_forward_run"]=True
                    require(len(captured)==1 and output.device.type=="cpu","Unexpected infer capture")
                    pre=captured[0]
                    require(bool(torch.isfinite(pre).all()) and bool(torch.isfinite(output).all()), "Nonfinite classifier activation")
                    reference=torch.relu(pre[0])+torch.relu(pre[1]).flip(-1)
                    require(torch.equal(output,reference),"Frozen infer differs from captured conv/ReLU/flip expression")
                    with torch.no_grad():
                        low,high=frozen_postprocess(torch,output,keys,scribble.shape)
                    result={"normalized_RGB_min":normalized.min(axis=(0,1)).tolist(),
                            "normalized_RGB_max":normalized.max(axis=(0,1)).tolist(),
                            "low_vs_saved":compare_arrays(low,saved_low,cfg["allclose_atol"],cfg["allclose_rtol"]),
                            "high_vs_saved":compare_arrays(high,saved_high,cfg["allclose_atol"],cfg["allclose_rtol"]),
                            "infer_matches_conv_relu_flip_capture":True,"channels":[]}
                    for i,key in enumerate(keys):
                        result["channels"].append({"class_key":int(key),"high_res":spatial_statistics(high[i],scribble),
                            "pre_relu_original":tensor_stats(pre[0,int(key)]),
                            "pre_relu_flipped":tensor_stats(pre[1,int(key)]),
                            "both_branches_nonpositive_before_relu":bool(pre[:,int(key)].max()<=0)})
                    raw_max=np.max(high,axis=0)
                    conf=combine_confidence(keys,threshold_indices(high,.30),threshold_indices(high,.07))
                result["no_crf_confidence_counts"]={str(v):int((conf==v).sum()) for v in (0,1,255)}
                record["recipes"][name]=result
                shown[name]={"max":raw_max,"confidence":conf}
                print("CAM_REPLAY_DONE:",sid,name,flush=True)
            frozen_max=np.zeros(scribble.shape,np.float32) if description["is_background"] else np.max(saved_high,axis=0)
            visuals.append(montage(cv2,out,sid,rgb,scribble,frozen_max,saved_conf,shown))
        require(all(torch.equal(value,buffers[key]) for key,value in model.named_buffers()),"Model buffers changed in eval")
        require(all(torch.equal(value,state[key]) for key,value in model.state_dict().items()),"Model state changed during replay")
        require(before==snapshot(original,expected),"Original Git/source state changed")
        require(sha256(checkpoint)==cfg["checkpoint"]["sha256"],"Checkpoint changed during replay")
        for row in rows:
            for kind,digest in row["input_sha256"].items():require(sha256(maps[kind][row["id"]])==digest,"Input changed during replay")
        require(sha256(class_path)==class_hash,"Class labels changed during replay")
        write_json(out/"per_image.json",rows)
        write_json(out/"visuals_index.json",visuals)
        summaries={}
        positives=[row for row in rows if not row["original_background_flag"]]
        for recipe in cfg["recipes"]:
            name=recipe["name"]
            summaries[name]={"positive_samples_compared":len(positives),
                "low_allclose_to_saved_count":sum(row["recipes"][name]["low_vs_saved"]["allclose"] for row in positives),
                "high_allclose_to_saved_count":sum(row["recipes"][name]["high_vs_saved"]["allclose"] for row in positives),
                "fg_seed_pixels_gt030":sum(c["high_res"]["scribble_support"]["foreground"]["gt030"]
                    for row in positives for c in row["recipes"][name]["channels"]),
                "fg_seed_pixels_gt007":sum(c["high_res"]["scribble_support"]["foreground"]["gt007"]
                    for row in positives for c in row["recipes"][name]["channels"])}
        write_json(out/"summary.json",dict(flags,state="completed",recipes=summaries,
            model_state_and_buffers_unchanged=True,original_git_and_sources_unchanged=True,
            checkpoint_and_input_sha256_unchanged=True,historical_training_recipe_proven=False,
            diagnostic_only_not_a_new_baseline=True,production_fusion_accepted=False,
            all_1400_mat_contents_validated=False,elapsed_seconds=time.monotonic()-started))
        write_json(out/"original_state.json",{"before":before,"after":snapshot(original,expected)})
        write_json(out/"status.json",dict(flags,state="completed"))
        members=sorted(p for p in out.rglob("*") if p.is_file())
        require(all(p.suffix in (".json",".png") for p in members),"Unexpected export contents")
        write_json(out/"export_manifest.json",{"files":[{"path":p.relative_to(out).as_posix(),"bytes":p.stat().st_size,
            "sha256":sha256(p)} for p in members],"checkpoint_or_CAM_arrays_included":False})
        archive=out/"cam_replay_review.zip"
        with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_DEFLATED) as bundle:
            for p in members+[out/"export_manifest.json"]:bundle.write(p,p.relative_to(out).as_posix())
        print("CAM_REPLAY_REVIEW_ZIP:",archive,flush=True)
        print("CAM_REPLAY_REVIEW_ZIP_SHA256:",sha256(archive),flush=True)
    except Exception as exc:
        (out/"status.json").write_text(json.dumps(dict(flags,state="failed",error=type(exc).__name__+": "+str(exc)),indent=2)+"\n",encoding="utf-8")
        write_json(out/"partial_per_image.json",rows)
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    replay()


if __name__=="__main__":
    main()
