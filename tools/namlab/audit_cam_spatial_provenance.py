"""Read-only native CAM geometry, two PNG conflicts, and bounded checkpoint provenance."""
import argparse
import ast
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import re
import sys
import uuid
import zipfile
import numpy as np
from audit_server import sha256, redact
from region_checks import require, scalar_labels
from check_pseudolabel_inputs import (ROOT, BASELINE, BRANCH, git_value, load_external_lock,
    index_files, equal_ids, checked_bytes, fresh_output, snapshot, write_json)
from cam_diagnostics import describe_cam, to_cpu_array, foreground_quality
from cam_spatial import spatial_statistics

FLAGS = {"diagnostic_only": True, "training_started": False, "network_forward_run": False,
         "checkpoint_weights_loaded": False, "cam_values_modified": False, "labels_written": False}


def checkpoint_inventory(cfg):
    launcher = ROOT / "tools/run_full_prep_s_eor_normfix_tf030.py"
    constants = [node for node in ast.parse(launcher.read_text(encoding="utf-8-sig")).body
                 if isinstance(node, ast.Assign) and any(isinstance(x, ast.Name) and x.id == "CKPT" for x in node.targets)]
    require(len(constants) == 1, "Unexpected frozen CKPT assignment")
    declared = Path(ast.literal_eval(constants[0].value))
    roots, discovered = [], {str(declared): declared}
    for text in cfg["checkpoint_discovery_roots"]:
        root = Path(text)
        found = sorted(root.glob(cfg["checkpoint_relative_pattern"])) if root.is_dir() else []
        roots.append({"path": str(root), "exists": root.is_dir(), "matches": len(found)})
        for path in found[:64]:
            discovered[str(path)] = path
    candidates = [declared] + [p for name, p in sorted(discovered.items()) if name != str(declared)]
    records = []
    for index, path in enumerate(candidates):
        row = {"path": str(path), "resolved": str(path.resolve()), "exists": path.is_file(),
               "declared_by_frozen_launcher": path == declared, "used_for_saved_CAM_proven": False}
        if path.is_file():
            row["bytes"] = path.stat().st_size
            if index < cfg["max_checkpoint_candidates_hashed"] and row["bytes"] <= 512 * 1024 * 1024:
                row["sha256"] = sha256(path)
            else:
                row["sha256_not_computed"] = "bounded inventory limit"
            run = path.parent.parent
            logs = sorted(set(run.glob("*.log")) | set(run.glob("*.txt")) | set(run.glob("logs/*.log")))
            row["nearby_log_evidence"] = []
            for log in logs[:6]:
                info = {"path": str(log), "bytes": log.stat().st_size}
                if log.is_file() and info["bytes"] <= 16 * 1024 * 1024:
                    info["sha256"] = sha256(log)
                    with log.open("rb") as stream:
                        text = stream.read(256 * 1024).decode("utf-8", "replace")
                    info["searched_prefix_bytes_max"] = 256 * 1024
                    info["matching_lines"] = [{"line": n, "text": redact(line[:1000])}
                        for n, line in enumerate(text.splitlines(), 1)
                        if re.search(r"normaliz|mean.std|cam.weights|train.set|cls.labels|checkpoint", line, re.I)][:30]
                row["nearby_log_evidence"].append(info)
        records.append(row)
    return {"declared_CKPT": str(declared), "launcher_sha256": sha256(launcher),
            "search_roots": roots, "relative_pattern": cfg["checkpoint_relative_pattern"],
            "search_recursive_outside_pattern": False, "candidates": records,
            "checkpoint_loaded": False, "training_recipe_and_saved_CAM_binding_proven": False}


def additional_panel(cv2, out, sid, image, scribble, confidence, boundary):
    def paint(labels, colors, unknown=None):
        canvas = image.copy()
        for value, color in colors.items():
            canvas[labels == value] = color
        result = cv2.addWeighted(image, .4, canvas, .6, 0)
        if unknown is not None:
            result[labels == unknown] = image[labels == unknown]
        return result
    panels = [image, paint(scribble, {1:(0,0,255), 2:(0,255,0)}, 0),
              paint(confidence, {0:(0,255,0), 1:(0,0,255), 255:(150,150,150)}),
              paint(boundary, {0:(40,40,40), 50:(225,225,225), 100:(255,0,255), 150:(0,255,255), 200:(100,50,20)})]
    canvas = np.full((294, 1024, 3), 245, np.uint8)
    for i, (panel, title) in enumerate(zip(panels, ("RGB", "Original scribble", "Saved confidence", "Saved boundary"))):
        x=i*256
        cv2.putText(canvas,title,(x+5,24),cv2.FONT_HERSHEY_SIMPLEX,.44,(0,0,0),1)
        canvas[38:,x:x+256]=cv2.resize(panel,(256,256),interpolation=cv2.INTER_NEAREST)
    ok, encoded=cv2.imencode(".png",canvas); require(ok,"Cannot encode PNG review")
    path=out/"visuals"/(sid+".png")
    with path.open("xb") as stream:stream.write(encoded.tobytes())
    return {"id":sid,"path":"visuals/"+sid+".png","sha256":sha256(path),"native_hw":list(scribble.shape)}


def execute():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    require(Path(git_value(ROOT,"rev-parse","--show-toplevel")).resolve()==ROOT,"Unexpected Git root")
    require(git_value(ROOT,"branch","--show-current")==BRANCH,"Unexpected branch")
    require(not git_value(ROOT,"status","--porcelain=v1","--untracked-files=all"),"Commit source before diagnosis")
    cfg_path=ROOT/"config/namlab/spatial_audit.json"
    cfg=json.loads(cfg_path.read_text(encoding="utf-8"))
    require(cfg["diagnostic_only"] and not cfg["training_allowed"],"Not a diagnostic config")
    input_path=ROOT/"config/namlab/input_candidates.json"
    inputs=json.loads(input_path.read_text(encoding="utf-8"))
    original=Path(inputs["baseline_directory"])
    require(ROOT.parent.resolve()==original.parent.resolve() and ROOT.resolve()!=original.resolve(),"Expected siblings")
    before=snapshot(original,inputs["baseline_source_sha256"])
    for rel,digest in inputs["baseline_source_sha256"].items():
        require(before["source_sha256"][rel]==digest and sha256(ROOT/rel)==digest,"Frozen source mismatch: "+rel)
    raw_records,_=checked_bytes(ROOT/cfg["source_preview_record"],cfg["source_per_image_sha256"])
    rows=json.loads(raw_records)
    require([r["id"] for r in rows]==cfg["sample_ids"],"Unexpected locked sample list")
    lock=load_external_lock(inputs["peer_input_source"])
    name="cam_spatial_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_")+uuid.uuid4().hex[:8]
    out=fresh_output(ROOT,name); (out/"visuals").mkdir()
    print("CAM_SPATIAL_OUTPUT:",out,flush=True)
    completed,additional,visuals=[],[],[]
    try:
        import cv2
        import scipy
        from scipy.io import loadmat
        import torch
        torch.set_num_threads(1)
        manifest,_=checked_bytes(Path(lock["train_manifest"]["path"]),lock["train_manifest"]["sha256"])
        ids=[Path(line.strip()).stem for line in manifest.decode("utf-8-sig").splitlines() if line.strip()]
        require(len(ids)==len(set(ids))==1400,"Training IDs changed")
        source={r["kind"]:r for r in lock["inputs"]}
        maps={"image":index_files(source["image"]["path"],".jpg"),
              "scribble":index_files(source["scribble"]["path"],".png"),
              "boundary":index_files(lock["boundary_bank"]["path"],".png"),
              "confidence":index_files(inputs["confidence_directory_candidate"],".png"),
              "cam":index_files(inputs["cam_directory_candidate"],".npy")}
        for key,mapping in maps.items():equal_ids(mapping,ids,key)
        class_path=Path(lock["dataset_root"])/"train/cls_labels.npy"
        class_raw,class_hash=checked_bytes(class_path,"460f024e7ddae77553de404cea3550bc2686db1114cadea7c8411011019d67e6")
        classes=np.load(io.BytesIO(class_raw),allow_pickle=False)
        require(classes.shape==(1400,17) and classes.dtype.kind in "biuf" and np.isfinite(classes).all()
                and (classes>=0).all(),"Invalid current class labels")
        class_map={sid:np.flatnonzero(classes[i]>0).tolist() for i,sid in enumerate(ids)}
        mean_raw,mean_hash=checked_bytes(Path(lock["mean_std"]["path"]),lock["mean_std"]["sha256"])
        norm=loadmat(io.BytesIO(mean_raw),variable_names=["mean","std"])
        mean,std=np.asarray(norm["mean"]).ravel(),np.asarray(norm["std"]).ravel()
        require(mean.size==std.size==3 and np.isfinite(mean).all() and np.isfinite(std).all() and (std>0).all(),
                "Invalid frozen normalization")
        write_json(out/"resolved_diagnostic.json",dict(FLAGS,code_commit=git_value(ROOT,"rev-parse","HEAD"),
            baseline_commit=BASELINE,config=cfg,config_sha256=sha256(cfg_path),input_config_sha256=sha256(input_path),
            source_records_sha256=cfg["source_per_image_sha256"],train_manifest_sha256=lock["train_manifest"]["sha256"],
            mean_std_sha256=mean_hash,mean=mean.tolist(),std=std.tolist(),class_labels_sha256=class_hash,
            python=sys.executable,numpy=np.__version__,torch=torch.__version__,opencv=cv2.__version__,
            scipy=scipy.__version__,cuda_visible_devices=""))
        grids=[]
        for old in rows:
            sid=old["id"]; raw,hashes={},{}
            for kind in ("image","scribble","cam"):
                raw[kind],hashes[kind]=checked_bytes(maps[kind][sid],old["input_sha256"][kind])
            for kind in ("image","scribble"):
                require(hashes[kind]==source[kind]["per_file_sha256"][maps[kind][sid].name],"Peer source mismatch")
            image=cv2.imdecode(np.frombuffer(raw["image"],np.uint8),cv2.IMREAD_COLOR)
            require(image is not None,"Cannot decode image")
            scribble=scalar_labels(cv2.imdecode(np.frombuffer(raw["scribble"],np.uint8),cv2.IMREAD_COLOR),[0,1,2],"scribble")
            rgb=image[:,:,::-1].astype(np.float32)/np.float32(255)
            normalized=((rgb-mean)/std).astype(np.float32,copy=False)
            require(np.isfinite(normalized).all(),"Invalid normalized input")
            # Object payload is opened only after the received six-file SHA256 lock.
            cam_dict=np.load(io.BytesIO(raw["cam"]),allow_pickle=True).item()
            description,keys,high=describe_cam(cam_dict,scribble.shape)
            require(description["keys"]==class_map[sid],"Current class row mismatch")
            low=to_cpu_array(cam_dict["cam"])
            require(low.dtype.kind in "iuf" and np.isfinite(low).all() and (low>=0).all(),"Invalid strided CAM")
            record={"id":sid,"input_sha256":hashes,"native_hw":list(scribble.shape),
                "current_class_positive_indices":class_map[sid],"saved_CAM":description,"low_res_shape":list(low.shape),
                "normalized_RGB_input":{"min":normalized.min(axis=(0,1)).tolist(),
                  "max":normalized.max(axis=(0,1)).tolist(),"mean":normalized.mean(axis=(0,1)).tolist(),
                  "std":normalized.std(axis=(0,1)).tolist(),"formula":"(RGB_float32/255 - mean)/std; no model invoked"},
                "channels":[]}
            if not description["is_background"]:
                require(low.ndim==3 and low.shape[0]==len(keys) and low.shape[1]>0 and low.shape[2]>0,"Invalid low-res axes")
                record["low_res_matches_frozen_stride4_shape"]=list(low.shape[1:])==[(scribble.shape[0]+3)//4,(scribble.shape[1]+3)//4]
                for i,key in enumerate(keys):
                    record["channels"].append({"class_key":int(key),"low_res":spatial_statistics(low[i]),
                                               "high_res":spatial_statistics(high[i],scribble)})
                    grid=cv2.resize(high[i],(16,16),interpolation=cv2.INTER_AREA).astype(np.float64).ravel()
                    grids.append((sid,int(key),grid))
            completed.append(record)
            print("CAM_SPATIAL_SAMPLE:",sid,flush=True)
        similarities=[]
        for i,(sid,key,a) in enumerate(grids):
            for other,other_key,b in grids[i+1:]:
                if key==other_key:
                    scale=float(np.linalg.norm(a)*np.linalg.norm(b))
                    similarities.append({"ids":[sid,other],"class_key":key,"area_grid_hw":[16,16],
                        "cosine_similarity":float(np.dot(a,b)/scale) if scale>0 else None,
                        "meaning":"descriptive spatial repetition only; does not prove root cause"})
        for sid in cfg["additional_png_review_ids"]:
            require(sid in ids,"Additional ID outside training split")
            decoded,hashes={},{}
            for kind in ("image","scribble","confidence","boundary"):
                expected=None
                if kind in ("image","scribble"):expected=source[kind]["per_file_sha256"][maps[kind][sid].name]
                if kind=="boundary":expected=lock["boundary_bank"]["per_file_sha256"][maps[kind][sid].name]
                raw,hashes[kind]=checked_bytes(maps[kind][sid],expected)
                decoded[kind]=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
                require(decoded[kind] is not None,"Cannot decode additional PNG")
            image=decoded["image"]
            scribble=scalar_labels(decoded["scribble"],[0,1,2],"scribble")
            conf=scalar_labels(decoded["confidence"],[0,1,255],"confidence")
            boundary=scalar_labels(decoded["boundary"],[0,50,100,150,200],"boundary")
            require(image.shape[:2]==scribble.shape,"Additional native shape mismatch")
            additional.append({"id":sid,"input_sha256":hashes,"native_hw":list(scribble.shape),
                "current_class_positive_indices":class_map[sid],"quality":foreground_quality(scribble,conf,boundary),
                "saved_CAM_file_sha256":sha256(maps["cam"][sid]),"saved_CAM_object_loaded":False,
                "inference_from_frozen_code":"empty current class row would skip inference" if not class_map[sid]
                    else "nonempty current class row would request CAM channels",
                "class_labels_or_sample_membership_changed":False})
            visuals.append(additional_panel(cv2,out,sid,image,scribble,conf,boundary))
        write_json(out/"cam_spatial_statistics.json",completed)
        write_json(out/"same_class_spatial_similarity.json",similarities)
        write_json(out/"additional_png_review.json",additional)
        write_json(out/"visuals_index.json",visuals)
        write_json(out/"checkpoint_inventory.json",checkpoint_inventory(cfg))
        after=snapshot(original,inputs["baseline_source_sha256"])
        require(before==after,"Original Git state or source changed")
        for row in completed+additional:
            for kind,digest in row["input_sha256"].items():
                require(sha256(maps[kind][row["id"]])==digest,"Input changed during audit")
        require(sha256(class_path)==class_hash,"Class labels changed during audit")
        write_json(out/"original_state.json",{"before":before,"after":after})
        write_json(out/"summary.json",dict(FLAGS,state="completed",sample_ids=cfg["sample_ids"],
            additional_png_review_ids=cfg["additional_png_review_ids"],original_state_unchanged=True,
            source_inputs_sha256_unchanged=True,low_and_high_spatial_geometry_recorded=True,
            checkpoint_and_training_recipe_identity_accepted=False,production_fusion_accepted=False))
        write_json(out/"status.json",dict(FLAGS,state="completed"))
        members=sorted(p for p in out.rglob("*") if p.is_file())
        require(all(p.suffix in (".json",".png") for p in members),"Unexpected export contents")
        write_json(out/"export_manifest.json",{"files":[{"path":p.relative_to(out).as_posix(),"bytes":p.stat().st_size,
            "sha256":sha256(p)} for p in members],"CAM_arrays_and_checkpoint_payloads_included":False})
        archive=out/"spatial_review.zip"
        with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_DEFLATED) as bundle:
            for p in members+[out/"export_manifest.json"]:bundle.write(p,p.relative_to(out).as_posix())
        print("SPATIAL_REVIEW_ZIP:",archive,flush=True)
        print("SPATIAL_REVIEW_ZIP_SHA256:",sha256(archive),flush=True)
    except Exception as exc:
        (out/"status.json").write_text(json.dumps(dict(FLAGS,state="failed",error=str(exc)),indent=2)+"\n",encoding="utf-8")
        write_json(out/"partial_cam_spatial_statistics.json",completed)
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    execute()


if __name__=="__main__":
    main()
