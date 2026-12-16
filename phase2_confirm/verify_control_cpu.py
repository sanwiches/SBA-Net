"""MiT-B1 interface, gradients and complete tensor loading; no CUDA allocation."""
import argparse
import json
import os
from pathlib import Path
import sys
os.environ['CUDA_VISIBLE_DEVICES']='-1'
from common import HERE, DEFAULT_PROJECT
from worker import install_encoder


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',default=str(DEFAULT_PROJECT))
    parser.add_argument('--weights',help='Optional reviewed real ImageNet checkpoint')
    args=parser.parse_args()
    project=Path(args.project).resolve()
    Adapter=install_encoder(project,args.weights,require_verified_weights=bool(args.weights))
    import torch
    from backbones import load_imagenet
    from mit_b1 import MiT_B1
    torch.set_num_threads(2)
    torch.manual_seed(10)
    model=Adapter('mit_b1',None,seed=10).eval()
    image=torch.randn(1,3,352,352)
    features=model(image)
    expected=[(1,64,352,352),(1,128,176,176),(1,256,88,88),(1,512,44,44),(1,512,22,22)]
    assert [tuple(x.shape) for x in features]==expected
    loss=sum(x.square().mean() for x in features)
    loss.backward()
    for label,module in [('encoder',model.encoder),('stem',model.spatial),('fuse',model.fuse)]:
        gs=[p.grad for p in module.parameters() if p.grad is not None]
        assert gs and all(torch.isfinite(g).all() for g in gs),label
        assert sum(float(g.abs().sum()) for g in gs)>0,label
    folder=HERE/'validation';folder.mkdir(exist_ok=True)
    checkpoint=folder/'synthetic_roundtrip.pth'
    if checkpoint.exists():raise FileExistsError(str(checkpoint))
    torch.save(model.encoder.state_dict(),checkpoint)
    restored=MiT_B1().eval()
    report=load_imagenet(restored,checkpoint)
    with torch.no_grad():
        for original,loaded in zip(model.encoder(image),restored(image)):
            torch.testing.assert_close(original,loaded,rtol=0,atol=0)
    checkpoint.unlink()  # remove only this specifically named test file
    result={'state':'passed','device':'cpu','torch':torch.__version__,'features':[list(x.shape) for x in features],
            'optimizer_updates':0,'complete_tensor_loading_keys':report['loaded_keys'],
            'synthetic_roundtrip_output_equal':True,
            'actual_imagenet_loading_verified':bool(args.weights),
            'actual_pretrained_report':model.load_report,
            'note':'Synthetic roundtrip verifies the loader, not ImageNet pretraining provenance.'}
    (folder/'mit_control_cpu.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
