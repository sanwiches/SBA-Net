"""Use the reviewed trainer with a MiT factory and fixed confirmation policy."""
import argparse
import json
import os
from pathlib import Path
import sys
from common import ALLOCATOR_MIB, MIT_SHA256, check_config, digest


def compute_policy(torch, model):
    # Set before any model forward; the original constructor flag adds no tensors.
    model.memory_checkpointing = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False


def configure_idle_cuda(torch, card):
    if card.get('shared_gpu7'):
        raise RuntimeError('Confirmation experiments require a completely idle GPU')
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError('Expected one UUID-bound CUDA device')
    torch.cuda.set_device(0)
    total = torch.cuda.get_device_properties(0).total_memory
    if total < ALLOCATOR_MIB*1024**2:
        raise RuntimeError('Selected GPU is smaller than the reviewed allocator budget')
    torch.cuda.set_per_process_memory_fraction(ALLOCATOR_MIB*1024**2/total,0)
    torch.cuda.reset_peak_memory_stats(0)
    return ALLOCATOR_MIB


def install_encoder(project, mit_path, require_verified_weights=True):
    sys.path.insert(0,str(Path(project).resolve()))
    import backbones
    from mit_b1 import MiT_B1
    original_construct = backbones.construct
    original_adapter = backbones.FeatureAdapter
    backbones.CHANNELS['mit_b1'] = (64,128,320,512)
    def construct(name,size=352):
        if name=='mit_b1':
            return MiT_B1(pretrained=None,drop_path_rate=.1)
        return original_construct(name,size)
    backbones.construct = construct
    class ConfirmationAdapter(original_adapter):
        def __init__(self,name,pretrained=None,seed=10):
            if name=='mit_b1' and require_verified_weights:
                path=Path(mit_path)
                if not path.is_file() or digest(path)!=MIT_SHA256:
                    raise ValueError('The reviewed MiT ImageNet checkpoint is missing or differs')
                pretrained=path
            super().__init__(name,pretrained=pretrained,seed=seed)
    backbones.FeatureAdapter = ConfirmationAdapter
    return ConfirmationAdapter


def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--config',required=True)
    parser.add_argument('--model',required=True)
    args,_=parser.parse_known_args()
    config=json.loads(Path(args.config).read_text(encoding='utf8'))
    check_config(config)
    if args.model!=config['confirmation_model']:
        raise ValueError('Requested model differs from confirmation configuration')
    if os.environ.get('SBANET_SHARE_GPU7','0')!='0':
        raise RuntimeError('Shared GPU mode is disabled for confirmation experiments')
    project=Path(config['phase2_project'])
    for relative,expected in config['reviewed_common_source_sha256'].items():
        if digest(project/relative)!=expected:
            raise ValueError('Reviewed common source differs: '+relative)
    sys.path.insert(0,str(project.resolve()))
    from gpu import worker_guard
    worker_guard()  # first idle/UUID check before importing torch
    install_encoder(project,config['mit_pretrained_path'])
    import runtime
    original_bootstrap=runtime.bootstrap
    original_validate=runtime.validate_inputs
    def bootstrap(*args,**kwargs):
        result=original_bootstrap(*args,**kwargs)
        compute_policy(result[0],result[2])
        return result
    def validate(value):
        inputs=original_validate(value)
        if inputs!=value['expected_inputs_sha256']:
            raise ValueError('Confirmation data differs from the reviewed seed10 run')
        return inputs
    runtime.bootstrap=bootstrap
    runtime.configure_cuda=configure_idle_cuda
    runtime.validate_inputs=validate
    runtime.main()


if __name__=='__main__':main()
