"""Probe only the cloned S2 environment, with all CUDA devices hidden."""
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from s2_common import require, within, write_json


def main():
    env = ROOT / 'envs/swin_s2_namlab'
    require(within(sys.executable, env) and Path(sys.prefix).resolve() == env.resolve(), 'Interpreter does not belong to S2 environment')
    require(sys.version_info[:2] == (3, 10), 'S2 must use Python 3.10')
    source_env = ROOT.parent / 'SBA-Net-Swin-S2-NAMLab/envs/swin_s2_namlab'
    require(not any(within(p, source_env) for p in sys.path if p), 'Cloned site paths still reference S1 environment')
    import torch
    import torchvision
    import timm
    import numpy
    import scipy
    import cv2
    modules = {'torch': torch, 'torchvision': torchvision, 'timm': timm, 'numpy': numpy, 'scipy': scipy, 'opencv': cv2}
    expected = {'torch': '2.1.2+cu118', 'torchvision': '0.16.2+cu118', 'timm': '0.9.16',
                'numpy': '1.23.5', 'scipy': '1.10.1', 'opencv': '4.10.0'}
    for name, mod in modules.items():
        require(mod.__version__ == expected[name], 'S2 cloned version mismatch: ' + name)
        require(within(mod.__file__, env), 'Package resolves outside S2 environment: ' + name)
    require(torch.version.cuda == '11.8', 'Unexpected CUDA runtime')
    packages = {d.metadata['Name']: d.version for d in metadata.distributions() if d.metadata.get('Name')}
    audited = {}
    for line in (ROOT / 'environment/requirements-audited.txt').read_text('utf-8').splitlines():
        if line and not line.startswith('#'):
            name, version = line.split('==', 1)
            audited[name] = version
    normalized = {k.lower().replace('_', '-'): v for k, v in packages.items()}
    differences = {k: {'expected': v, 'actual': normalized.get(k.lower().replace('_', '-'))}
                   for k, v in audited.items() if normalized.get(k.lower().replace('_', '-')) != v}
    require(not differences, 'Cloned package set differs from audited S1: ' + str(differences))
    report = {'python': sys.version, 'executable': sys.executable, 'prefix': sys.prefix,
        'versions': {k: m.__version__ for k, m in modules.items()}, 'cuda_runtime': torch.version.cuda,
        'CUDA_VISIBLE_DEVICES': os.environ['CUDA_VISIBLE_DEVICES'], 'GPU_compute_used': False,
        'package_origins': {k: str(Path(m.__file__).resolve()) for k, m in modules.items()},
        'audited_packages_equal': True, 'packages': packages}
    write_json(ROOT / 'environment/runtime.json', report)
    (ROOT / 'environment/requirements-cloned.txt').write_text('\n'.join(k + '==' + v for k, v in sorted(packages.items())) + '\n', encoding='utf-8')
    print('S2 independent cloned environment: PASS; CUDA remains hidden.', flush=True)


if __name__ == '__main__':
    main()
