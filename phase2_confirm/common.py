"""Pinned protocol and local provenance for the confirmation experiments."""
import hashlib
import json
import importlib.metadata
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
MIT_SHA256 = 'b78b1406dc196a2df23b6b21405503c459bf0a2759853209bddd80792c30afe4'
TRANS_SHA256 = '18dbc88e9c1eb3b3f7801f91f61ef25db56a276a2ee85c4ae3e940c832410d8f'
ALLOCATOR_MIB = 19456
DEFAULT_PROJECT = HERE.parent.parent / 'SBA-five-backbones-20261213/sba_five'
DEFAULT_MIT = HERE.parent.parent / 'SBA-Net_backbone_exp/pretrained/mit_b1_imagenet1k_from_hf.pth'


def scoring_provenance():
    spec=importlib.util.find_spec('py_sod_metrics')
    if spec is None or spec.origin is None:
        raise ValueError('Reviewed PySODMetrics installation is missing')
    folder=Path(spec.origin).parent
    expected={'sod_metrics.py':'fc1dff11f35bf18036e6c96be091e54080ae4e22985a93cd3edfe733d0ea7d65',
              'utils.py':'3832e08e013c53d602ca63924c857d36ace1cdff58e28d879fb79b19ef9eecd9'}
    actual={name:digest(folder/name) for name in expected}
    if actual!=expected or importlib.metadata.version('pysodmetrics')!='1.6.2':
        raise ValueError('Scoring library differs from the reviewed implementation')
    return {'sources':actual,'versions':{name:importlib.metadata.version(name) for name in
            ['pysodmetrics','numpy','scipy','Pillow','opencv-python-headless']}}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def source_map():
    return {p.name: digest(p) for p in sorted(HERE.glob('*.py'))}


def load_reference(project):
    project = Path(project).resolve()
    path = project/'runs/suite_shared_gpu7_checkpoint_seed10/transnext_micro/resolved.json'
    reference = json.loads(path.read_text(encoding='utf8'))
    if reference['model'] != 'transnext_micro' or reference['config']['seed'] != 10:
        raise ValueError('Expected the completed, reviewed TransNeXt seed10 reference')
    done = json.loads((path.parent/'complete.json').read_text(encoding='utf8'))
    if done.get('state') != 'complete' or done.get('epoch') != 80 or done.get('predictions') != 600:
        raise ValueError('Reviewed TransNeXt seed10 run is incomplete')
    if not reference.get('activation_checkpointing') or reference['cudnn']['benchmark']:
        raise ValueError('Reference compute policy differs')
    for relative, expected in reference['source_sha256'].items():
        source = project/relative
        if not source.is_file() or digest(source) != expected:
            raise ValueError('Reviewed source differs: '+relative)
    return path, reference


def jobs(stage):
    if stage == 'baseline':
        return [('mit_b1', 10)]
    if stage == 'repeats':
        return [('mit_b1',20),('transnext_micro',20),('mit_b1',30),('transnext_micro',30)]
    if stage == 'all':
        return jobs('baseline')+jobs('repeats')
    raise ValueError(stage)


def config_for(reference_path, reference, project, mit_weights, name, seed):
    value = dict(reference['config'])
    value.update(seed=seed, activation_checkpointing=True, cudnn_benchmark=False,
                 allocator_limit_mib=ALLOCATOR_MIB,
                 phase2_source_sha256=source_map(),
                 phase2_project=str(Path(project).resolve()),
                 mit_pretrained_path=str(Path(mit_weights).resolve()),
                 expected_inputs_sha256=reference['inputs'],
                 reviewed_common_source_sha256=reference['source_sha256'],
                 phase1_reference_sha256=digest(reference_path),
                 scoring_environment=scoring_provenance(),
                 confirmation_model=name)
    return value


def check_config(config):
    fixed = {'activation_checkpointing':True,'cudnn_benchmark':False,
             'allocator_limit_mib':ALLOCATOR_MIB}
    for key,value in fixed.items():
        if config.get(key) != value:
            raise ValueError('Confirmation compute policy differs: '+key)
    if config.get('phase2_source_sha256') != source_map():
        raise ValueError('Confirmation source fingerprint differs')
