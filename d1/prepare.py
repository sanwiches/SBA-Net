"""Capture the user's existing server model, without editing the source project."""
import argparse
import ast
from pathlib import Path
import shutil
import subprocess
from d1.common import ROOT, base_guard, config, digest, model_guard, write_new


def import_model(source, destination, manifest_path):
    source = Path(source).resolve(strict=True)
    destination = Path(destination)
    if destination.exists() or Path(manifest_path).exists():
        raise FileExistsError('Retaining existing source snapshot; refusing overwrite')
    if source == destination.resolve() or source in destination.resolve().parents:
        raise ValueError('Snapshot must be outside the original project')
    entry = source / 'model/networks/SSBANet_MiT_B1.py'
    tree = ast.parse(entry.read_text(encoding='utf-8-sig'))
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'SSBANet_MiT_B1']
    if len(classes) != 1:
        raise ValueError('Expected the existing SSBANet_MiT_B1 class; do not infer a replacement')
    init = next(n for n in classes[0].body if isinstance(n, ast.FunctionDef) and n.name == '__init__')
    if 'pretrained_path' not in [n.arg for n in init.args.args + init.args.kwonlyargs]:
        raise ValueError('Existing model constructor contract differs')
    files = sorted((source / 'model').rglob('*.py'))
    if not 1 <= len(files) <= 500 or any(p.is_symlink() or p.stat().st_size > 2 * 1024**2 for p in files):
        raise ValueError('Unexpected model source files')
    before = {p.relative_to(source).as_posix(): digest(p) for p in files}
    destination.mkdir(parents=True, exist_ok=False)
    for p in files:
        relative = p.relative_to(source)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(str(p), str(target))
        if digest(p) != before[relative.as_posix()] or digest(target) != before[relative.as_posix()]:
            raise ValueError('Source changed during copy: ' + str(p))
    imports = sorted({ast.unparse(n) if hasattr(ast, 'unparse') else (getattr(n, 'module', None) or ','.join(a.name for a in n.names))
                      for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))})
    manifest = {'source_project': str(source), 'entry': 'model/networks/SSBANet_MiT_B1.py',
                'class': 'SSBANet_MiT_B1', 'constructor_argument': 'pretrained_path',
                'sources': before, 'entry_imports': imports,
                'review_status': 'captured_existing_source_not_yet_real_batch_validated'}
    write_new(manifest_path, manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/d1/region.json')
    parser.add_argument('--apply', action='store_true', help='copy only Python model sources into this independent project')
    args = parser.parse_args()
    cfg = config(args.config)
    base_guard()
    print('SOURCE:', cfg['source_project'])
    print('DESTINATION:', ROOT / 'vendor/mit_source')
    print('TRAINING_STARTED: NO')
    if not args.apply:
        print('AUDIT_ONLY: use --apply on the server to capture the existing model')
        return
    source = Path(cfg['source_project'])
    trainer = source / 'core/train/trainer_SSBANet.py'
    normalized = trainer.read_text(encoding='utf-8').replace('\r\n', '\n').encode('utf-8')
    import hashlib
    if hashlib.sha256(normalized).hexdigest() != '61ceb352e089d20a47786686b4eb63f172b6a1a8707b927749b74e0ca808d5e1':
        raise ValueError('Server MiT trainer differs from the reviewed original loss source')
    manifest = import_model(source, ROOT / 'vendor/mit_source', ROOT / 'provenance/d1/mit_sources.lock.json')
    model_guard()
    print('CAPTURED_MODEL_SOURCE_FILES:', len(manifest['sources']))
    print('Commit the captured Python sources and provenance before formal training.')


if __name__ == '__main__':
    main()
