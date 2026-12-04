"""Archive small run records and large-file hashes; never copy model weights or data."""
import argparse
import csv
from pathlib import Path
import shutil
from d1.common import ROOT, digest, read_json, write_new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--evaluation')
    args = parser.parse_args()
    run = Path(args.run).resolve(strict=True)
    if (ROOT / 'runs/d1').resolve() not in run.parents:
        raise ValueError('Only this experiment run may be archived')
    report = 'train_complete.json' if (run / 'train_complete.json').is_file() else 'check.json'
    result = read_json(run / report)
    resolved = read_json(run / 'resolved.json')
    dest = ROOT / 'records/d1' / run.name
    if dest.exists():
        raise FileExistsError('Retaining existing record: ' + str(dest))
    sources = [run / report, run / 'resolved.json', run / 'request.json']
    if args.evaluation:
        evaluation = Path(args.evaluation).resolve(strict=True)
        if (ROOT / 'runs/d1').resolve() not in evaluation.parents:
            raise ValueError('Evaluation outside this experiment')
        if read_json(evaluation / 'inference.json')['training_run'] != str(run):
            raise ValueError('Evaluation belongs to another training run')
        sources += [evaluation / name for name in ('inference.json', 'metrics.json', 'metric_provenance.json')]
        sources += [evaluation / name for name in ('comparison.json', 'comparison.csv') if (evaluation / name).is_file()]
    if any(not source.is_file() or source.stat().st_size > 2 * 1024**2 for source in sources):
        raise ValueError('Unexpected/missing/large summary file')
    assets = []
    if report == 'train_complete.json':
        checkpoint = run / 'checkpoints/80-ckpt.pth'
        if digest(checkpoint) != result['checkpoint_sha256']:
            raise ValueError('Checkpoint changed')
        assets.append(dict(path=str(checkpoint), bytes=checkpoint.stat().st_size, sha256=digest(checkpoint), git_tracked=False))
    dest.mkdir(parents=True, exist_ok=False)
    for source in sources:
        shutil.copyfile(str(source), str(dest / source.name))
    write_new(dest / 'assets.json', assets)
    row = [run.name, resolved['config']['group'], result['state'], resolved['code']['commit'],
           result.get('checkpoint_sha256', ''), str(dest.relative_to(ROOT))]
    index = ROOT / 'records/d1/runs.csv'
    with index.open('r', encoding='utf-8', newline='') as stream:
        if any(existing and existing[0] == row[0] for existing in csv.reader(stream)):
            raise ValueError('Run already indexed')
    with index.open('a', encoding='utf-8', newline='') as stream:
        csv.writer(stream).writerow(row)
    print('ARCHIVED_RECORD:', dest)
    print('Only commit these summaries; datasets/checkpoints/targets/predictions stay ignored.')


if __name__ == '__main__': main()
