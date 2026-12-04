"""Prepare independent dependency copies using the already verified MiT snapshot procedure."""
import argparse
from d1.common import ROOT, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    print('Destination:', ROOT / 'environments/d1_mitb1_py38')
    print('Existing source: verified server /usr/bin/python3, Python 3.8, torch 2.1.2+cu118, numpy 1.24.1, OpenCV 4.12.0')
    print('Independent copies; no pip installation, upgrade, hard links or system-site-packages.')
    if not args.apply:
        print('PLAN_ONLY; run --apply on the authorized Linux server to create the environment.')
        return
    import sys
    if sys.platform != 'linux' or sys.version_info[:2] != (3, 8):
        raise RuntimeError('Run this environment preparation with server /usr/bin/python3 (Python 3.8)')
    from d1 import environment_snapshot_reference as reference
    reference.ENV_REL = 'environments/d1_mitb1_py38'
    reference.prepare_environment(ROOT)
    print('TRAINING_STARTED: NO')


if __name__ == '__main__':
    main()
