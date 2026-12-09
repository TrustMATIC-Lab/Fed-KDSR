"""Entry point for PU Fed-KDSR main experiments (seed 42)."""
import argparse
import sys

import config
import train


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ('prepare', 'evaluate'):
        command = argv.pop(0)
        if command == 'prepare':
            import preprocess as target
        else:
            import evaluate as target
        old_argv = sys.argv
        try:
            sys.argv = [command] + argv
            return target.main() or 0
        finally:
            sys.argv = old_argv
    if argv and argv[0] == 'train':
        argv.pop(0)
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        'Other commands: main.py prepare --help; main.py evaluate --help. '
        'Training can be run as main.py train [options].'))
    parser.add_argument('--scenario', required=True, choices=tuple(config.SCENARIOS))
    parser.add_argument('--phase', choices=('preflight', 'smoke', 'train'), default='preflight')
    parser.add_argument('--profile-dir', required=True, help='H1_MODERATE80 metadata directory')
    parser.add_argument('--cache-path', required=True, help='Normalized PU signal cache')
    parser.add_argument('--output-root', required=True, help='Directory for experiment outputs')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--torch-threads', type=int, default=4)
    parser.add_argument('--dry-run', action='store_true', help='Print the native command without running it')
    args = parser.parse_args(argv)
    try:
        return train.run(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    raise SystemExit(main())
