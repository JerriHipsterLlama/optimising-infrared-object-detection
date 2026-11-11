"""Convert one selected model into FP32, FP16 and INT8 ONNX variants."""

import argparse
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True, help='LPQ YAML configuration')
    parser.add_argument('--dry-run', action='store_true', help='List planned variants without writing outputs')
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
    from infrared_detection.evaluation.lpq_export import run_lpq_export

    rows = run_lpq_export(args.config, dry_run=args.dry_run)
    print(json.dumps(rows, indent=2, default=str))
    if any(row.get('status') == 'failed' for row in rows):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
