#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "$0")/../.." && pwd)
cd "$repo"

python="$repo/.venv/bin/python"
runner="$repo/build/jetson/jetson_benchmark"
models="$repo/models/final/aligned_coco_20261205/yolov8n"
results="$repo/runs/jetson_results/aligned_coco_20261205"

test -x "$python"
test -x "$runner"
test -f "$models/manifest.json"
command -v trtexec >/dev/null
command -v tegrastats >/dev/null
"$python" -c 'import onnx, pycocotools, numpy'

for variant in baseline pruned_80 pruned_70 pruned_fgd_80 pruned_fgd_70; do
    for precision in fp32 fp16 int8; do
        onnx="$models/$variant/model_$precision.onnx"
        test -f "$onnx"
        for split in val test; do
            output="$results/$split/yolov8n/$variant/$precision"
            if test -e "$output"; then
                if test -f "$output/summary.csv" && "$python" - "$output/summary.csv" <<'PY'
import csv, sys
with open(sys.argv[1], newline='') as handle:
    rows = list(csv.DictReader(handle))
assert len(rows) == 1 and int(rows[0]['completed_runs']) == 5 and int(rows[0]['requested_runs']) == 5
PY
                then
                    echo "SKIP completed $variant/$precision/$split"
                    continue
                fi
                echo "Incomplete result directory: $output" >&2
                exit 1
            fi
            echo "START $variant/$precision/$split $(date --iso-8601=seconds)"
            "$python" deploy/jetson/evaluate_detector.py \
                --onnx "$onnx" --family yolo \
                --images "data/camel/images/$split" \
                --labels "data/camel/labels/$split" \
                --runner "$runner" --warmup 20 --interval-ms 100 --repeats 5 \
                --output "$output"
            echo "COMPLETE $variant/$precision/$split $(date --iso-8601=seconds)"
        done
    done
done

echo "COMPLETE YOLO Jetson matrix $(date --iso-8601=seconds)"
