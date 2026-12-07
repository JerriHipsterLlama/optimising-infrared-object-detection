# Jetson validation and test evaluation

The current five-variant YOLOv8n matrix is launched by `deploy/jetson/run_yolov8n_aligned_coco_20261205.sh` and documented in `research_runs/aligned_coco_20261205/README.md`. The older helper below applies to the `clean_split_20261117_selective_int8` package.

Run one exported ONNX variant per command. The script builds a TensorRT engine **on the Jetson**, runs the C++ executable across the selected split five times, captures a separate `tegrastats.log` for each repeat, computes detection metrics from those C++ outputs, and writes `results.csv` and `summary.csv`. Engine build failures are recorded in `engine_build.log`. A fresh output directory is required, so previous results cannot be overwritten.

## Setup on the Jetson

Copy this repository (including the updated `deploy/jetson` directory) and the CAMEL test images **and labels** to the Jetson. Copying `models/final` alone does not copy the code or dataset. Install the JetPack-provided CUDA, TensorRT and OpenCV development packages and ensure `trtexec` and `tegrastats` are available. Install Python packages in a Jetson Python environment: `numpy`, `onnx`, and `pycocotools`. Use versions compatible with the Jetson's JetPack/Python; record the environment.

From the repository root on the Jetson:

```bash
cmake -S deploy/jetson -B build/jetson
cmake --build build/jetson -j2
```

The script requires a `trtexec` version that advertises strongly typed builds; it refuses older weakly typed builds rather than silently mislabelling precision. Strong typing preserves graph types but does not by itself provide a per-layer precision report. Labels must be YOLO format in matching `.txt` files, including empty files for images with no objects.

From the Windows worktree, transfer the complete clean-split bundle to a **new or empty** Jetson destination:

```powershell
powershell -ExecutionPolicy Bypass -File .\deploy\jetson\copy_models_to_jetson.ps1 -User jetson
```

From the repository root on the Jetson, define this helper once per shell. Every invocation builds separate Jetson engines and runs five repeats each on validation and test, writing to separate fresh result directories. YOLO `int8` is convolution-only; Faster R-CNN `int8` is mixed precision: INT8 convolutions except the FP32 stem, FP16 Gemm layers and FP32 outputs. Copy the new Faster R-CNN mixed-precision models into their matching variant folders before running.

```bash
run_model() {
  local family="$1" variant="$2" precision="$3" model_dir filename split
  case "$family" in
    yolo) model_dir=yolov8n ;;
    faster_rcnn) model_dir=faster_rcnn_resnet34 ;;
    *) echo "Unknown family: $family"; return 1 ;;
  esac
  case "$variant" in baseline|pruned|pruned_fgd) ;; *) echo "Unknown variant: $variant"; return 1 ;; esac
  case "$precision" in
    fp32|fp16) filename="model_${precision}.onnx" ;;
    int8) if [ "$family" = yolo ]; then filename=model_int8.onnx; else filename=model_int8_selective.onnx; fi ;;
    *) echo "Unknown precision: $precision"; return 1 ;;
  esac
  for split in val test; do
    echo "=== $family / $variant / $precision / $split ==="
    python3 deploy/jetson/evaluate_detector.py \
      --onnx "./models/final/clean_split_20261117_selective_int8/$model_dir/$variant/$filename" \
      --family "$family" --images "./data/camel/images/$split" --labels "./data/camel/labels/$split" \
      --runner ./build/jetson/jetson_benchmark --interval-ms 100 --repeats 5 \
      --output "./runs/jetson_results/clean_split_selective_int8/$split/$model_dir/$variant/$precision" \
      || { echo "FAILED: $family / $variant / $precision / $split"; return 1; }
  done
}

run_model yolo baseline fp32
run_model yolo baseline fp16
run_model yolo baseline int8
run_model yolo pruned fp32
run_model yolo pruned fp16
run_model yolo pruned int8
run_model yolo pruned_fgd fp32
run_model yolo pruned_fgd fp16
run_model yolo pruned_fgd int8
run_model faster_rcnn baseline fp32
run_model faster_rcnn baseline fp16
run_model faster_rcnn baseline int8
run_model faster_rcnn pruned fp32
run_model faster_rcnn pruned fp16
run_model faster_rcnn pruned int8
run_model faster_rcnn pruned_fgd fp32
run_model faster_rcnn pruned_fgd fp16
run_model faster_rcnn pruned_fgd int8
```

For Faster R-CNN, use `--family faster_rcnn`, select its ONNX path (for example `faster_rcnn_resnet34/pruned/model_int8_selective.onnx`) and a distinct output directory. Repeat the command for each model and precision you intend to compare. `--repeats` defaults to 5, `--warmup` to 20, and `--interval-ms` to 100 (10 Hz). An explicit `--interval-ms` overrides the default.

Each run retains raw tensor files, benchmark JSON, runner log and `tegrastats.log`. `provenance.json` records the ONNX, engine and runner hashes, paths, package versions, settings and engine-build command. `results.csv` has one row per repeat, including failures; `summary.csv` has the mean and sample standard deviation over completed repeats and reports how many completed. Raw outputs can consume considerable disk space, especially across all models and repeats.

The Faster R-CNN `model_int8_selective.onnx` files in the clean-split bundle use mixed precision: the stem convolution is FP32, other selected convolutions use symmetric INT8 Q/DQ, and the four Gemm layers use FP16 weights and computations with FP32 outputs. Export provenance records the selected nodes and calibration data. The ONNX export also moves two empty-box NMS branches to the graph top level for TensorRT compatibility. These graph-level precision boundaries do not replace a TensorRT engine layer inspection, and successful engine construction does not establish detection accuracy.

## Interpreting the results

- mAP50 and mAP50–95 use COCO evaluation (IoU 0.50 and 0.50:0.05:0.95 respectively, max 100 detections per image). Predictions are retained from score 0.001. YOLO uses class-aware NMS at IoU 0.70; Faster R-CNN exports include their own postprocessing and may impose an internal score threshold. These settings and the two detector pipelines should be disclosed when comparing results.
- Recall is **mean per-class recall at IoU 0.50 and confidence 0.25**, using COCO matching and max 100 detections per image. It is not the same definition as COCO's average recall across multiple IoUs, nor necessarily the Ultralytics reported recall.
- `inference_mean_ms` includes TensorRT enqueue and CUDA synchronization. The `latency_*_including_serialization` columns also include image preprocessing, transfers and writing raw output files; they do **not** include Python NMS or metric computation. Do not label these end-to-end detection latency. Disk logging can affect timings.
- The existing C++ preprocessing converts each image to grayscale, directly resizes it to the engine input dimensions and scales to `[0, 1]`. It does not use Ultralytics letterboxing. Consequently, these quality results are not automatically directly comparable to previous Ultralytics validation results; check this preprocessing against your intended deployment.
- `tegrastats` captures power rails, clocks, temperature and memory when reported by the device; the script does not calculate energy or a separate power summary. Each log line begins with the host receipt time in Unix milliseconds, followed by the original `tegrastats` output. Logs include warmup and inference; `benchmark.json` records the measured interval and the CSV counts samples received in that interval. A run is marked failed if none are received; use a shorter interval if needed. Receipt times can lag sampling if output is buffered. Power rails may include components beyond the GPU: identify the rail and units before reporting power. Record Jetson power mode, clock settings and cooling, and keep them consistent across runs.

TensorRT operator support and engine construction depend on the JetPack/TensorRT version, particularly for Faster R-CNN's dynamic detection outputs and INT8 graphs. Test a baseline and each precision before scheduling the full matrix; an ONNX export or successful unit test alone does not establish Jetson compatibility.
