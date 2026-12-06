# Infrared Object Detection Research Pipeline

This repository screens and compresses infrared object-detection models for evaluation on an NVIDIA Jetson Orin Nano. Its compression workflows produce FP32, FP16, and INT8 ONNX artifacts. The active YOLO final-model run also trains Focal and Global Knowledge Distillation (FGD) students.

The current YOLO training, size-selection, FGD, and export workflow is recorded in [the aligned_coco_20261205 runbook](research_runs/aligned_coco_20261205/README.md).

## Setup

```powershell
python -m pip install -r requirements.txt
python -m pip install -e .
```

Local datasets belong in `data/`. Generated checkpoints, ONNX files, TensorRT engines, and prediction artifacts belong in `artifacts/` and are gitignored.

## Dataset preparation

Dataset configuration is in `configs/dataset/camel.yaml`. Dataset conversion and validation utilities are in `scripts/dataset/`:

```powershell
python scripts/dataset/organize_dataset.py
python scripts/dataset/convert_labels_to_pascal_format.py --split all
python scripts/dataset/check_empty_labels.py
```

## Training

```powershell
python apps/train.py yolov8 --config configs/models/yolov8.yaml
python apps/train.py faster-rcnn --config configs/models/faster_rcnn.yaml
```

Training is optional and separate from compression. The YOLO trainer writes to the configured checkpoint directory; compression requires an explicit external baseline checkpoint in its experiment YAML. Faster R-CNN training and its config remain available, but its compression path is deferred.

## Compression

Compression does not train models, calculate detection accuracy, build TensorRT engines, or benchmark latency. It exports the configured dense checkpoint and any configured structural-pruning variants to ONNX, then converts each to the requested precision. Accuracy and deployment performance are separate workflows.

```powershell
python apps/evaluate_compression_matrix.py --config configs/experiments/rtx_compression_matrix.yaml --dry-run
```

Install the ONNX conversion extra with `python -m pip install -e ".[compression]"`. The external checkpoint path is set by `model.checkpoint`; the matrix fails if it is missing rather than training or guessing a baseline.

## Export and Jetson benchmarking

Export a model through the narrow adapter in `src/infrared_detection/export/`:

```powershell
python apps/export.py --model artifacts/checkpoints/best.pt --format onnx --imgsz 320
```

The native Jetson benchmark is documented under `deploy/jetson/` and is the target-local path for TensorRT inference measurements.

The repository's five research workflows are separate: model-sensitivity screening, filterwise performance screening, cluster-size screening, ONNX compression, and directory-driven model testing. Training and ONNX export are supporting entrypoints.

### Cluster-pruning execution

Run the cluster-size screen separately from model sensitivity and filterwise screening. It compares a baseline with structural probes over the 16 approved Backbone/Neck layers, the configured cluster sizes (including 8), and the configured probe ratio. Each row records validation metrics and parameter-count reduction; this screen does not fine-tune candidates, build engines, or measure Jetson latency.

```powershell
python apps/evaluate_cluster_pruning.py --config configs/experiments/cluster_pruning_rtx_screening.yaml --dry-run
```

Use `--dry-run` to inspect the planned baseline and cluster probes without loading a checkpoint or accessing the dataset. A normal run writes `candidates.csv` and `manifest.json` under `runs/experiments/cluster_pruning_screening/`. Filterwise per-filter accuracy/latency curves remain available through `apps/single_layer_performance_screening.py`; model sensitivity remains available through `apps/yolov8_accuracy_sensitivity.py`.

### RTX compression-matrix screening

Compression creates ONNX artifacts only; engine building and testing are separate target-local stages. Dense and structured-pruned candidates start from the dense checkpoint. The matrix writes FP32, FP16, and INT8 ONNX variants for input size 352, the approved candidate layers, cluster size 8, and configured pruning ratios.

Install the ONNX conversion dependency in the active environment to enable FP16/INT8 conversion:

```powershell
python -m pip install -e ".[compression]"
```

FP32 conversion copies and validates the exported graph. FP16 uses `onnxconverter-common` while keeping external model inputs and outputs in FP32. INT8 uses ONNX Runtime static QDQ quantization with the configured calibration method. Calibration images come from `data.calibration_image_dir` (currently the training split), are streamed in deterministic order, letterboxed to the ONNX input shape, converted BGR→RGB, and normalized to [0, 1]. The test split is rejected as a calibration source. Converter/version and calibration details are recorded per matrix row; calibration settings are controlled by `quantization.calibration_method` and `quantization.calibration_samples`.

Run a planning check first:

```powershell
$env:PYTHONPATH="$PWD\\src"
python apps/evaluate_compression_matrix.py --config configs/experiments/rtx_compression_matrix.yaml --dry-run
```

Run the local RTX screening with:

```powershell
$env:PYTHONPATH="$PWD\\src"
python apps/evaluate_compression_matrix.py --config configs/experiments/rtx_compression_matrix.yaml
```

The run writes ONNX files, `manifest.json`, and `results.csv` under the configured output directory. Each candidate has one shared source ONNX graph and deterministic per-precision output directories. Individual conversion failures are recorded without discarding successful sibling variants.

Run the RTX Python quality matrix against the test split with:

```powershell
$env:PYTHONPATH="$PWD\src"
python apps/evaluate_model_testing_matrix.py --config configs/experiments/model_testing_matrix.yaml --dry-run
python apps/evaluate_model_testing_matrix.py --config configs/experiments/model_testing_matrix.yaml
```

The Python backend records mAP50, mAP50-95, precision, recall, and per-class AP for each discovered precision ONNX. Precision is read from an `fp32`/`fp16`/`int8` directory, or from an exact legacy directory suffix such as `candidate-fp16`; ambiguous paths are rejected. External ONNX weight sidecars are checked and included in artifact provenance.

For Jetson testing, copy the precision-specific ONNX artifact directory (and any referenced external-weight files) to the Jetson. Do not copy a TensorRT engine from Windows. Build the C++ runner and run the Jetson configuration on-device:

```bash
cmake --fresh -S deploy/jetson -B build/jetson -DCMAKE_BUILD_TYPE=Release \
  -DCUDAToolkit_ROOT=/usr/local/cuda \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build/jetson -j2
python apps/evaluate_model_testing_matrix.py --config configs/experiments/jetson_model_testing_matrix.yaml --dry-run
python apps/evaluate_model_testing_matrix.py --config configs/experiments/jetson_model_testing_matrix.yaml
```

The Jetson config runs Python quality evaluation and the native C++ TensorRT latency runner. It builds each engine locally from its ONNX file, then reports latency/runtime provenance separately from Python quality metrics. TensorRT receives strongly typed ONNX (`--stronglyTyped`); no `--fp16`, `--int8`, or calibration-cache flags are added because precision and INT8 Q/DQ calibration are encoded in the ONNX artifact. These checks must be run on Jetson hardware to establish target compatibility.

### Single-layer performance-response screening

The replacement screening workflow independently prunes each selected convolutional layer from its dense checkpoint, one MinimumWeight-ranked filter at a time, until one filter remains. Run the model and hardware combinations with:

```powershell
python apps/single_layer_performance_screening.py --config configs/experiments/single_layer_performance_yolov8n_rtx.yaml
python apps/single_layer_performance_screening.py --config configs/experiments/single_layer_performance_yolov8m_rtx.yaml
python apps/single_layer_performance_screening.py --config configs/experiments/single_layer_performance_yolov8n_orin.yaml
python apps/single_layer_performance_screening.py --config configs/experiments/single_layer_performance_yolov8m_orin.yaml
```

Each configuration writes a resumable `results.csv` beneath `runs/experiments/single_layer_performance_screening/<model>/<hardware>/`. Its leading columns show the candidate, status, filters remaining, mAP50–95, and latency so progress can be inspected while the sweep runs. Latency is direct PyTorch CUDA forward latency on the named device; this sensitivity workflow deliberately produces no ONNX, TensorRT, or other deployment exports.

The same command supports Faster R-CNN with `model.backend: faster_rcnn`. Its config uses `model.checkpoint`, `model.config`, `data.dataset_root`, `data.split`, the shared `experiment` and `runtime` settings, and `screening.layer_patterns` for the exact Conv2d names selected by rough structural screening. Set `experiment.image_size` to the Faster R-CNN model's configured input size. The ResNet34 config uses the 16 `COMPLETE` candidates from the rough screen:

```powershell
python apps/single_layer_performance_screening.py --config configs/experiments/single_layer_performance_faster_rcnn_resnet34_rtx.yaml
```

Candidates whose dependency group would prune another module's output channels are written as `skipped` with reason `unscorable`; remaining ranks for that layer are skipped, and screening proceeds to the next candidate layer.

### YOLOv8n structural-pruning accuracy sensitivity

Run the standalone FP32 workstation screen with:

```powershell
.venv\Scripts\python.exe apps\yolov8_accuracy_sensitivity.py --config configs\experiments\yolov8n_accuracy_sensitivity.yaml
```

The tool evaluates the dense validation baseline, dynamically audits every convolution against the Torch-Pruning dependency graph, and tests independently valid units at ratios `0.125`, `0.25`, `0.375`, and `0.50`. Every `(unit, ratio)` reloads the original checkpoint, so pruning never accumulates. Mechanically dependent BN and downstream input channels may change, but a group that removes another meaningful convolution output is recorded as `GROUPED` and is not evaluated.

The inspected four-class YOLOv8n checkpoint exposes 39 units that remain independent at all four ratios: 27 in the backbone/neck and 12 hidden convolutions in the Detect towers. Runtime discovery remains authoritative. Detect validation preserves the number of scales, prediction ranks and widths, class count, regression representation, and output metadata.

Results are written incrementally to `results.csv`, with full dependency-group JSON, requested and achieved channel counts, validation metrics, accuracy degradation, and point sensitivity. `unit_sensitivity_ranking.csv` contains normalized degradation-AUC rankings for complete curves. Matching terminal rows resume without reevaluation; `ERROR` rows retry from a fresh dense checkpoint. No fine-tuning occurs, and no pruned candidate model is saved.

## Repository layout

```text
src/infrared_detection/  reusable Python package
apps/                    thin research workflow entry points
configs/                 dataset, model, compression, and deployment config
scripts/                 dataset, development, and reporting utilities
deploy/jetson/           native TensorRT/CUDA benchmark
tests/                   unit, integration, and regression tests
data/                    local datasets, ignored by Git
artifacts/               generated model and prediction artifacts, ignored by Git
reports/                 selected experiment summaries
```
