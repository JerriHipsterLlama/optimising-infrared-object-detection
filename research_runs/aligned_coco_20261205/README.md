# YOLO final model run: aligned_coco_20261205

This record covers the YOLOv8n final deployment matrix built from the corrected CAMEL split. The newly trained YOLOv8m checkpoint is the FGD teacher. It is not one of the five deployment variants in this matrix. The matrix is: dense baseline; cluster-pruned to at most 80% and 70% of dense FP32 ONNX size; and an FGD-trained version of each pruned student. Each variant receives FP32, FP16, and INT8 ONNX exports.

All paths below are relative to the repository root. Generated checkpoints, run logs, ONNX files, and `models/final/` are ignored by Git. The configs, scripts, this record, and [ratio_selection.csv](ratio_selection.csv) are tracked source for reproducing the run.

## Inputs and training

| Role | Training config | Run directory | Selected checkpoint | Selected validation mAP50–95 |
| --- | --- | --- | --- | ---: |
| YOLOv8n dense student | `configs/models/yolov8n.yaml` | `models/checkpoints/yolov8n/clean_split_20261117` | `weights/best.pt`, epoch 27 | 0.41181 |
| YOLOv8m FGD teacher | `configs/models/yolov8.yaml` | `models/checkpoints/yolov8m/aligned_coco_20261205` | `weights/best.pt`, epoch 17 | 0.57100 |

YOLOv8n ran through epoch 77; YOLOv8m ran through epoch 67. `best.pt` is used for each downstream stage, not `last.pt`. The selected metrics above are embedded in each checkpoint's `train_metrics` and match the corresponding `results.csv` row. The YOLOv8n checkpoint SHA-256 is `dd0a45c709b95ae0265982d506371ec3306acd942039fe01407f863615c941df`; the YOLOv8m teacher checkpoint SHA-256 is `5124c52d306ab992593e3db3fd5a484dff15c97aed43e442a26076a508fae74e`.

The saved `args.yaml` in each run is the authoritative record of settings applied by Ultralytics. Both used 200 maximum epochs, patience 50, batch 16, SGD with learning rate 0.001, momentum 0.937, weight decay 0.0005, warmup 3 epochs, seed 7, and the CAMEL train/validation splits. YOLOv8n requested image size 352. YOLOv8m requested 336; Ultralytics rounded it to 352 for training and validation because the model stride is 32. The trainer also applied its default `hsv_h=0.015` and `hsv_s=0.7` in both runs: these values appear in `args.yaml`, despite the zero values in the repository configs, because `src/infrared_detection/models/yolov8/training.py` does not pass those two config fields to Ultralytics. Use the saved args when comparing or reproducing the actual runs.

The configured dataset is `data/camel/camel.yaml` with classes `person`, `bicycle`, `vehicle`, and `dog`. At the time of this record, the local split contains 16,227 training, 3,173 validation, and 2,952 test images, each with a matching label file. The data directory is ignored by Git, so these counts and paths do not prove that historical dataset bytes have remained unchanged. Training and FGD use train; checkpoint selection uses val. Test is reserved for final evaluation. LPQ calibration samples train only.

The YOLOv8m command was:

```powershell
.\.venv\Scripts\python.exe apps/train.py yolov8 --config configs/models/yolov8.yaml --name aligned_coco_20261205
```

It was the third stage of `scripts/retrain_aligned_detectors.ps1`. Training and ONNX export completed on 2026-12-06 at 19:24 SAST. The run log is `logs/aligned_coco_20261205.stdout.log`.

## Cluster ratio selection

The dense YOLOv8n FP32 ONNX source is `models/checkpoints/yolov8n/clean_split_20261117/weights/best.onnx`, 12,150,343 bytes (SHA-256 `53e95899e1b16bea3cda31d02387b29f0a3c1df52d8290f3f1f9aaea79d6e533`). **Target size means FP32 ONNX bytes divided by these dense FP32 ONNX bytes.** FP16 and INT8 file sizes are separate effects of LPQ and do not set the pruning target.

The 14 approved YOLOv8n pruning layers are listed in both selection configs. They match the earlier clean-split 0.57 run exactly. The workflow ranks clusters by MinimumWeight importance, removes clusters of eight filters, and prunes coupled graph operations. A configured ratio is applied per candidate layer; it is not the fraction of all model parameters removed. Each layer's removal count is quantized to complete eight-filter clusters, so several adjacent ratios can produce identical graphs and sizes.

| Intended maximum | Chosen uniform ratio | Achieved FP32 ONNX size | Fraction of dense | Selection reason |
| --- | ---: | ---: | ---: | --- |
| 80% | 0.38 | 9,422,384 bytes | 77.548% | Smallest tested setting that meets the maximum; 0.35–0.37 remain at 81.973%. |
| 70% | 0.57 | 8,457,862 bytes | 69.610% | Meets the maximum and is closer to 70% than the adjacent tested plateau at 0.54–0.56. |

An exact 80% file is unavailable among the tested uniform ratios with this layer set and cluster size. The coarse sweep config is `configs/experiments/cluster_pruning_yolov8n_aligned_size_targets.yaml`; the refinement config is `configs/experiments/cluster_pruning_yolov8n_80_size_refine.yaml`. The 0.57 source is the existing clean-split run under `runs/experiments/cluster_pruning_yolov8n_clean_split_candidates_final`. Their measured values, parameters, and source CSVs are preserved in [ratio_selection.csv](ratio_selection.csv). This step selected by **size**; accuracy after whole-model pruning must be evaluated separately.

To reproduce the size sweep:

```powershell
.\.venv\Scripts\python.exe apps/prune_cluster_checkpoint.py --config configs/experiments/cluster_pruning_yolov8n_aligned_size_targets.yaml
.\.venv\Scripts\python.exe apps/prune_cluster_checkpoint.py --config configs/experiments/cluster_pruning_yolov8n_80_size_refine.yaml
```

## FGD student training

The 80% student starts from `runs/experiments/cluster_pruning_yolov8n_80_size_refine/cluster-8-ratio-0.38/pruned_cluster8_ratio0.38.pt`. The 70% student starts from `runs/experiments/cluster_pruning_yolov8n_clean_split_candidates_final/cluster-8-ratio-0.57/pruned_cluster8_ratio0.57.pt`. Both use the newly trained YOLOv8m `best.pt` above as teacher. Their configs are:

- `configs/experiments/fgd_yolov8n_aligned_coco_20261205_80.yaml`
- `configs/experiments/fgd_yolov8n_aligned_coco_20261205_70.yaml`

The configs specify 24 epochs, batch 8, image size 352, SGD with initial learning rate 0.02, paper-step schedule, momentum 0.9, weight decay 0.0001, seed 7, and the recorded FGD weights. The runs write independently to `runs/experiments/fgd_yolov8n_aligned_coco_20261205_{80,70}/distilled/`. Use each run's `weights/best.pt` and `weights/best.onnx` for export. The FGD implementation is the repository's CAMEL/Ultralytics adaptation, not a bit-for-bit reproduction of the paper's MMDetection training.

The sequential launcher is:

```powershell
pwsh -NoProfile -File scripts/train_yolov8n_fgd_size_targets.ps1 *> logs/fgd_yolov8n_aligned_coco_20261205.run.log
```

It skips a completed `best.onnx` and uses `--resume` from `last.pt` when an incomplete run is restarted. Inspect the log for `COMPLETE FGD 80` and `COMPLETE FGD 70` before considering the training stage finished.

## LPQ exports and final package

Five LPQ configs named `configs/experiments/lpq_yolov8n_aligned_coco_20261205_<variant>.yaml` select one exact ONNX source each: `baseline`, `pruned_80`, `pruned_70`, `pruned_fgd_80`, and `pruned_fgd_70`. Each requests `[fp32, fp16, int8]`, image size 352, and an independent output directory under `runs/experiments/lpq_yolov8n_aligned_coco_20261205/<variant>/`. INT8 uses entropy calibration on 128 training images with `jetson_grayscale_resize` preprocessing. Each variant's LPQ manifest records source SHA-256, config fingerprint, precision, converter details, and produced file sizes.

The baseline and untrained-pruned LPQ runs can execute before FGD completes:

```powershell
foreach ($variant in @('baseline', 'pruned_80', 'pruned_70')) {
    .\.venv\Scripts\python.exe apps/export_lpq_onnx.py --config "configs/experiments/lpq_yolov8n_aligned_coco_20261205_$variant.yaml"
}
```

After both FGD runs complete, the finalizer exports `pruned_fgd_80` and `pruned_fgd_70` and calls the packager:

```powershell
pwsh -NoProfile -File scripts/finalize_yolov8n_size_targets.ps1 *> logs/finalize_yolov8n_aligned_coco_20261205.run.log
```

The finalizer waits for `COMPLETE FGD 70` in the training log. It fails if training or an LPQ export fails, and it does not mark the package complete before all 15 LPQ rows report `completed`. It then calls `scripts/package_yolov8n_size_targets.ps1`, which verifies the whole matrix before copying. The package location is `models/final/aligned_coco_20261205/yolov8n/`:

```text
manifest.json
baseline/{model.pt,model_fp32.onnx,model_fp16.onnx,model_int8.onnx,lpq_manifest.json}
pruned_80/{model.pt,model_fp32.onnx,model_fp16.onnx,model_int8.onnx,lpq_manifest.json}
pruned_70/{model.pt,model_fp32.onnx,model_fp16.onnx,model_int8.onnx,lpq_manifest.json}
pruned_fgd_80/{model.pt,model_fp32.onnx,model_fp16.onnx,model_int8.onnx,lpq_manifest.json}
pruned_fgd_70/{model.pt,model_fp32.onnx,model_fp16.onnx,model_int8.onnx,lpq_manifest.json}
```

The final `manifest.json` contains the source checkpoint, teacher hash, pruning ratio, requested target, achieved FP32 fraction, and hashes and byte sizes for every exported precision. `COMPLETE YOLO final exports` in the finalizer log and a readable final manifest are the completion signals. A generated ONNX file alone is not evidence of Jetson compatibility or accuracy. Copy the ONNX files to the Jetson and build TensorRT engines on the device for deployment evaluation; record those tests separately.

## Jetson inference matrix

The finalizer completed on 2026-12-07 at 00:47 SAST. The package contains all five variants and all 15 ONNX files. Their local and transferred Jetson copies were checked against the final manifest's SHA-256 hashes. The package was copied to the same relative path on the Jetson, `models/final/aligned_coco_20261205/yolov8n/`. The Jetson's ResNet34 sensitivity process had finished before latency testing began, avoiding overlap between those workloads.

The Jetson driver is `deploy/jetson/run_yolov8n_aligned_coco_20261205.sh`. It uses the repository's `.venv`, the existing native benchmark runner, and `deploy/jetson/evaluate_detector.py`. For each of the five variants and three precisions, it evaluates both validation and test splits with five repeats, 20 warmups, and 100 ms `tegrastats` sampling. TensorRT engines are built on the Jetson from each ONNX file. It writes to `runs/jetson_results/aligned_coco_20261205/<split>/yolov8n/<variant>/<precision>/`, and skips a previous result only when its summary confirms all five repeats completed. An incomplete output directory causes the driver to stop so it cannot silently overwrite partial evidence.

The background run was started on the Jetson at 2026-12-07 06:52 SAST:

```bash
cd /home/jetson/Projects/optimising-infrared-object-detection
mkdir -p runs/jetson_results/aligned_coco_20261205
nohup bash deploy/jetson/run_yolov8n_aligned_coco_20261205.sh \
  > runs/jetson_results/aligned_coco_20261205/driver.log 2>&1 < /dev/null &
```

Read `driver.log` for `START` and `COMPLETE` per combination. `COMPLETE YOLO Jetson matrix` is written only after all 30 validation/test combinations complete. Each combination retains its own engine build log, provenance, repeat results, summary, and raw runner output. The evaluator's `provenance.json` records engine and runner hashes. Do not interpret these Jetson mAP or latency results until their individual summaries show completed repeats and the benchmark preprocessing and power mode are accounted for as described in `deploy/jetson/EVALUATION.md`.
