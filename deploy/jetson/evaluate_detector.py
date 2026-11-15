#!/usr/bin/env python3
"""Evaluate one ONNX detector on a Jetson using the C++ TensorRT runner."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np


def decode_yolo(output, confidence, iou_threshold):
    array = np.asarray(output)
    if array.ndim != 3 or array.shape[0] != 1 or array.shape[1] < 5:
        raise ValueError(f"Expected YOLO output [1, 4+classes, predictions], got {array.shape}")
    predictions = array[0].T
    boxes = predictions[:, :4].astype(float)
    scores = predictions[:, 4:]
    classes = scores.argmax(axis=1)
    values = scores[np.arange(len(scores)), classes]
    selected = np.flatnonzero(values >= confidence)
    selected = selected[np.argsort(-values[selected], kind="stable")]
    results = []
    class_counts = {}
    while len(selected):
        index = selected[0]
        x, y, w, h = boxes[index]
        category = int(classes[index])
        results.append({"category_id": category, "bbox": [x - w / 2, y - h / 2, w, h], "score": float(values[index])})
        class_counts[category] = class_counts.get(category, 0) + 1
        remaining = selected[1:]
        if not len(remaining):
            break
        a = np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])
        b = boxes[remaining]
        bxy = np.column_stack((b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2))
        intersection = np.maximum(0, np.minimum(a[2:], bxy[:, 2:]) - np.maximum(a[:2], bxy[:, :2])).prod(axis=1)
        union = w * h + b[:, 2] * b[:, 3] - intersection
        overlap = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
        keep = (classes[remaining] != category) | (overlap <= iou_threshold)
        if class_counts[category] >= 100:
            keep &= classes[remaining] != category
        selected = remaining[keep]
    return results


def decode_rcnn(outputs, confidence):
    boxes = [x for x in outputs if x.ndim == 2 and x.shape[1] == 4]
    labels = [x for x in outputs if x.ndim == 1 and np.issubdtype(x.dtype, np.integer)]
    scores = [x for x in outputs if x.ndim == 1 and np.issubdtype(x.dtype, np.floating)]
    if len(boxes) != 1 or len(labels) != 1 or len(scores) != 1:
        raise ValueError("Expected Faster R-CNN boxes, integer labels and floating-point scores")
    if len(boxes[0]) != len(labels[0]) or len(boxes[0]) != len(scores[0]):
        raise ValueError("Faster R-CNN output lengths do not match")
    result = []
    for box, label, score in zip(boxes[0], labels[0], scores[0]):
        if score < confidence:
            continue
        x1, y1, x2, y2 = (float(x) for x in box)
        if int(label) < 1:
            raise ValueError("Faster R-CNN emitted an invalid background label")
        result.append({"category_id": int(label) - 1, "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(score)})
    return result


def validate_dataset(image_dir, label_dir):
    image_dir, label_dir = Path(image_dir), Path(label_dir)
    if not image_dir.is_dir() or not label_dir.is_dir():
        raise ValueError("Both image and label directories must exist")
    images = sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not images:
        raise ValueError(f"No test images found in {image_dir}")
    if len({p.stem for p in images}) != len(images):
        raise ValueError("Image names must have unique stems")
    missing = [p.name for p in images if not (label_dir / (p.stem + ".txt")).is_file()]
    if missing:
        raise ValueError(f"Missing label files (use empty files for images with no objects): {missing[:5]}")
    return images


def validate_samples(metadata, images):
    expected = sorted(str(Path(p).resolve()) for p in images)
    actual = sorted(str(Path(s["image"]).resolve()) for s in metadata["samples"])
    if actual != expected:
        raise ValueError("Raw output must contain every test image exactly once")


def calculate_metrics(raw_dir, images, labels_dir, family, confidence, nms_iou, recall_confidence, categories):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    raw_dir = Path(raw_dir)
    metadata = json.loads((raw_dir / "metadata.json").read_text())
    validate_samples(metadata, images)
    _, _, height, width = metadata["input_shape"]
    coco = COCO()
    coco.dataset = {"info": {}, "images": [], "annotations": [], "categories": [{"id": i, "name": name} for i, name in enumerate(categories)]}
    detections = []
    for image_id, sample in enumerate(metadata["samples"]):
        image_path = Path(sample["image"])
        coco.dataset["images"].append({"id": image_id, "width": width, "height": height, "file_name": image_path.name})
        for line in (Path(labels_dir) / (image_path.stem + ".txt")).read_text().splitlines():
            parts = line.split()
            if len(parts) != 5:
                raise ValueError(f"Invalid YOLO label in {image_path.name}: {line}")
            class_id = int(parts[0])
            x, y, w, h = map(float, parts[1:])
            if class_id not in range(len(categories)) or not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                raise ValueError(f"Invalid class or normalized box in {image_path.name}: {line}")
            coco.dataset["annotations"].append({"id": len(coco.dataset["annotations"]) + 1, "image_id": image_id, "category_id": class_id, "bbox": [(x-w/2)*width, (y-h/2)*height, w*width, h*height], "area": w*width*h*height, "iscrowd": 0})
        tensors = []
        if len(metadata["tensors"]) != len(sample["outputs"]) or len(sample["outputs"]) != len(sample["output_shapes"]):
            raise ValueError("Raw output tensor metadata does not match sample files")
        for tensor, filename, shape in zip(metadata["tensors"], sample["outputs"], sample["output_shapes"]):
            tensors.append(np.fromfile(raw_dir / filename, dtype=np.dtype(tensor["dtype"])).reshape(shape))
        if family == "yolo":
            if len(tensors) != 1:
                raise ValueError("YOLO must have exactly one output")
            decoded = decode_yolo(tensors[0], confidence, nms_iou)
        else:
            decoded = decode_rcnn(tensors, confidence)
        for detection in decoded:
            if detection["category_id"] not in range(len(categories)):
                raise ValueError("Prediction category is outside dataset classes")
            detection["image_id"] = image_id
            detections.append(detection)
    coco.createIndex()
    # loadRes fails for an empty list; construct an empty COCO result explicitly.
    if detections:
        predicted = coco.loadRes(detections)
    else:
        predicted = COCO()
        predicted.dataset = {"images": coco.dataset["images"], "categories": coco.dataset["categories"], "annotations": []}
        predicted.createIndex()
    evaluation = COCOeval(coco, predicted, "bbox")
    evaluation.evaluate()
    evaluation.accumulate()
    evaluation.summarize()
    # COCOeval recall array: IoU, category, area, max detections. Use a
    # second pass after confidence filtering for explicitly defined recall.
    filtered = [d for d in detections if d["score"] >= recall_confidence]
    if filtered:
        recall_predictions = coco.loadRes(filtered)
    else:
        recall_predictions = COCO()
        recall_predictions.dataset = {"images": coco.dataset["images"], "categories": coco.dataset["categories"], "annotations": []}
        recall_predictions.createIndex()
    recall_eval = COCOeval(coco, recall_predictions, "bbox")
    recall_eval.evaluate()
    recall_eval.accumulate()
    recall = recall_eval.eval["recall"][0, :, 0, 2]
    recall = recall[recall >= 0]
    if not len(recall):
        raise ValueError("Test split has no labelled objects; detection metrics are undefined")
    return {"map50": float(evaluation.stats[1]), "map50_95": float(evaluation.stats[0]), "recall_iou50_conf": float(recall.mean()), "recall_confidence": recall_confidence}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_engine(onnx_path, engine_path):
    import onnx
    executable = shutil.which("trtexec") or "/usr/src/tensorrt/bin/trtexec"
    if not Path(executable).is_file():
        raise FileNotFoundError("trtexec not found; add it to PATH or install TensorRT tools")
    model = onnx.load(str(onnx_path), load_external_data=False)
    inputs = model.graph.input
    if len(inputs) != 1:
        raise ValueError("Expected one ONNX input")
    dimensions = inputs[0].type.tensor_type.shape.dim
    shape = [int(d.dim_value) for d in dimensions]
    if len(shape) != 4 or any(v <= 0 for v in shape[1:]):
        raise ValueError(f"Expected fixed NCHW spatial dimensions, got {shape}")
    command = [executable, f"--onnx={onnx_path}", f"--saveEngine={engine_path}", "--skipInference", "--noTF32"]
    help_text = subprocess.run([executable, "--help"], capture_output=True, text=True).stdout
    if "--stronglyTyped" not in help_text:
        raise RuntimeError("trtexec must support strongly typed network builds; refusing an ambiguous precision comparison")
    command.append("--stronglyTyped")
    if shape[0] == 0:
        dims = "x".join(map(str, [1, *shape[1:]]))
        for option in ("minShapes", "optShapes", "maxShapes"):
            command.append(f"--{option}={inputs[0].name}:{dims}")
    elif shape[0] != 1:
        raise ValueError("Only batch-1 ONNX models are supported")
    with (engine_path.parent / "engine_build.log").open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    if not engine_path.is_file():
        raise RuntimeError("trtexec did not create an engine; inspect engine_build.log")
    return command


def count_measurement_samples(log_path, start_ms, end_ms):
    count = 0
    for line in Path(log_path).read_text().splitlines():
        timestamp, _, sample = line.partition(" ")
        if timestamp.isdigit() and start_ms <= int(timestamp) <= end_ms and "RAM " in sample:
            count += 1
    return count


def run(args):
    images = validate_dataset(args.images, args.labels)
    if not Path(args.onnx).is_file() or not Path(args.runner).is_file():
        raise FileNotFoundError("ONNX model and C++ runner must exist")
    if not shutil.which("tegrastats"):
        raise FileNotFoundError("tegrastats not found on PATH")
    # Check metric dependency before building engines or performing long runs.
    import pycocotools.coco  # noqa: F401
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    engine = output / "model.engine"
    build_command = build_engine(Path(args.onnx).resolve(), engine.resolve())
    provenance = {"onnx": str(Path(args.onnx).resolve()), "onnx_sha256": digest(args.onnx), "engine_sha256": digest(engine), "runner_sha256": digest(args.runner), "family": args.family, "images": str(Path(args.images).resolve()), "labels": str(Path(args.labels).resolve()), "image_count": len(images), "repeats": args.repeats, "warmup": args.warmup, "tegrastats_interval_ms": args.interval_ms, "confidence": args.confidence, "nms_iou": args.nms_iou, "recall_confidence": args.recall_confidence, "categories": args.categories, "build_command": build_command, "platform": platform.platform(), "python": platform.python_version(), "numpy": np.__version__, "onnx_version": importlib.metadata.version("onnx"), "pycocotools_version": importlib.metadata.version("pycocotools")}
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2))
    fields = ["model", "run", "status", "error", "image_count", "map50", "map50_95", "recall_iou50_conf", "recall_confidence", "inference_mean_ms", "latency_mean_ms_including_serialization", "latency_p50_ms_including_serialization", "latency_p95_ms_including_serialization", "tegrastats_samples_during_inference", "tegrastats_log"]
    any_failed = False
    completed_rows = []
    with (output / "results.csv").open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        for repeat in range(1, args.repeats + 1):
            run_dir = output / f"run_{repeat:02d}"
            run_dir.mkdir()
            row = {"model": str(Path(args.onnx).resolve()), "run": repeat, "image_count": len(images), "tegrastats_log": str(run_dir / "tegrastats.log")}
            try:
                with (run_dir / "tegrastats.log").open("w") as stats, (run_dir / "runner.log").open("w") as log:
                    monitor = subprocess.Popen(["tegrastats", "--interval", str(args.interval_ms)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
                    def capture_samples():
                        for line in monitor.stdout:
                            stats.write(f"{time.time_ns() // 1_000_000} {line}")
                            stats.flush()
                    reader = threading.Thread(target=capture_samples, daemon=True)
                    reader.start()
                    try:
                        time.sleep(0.2)
                        if monitor.poll() is not None:
                            raise RuntimeError("tegrastats stopped before inference; see tegrastats.log")
                        command = [str(Path(args.runner).resolve()), "--engine", str(engine.resolve()), "--input-dir", str(Path(args.images).resolve()), "--output-json", str((run_dir / "benchmark.json").resolve()), "--raw-output-dir", str((run_dir / "raw").resolve()), "--warmup", str(args.warmup), "--iterations", str(len(images))]
                        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
                        if monitor.poll() is not None:
                            raise RuntimeError("tegrastats stopped during inference; see tegrastats.log")
                    finally:
                        if monitor.poll() is None:
                            monitor.terminate()
                            try:
                                monitor.wait(timeout=5)
                            except subprocess.TimeoutExpired:
                                monitor.kill()
                                monitor.wait()
                        reader.join(timeout=5)
                        if reader.is_alive():
                            raise RuntimeError("tegrastats log reader did not stop")
                benchmark = json.loads((run_dir / "benchmark.json").read_text())
                sample_count = count_measurement_samples(run_dir / "tegrastats.log", benchmark["measurement_start_epoch_ms"], benchmark["measurement_end_epoch_ms"])
                row["tegrastats_samples_during_inference"] = sample_count
                if not sample_count:
                    raise RuntimeError("No tegrastats samples fell inside the measured inference window; shorten --interval-ms or check the log")
                row.update(calculate_metrics(run_dir / "raw", images, args.labels, args.family, args.confidence, args.nms_iou, args.recall_confidence, args.categories))
                row.update({"inference_mean_ms": benchmark["inference_mean_ms"], "latency_mean_ms_including_serialization": benchmark["latency_mean_ms"], "latency_p50_ms_including_serialization": benchmark["latency_p50_ms"], "latency_p95_ms_including_serialization": benchmark["latency_p95_ms"], "status": "completed"})
                completed_rows.append(row.copy())
            except Exception as exc:
                row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                any_failed = True
            writer.writerow(row)
            csv_file.flush()
            print(f"Run {repeat}/{args.repeats}: {row['status']} {row.get('error', '')}", flush=True)
    summary = {"model": str(Path(args.onnx).resolve()), "completed_runs": len(completed_rows), "requested_runs": args.repeats}
    for metric in ("map50", "map50_95", "recall_iou50_conf", "inference_mean_ms", "latency_mean_ms_including_serialization"):
        values = [row[metric] for row in completed_rows]
        summary[f"{metric}_mean"] = float(np.mean(values)) if values else None
        summary[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
    with (output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary.keys())
        writer.writeheader()
        writer.writerow(summary)
    if any_failed:
        raise RuntimeError(f"One or more runs failed; inspect {output / 'results.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--family", choices=("yolo", "faster_rcnn"), required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--runner", default="build/jetson/jetson_benchmark")
    parser.add_argument("--output", required=True, help="New directory for this model's results")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--interval-ms", type=int, default=1000)
    parser.add_argument("--confidence", type=float, default=0.001, help="Minimum score retained for AP")
    parser.add_argument("--nms-iou", type=float, default=0.7)
    parser.add_argument("--recall-confidence", type=float, default=0.25)
    parser.add_argument("--categories", nargs="+", default=["person", "bicycle", "vehicle", "dog"])
    args = parser.parse_args()
    if args.repeats < 1 or args.warmup < 0 or args.interval_ms < 1 or not (0 <= args.confidence <= args.recall_confidence <= 1) or not (0 < args.nms_iou <= 1):
        parser.error("Invalid repeat count, warmup, interval or thresholds")
    run(args)


if __name__ == "__main__":
    main()
