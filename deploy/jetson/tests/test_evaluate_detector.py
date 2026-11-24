import importlib.util
import json
import io
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "evaluate_detector.py"
spec = importlib.util.spec_from_file_location("evaluate_detector", SCRIPT)
jetson = importlib.util.module_from_spec(spec)
spec.loader.exec_module(jetson)


def test_cli_uses_100ms_sampling_by_default(monkeypatch):
    captured = []
    monkeypatch.setattr(jetson, 'run', captured.append)
    monkeypatch.setattr(sys, 'argv', ['evaluate_detector.py', '--onnx', 'model.onnx', '--family', 'yolo', '--images', 'images', '--labels', 'labels', '--output', 'out'])
    jetson.main()
    assert captured[0].interval_ms == 100


def test_yolo_decode_keeps_classes_and_applies_class_aware_nms():
    output = np.zeros((1, 6, 3), dtype=np.float32)
    output[0, :4, :] = [[50, 50, 50], [50, 50, 50], [20, 20, 20], [20, 20, 20]]
    output[0, 4:, :] = [[0.9, 0.8, 0.0], [0.0, 0.0, 0.7]]
    detections = jetson.decode_yolo(output, 0.001, 0.7)
    assert len(detections) == 2
    assert {d["category_id"] for d in detections} == {0, 1}
    assert detections[0]["bbox"] == pytest.approx([40, 40, 20, 20])


def test_yolo_busy_class_does_not_hide_another_class():
    output = np.zeros((1, 6, 302), dtype=np.float32)
    output[0, 0, :] = np.arange(302) * 10
    output[0, 1, :] = 50
    output[0, 2:4, :] = 2
    output[0, 4, :301] = 0.9
    output[0, 5, 301] = 0.8
    result = jetson.decode_yolo(output, 0.001, 0.7)
    assert any(d["category_id"] == 1 for d in result)


def test_rcnn_decode_uses_tensor_types_for_unnamed_outputs():
    boxes = np.array([[1, 2, 11, 22]], dtype=np.float32)
    labels = np.array([2], dtype=np.int64)
    scores = np.array([0.8], dtype=np.float32)
    result = jetson.decode_rcnn([boxes, scores, labels], 0.001)
    assert result[0]["category_id"] == 1
    assert result[0]["bbox"] == pytest.approx([1, 2, 10, 20])


def test_dataset_fails_when_label_file_missing(tmp_path):
    images, labels = tmp_path / "images", tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    (images / "a.jpg").touch()
    with pytest.raises(ValueError, match="label"):
        jetson.validate_dataset(images, labels)


def test_metadata_requires_every_image_exactly_once(tmp_path):
    metadata = {"samples": [{"image": "a.jpg"}, {"image": "a.jpg"}]}
    with pytest.raises(ValueError, match="exactly once"):
        jetson.validate_samples(metadata, [Path("a.jpg"), Path("b.jpg")])


def test_dynamic_outputs_record_shape_per_sample():
    source = (SCRIPT.parent / "src" / "benchmark_runner.cpp").read_text()
    assert "setOutputAllocator" in source
    assert 'output_shapes' in source


def test_perfect_yolo_detection_has_perfect_coco_ap(tmp_path):
    pytest.importorskip("pycocotools")
    image = tmp_path / "a.jpg"
    image.touch()
    labels = tmp_path / "labels"
    labels.mkdir()
    (labels / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    raw = tmp_path / "raw"
    raw.mkdir()
    np.array([[[50], [50], [20], [20], [0.9]]], dtype=np.float32).tofile(raw / "prediction.bin")
    metadata = {"input_shape": [1, 3, 100, 100], "tensors": [{"dtype": "float32"}], "samples": [{"image": str(image), "outputs": ["prediction.bin"], "output_shapes": [[1, 5, 1]]}]}
    (raw / "metadata.json").write_text(json.dumps(metadata))
    result = jetson.calculate_metrics(raw, [image], labels, "yolo", 0.001, 0.7, 0.25, ["person"])
    assert result["map50"] == pytest.approx(1.0)
    assert result["map50_95"] == pytest.approx(1.0)
    assert result["recall_iou50_conf"] == pytest.approx(1.0)


def test_run_executes_five_full_passes_and_stops_each_monitor(tmp_path, monkeypatch):
    pytest.importorskip("pycocotools")
    images, labels = tmp_path / "images", tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    (images / "a.jpg").touch()
    (labels / "a.txt").write_text("")
    onnx, runner = tmp_path / "model.onnx", tmp_path / "runner"
    onnx.write_bytes(b"onnx")
    runner.write_bytes(b"runner")
    monitors, commands = [], []

    class Monitor:
        def __init__(self, command, stdout, stderr, **kwargs):
            self.running = True
            self.stdout = io.StringIO("RAM 100/1000 power sample\n")
            monitors.append(self)
        def poll(self):
            return None if self.running else 0
        def terminate(self):
            self.running = False
        def wait(self, timeout=None):
            return 0

    def build(model, engine):
        engine.write_bytes(b"engine")
        return ["trtexec"]

    def execute(command, **kwargs):
        commands.append(command)
        path = Path(command[command.index("--output-json") + 1])
        path.write_text(json.dumps({"inference_mean_ms": 1, "latency_mean_ms": 2, "latency_p50_ms": 2, "latency_p95_ms": 3, "measurement_start_epoch_ms": 0, "measurement_end_epoch_ms": 9999999999999}))

    monkeypatch.setattr(jetson, "build_engine", build)
    monkeypatch.setattr(jetson.shutil, "which", lambda _: "tegrastats")
    monkeypatch.setattr(jetson.platform, "platform", lambda: "test-platform")
    monkeypatch.setattr(jetson.subprocess, "Popen", Monitor)
    monkeypatch.setattr(jetson.subprocess, "run", execute)
    monkeypatch.setattr(jetson.time, "sleep", lambda _: None)
    monkeypatch.setattr(jetson, "calculate_metrics", lambda *a: {"map50": 0.5, "map50_95": 0.4, "recall_iou50_conf": 0.6, "recall_confidence": 0.25})
    output = tmp_path / "output"
    args = SimpleNamespace(images=images, labels=labels, onnx=onnx, runner=runner, output=output, family="yolo", repeats=5, warmup=20, interval_ms=1000, confidence=0.001, nms_iou=0.7, recall_confidence=0.25, categories=["person"])
    jetson.run(args)
    assert len(commands) == 5
    assert all(command[command.index("--iterations") + 1] == "1" for command in commands)
    assert len(monitors) == 5 and all(not monitor.running for monitor in monitors)
    assert len((output / "results.csv").read_text().splitlines()) == 6
    assert "completed_runs" in (output / "summary.csv").read_text()
    with pytest.raises(FileExistsError):
        jetson.run(args)


def test_empty_predictions_are_zero_not_a_crash(tmp_path):
    pytest.importorskip("pycocotools")
    image = tmp_path / "a.jpg"
    image.touch()
    labels, raw = tmp_path / "labels", tmp_path / "raw"
    labels.mkdir()
    raw.mkdir()
    (labels / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    np.array([[[50], [50], [20], [20], [0.0]]], dtype=np.float32).tofile(raw / "prediction.bin")
    metadata = {"input_shape": [1, 3, 100, 100], "tensors": [{"dtype": "float32"}], "samples": [{"image": str(image), "outputs": ["prediction.bin"], "output_shapes": [[1, 5, 1]]}]}
    (raw / "metadata.json").write_text(json.dumps(metadata))
    result = jetson.calculate_metrics(raw, [image], labels, "yolo", 0.001, 0.7, 0.25, ["person"])
    assert result["map50"] == 0
    assert result["recall_iou50_conf"] == 0


def test_power_samples_must_fall_inside_inference_window(tmp_path):
    log = tmp_path / "tegrastats.log"
    log.write_text("1000 RAM startup\n4000 RAM shutdown\n")
    assert jetson.count_measurement_samples(log, 2000, 3000) == 0
    log.write_text("1000 RAM startup\n2500 RAM measured\n")
    assert jetson.count_measurement_samples(log, 2000, 3000) == 1


def test_untyped_tensorrt_is_rejected(tmp_path, monkeypatch):
    onnx = pytest.importorskip("onnx")
    tensor = onnx.helper.make_tensor_value_info("images", onnx.TensorProto.FLOAT, [1, 3, 336, 336])
    graph = onnx.helper.make_graph([], "test", [tensor], [])
    model = tmp_path / "model.onnx"
    onnx.save(onnx.helper.make_model(graph), model)
    trtexec = tmp_path / "trtexec"
    trtexec.touch()
    monkeypatch.setattr(jetson.shutil, "which", lambda _: str(trtexec))
    monkeypatch.setattr(jetson.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="old version"))
    with pytest.raises(RuntimeError, match="strongly typed"):
        jetson.build_engine(model, tmp_path / "engine")
