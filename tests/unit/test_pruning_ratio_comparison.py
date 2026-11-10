import csv
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from infrared_detection.evaluation.pruning_ratio_comparison import (
    PruningRatioAdapters,
    _matching_export,
    load_comparison_config,
    run_pruning_ratio_comparison,
)
from infrared_detection.evaluation.cluster_pruning_workflow import load_pruning_config, planned_pruning_variants


def test_yolo_comparison_references_consolidated_pruning_exports():
    root = Path(__file__).resolve().parents[2]
    pruning = load_pruning_config(root / "configs/experiments/cluster_pruning_yolov8n_train3.yaml")
    comparison = load_comparison_config(root / "configs/experiments/optimal_pruning_ratio_yolov8n_val_repeats.yaml")
    variants = planned_pruning_variants(pruning)
    base = Path(pruning["experiment"]["output_dir"])

    assert len(variants) == 13
    assert pruning["export"]["onnx"] is True
    assert [candidate["ratio"] for candidate in comparison["candidates"]] == [
        variant["prune_ratio"] for variant in variants
    ]
    for candidate, variant in zip(comparison["candidates"], variants):
        stem = f"pruned_cluster8_ratio{variant['prune_ratio']:g}"
        folder = base / variant["variant_id"]
        assert candidate["checkpoint"] == str(folder / f"{stem}.pt").replace("\\", "/")
        assert candidate["onnx"] == str(folder / f"{stem}.onnx").replace("\\", "/")


def test_comparison_reuses_pruning_export_only_when_checkpoint_hash_matches(tmp_path):
    checkpoint = tmp_path / "pruned.pt"
    checkpoint.write_bytes(b"original")
    onnx = tmp_path / "pruned.onnx"
    onnx.write_bytes(b"export")
    Path(f"{onnx}.source.sha256").write_text(hashlib.sha256(b"original").hexdigest(), encoding="ascii")

    assert _matching_export(checkpoint, onnx)
    checkpoint.write_bytes(b"changed")
    assert not _matching_export(checkpoint, onnx)


def test_comparison_reuses_matching_onnx_and_records_missing_ratios(tmp_path):
    baseline_pt = tmp_path / "baseline.pt"
    baseline_pt.write_bytes(b"baseline checkpoint")
    baseline_onnx = tmp_path / "baseline" / "model.onnx"
    baseline_onnx.parent.mkdir()
    baseline_onnx.write_bytes(b"baseline onnx")
    (baseline_onnx.parent / "export-source.pt").write_bytes(baseline_pt.read_bytes())

    candidate_pt = tmp_path / "ratio-0.4" / "pruned.pt"
    candidate_pt.parent.mkdir()
    candidate_pt.write_bytes(b"pruned checkpoint")
    cached_onnx = tmp_path / "ratio-0.4" / "onnx" / "cluster-8-ratio-0.4-fp32" / "model.onnx"
    cached_onnx.parent.mkdir(parents=True)
    cached_onnx.write_bytes(b"cached onnx")
    (cached_onnx.parent / "export-source.pt").write_bytes(candidate_pt.read_bytes())

    output_dir = tmp_path / "results"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "model": {"cluster_size": 8},
                "baseline": {"checkpoint": str(baseline_pt), "onnx": str(baseline_onnx)},
                "candidates": [
                    {"ratio": 0.2, "checkpoint": str(tmp_path / "missing.pt")},
                    {"ratio": 0.4, "checkpoint": str(candidate_pt), "onnx": str(cached_onnx)},
                ],
                "evaluation": {
                    "dataset_yaml": str(tmp_path / "dataset.yaml"),
                    "split": "val",
                    "image_size": 352,
                    "device": "0",
                    "confidence": 0.25,
                    "iou": 0.6,
                    "warmup_runs": 2,
                    "measured_runs": 3,
                    "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
                },
                "experiment": {"output_dir": str(output_dir)},
            }
        ),
        encoding="utf-8",
    )

    exported = []

    def export(checkpoint, image_size, destination):
        exported.append(checkpoint)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"new onnx")
        return destination

    def evaluate(onnx_path, evaluation):
        if onnx_path == baseline_onnx:
            return {"map50": 0.8, "map50_95": 0.7, "precision": 0.9, "recall": 0.8}
        return {"map50": 0.75, "map50_95": 0.6, "precision": 0.85, "recall": 0.7}

    def benchmark(onnx_path, evaluation):
        return {"latency_mean_ms": 10.0, "latency_p50_ms": 9.0, "latency_p95_ms": 12.0, "fps": 1000 / 9}

    adapters = PruningRatioAdapters(export, evaluate, benchmark)
    rows = run_pruning_ratio_comparison(config_path, adapters=adapters)

    assert exported == []
    assert [row["status"] for row in rows] == ["completed", "missing_checkpoint", "completed"]
    assert rows[2]["onnx_path"] == str(cached_onnx.resolve())
    assert rows[2]["map50_95_delta"] == pytest.approx(-0.1)
    assert rows[2]["onnx_size_reduction_percent"] == pytest.approx(
        100 * (baseline_onnx.stat().st_size - cached_onnx.stat().st_size) / baseline_onnx.stat().st_size
    )

    with (output_dir / "results.csv").open(newline="", encoding="utf-8") as handle:
        saved = list(csv.DictReader(handle))
    assert [row["variant_id"] for row in saved] == ["baseline-fp32", "cluster-8-ratio-0.2-fp32", "cluster-8-ratio-0.4-fp32"]
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["rows"][1]["status"] == "missing_checkpoint"


def test_comparison_exports_baseline_onnx_from_checkpoint_when_missing(tmp_path):
    baseline_pt = tmp_path / "baseline.pt"
    baseline_pt.write_bytes(b"baseline checkpoint")
    baseline_onnx = tmp_path / "results" / "onnx" / "baseline-fp32" / "model.onnx"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "model": {"cluster_size": 8},
                "baseline": {"checkpoint": str(baseline_pt), "onnx": str(baseline_onnx)},
                "candidates": [],
                "evaluation": {
                    "dataset_yaml": str(tmp_path / "dataset.yaml"),
                    "image_size": 352,
                    "confidence": 0.25,
                    "iou": 0.6,
                },
                "experiment": {"output_dir": str(tmp_path / "results")},
            }
        ),
        encoding="utf-8",
    )
    exports = []

    def export(checkpoint, image_size, destination):
        exports.append(checkpoint)
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "export-source.pt").write_bytes(checkpoint.read_bytes())
        onnx = destination / "model.onnx"
        onnx.write_bytes(b"baseline onnx")
        return onnx

    adapters = PruningRatioAdapters(
        export,
        lambda *_: {"map50": 0.8, "map50_95": 0.7, "precision": 0.9, "recall": 0.8},
        lambda *_: {"latency_p50_ms": 10.0},
    )

    rows = run_pruning_ratio_comparison(config_path, adapters=adapters)

    assert exports == [baseline_pt]
    assert rows[0]["status"] == "completed"
    assert rows[0]["onnx_path"] == str(baseline_onnx.resolve())


def test_repeated_test_split_shuffles_every_candidate_and_records_order(tmp_path):
    checkpoints = [tmp_path / name / "model.pt" for name in ("baseline", "ratio-0.2", "ratio-0.3")]
    onnx_paths = [tmp_path / name / "model.onnx" for name in ("baseline", "ratio-0.2", "ratio-0.3")]
    for checkpoint, onnx in zip(checkpoints, onnx_paths):
        checkpoint.parent.mkdir()
        checkpoint.write_bytes(checkpoint.parent.name.encode())
        onnx.write_bytes(checkpoint.parent.name.encode())
        (onnx.parent / "export-source.pt").write_bytes(checkpoint.read_bytes())
    config_path = tmp_path / "config.yaml"
    output_dir = tmp_path / "results"
    config_path.write_text(yaml.safe_dump({
        "model": {"cluster_size": 8},
        "baseline": {"checkpoint": str(checkpoints[0]), "onnx": str(onnx_paths[0])},
        "candidates": [
            {"ratio": 0.2, "checkpoint": str(checkpoints[1]), "onnx": str(onnx_paths[1])},
            {"ratio": 0.3, "checkpoint": str(checkpoints[2]), "onnx": str(onnx_paths[2])},
        ],
        "evaluation": {"dataset_yaml": str(tmp_path / "dataset.yaml"), "split": "test", "image_size": 352,
                       "confidence": 0.25, "iou": 0.6, "rounds": 5, "shuffle_seed": 7},
        "experiment": {"output_dir": str(output_dir)},
    }), encoding="utf-8")
    calls = []

    def evaluate(path, evaluation):
        calls.append((path.parent.name, evaluation["split"]))
        return {"map50": 0.8, "map50_95": 0.7, "precision": 0.9, "recall": 0.8}

    adapters = PruningRatioAdapters(
        lambda *_: pytest.fail("Matching ONNX files should be reused"),
        evaluate,
        lambda *_: {"latency_p50_ms": 10.0},
    )
    rows = run_pruning_ratio_comparison(config_path, adapters=adapters)

    assert len(rows) == 15
    assert len(calls) == 15
    assert all(split == "test" for _, split in calls)
    for run in range(1, 6):
        round_rows = [row for row in rows if row["run"] == run]
        assert sorted(row["order"] for row in round_rows) == [1, 2, 3]
        assert {row["candidate_id"] for row in round_rows} == {"baseline", "cluster-8-ratio-0.2", "cluster-8-ratio-0.3"}
        assert {row["total"] for row in round_rows} == {3}
        assert all(row["status"] == "completed" for row in round_rows)
    assert len({tuple(row["candidate_id"] for row in rows if row["run"] == run) for run in range(1, 6)}) > 1
    with (output_dir / "results.csv").open(newline="", encoding="utf-8") as handle:
        saved = list(csv.DictReader(handle))
    assert {(row["run"], row["order"], row["total"]) for row in saved} == {
        (str(run), str(order), "3") for run in range(1, 6) for order in range(1, 4)
    }
    run_pruning_ratio_comparison(config_path, adapters=adapters)
    assert len(calls) == 15  # completed rounds resume without re-evaluation
