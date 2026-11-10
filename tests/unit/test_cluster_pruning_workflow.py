import json
import hashlib
from pathlib import Path

import torch
from torch import nn
import yaml

import infrared_detection.evaluation.cluster_pruning_workflow as cluster_pruning


class _TinyFasterRCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 16, 3, padding=1)
        self.next_layer = nn.Conv2d(16, 4, 1)

    def forward(self, images):
        return self.next_layer(self.stem(images[0].unsqueeze(0))).mean()


def test_cluster_pruning_writes_each_configured_pt_variant_without_onnx(tmp_path, monkeypatch):
    checkpoint = tmp_path / "baseline.pt"
    checkpoint.write_bytes(b"baseline")
    output_dir = tmp_path / "pruning"
    config_path = tmp_path / "pruning.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "model": {"checkpoint": str(checkpoint)},
                "pruning": {
                    "candidate_layers": ["model.8.cv2.conv"],
                    "cluster_size": 8,
                    "prune_ratios": [0.1, 0.2],
                    "allowed_map50_95_drop": 0.02,
                    "importance": "minimum_weight",
                },
                "experiment": {"output_dir": str(output_dir), "image_size": 352},
            }
        ),
        encoding="utf-8",
    )
    built = []

    def build(config, candidate_dir, ratio):
        assert config["model"]["checkpoint"] == str(checkpoint)
        candidate_dir.mkdir(parents=True)
        output = candidate_dir / "pruned.pt"
        output.write_bytes(f"ratio={ratio}".encode())
        (candidate_dir / "pruning_summary.json").write_text(
            json.dumps({"selected_ratio": ratio, "after": {"parameter_count": 10}}),
            encoding="utf-8",
        )
        built.append(ratio)
        return output

    monkeypatch.setattr(cluster_pruning, "build_pruned_checkpoint", build)

    rows = cluster_pruning.run_cluster_pruning(config_path)

    assert built == [0.1, 0.2]
    assert [row["status"] for row in rows] == ["completed", "completed"]
    assert [Path(row["checkpoint_path"]).name for row in rows] == ["pruned.pt", "pruned.pt"]
    assert (output_dir / "manifest.json").is_file()
    assert (output_dir / "results.csv").is_file()
    assert not list(output_dir.rglob("*.onnx"))


def test_faster_rcnn_cluster_pruning_reloads_with_fewer_filters(tmp_path, monkeypatch):
    checkpoint = tmp_path / "baseline.pt"
    torch.save({"screening_model": _TinyFasterRCNN()}, checkpoint)
    model_config = tmp_path / "model.yaml"
    model_config.write_text("model:\n  backbone: resnet34\n", encoding="utf-8")
    config = {
        "model": {"architecture": "faster_rcnn_resnet34", "checkpoint": str(checkpoint), "config": str(model_config)},
        "data": {"dataset_root": str(tmp_path)},
        "runtime": {"device": "cpu"},
        "pruning": {"candidate_layers": ["stem"], "cluster_size": 8, "prune_ratios": [0.5],
                    "allowed_map50_95_drop": 1.0, "importance": "minimum_weight"},
        "experiment": {"image_size": 8, "output_dir": str(tmp_path / "out")},
    }
    monkeypatch.setattr(
        cluster_pruning, "_load_faster_rcnn_checkpoint",
        lambda path, _: torch.load(path, map_location="cpu", weights_only=False)["screening_model"],
        raising=False,
    )
    monkeypatch.setattr(
        cluster_pruning, "_load_yolo_checkpoint",
        lambda _: (_ for _ in ()).throw(AssertionError("YOLO loader must not be used")),
    )

    output = cluster_pruning.build_pruned_checkpoint(config, tmp_path / "out", 0.5)

    saved = torch.load(output, map_location="cpu", weights_only=False)["screening_model"]
    assert saved.stem.weight.shape[0] == 8
    assert saved.next_layer.weight.shape[1] == 8
    assert torch.isfinite(saved([torch.zeros(3, 8, 8)]))
    summary = json.loads((output.parent / "pruning_summary.json").read_text(encoding="utf-8"))
    assert len(summary["prune_indices"]["stem"]) == 8
    assert summary["after"]["parameter_count"] < summary["before"]["parameter_count"]


def test_ratio_variants_do_not_require_accuracy_drop_and_have_distinct_names(tmp_path, monkeypatch):
    checkpoint = tmp_path / "baseline.pt"
    checkpoint.write_bytes(b"baseline")
    config_path = tmp_path / "pruning.yaml"
    config_path.write_text(yaml.safe_dump({
        "model": {"checkpoint": str(checkpoint), "architecture": "faster_rcnn_resnet34"},
        "pruning": {"candidate_layers": ["backbone.body.layer2.3.conv1"], "cluster_size": 8,
                    "prune_ratios": [0.2, 0.225], "importance": "minimum_weight"},
        "experiment": {"output_dir": str(tmp_path / "outputs"), "image_size": 336},
    }), encoding="utf-8")

    def build(config, candidate_dir, ratio):
        candidate_dir.mkdir(parents=True)
        checkpoint_path = candidate_dir / f"pruned_cluster8_ratio{ratio:g}.pt"
        checkpoint_path.write_bytes(b"pruned")
        return checkpoint_path

    rows = cluster_pruning.run_cluster_pruning(config_path, build_checkpoint=build)

    assert [row["status"] for row in rows] == ["completed", "completed"]
    assert [Path(row["checkpoint_path"]).name for row in rows] == [
        "pruned_cluster8_ratio0.2.pt", "pruned_cluster8_ratio0.225.pt",
    ]
    assert all("allowed_map50_95_drop" not in row for row in rows)


def test_optional_onnx_export_uses_matching_ratio_postfix(tmp_path):
    checkpoint = tmp_path / "baseline.pt"
    checkpoint.write_bytes(b"baseline")
    config_path = tmp_path / "pruning.yaml"
    config_path.write_text(yaml.safe_dump({
        "model": {"checkpoint": str(checkpoint), "architecture": "faster_rcnn_resnet34"},
        "pruning": {"candidate_layers": ["backbone.body.layer2.3.conv1"], "cluster_size": 8,
                    "prune_ratios": [0.2, 0.225], "importance": "minimum_weight"},
        "export": {"onnx": True},
        "experiment": {"output_dir": str(tmp_path / "outputs"), "image_size": 336},
    }), encoding="utf-8")

    def build(config, candidate_dir, ratio):
        candidate_dir.mkdir(parents=True)
        path = candidate_dir / f"pruned_cluster8_ratio{ratio:g}.pt"
        path.write_bytes(b"pruned")
        return path

    def export(checkpoint_path, config):
        path = checkpoint_path.with_suffix(".onnx")
        path.write_bytes(b"onnx")
        return path

    rows = cluster_pruning.run_cluster_pruning(config_path, build_checkpoint=build, export_checkpoint=export)

    assert [row["status"] for row in rows] == ["completed", "completed"]
    assert [Path(row["onnx_path"]).name for row in rows] == [
        "pruned_cluster8_ratio0.2.onnx", "pruned_cluster8_ratio0.225.onnx",
    ]


def test_pruning_export_records_source_checkpoint_hash(tmp_path, monkeypatch):
    checkpoint = tmp_path / "pruned_cluster8_ratio0.2.pt"
    checkpoint.write_bytes(b"checkpoint")
    monkeypatch.setattr(cluster_pruning, "_load_faster_rcnn_checkpoint", lambda *_: nn.Conv2d(3, 4, 1))
    monkeypatch.setattr(torch.onnx, "export", lambda _model, _dummy, output, **_kwargs: Path(output).write_bytes(b"onnx"))

    output = cluster_pruning.export_pruned_checkpoint(checkpoint, {
        "model": {"architecture": "faster_rcnn_resnet34"}, "experiment": {"image_size": 8},
    })

    assert output.read_bytes() == b"onnx"
    assert Path(f"{output}.source.sha256").read_text(encoding="ascii") == hashlib.sha256(b"checkpoint").hexdigest()
