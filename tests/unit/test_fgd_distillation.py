import logging
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml
from torch import nn

from infrared_detection.distillation.fgd import (
    FGDFeatureLoss,
    FGDPyramidLoss,
    build_fgd_masks,
    fgd_loss_options,
)
from infrared_detection.models.faster_rcnn.training import (
    _build_faster_rcnn_teacher,
    build_faster_rcnn_model,
    register_fgd_feature_hooks,
    train_epoch,
)
from infrared_detection.models.yolov8.training import FGDDetectionModel
from infrared_detection.models.yolov8 import training as yolov8_training
from ultralytics.nn.tasks import DetectionModel
from ultralytics.cfg import get_cfg


def test_fgd_masks_weight_small_objects_and_normalize_background():
    features = torch.zeros(1, 2, 4, 4)
    boxes = [torch.tensor([[1.0, 1.0, 3.0, 3.0], [1.0, 1.0, 2.0, 2.0]])]

    foreground, background = build_fgd_masks(features, boxes, [(4, 4)])

    assert foreground.shape == background.shape == (1, 4, 4)
    assert foreground[0, 1, 1].item() == 0.25
    assert torch.isclose(foreground[0, 3, 3], torch.tensor(1 / 9))
    assert background[0, 1, 1].item() == 0
    assert torch.isclose(background.sum(), torch.tensor(1.0))


def test_fgd_empty_targets_produce_uniform_background_mask():
    features = torch.zeros(1, 2, 4, 4)

    foreground, background = build_fgd_masks(
        features, [torch.empty(0, 4)], [(4, 4)]
    )

    assert torch.count_nonzero(foreground) == 0
    assert torch.allclose(background, torch.full_like(background, 1 / 16))


def test_detector_families_use_the_paper_fgd_defaults():
    assert fgd_loss_options("yolov8", {}) == {
        "temp": 0.5,
        "alpha_fgd": 1.6e-3,
        "beta_fgd": 8e-4,
        "gamma_fgd": 8e-3,
        "lambda_fgd": 8e-6,
    }
    assert fgd_loss_options("faster_rcnn", {}) == {
        "temp": 0.5,
        "alpha_fgd": 5e-5,
        "beta_fgd": 2.5e-5,
        "gamma_fgd": 5e-5,
        "lambda_fgd": 5e-7,
    }


def test_fgd_weights_can_only_be_overridden_in_yaml():
    options = fgd_loss_options(
        "yolov8", {"temperature": 0.7, "weights": {"alpha_fgd": 0.02}}
    )

    assert options["temp"] == 0.7
    assert options["alpha_fgd"] == 0.02
    assert options["beta_fgd"] == 8e-4


def test_student_configs_make_distillation_opt_in_with_paper_defaults():
    root = Path(__file__).resolve().parents[2]
    expected = {
        "configs/models/yolov8n.yaml": fgd_loss_options("yolov8", {}),
        "configs/models/faster_rcnn_resnet34.yaml": fgd_loss_options("faster_rcnn", {}),
    }

    for relative_path, expected_options in expected.items():
        config = yaml.safe_load((root / relative_path).read_text(encoding="utf-8"))
        distillation = config["distillation"]
        assert distillation["enabled"] is False
        assert distillation["teacher_checkpoint"] is None
        assert config["training"]["seed"] == 7
        assert distillation["temperature"] == expected_options["temp"]
        assert distillation["weights"] == {
            key: value for key, value in expected_options.items() if key != "temp"
        }


def test_faster_rcnn_training_adds_fgd_and_keeps_teacher_frozen():
    model_config = {
        "model": {
            "backbone": "resnet34",
            "pretrained": False,
            "min_size": 64,
            "max_size": 64,
            "trainable_layers": 5,
        }
    }
    teacher_config = {
        "model": {
            **model_config["model"],
            "backbone": "resnet50",
        }
    }
    student = build_faster_rcnn_model(5, model_config)
    teacher = build_faster_rcnn_model(5, teacher_config)
    register_fgd_feature_hooks(student)
    register_fgd_feature_hooks(teacher)
    teacher.eval().requires_grad_(False)
    fgd_loss = FGDPyramidLoss(
        [256] * 4,
        [256] * 4,
        **fgd_loss_options("faster_rcnn", {}),
    )
    optimizer = torch.optim.SGD(
        [*student.parameters(), *fgd_loss.parameters()], lr=1e-4
    )
    image = torch.rand(3, 64, 64)
    target = {
        "boxes": torch.tensor([[8.0, 8.0, 40.0, 40.0]]),
        "labels": torch.tensor([1]),
    }

    losses = train_epoch(
        student,
        [([image], [target])],
        optimizer,
        torch.device("cpu"),
        {"training": {"max_grad_norm": 10}, "logging": {"log_interval": 50}},
        0,
        logging.getLogger("fgd-test"),
        teacher_model=teacher,
        fgd_loss=fgd_loss,
    )

    assert losses["loss_fgd"] > 0
    assert losses["total_loss"] > losses["loss_fgd"]
    assert any(parameter.grad is not None for parameter in fgd_loss.parameters())
    assert any(parameter.grad is not None for parameter in student.parameters())
    assert all(parameter.grad is None for parameter in teacher.parameters())
    assert student.backbone._fgd_features is None
    assert teacher.backbone._fgd_features is None
    assert not student.backbone._fgd_capture_enabled
    assert not teacher.backbone._fgd_capture_enabled


def test_faster_rcnn_teacher_merges_ema_parameters_with_full_model_state(tmp_path, monkeypatch):
    model = nn.Linear(2, 1)
    base_state = {
        "weight": torch.full_like(model.weight, 2),
        "bias": torch.full_like(model.bias, 3),
    }
    ema_weight = torch.full_like(model.weight, 5)
    checkpoint_path = tmp_path / "teacher.pt"
    torch.save(
        {
            "model_state_dict": base_state,
            "ema_state_dict": {"shadow": {"weight": ema_weight}},
        },
        checkpoint_path,
    )
    monkeypatch.setattr(
        "infrared_detection.models.faster_rcnn.training.build_faster_rcnn_model",
        lambda *_: model,
    )

    teacher = _build_faster_rcnn_teacher(
        {"model": {}, "data": {"num_classes": 5}}, checkpoint_path, "cpu"
    )

    assert torch.equal(teacher.weight, ema_weight)
    assert torch.equal(teacher.bias, base_state["bias"])
    assert not any(parameter.requires_grad for parameter in teacher.parameters())


def test_yolov8_without_distillation_uses_existing_trainer_path(tmp_path, monkeypatch):
    config = yaml.safe_load(
        (Path(__file__).resolve().parents[2] / "configs/models/yolov8n.yaml").read_text(
            encoding="utf-8"
        )
    )
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    (dataset_dir / "camel.yaml").write_text("path: .\n", encoding="utf-8")
    config["data"]["dataset_path"] = str(dataset_dir)
    config["model"]["device"] = "cpu"
    config["checkpoint"]["resume_from"] = str(tmp_path / "checkpoints")
    config["export"]["onnx"] = False
    config["distillation"]["enabled"] = False
    config_path = tmp_path / "yolov8.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    captured = {}

    class ExistingYoloPath:
        def train(self, **options):
            captured.update(options)

    monkeypatch.setattr(yolov8_training, "YOLO", lambda *_: ExistingYoloPath())

    yolov8_training.train_yolov8(config_path=config_path, name="control")

    assert "trainer" not in captured
    assert captured["data"].endswith("camel.yaml")


def test_fgd_trainer_preserves_loaded_pruned_student_architecture(monkeypatch):
    student = DetectionModel("yolov8n.yaml", nc=4, ch=3, verbose=False)
    student.model[0].conv = nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1, bias=False)
    teacher = DetectionModel("yolov8n.yaml", nc=4, ch=3, verbose=False)
    trainer = yolov8_training.FGDDetectionTrainer.__new__(
        yolov8_training.FGDDetectionTrainer
    )
    trainer.data = {"nc": 4, "channels": 3}
    trainer.device = torch.device("cpu")
    trainer.teacher_checkpoint = Path("teacher.pt")
    trainer.distillation_config = {}
    monkeypatch.setattr(
        yolov8_training,
        "YOLO",
        lambda _: SimpleNamespace(model=teacher),
    )
    monkeypatch.setattr(
        FGDDetectionModel,
        "enable_distillation",
        lambda self, _teacher, _options: nn.Identity(),
    )

    result = trainer.get_model(cfg=student.yaml, weights=student, verbose=False)

    assert result is student
    assert result.model[0].conv.out_channels == 8


def test_faster_rcnn_without_distillation_keeps_detector_only_loss():
    class TinyDetector(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(1.0))

        def forward(self, _images, _targets):
            loss = self.weight.square()
            return {
                "loss_classifier": loss,
                "loss_box_reg": loss * 0,
                "loss_objectness": loss * 0,
                "loss_rpn_box_reg": loss * 0,
            }

    model = TinyDetector()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    losses = train_epoch(
        model,
        [([torch.rand(3, 8, 8)], [{"boxes": torch.tensor([[1.0, 1.0, 4.0, 4.0]])}])],
        optimizer,
        torch.device("cpu"),
        {"training": {}, "logging": {"log_interval": 50}},
        0,
        logging.getLogger("baseline-test"),
    )

    assert "loss_fgd" not in losses
    assert losses["total_loss"] > 0


def test_yolov8_training_adds_fgd_and_keeps_teacher_out_of_student_checkpoint():
    student = FGDDetectionModel("yolov8n.yaml", nc=4, ch=3, verbose=False)
    student.args = get_cfg()
    teacher = DetectionModel("yolov8n.yaml", nc=4, ch=3, verbose=False)
    fgd_loss = student.enable_distillation(
        teacher, fgd_loss_options("yolov8", {})
    )
    student.train()
    batch = {
        "img": torch.rand(2, 3, 64, 64),
        "cls": torch.tensor([[0.0], [1.0]]),
        "batch_idx": torch.tensor([[0.0], [1.0]]),
        "bboxes": torch.tensor([[0.5, 0.5, 0.4, 0.4], [0.5, 0.5, 0.3, 0.3]]),
    }

    total_loss, _ = student(batch)
    total_loss.sum().backward()

    assert torch.isfinite(total_loss).all()
    assert any(parameter.grad is not None for parameter in fgd_loss.parameters())
    assert any(parameter.grad is not None for parameter in student.parameters())
    assert all(parameter.grad is None for parameter in teacher.parameters())
    assert not any("fgd" in key or "teacher" in key for key in student.state_dict())
    ema_student = deepcopy(student)
    assert not hasattr(ema_student, "_fgd_teacher")
    assert not hasattr(ema_student, "_fgd_loss")
    student.eval()
    with torch.no_grad():
        student(torch.rand(1, 3, 64, 64))
    assert student.model[-1]._fgd_features is None
    assert not student.model[-1]._fgd_capture_enabled


def test_fgd_feature_loss_is_finite_and_backpropagates_to_student_and_loss_modules():
    student = torch.randn(2, 4, 4, 4, requires_grad=True)
    teacher = torch.randn(2, 6, 4, 4)
    loss_module = FGDFeatureLoss(4, 6)
    boxes = [torch.tensor([[1.0, 1.0, 3.0, 3.0]]), torch.empty(0, 4)]

    loss = loss_module(student, teacher, boxes, [(4, 4), (4, 4)])
    loss.backward()

    assert loss.ndim == 0 and torch.isfinite(loss)
    assert student.grad is not None and torch.count_nonzero(student.grad) > 0
    assert any(parameter.grad is not None for parameter in loss_module.parameters())
