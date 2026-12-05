"""COCO evaluation checks for Faster R-CNN validation."""

import pytest
import torch

from infrared_detection.models.faster_rcnn.training import compute_detection_metrics


def _target(x):
    return {"boxes": torch.tensor([[x, 0, x + 10, 10]], dtype=torch.float32),
            "labels": torch.tensor([1])}


def _prediction(x=None, score=None):
    if x is None:
        return {"boxes": torch.empty((0, 4)), "labels": torch.empty(0, dtype=torch.int64),
                "scores": torch.empty(0)}
    return {"boxes": torch.tensor([[x, 0, x + 10, 10]], dtype=torch.float32),
            "labels": torch.tensor([1]), "scores": torch.tensor([score])}


def test_coco_ap_uses_101_recall_points():
    metrics = compute_detection_metrics(
        [_prediction(0, 0.9), _prediction()], [_target(0), _target(20)], num_classes=2
    )

    assert metrics["mAP50"] == pytest.approx(51 / 101)
    assert metrics["mAP50_95"] == pytest.approx(51 / 101)


def test_ap_keeps_detections_below_display_confidence_threshold():
    metrics = compute_detection_metrics(
        [_prediction(0, 0.9), _prediction(20, 0.1)],
        [_target(0), _target(20)], conf_threshold=0.25, num_classes=2
    )

    assert metrics["mAP50"] == pytest.approx(1.0)
    assert metrics["mAP50_95"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(0.5)


def test_coco_ap_with_no_detections_is_zero():
    metrics = compute_detection_metrics([_prediction()], [_target(0)], num_classes=2)

    assert metrics["mAP50"] == 0.0
    assert metrics["mAP50_95"] == 0.0
