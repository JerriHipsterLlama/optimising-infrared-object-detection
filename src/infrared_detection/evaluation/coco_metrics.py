"""COCO bounding-box evaluation for TorchVision detection models."""

from contextlib import redirect_stdout
from io import StringIO

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.ops import box_iou


def compute_detection_metrics(predictions, targets, iou_threshold=0.5,
                              conf_threshold=0.25, num_classes=5):
    """Return COCO AP and fixed-threshold precision/recall for aligned images.

    AP uses every detection returned by the model, as in TorchVision's COCO
    reference. ``conf_threshold`` affects only the displayed precision/recall.
    TorchVision's own score threshold and detections-per-image limit still apply.
    """
    if len(predictions) != len(targets):
        raise ValueError("Predictions and targets must have the same length")

    images = [{"id": image_id} for image_id in range(len(targets))]
    categories = [{"id": class_id, "name": str(class_id)}
                  for class_id in range(1, num_classes)]
    annotations = []
    detections = []
    annotation_id = 1
    class_counts = {class_id: 0 for class_id in range(1, num_classes)}

    for image_id, (prediction, target) in enumerate(zip(predictions, targets)):
        for box, label in zip(target["boxes"].detach().cpu().tolist(),
                              target["labels"].detach().cpu().tolist()):
            x1, y1, x2, y2 = box
            width, height = x2 - x1, y2 - y1
            annotations.append({
                "id": annotation_id, "image_id": image_id, "category_id": int(label),
                "bbox": [x1, y1, width, height], "area": width * height,
                "iscrowd": 0,
            })
            class_counts[int(label)] += 1
            annotation_id += 1

        for box, label, score in zip(
            prediction["boxes"].detach().cpu().tolist(),
            prediction["labels"].detach().cpu().tolist(),
            prediction["scores"].detach().cpu().tolist(),
        ):
            x1, y1, x2, y2 = box
            detections.append({
                "image_id": image_id, "category_id": int(label),
                "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(score),
            })

    coco_gt = COCO()
    coco_gt.dataset = {"images": images, "annotations": annotations,
                       "categories": categories}
    with redirect_stdout(StringIO()):
        coco_gt.createIndex()
        if detections:
            coco_dt = coco_gt.loadRes(detections)
        else:
            coco_dt = COCO()
            coco_dt.dataset = {"images": images, "annotations": [],
                               "categories": categories}
            coco_dt.createIndex()
        evaluator = COCOeval(coco_gt, coco_dt, "bbox")
        evaluator.params.imgIds = list(range(len(images)))
        evaluator.params.catIds = list(range(1, num_classes))
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()

    precision, recall, class_metrics = _threshold_metrics(
        predictions, targets, iou_threshold, conf_threshold, class_counts
    )
    return {
        "precision": precision,
        "recall": recall,
        "mAP50": max(0.0, float(evaluator.stats[1])),
        "mAP50_95": max(0.0, float(evaluator.stats[0])),
        "class_metrics": class_metrics,
        "num_classes_present": sum(count > 0 for count in class_counts.values()),
    }


def _threshold_metrics(predictions, targets, iou_threshold, conf_threshold, class_counts):
    """Calculate descriptive P/R at a fixed confidence and IoU threshold."""
    class_totals = {class_id: [0, 0] for class_id in class_counts}
    for prediction, target in zip(predictions, targets):
        pred_boxes = prediction["boxes"].detach().cpu()
        pred_labels = prediction["labels"].detach().cpu()
        pred_scores = prediction["scores"].detach().cpu()
        gt_boxes = target["boxes"].detach().cpu()
        gt_labels = target["labels"].detach().cpu()
        for class_id in class_counts:
            pred_indices = torch.where((pred_labels == class_id) &
                                       (pred_scores >= conf_threshold))[0]
            pred_indices = pred_indices[torch.argsort(pred_scores[pred_indices], descending=True)]
            gt_indices = torch.where(gt_labels == class_id)[0]
            matched = set()
            for pred_index in pred_indices.tolist():
                if len(gt_indices) == 0:
                    continue
                ious = box_iou(pred_boxes[pred_index:pred_index + 1], gt_boxes[gt_indices])[0]
                best = int(torch.argmax(ious))
                if float(ious[best]) >= iou_threshold and best not in matched:
                    matched.add(best)
            class_totals[class_id][0] += len(matched)
            class_totals[class_id][1] += len(pred_indices)

    class_metrics = {}
    for class_id, gt_count in class_counts.items():
        if gt_count == 0:
            continue
        true_positives, prediction_count = class_totals[class_id]
        class_metrics[class_id] = {
            "precision": true_positives / prediction_count if prediction_count else 0.0,
            "recall": true_positives / gt_count,
        }
    if not class_metrics:
        return 0.0, 0.0, class_metrics
    return (float(np.mean([item["precision"] for item in class_metrics.values()])),
            float(np.mean([item["recall"] for item in class_metrics.values()])),
            class_metrics)
