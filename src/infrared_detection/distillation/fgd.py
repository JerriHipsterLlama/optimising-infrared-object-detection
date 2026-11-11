"""Focal and Global Distillation losses for detector feature maps."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


FGD_DEFAULT_WEIGHTS = {
    "yolov8": {
        "alpha_fgd": 1.6e-3,
        "beta_fgd": 8e-4,
        "gamma_fgd": 8e-3,
        "lambda_fgd": 8e-6,
    },
    "faster_rcnn": {
        "alpha_fgd": 5e-5,
        "beta_fgd": 2.5e-5,
        "gamma_fgd": 5e-5,
        "lambda_fgd": 5e-7,
    },
}


def fgd_loss_options(family: str, config: dict) -> dict[str, float]:
    """Resolve paper defaults and optional YAML overrides for one detector family."""

    if family not in FGD_DEFAULT_WEIGHTS:
        raise ValueError(f"Unsupported FGD detector family: {family}")
    options = {"temp": float(config.get("temperature", 0.5))}
    options.update(FGD_DEFAULT_WEIGHTS[family])
    options.update(config.get("weights", {}))
    return options


def resolve_teacher_checkpoint(config: dict, repo_root: str | Path) -> Path:
    """Resolve and validate the teacher checkpoint configured for an FGD run."""

    checkpoint = config.get("teacher_checkpoint")
    if not checkpoint:
        raise ValueError(
            "FGD is enabled but distillation.teacher_checkpoint is not configured."
        )
    path = Path(checkpoint)
    if not path.is_absolute():
        path = Path(repo_root) / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"FGD teacher checkpoint does not exist: {path}")
    return path


def build_fgd_masks(
    features: torch.Tensor,
    gt_bboxes: Sequence[torch.Tensor],
    image_shapes: Sequence[tuple[int, int]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build instance-scaled foreground and normalized background masks.

    Boxes use pixel ``(x1, y1, x2, y2)`` coordinates in each image shape.
    Overlapping boxes retain the larger inverse-area weight, as in the FGD code.
    """

    if features.ndim != 4:
        raise ValueError("FGD features must have shape (batch, channels, height, width).")
    batch_size, _, height, width = features.shape
    if len(gt_bboxes) != batch_size or len(image_shapes) != batch_size:
        raise ValueError("FGD boxes and image shapes must match the feature batch size.")

    foreground = torch.zeros(
        (batch_size, height, width), device=features.device, dtype=torch.float32
    )
    background = torch.ones_like(foreground)

    grid_y = torch.arange(height, device=features.device).view(1, height, 1)
    grid_x = torch.arange(width, device=features.device).view(1, 1, width)
    for batch_index, (boxes, image_shape) in enumerate(zip(gt_bboxes, image_shapes)):
        image_height, image_width = int(image_shape[0]), int(image_shape[1])
        if image_height <= 0 or image_width <= 0:
            raise ValueError("FGD image dimensions must be positive.")
        boxes = torch.as_tensor(boxes, device=features.device, dtype=torch.float32).reshape(-1, 4)
        if boxes.numel():
            x1, y1, x2, y2 = boxes.unbind(dim=1)
            valid = (
                torch.isfinite(boxes).all(dim=1)
                & (x2 >= 0)
                & (y2 >= 0)
                & (x1 <= image_width)
                & (y1 <= image_height)
                & (x2 >= x1)
                & (y2 >= y1)
            )
            x1, y1, x2, y2 = (coordinate[valid] for coordinate in (x1, y1, x2, y2))
            if x1.numel():
                left = torch.floor(x1 / image_width * width).long().clamp(0, width - 1)
                right = torch.ceil(x2 / image_width * width).long().clamp(0, width - 1)
                top = torch.floor(y1 / image_height * height).long().clamp(0, height - 1)
                bottom = torch.ceil(y2 / image_height * height).long().clamp(0, height - 1)
                inside = (
                    (grid_x >= left[:, None, None])
                    & (grid_x <= right[:, None, None])
                    & (grid_y >= top[:, None, None])
                    & (grid_y <= bottom[:, None, None])
                )
                area = (bottom - top + 1) * (right - left + 1)
                weights = area.float().reciprocal()[:, None, None]
                foreground[batch_index] = torch.where(inside, weights, 0).amax(dim=0)

        background[batch_index] = (foreground[batch_index] == 0).float()
        background[batch_index] /= background[batch_index].sum().clamp_min(1)

    return foreground, background


class FGDFeatureLoss(nn.Module):
    """Per-level FGD objective: focal features, attention masks, and GC relation."""

    def __init__(
        self,
        student_channels: int,
        teacher_channels: int,
        temp: float = 0.5,
        alpha_fgd: float = 0.001,
        beta_fgd: float = 0.0005,
        gamma_fgd: float = 0.001,
        lambda_fgd: float = 0.000005,
    ) -> None:
        super().__init__()
        if student_channels <= 0 or teacher_channels <= 0 or temp <= 0:
            raise ValueError("FGD channel counts and temperature must be positive.")

        self.temp = temp
        self.alpha_fgd = alpha_fgd
        self.beta_fgd = beta_fgd
        self.gamma_fgd = gamma_fgd
        self.lambda_fgd = lambda_fgd
        self.align = (
            nn.Conv2d(student_channels, teacher_channels, kernel_size=1)
            if student_channels != teacher_channels
            else None
        )

        self.conv_mask_s = nn.Conv2d(teacher_channels, 1, kernel_size=1)
        self.conv_mask_t = nn.Conv2d(teacher_channels, 1, kernel_size=1)
        self.channel_add_conv_s = self._context_projection(teacher_channels)
        self.channel_add_conv_t = self._context_projection(teacher_channels)
        nn.init.kaiming_normal_(self.conv_mask_s.weight, mode="fan_in")
        nn.init.kaiming_normal_(self.conv_mask_t.weight, mode="fan_in")
        nn.init.zeros_(self.channel_add_conv_s[-1].weight)
        nn.init.zeros_(self.channel_add_conv_s[-1].bias)
        nn.init.zeros_(self.channel_add_conv_t[-1].weight)
        nn.init.zeros_(self.channel_add_conv_t[-1].bias)

    @staticmethod
    def _context_projection(channels: int) -> nn.Sequential:
        hidden_channels = max(channels // 2, 1)
        return nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1),
            nn.LayerNorm([hidden_channels, 1, 1]),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, kernel_size=1),
        )

    def forward(
        self,
        student: torch.Tensor,
        teacher: torch.Tensor,
        gt_bboxes: Sequence[torch.Tensor],
        image_shapes: Sequence[tuple[int, int]],
    ) -> torch.Tensor:
        if student.ndim != 4 or teacher.ndim != 4:
            raise ValueError("FGD feature maps must have shape (batch, channels, height, width).")
        if student.shape[0] != teacher.shape[0] or student.shape[-2:] != teacher.shape[-2:]:
            raise ValueError("Teacher and student FGD feature maps must share batch and spatial sizes.")
        if self.align is not None:
            student = self.align(student)
        if student.shape[1] != teacher.shape[1]:
            raise ValueError("FGD teacher/student channels do not match the configured adapters.")

        teacher = teacher.detach()
        batch_size, channels, height, width = student.shape
        spatial_s, channel_s = self._attention(student)
        spatial_t, channel_t = self._attention(teacher)
        foreground, background = build_fgd_masks(teacher, gt_bboxes, image_shapes)

        spatial_weight = spatial_t.unsqueeze(1).sqrt()
        channel_weight = channel_t[:, :, None, None].sqrt()
        teacher_weighted = teacher * spatial_weight * channel_weight
        student_weighted = student * spatial_weight * channel_weight
        fg_weight = foreground.unsqueeze(1).sqrt()
        bg_weight = background.unsqueeze(1).sqrt()
        fg_loss = F.mse_loss(student_weighted * fg_weight, teacher_weighted * fg_weight, reduction="sum") / batch_size
        bg_loss = F.mse_loss(student_weighted * bg_weight, teacher_weighted * bg_weight, reduction="sum") / batch_size

        mask_loss = (
            (channel_s - channel_t).abs().sum() / batch_size
            + (spatial_s - spatial_t).abs().sum() / batch_size
        )
        relation_loss = self._relation_loss(student, teacher) / batch_size
        return (
            self.alpha_fgd * fg_loss
            + self.beta_fgd * bg_loss
            + self.gamma_fgd * mask_loss
            + self.lambda_fgd * relation_loss
        )

    def _attention(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, channels, height, width = features.shape
        absolute = features.abs()
        spatial_map = absolute.mean(dim=1)
        spatial = height * width * F.softmax(
            (spatial_map / self.temp).flatten(1), dim=1
        ).reshape(batch_size, height, width)
        channel_map = absolute.mean(dim=(2, 3))
        channel = channels * F.softmax(channel_map / self.temp, dim=1)
        return spatial, channel

    def _spatial_pool(self, features: torch.Tensor, mask_layer: nn.Module) -> torch.Tensor:
        batch_size, channels, height, width = features.shape
        attention = F.softmax(mask_layer(features).reshape(batch_size, 1, height * width), dim=2)
        context = torch.matmul(
            features.reshape(batch_size, channels, height * width).unsqueeze(1),
            attention.unsqueeze(-1),
        )
        return context.reshape(batch_size, channels, 1, 1)

    def _relation_loss(self, student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
        context_s = self._spatial_pool(student, self.conv_mask_s)
        context_t = self._spatial_pool(teacher, self.conv_mask_t)
        output_s = student + self.channel_add_conv_s(context_s)
        output_t = teacher + self.channel_add_conv_t(context_t)
        return F.mse_loss(output_s, output_t, reduction="sum")


class FGDPyramidLoss(nn.Module):
    """Apply the same FGD objective independently to corresponding pyramid levels."""

    def __init__(
        self,
        student_channels: Sequence[int],
        teacher_channels: Sequence[int],
        **loss_options: float,
    ) -> None:
        super().__init__()
        if len(student_channels) != len(teacher_channels) or not student_channels:
            raise ValueError("FGD needs matching, non-empty teacher and student feature levels.")
        self.losses = nn.ModuleList(
            FGDFeatureLoss(student, teacher, **loss_options)
            for student, teacher in zip(student_channels, teacher_channels)
        )

    def forward(
        self,
        student_features: Mapping | Sequence[torch.Tensor],
        teacher_features: Mapping | Sequence[torch.Tensor],
        gt_bboxes: Sequence[torch.Tensor],
        image_shapes: Sequence[tuple[int, int]],
    ) -> torch.Tensor:
        if isinstance(student_features, Mapping) and isinstance(teacher_features, Mapping):
            keys = [key for key in student_features if key in teacher_features and key != "pool"]
            student_levels = [student_features[key] for key in keys]
            teacher_levels = [teacher_features[key] for key in keys]
        elif isinstance(student_features, (tuple, list)) and isinstance(teacher_features, (tuple, list)):
            student_levels, teacher_levels = list(student_features), list(teacher_features)
        else:
            raise TypeError("FGD feature pyramids must both be mappings or both be sequences.")

        if len(student_levels) != len(self.losses) or len(teacher_levels) != len(self.losses):
            raise ValueError("The captured FGD levels do not match the configured loss modules.")
        return torch.stack(
            [
                loss(student, teacher, gt_bboxes, image_shapes)
                for loss, student, teacher in zip(self.losses, student_levels, teacher_levels)
            ]
        ).sum()
