"""
YOLOv8n Training Script for CAMEL Infrared Dataset

Usage:
    python apps/train.py yolov8 --config configs/models/yolov8.yaml
"""

import argparse
import random
from functools import partial
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
import yaml

from infrared_detection.common import load_config
from infrared_detection.distillation.fgd import (
    FGDPyramidLoss,
    fgd_loss_options,
    resolve_teacher_checkpoint,
)


REPO_ROOT = Path(__file__).resolve().parents[4]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".npy"}


def count_dataset_images(image_dir: str | Path) -> int:
    """Count unique image stems across supported image representations."""

    directory = Path(image_dir)
    stems = {
        path.stem
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    }
    return len(stems)


def resolve_dataset_yaml(dataset_yaml: str | Path, repo_root: Path = REPO_ROOT) -> Path:
    """Resolve a dataset YAML independently of the process working directory."""

    path = Path(dataset_yaml)
    resolved = path if path.is_absolute() else (repo_root / path)
    resolved = resolved.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {resolved}")
    return resolved


def resolve_training_device(device: str | int | None) -> str | int:
    """Validate an explicitly requested CUDA device instead of silently falling back."""

    if device is None:
        return 0 if torch.cuda.is_available() else "cpu"
    if isinstance(device, str) and device.lower() == "cpu":
        return "cpu"
    try:
        device_index = int(device)
    except (TypeError, ValueError) as exc:
        raise ValueError("Device must be 'cpu' or a CUDA device index such as 0.") from exc
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA device {device_index} requested, but this PyTorch installation has no CUDA support."
        )
    if device_index < 0 or device_index >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {device_index} is unavailable.")
    return device_index


def resolve_resume_checkpoint(checkpoint_dir: Path, name: str) -> Path:
    """Select the named run's last checkpoint for Ultralytics resume."""

    checkpoint = checkpoint_dir / name / "weights" / "last.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"No resumable YOLO checkpoint found: {checkpoint}")
    return checkpoint


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for repeatable experiments."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _capture_yolo_detect_features(module, inputs):
    if getattr(module, "_fgd_capture_enabled", False):
        module._fgd_features = tuple(inputs[0])


def yolo_boxes_from_batch(batch: dict) -> list[torch.Tensor]:
    """Convert Ultralytics normalized XYWH targets to per-image pixel XYXY boxes."""

    images = batch["img"]
    batch_size, _, height, width = images.shape
    boxes = [images.new_empty((0, 4)) for _ in range(batch_size)]
    normalized_boxes = batch["bboxes"]
    batch_indices = batch["batch_idx"].reshape(-1).long()
    if normalized_boxes.numel() == 0:
        return boxes

    for image_index in range(batch_size):
        selected = normalized_boxes[batch_indices == image_index]
        if selected.numel() == 0:
            continue
        centers_x, centers_y, box_widths, box_heights = selected.unbind(dim=1)
        boxes[image_index] = torch.stack(
            (
                (centers_x - box_widths / 2) * width,
                (centers_y - box_heights / 2) * height,
                (centers_x + box_widths / 2) * width,
                (centers_y + box_heights / 2) * height,
            ),
            dim=1,
        )
    return boxes


class FGDDetectionModel(DetectionModel):
    """YOLO detection model whose training loss adds the paper's FGD objective."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._install_fgd_capture_hook()

    def _install_fgd_capture_hook(self) -> None:
        self.model[-1]._fgd_capture_enabled = False
        self.model[-1].register_forward_pre_hook(_capture_yolo_detect_features)

    @classmethod
    def from_loaded_model(cls, model: DetectionModel) -> "FGDDetectionModel":
        """Enable FGD on the loaded graph without reconstructing its channel widths."""

        if not isinstance(model, DetectionModel):
            raise TypeError("FGD requires a loaded Ultralytics DetectionModel.")
        if not isinstance(model, cls):
            model.__class__ = cls
            model._install_fgd_capture_hook()
        return model

    def enable_distillation(self, teacher: DetectionModel, loss_options: dict) -> FGDPyramidLoss:
        teacher = teacher.to(next(self.parameters()).device).eval()
        teacher.requires_grad_(False)
        self.model[-1]._fgd_capture_enabled = True
        teacher.model[-1]._fgd_capture_enabled = True
        teacher.model[-1].register_forward_pre_hook(_capture_yolo_detect_features)

        was_training = self.training
        self.eval()
        dummy = torch.zeros(1, 3, 64, 64, device=next(self.parameters()).device)
        try:
            with torch.no_grad():
                self(dummy)
                teacher(dummy)
            student_features = self.model[-1]._fgd_features
            teacher_features = teacher.model[-1]._fgd_features
            if not student_features or not teacher_features:
                raise RuntimeError("Could not capture YOLO neck features for FGD.")
            fgd_loss = FGDPyramidLoss(
                [feature.shape[1] for feature in student_features],
                [feature.shape[1] for feature in teacher_features],
                **loss_options,
            ).to(dummy.device)
        finally:
            self.train(was_training)
            self.model[-1]._fgd_capture_enabled = False
            teacher.model[-1]._fgd_capture_enabled = False
            self.model[-1]._fgd_features = None
            teacher.model[-1]._fgd_features = None

        # Keep teacher and auxiliary loss outside the student module tree so the
        # optimizer and inference checkpoint contain only the intended student.
        object.__setattr__(self, "_fgd_teacher", teacher)
        object.__setattr__(self, "_fgd_loss", fgd_loss)
        return fgd_loss

    def __getstate__(self):
        state = super().__getstate__()
        state.pop("_fgd_teacher", None)
        state.pop("_fgd_loss", None)
        return state

    def loss(self, batch, preds=None):
        teacher = getattr(self, "_fgd_teacher", None)
        fgd_loss = getattr(self, "_fgd_loss", None)
        if not self.training or teacher is None or fgd_loss is None:
            return super().loss(batch, preds)

        student_head = self.model[-1]
        teacher_head = teacher.model[-1]
        student_head._fgd_capture_enabled = True
        teacher_head._fgd_capture_enabled = True
        try:
            detector_loss, loss_items = super().loss(batch, preds)
            with torch.no_grad():
                teacher(batch["img"])
            image_shape = batch["img"].shape[-2:]
            image_shapes = [image_shape] * batch["img"].shape[0]
            distillation_loss = fgd_loss(
                student_head._fgd_features,
                teacher_head._fgd_features,
                yolo_boxes_from_batch(batch),
                image_shapes,
            )
            return detector_loss + distillation_loss * batch["img"].shape[0], loss_items
        finally:
            student_head._fgd_capture_enabled = False
            teacher_head._fgd_capture_enabled = False
            student_head._fgd_features = None
            teacher_head._fgd_features = None


def _paper_step_lr_factor(epoch):
    return 0.1 ** sum(epoch >= milestone for milestone in (16, 22))


class PaperStepDetectionTrainer(DetectionTrainer):
    def __init__(self, *args, paper_step=False, **kwargs):
        self.paper_step = paper_step
        super().__init__(*args, **kwargs)

    def _setup_scheduler(self):
        if not self.paper_step:
            return super()._setup_scheduler()
        self.lf = _paper_step_lr_factor
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=self.lf)


class FGDDetectionTrainer(PaperStepDetectionTrainer):
    """Ultralytics trainer with an opt-in teacher and FGD auxiliary optimizer group."""

    def __init__(self, *args, distillation_config: dict, teacher_checkpoint: Path, **kwargs):
        self.distillation_config = distillation_config
        self.teacher_checkpoint = Path(teacher_checkpoint)
        self.teacher_model = None
        self.fgd_loss = None
        super().__init__(*args, **kwargs)
        metadata = {
            "teacher_checkpoint": str(self.teacher_checkpoint),
            "temperature": self.distillation_config.get("temperature", 0.5),
            "weights": fgd_loss_options("yolov8", self.distillation_config),
        }
        (self.save_dir / "distillation.yaml").write_text(
            yaml.safe_dump(metadata, sort_keys=False), encoding="utf-8"
        )

    def get_model(self, cfg=None, weights=None, verbose=True):
        if isinstance(weights, DetectionModel):
            student = FGDDetectionModel.from_loaded_model(weights)
        else:
            student = FGDDetectionModel(
                cfg,
                nc=self.data["nc"],
                ch=self.data.get("channels", 3),
                verbose=verbose,
            )
            if weights is not None:
                student.load(weights)
        student.to(self.device)

        self.teacher_model = YOLO(str(self.teacher_checkpoint)).model.to(self.device)
        self.teacher_model.eval().requires_grad_(False)
        self.fgd_loss = student.enable_distillation(
            self.teacher_model,
            fgd_loss_options("yolov8", self.distillation_config),
        )
        return student

    def build_optimizer(self, model, name="auto", lr=0.001, momentum=0.9, decay=1e-5, iterations=1e5):
        optimizer = super().build_optimizer(model, name, lr, momentum, decay, iterations)
        if self.fgd_loss is not None:
            parameters = [parameter for parameter in self.fgd_loss.parameters() if parameter.requires_grad]
            weight_group = next(
                group for group in optimizer.param_groups if group.get("param_group") == "weight"
            )
            fgd_group = {key: value for key, value in weight_group.items() if key != "params"}
            fgd_group.update(params=parameters, param_group="fgd")
            optimizer.add_param_group(fgd_group)
        return optimizer

    def optimizer_step(self):
        self.scaler.unscale_(self.optimizer)
        parameters = list(self.model.parameters())
        if self.fgd_loss is not None:
            parameters.extend(self.fgd_loss.parameters())
        torch.nn.utils.clip_grad_norm_(parameters, max_norm=10.0)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad()
        if self.ema:
            self.ema.update(self.model)

    def setup_model(self):
        resume_source = self.args.resume if isinstance(self.args.resume, (str, Path)) else self.model
        checkpoint_path = Path(resume_source) if isinstance(resume_source, (str, Path)) else None
        checkpoint = super().setup_model()
        if checkpoint and self.fgd_loss is not None:
            if checkpoint_path is None:
                raise ValueError("Could not identify the YOLO checkpoint used to resume FGD.")
            stem = checkpoint_path.stem
            if stem in {"last", "best"}:
                auxiliary_path = self.wdir / f"fgd_{stem}.pt"
            elif stem.startswith("epoch"):
                auxiliary_path = self.wdir / f"fgd_{stem}.pt"
            else:
                raise ValueError(f"Unsupported checkpoint for FGD resume: {checkpoint_path}")
            auxiliary = torch.load(auxiliary_path, map_location=self.device, weights_only=True)
            if auxiliary.get("epoch") != checkpoint.get("epoch"):
                raise ValueError("FGD auxiliary state does not match the YOLO resume checkpoint.")
            self.fgd_loss.load_state_dict(auxiliary["state_dict"])
        return checkpoint

    def save_model(self):
        super().save_model()
        if self.fgd_loss is None:
            return

        state = {"epoch": self.epoch, "state_dict": self.fgd_loss.state_dict()}

        def save_auxiliary(path: Path) -> None:
            temporary_path = path.with_suffix(path.suffix + ".tmp")
            torch.save(state, temporary_path)
            temporary_path.replace(path)

        save_auxiliary(self.wdir / "fgd_last.pt")
        if self.best_fitness == self.fitness:
            save_auxiliary(self.wdir / "fgd_best.pt")
        if self.save_period > 0 and self.epoch % self.save_period == 0:
            save_auxiliary(self.wdir / f"fgd_epoch{self.epoch}.pt")

def train_yolov8(
    epochs: int = None,
    batch_size: int = None,
    img_size: int = None,
    resume: bool = False,
    config_path: str = 'configs/models/yolov8.yaml',
    device: str | int | None = None,
    seed: int | None = None,
    data: str | Path | None = None,
    project: str | Path | None = None,
    name: str = "train",
    dry_run: bool = False,
) -> Path:
    """
    Train YOLOv8n on CAMEL infrared dataset.

    Args:
        epochs (int): Number of epochs. If None, uses config value.
        batch_size (int): Batch size. If None, uses config value.
        img_size (int): Image size. If None, uses config value.
        resume (bool): Resume from last training. Default: False
        config_path (str): Path to config YAML file
    """
    config_path = str(resolve_dataset_yaml(config_path, REPO_ROOT)) if not Path(config_path).is_absolute() else config_path
    config = load_config(config_path)
    distillation_config = config.get("distillation", {})
    distillation_enabled = bool(distillation_config.get("enabled", False))
    teacher_checkpoint_path = (
        resolve_teacher_checkpoint(distillation_config, REPO_ROOT)
        if distillation_enabled
        else None
    )

    # Override config with CLI args if provided
    epochs = config['training']['epochs'] if epochs is None else epochs
    batch_size = config['training']['batch_size'] if batch_size is None else batch_size
    img_size = config['model']['img_size'] if img_size is None else img_size
    resolved_device = resolve_training_device(config['model']['device'] if device is None else device)
    resolved_seed = config.get('training', {}).get('seed', 7) if seed is None else seed
    seed_everything(int(resolved_seed))

    # Setup absolute checkpoint directory to avoid runs/detect/ prefix
    checkpoint_dir = (Path(project).resolve() if project is not None else Path(config['checkpoint']['resume_from']).resolve())

    # Dataset path
    dataset_yaml = resolve_dataset_yaml(
        data if data is not None else Path(config['data']['dataset_path']) / 'camel.yaml',
        REPO_ROOT,
    )

    if not dataset_yaml.exists():
        raise FileNotFoundError(
            f"Dataset YAML not found: {dataset_yaml}\n"
            f"Make sure you have data/camel/camel.yaml configured"
        )

    # Verify dataset integrity - count images and labels
    dataset_root = Path(config['data']['dataset_path'])
    train_images_dir = dataset_root / 'images' / 'train'
    train_labels_dir = dataset_root / 'labels' / 'train'
    val_images_dir = dataset_root / 'images' / 'val'
    val_labels_dir = dataset_root / 'labels' / 'val'

    # Count files
    train_images_count = count_dataset_images(train_images_dir) if train_images_dir.exists() else 0
    train_labels = list(train_labels_dir.glob('*.txt')) if train_labels_dir.exists() else []
    val_images_count = count_dataset_images(val_images_dir) if val_images_dir.exists() else 0
    val_labels = list(val_labels_dir.glob('*.txt')) if val_labels_dir.exists() else []

    print(f"\n{'='*60}")
    print(f"DATASET VERIFICATION")
    print(f"{'='*60}")
    print(f"Training Set:")
    print(f"  Images: {train_images_count}")
    print(f"  Labels: {len(train_labels)}")
    print(f"  Match: {'✓' if train_images_count == len(train_labels) else '✗ MISMATCH!'}")
    print(f"\nValidation Set:")
    print(f"  Images: {val_images_count}")
    print(f"  Labels: {len(val_labels)}")
    print(f"  Match: {'✓' if val_images_count == len(val_labels) else '✗ MISMATCH!'}")
    print(f"{'='*60}\n")

    if train_images_count != len(train_labels):
        print(f"WARNING: Training images ({train_images_count}) != labels ({len(train_labels)})")
    if val_images_count != len(val_labels):
        print(f"WARNING: Validation images ({val_images_count}) != labels ({len(val_labels)})")

    print(f"Training YOLOv8n on infrared dataset...")
    print(f"  Config file: {config_path}")
    print(f"  Dataset: {dataset_yaml}")
    print(f"  Image size: {img_size}")
    print(f"  Epochs: {epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Expected batches per epoch: {train_images_count // batch_size}")
    print(f"  Device: {resolved_device}")
    print(f"  Seed: {resolved_seed}")

    if dry_run:
        return checkpoint_dir / name

    # Initialize model only after dry-run validation has completed.
    model_source = (resolve_resume_checkpoint(checkpoint_dir, name)
                    if resume else config['model']['name'])
    model = YOLO(str(model_source))

    # Train with settings from config; the normal trainer remains the default.
    train_options = dict(
        data=str(dataset_yaml),
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        device=resolved_device,
        patience=config['training']['patience'],
        save=True,
        save_period=config['checkpoint']['save_interval'],
        project=str(checkpoint_dir),  # Use absolute path to avoid runs/detect/ prefix
        name=name,
        resume=resume,
        pretrained=config['model']['pretrained'],

        # Thermal-optimized hyperparameters
        optimizer=config['training']['optimizer'],
        lr0=config['training']['learning_rate'],
        momentum=config['training']['momentum'],
        weight_decay=config['training']['weight_decay'],
        warmup_epochs=config['training']['warmup_epochs'],

        # Augmentation
        degrees=config['augmentation']['degrees'],

        # Data loading
        workers=config['training']['num_workers'],  # Windows compatibility
        close_mosaic=15,

        verbose=True,
        compile=False,  # Disable compilation for better compatibility and debugging
        seed=int(resolved_seed),
    )
    paper_step = config['training'].get('lr_schedule') == 'paper_step'
    if distillation_enabled:
        train_options["trainer"] = partial(
            FGDDetectionTrainer,
            distillation_config=distillation_config,
            teacher_checkpoint=teacher_checkpoint_path,
            paper_step=paper_step,
        )
    elif paper_step:
        train_options["trainer"] = partial(PaperStepDetectionTrainer, paper_step=True)
    results = model.train(**train_options)

    print(f"\nTraining completed!")
    print(f"  Results saved to: {checkpoint_dir}/{name}")

    # Export to ONNX if configured
    if config['export']['onnx']:
        print(f"\nExporting to ONNX...")
        export_path = model.export(
            format='onnx',
            imgsz=img_size,
            opset=config['export']['onnx_opset'],
        )
        print(f"ONNX model exported: {export_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Train YOLOv8n on CAMEL infrared dataset',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  python apps/train.py yolov8                                    # Use config defaults
  python apps/train.py yolov8 --epochs 50 --batch-size 16        # Override specific params
  python apps/train.py yolov8 --resume                            # Resume from last checkpoint
  python apps/train.py yolov8 --config configs/models/yolov8.yaml --epochs 100
        ''',
    )

    parser.add_argument(
        '--config',
        type=str,
        default='configs/models/yolov8.yaml',
        help='Path to config YAML file (default: configs/models/yolov8.yaml)',
    )

    parser.add_argument(
        '--epochs',
        type=int,
        default=None,
        help='Number of epochs (overrides config)',
    )

    parser.add_argument(
        '--batch-size',
        type=int,
        default=None,
        help='Batch size (overrides config)',
    )

    parser.add_argument(
        '--img-size',
        type=int,
        default=None,
        help='Image size (overrides config)',
    )

    parser.add_argument(
        '--resume',
        action='store_true',
        help='Resume training from last checkpoint',
    )
    parser.add_argument('--device', default=None, help="CUDA device index or 'cpu'.")
    parser.add_argument('--seed', type=int, default=None, help='Random seed for reproducible training.')
    parser.add_argument('--data', default=None, help='Dataset YAML path.')
    parser.add_argument('--project', default=None, help='Output project directory.')
    parser.add_argument('--name', default='train', help='Experiment run name.')
    parser.add_argument('--dry-run', action='store_true', help='Print resolved settings without training.')

    args = parser.parse_args()

    train_yolov8(
        epochs=args.epochs,
        batch_size=args.batch_size,
        img_size=args.img_size,
        resume=args.resume,
        config_path=args.config,
        device=args.device,
        seed=args.seed,
        data=args.data,
        project=args.project,
        name=args.name,
        dry_run=args.dry_run,
    )


if __name__ == '__main__':
    main()
