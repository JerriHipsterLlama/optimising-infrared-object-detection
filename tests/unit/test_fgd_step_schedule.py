import pytest
import torch
from torch import nn

from infrared_detection.models.faster_rcnn import training as rcnn_training
from infrared_detection.models.yolov8 import training as yolo_training


@pytest.mark.parametrize('epoch, expected', [(0, 0.02), (15, 0.02), (16, 0.002), (21, 0.002), (22, 0.0002), (23, 0.0002)])
def test_paper_step_schedule_matches_both_trainers(epoch, expected):
    optimizer = torch.optim.SGD(nn.Linear(1, 1).parameters(), lr=0.02)
    scheduler = rcnn_training._build_lr_scheduler(optimizer, {'lr_schedule': 'paper_step'}, 24, 0)
    for _ in range(epoch):
        optimizer.step()
        scheduler.step()
    assert optimizer.param_groups[0]['lr'] == pytest.approx(expected)
    assert 0.02 * yolo_training._paper_step_lr_factor(epoch) == pytest.approx(expected)


@pytest.mark.parametrize('trainer_class', [yolo_training.PaperStepDetectionTrainer, yolo_training.FGDDetectionTrainer])
def test_yolo_trainer_uses_step_milestones_in_training_epoch_order(trainer_class):
    trainer = trainer_class.__new__(trainer_class)
    trainer.paper_step = True
    trainer.optimizer = torch.optim.SGD(nn.Linear(1, 1).parameters(), lr=0.02)
    trainer._setup_scheduler()
    trainer.scheduler.last_epoch = -1
    observed = []
    for epoch in range(24):
        trainer.scheduler.step()
        observed.append(trainer.optimizer.param_groups[0]['lr'])
        trainer.optimizer.step()
    assert [observed[i] for i in (0, 15, 16, 21, 22, 23)] == pytest.approx(
        [0.02, 0.02, 0.002, 0.002, 0.0002, 0.0002]
    )
