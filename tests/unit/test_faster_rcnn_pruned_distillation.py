import torch
import numpy as np
from torch import nn

from infrared_detection.models.faster_rcnn import training


class TinyDetector(nn.Module):
    def forward(self, images):
        assert images[0].shape[0] == 3
        return [{'boxes': torch.ones(2, 4), 'labels': torch.ones(2, dtype=torch.long),
                 'scores': torch.ones(2)}]


def test_onnx_wrapper_returns_detection_tensors_for_three_channel_input():
    wrapper = training._FasterRCNNOnnxWrapper(TinyDetector())
    boxes, labels, scores = wrapper(torch.zeros(1, 3, 32, 32))
    assert boxes.shape == (2, 4)
    assert labels.shape == scores.shape == (2,)


def test_teacher_loads_local_checkpoint_with_numpy_training_metadata(tmp_path, monkeypatch):
    model = nn.Linear(2, 2)
    checkpoint = tmp_path / 'teacher.pt'
    torch.save({'model_state_dict': model.state_dict(), 'best_val_loss': np.float64(0.5)}, checkpoint)
    monkeypatch.setattr(training, 'build_faster_rcnn_model', lambda *_: nn.Linear(2, 2))
    teacher = training._build_faster_rcnn_teacher({'model': {}, 'data': {'num_classes': 5}}, checkpoint, 'cpu')
    assert torch.equal(teacher.weight, model.weight)
    assert not teacher.weight.requires_grad


def test_iteration_warmup_reaches_the_configured_learning_rate():
    optimizer = torch.optim.SGD(nn.Linear(1, 1).parameters(), lr=0.02)
    config = {'training': {'learning_rate': 0.02, 'warmup_iterations': 500, 'warmup_ratio': 0.001}}
    training._apply_iteration_warmup(optimizer, config, 0)
    assert optimizer.param_groups[0]['lr'] == 0.00002
    training._apply_iteration_warmup(optimizer, config, 499)
    assert optimizer.param_groups[0]['lr'] == 0.02
    optimizer.param_groups[0]['lr'] = 0.01
    training._apply_iteration_warmup(optimizer, config, 500)
    assert optimizer.param_groups[0]['lr'] == 0.01


def test_pruned_student_checkpoint_round_trips_architecture_and_weights(tmp_path):
    source = tmp_path / 'pruned.pt'
    student = nn.Sequential(nn.Conv2d(3, 5, 1))
    torch.save({'screening_model': student}, source)
    config = {'model': {'student_checkpoint': str(source)}}

    loaded = training._load_faster_rcnn_student(config, 5, torch.device('cpu'))
    with torch.no_grad():
        loaded[0].weight.fill_(0.42)
    optimizer = torch.optim.SGD(loaded.parameters(), lr=0.02)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    checkpoint = tmp_path / 'best.pt'
    training.save_checkpoint(checkpoint, 0, loaded, optimizer, scheduler, 1.0, {}, config)

    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    restored = payload['screening_model']
    assert restored[0].out_channels == 5
    assert torch.allclose(restored[0].weight, torch.full_like(restored[0].weight, 0.42))
    assert restored[0].weight.data_ptr() == payload['model_state_dict']['0.weight'].data_ptr()
