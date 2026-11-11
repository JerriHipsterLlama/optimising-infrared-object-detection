from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import pytest
import yaml
import hashlib
import torch
from onnx import TensorProto, helper, numpy_helper

from infrared_detection.compression.quantization.onnx_precision import calibration_reader_from_onnx
from infrared_detection.evaluation.lpq_export import run_lpq_export


def _model(path: Path):
    x = helper.make_tensor_value_info('images', TensorProto.FLOAT, [1, 3, 4, 6])
    y = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 2, 4, 6])
    weight = numpy_helper.from_array(np.ones((2, 3, 1, 1), dtype=np.float32), 'weights')
    node = helper.make_node('Conv', ['images', 'weights'], ['output'])
    model = helper.make_model(helper.make_graph([node], 'detector', [x], [y], [weight]),
                              opset_imports=[helper.make_opsetid('', 17)])
    model.ir_version = 10
    onnx.save(model, path)


@pytest.mark.parametrize('architecture', ['yolov8n', 'generic'])
def test_existing_onnx_produces_fp32_and_fp16_for_either_detector(tmp_path, architecture):
    source = tmp_path / 'input.onnx'
    _model(source)
    config = {'model': {'variant_id': architecture, 'onnx': str(source), 'architecture': architecture},
              'precisions': ['fp32', 'fp16'], 'experiment': {'output_dir': str(tmp_path / 'out')}}
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump(config), encoding='utf-8')
    rows = run_lpq_export(path)
    assert [row['status'] for row in rows] == ['completed', 'completed']
    assert Path(rows[0]['onnx_path']).read_bytes() == source.read_bytes()
    assert any(x.data_type == TensorProto.FLOAT16 for x in onnx.load(rows[1]['onnx_path']).graph.initializer)


def test_jetson_calibration_preprocessing_matches_grayscale_resize(tmp_path):
    source = tmp_path / 'input.onnx'
    _model(source)
    image_dir = tmp_path / 'train'
    image_dir.mkdir()
    pixels = np.array([[[10, 20, 40], [100, 50, 0]], [[60, 80, 120], [255, 200, 100]]], dtype=np.uint8)
    image_path = image_dir / 'one.png'
    assert cv2.imwrite(str(image_path), pixels)
    reader = calibration_reader_from_onnx(source, image_dir, preprocessing='jetson_grayscale_resize')
    actual = reader.get_next()['images']
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    expected = cv2.resize(gray, (6, 4), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    assert actual.shape == (1, 3, 4, 6)
    np.testing.assert_array_equal(actual[0, 0], expected)
    np.testing.assert_array_equal(actual[0, 1], expected)
    np.testing.assert_array_equal(actual[0, 2], expected)


def test_onnx_int8_uses_training_images_and_records_source(tmp_path):
    source = tmp_path / 'input.onnx'
    _model(source)
    image_dir = tmp_path / 'train'
    image_dir.mkdir()
    assert cv2.imwrite(str(image_dir / 'one.png'), np.full((3, 5, 3), 80, dtype=np.uint8))
    config = {'model': {'variant_id': 'faster-rcnn', 'onnx': str(source)},
              'precisions': ['fp32', 'fp16', 'int8'], 'experiment': {'output_dir': str(tmp_path / 'out')},
              'data': {'calibration_image_dir': str(image_dir), 'calibration_split': 'train'},
              'quantization': {'preprocessing': 'jetson_grayscale_resize', 'calibration_method': 'max'}}
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump(config), encoding='utf-8')
    rows = run_lpq_export(path)
    assert all(row['status'] == 'completed' for row in rows), rows
    assert Path(rows[0]['base_onnx_path']) != source
    assert not (tmp_path / 'input-inferred.onnx').exists()
    int8 = rows[-1]
    assert {'QuantizeLinear', 'DequantizeLinear'} <= {node.op_type for node in onnx.load(int8['onnx_path']).graph.node}
    assert int8['conversion']['calibration_sample_count'] == 1
    assert int8['provenance']['source_sha256']


def test_existing_output_is_not_overwritten_when_source_changes(tmp_path):
    source = tmp_path / 'input.onnx'
    _model(source)
    config = {'model': {'variant_id': 'model', 'onnx': str(source)}, 'precisions': ['fp32', 'fp16'],
              'experiment': {'output_dir': str(tmp_path / 'out')}}
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump(config), encoding='utf-8')
    rows = run_lpq_export(path)
    before = Path(rows[0]['onnx_path']).read_bytes()
    model = onnx.load(source)
    model.graph.name = 'changed'
    onnx.save(model, source)
    with pytest.raises(FileExistsError, match='Refusing to overwrite'):
        run_lpq_export(path)
    assert Path(rows[0]['onnx_path']).read_bytes() == before


def test_standalone_dry_run_does_not_create_output(tmp_path):
    source = tmp_path / 'input.onnx'
    _model(source)
    output = tmp_path / 'out'
    config = {'model': {'variant_id': 'model', 'onnx': str(source)}, 'precisions': ['fp32', 'fp16'],
              'experiment': {'output_dir': str(output)}}
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump(config), encoding='utf-8')
    app = Path(__file__).resolve().parents[2] / 'apps' / 'export_lpq_onnx.py'
    result = subprocess.run([sys.executable, str(app), '--config', str(path), '--dry-run'], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert not output.exists()


def test_fp16_export_loads_when_source_has_duplicate_resize_metadata(tmp_path):
    source = tmp_path / 'resize.onnx'
    x = helper.make_tensor_value_info('images', TensorProto.FLOAT, [1, 3, 4, 6])
    y = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 3, 8, 12])
    intermediate = helper.make_tensor_value_info('resized', TensorProto.FLOAT, [1, 3, 8, 12])
    scales = numpy_helper.from_array(np.array([1, 1, 2, 2], dtype=np.float32), 'scales')
    graph = helper.make_graph([helper.make_node('Resize', ['images', '', 'scales'], ['resized']),
                               helper.make_node('Relu', ['resized'], ['output'])],
                              'detector', [x], [y], [scales], value_info=[intermediate, intermediate])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 14)])
    model.ir_version = 10
    onnx.save(model, source)
    config = {'model': {'variant_id': 'model', 'onnx': str(source)}, 'precisions': ['fp32', 'fp16'],
              'experiment': {'output_dir': str(tmp_path / 'out')}}
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump(config), encoding='utf-8')
    rows = run_lpq_export(path)
    assert rows[1]['status'] == 'completed', rows
    session = ort.InferenceSession(rows[1]['onnx_path'], providers=['CPUExecutionProvider'])
    assert session.run(None, {'images': np.ones((1, 3, 4, 6), dtype=np.float32)})[0].shape == (1, 3, 8, 12)


class _TinyDetector(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 1, 1)

    def forward(self, images):
        score = self.conv(images)[0, 0, 0, 0].sigmoid().reshape(1)
        return [{'boxes': score.expand(1, 4), 'labels': torch.ones(1, dtype=torch.int64, device=score.device), 'scores': score}]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='FP16 detector export requires CUDA')
def test_faster_rcnn_fp16_comes_from_checkpoint_not_onnx(tmp_path):
    source = tmp_path / 'input.onnx'
    _model(source)
    checkpoint = tmp_path / 'student.pt'
    torch.save({'screening_model': _TinyDetector()}, checkpoint)
    source.with_suffix('.onnx.source.sha256').write_text(hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    config = {'model': {'variant_id': 'rcnn', 'onnx': str(source), 'architecture': 'faster_rcnn_resnet34',
                        'fp16_checkpoint': str(checkpoint)},
              'precisions': ['fp32', 'fp16'], 'experiment': {'output_dir': str(tmp_path / 'out'), 'image_size': 8}}
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump(config), encoding='utf-8')
    rows = run_lpq_export(path)
    assert [r['status'] for r in rows] == ['completed', 'completed'], rows
    fp16 = rows[1]
    assert fp16['conversion']['converter'] == 'pytorch'
    assert fp16['provenance']['fp16_checkpoint_sha256'] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    session = ort.InferenceSession(fp16['onnx_path'], providers=['CPUExecutionProvider'])
    assert session.get_inputs()[0].type == 'tensor(float16)'
    assert session.run(None, {'images': np.ones((1, 3, 8, 8), np.float16)})[0].shape == (1, 4)


def test_faster_rcnn_rejects_mismatched_checkpoint_provenance(tmp_path):
    source = tmp_path / 'input.onnx'
    _model(source)
    checkpoint = tmp_path / 'student.pt'
    torch.save({'screening_model': _TinyDetector()}, checkpoint)
    source.with_suffix('.onnx.source.sha256').write_text('0' * 64)
    config = {'model': {'variant_id': 'rcnn', 'onnx': str(source), 'architecture': 'faster_rcnn_resnet34',
                        'fp16_checkpoint': str(checkpoint)},
              'precisions': ['fp32', 'fp16'], 'experiment': {'output_dir': str(tmp_path / 'out')}}
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump(config), encoding='utf-8')
    with pytest.raises(ValueError, match='checkpoint.*match'):
        run_lpq_export(path)
