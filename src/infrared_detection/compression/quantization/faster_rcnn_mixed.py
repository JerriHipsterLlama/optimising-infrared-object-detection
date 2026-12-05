"""Jetson-oriented Faster R-CNN mixed-precision ONNX conversion."""
from pathlib import Path
import shutil
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def convert_gemm_to_fp16(model):
    """Store Gemm parameters in FP16 and cast only across each Gemm boundary."""
    graph = model.graph
    initializers = {x.name: x for x in graph.initializer}
    nodes, converted = [], []
    for node in graph.node:
        if node.op_type != 'Gemm':
            nodes.append(node)
            continue
        if len(node.input) != 3 or len(node.output) != 1 or not node.name:
            raise ValueError(f'Unexpected Gemm interface: {node.name}')
        names = list(node.input[1:])
        for name in names:
            if name not in initializers or initializers[name].data_type != TensorProto.FLOAT:
                raise ValueError(f'Expected FP32 Gemm initializer: {name}')
            if sum(name in other.input for other in graph.node) != 1:
                raise ValueError(f'Refusing to modify shared initializer: {name}')
            arr = numpy_helper.to_array(initializers[name])
            half = arr.astype(np.float16)
            if not np.isfinite(arr).all() or not np.isfinite(half).all():
                raise ValueError(f'Non-finite or overflowing Gemm values: {name}')
            graph.initializer.remove(initializers[name])
            graph.initializer.append(numpy_helper.from_array(half, name + '_fp16'))
        input_name, output_name = node.input[0], node.output[0]
        cast_input = node.name + '_input_fp16_tensor'
        nodes.append(helper.make_node('Cast', [input_name], [cast_input], name=node.name + '_input_fp16', to=TensorProto.FLOAT16))
        node.input[0] = cast_input
        node.input[1], node.input[2] = (name + '_fp16' for name in names)
        node.output[0] = output_name + '_fp16'
        nodes.append(node)
        nodes.append(helper.make_node('Cast', [node.output[0]], [output_name], name=node.name + '_output_fp32', to=TensorProto.FLOAT))
        converted.append(node.name)
    del graph.node[:]
    graph.node.extend(nodes)
    return converted


def flatten_nms_branches(model):
    """Flatten the known empty-input NMS guards; fail closed on unknown graphs."""
    graph = model.graph
    inferred = onnx.shape_inference.infer_shapes(model)
    types = {v.name: v.type.tensor_type.elem_type for v in (*inferred.graph.value_info, *inferred.graph.input, *inferred.graph.output)}
    producers = {name: n for n in graph.node for name in n.output}
    nodes, count = [], 0
    for node in graph.node:
        if node.op_type != 'If':
            nodes.append(node)
            continue
        branches = {a.name: a.g for a in node.attribute if a.type == onnx.AttributeProto.GRAPH}
        branch, empty = branches.get('else_branch'), branches.get('then_branch')
        if (branch is None or empty is None or len(node.output) != 1 or len(branch.output) != 1
                or sum(n.op_type == 'NonMaxSuppression' for n in branch.node) != 1
                or sum(n.op_type == 'ReduceMax' for n in branch.node) != 1
                or len(empty.node) != 1 or empty.node[0].op_type != 'Constant'):
            raise ValueError(f'Unexpected NMS guard: {node.name}')
        empty_value = next((a.t for a in empty.node[0].attribute if a.name == 'value'), None)
        if empty_value is None or numpy_helper.to_array(empty_value).size:
            raise ValueError(f'Expected empty NMS branch: {node.name}')
        cast = producers.get(node.input[0])
        equal = producers.get(cast.input[0]) if cast is not None and cast.op_type == 'Cast' else None
        pairs = [producers.get(name) for name in equal.input] if equal is not None and equal.op_type == 'Equal' else []
        reduce = next((n for n in pairs if n is not None and n.op_type == 'ReduceProd'), None)
        zero = next((n for n in pairs if n is not None and n.op_type == 'Constant'), None)
        shape = producers.get(reduce.input[0]) if reduce is not None else None
        box_reduce = next(n for n in branch.node if n.op_type == 'ReduceMax')
        zero_tensor = next((a.t for a in zero.attribute if a.name == 'value'), None) if zero is not None else None
        if (shape is None or shape.op_type != 'Shape' or shape.input[0] != box_reduce.input[0]
                or zero_tensor is None or numpy_helper.to_array(zero_tensor).size != 1
                or numpy_helper.to_array(zero_tensor).item() != 0):
            raise ValueError(f'Expected a box-empty condition: {node.name}')
        count += 1
        for inner in branch.node:
            if inner.op_type == 'ReduceMax':
                pad_name, padded = f'flatten_nms_pad_{count}', f'flatten_nms_padded_{count}'
                dtype = {TensorProto.FLOAT: np.float32, TensorProto.FLOAT16: np.float16}.get(types.get(inner.input[0]))
                if dtype is None:
                    raise ValueError(f'Unknown box dtype for {inner.input[0]}')
                pad = numpy_helper.from_array(np.full((1, 4), np.finfo(dtype).min, dtype=dtype))
                nodes.append(helper.make_node('Constant', [], [pad_name], name=pad_name, value=pad))
                nodes.append(helper.make_node('Concat', [inner.input[0], pad_name], [padded], name=padded, axis=0))
                inner.input[0] = padded
            nodes.append(inner)
        nodes.append(helper.make_node('Identity', [branch.output[0].name], [node.output[0]], name=f'flatten_nms_output_{count}'))
    if count != 2:
        raise ValueError(f'Expected two NMS guards, found {count}')
    del graph.node[:]
    graph.node.extend(nodes)
    return count


class _RangeReader:
    def __init__(self, reader):
        self.reader, self.end = reader, reader.sample_count

    def __len__(self):
        return self.reader.sample_count

    def set_range(self, start_index, end_index):
        self.reader._index, self.end = start_index, end_index

    def get_next(self):
        return None if self.reader._index >= self.end else self.reader.get_next()


def prepare_faster_rcnn_mixed(source, output, reader, calibration_method):
    """Export INT8 Conv except stem, FP16 Gemm, and TensorRT-compatible NMS."""
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    import onnxruntime

    source, output = Path(source), Path(output)
    if not source.is_file():
        raise FileNotFoundError(source)
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}; choose a new experiment output directory')
    if reader is None or reader.sample_count <= 0:
        raise ValueError('INT8 calibration dataset is empty')
    methods = {'max': CalibrationMethod.MinMax, 'entropy': CalibrationMethod.Entropy}
    if calibration_method not in methods:
        raise ValueError('calibration_method must be max or entropy')
    model = onnx.load(str(source))
    stems = [n.name for n in model.graph.node if n.op_type == 'Conv' and n.name.endswith('/stem/stem.0/Conv')]
    if len(stems) != 1:
        raise ValueError(f'Expected one Faster R-CNN stem convolution, found {stems}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='mixed_int8_', dir=output.parent) as temporary:
        source_copy, quantized = Path(temporary) / 'source.onnx', Path(temporary) / 'quantized.onnx'
        shutil.copy2(source, source_copy)
        stride = 4 if reader.sample_count % 4 == 0 else 1
        quantize_static(str(source_copy), str(quantized), _RangeReader(reader), quant_format=QuantFormat.QDQ,
                        activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                        calibrate_method=methods[calibration_method], op_types_to_quantize=['Conv'], nodes_to_exclude=stems,
                        extra_options={'CalibStridedMinMax': stride, 'ActivationSymmetric': True,
                                       'WeightSymmetric': True, 'QuantizeBias': False})
        model = onnx.load(str(quantized))
        nms_count = flatten_nms_branches(model)
        gemms = convert_gemm_to_fp16(model)
        if len(gemms) != 4:
            raise ValueError(f'Expected four Faster R-CNN Gemm operations, found {len(gemms)}')
        onnx.checker.check_model(model)
        onnx.save(model, str(output))
    onnx.checker.check_model(str(output))
    return {'converter': 'onnxruntime.quantization.quantize_static', 'converter_version': onnxruntime.__version__,
            'precision': 'mixed_int8_fp16_fp32', 'quantized_op_types': ['Conv'], 'excluded_fp32_nodes': stems,
            'fp16_gemm_nodes': gemms, 'flattened_nms_guards': nms_count, 'calibration_method': calibration_method,
            'activation_symmetric': True, 'weight_symmetric': True, 'quantize_bias': False,
            'calibration_source': str(reader.image_dir), 'calibration_sample_count': reader.sample_count,
            'calibration_images': [p.name for p in reader.image_paths], 'calibration_preprocessing': reader.preprocessing,
            'input_path': str(source.resolve()), 'output_path': str(output.resolve())}
