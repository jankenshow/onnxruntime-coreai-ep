"""Diagnostic ONNX arithmetic variants; never change accepted models in place."""
import copy
import math
import numpy as np
import onnx
from onnx import helper, numpy_helper


def gelu_multiply(source):
    """Match x/sqrt(2) -> Erf and test x*round_fp32(1/sqrt(2))."""
    model = copy.deepcopy(source)
    constants = {
        t.name: numpy_helper.to_array(t)
        for t in model.graph.initializer
        if not t.external_data
    }
    consumers = {name: [] for node in model.graph.node for name in node.input}
    for node in model.graph.node:
        for name in node.input:
            consumers[name].append(node)

    count = 0
    for node in model.graph.node:
        value = constants.get(node.input[1]) if node.op_type == "Div" else None
        if (
            value is None
            or value.size != 1
            or value.dtype != np.float32
            or value.item() != np.float32(math.sqrt(2))
        ):
            continue
        if not any(
            child.op_type == "Erf" for child in consumers.get(node.output[0], [])
        ):
            continue
        name = node.output[0] + "/probe_reciprocal_sqrt2"
        if name in constants:
            raise ValueError("Diagnostic initializer name collision")
        model.graph.initializer.append(
            numpy_helper.from_array(np.array(1 / math.sqrt(2), dtype=np.float32), name)
        )
        node.op_type = "Mul"
        node.input[1] = name
        count += 1
    return model, count


def promote_fp64(source, analytic_gelu=False):
    """Abstract FP32 rounding for a stage probe, including LayerNorm reductions.

    This is NOT an FP64 product export. ONNX LayerNorm stash_type is deliberately
    replaced by explicit DOUBLE reductions so it can be compared to torch.double.
    Literal FP32 constant values are retained unless analytic_gelu is requested.
    """
    model = copy.deepcopy(source)
    if any(t.external_data for t in model.graph.initializer):
        raise ValueError("Load external stage tensors before diagnostic promotion")
    for tensor in model.graph.initializer:
        if tensor.data_type == onnx.TensorProto.FLOAT:
            tensor.CopyFrom(
                numpy_helper.from_array(
                    numpy_helper.to_array(tensor).astype(np.float64), tensor.name
                )
            )
    for value in [*model.graph.input, *model.graph.output, *model.graph.value_info]:
        if value.type.tensor_type.elem_type == onnx.TensorProto.FLOAT:
            value.type.tensor_type.elem_type = onnx.TensorProto.DOUBLE

    constants = {t.name: t for t in model.graph.initializer}
    nodes = []
    norms = 0
    gelus = 0
    erf_inputs = {n.input[0] for n in model.graph.node if n.op_type == "Erf"}
    for node in model.graph.node:
        if any(
            a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
            for a in node.attribute
        ):
            raise ValueError("Use fixed prepared stages without control flow")
        for attr in node.attribute:
            if (
                attr.type == onnx.AttributeProto.TENSOR
                and attr.t.data_type == onnx.TensorProto.FLOAT
            ):
                attr.t.CopyFrom(
                    numpy_helper.from_array(
                        numpy_helper.to_array(attr.t).astype(np.float64), attr.t.name
                    )
                )
            if (
                node.op_type == "Cast"
                and attr.name == "to"
                and attr.i == onnx.TensorProto.FLOAT
            ):
                attr.i = onnx.TensorProto.DOUBLE

        if (
            analytic_gelu
            and node.op_type == "Div"
            and node.output[0] in erf_inputs
            and node.input[1] in constants
        ):
            tensor = constants[node.input[1]]
            value = numpy_helper.to_array(tensor)
            if value.size == 1 and value.item() == float(np.float32(math.sqrt(2))):
                tensor.CopyFrom(
                    numpy_helper.from_array(
                        np.array(math.sqrt(2), dtype=np.float64), tensor.name
                    )
                )
                gelus += 1
        if node.op_type == "Erf":
            node.op_type = "ErfDouble"
            node.domain = "coreai.ep.probe"
        if node.op_type != "LayerNormalization":
            nodes.append(node)
            continue
        if len(node.output) != 1:
            raise ValueError("Only single-output diagnostic LayerNorm supported")
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        axis = attrs.get("axis", -1)
        if axis != -1:
            raise ValueError("SAM3 probe expects last-axis LayerNorm")

        prefix = node.output[0] + "/double_probe/"

        def op(kind, inputs, name, **kwargs):
            output = prefix + name
            nodes.append(
                helper.make_node(kind, inputs, [output], name=output, **kwargs)
            )
            return output

        mean = op("ReduceMean", [node.input[0]], "mean", axes=[-1], keepdims=1)
        centered = op("Sub", [node.input[0], mean], "centered")
        squared = op("Mul", [centered, centered], "squared")
        variance = op("ReduceMean", [squared], "variance", axes=[-1], keepdims=1)
        eps = prefix + "epsilon"
        model.graph.initializer.append(
            numpy_helper.from_array(
                np.array(attrs.get("epsilon", 1e-5), dtype=np.float64), eps
            )
        )
        denominator = op(
            "Sqrt", [op("Add", [variance, eps], "variance_eps")], "denominator"
        )
        norm = op("Div", [centered, denominator], "normalized")
        scaled = op("Mul", [norm, node.input[1]], "scaled")
        nodes.append(
            helper.make_node(
                "Add",
                [scaled, node.input[2]],
                list(node.output),
                name=prefix + "affine",
            )
        )
        norms += 1

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.opset_import.append(helper.make_opsetid("coreai.ep.probe", 1))
    return model, dict(
        explicit_double_layernorms=norms,
        analytic_gelu_constants=gelus,
        double_erf="diagnostic libm std::erf custom op",
    )
