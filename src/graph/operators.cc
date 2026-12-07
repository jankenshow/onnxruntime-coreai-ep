#include "coreai_ep/graph.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>

namespace coreai_ep {
std::vector<int64_t> constant_integers(const Value& v) {
  const auto count = element_count(v.shape);
  if (!v.constant || v.dtype != 7 || count > std::numeric_limits<size_t>::max() / 8 ||
      v.data.size() != count * 8) {
    throw std::runtime_error("expected immutable INT64 metadata");
  }

  std::vector<int64_t> out(v.data.size() / 8);
  std::memcpy(out.data(), v.data.data(), v.data.size());
  return out;
}

int64_t normalize_axis(int64_t axis, size_t rank) {
  if (axis < 0) {
    axis += static_cast<int64_t>(rank);
  }
  if (axis < 0 || axis >= static_cast<int64_t>(rank)) {
    throw std::runtime_error("axis outside tensor rank");
  }
  return axis;
}

StaticSlice static_slice(const Node& n, const std::map<std::string, Value>& values) {
  const auto& shape = values.at(n.inputs.at(0)).shape;
  auto starts = constant_integers(values.at(n.inputs.at(1))),
       ends = constant_integers(values.at(n.inputs.at(2)));
  Shape axes(starts.size());
  std::iota(axes.begin(), axes.end(), 0);
  Shape steps(starts.size(), 1);
  if (n.inputs.size() > 3 && !n.inputs[3].empty()) {
    axes = constant_integers(values.at(n.inputs[3]));
  }
  if (n.inputs.size() > 4 && !n.inputs[4].empty()) {
    steps = constant_integers(values.at(n.inputs[4]));
  }
  if (starts.size() != ends.size() || starts.size() != axes.size() ||
      starts.size() != steps.size()) {
    throw std::runtime_error("Slice metadata sizes differ");
  }

  StaticSlice out{Shape(shape.size(), 0), shape, Shape(shape.size(), 1), shape};
  std::set<int64_t> seen;
  for (size_t i = 0; i < axes.size(); ++i) {
    auto axis = normalize_axis(axes[i], shape.size()), dim = shape[axis];
    if (!seen.insert(axis).second || steps[i] <= 0 || steps[i] > INT32_MAX) {
      throw std::runtime_error("Slice requires unique axes and positive int32 steps");
    }
    auto start = starts[i], end = ends[i];
    if (start < 0) {
      start += dim;
    }
    if (end < 0) {
      end += dim;
    }
    start = std::clamp(start, int64_t(0), dim);
    end = std::clamp(end, int64_t(0), dim);
    if (end <= start) {
      throw std::runtime_error("empty Slice output unsupported");
    }
    out.starts[axis] = start;
    out.ends[axis] = end;
    out.steps[axis] = steps[i];
    out.shape[axis] = 1 + (end - start - 1) / steps[i];
  }
  return out;
}

std::vector<Shape> infer_node_shapes(const Node& n, const std::map<std::string, Value>& values) {
  if (n.op != "Split") {
    return {infer_node_shape(n, values)};
  }
  if (n.schema != 13 || !n.domain.empty() || n.inputs.empty() || n.inputs.size() > 2 ||
      n.outputs.empty() || !n.attributes.is_object()) {
    throw std::runtime_error("unsupported Split contract");
  }
  for (const auto& [key, v] : n.attributes.items()) {
    if (key != "axis" || !v.is_number_integer()) {
      throw std::runtime_error("unsupported Split attribute");
    }
  }

  const auto& input = values.at(n.inputs[0]);
  if (input.dtype != 1) {
    throw std::runtime_error("Split input must be FP32");
  }
  auto axis = normalize_axis(n.attributes.value("axis", int64_t(0)), input.shape.size());
  Shape sizes(n.outputs.size(), input.shape[axis] / n.outputs.size());
  if (n.inputs.size() == 2) {
    const auto& value = values.at(n.inputs[1]);
    if (value.shape.size() != 1) {
      throw std::runtime_error("Split sizes must be a vector");
    }
    sizes = constant_integers(value);
  } else if (input.shape[axis] % n.outputs.size()) {
    throw std::runtime_error("Split equal parts must divide the axis");
  }
  if (sizes.size() != n.outputs.size()) {
    throw std::runtime_error("Split output count mismatch");
  }

  int64_t total = 0;
  std::vector<Shape> result;
  for (auto size : sizes) {
    if (size <= 0 || size > input.shape[axis] - total) {
      throw std::runtime_error("invalid Split size");
    }
    total += size;
    auto shape = input.shape;
    shape[axis] = size;
    result.push_back(shape);
  }
  if (total != input.shape[axis]) {
    throw std::runtime_error("Split sizes do not cover input");
  }
  return result;
}

Shape infer_node_shape(const Node& n, const std::map<std::string, Value>& values) {
  auto fail = [&]() -> Shape {
    throw std::runtime_error("unsupported operator contract: " + n.op);
  };
  const std::map<std::string, int> schemas{
      {"Add", 14},           {"Sub", 14},     {"Mul", 14},        {"Div", 14},
      {"Pow", 15},           {"MatMul", 13},  {"Relu", 14},       {"Erf", 13},
      {"Sqrt", 13},          {"Tanh", 13},    {"Identity", 16},   {"Transpose", 13},
      {"Reshape", 14},       {"Softmax", 13}, {"ReduceMean", 13}, {"LayerNormalization", 17},
      {"Concat", 13},        {"Gather", 13},  {"Conv", 11},       {"Expand", 13},
      {"Flatten", 13},       {"Gemm", 13},    {"Slice", 13},      {"Squeeze", 13},
      {"Unsqueeze", 13},     {"Neg", 13},     {"Cast", 13},       {"Pad", 13},
      {"ConvTranspose", 11}, {"MaxPool", 12}};
  if (!schemas.contains(n.op) || n.schema != schemas.at(n.op) || !n.domain.empty() ||
      n.outputs.size() != 1 || n.inputs.empty() || !n.attributes.is_object()) {
    return fail();
  }

  std::set<std::string> allowed;
  size_t min_inputs = 1, max_inputs = 1;
  if (n.op == "Add" || n.op == "Sub" || n.op == "Mul" || n.op == "Div" || n.op == "Pow" ||
      n.op == "MatMul" || n.op == "Reshape" || n.op == "Expand" || n.op == "Gather") {
    min_inputs = max_inputs = 2;
  }
  if (n.op == "Slice") {
    min_inputs = 3;
    max_inputs = 5;
  }
  if (n.op == "Squeeze") {
    max_inputs = 2;
  }
  if (n.op == "Unsqueeze") {
    min_inputs = max_inputs = 2;
  }
  if (n.op == "Cast") {
    allowed = {"to"};
  }
  if (n.op == "Pad") {
    min_inputs = 2;
    max_inputs = 3;
    allowed = {"mode"};
  }
  if (n.op == "ConvTranspose") {
    min_inputs = 2;
    max_inputs = 3;
    allowed = {"auto_pad", "pads",         "strides",       "dilations",
               "group",    "kernel_shape", "output_padding"};
  }
  if (n.op == "MaxPool") {
    allowed = {"auto_pad",  "pads",      "kernel_shape", "strides",
               "dilations", "ceil_mode", "storage_order"};
  }
  if (n.op == "LayerNormalization") {
    min_inputs = max_inputs = 3;
    allowed = {"axis", "epsilon", "stash_type"};
  }
  if (n.op == "Transpose") {
    allowed = {"perm"};
  }
  if (n.op == "Reshape") {
    allowed = {"allowzero"};
  }
  if (n.op == "Softmax" || n.op == "Concat" || n.op == "Gather" || n.op == "Flatten") {
    allowed = {"axis"};
  }
  if (n.op == "ReduceMean") {
    allowed = {"axes", "keepdims"};
  }
  if (n.op == "Concat") {
    min_inputs = 1;
    max_inputs = 1024;
  }
  if (n.op == "Gemm") {
    min_inputs = 2;
    max_inputs = 3;
    allowed = {"alpha", "beta", "transA", "transB"};
  }
  if (n.op == "Conv") {
    min_inputs = 2;
    max_inputs = 3;
    allowed = {"auto_pad", "pads", "strides", "dilations", "group", "kernel_shape"};
  }

  if (n.inputs.size() < min_inputs || n.inputs.size() > max_inputs) {
    return fail();
  }
  for (const auto& [key, v] : n.attributes.items()) {
    if (!allowed.contains(key)) {
      return fail();
    }
  }
  for (size_t i = 0; i < n.inputs.size(); ++i) {
    if (n.inputs[i].empty()) {
      if ((n.op == "Pad" && i == 2) || (n.op == "Slice" && i >= 3)) {
        continue;
      }
      return fail();
    }
    const auto& v = values.at(n.inputs[i]);
    const bool metadata = (i >= 1 && n.op == "Slice") ||
                          (i == 1 && (n.op == "Squeeze" || n.op == "Unsqueeze" || n.op == "Pad")) ||
                          (i == 1 && (n.op == "Reshape" || n.op == "Expand" || n.op == "Gather"));
    if (metadata) {
      constant_integers(v);
    } else if (v.dtype != 1) {
      return fail();
    }
  }

  const auto& a = values.at(n.inputs[0]).shape;
  auto integer = [&](const char* key, int64_t fallback) {
    if (!n.attributes.contains(key)) {
      return fallback;
    }
    if (!n.attributes[key].is_number_integer()) {
      throw std::runtime_error("integer attribute required");
    }
    return n.attributes[key].get<int64_t>();
  };
  auto shape_attr = [&](const char* key, Shape fallback) {
    if (!n.attributes.contains(key)) {
      return fallback;
    }
    if (!n.attributes[key].is_array()) {
      throw std::runtime_error("integer array attribute required");
    }
    for (const auto& v : n.attributes[key]) {
      if (!v.is_number_integer()) {
        throw std::runtime_error("integer array attribute required");
      }
    }
    return n.attributes[key].get<Shape>();
  };

  if (n.op == "Cast") {
    if (integer("to", 0) != 1) {
      return fail();
    }
    return a;
  }
  if (n.op == "Slice") {
    for (size_t i = 1; i < n.inputs.size(); ++i) {
      if (!n.inputs[i].empty() && values.at(n.inputs[i]).shape.size() != 1) {
        return fail();
      }
    }
    return static_slice(n, values).shape;
  }

  if (n.op == "Squeeze" || n.op == "Unsqueeze") {
    Shape axes;
    if (n.inputs.size() == 2) {
      if (values.at(n.inputs[1]).shape.size() != 1) {
        return fail();
      }
      axes = constant_integers(values.at(n.inputs[1]));
    } else {
      for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] == 1) {
          axes.push_back(i);
        }
      }
    }
    std::set<int64_t> seen;
    auto rank = a.size() + (n.op == "Unsqueeze" ? axes.size() : 0);
    for (auto axis : axes) {
      if (!seen.insert(normalize_axis(axis, rank)).second) {
        return fail();
      }
    }

    Shape out;
    if (n.op == "Squeeze") {
      for (size_t i = 0; i < a.size(); ++i) {
        if (!seen.contains(i)) {
          out.push_back(a[i]);
        } else if (a[i] != 1) {
          return fail();
        }
      }
    } else {
      size_t j = 0;
      for (size_t i = 0; i < rank; ++i) {
        out.push_back(seen.contains(i) ? 1 : a[j++]);
      }
    }
    return out;
  }

  if (n.op == "Pad") {
    if (n.attributes.contains("mode") && n.attributes["mode"] != "constant") {
      return fail();
    }
    const auto& value = values.at(n.inputs[1]);
    if (value.shape.size() != 1) {
      return fail();
    }
    auto pads = constant_integers(value);
    if (pads.size() != a.size() * 2) {
      return fail();
    }

    auto out = a;
    for (size_t i = 0; i < a.size(); ++i) {
      if (pads[i] < 0 || pads[i + a.size()] < 0 || pads[i] > INT32_MAX ||
          pads[i + a.size()] > INT32_MAX || pads[i] + pads[i + a.size()] > INT32_MAX - a[i]) {
        return fail();
      }
      out[i] += pads[i] + pads[i + a.size()];
    }
    if (n.inputs.size() == 3 && !n.inputs[2].empty() && !values.at(n.inputs[2]).shape.empty()) {
      return fail();
    }
    return out;
  }

  if (n.op == "ConvTranspose" || n.op == "MaxPool") {
    if (a.size() != 4 || integer("group", 1) != 1) {
      return fail();
    }
    if (n.attributes.contains("auto_pad") && n.attributes["auto_pad"] != "NOTSET") {
      return fail();
    }
    if (shape_attr("pads", {0, 0, 0, 0}) != Shape({0, 0, 0, 0})) {
      return fail();
    }

    Shape kernel;
    int64_t channels = a[1];
    if (n.op == "ConvTranspose") {
      const auto& w = values.at(n.inputs[1]).shape;
      if (w.size() != 4 || w[0] != a[1]) {
        return fail();
      }
      kernel = {w[2], w[3]};
      channels = w[1];
      if (shape_attr("kernel_shape", kernel) != kernel) {
        return fail();
      }
      if (n.inputs.size() == 3 && values.at(n.inputs[2]).shape != Shape{channels}) {
        return fail();
      }
    } else {
      kernel = shape_attr("kernel_shape", {});
      if (integer("ceil_mode", 0) != 0 || integer("storage_order", 0) != 0) {
        return fail();
      }
    }

    auto strides = shape_attr("strides", {1, 1}), dilations = shape_attr("dilations", {1, 1}),
         extra = shape_attr("output_padding", {0, 0});
    if (kernel.size() != 2 || strides.size() != 2 || dilations.size() != 2 ||
        extra != Shape({0, 0})) {
      return fail();
    }
    Shape out{a[0], channels};
    for (size_t i = 0; i < 2; ++i) {
      if (kernel[i] <= 0 || kernel[i] > INT32_MAX || strides[i] <= 0 || strides[i] > INT32_MAX ||
          dilations[i] <= 0 || dilations[i] > INT32_MAX) {
        return fail();
      }
      int64_t effective = dilations[i] * (kernel[i] - 1) + 1;
      if (n.op == "MaxPool") {
        if (a[i + 2] < effective) {
          return fail();
        }
        out.push_back(1 + (a[i + 2] - effective) / strides[i]);
      } else {
        if (a[i + 2] > (INT32_MAX - effective) / strides[i] + 1) {
          return fail();
        }
        out.push_back((a[i + 2] - 1) * strides[i] + effective);
      }
    }
    return out;
  }

  if (n.op == "Add" || n.op == "Sub" || n.op == "Mul" || n.op == "Div" || n.op == "Pow") {
    return broadcast_shape(a, values.at(n.inputs[1]).shape);
  }

  if (n.op == "Gemm") {
    const auto& b = values.at(n.inputs[1]).shape;
    auto ta = integer("transA", 0), tb = integer("transB", 0);
    if (a.size() != 2 || b.size() != 2 || (ta != 0 && ta != 1) || (tb != 0 && tb != 1) ||
        a[1 - ta] != b[tb]) {
      return fail();
    }
    for (const auto* key : {"alpha", "beta"}) {
      if (n.attributes.contains(key) &&
          (!n.attributes[key].is_number() || !std::isfinite(n.attributes[key].get<float>()))) {
        return fail();
      }
    }

    Shape out{a[ta], b[1 - tb]};
    if (n.inputs.size() == 3 && broadcast_shape(values.at(n.inputs[2]).shape, out) != out) {
      return fail();
    }
    return out;
  }

  if (n.op == "MatMul") {
    const auto& b = values.at(n.inputs[1]).shape;
    if (a.size() < 2 || b.size() < 2 || a.back() != b[b.size() - 2]) {
      return fail();
    }
    auto out = broadcast_shape(Shape(a.begin(), a.end() - 2), Shape(b.begin(), b.end() - 2));
    out.insert(out.end(), {a[a.size() - 2], b.back()});
    return out;
  }

  if (n.op == "Transpose") {
    Shape defaults(a.size());
    std::iota(defaults.rbegin(), defaults.rend(), 0);
    auto perm = shape_attr("perm", defaults);
    Shape out;
    std::set<int64_t> seen;
    if (perm.size() != a.size()) {
      return fail();
    }
    for (auto axis : perm) {
      if (axis < 0 || axis >= static_cast<int64_t>(a.size()) || !seen.insert(axis).second) {
        return fail();
      }
      out.push_back(a[axis]);
    }
    return out;
  }

  if (n.op == "Reshape") {
    const auto& metadata = values.at(n.inputs[1]);
    if (metadata.shape.size() != 1 || integer("allowzero", 0) != 0) {
      return fail();
    }
    auto out = constant_integers(metadata);
    int64_t inferred = -1;
    size_t known = 1;
    for (size_t i = 0; i < out.size(); ++i) {
      if (out[i] == 0) {
        if (i >= a.size()) {
          return fail();
        }
        out[i] = a[i];
      }
      if (out[i] == -1) {
        if (inferred != -1) {
          return fail();
        }
        inferred = i;
        out[i] = 1;
      } else if (out[i] <= 0) {
        return fail();
      }
    }
    known = element_count(out);

    const auto count = element_count(a);
    if (inferred >= 0) {
      if (count % known) {
        return fail();
      }
      out[inferred] = count / known;
    }
    if (element_count(out) != count) {
      return fail();
    }
    return out;
  }

  if (n.op == "Expand") {
    const auto& metadata = values.at(n.inputs[1]);
    if (metadata.shape.size() != 1) {
      return fail();
    }
    auto target = constant_integers(metadata);
    element_count(target);
    return broadcast_shape(a, target);
  }
  if (n.op == "Softmax") {
    normalize_axis(integer("axis", -1), a.size());
    return a;
  }

  if (n.op == "ReduceMean" || n.op == "LayerNormalization") {
    Shape axes;
    if (n.op == "LayerNormalization") {
      const auto axis = normalize_axis(integer("axis", -1), a.size());
      for (size_t i = axis; i < a.size(); ++i) {
        axes.push_back(i);
      }
      Shape tail(a.begin() + axis, a.end());
      if (values.at(n.inputs[1]).shape != tail || values.at(n.inputs[2]).shape != tail ||
          integer("stash_type", 1) != 1) {
        return fail();
      }
      if (n.attributes.contains("epsilon") && !n.attributes["epsilon"].is_number()) {
        return fail();
      }
      const auto eps = n.attributes.value("epsilon", 1e-5f);
      if (!std::isfinite(eps) || eps < 0) {
        return fail();
      }
      return a;
    }

    Shape all(a.size());
    std::iota(all.begin(), all.end(), 0);
    axes = shape_attr("axes", all);
    if (axes.empty()) {
      axes = all;
    }
    std::set<int64_t> seen;
    for (auto axis : axes) {
      if (!seen.insert(normalize_axis(axis, a.size())).second) {
        return fail();
      }
    }
    auto keep = integer("keepdims", 1);
    if (keep != 0 && keep != 1) {
      return fail();
    }

    Shape out;
    for (size_t i = 0; i < a.size(); ++i) {
      if (!seen.contains(i)) {
        out.push_back(a[i]);
      } else if (keep) {
        out.push_back(1);
      }
    }
    return out;
  }

  if (n.op == "Flatten") {
    auto axis = integer("axis", 1);
    if (axis < 0) {
      axis += a.size();
    }
    if (axis < 0 || axis > static_cast<int64_t>(a.size())) {
      return fail();
    }
    return {static_cast<int64_t>(element_count(Shape(a.begin(), a.begin() + axis))),
            static_cast<int64_t>(element_count(Shape(a.begin() + axis, a.end())))};
  }

  if (n.op == "Concat") {
    if (!n.attributes.contains("axis")) {
      return fail();
    }
    auto axis = normalize_axis(integer("axis", 0), a.size());
    auto out = a;
    out[axis] = 0;
    for (const auto& name : n.inputs) {
      const auto& b = values.at(name).shape;
      if (b.size() != a.size()) {
        return fail();
      }
      for (size_t i = 0; i < a.size(); ++i) {
        if (i != static_cast<size_t>(axis) && a[i] != b[i]) {
          return fail();
        }
      }
      if (b[axis] > INT64_MAX - out[axis]) {
        return fail();
      }
      out[axis] += b[axis];
    }
    return out;
  }

  if (n.op == "Gather") {
    const auto& v = values.at(n.inputs[1]);
    if (!v.shape.empty()) {
      return fail();
    }
    auto index = constant_integers(v)[0];
    auto axis = normalize_axis(integer("axis", 0), a.size());
    if (index < 0) {
      index += a[axis];
    }
    if (index < 0 || index >= a[axis]) {
      return fail();
    }
    auto out = a;
    out.erase(out.begin() + axis);
    return out;
  }

  if (n.op == "Conv") {
    const auto& w = values.at(n.inputs[1]).shape;
    if (a.size() != 4 || w.size() != 4 || a[1] != w[1] || integer("group", 1) != 1) {
      return fail();
    }
    if ((n.attributes.contains("auto_pad") &&
         (!n.attributes["auto_pad"].is_string() || n.attributes["auto_pad"] != "NOTSET"))) {
      return fail();
    }
    if (shape_attr("kernel_shape", {w[2], w[3]}) != Shape({w[2], w[3]})) {
      return fail();
    }
    auto strides = shape_attr("strides", {1, 1}), dilations = shape_attr("dilations", {1, 1});
    auto pads = shape_attr("pads", {0, 0, 0, 0});
    if (pads.size() != 4) {
      return fail();
    }
    for (auto pad : pads) {
      if (pad < 0 || pad > INT32_MAX) {
        return fail();
      }
    }
    if (strides.size() != 2 || dilations.size() != 2) {
      return fail();
    }

    Shape out{a[0], w[0]};
    for (size_t i = 0; i < 2; ++i) {
      if (strides[i] <= 0 || dilations[i] <= 0 || strides[i] > INT32_MAX ||
          dilations[i] > INT32_MAX ||
          dilations[i] > (INT64_MAX - 1) / (w[i + 2] - 1 == 0 ? 1 : w[i + 2] - 1)) {
        return fail();
      }
      auto effective = dilations[i] * (w[i + 2] - 1) + 1;
      auto extent = a[i + 2] + pads[i] + pads[i + 2];
      if (extent > INT32_MAX || extent < effective) {
        return fail();
      }
      out.push_back((extent - effective) / strides[i] + 1);
    }
    if (n.inputs.size() == 3 && values.at(n.inputs[2]).shape != Shape({w[0]})) {
      return fail();
    }
    return out;
  }
  return a;
}
} // namespace coreai_ep
