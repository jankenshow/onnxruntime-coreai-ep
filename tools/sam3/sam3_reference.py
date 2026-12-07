"""Host-only SAM3 vision reference helpers for real-photo fixtures."""
import copy
from contextlib import contextmanager
import json
from .sam3_images import digest

PIN = "6d06f0a5f84e435071fe6603e61d0b4cc7b40e0d39d487cfd4d67d8cc11cc14a"
CONFIG_PIN = "4616385e4b21f2e5e22c875b65679185cbccfa95de42542b9166f7dc3d57160f"
NAMES = (
    ["last_hidden_state"]
    + [f"fpn_{i}" for i in range(4)]
    + [f"position_{i}" for i in range(4)]
)


def load_model(checkpoint, image_size=1008):
    import torch
    from safetensors import safe_open
    from transformers.models.sam3.configuration_sam3 import Sam3VisionConfig
    from transformers.models.sam3.modeling_sam3 import (
        Sam3VisionModel,
        Sam3ViTRotaryEmbedding,
    )

    if digest(checkpoint / "model.safetensors") != PIN:
        raise ValueError("Expected pinned SAM3 checkpoint; SAM3.1 is excluded")
    if digest(checkpoint / "config.json") != CONFIG_PIN:
        raise ValueError("Expected pinned SAM3 configuration")
    raw = json.loads((checkpoint / "config.json").read_text())
    if raw.get("model_type") != "sam3_video":
        raise ValueError("Expected SAM3 video checkpoint")
    vc = copy.deepcopy(raw["detector_config"]["vision_config"])
    bc = vc["backbone_config"]
    expected = dict(
        num_hidden_layers=32,
        hidden_size=1024,
        patch_size=14,
        num_attention_heads=16,
        intermediate_size=4736,
        window_size=24,
        pretrain_image_size=336,
        global_attn_indexes=[7, 15, 23, 31],
        hidden_act="gelu",
        layer_norm_eps=1e-6,
        num_channels=3,
    )
    if any(bc.get(k) != v for k, v in expected.items()):
        raise ValueError("Unexpected SAM3 backbone configuration")
    if vc.get("fpn_hidden_size") != 256 or vc.get("scale_factors") != [
        4.0,
        2.0,
        1.0,
        0.5,
    ]:
        raise ValueError("Unexpected SAM3 FPN configuration")

    bc["image_size"] = image_size
    vc["backbone_feature_sizes"] = [[image_size // 14 * s] * 2 for s in [4, 2, 1]]
    config = Sam3VisionConfig.from_dict(vc)
    config._attn_implementation = config.backbone_config._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = Sam3VisionModel(config)

    prefix = "detector_model.vision_encoder."
    with safe_open(
        checkpoint / "model.safetensors", framework="pt", device="cpu"
    ) as stream:
        tensors = {
            k[len(prefix) :]: stream.get_tensor(k)
            for k in stream.keys()
            if k.startswith(prefix)
        }
    model.load_state_dict(tensors, strict=True, assign=True)
    if any(t.dtype != torch.float32 for t in model.parameters()):
        raise ValueError("FP32 checkpoint required")

    for layer in model.backbone.layers:
        size = image_size // 14 if layer.window_size == 0 else layer.window_size
        layer.rotary_emb = Sam3ViTRotaryEmbedding(
            config.backbone_config,
            size,
            size,
            scale=config.backbone_config.window_size / size,
        )
    return model.eval().requires_grad_(False)


def set_attention(model, name):
    model.config.backbone_config._attn_implementation = name
    for layer in model.backbone.layers:
        layer.attention.config._attn_implementation = name


def register_chunked_attention(chunk):
    import torch
    from transformers import AttentionInterface

    if chunk < 1:
        raise ValueError("Positive query chunk required")

    def attention(
        module,
        query,
        key,
        value,
        attention_mask=None,
        dropout=0.0,
        scaling=None,
        **kwargs,
    ):
        if attention_mask is not None or dropout:
            raise ValueError("Only unmasked inference attention supported")
        scale = scaling if scaling is not None else query.shape[-1] ** -0.5
        outputs = []
        for start in range(0, query.shape[-2], chunk):
            scores = torch.matmul(
                query[..., start : start + chunk, :] * scale, key.transpose(-1, -2)
            )
            probabilities = torch.softmax(scores, dim=-1, dtype=query.dtype)
            outputs.append(torch.matmul(probabilities, value))
        return torch.cat(outputs, dim=-2).transpose(1, 2).contiguous(), None

    AttentionInterface.register("coreai_onnx_chunked", attention)


@contextmanager
def fp64_reference(model):
    import torch
    from transformers.models.sam3 import modeling_sam3

    original = modeling_sam3.apply_rotary_pos_emb_2d

    def rope(q, k, cos, sin):
        if q.dtype != torch.float64 or k.dtype != torch.float64:
            raise ValueError("FP64 reference requires double inputs")
        return (
            q * cos + modeling_sam3.rotate_pairwise(q) * sin,
            k * cos + modeling_sam3.rotate_pairwise(k) * sin,
        )

    try:
        model.double()
        modeling_sam3.apply_rotary_pos_emb_2d = rope
        yield
    finally:
        modeling_sam3.apply_rotary_pos_emb_2d = original
        model.float()
        set_attention(model, "sdpa")


def output_tensors(result):
    return (
        result.last_hidden_state,
        *result.fpn_hidden_states,
        *result.fpn_position_encoding,
    )
