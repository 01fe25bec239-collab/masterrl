"""Single-image LLaVA conversations with loss on assistant tokens."""

# pyright: reportMissingImports=false
# ruff: noqa: PLC0415 -- load trainer dependencies only in a worker or fixture
from typing import Any

from mrl_adapter_trl.failures import ConfigError, DatasetError
from mrl_runtime.model.vlm import rgb_image


def encode(row: dict[str, Any], tokenizer: Any, config: Any, limit: int) -> dict[str, Any]:
    """Keep image positions in context and outside the loss."""
    import torch

    vision = config.vision_config
    size, patch = vision.image_size, vision.patch_size
    image_id = config.image_token_id
    if (
        vision.model_type != "clip_vision_model"
        or config.vision_feature_select_strategy != "default"
        or not 1 <= patch <= size <= 1024
        or size % patch
        or (size // patch) ** 2 > limit
        or tokenizer.convert_tokens_to_ids("<image>") != image_id
    ):
        raise ConfigError(
            "MRL-VAL-003",
            "Use LLaVA with a CLIP tower, the <image> token and enough context for its patches.",
        )
    images = row.get("meta", {}).get("images")
    if not isinstance(images, dict):
        raise DatasetError("MRL-DATA-001", "Add one image under meta.images.")
    data = None
    messages = []
    for msg in row["messages"]:
        content = []
        for part in msg["content"]:
            if part["type"] == "text":
                if "<image>" in part["text"]:
                    raise DatasetError("MRL-DATA-001", "Use image_ref to add an image.")
                content.append(part["text"])
            else:
                if data is not None or msg["role"] != "user":
                    raise DatasetError("MRL-DATA-001", "Include exactly one user image.")
                data = rgb_image(part["image_ref"], images, size)
                content.append("<image>" * ((size // patch) ** 2))
        messages.append({"role": msg["role"], "content": "".join(content)})
    if data is None or not tokenizer.chat_template:
        raise DatasetError("MRL-DATA-001", "Include one user image and choose a chat model.")
    batch = tokenizer.apply_chat_template(
        messages, tokenize=True, return_dict=True, return_assistant_tokens_mask=True
    )
    ids = batch["input_ids"]
    labels = [
        token if mask and token != image_id else -100
        for token, mask in zip(ids, batch["assistant_masks"], strict=True)
    ]
    if (
        ids.count(image_id) != (size // patch) ** 2
        or len(ids) > limit
        or not any(v != -100 for v in labels[1:])
    ):
        raise DatasetError(
            "MRL-DATA-001",
            "Fit the image and answer in context. Mark assistant tokens in the template.",
        )
    pixels = torch.tensor(list(data), dtype=torch.float32).view(size, size, 3) / 255
    pixels = (pixels - torch.tensor([0.48145466, 0.4578275, 0.40821073])) / torch.tensor(
        [0.26862954, 0.26130258, 0.27577711]
    )
    return {
        "input_ids": ids,
        "labels": labels,
        "attention_mask": [1] * len(ids),
        "pixel_values": pixels.permute(2, 0, 1),
    }
