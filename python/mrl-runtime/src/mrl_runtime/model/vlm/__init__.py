"""Decode a content-addressed RGB image without file or network access."""

import base64
import hashlib
import re
from collections.abc import Mapping

from mrl_runtime.model.errors import MrlError


def rgb_image(reference: str, images: Mapping[str, object], size: int) -> bytes:
    """Return a verified square, row-major RGB8 image from the record's metadata."""
    value = images.get(reference)
    if (
        type(size) is not int
        or not 1 <= size <= 1024
        or not re.fullmatch("sha256:[0-9a-f]{64}", reference)
        or not isinstance(value, str)
        or len(value) != 4 * size * size
    ):
        raise MrlError("MRL-DATA-001", "Provide a matching square RGB image in meta.images.")
    try:
        data = base64.b64decode(value, validate=True)
    except ValueError as exc:
        raise MrlError("MRL-DATA-001", "Encode RGB image bytes as base64.") from exc
    if len(data) != 3 * size * size or reference != "sha256:" + hashlib.sha256(data).hexdigest():
        raise MrlError("MRL-DATA-001", "The image size or content hash does not match.")
    return data
