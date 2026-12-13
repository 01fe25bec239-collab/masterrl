"""Image references cannot open URLs, files or forged blobs."""

import base64
import hashlib

import pytest

from mrl_runtime.model import MrlError
from mrl_runtime.model.vlm import rgb_image


def test_rgb_bytes_and_hash():
    pixel = b"\x00\x80\xff"
    ref = "sha256:" + hashlib.sha256(pixel).hexdigest()
    assert rgb_image(ref, {ref: base64.b64encode(pixel).decode()}, 1) == pixel
    for value in ("AAAA", "!!!?", "AA==", ""):
        with pytest.raises(MrlError, match="MRL-DATA-001"):
            rgb_image(ref, {ref: value}, 1)


@pytest.mark.parametrize("reference", ["../secret", "http://127.0.0.1", "file:///tmp/abc"])
def test_no_external_media(reference):
    with pytest.raises(MrlError, match="MRL-DATA-001"):
        rgb_image(reference, {reference: "AAAA"}, 1)
