"""Input preprocessing contract shared by Python and Java (decision R-008 in docs/decisions.md).

The same steps run in training, in ONNX evaluation and, from stage 3, in the Java edge and
cloud nodes. The models see exactly this input, so every implementation must follow it:

1. Decode the image by its content (JPEG or PNG; the file extension is ignored).
   EXIF orientation is not applied.
2. Convert to 8-bit RGB: grayscale is replicated, palette colours are expanded and the alpha
   channel is dropped (not blended with a background).
3. Resize directly to 224x224 (no crop; the aspect ratio is not preserved) with a separable
   antialiased bilinear filter computed in float32, see ``filter_taps``. This equals
   ``torch.nn.functional.interpolate(mode="bilinear", antialias=True, align_corners=False)``.
4. Scale to [0, 1] by dividing by 255 and normalize with the ImageNet mean and std.
5. Return a float32 array in CHW layout; a batch of N frames is NCHW.
"""

from __future__ import annotations

import io
from functools import lru_cache

import numpy as np
from PIL import Image

INPUT_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_FORMATS = {"JPEG", "PNG"}
_MODES = {"RGB", "RGBA", "L", "LA", "P"}


def decode_rgb(data: bytes) -> np.ndarray:
    """Decodes JPEG or PNG bytes into an HxWx3 uint8 RGB array."""
    with Image.open(io.BytesIO(data)) as image:
        if image.format not in _FORMATS:
            raise ValueError(f"unsupported image format {image.format}")
        if image.mode not in _MODES:
            raise ValueError(f"unsupported image mode {image.mode}")
        rgb = image.convert("RGB")
    return np.asarray(rgb, dtype=np.uint8)


@lru_cache(maxsize=4096)
def filter_taps(in_size: int, out_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Taps of the antialiased bilinear (triangle) filter along one axis.

    Output pixel i has its centre at ``c = (i + 0.5) * scale`` in input coordinates, where
    ``scale = in_size / out_size``. When downscaling (scale >= 1) the triangle is stretched
    by ``stretch = scale``; when upscaling ``stretch = 1``. Input pixels ``x`` from
    ``int(c - stretch + 0.5)`` (at least 0) up to ``int(c + stretch + 0.5)`` (exclusive, at
    most ``in_size``) get weight ``max(0, 1 - |(x - c + 0.5) / stretch|)``; the weights of
    each output pixel are computed in float64, normalized to sum to 1 and cast to float32.

    Returns ``(index, weight)``, both of shape (out_size, K): the input pixels and weights of
    every output pixel, padded with weight 0. The arrays are shared and read-only.
    """
    if in_size <= 0 or out_size <= 0:
        raise ValueError(f"sizes must be positive, got {in_size} -> {out_size}")
    scale = in_size / out_size
    stretch = max(scale, 1.0)
    rows = []
    for i in range(out_size):
        center = scale * (i + 0.5)
        x_min = max(int(center - stretch + 0.5), 0)
        x_max = min(int(center + stretch + 0.5), in_size)
        x = np.arange(x_min, x_max, dtype=np.float64)
        kernel = np.clip(1.0 - np.abs((x - center + 0.5) / stretch), 0.0, None)
        rows.append((x_min, kernel / kernel.sum()))
    taps = max(len(kernel) for _, kernel in rows)
    index = np.zeros((out_size, taps), dtype=np.intp)
    weight = np.zeros((out_size, taps), dtype=np.float32)
    for i, (x_min, kernel) in enumerate(rows):
        index[i] = x_min
        index[i, :len(kernel)] = np.arange(x_min, x_min + len(kernel))
        weight[i, :len(kernel)] = kernel
    index.flags.writeable = False
    weight.flags.writeable = False
    return index, weight


def resize_weights(in_size: int, out_size: int) -> np.ndarray:
    """The same filter as a dense (out_size, in_size) matrix; for tests and documentation."""
    index, weight = filter_taps(in_size, out_size)
    dense = np.zeros((out_size, in_size), dtype=np.float32)
    np.add.at(dense, (np.arange(out_size)[:, None], index), weight)
    return dense


def _filter_axis0(data: np.ndarray, out_size: int) -> np.ndarray:
    """Applies the filter along axis 0, summing the taps in ascending order in float32."""
    index, weight = filter_taps(data.shape[0], out_size)
    out = np.zeros((out_size,) + data.shape[1:], dtype=np.float32)
    shape = (out_size,) + (1,) * (data.ndim - 1)
    for k in range(index.shape[1]):
        out += weight[:, k].reshape(shape) * data[index[:, k]]
    return out


def resize(image: np.ndarray, out_h: int = INPUT_SIZE, out_w: int = INPUT_SIZE) -> np.ndarray:
    """Resizes an HxWx3 image, first vertically, then horizontally.

    Returns float32 values in the input range (0..255 for uint8 input).
    """
    if image.ndim != 3:
        raise ValueError(f"expected an HxWxC array, got shape {image.shape}")
    pixels = image.astype(np.float32, copy=False)
    rows = _filter_axis0(pixels, out_h)
    columns = _filter_axis0(rows.transpose(1, 0, 2), out_w)
    return np.ascontiguousarray(columns.transpose(1, 0, 2))


def normalize(resized: np.ndarray) -> np.ndarray:
    """Maps HxWx3 values in 0..255 to the normalized CHW float32 model input."""
    scaled = resized.astype(np.float32, copy=False) / np.float32(255.0)
    return np.ascontiguousarray(((scaled - MEAN) / STD).transpose(2, 0, 1), dtype=np.float32)


def to_cache(resized: np.ndarray) -> np.ndarray:
    """Rounds a resized image to uint8 for the training cache (training only, not the contract)."""
    return np.clip(np.rint(resized), 0, 255).astype(np.uint8)


def preprocess(data: bytes) -> np.ndarray:
    """Full contract: encoded image bytes -> float32 array of shape (3, 224, 224)."""
    return normalize(resize(decode_rgb(data)))


def load_for_model(path: str) -> np.ndarray:
    """Reads an image file and returns the exact model input of shape (3, 224, 224)."""
    with open(path, "rb") as file:
        return preprocess(file.read())


def load_for_cache(path: str) -> np.ndarray:
    """Reads an image file and returns its 224x224x3 uint8 cache entry."""
    with open(path, "rb") as file:
        return to_cache(resize(decode_rgb(file.read())))
