import io

import numpy as np
import pytest
from PIL import Image

from dfire import preprocess
from dfire.preprocess import INPUT_SIZE, MEAN, STD


def encode(image: Image.Image, image_format: str) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=image_format)
    return buffer.getvalue()


@pytest.mark.parametrize("in_size,out_size", [(1280, 224), (720, 224), (162, 224), (224, 224), (5, 3)])
def test_weight_rows_sum_to_one(in_size, out_size):
    weights = preprocess.resize_weights(in_size, out_size)
    assert weights.shape == (out_size, in_size)
    assert (weights >= 0).all()
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-6)


def test_same_size_is_identity():
    np.testing.assert_array_equal(preprocess.resize_weights(7, 7), np.eye(7, dtype=np.float32))


def test_downscaling_by_two_averages_pixel_pairs_away_from_borders():
    # Output pixel 1 is centred at 3.0; the triangle stretched by 2 covers input pixels 1..4
    # (centres 1.5, 2.5, 3.5, 4.5) with weights 1/4, 3/4, 3/4, 1/4, normalized to 1/8, 3/8, 3/8, 1/8.
    weights = preprocess.resize_weights(8, 4)
    np.testing.assert_allclose(weights[1, 1:5], [0.125, 0.375, 0.375, 0.125], atol=1e-6)


def test_taps_are_read_only():
    index, weight = preprocess.filter_taps(10, 5)
    with pytest.raises(ValueError):
        weight[0, 0] = 1.0
    with pytest.raises(ValueError):
        index[0, 0] = 1


def test_resize_equals_dense_matrix_product():
    image = np.random.default_rng(3).integers(0, 256, (97, 131, 3), dtype=np.uint8).astype(np.float32)
    vertical = preprocess.resize_weights(97, 224)
    horizontal = preprocess.resize_weights(131, 224)
    dense = np.einsum("oh,hwc,pw->opc", vertical, image, horizontal)
    np.testing.assert_allclose(preprocess.resize(image), dense, atol=1e-3)


def test_constant_image_stays_constant():
    image = np.full((360, 640, 3), 77, dtype=np.uint8)
    resized = preprocess.resize(image)
    assert resized.shape == (INPUT_SIZE, INPUT_SIZE, 3)
    assert resized.dtype == np.float32
    np.testing.assert_allclose(resized, 77.0, atol=1e-3)


def test_normalize_produces_chw_with_imagenet_statistics():
    resized = np.full((INPUT_SIZE, INPUT_SIZE, 3), 255.0, dtype=np.float32)
    tensor = preprocess.normalize(resized)
    assert tensor.shape == (3, INPUT_SIZE, INPUT_SIZE)
    assert tensor.dtype == np.float32
    np.testing.assert_allclose(tensor[:, 0, 0], (1.0 - MEAN) / STD, rtol=1e-6)


def test_decode_png_with_alpha_drops_alpha_channel():
    rgba = Image.new("RGBA", (4, 3), (200, 100, 50, 0))
    decoded = preprocess.decode_rgb(encode(rgba, "PNG"))
    assert decoded.shape == (3, 4, 3)
    np.testing.assert_array_equal(decoded[0, 0], [200, 100, 50])


def test_decode_grayscale_replicates_channel():
    decoded = preprocess.decode_rgb(encode(Image.new("L", (5, 5), 90), "PNG"))
    np.testing.assert_array_equal(decoded[2, 2], [90, 90, 90])


def test_decode_rejects_cmyk_jpeg():
    with pytest.raises(ValueError, match="mode CMYK"):
        preprocess.decode_rgb(encode(Image.new("CMYK", (8, 8)), "JPEG"))


def test_decode_rejects_other_formats():
    with pytest.raises(ValueError, match="format BMP"):
        preprocess.decode_rgb(encode(Image.new("RGB", (8, 8)), "BMP"))


def test_preprocess_returns_model_input():
    jpeg = encode(Image.new("RGB", (640, 360), (10, 20, 30)), "JPEG")
    tensor = preprocess.preprocess(jpeg)
    assert tensor.shape == (3, INPUT_SIZE, INPUT_SIZE)
    assert tensor.dtype == np.float32
    assert tensor.flags["C_CONTIGUOUS"]


def test_to_cache_rounds_and_clips():
    values = np.array([[[-0.4, 0.5, 254.6]], [[255.7, 12.49, 12.51]]], dtype=np.float32)
    np.testing.assert_array_equal(preprocess.to_cache(values), [[[0, 0, 255]], [[255, 12, 13]]])


@pytest.mark.parametrize("height,width", [(720, 1280), (360, 640), (142, 162), (224, 224), (1080, 1920), (301, 499)])
def test_resize_matches_torch_antialiased_bilinear(height, width):
    torch = pytest.importorskip("torch")
    image = np.random.default_rng(height * width).integers(0, 256, (height, width, 3), dtype=np.uint8)
    ours = preprocess.resize(image)
    batch = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float()
    reference = torch.nn.functional.interpolate(batch, size=(INPUT_SIZE, INPUT_SIZE), mode="bilinear",
                                                align_corners=False, antialias=True)
    # torch computes the filter weights in float32, the contract in float64 (then casts to float32).
    # That alone gives differences up to ~0.004 of one brightness level; with float32 weights the
    # two implementations agree within 1e-4.
    np.testing.assert_allclose(ours, reference[0].permute(1, 2, 0).numpy(), atol=5e-3)
