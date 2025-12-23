import numpy as np
import pytest

from src.image_processing import (
    box_blur, convolve2d, fourier_filter, fourier_zoom, gaussian_kernel,
    gaussian_filter, median_filter, rgb_to_grayscale, sobel_edges,
    threshold_filter,
)


def test_rgb_to_grayscale_shape_and_dtype():
    image = np.full((4, 5, 3), 100, dtype=np.uint8)
    gray = rgb_to_grayscale(image)
    assert gray.shape == (4, 5)
    assert gray.dtype == np.uint8
    assert np.all(gray == 100)


def test_convolution_preserves_signed_values():
    image = np.zeros((5, 5), dtype=np.uint8)
    image[2, 2] = 255
    kernel = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]])
    result = convolve2d(image, kernel)
    assert result.dtype == np.float32
    assert np.any(result < 0)


def test_filters_preserve_image_shape():
    image = np.arange(81, dtype=np.uint8).reshape(9, 9)
    assert threshold_filter(image).shape == image.shape
    assert median_filter(image, 3).shape == image.shape
    assert gaussian_filter(image, 3, 1.0).shape == image.shape
    assert box_blur(image, 3).shape == image.shape


def test_even_median_kernel_is_rejected():
    with pytest.raises(ValueError):
        median_filter(np.zeros((5, 5), dtype=np.uint8), size=4)


def test_gaussian_kernel_sums_to_one():
    assert np.isclose(gaussian_kernel(5, 1.0).sum(), 1.0)


def test_sobel_constant_image_has_no_edges():
    _, _, magnitude = sobel_edges(np.full((8, 8), 100, dtype=np.uint8))
    assert np.all(magnitude == 0)


def test_fourier_zoom_doubles_dimensions_for_odd_shapes():
    image = np.arange(35, dtype=np.uint8).reshape(5, 7)
    zoomed = fourier_zoom(image, 2)
    assert zoomed.shape == (10, 14)
    assert zoomed.dtype == np.uint8


def test_fourier_filters_return_original_shape():
    image = np.zeros((11, 13), dtype=np.uint8)
    assert fourier_filter(image, 2, "low").shape == image.shape
    assert fourier_filter(image, 2, "high").shape == image.shape
