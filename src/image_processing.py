"""Fundamental image-processing algorithms implemented with NumPy."""
from __future__ import annotations

import numpy as np


def split_rgb(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    image = _validate_rgb(image)
    return image[..., 0], image[..., 1], image[..., 2]


def rgb_to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert an RGB image to grayscale using ITU-R BT.601 luma weights."""
    image = _validate_rgb(image).astype(np.float32)
    gray = 0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2]
    return np.clip(np.rint(gray), 0, 255).astype(np.uint8)


def convolve2d(image: np.ndarray, kernel: np.ndarray, padding: str = "reflect") -> np.ndarray:
    """Apply a 2D convolution to a grayscale image.

    The kernel is flipped, as required by mathematical convolution (rather than
    cross-correlation). Floating-point output is preserved for derivative filters.
    """
    image = _validate_gray(image).astype(np.float32)
    kernel = np.asarray(kernel, dtype=np.float32)
    if kernel.ndim != 2 or any(dim % 2 == 0 for dim in kernel.shape):
        raise ValueError("kernel must be a 2D array with odd dimensions")
    if padding not in {"reflect", "edge", "constant"}:
        raise ValueError("padding must be 'reflect', 'edge', or 'constant'")

    py, px = kernel.shape[0] // 2, kernel.shape[1] // 2
    padded = np.pad(image, ((py, py), (px, px)), mode=padding)
    flipped = kernel[::-1, ::-1]
    out = np.empty(image.shape, dtype=np.float32)
    for y in range(image.shape[0]):
        for x in range(image.shape[1]):
            patch = padded[y:y + kernel.shape[0], x:x + kernel.shape[1]]
            out[y, x] = np.sum(patch * flipped, dtype=np.float64)
    return out


def threshold_filter(image: np.ndarray, threshold: float = 127) -> np.ndarray:
    image = _validate_gray(image)
    return np.where(image > threshold, 255, 0).astype(np.uint8)


def median_filter(image: np.ndarray, size: int = 3) -> np.ndarray:
    image = _validate_gray(image)
    _validate_odd_size(size)
    pad = size // 2
    padded = np.pad(image, pad, mode="reflect")
    out = np.empty(image.shape, dtype=np.uint8)
    for y in range(image.shape[0]):
        for x in range(image.shape[1]):
            out[y, x] = np.median(padded[y:y + size, x:x + size])
    return out


def gaussian_kernel(size: int = 5, sigma: float = 1.0) -> np.ndarray:
    _validate_odd_size(size)
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    coords = np.arange(size, dtype=np.float32) - size // 2
    xx, yy = np.meshgrid(coords, coords)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return (kernel / kernel.sum()).astype(np.float32)


def gaussian_filter(image: np.ndarray, size: int = 5, sigma: float = 1.0) -> np.ndarray:
    return np.clip(convolve2d(image, gaussian_kernel(size, sigma)), 0, 255).round().astype(np.uint8)


def box_blur(image: np.ndarray, size: int = 3) -> np.ndarray:
    _validate_odd_size(size)
    kernel = np.ones((size, size), dtype=np.float32) / (size * size)
    return np.clip(convolve2d(image, kernel), 0, 255).round().astype(np.uint8)


def sobel_edges(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    image = _validate_gray(image)
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
    gx = convolve2d(image, kx)
    gy = convolve2d(image, ky)
    magnitude = np.hypot(gx, gy)
    max_value = float(magnitude.max())
    display = np.zeros_like(magnitude, dtype=np.uint8) if max_value == 0 else np.clip(
        magnitude * (255.0 / max_value), 0, 255
    ).round().astype(np.uint8)
    return gx, gy, display


def fourier_spectrum(image: np.ndarray) -> np.ndarray:
    image = _validate_gray(image).astype(np.float32)
    return np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(image))))


def fourier_filter(image: np.ndarray, radius: float, mode: str = "low") -> np.ndarray:
    """Ideal circular low-pass or high-pass filter in the frequency domain."""
    image = _validate_gray(image).astype(np.float32)
    if radius <= 0:
        raise ValueError("radius must be positive")
    if mode not in {"low", "high"}:
        raise ValueError("mode must be 'low' or 'high'")
    rows, cols = image.shape
    yy, xx = np.ogrid[:rows, :cols]
    distance = np.sqrt((yy - rows // 2) ** 2 + (xx - cols // 2) ** 2)
    mask = distance <= radius
    if mode == "high":
        mask = ~mask
    spectrum = np.fft.fftshift(np.fft.fft2(image))
    filtered = spectrum * mask
    return np.fft.ifft2(np.fft.ifftshift(filtered)).real.astype(np.float32)


def fourier_zoom(image: np.ndarray, factor: float = 2.0) -> np.ndarray:
    """Increase image dimensions by zero-padding its centered Fourier spectrum.

    This is periodic-bandlimited interpolation; ringing can occur near sharp edges.
    """
    image = _validate_gray(image).astype(np.float32)
    if factor <= 1:
        raise ValueError("factor must be greater than 1")
    old_h, old_w = image.shape
    new_h, new_w = int(round(old_h * factor)), int(round(old_w * factor))
    old_spectrum = np.fft.fftshift(np.fft.fft2(image))
    new_spectrum = np.zeros((new_h, new_w), dtype=np.complex128)

    # Copy the common centered frequency rectangle. The asymmetric split handles
    # odd dimensions without dropping or shifting a frequency bin.
    copy_h, copy_w = min(old_h, new_h), min(old_w, new_w)
    old_y0, new_y0 = (old_h - copy_h) // 2, (new_h - copy_h) // 2
    old_x0, new_x0 = (old_w - copy_w) // 2, (new_w - copy_w) // 2
    new_spectrum[new_y0:new_y0 + copy_h, new_x0:new_x0 + copy_w] = (
        old_spectrum[old_y0:old_y0 + copy_h, old_x0:old_x0 + copy_w]
    )
    zoomed = np.fft.ifft2(np.fft.ifftshift(new_spectrum)).real
    zoomed *= (new_h * new_w) / (old_h * old_w)
    return np.clip(np.rint(zoomed), 0, 255).astype(np.uint8)


def _validate_rgb(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("expected an RGB image with shape (height, width, 3)")
    return arr


def _validate_gray(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim != 2:
        raise ValueError("expected a 2D grayscale image")
    return arr


def _validate_odd_size(size: int) -> None:
    if not isinstance(size, (int, np.integer)) or size < 1 or size % 2 == 0:
        raise ValueError("filter size must be a positive odd integer")
