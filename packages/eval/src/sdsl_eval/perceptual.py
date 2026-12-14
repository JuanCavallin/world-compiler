"""RGB structural similarity with an 11-pixel Gaussian window."""


def render_ssim(reference, candidate):
    import numpy as np
    from PIL import Image

    def load(path):
        with Image.open(path) as image:
            return np.asarray(image.convert("RGB"), dtype=np.float64) / 255

    a, b = load(reference), load(candidate)
    if a.shape != b.shape or min(a.shape[:2]) < 11:
        raise ValueError("Expected matching images at least 11 pixels wide and high")
    weights = np.exp(-0.5 * (np.arange(-5, 6) / 1.5) ** 2)
    weights /= weights.sum()

    def blur(array):
        for axis in (0, 1):
            windows = np.lib.stride_tricks.sliding_window_view(array, 11, axis=axis)
            array = windows @ weights
        return array

    x, y = blur(a), blur(b)
    variance = blur(a * a + b * b) - x * x - y * y
    covariance = blur(a * b) - x * y
    luminance = (2 * x * y + 0.01**2) / (x * x + y * y + 0.01**2)
    return float(
        np.clip(np.mean(luminance * (2 * covariance + 0.03**2) / (variance + 0.03**2)), -1, 1)
    )
