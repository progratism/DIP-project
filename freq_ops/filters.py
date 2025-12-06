import numpy as np
from core.utils import to_uint8
from .fourier import fft_image, ifft_image


def fft_image(img):
    f = np.fft.fft2(img)
    fshift = np.fft.fftshift(f)
    return fshift


def ifft_image(fshift):
    f_ishift = np.fft.ifftshift(fshift)
    img_back = np.fft.ifft2(f_ishift)
    img_back = np.abs(img_back)
    return img_back



def compute_magnitude_spectrum(img):
    """
    Returns a uint8 image of the log magnitude spectrum of img.
    """
    fshift = fft_image(img)
    magnitude = np.log1p(np.abs(fshift))  # log(1 + |F(u,v)|)
    if magnitude.max() > 0:
        magnitude = magnitude / magnitude.max()
    spectrum = to_uint8(magnitude)
    return spectrum



def _distance_grid(shape):
    rows, cols = shape
    u = np.arange(-rows // 2, rows // 2)
    v = np.arange(-cols // 2, cols // 2)
    V, U = np.meshgrid(v, u)
    return np.sqrt(U**2 + V**2)


# ---------- FILTER MASKS ----------

def ideal_lowpass(shape, D0):
    D = _distance_grid(shape)
    H = (D <= D0).astype(float)
    return H


def ideal_highpass(shape, D0):
    D = _distance_grid(shape)
    H = (D > D0).astype(float)
    return H


def gaussian_lowpass(shape, D0):
    D = _distance_grid(shape)
    H = np.exp(-(D**2) / (2 * (D0**2) + 1e-6))
    return H


def gaussian_highpass(shape, D0):
    # 1 - LPF
    return 1.0 - gaussian_lowpass(shape, D0)


def butterworth_lowpass(shape, D0, n=2):
    D = _distance_grid(shape)
    H = 1.0 / (1.0 + (D / (D0 + 1e-6)) ** (2 * n))
    return H


def butterworth_highpass(shape, D0, n=2):
    # 1 - LPF
    return 1.0 - butterworth_lowpass(shape, D0, n=n)


# ---------- APPLY HELPERS ----------

def _apply_freq_mask(img, H):
    fshift = fft_image(img)
    G = fshift * H
    img_back = ifft_image(G)
    img_back = img_back / img_back.max() if img_back.max() > 0 else img_back
    out = to_uint8(img_back)
    mag_in = np.log1p(np.abs(fshift))
    mag_out = np.log1p(np.abs(G))
    return out, H, mag_in, mag_out


def apply_ideal_lowpass(img, D0):
    H = ideal_lowpass(img.shape, D0)
    return _apply_freq_mask(img, H)


def apply_ideal_highpass(img, D0):
    H = ideal_highpass(img.shape, D0)
    return _apply_freq_mask(img, H)


def apply_gaussian_lowpass(img, D0):
    H = gaussian_lowpass(img.shape, D0)
    return _apply_freq_mask(img, H)


def apply_gaussian_highpass(img, D0):
    H = gaussian_highpass(img.shape, D0)
    return _apply_freq_mask(img, H)


def apply_butterworth_lowpass(img, D0, n=2):
    H = butterworth_lowpass(img.shape, D0, n=n)
    return _apply_freq_mask(img, H)


def apply_butterworth_highpass(img, D0, n=2):
    H = butterworth_highpass(img.shape, D0, n=n)
    return _apply_freq_mask(img, H)
