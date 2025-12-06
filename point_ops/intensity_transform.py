import numpy as np
from core.utils import to_float, to_uint8

def log_transform(img, c=1.0):
    f = to_float(img)
    g = c * np.log1p(f)
    g /= g.max() if g.max() > 0 else 1
    return to_uint8(g)

def gamma_transform(img, gamma=1.0):
    f = to_float(img)
    g = np.power(f, gamma)
    return to_uint8(g)

def linear_transform(img, a=1.0, b=0.0):
    f = to_float(img)
    g = a * f + b
    g = np.clip(g, 0, 1)
    return to_uint8(g)

def piecewise_linear(img, r1, s1, r2, s2):
    f = to_float(img)
    g = np.zeros_like(f)
    r1, r2 = r1 / 255.0, r2 / 255.0
    s1, s2 = s1 / 255.0, s2 / 255.0
    # segment 1
    idx1 = f <= r1
    g[idx1] = (s1 / r1) * f[idx1] if r1 > 0 else 0
    # segment 2
    idx2 = (f > r1) & (f <= r2)
    g[idx2] = ((s2 - s1) / (r2 - r1)) * (f[idx2] - r1) + s1
    # segment 3
    idx3 = f > r2
    g[idx3] = ((1 - s2) / (1 - r2)) * (f[idx3] - r2) + s2
    g = np.clip(g, 0, 1)
    return to_uint8(g)
