import cv2
import numpy as np
from core.utils import to_float, to_uint8

def contrast_stretch(img):
    f = to_float(img)
    min_v, max_v = f.min(), f.max()
    if max_v - min_v < 1e-6:
        return img.copy()
    g = (f - min_v) / (max_v - min_v)
    return to_uint8(g)

def hist_equalize(img):
    return cv2.equalizeHist(img)
