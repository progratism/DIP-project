import numpy as np

def to_float(img):
    return img.astype("float32") / 255.0

def to_uint8(img):
    img = np.clip(img * 255.0, 0, 255)
    return img.astype("uint8")
