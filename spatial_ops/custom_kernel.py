import cv2
import numpy as np

def apply_custom_kernel(img, kernel):
    kernel = np.array(kernel, dtype="float32")
    return cv2.filter2D(img, -1, kernel)
