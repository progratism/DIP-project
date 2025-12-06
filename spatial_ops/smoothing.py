import cv2

def mean_filter(img, ksize=3):
    return cv2.blur(img, (ksize, ksize))

def gaussian_filter(img, ksize=3, sigma=1.0):
    if ksize % 2 == 0:
        ksize += 1
    return cv2.GaussianBlur(img, (ksize, ksize), sigma)

def median_filter(img, ksize=3):
    if ksize % 2 == 0:
        ksize += 1
    return cv2.medianBlur(img, ksize)
