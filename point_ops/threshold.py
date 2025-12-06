import cv2

def apply_threshold(img, t):
    _, out = cv2.threshold(img, t, 255, cv2.THRESH_BINARY)
    return out

def apply_otsu(img):
    _, out = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return out
