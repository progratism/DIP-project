import cv2
import numpy as np

def sobel(img, direction="x", ksize=3):
    dx, dy = (1, 0) if direction == "x" else (0, 1)
    sob = cv2.Sobel(img, cv2.CV_64F, dx, dy, ksize=ksize)
    sob = cv2.convertScaleAbs(sob)
    return sob

def sobel_combined(img, ksize=3):
    sx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=ksize)
    sy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=ksize)
    mag = cv2.magnitude(sx, sy)
    mag = cv2.convertScaleAbs(mag)
    return mag

def laplacian(img, ksize=3):
    lap = cv2.Laplacian(img, cv2.CV_64F, ksize=ksize)
    lap = cv2.convertScaleAbs(lap)
    return lap
