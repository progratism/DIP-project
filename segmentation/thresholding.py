import cv2
import numpy as np

def global_threshold(img, t):
    _, out = cv2.threshold(img, t, 255, cv2.THRESH_BINARY)
    return out

def adaptive_mean(img, block_size=11, C=2):
    if block_size % 2 == 0:
        block_size += 1
    out = cv2.adaptiveThreshold(
        img, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        block_size,
        C
    )
    return out

def adaptive_gaussian(img, block_size=11, C=2):
    if block_size % 2 == 0:
        block_size += 1
    out = cv2.adaptiveThreshold(
        img, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        C
    )
    
    return out

def visualize_segmentation(original_gray, mask):
    """
    original_gray: grayscale uint8 image
    mask: binary uint8 image (0 or 255) from thresholding
    Returns:
        overlay_bgr: BGR image with mask overlaid in color
        mask_bgr: 3-channel version of mask (for display)
    """
    # Convert original to BGR so we can color overlay
    original_bgr = cv2.cvtColor(original_gray, cv2.COLOR_GRAY2BGR)

    # Create a color version of mask (e.g. red for segmented)
    mask_bool = mask > 0
    color = (0, 0, 255)  # red in BGR
    overlay = original_bgr.copy()
    overlay[mask_bool] = color

    # Blend original and overlay for semi-transparent effect
    alpha = 0.5  # transparency
    overlay_bgr = cv2.addWeighted(original_bgr, 1 - alpha, overlay, alpha, 0)

    # Also create a 3-channel mask image for side-by-side display
    mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

    return overlay_bgr, mask_bgr

