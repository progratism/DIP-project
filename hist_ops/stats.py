import numpy as np

def compute_stats(img):
    vals = img.astype("float32")
    mean = float(vals.mean())
    var = float(vals.var())
    # entropy
    hist, _ = np.histogram(vals, bins=256, range=(0, 255), density=True)
    hist = hist[hist > 0]
    entropy = float(-np.sum(hist * np.log2(hist)))
    return mean, var, entropy
