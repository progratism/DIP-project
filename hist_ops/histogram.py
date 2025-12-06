import cv2
import matplotlib.pyplot as plt

def show_histogram(img, title="Histogram"):
    hist = cv2.calcHist([img], [0], None, [256], [0, 256])
    plt.figure()
    plt.title(title)
    plt.plot(hist)
    plt.xlim([0, 256])
    plt.show()

def equalize_hist(img):
    return cv2.equalizeHist(img)
