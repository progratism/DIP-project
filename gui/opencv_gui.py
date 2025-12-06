import cv2
import numpy as np

from core.io import load_image
from point_ops.threshold import apply_threshold, apply_otsu
from point_ops.intensity_transform import (
    log_transform,
    gamma_transform,
    linear_transform,
    piecewise_linear,
)
from point_ops.contrast import contrast_stretch, hist_equalize
from spatial_ops.smoothing import mean_filter, gaussian_filter, median_filter
from spatial_ops.edges import sobel_combined, laplacian, sobel
from spatial_ops.custom_kernel import apply_custom_kernel
from freq_ops.filters import (
    apply_ideal_lowpass,
    apply_ideal_highpass,
    apply_gaussian_lowpass,
    apply_gaussian_highpass,
    apply_butterworth_lowpass,
    apply_butterworth_highpass,
    compute_magnitude_spectrum,
)
from hist_ops.histogram import show_histogram, equalize_hist
from hist_ops.stats import compute_stats
from segmentation.thresholding import (
    global_threshold,
    adaptive_mean,
    adaptive_gaussian,
    visualize_segmentation,
)


original_img = None


def nothing(x):
    pass


# ---------- POINT PROCESSING ----------

def show_threshold_window():
    cv2.namedWindow("Threshold")
    cv2.createTrackbar("T", "Threshold", 127, 255, nothing)
    while True:
        t = cv2.getTrackbarPos("T", "Threshold")
        out = apply_threshold(original_img, t)
        both = cv2.hconcat([original_img, out])
        cv2.imshow("Threshold", both)
        key = cv2.waitKey(30) & 0xFF
        if key == 27 or key == ord("q"):
            cv2.destroyWindow("Threshold")
            break


def show_otsu_window():
    out = apply_otsu(original_img)
    both = cv2.hconcat([original_img, out])
    cv2.imshow("Otsu Threshold", both)
    cv2.waitKey(0)
    cv2.destroyWindow("Otsu Threshold")


def show_log_transform_window():
    cv2.namedWindow("Log")
    cv2.createTrackbar("c_x10", "Log", 10, 50, nothing)
    while True:
        c10 = cv2.getTrackbarPos("c_x10", "Log")
        c = max(c10 / 10.0, 0.1)
        out = log_transform(original_img, c=c)
        both = cv2.hconcat([original_img, out])
        cv2.imshow("Log", both)
        key = cv2.waitKey(30) & 0xFF
        if key == 27 or key == ord("q"):
            cv2.destroyWindow("Log")
            break


def show_gamma_window():
    cv2.namedWindow("Gamma")
    cv2.createTrackbar("gamma_x10", "Gamma", 10, 50, nothing)
    while True:
        g10 = cv2.getTrackbarPos("gamma_x10", "Gamma")
        gamma = max(g10 / 10.0, 0.1)
        out = gamma_transform(original_img, gamma)
        both = cv2.hconcat([original_img, out])
        cv2.imshow("Gamma", both)
        key = cv2.waitKey(30) & 0xFF
        if key == 27 or key == ord("q"):
            cv2.destroyWindow("Gamma")
            break


def show_linear_window():
    cv2.namedWindow("Linear")
    cv2.createTrackbar("a_x10", "Linear", 10, 30, nothing)
    cv2.createTrackbar("b_x10", "Linear", 0, 20, nothing)
    while True:
        a10 = cv2.getTrackbarPos("a_x10", "Linear")
        b10 = cv2.getTrackbarPos("b_x10", "Linear")
        a = a10 / 10.0
        b = b10 / 10.0
        out = linear_transform(original_img, a=a, b=b)
        both = cv2.hconcat([original_img, out])
        cv2.imshow("Linear", both)
        key = cv2.waitKey(30) & 0xFF
        if key == 27 or key == ord("q"):
            cv2.destroyWindow("Linear")
            break


def show_piecewise_window():
    cv2.namedWindow("Piecewise")
    cv2.createTrackbar("r1", "Piecewise", 50, 255, nothing)
    cv2.createTrackbar("s1", "Piecewise", 0, 255, nothing)
    cv2.createTrackbar("r2", "Piecewise", 150, 255, nothing)
    cv2.createTrackbar("s2", "Piecewise", 255, 255, nothing)
    while True:
        r1 = cv2.getTrackbarPos("r1", "Piecewise")
        s1 = cv2.getTrackbarPos("s1", "Piecewise")
        r2 = cv2.getTrackbarPos("r2", "Piecewise")
        s2 = cv2.getTrackbarPos("s2", "Piecewise")
        if r2 <= r1:
            r2 = r1 + 1
        out = piecewise_linear(original_img, r1, s1, r2, s2)
        both = cv2.hconcat([original_img, out])
        cv2.imshow("Piecewise", both)
        key = cv2.waitKey(30) & 0xFF
        if key == 27 or key == ord("q"):
            cv2.destroyWindow("Piecewise")
            break


def show_contrast_stretch_window():
    out = contrast_stretch(original_img)
    both = cv2.hconcat([original_img, out])
    cv2.imshow("Contrast Stretch", both)
    cv2.waitKey(0)
    cv2.destroyWindow("Contrast Stretch")


def show_hist_equalization_window():
    out = hist_equalize(original_img)
    both = cv2.hconcat([original_img, out])
    cv2.imshow("Hist Equalization", both)
    cv2.waitKey(0)
    cv2.destroyWindow("Hist Equalization")


# ---------- SPATIAL FILTERING ----------

def show_mean_filter_window():
    cv2.namedWindow("Mean")
    cv2.createTrackbar("ksize", "Mean", 3, 31, nothing)
    while True:
        k = cv2.getTrackbarPos("ksize", "Mean")
        if k < 1:
            k = 1
        if k % 2 == 0:
            k += 1
        out = mean_filter(original_img, k)
        both = cv2.hconcat([original_img, out])
        cv2.imshow("Mean", both)
        key = cv2.waitKey(30) & 0xFF
        if key == 27 or key == ord("q"):
            cv2.destroyWindow("Mean")
            break


def show_gaussian_smoothing_window():
    cv2.namedWindow("Gaussian")
    cv2.createTrackbar("ksize", "Gaussian", 3, 31, nothing)
    cv2.createTrackbar("sigma", "Gaussian", 10, 100, nothing)
    while True:
        k = cv2.getTrackbarPos("ksize", "Gaussian")
        if k < 1:
            k = 1
        if k % 2 == 0:
            k += 1
        s10 = cv2.getTrackbarPos("sigma", "Gaussian")
        sigma = max(s10 / 10.0, 0.1)
        out = gaussian_filter(original_img, k, sigma)
        both = cv2.hconcat([original_img, out])
        cv2.imshow("Gaussian", both)
        key = cv2.waitKey(30) & 0xFF
        if key == 27 or key == ord("q"):
            cv2.destroyWindow("Gaussian")
            break


def show_median_filter_window():
    cv2.namedWindow("Median")
    cv2.createTrackbar("ksize", "Median", 3, 31, nothing)
    while True:
        k = cv2.getTrackbarPos("ksize", "Median")
        if k < 1:
            k = 1
        if k % 2 == 0:
            k += 1
        out = median_filter(original_img, k)
        both = cv2.hconcat([original_img, out])
        cv2.imshow("Median", both)
        key = cv2.waitKey(30) & 0xFF
        if key == 27 or key == ord("q"):
            cv2.destroyWindow("Median")
            break


def show_sobel_x_window():
    out = sobel(original_img, direction="x", ksize=3)
    both = cv2.hconcat([original_img, out])
    cv2.imshow("Sobel X", both)
    cv2.waitKey(0)
    cv2.destroyWindow("Sobel X")


def show_sobel_y_window():
    out = sobel(original_img, direction="y", ksize=3)
    both = cv2.hconcat([original_img, out])
    cv2.imshow("Sobel Y", both)
    cv2.waitKey(0)
    cv2.destroyWindow("Sobel Y")


def show_sobel_combined_window():
    out = sobel_combined(original_img, ksize=3)
    both = cv2.hconcat([original_img, out])
    cv2.imshow("Sobel Combined", both)
    cv2.waitKey(0)
    cv2.destroyWindow("Sobel Combined")



def show_laplacian_window():
    out = laplacian(original_img, ksize=3)
    both = cv2.hconcat([original_img, out])
    cv2.imshow("Laplacian", both)
    cv2.waitKey(0)
    cv2.destroyWindow("Laplacian")

def show_custom_kernel_window():
    print("Enter custom kernel rows, separated by semicolons.")
    print("Example (3x3 sharpen): 0 -1 0; -1 5 -1; 0 -1 0")
    text = input("Kernel: ").strip()
    if not text:
        return

    try:
        rows = text.split(";")
        kernel_list = []
        for r in rows:
            nums = [float(x) for x in r.strip().split()]
            kernel_list.append(nums)

        # Ensure rectangular matrix
        cols = len(kernel_list[0])
        for r in kernel_list:
            if len(r) != cols:
                print("All rows must have same number of elements.")
                return

        kernel = np.array(kernel_list, dtype="float32")
    except Exception as e:
        print("Error parsing kernel:", e)
        return

    out = apply_custom_kernel(original_img, kernel)
    both = cv2.hconcat([original_img, out])
    cv2.imshow("Custom Kernel", both)
    cv2.waitKey(0)
    cv2.destroyWindow("Custom Kernel")


# ---------- FREQUENCY DOMAIN: SEPARATE WINDOWS ----------

def _max_cutoff():
    rows, cols = original_img.shape
    return int(np.sqrt(rows**2 + cols**2) / 2)


def show_ideal_lowpass_window():
    cv2.namedWindow("Ideal LPF")
    maxD0 = _max_cutoff()
    cv2.createTrackbar("D0", "Ideal LPF", 30, maxD0, nothing)
    while True:
        D0 = max(cv2.getTrackbarPos("D0", "Ideal LPF"), 1)
        out, _, _, _ = apply_ideal_lowpass(original_img, D0)
        both = cv2.hconcat([original_img, out])
        cv2.imshow("Ideal LPF", both)
        key = cv2.waitKey(30) & 0xFF
        if key == 27 or key == ord("q"):
            cv2.destroyWindow("Ideal LPF")
            break


def show_ideal_highpass_window():
    cv2.namedWindow("Ideal HPF")
    maxD0 = _max_cutoff()
    cv2.createTrackbar("D0", "Ideal HPF", 30, maxD0, nothing)
    while True:
        D0 = max(cv2.getTrackbarPos("D0", "Ideal HPF"), 1)
        out, _, _, _ = apply_ideal_highpass(original_img, D0)
        both = cv2.hconcat([original_img, out])
        cv2.imshow("Ideal HPF", both)
        key = cv2.waitKey(30) & 0xFF
        if key == 27 or key == ord("q"):
            cv2.destroyWindow("Ideal HPF")
            break


def show_gaussian_lowpass_window():
    cv2.namedWindow("Gaussian LPF")
    maxD0 = _max_cutoff()
    cv2.createTrackbar("D0", "Gaussian LPF", 30, maxD0, nothing)
    while True:
        D0 = max(cv2.getTrackbarPos("D0", "Gaussian LPF"), 1)
        out, _, _, _ = apply_gaussian_lowpass(original_img, D0)
        both = cv2.hconcat([original_img, out])
        cv2.imshow("Gaussian LPF", both)
        key = cv2.waitKey(30) & 0xFF
        if key == 27 or key == ord("q"):
            cv2.destroyWindow("Gaussian LPF")
            break


def show_gaussian_highpass_window():
    cv2.namedWindow("Gaussian HPF")
    maxD0 = _max_cutoff()
    cv2.createTrackbar("D0", "Gaussian HPF", 30, maxD0, nothing)
    while True:
        D0 = max(cv2.getTrackbarPos("D0", "Gaussian HPF"), 1)
        out, _, _, _ = apply_gaussian_highpass(original_img, D0)
        both = cv2.hconcat([original_img, out])
        cv2.imshow("Gaussian HPF", both)
        key = cv2.waitKey(30) & 0xFF
        if key == 27 or key == ord("q"):
            cv2.destroyWindow("Gaussian HPF")
            break


def show_butterworth_lowpass_window():
    cv2.namedWindow("Butterworth LPF")
    maxD0 = _max_cutoff()
    cv2.createTrackbar("D0", "Butterworth LPF", 30, maxD0, nothing)
    cv2.createTrackbar("order", "Butterworth LPF", 2, 10, nothing)
    while True:
        D0 = max(cv2.getTrackbarPos("D0", "Butterworth LPF"), 1)
        n = max(cv2.getTrackbarPos("order", "Butterworth LPF"), 1)
        out, _, _, _ = apply_butterworth_lowpass(original_img, D0, n=n)
        both = cv2.hconcat([original_img, out])
        cv2.imshow("Butterworth LPF", both)
        key = cv2.waitKey(30) & 0xFF
        if key == 27 or key == ord("q"):
            cv2.destroyWindow("Butterworth LPF")
            break


def show_butterworth_highpass_window():
    cv2.namedWindow("Butterworth HPF")
    maxD0 = _max_cutoff()
    cv2.createTrackbar("D0", "Butterworth HPF", 30, maxD0, nothing)
    cv2.createTrackbar("order", "Butterworth HPF", 2, 10, nothing)
    while True:
        D0 = max(cv2.getTrackbarPos("D0", "Butterworth HPF"), 1)
        n = max(cv2.getTrackbarPos("order", "Butterworth HPF"), 1)
        out, _, _, _ = apply_butterworth_highpass(original_img, D0, n=n)
        both = cv2.hconcat([original_img, out])
        cv2.imshow("Butterworth HPF", both)
        key = cv2.waitKey(30) & 0xFF
        if key == 27 or key == ord("q"):
            cv2.destroyWindow("Butterworth HPF")
            break


def show_fourier_spectrum_window():
    spectrum = compute_magnitude_spectrum(original_img)
    both = cv2.hconcat([original_img, spectrum])
    cv2.imshow("Fourier Magnitude Spectrum", both)
    cv2.waitKey(0)
    cv2.destroyWindow("Fourier Magnitude Spectrum")


# ---------- HISTOGRAM / STATS ----------

def show_histograms():
    show_histogram(original_img, title="Original Histogram")
    eq = equalize_hist(original_img)
    show_histogram(eq, title="Equalized Histogram")


def show_hist_equalization_window_alt():
    out = equalize_hist(original_img)
    both = cv2.hconcat([original_img, out])
    cv2.imshow("EqualizeHist (cv2)", both)
    cv2.waitKey(0)
    cv2.destroyWindow("EqualizeHist (cv2)")


def print_stats():
    mean, var, ent = compute_stats(original_img)
    print(f"Mean: {mean:.2f}, Var: {var:.2f}, Entropy: {ent:.3f}")


# ---------- SEGMENTATION ----------

def show_global_threshold_window():
    cv2.namedWindow("GlobalThresh")
    cv2.createTrackbar("T", "GlobalThresh", 127, 255, nothing)

    while True:
        t = cv2.getTrackbarPos("T", "GlobalThresh")
        mask = global_threshold(original_img, t)
        overlay, mask_bgr = visualize_segmentation(original_img, mask)

        # Stack: original | mask | overlay
        orig_bgr = cv2.cvtColor(original_img, cv2.COLOR_GRAY2BGR)
        both = cv2.hconcat([orig_bgr, mask_bgr, overlay])

        cv2.imshow("GlobalThresh", both)
        key = cv2.waitKey(30) & 0xFF
        if key == 27 or key == ord("q"):
            cv2.destroyWindow("GlobalThresh")
            break



def show_adaptive_mean_window():
    cv2.namedWindow("AdaptiveMean")
    cv2.createTrackbar("block", "AdaptiveMean", 11, 51, nothing)
    cv2.createTrackbar("C", "AdaptiveMean", 2, 20, nothing)

    while True:
        b = cv2.getTrackbarPos("block", "AdaptiveMean")
        if b < 3:
            b = 3
        if b % 2 == 0:
            b += 1
        C = cv2.getTrackbarPos("C", "AdaptiveMean")

        mask = adaptive_mean(original_img, block_size=b, C=C)
        overlay, mask_bgr = visualize_segmentation(original_img, mask)

        orig_bgr = cv2.cvtColor(original_img, cv2.COLOR_GRAY2BGR)
        both = cv2.hconcat([orig_bgr, mask_bgr, overlay])

        cv2.imshow("AdaptiveMean", both)
        key = cv2.waitKey(30) & 0xFF
        if key == 27 or key == ord("q"):
            cv2.destroyWindow("AdaptiveMean")
            break



def show_adaptive_gaussian_window():
    cv2.namedWindow("AdaptiveGauss")
    cv2.createTrackbar("block", "AdaptiveGauss", 11, 51, nothing)
    cv2.createTrackbar("C", "AdaptiveGauss", 2, 20, nothing)

    while True:
        b = cv2.getTrackbarPos("block", "AdaptiveGauss")
        if b < 3:
            b = 3
        if b % 2 == 0:
            b += 1
        C = cv2.getTrackbarPos("C", "AdaptiveGauss")

        mask = adaptive_gaussian(original_img, block_size=b, C=C)
        overlay, mask_bgr = visualize_segmentation(original_img, mask)

        orig_bgr = cv2.cvtColor(original_img, cv2.COLOR_GRAY2BGR)
        both = cv2.hconcat([orig_bgr, mask_bgr, overlay])

        cv2.imshow("AdaptiveGauss", both)
        key = cv2.waitKey(30) & 0xFF
        if key == 27 or key == ord("q"):
            cv2.destroyWindow("AdaptiveGauss")
            break



# ---------- MAIN MENU ----------

def main_gui(image_path):
    global original_img
    original_img = load_image(image_path, grayscale=True)
    if original_img is None:
        print("Failed to load image:", image_path)
        return

    while True:
        cv2.imshow("Original", original_img)
        print("\nMenu:")
        print("1 - Point: Threshold")
        print("2 - Point: Otsu Threshold")
        print("3 - Point: Log Transform")
        print("4 - Point: Gamma Transform")
        print("5 - Point: Linear Transform")
        print("6 - Point: Piecewise Linear")
        print("7 - Point: Contrast Stretch")
        print("8 - Point: Histogram Equalization")

        print("9 - Spatial: Mean Filter")
        print("a - Spatial: Gaussian Filter")
        print("b - Spatial: Median Filter")
        print("c - Spatial: Sobel X")
        print("t - Spatial: Sobel Y")
        print("s - Spatial: Sobel Combined")
        print("d - Spatial: Laplacian")
        print("r - Spatial: Custom Kernel")

        print("e - Freq: Ideal Low-Pass")
        print("f - Freq: Ideal High-Pass")
        print("g - Freq: Gaussian Low-Pass")
        print("h - Freq: Gaussian High-Pass")
        print("i - Freq: Butterworth Low-Pass")
        print("j - Freq: Butterworth High-Pass")
        print("k - Freq: Show Fourier Magnitude Spectrum")

        print("l - Histogram: Show Histograms")
        print("m - Histogram: Equalize (cv2.equalizeHist)")
        print("n - Stats: Mean/Var/Entropy")

        print("o - Segmentation: Global Threshold")
        print("p - Segmentation: Adaptive Mean")
        print("q - Segmentation: Adaptive Gaussian")

        print("0 - Exit")

        key = cv2.waitKey(0) & 0xFF

        if key == ord("1"):
            show_threshold_window()
        elif key == ord("2"):
            show_otsu_window()
        elif key == ord("3"):
            show_log_transform_window()
        elif key == ord("4"):
            show_gamma_window()
        elif key == ord("5"):
            show_linear_window()
        elif key == ord("6"):
            show_piecewise_window()
        elif key == ord("7"):
            show_contrast_stretch_window()
        elif key == ord("8"):
            show_hist_equalization_window()

        elif key == ord("9"):
            show_mean_filter_window()
        elif key == ord("a"):
            show_gaussian_smoothing_window()
        elif key == ord("b"):
            show_median_filter_window()
        elif key == ord("c"):
            show_sobel_x_window()
        elif key == ord("t"):
            show_sobel_y_window()
        elif key == ord("s"):
            show_sobel_combined_window()
        elif key == ord("d"):
            show_laplacian_window()

        elif key == ord("r"):
            show_custom_kernel_window()


        elif key == ord("e"):
            show_ideal_lowpass_window()
        elif key == ord("f"):
            show_ideal_highpass_window()
        elif key == ord("g"):
            show_gaussian_lowpass_window()
        elif key == ord("h"):
            show_gaussian_highpass_window()
        elif key == ord("i"):
            show_butterworth_lowpass_window()
        elif key == ord("j"):
            show_butterworth_highpass_window()
        elif key == ord("k"):
            show_fourier_spectrum_window()

        elif key == ord("l"):
            show_histograms()
        elif key == ord("m"):
            show_hist_equalization_window_alt()
        elif key == ord("n"):
            print_stats()

        elif key == ord("o"):
            show_global_threshold_window()
        elif key == ord("p"):
            show_adaptive_mean_window()
        elif key == ord("q"):
            show_adaptive_gaussian_window()

        elif key == ord("0") or key == 27:
            break

    cv2.destroyAllWindows()
