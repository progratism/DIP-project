# qt_gui/main_window.py
import sys
import cv2
import numpy as np
from PyQt5.QtWidgets import (
    QMainWindow, QApplication, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QFileDialog, QSlider, QComboBox,
    QDialog, QTextEdit, QDialogButtonBox, QMessageBox, QSizePolicy, QFrame
)

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap

from core.io import load_image
from point_ops.threshold import apply_threshold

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
from spatial_ops.edges import sobel, sobel_combined, laplacian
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

class KernelDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Custom Kernel")
        self.text_edit = QTextEdit()
        self.text_edit.setPlaceholderText(
            "Enter kernel rows separated by semicolons.\n"
            "Example (3x3 sharpen):\n"
            "0 -1 0; -1 5 -1; 0 -1 0"
        )

        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel,
            Qt.Horizontal, self
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(self.text_edit)
        layout.addWidget(buttons)

    def get_kernel(self):
        """
        Parse the text into a 2D numpy array.
        Raises ValueError on parse problems.
        """
        text = self.text_edit.toPlainText().strip()
        if not text:
            raise ValueError("Kernel text is empty")

        rows = text.split(";")
        kernel_list = []
        for r in rows:
            nums = [float(x) for x in r.strip().split()]
            if not nums:
                continue
            kernel_list.append(nums)

        if not kernel_list:
            raise ValueError("No valid numbers found")

        cols = len(kernel_list[0])
        for r in kernel_list:
            if len(r) != cols:
                raise ValueError("All rows must have the same number of elements")

        return np.array(kernel_list, dtype="float32")
    


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("DIP Tool - PyQt GUI")

        self.original_img = None   # numpy array (grayscale)
        self.current_op = None
        self.processed_img = None

        # --- Widgets ---
        self.label_original = QLabel("Original")
        self.label_original.setAlignment(Qt.AlignCenter)

        self.label_processed = QLabel("Processed")
        self.label_processed.setAlignment(Qt.AlignCenter)

        self.label_original.setScaledContents(False)
        self.label_processed.setScaledContents(False)

        self.label_original.setMinimumSize(120, 120)
        self.label_processed.setMinimumSize(120, 120)

        sp = QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        sp.setHeightForWidth(False)
        self.label_original.setSizePolicy(sp)
        self.label_processed.setSizePolicy(sp)

        # Control area
        self.btn_load = QPushButton("Load Image")
        self.btn_save = QPushButton("Save")
        self.btn_reset = QPushButton("Reset")

        self.btn_load.clicked.connect(self.load_image_dialog)
        self.btn_save.clicked.connect(self.save_image_dialog)
        self.btn_reset.clicked.connect(self.reset_image)
        

        self.slider_param1 = QSlider(Qt.Horizontal)
        self.slider_param1.setMinimum(0)
        self.slider_param1.setMaximum(255)
        self.slider_param1.setValue(127)
        self.slider_param1.valueChanged.connect(self.update_processing)
        self.slider_param1.hide()

        self.slider_param2 = QSlider(Qt.Horizontal)
        self.slider_param2.setMinimum(1)
        self.slider_param2.setMaximum(20)
        self.slider_param2.setValue(2)
        self.slider_param2.valueChanged.connect(self.update_processing)
        self.slider_param2.hide()  # hidden unless needed

        self.label_stats = QLabel("Stats: ")
        self.label_stats.setAlignment(Qt.AlignLeft)

        # --- Layouts ---
        img_layout = QHBoxLayout()
        img_layout.addWidget(self.label_original)
        img_layout.addWidget(self.label_processed)

        control_top = QHBoxLayout()
        control_top.addWidget(self.btn_load)
        control_top.addWidget(self.btn_save)
        control_top.addWidget(self.btn_reset)
        control_top.addWidget(self.slider_param1)
        control_top.addWidget(self.slider_param2)

        button_height = 32
        # --- Point buttons ---
        point_layout = QVBoxLayout()
        lbl_point = QLabel("Point Processing")
        lbl_point.setAlignment(Qt.AlignCenter)

        row1_point = QHBoxLayout()
        row2_point = QHBoxLayout()

        btn_pt_thresh = QPushButton("Threshold")
        btn_pt_otsu = QPushButton("Otsu")
        btn_pt_log = QPushButton("Log")
        btn_pt_gamma = QPushButton("Gamma")
        btn_pt_linear = QPushButton("Linear")
        btn_pt_piece = QPushButton("Piecewise")
        btn_pt_contrast = QPushButton("Contrast")
        btn_pt_histeq = QPushButton("Hist EQ")

        # row 1
        for b in [btn_pt_thresh, btn_pt_otsu, btn_pt_log, btn_pt_gamma]:
            b.setMinimumHeight(button_height)
            row1_point.addWidget(b)

        # row 2
        for b in [btn_pt_linear, btn_pt_piece, btn_pt_contrast, btn_pt_histeq]:
            b.setMinimumHeight(button_height)
            row2_point.addWidget(b)

        point_layout.addWidget(lbl_point)
        point_layout.addLayout(row1_point)
        point_layout.addLayout(row2_point)



        # --- Spatial buttons ---
        spatial_layout = QVBoxLayout()
        lbl_spatial = QLabel("Spatial Filtering")
        lbl_spatial.setAlignment(Qt.AlignCenter)

        row1_spatial = QHBoxLayout()
        row2_spatial = QHBoxLayout()

        btn_sp_mean = QPushButton("Mean")
        btn_sp_gauss = QPushButton("Gaussian")
        btn_sp_median = QPushButton("Median")
        btn_sp_sx = QPushButton("Sobel X")
        btn_sp_sy = QPushButton("Sobel Y")
        btn_sp_sc = QPushButton("Sobel Comb")
        btn_sp_lap = QPushButton("Laplacian")
        btn_sp_custom = QPushButton("Custom")

        # row 1
        for b in [btn_sp_mean, btn_sp_gauss, btn_sp_median, btn_sp_sx]:
            b.setMinimumHeight(button_height)
            row1_spatial.addWidget(b)

        # row 2
        for b in [btn_sp_sy, btn_sp_sc, btn_sp_lap, btn_sp_custom]:
            b.setMinimumHeight(button_height)
            row2_spatial.addWidget(b)

        spatial_layout.addWidget(lbl_spatial)
        spatial_layout.addLayout(row1_spatial)
        spatial_layout.addLayout(row2_spatial)


        # --- Frequency buttons ---
        freq_layout = QVBoxLayout()
        lbl_freq = QLabel("Frequency Domain")
        lbl_freq.setAlignment(Qt.AlignCenter)
        btn_row_freq1 = QHBoxLayout()
        btn_row_freq2 = QHBoxLayout()

        btn_fr_ilp = QPushButton("Ideal LPF")
        btn_fr_ihp = QPushButton("Ideal HPF")
        btn_fr_glp = QPushButton("Gauss LPF")
        btn_fr_ghp = QPushButton("Gauss HPF")
        btn_fr_blp = QPushButton("Butter LPF")
        btn_fr_bhp = QPushButton("Butter HPF")
        btn_fr_fft = QPushButton("Spectrum")

        for b in [btn_fr_ilp, btn_fr_ihp, btn_fr_glp, btn_fr_ghp]:
            btn_row_freq1.addWidget(b)
        for b in [btn_fr_blp, btn_fr_bhp, btn_fr_fft]:
            btn_row_freq2.addWidget(b)

        freq_layout.addWidget(lbl_freq)
        freq_layout.addLayout(btn_row_freq1)
        freq_layout.addLayout(btn_row_freq2)

        for b in [btn_fr_ilp, btn_fr_ihp, btn_fr_glp, btn_fr_ghp,
                btn_fr_blp, btn_fr_bhp, btn_fr_fft]:
            b.setMinimumHeight(button_height)

        # --- Hist & Stats buttons ---
        hist_layout = QVBoxLayout()
        lbl_hist = QLabel("Histogram / Stats")
        lbl_hist.setAlignment(Qt.AlignCenter)

        row1_hist = QHBoxLayout()
        row2_hist = QHBoxLayout()

        btn_hist_show = QPushButton("Show Hists")
        btn_hist_eq = QPushButton("Equalize")
        btn_stats = QPushButton("Stats")

        for b in [btn_hist_show, btn_hist_eq]:
            b.setMinimumHeight(button_height)
            row1_hist.addWidget(b)

        btn_stats.setMinimumHeight(button_height)
        row2_hist.addWidget(btn_stats)

        hist_layout.addWidget(lbl_hist)
        hist_layout.addLayout(row1_hist)
        hist_layout.addLayout(row2_hist)


        # --- Segmentation buttons ---
        seg_layout = QVBoxLayout()
        lbl_seg = QLabel("Segmentation")
        lbl_seg.setAlignment(Qt.AlignCenter)

        row1_seg = QHBoxLayout()
        row2_seg = QHBoxLayout()

        btn_seg_global = QPushButton("Global")
        btn_seg_mean = QPushButton("Adaptive Mean")
        btn_seg_gauss = QPushButton("Adaptive Gauss")

        btn_seg_global.setMinimumHeight(button_height)
        btn_seg_mean.setMinimumHeight(button_height)
        btn_seg_gauss.setMinimumHeight(button_height)

        # Example split: two buttons top, one bottom
        row1_seg.addWidget(btn_seg_global)
        row1_seg.addWidget(btn_seg_mean)
        row2_seg.addWidget(btn_seg_gauss)

        seg_layout.addWidget(lbl_seg)
        seg_layout.addLayout(row1_seg)
        seg_layout.addLayout(row2_seg)


        line1 = QFrame()
        line1.setFrameShape(QFrame.VLine)
        line1.setFrameShadow(QFrame.Sunken)

        line2 = QFrame()
        line2.setFrameShape(QFrame.VLine)
        line2.setFrameShadow(QFrame.Sunken)

        line3 = QFrame()
        line3.setFrameShape(QFrame.VLine)
        line3.setFrameShadow(QFrame.Sunken)

        line4 = QFrame()
        line4.setFrameShape(QFrame.VLine)
        line4.setFrameShadow(QFrame.Sunken)

        section_layout = QHBoxLayout()
        section_layout.addLayout(point_layout)
        section_layout.addWidget(line1)
        section_layout.addLayout(spatial_layout)
        section_layout.addWidget(line2)
        section_layout.addLayout(freq_layout)
        section_layout.addWidget(line3)
        section_layout.addLayout(hist_layout)
        section_layout.addWidget(line4) 
        section_layout.addLayout(seg_layout)


        main_widget = QWidget()
        main_layout = QVBoxLayout(main_widget)
        main_layout.addLayout(img_layout, stretch=3)        # images
        main_layout.addLayout(control_top)                  # buttons + sliders
        main_layout.addLayout(section_layout, stretch=2)    # filter sections, more space
        main_layout.addWidget(self.label_stats)


        btn_pt_thresh.clicked.connect(lambda: self.select_op("Point: Threshold"))
        btn_pt_otsu.clicked.connect(lambda: self.select_op("Point: Otsu Threshold"))
        btn_pt_log.clicked.connect(lambda: self.select_op("Point: Log Transform"))
        btn_pt_gamma.clicked.connect(lambda: self.select_op("Point: Gamma Transform"))
        btn_pt_linear.clicked.connect(lambda: self.select_op("Point: Linear Transform"))
        btn_pt_piece.clicked.connect(lambda: self.select_op("Point: Piecewise Linear"))
        btn_pt_contrast.clicked.connect(lambda: self.select_op("Point: Contrast Stretch"))
        btn_pt_histeq.clicked.connect(lambda: self.select_op("Point: Histogram Equalization"))

        btn_sp_mean.clicked.connect(lambda: self.select_op("Spatial: Mean Filter"))
        btn_sp_gauss.clicked.connect(lambda: self.select_op("Spatial: Gaussian Filter"))
        btn_sp_median.clicked.connect(lambda: self.select_op("Spatial: Median Filter"))
        btn_sp_sx.clicked.connect(lambda: self.select_op("Spatial: Sobel X"))
        btn_sp_sy.clicked.connect(lambda: self.select_op("Spatial: Sobel Y"))
        btn_sp_sc.clicked.connect(lambda: self.select_op("Spatial: Sobel Combined"))
        btn_sp_lap.clicked.connect(lambda: self.select_op("Spatial: Laplacian"))
        btn_sp_custom.clicked.connect(lambda: self.select_op("Spatial: Custom Kernel"))

        btn_fr_ilp.clicked.connect(lambda: self.select_op("Freq: Ideal Low-Pass"))
        btn_fr_ihp.clicked.connect(lambda: self.select_op("Freq: Ideal High-Pass"))
        btn_fr_glp.clicked.connect(lambda: self.select_op("Freq: Gaussian Low-Pass"))
        btn_fr_ghp.clicked.connect(lambda: self.select_op("Freq: Gaussian High-Pass"))
        btn_fr_blp.clicked.connect(lambda: self.select_op("Freq: Butterworth Low-Pass"))
        btn_fr_bhp.clicked.connect(lambda: self.select_op("Freq: Butterworth High-Pass"))
        btn_fr_fft.clicked.connect(lambda: self.select_op("Freq: Fourier Magnitude Spectrum"))

        btn_hist_show.clicked.connect(lambda: self.select_op("Histogram: Show Histograms"))
        btn_hist_eq.clicked.connect(lambda: self.select_op("Histogram: Equalize (cv2.equalizeHist)"))
        btn_stats.clicked.connect(lambda: self.select_op("Stats: Mean/Var/Entropy"))

        btn_seg_global.clicked.connect(lambda: self.select_op("Seg: Global Threshold"))
        btn_seg_mean.clicked.connect(lambda: self.select_op("Seg: Adaptive Mean"))
        btn_seg_gauss.clicked.connect(lambda: self.select_op("Seg: Adaptive Gaussian"))


        self.setCentralWidget(main_widget)

    # ---------- Helpers ----------

    def select_op(self, op_name):
        self.current_op = op_name
        self.label_stats.setText("Stats: ")

        # Default settings
        self.slider_param1.show()
        self.slider_param2.hide()
        self.slider_param1.setMinimum(0)
        self.slider_param1.setMaximum(255)
        self.slider_param1.setValue(127)

        # Tune per-operation
        if op_name in ["Point: Threshold", "Seg: Global Threshold"]:
            self.slider_param1.setMinimum(0)
            self.slider_param1.setMaximum(255)
            self.slider_param1.setValue(127)

        elif op_name in ["Point: Gamma Transform", "Point: Log Transform"]:
            self.slider_param1.setMinimum(1)
            self.slider_param1.setMaximum(100)
            self.slider_param1.setValue(20)  # c or gamma = 2.0

        elif op_name.startswith("Spatial: M") or op_name.startswith("Spatial: G"):
            self.slider_param1.setMinimum(1)
            self.slider_param1.setMaximum(31)
            self.slider_param1.setValue(3)

        elif op_name.startswith("Freq:") and "Butterworth" in op_name:
            self.slider_param1.setMinimum(1)
            self.slider_param1.setMaximum(100)
            self.slider_param1.setValue(30)
            self.slider_param2.setMinimum(1)
            self.slider_param2.setMaximum(10)
            self.slider_param2.setValue(2)
            self.slider_param2.show()

        elif op_name.startswith("Freq:") and ("Ideal" in op_name or "Gaussian" in op_name):
            self.slider_param1.setMinimum(1)
            self.slider_param1.setMaximum(100)
            self.slider_param1.setValue(30)

        elif op_name in ["Seg: Adaptive Mean", "Seg: Adaptive Gaussian"]:
            self.slider_param1.setMinimum(3)
            self.slider_param1.setMaximum(51)
            self.slider_param1.setValue(11)

        elif op_name in ["Freq: Fourier Magnitude Spectrum",
                        "Histogram: Show Histograms",
                        "Histogram: Equalize (cv2.equalizeHist)",
                        "Stats: Mean/Var/Entropy",
                        "Point: Otsu Threshold",
                        "Point: Contrast Stretch",
                        "Point: Histogram Equalization",
                        "Spatial: Custom Kernel",
                        "Spatial: Sobel X",
                        "Spatial: Sobel Y",
                        "Spatial: Sobel Combined",
                        "Spatial: Laplacian"]:
            self.slider_param1.hide()
            self.slider_param2.hide()

        if self.original_img is not None:
            self.update_processing()




    def load_image_dialog(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open image",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp);;All Files (*)"
        )
        if not path:
            return
        img = load_image(path, grayscale=True)
        if img is None:
            return
        self.original_img = img
        self.processed_img = img.copy()
        self.show_image(self.label_original, self.original_img)
        self.show_image(self.label_processed, self.processed_img)

    def save_image_dialog(self):
        if self.processed_img is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save processed image",
            "",
            "PNG Image (*.png);;JPEG Image (*.jpg);;All Files (*)"
        )
        if not path:
            return
        cv2.imwrite(path, self.processed_img)

    def reset_image(self):
        if self.original_img is None:
            return
        self.processed_img = self.original_img.copy()
        self.show_image(self.label_processed, self.processed_img)
        self.label_stats.setText("Stats: ")


    def show_image(self, label, img):
        # img: numpy array (grayscale)
        if img is None:
            return
        h, w = img.shape
        qimg = QImage(img.data, w, h, w, QImage.Format_Grayscale8)
        pix = QPixmap.fromImage(qimg)
        # Fit into label while keeping aspect ratio
        pix = pix.scaled(label.width(), label.height(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        label.setPixmap(pix)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.original_img is not None:
            self.show_image(self.label_original, self.original_img)
        if self.processed_img is not None:
            self.show_image(self.label_processed, self.processed_img)


    def update_processing(self):
        if self.original_img is None:
            return

        op = self.current_op
        if op is None:
            return

        v1 = self.slider_param1.value()
        v2 = self.slider_param2.value()
        img = self.original_img

        # --- Point operations ---
        if op == "Point: Threshold":
            out = apply_threshold(img, v1)

        elif op == "Point: Otsu Threshold":
            out = apply_otsu(img)

        elif op == "Point: Log Transform":
            c = max(v1 / 10.0, 0.1)
            out = log_transform(img, c=c)

        elif op == "Point: Gamma Transform":
            gamma = max(v1 / 10.0, 0.1)
            out = gamma_transform(img, gamma)

        elif op == "Point: Linear Transform":
            # simple demo: a from slider, b fixed
            a = v1 / 10.0
            b = 0.0
            out = linear_transform(img, a=a, b=b)

        elif op == "Point: Piecewise Linear":
            # simple preset; for full control you'd use more sliders or dialog
            out = piecewise_linear(img, 50, 0, 150, 255)

        elif op == "Point: Contrast Stretch":
            out = contrast_stretch(img)

        elif op == "Point: Histogram Equalization":
            out = hist_equalize(img)

        # --- Spatial filtering ---
        elif op == "Spatial: Mean Filter":
            k = max(v1, 1)
            if k % 2 == 0:
                k += 1
            out = mean_filter(img, k)

        elif op == "Spatial: Gaussian Filter":
            k = max(v1, 1)
            if k % 2 == 0:
                k += 1
            sigma = 1.0
            out = gaussian_filter(img, k, sigma)

        elif op == "Spatial: Median Filter":
            k = max(v1, 1)
            if k % 2 == 0:
                k += 1
            out = median_filter(img, k)

        elif op == "Spatial: Sobel X":
            out = sobel(img, direction="x", ksize=3)

        elif op == "Spatial: Sobel Y":
            out = sobel(img, direction="y", ksize=3)

        elif op == "Spatial: Sobel Combined":
            out = sobel_combined(img, ksize=3)

        elif op == "Spatial: Laplacian":
            out = laplacian(img, ksize=3)

        elif op == "Spatial: Custom Kernel":
            # Open a dialog once to get the kernel
            dlg = KernelDialog(self)
            if dlg.exec() == QDialog.Accepted:
                try:
                    kernel = dlg.get_kernel()
                except ValueError as e:
                    QMessageBox.warning(self, "Kernel Error", str(e))
                    out = img.copy()
                else:
                    out = apply_custom_kernel(img, kernel)
            else:
                out = img.copy()


        # --- Frequency domain ---
        elif op == "Freq: Ideal Low-Pass":
            D0 = max(v1, 1)
            out, _, _, _ = apply_ideal_lowpass(img, D0)

        elif op == "Freq: Ideal High-Pass":
            D0 = max(v1, 1)
            out, _, _, _ = apply_ideal_highpass(img, D0)

        elif op == "Freq: Gaussian Low-Pass":
            D0 = max(v1, 1)
            out, _, _, _ = apply_gaussian_lowpass(img, D0)

        elif op == "Freq: Gaussian High-Pass":
            D0 = max(v1, 1)
            out, _, _, _ = apply_gaussian_highpass(img, D0)

        elif op == "Freq: Butterworth Low-Pass":
            D0 = max(v1, 1)
            n = max(v2, 1)
            out, _, _, _ = apply_butterworth_lowpass(img, D0, n=n)

        elif op == "Freq: Butterworth High-Pass":
            D0 = max(v1, 1)
            n = max(v2, 1)
            out, _, _, _ = apply_butterworth_highpass(img, D0, n=n)

        elif op == "Freq: Fourier Magnitude Spectrum":
            out = compute_magnitude_spectrum(img)

        # --- Histogram / stats ---
        elif op == "Histogram: Show Histograms":
            show_histogram(img, title="Original Histogram")
            eq = equalize_hist(img)
            show_histogram(eq, title="Equalized Histogram")
            out = img

        elif op == "Histogram: Equalize (cv2.equalizeHist)":
            out = equalize_hist(img)

        elif op == "Stats: Mean/Var/Entropy":
            mean, var, ent = compute_stats(img)
            self.label_stats.setText(
                f"Stats: Mean={mean:.2f}, Var={var:.2f}, Entropy={ent:.3f}"
            )
            out = img


        # --- Segmentation ---
        elif op == "Seg: Global Threshold":
            mask = global_threshold(img, v1)
            overlay, _ = visualize_segmentation(img, mask)
            # show overlay as processed image (convert to gray)
            out = cv2.cvtColor(overlay, cv2.COLOR_BGR2GRAY)

        elif op == "Seg: Adaptive Mean":
            block = max(v1, 3)
            if block % 2 == 0:
                block += 1
            mask = adaptive_mean(img, block_size=block, C=2)
            overlay, _ = visualize_segmentation(img, mask)
            out = cv2.cvtColor(overlay, cv2.COLOR_BGR2GRAY)

        elif op == "Seg: Adaptive Gaussian":
            block = max(v1, 3)
            if block % 2 == 0:
                block += 1
            mask = adaptive_gaussian(img, block_size=block, C=2)
            overlay, _ = visualize_segmentation(img, mask)
            out = cv2.cvtColor(overlay, cv2.COLOR_BGR2GRAY)

        else:
            out = img.copy()

        self.processed_img = out
        self.show_image(self.label_processed, self.processed_img)

