# qt_gui/run_qt.py
import sys
from PyQt5.QtWidgets import QApplication
import qdarkstyle

from qt_gui.main_window import MainWindow


def main():
    app = QApplication(sys.argv)

    # Apply dark theme
    app.setStyleSheet(qdarkstyle.load_stylesheet_pyqt5())

    window = MainWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
