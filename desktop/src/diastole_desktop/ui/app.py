"""Application entry point for the fullscreen DIASTOLE console."""

from __future__ import annotations

import sys

from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication

from diastole.config import RuntimeConfig
from diastole.sensors.base import HeartRateSensor

from .main_window import MainWindow

STYLESHEET = """
QWidget {
    background: #070B14;
    color: #DCEBFF;
    font-family: Menlo, Monaco, 'Courier New', monospace;
    font-size: 12px;
}
QPushButton {
    background: #12233D;
    color: #DCEBFF;
    border: 1px solid #38E8FF66;
    border-radius: 6px;
    padding: 7px 11px;
    font-size: 11px;
    letter-spacing: 1px;
}
QPushButton:hover { background: #1B3558; }
QPushButton:disabled { color: #5B7189; border-color: #2A3B50; background: #0C1523; }
QComboBox {
    background: #101C30;
    color: #DCEBFF;
    border: 1px solid #2A4A70;
    border-radius: 6px;
    padding: 5px 8px;
}
QComboBox QAbstractItemView { background: #101C30; selection-background-color: #1B3558; }
QCheckBox::indicator {
    width: 15px; height: 15px; border-radius: 3px;
    border: 1px solid #38E8FF; background: #0B1526;
}
QCheckBox::indicator:checked { background: #B6FF3C; border-color: #B6FF3C; }
QSlider { min-height: 20px; }
QSlider::groove:horizontal {
    height: 6px; background: #162338; border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                                stop:0 #1E6E8C, stop:1 #38E8FF);
    border-radius: 3px;
}
QSlider::handle:horizontal {
    width: 18px; height: 18px; margin: -6px 0;
    border-radius: 9px; background: #B6FF3C; border: 2px solid #070B14;
}
QLabel { background: transparent; }
"""


def run_gui(
    config: RuntimeConfig,
    *,
    sensor: HeartRateSensor | None = None,
    mock: bool = False,
    use_reference: bool = True,
    connection: str = "simulated",
    garmin_address: str | None = None,
    style: str | None = None,
    auto_start: bool = True,
) -> int:
    """Open the Qt console and run one session. Returns the Qt exit code.

    ``connection`` only selects the initial INPUT entry (``manual`` or
    ``garmin``); the console no longer displays connection-status chatter.
    """

    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    app.setApplicationName("DIASTOLE")
    app.setStyleSheet(STYLESHEET)

    window = MainWindow(
        config,
        sensor=sensor,
        mock=mock,
        use_reference=use_reference,
        style=style,
        source="garmin" if connection == "garmin" else "manual",
        garmin_address=garmin_address,
    )
    window.showFullScreen()
    # Keep the session alive on launch so the visualizer is not blank. The single
    # PLAY/PAUSE button (or Space) freezes and resumes that same session.
    if auto_start:
        QTimer.singleShot(250, window.controller.start)
    return int(app.exec_())
