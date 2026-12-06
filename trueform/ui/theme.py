"""Dark athletic desktop theme and QSS stylesheet for TrueForm."""

APP_STYLESHEET = """
QMainWindow, QDialog, QWidget {
    background-color: #0F141B;
    color: #E6EDF5;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 13px;
}

QFrame#Card, QGroupBox {
    background-color: #171E28;
    border: 1px solid #263242;
    border-radius: 12px;
}

QGroupBox {
    margin-top: 10px;
    padding-top: 14px;
    font-weight: 600;
    color: #9FB3C8;
}

QGroupBox::title {
    subcontrol-origin: margin;
    left: 14px;
    padding: 0 6px;
}

QLabel#TitleLabel {
    font-size: 20px;
    font-weight: 700;
    color: #F4F8FC;
}

QLabel#SubtitleLabel {
    font-size: 12px;
    color: #8BA0B8;
}

QLabel#MetricValue {
    font-size: 26px;
    font-weight: 700;
    color: #4AE3B5;
}

QLabel#CoachTitle {
    font-size: 15px;
    font-weight: 700;
    color: #FFFFFF;
}

QLabel#CoachBody {
    font-size: 13px;
    color: #C7D6E6;
}

QPushButton {
    background-color: #202B38;
    color: #E6EDF5;
    border: 1px solid #314256;
    border-radius: 8px;
    padding: 8px 14px;
    font-weight: 600;
}

QPushButton:hover {
    background-color: #2A384A;
    border-color: #4AE3B5;
}

QPushButton:pressed {
    background-color: #19222D;
}

QPushButton#PrimaryBtn {
    background-color: #1E9E75;
    color: #FFFFFF;
    border: 1px solid #2CC896;
}

QPushButton#PrimaryBtn:hover {
    background-color: #24B486;
}

QPushButton#DangerBtn {
    background-color: #9E303A;
    color: #FFFFFF;
    border: 1px solid #C44550;
}

QPushButton#DangerBtn:hover {
    background-color: #B63844;
}

QComboBox, QLineEdit {
    background-color: #121821;
    color: #E6EDF5;
    border: 1px solid #2D3B4E;
    border-radius: 8px;
    padding: 7px 10px;
}

QComboBox:focus, QLineEdit:focus {
    border-color: #4AE3B5;
}

QListWidget, QTableWidget {
    background-color: #121821;
    border: 1px solid #263242;
    border-radius: 8px;
    gridline-color: #222D3C;
    selection-background-color: #1E423B;
}

QHeaderView::section {
    background-color: #1A2330;
    color: #9FB3C8;
    padding: 6px 10px;
    border: none;
    border-bottom: 1px solid #263242;
    font-weight: 600;
}

QTabWidget::pane {
    border: 1px solid #263242;
    border-radius: 10px;
    background-color: #0F141B;
}

QTabBar::tab {
    background-color: #171E28;
    color: #8BA0B8;
    padding: 9px 18px;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    margin-right: 4px;
    font-weight: 600;
}

QTabBar::tab:selected {
    background-color: #202B38;
    color: #4AE3B5;
    border-bottom: 2px solid #4AE3B5;
}

QCheckBox {
    spacing: 8px;
    color: #DCE6F2;
}
"""
