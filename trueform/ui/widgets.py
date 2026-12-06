"""Custom QPainter widgets for rep-by-rep improvement charts and stat cards."""

from __future__ import annotations

from typing import List, Sequence

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

from trueform.core.explainable_engine import RepRecord
from trueform.services.database import SessionTrendPoint


class StatCard(QFrame):
    """Compact metric card with title, large value, and helper caption."""

    def __init__(self, title: str, initial_value: str = "--", caption: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(4)

        self.title_lbl = QLabel(title)
        self.title_lbl.setObjectName("SubtitleLabel")

        self.value_lbl = QLabel(initial_value)
        self.value_lbl.setObjectName("MetricValue")

        self.caption_lbl = QLabel(caption)
        self.caption_lbl.setObjectName("SubtitleLabel")
        self.caption_lbl.setWordWrap(True)

        layout.addWidget(self.title_lbl)
        layout.addWidget(self.value_lbl)
        layout.addWidget(self.caption_lbl)

    def set_value(self, value: str, caption: str | None = None, color: str = "#4AE3B5") -> None:
        """Update displayed metric value and optional color."""
        self.value_lbl.setText(value)
        self.value_lbl.setStyleSheet(f"font-size: 26px; font-weight: 700; color: {color};")
        if caption is not None:
            self.caption_lbl.setText(caption)


class RepImprovementChart(QWidget):
    """Plots rep-by-rep form score and marks clean vs form-issue reps."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(145)
        self._reps: List[RepRecord] = []

    def set_reps(self, reps: Sequence[RepRecord]) -> None:
        """Update chart data and repaint."""
        self._reps = list(reps)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        painter.setBrush(QColor("#121821"))
        painter.setPen(QPen(QColor("#263242"), 1))
        painter.drawRoundedRect(rect, 10, 10)

        if not self._reps:
            painter.setPen(QColor("#788B9F"))
            painter.setFont(QFont("Segoe UI", 10))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "Complete reps to chart form scores & error trends")
            return

        pad_l, pad_r, pad_t, pad_b = 36.0, 16.0, 18.0, 24.0
        plot_w = max(10.0, rect.width() - pad_l - pad_r)
        plot_h = max(10.0, rect.height() - pad_t - pad_b)

        # Horizontal reference grid lines (50%, 75%, 100%)
        painter.setFont(QFont("Segoe UI", 8))
        for pct in (50, 75, 100):
            y = pad_t + plot_h * (1.0 - pct / 100.0)
            painter.setPen(QPen(QColor("#202B38"), 1, Qt.PenStyle.DashLine))
            painter.drawLine(int(pad_l), int(y), int(pad_l + plot_w), int(y))
            painter.setPen(QColor("#6E8298"))
            painter.drawText(4, int(y + 4), f"{pct}")

        n = len(self._reps)
        points = []
        for idx, rep in enumerate(self._reps):
            x = pad_l + (plot_w * 0.5 if n == 1 else (idx / (n - 1)) * plot_w)
            y = pad_t + plot_h * (1.0 - max(0.0, min(100.0, rep.form_score)) / 100.0)
            points.append((x, y, rep))

        # Line path
        if len(points) >= 2:
            path = QPainterPath()
            path.moveTo(points[0][0], points[0][1])
            for x, y, _ in points[1:]:
                path.lineTo(x, y)
            painter.setPen(QPen(QColor("#4AE3B5"), 2.5))
            painter.drawPath(path)

        # Rep markers: green for clean rep, coral/amber for form issue
        for x, y, rep in points:
            color = QColor("#4AE3B5") if rep.is_clean else QColor("#FF6B6B")
            painter.setBrush(color)
            painter.setPen(QPen(QColor("#0F141B"), 1.5))
            painter.drawEllipse(int(x - 5), int(y - 5), 10, 10)
            if n <= 14 or rep.rep_index in (1, n):
                painter.setPen(QColor("#9FB3C8"))
                painter.drawText(int(x - 6), int(rect.bottom() - 6), f"R{rep.rep_index}")


class SymmetryBalanceMeter(QWidget):
    """Real-time Left vs Right symmetry gauge bar."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(44)
        self.setMaximumHeight(48)
        self._pct: float = 100.0
        self._bias: float = 0.0
        self._label: str = "Balanced (100%)"

    def set_symmetry(self, pct: float, bias: float, label: str) -> None:
        """Update symmetry percentage [0..100], bias [-1..+1], and label."""
        self._pct = pct
        self._bias = max(-1.0, min(1.0, bias))
        self._label = label
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        painter.setBrush(QColor("#121821"))
        painter.setPen(QPen(QColor("#263242"), 1))
        painter.drawRoundedRect(rect, 8, 8)

        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
        painter.setPen(QColor("#8BA0B8"))
        painter.drawText(int(rect.left() + 8), int(rect.top() + 14), "L")
        painter.drawText(int(rect.right() - 16), int(rect.top() + 14), "R")

        color = "#4AE3B5" if self._pct >= 85 else "#FFB86C" if self._pct >= 70 else "#FF6B6B"
        painter.setPen(QColor(color))
        painter.drawText(rect.adjusted(22, 2, -22, -22), Qt.AlignmentFlag.AlignCenter, f"Symmetry: {self._label}")

        bar_x0 = rect.left() + 14
        bar_w = max(20.0, rect.width() - 28)
        bar_y = rect.bottom() - 13
        painter.setBrush(QColor("#1E2836"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(QRectF(bar_x0, bar_y, bar_w, 6), 3, 3)

        center_x = bar_x0 + bar_w * 0.5
        painter.setPen(QPen(QColor("#6E8298"), 1.5))
        painter.drawLine(int(center_x), int(bar_y - 2), int(center_x), int(bar_y + 8))

        knob_x = center_x + self._bias * (bar_w * 0.44)
        painter.setBrush(QColor(color))
        painter.setPen(QPen(QColor("#0F141B"), 1))
        painter.drawEllipse(int(knob_x - 5), int(bar_y - 2), 10, 10)


class MultiSessionProgressChart(QWidget):
    """Charts Clean-Rep % (mint) and Avg Form Score (sky blue) across workout sessions."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(140)
        self._points: List[SessionTrendPoint] = []

    def set_series(self, points: Sequence[SessionTrendPoint]) -> None:
        """Update multi-session series and repaint."""
        self._points = list(points)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        painter.setBrush(QColor("#121821"))
        painter.setPen(QPen(QColor("#263242"), 1))
        painter.drawRoundedRect(rect, 10, 10)

        if not self._points:
            painter.setPen(QColor("#788B9F"))
            painter.setFont(QFont("Segoe UI", 10))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "Save multiple sessions to chart weekly improvement trends")
            return

        pad_l, pad_r, pad_t, pad_b = 38.0, 18.0, 22.0, 24.0
        pw = max(10.0, rect.width() - pad_l - pad_r)
        ph = max(10.0, rect.height() - pad_t - pad_b)

        painter.setFont(QFont("Segoe UI", 8))
        for pct in (25, 50, 75, 100):
            y = pad_t + ph * (1.0 - pct / 100.0)
            painter.setPen(QPen(QColor("#202B38"), 1, Qt.PenStyle.DashLine))
            painter.drawLine(int(pad_l), int(y), int(pad_l + pw), int(y))
            painter.setPen(QColor("#6E8298"))
            painter.drawText(4, int(y + 4), f"{pct}%")

        # Legend
        painter.setPen(QColor("#4AE3B5"))
        painter.drawText(int(pad_l + 6), 14, "● Clean Rep %")
        painter.setPen(QColor("#7CC4FF"))
        painter.drawText(int(pad_l + 106), 14, "● Avg Form Score")

        n = len(self._points)
        clean_pts = []
        score_pts = []
        for idx, pt in enumerate(self._points):
            x = pad_l + (pw * 0.5 if n == 1 else (idx / (n - 1)) * pw)
            y_c = pad_t + ph * (1.0 - max(0.0, min(100.0, pt.clean_pct)) / 100.0)
            y_s = pad_t + ph * (1.0 - max(0.0, min(100.0, pt.avg_form_score)) / 100.0)
            clean_pts.append((x, y_c, pt.label))
            score_pts.append((x, y_s))

        for pts, hex_col in ((score_pts, "#7CC4FF"), ([(p[0], p[1]) for p in clean_pts], "#4AE3B5")):
            if len(pts) >= 2:
                path = QPainterPath()
                path.moveTo(pts[0][0], pts[0][1])
                for px, py in pts[1:]:
                    path.lineTo(px, py)
                painter.setPen(QPen(QColor(hex_col), 2.2))
                painter.drawPath(path)
            for px, py in pts:
                painter.setBrush(QColor(hex_col))
                painter.setPen(QPen(QColor("#0F141B"), 1.2))
                painter.drawEllipse(int(px - 4), int(py - 4), 8, 8)

        painter.setPen(QColor("#8BA0B8"))
        for idx, (x, _, lbl) in enumerate(clean_pts):
            if n <= 8 or idx in (0, n - 1, n // 2):
                painter.drawText(int(x - 18), int(rect.bottom() - 6), lbl[:10])
