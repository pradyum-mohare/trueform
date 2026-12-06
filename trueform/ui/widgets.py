"""Custom QPainter widgets for rep-by-rep improvement charts and stat cards."""

from __future__ import annotations

from typing import List, Sequence

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

from trueform.core.explainable_engine import RepRecord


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
