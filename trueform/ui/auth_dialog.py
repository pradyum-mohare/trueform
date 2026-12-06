"""Login, Registration, and Demo Athlete dialog for TrueForm PC App."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from trueform.services.auth import AuthError, AuthService
from trueform.services.database import UserAccount


class AuthDialog(QDialog):
    """Modal sign-in / registration dialog backed by local SQLite."""

    def __init__(self, auth_service: AuthService, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.auth_service = auth_service
        self.selected_user: Optional[UserAccount] = None

        self.setWindowTitle("TrueForm — Sign In")
        self.setMinimumWidth(420)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(22, 22, 22, 22)
        root.setSpacing(14)

        title = QLabel("TrueForm AI Coach")
        title.setObjectName("TitleLabel")
        subtitle = QLabel("Explainable Exercise Correction • Local Profile & Progress Sync")
        subtitle.setObjectName("SubtitleLabel")
        subtitle.setWordWrap(True)

        root.addWidget(title)
        root.addWidget(subtitle)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_login_tab(), "Sign In")
        self.tabs.addTab(self._build_register_tab(), "Create Account")
        root.addWidget(self.tabs)

        self.error_lbl = QLabel("")
        self.error_lbl.setStyleSheet("color: #FF7B7B; font-weight: 600;")
        self.error_lbl.setWordWrap(True)
        root.addWidget(self.error_lbl)

        demo_row = QHBoxLayout()
        demo_btn = QPushButton("Quick Start as Demo Athlete")
        demo_btn.clicked.connect(self._handle_demo)
        demo_row.addWidget(demo_btn)
        root.addLayout(demo_row)

    def _build_login_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(14, 16, 14, 14)
        layout.setSpacing(12)

        form = QFormLayout()
        self.login_user = QLineEdit()
        self.login_user.setPlaceholderText("e.g. athlete")
        self.login_pass = QLineEdit()
        self.login_pass.setEchoMode(QLineEdit.EchoMode.Password)
        self.login_pass.setPlaceholderText("Password")
        form.addRow("Username", self.login_user)
        form.addRow("Password", self.login_pass)
        layout.addLayout(form)

        btn = QPushButton("Sign In")
        btn.setObjectName("PrimaryBtn")
        btn.clicked.connect(self._handle_login)
        layout.addWidget(btn)
        return tab

    def _build_register_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(14, 16, 14, 14)
        layout.setSpacing(12)

        form = QFormLayout()
        self.reg_user = QLineEdit()
        self.reg_user.setPlaceholderText("3+ characters")
        self.reg_name = QLineEdit()
        self.reg_name.setPlaceholderText("Your Name")
        self.reg_pass = QLineEdit()
        self.reg_pass.setEchoMode(QLineEdit.EchoMode.Password)
        self.reg_pass.setPlaceholderText("4+ characters")
        self.reg_goal = QComboBox()
        self.reg_goal.addItems(
            [
                "General Strength & Form",
                "Squat & Mobility",
                "Upper Body & Core",
                "Safe Home Workouts",
            ]
        )
        form.addRow("Username", self.reg_user)
        form.addRow("Display Name", self.reg_name)
        form.addRow("Password", self.reg_pass)
        form.addRow("Fitness Goal", self.reg_goal)
        layout.addLayout(form)

        btn = QPushButton("Create Account & Continue")
        btn.setObjectName("PrimaryBtn")
        btn.clicked.connect(self._handle_register)
        layout.addWidget(btn)
        return tab

    def _handle_login(self) -> None:
        self.error_lbl.setText("")
        try:
            self.selected_user = self.auth_service.login(
                self.login_user.text(),
                self.login_pass.text(),
            )
            self.accept()
        except AuthError as exc:
            self.error_lbl.setText(str(exc))

    def _handle_register(self) -> None:
        self.error_lbl.setText("")
        try:
            self.selected_user = self.auth_service.register(
                username=self.reg_user.text(),
                display_name=self.reg_name.text(),
                password=self.reg_pass.text(),
                fitness_goal=self.reg_goal.currentText(),
            )
            self.accept()
        except AuthError as exc:
            self.error_lbl.setText(str(exc))

    def _handle_demo(self) -> None:
        self.selected_user = self.auth_service.ensure_demo_user()
        self.accept()
