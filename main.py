"""Entry point for TrueForm — Explainable AI Gym Exercise Corrector (PC Desktop App)."""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from trueform.config import ensure_directories
from trueform.services.auth import AuthService
from trueform.services.database import Database
from trueform.ui.auth_dialog import AuthDialog
from trueform.ui.main_window import MainWindow
from trueform.ui.theme import APP_STYLESHEET


def main() -> int:
    """Initialize services, sign in, and launch the TrueForm desktop window."""
    ensure_directories()
    app = QApplication(sys.argv)
    app.setApplicationName("TrueForm AI Exercise Corrector")
    app.setStyleSheet(APP_STYLESHEET)

    db = Database()
    auth_service = AuthService(db)

    auth_dialog = AuthDialog(auth_service)
    if auth_dialog.exec() != AuthDialog.DialogCode.Accepted or auth_dialog.selected_user is None:
        return 0

    window = MainWindow(db=db, auth_service=auth_service, user=auth_dialog.selected_user)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
