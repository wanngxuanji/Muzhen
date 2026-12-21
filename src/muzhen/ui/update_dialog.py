"""Premiere-styled dialog presenting an available GitHub release and changelog."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from muzhen.core.updater import UpdateInfo
from muzhen.ui.i18n import tr


def _make_section_label(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setProperty("role", "sectionTitle")
    return lbl


class UpdateDialog(QDialog):
    """Premiere-styled dialog presenting an available GitHub release and changelog."""

    def __init__(
        self,
        info: UpdateInfo,
        lang: str = "en",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.info = info
        self.lang = lang
        self.action: str = "later"

        self.setWindowTitle(tr(lang, "update_dialog_title"))
        self.setModal(True)
        self.setMinimumWidth(460)
        self.resize(500, 380)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 14)
        root.setSpacing(10)

        header = QLabel(tr(lang, "update_dialog_header"))
        header.setObjectName("updateHeaderTitle")
        root.addWidget(header)

        meta_row = QHBoxLayout()
        meta_row.setContentsMargins(0, 0, 0, 0)
        meta_row.setSpacing(8)
        self.version_pill = QLabel(f"v{info.current_version}  →  v{info.latest_version}")
        self.version_pill.setObjectName("updateVersionPill")
        meta_row.addWidget(self.version_pill)

        self.published_label: QLabel | None = None
        if info.published_at:
            published_date = (
                info.published_at[:10] if len(info.published_at) >= 10 else info.published_at
            )
            self.published_label = QLabel(
                tr(lang, "update_dialog_published", date=published_date)
            )
            self.published_label.setObjectName("updatePublishedLabel")
            meta_row.addWidget(self.published_label)
        meta_row.addStretch(1)
        root.addLayout(meta_row)

        root.addWidget(_make_section_label(tr(lang, "update_dialog_release_notes")))

        self.changelog_edit = QPlainTextEdit()
        self.changelog_edit.setObjectName("updateChangelog")
        self.changelog_edit.setReadOnly(True)
        self.changelog_edit.setMinimumHeight(180)
        self.changelog_edit.setPlainText(
            info.changelog or tr(lang, "update_dialog_fallback_notes")
        )
        root.addWidget(self.changelog_edit, 1)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 4, 0, 0)
        btn_row.setSpacing(8)

        self.btn_skip_version = QPushButton(tr(lang, "btn_skip_version"))
        self.btn_skip_version.setProperty("variant", "tool")
        self.btn_skip_version.setCursor(Qt.CursorShape.PointingHandCursor)

        self.btn_later = QPushButton(tr(lang, "btn_later"))
        self.btn_later.setProperty("variant", "tool")
        self.btn_later.setCursor(Qt.CursorShape.PointingHandCursor)

        self.btn_update_now = QPushButton(tr(lang, "btn_update_now"))
        self.btn_update_now.setProperty("variant", "primary")
        self.btn_update_now.setDefault(True)
        self.btn_update_now.setCursor(Qt.CursorShape.PointingHandCursor)

        btn_row.addWidget(self.btn_skip_version)
        btn_row.addStretch(1)
        btn_row.addWidget(self.btn_later)
        btn_row.addWidget(self.btn_update_now)
        root.addLayout(btn_row)

        self.btn_update_now.clicked.connect(self._on_update_now)
        self.btn_skip_version.clicked.connect(self._on_skip_version)
        self.btn_later.clicked.connect(self._on_later)

    def _on_update_now(self) -> None:
        self.action = "update"
        self.accept()

    def _on_skip_version(self) -> None:
        self.action = "skip"
        self.reject()

    def _on_later(self) -> None:
        self.action = "later"
        self.reject()
