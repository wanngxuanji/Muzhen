"""Windows 11 Fluent Dark over Mica theme and Solid Dark fallback for Muzhen."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication

from muzhen.core import paths as runtime_paths

PALETTE_TOKENS: dict[str, str] = {
    "bg_gutter": "#191919",
    "bg_root": "#191919",
    "bg_panel": "#202020",
    "bg_panel_translucent": "rgba(28, 28, 28, 0.68)",
    "bg_surface": "#202020",
    "bg_header": "#262626",
    "bg_header_translucent": "rgba(38, 38, 38, 0.56)",
    "bg_elevated": "#2C2C2C",
    "bg_control": "#2D2D2D",
    "bg_control_hover": "#363636",
    "bg_control_pressed": "#232323",
    "bg_input": "#1A1A1A",
    "border_hairline": "rgba(255, 255, 255, 0.08)",
    "border_subtle": "rgba(255, 255, 255, 0.08)",
    "border_strong": "rgba(255, 255, 255, 0.14)",
    "text_primary": "#F3F3F3",
    "text_secondary": "#B4B4B4",
    "text_muted": "#787878",
    "accent": "#2D8CEB",
    "accent_fluent": "#4CC2FF",
    "accent_hover": "#439BF0",
    "accent_pressed": "#1F75CC",
    "timecode_blue": "#3EA6FF",
    "roi_emerald": "#10B981",
    "media_opaque_bg": "#0B0B0B",
    "warn_bg": "#2E2514",
    "warn_text": "#E5B54D",
    "danger_bg": "#2D1919",
    "danger_border": "#7A2E2E",
    "danger_text": "#F08080",
}

MONO_FONT_FAMILY = "Cascadia Mono, Consolas, Courier New, monospace"

_STUDIO_DARK_QSS_TEMPLATE = """
QMainWindow {
    background-color: __WINDOW_BG__;
    color: #F3F3F3;
}

QDialog {
    background-color: #191919;
    color: #F3F3F3;
}

QWidget#centralWidget, QWidget#workbenchGutter {
    background-color: __GUTTER_BG__;
}

QWidget {
    color: #F3F3F3;
    font-family: "Segoe UI Variable Text", "Segoe UI", "Microsoft YaHei UI", sans-serif;
    font-size: 9pt;
}

QToolTip {
    background-color: #2C2C2C;
    color: #F3F3F3;
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 5px;
    padding: 4px 8px;
}

RoiCanvas {
    background-color: #0B0B0B;
}

QLabel#roiPreviewLabel {
    background-color: #0B0B0B;
    color: #787878;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 5px;
    padding: 4px;
}

QLabel#videoNameLabel {
    color: #D4D4D4;
    font-size: 8.5pt;
    padding: 0 2px;
    background: transparent;
}

QLabel#metaBadge {
    background-color: __SURFACE_SUB_BG__;
    color: #B4B4B4;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 4px;
    padding: 2px 7px;
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 8.5pt;
}

QFrame[panel="true"], QFrame[card="true"] {
    background-color: __PANEL_BG__;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 7px;
}

QFrame[panel="true"][activePanel="true"] {
    border: 1px solid rgba(76, 194, 255, 0.58);
}

QFrame#panelHeader {
    background-color: __HEADER_BG__;
    border: none;
    border-bottom: 1px solid rgba(255, 255, 255, 0.07);
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    min-height: 28px;
    max-height: 28px;
}

QLabel#panelTitle {
    color: #B4B4B4;
    font-size: 8.5pt;
    font-weight: 600;
    padding: 4px 8px 3px 8px;
    border-bottom: 2px solid transparent;
    background: transparent;
}

QFrame[panel="true"][activePanel="true"] QLabel#panelTitle {
    color: #F3F3F3;
    border-bottom: 2px solid #4CC2FF;
}

QFrame[divider="true"] {
    background-color: rgba(255, 255, 255, 0.08);
    max-height: 1px;
    min-height: 1px;
    border: none;
}

QLabel[role="sectionTitle"] {
    color: #B4B4B4;
    font-size: 8.5pt;
    font-weight: 600;
}

QLabel[role="fieldLabel"] {
    color: #B4B4B4;
    font-size: 9pt;
}

QLabel[role="mono"] {
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 8.5pt;
    color: #D4D4D4;
}

QLabel#timecodeBadge {
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 8.5pt;
    font-weight: 600;
    color: #3EA6FF;
    background-color: __SURFACE_SUB_BG__;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 4px;
    padding: 2px 8px;
}

QLabel#roiPill {
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 8.5pt;
    color: #B4B4B4;
    background-color: __SURFACE_SUB_BG__;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 4px;
    padding: 2px 7px;
}

QLabel#trimRangeBadge {
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 8.5pt;
    color: #B4B4B4;
    background-color: __SURFACE_SUB_BG__;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 4px;
    padding: 2px 5px;
}

QLabel#trimRangeBadge[active="true"] {
    color: #10B981;
    background-color: #14221D;
    border: 1px solid #1E4D3B;
}

QLabel#cueMetaBadge {
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 7.5pt;
    color: #B4B4B4;
    background-color: __SURFACE_SUB_BG__;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 4px;
    padding: 1px 6px;
}

QLabel#cueMetaBadge[warning="true"] {
    color: #E5B54D;
    background-color: #2E2514;
    border: 1px solid #6E5320;
}

QFrame#flagBanner {
    background-color: #2E2514;
    border: 1px solid #6E5320;
    border-radius: 5px;
}

QLabel#flagReasonLabel {
    color: #E5B54D;
    font-size: 8.5pt;
    font-weight: 500;
}

QFrame#findReplaceBar {
    background-color: __SURFACE_SUB_BG__;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 5px;
}

QFrame#findReplaceBar QLineEdit {
    background-color: __INPUT_BG__;
    padding: 2px 7px;
    min-height: 16px;
    border-radius: 4px;
    font-size: 8.5pt;
}

QLabel#findStatusLabel {
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 7.5pt;
    color: #B4B4B4;
    padding: 0 4px;
}

QLabel#testResultLabel {
    color: #E0E0E0;
    font-family: "Segoe UI Variable Text", "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 9pt;
    padding: 0 4px;
}

QLabel#statusLabel {
    color: #B4B4B4;
    font-size: 8.5pt;
}

QScrollArea#inspectorScroll {
    background: transparent;
    border: none;
}

QScrollArea#inspectorScroll > QWidget > QWidget {
    background: transparent;
}

QLineEdit, QComboBox, QDoubleSpinBox {
    background-color: __INPUT_BG__;
    color: #F3F3F3;
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 5px;
    padding: 3px 8px;
    min-height: 18px;
    selection-background-color: #2D8CEB;
}

QLineEdit:hover, QComboBox:hover, QDoubleSpinBox:hover {
    border-color: rgba(255, 255, 255, 0.18);
}

QLineEdit:focus, QComboBox:focus, QDoubleSpinBox:focus {
    border-color: #4CC2FF;
}

QLineEdit:disabled, QComboBox:disabled, QDoubleSpinBox:disabled {
    background-color: rgba(255, 255, 255, 0.02);
    color: #787878;
    border-color: rgba(255, 255, 255, 0.05);
}

QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 22px;
    border-left: 1px solid rgba(255, 255, 255, 0.08);
    border-top-right-radius: 4px;
    border-bottom-right-radius: 4px;
    background-color: __DROPDOWN_BTN_BG__;
}

QComboBox::down-arrow {
    image: url("__CHEVRON_DOWN__");
    width: 12px;
    height: 12px;
}

QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {
    width: 20px;
    border-left: 1px solid rgba(255, 255, 255, 0.08);
    background-color: __DROPDOWN_BTN_BG__;
}

QDoubleSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover {
    background-color: __CONTROL_HOVER_BG__;
}

QDoubleSpinBox::up-arrow {
    image: url("__CHEVRON_UP__");
    width: 10px;
    height: 10px;
}

QDoubleSpinBox::down-arrow {
    image: url("__CHEVRON_DOWN__");
    width: 10px;
    height: 10px;
}

QComboBox QAbstractItemView {
    background-color: #242424;
    color: #F3F3F3;
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 5px;
    selection-background-color: #2D8CEB;
    selection-color: #FFFFFF;
    outline: none;
    padding: 2px;
}

QPushButton {
    background-color: __CONTROL_BG__;
    color: #F3F3F3;
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 5px;
    padding: 4px 10px;
    font-weight: 500;
    min-height: 18px;
}

QPushButton:hover {
    background-color: __CONTROL_HOVER_BG__;
    border-color: rgba(255, 255, 255, 0.16);
}

QPushButton:pressed {
    background-color: __CONTROL_PRESSED_BG__;
}

QPushButton:disabled {
    background-color: rgba(255, 255, 255, 0.025);
    color: #787878;
    border-color: rgba(255, 255, 255, 0.05);
}

QPushButton[variant="primary"] {
    background-color: #2D8CEB;
    color: #FFFFFF;
    border: 1px solid #439BF0;
    font-weight: 600;
    padding: 5px 12px;
}

QPushButton[variant="primary"]:hover {
    background-color: #439BF0;
    border-color: #4CC2FF;
}

QPushButton[variant="primary"]:pressed {
    background-color: #1F75CC;
    border-color: #1F75CC;
}

QPushButton[variant="primary"]:disabled {
    background-color: #233547;
    color: #6E7E8F;
    border-color: #2A3E52;
}

QPushButton[variant="danger"] {
    background-color: #2D1919;
    color: #F08080;
    border: 1px solid #7A2E2E;
    font-weight: 500;
}

QPushButton[variant="danger"]:hover {
    background-color: #3D2121;
    border-color: #9E3A3A;
    color: #F8B4B4;
}

QPushButton[variant="danger"]:pressed {
    background-color: #221313;
}

QPushButton[variant="danger"]:disabled {
    background-color: rgba(255, 255, 255, 0.025);
    color: #787878;
    border-color: rgba(255, 255, 255, 0.05);
}

QPushButton[variant="tool"] {
    background-color: __TOOL_BG__;
    color: #E0E0E0;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 5px;
    padding: 3px 6px;
    min-height: 18px;
}

QPushButton[variant="tool"]:hover {
    background-color: __TOOL_HOVER_BG__;
    border-color: rgba(255, 255, 255, 0.14);
}

QPushButton[variant="tool"]:pressed {
    background-color: __TOOL_PRESSED_BG__;
}

QPushButton[variant="tool"]:disabled {
    background-color: rgba(255, 255, 255, 0.02);
    color: #787878;
    border-color: rgba(255, 255, 255, 0.05);
}

QPushButton[variant="trim"] {
    background-color: __TOOL_BG__;
    color: #F3F3F3;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 5px;
    padding: 2px 5px;
    font-size: 8.5pt;
    font-weight: 500;
    min-height: 18px;
}

QPushButton[variant="trim"]:hover {
    background-color: __TOOL_HOVER_BG__;
    border-color: rgba(255, 255, 255, 0.14);
}

QPushButton[variant="trim"]:pressed {
    background-color: __TOOL_PRESSED_BG__;
}

QPushButton[variant="trim"]:disabled {
    background-color: rgba(255, 255, 255, 0.02);
    color: #787878;
    border-color: rgba(255, 255, 255, 0.05);
}

QPushButton[variant="timing"] {
    background-color: __TOOL_BG__;
    color: #F3F3F3;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 5px;
    padding: 2px 6px;
    font-size: 8.5pt;
    font-weight: 500;
    min-height: 18px;
}

QPushButton[variant="timing"]:hover {
    background-color: __TOOL_HOVER_BG__;
    border-color: rgba(255, 255, 255, 0.14);
}

QPushButton[variant="timing"]:pressed {
    background-color: __TOOL_PRESSED_BG__;
}

QPushButton[variant="timing"]:disabled {
    background-color: rgba(255, 255, 255, 0.02);
    color: #787878;
    border-color: rgba(255, 255, 255, 0.05);
}

QPushButton[variant="toggle"] {
    background-color: __TOOL_BG__;
    color: #E0E0E0;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 5px;
    padding: 2px 6px;
    font-size: 8.5pt;
    font-weight: 500;
    min-height: 18px;
}

QPushButton[variant="toggle"]:hover {
    background-color: __TOOL_HOVER_BG__;
    border-color: rgba(255, 255, 255, 0.14);
}

QPushButton[variant="toggle"]:pressed {
    background-color: __TOOL_PRESSED_BG__;
}

QPushButton[variant="toggle"][checked="true"],
QPushButton[variant="toggle"]:checked {
    background-color: rgba(45, 140, 235, 0.24);
    color: #F3F3F3;
    border: 1px solid #4CC2FF;
}

QPushButton[variant="toggle"][checked="true"]:hover,
QPushButton[variant="toggle"]:checked:hover {
    background-color: rgba(45, 140, 235, 0.34);
    border-color: #4CC2FF;
}

QFrame#segmentedControl {
    background-color: __SURFACE_SUB_BG__;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 5px;
}

QPushButton[variant="segment"] {
    background-color: transparent;
    color: #B4B4B4;
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 2px 8px;
    font-size: 8.5pt;
    font-weight: 500;
    min-height: 18px;
}

QPushButton[variant="segment"]:hover:!checked {
    background-color: __TOOL_HOVER_BG__;
    color: #F3F3F3;
}

QPushButton[variant="segment"]:checked {
    background-color: #2D8CEB;
    color: #FFFFFF;
    border: 1px solid #439BF0;
    font-weight: 600;
}

QPushButton[variant="segment"]:checked:hover {
    background-color: #439BF0;
    border-color: #4CC2FF;
}

QPushButton[variant="segment"]:disabled {
    background-color: transparent;
    color: #666666;
    border-color: transparent;
}

QPushButton[variant="segment"]:checked:disabled {
    background-color: #233547;
    color: #6E7E8F;
    border-color: #2A3E52;
}

QPushButton[variant="formatChip"] {
    background-color: __SURFACE_SUB_BG__;
    color: #B4B4B4;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 5px;
    padding: 2px 4px;
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 8.5pt;
    font-weight: 500;
    min-height: 18px;
}

QPushButton[variant="formatChip"]:hover:!checked {
    background-color: __TOOL_HOVER_BG__;
    color: #F3F3F3;
    border-color: rgba(255, 255, 255, 0.14);
}

QPushButton[variant="formatChip"]:checked {
    background-color: rgba(45, 140, 235, 0.24);
    color: #F3F3F3;
    border: 1px solid #4CC2FF;
    font-weight: 600;
}

QPushButton[variant="formatChip"]:checked:hover {
    background-color: rgba(45, 140, 235, 0.34);
    border-color: #4CC2FF;
}

QPushButton[variant="formatChip"]:disabled {
    background-color: rgba(255, 255, 255, 0.02);
    color: #666666;
    border-color: rgba(255, 255, 255, 0.05);
}

QPushButton[variant="ghost"] {
    background-color: transparent;
    color: #B4B4B4;
    border: 1px solid transparent;
    border-radius: 5px;
    padding: 2px 6px;
    font-size: 8.5pt;
    font-weight: 500;
    min-height: 18px;
}

QPushButton[variant="ghost"]:hover {
    background-color: __TOOL_HOVER_BG__;
    color: #F3F3F3;
    border-color: rgba(255, 255, 255, 0.10);
}

QPushButton[variant="ghost"]:pressed {
    background-color: __TOOL_PRESSED_BG__;
}

QPushButton[variant="ghost"]:disabled {
    color: #666666;
}

QPushButton[variant="ok"] {
    background-color: #14261E;
    color: #10B981;
    border: 1px solid #1E4D3B;
    border-radius: 4px;
    padding: 1px 7px;
    font-size: 8.5pt;
    font-weight: 600;
    min-height: 16px;
}

QPushButton[variant="ok"]:hover {
    background-color: #193328;
    border-color: #10B981;
    color: #6EE7B7;
}

QPushButton[variant="ok"]:disabled {
    background-color: rgba(255, 255, 255, 0.02);
    color: #787878;
    border-color: rgba(255, 255, 255, 0.05);
}

QPushButton[variant="update"] {
    background-color: rgba(45, 140, 235, 0.18);
    color: #3EA6FF;
    border: 1px solid #2D8CEB;
    border-radius: 5px;
    padding: 2px 8px;
    font-size: 8.5pt;
    font-weight: 600;
    min-height: 18px;
}

QPushButton[variant="update"]:hover {
    background-color: #2D8CEB;
    color: #FFFFFF;
    border-color: #4CC2FF;
}

QPushButton[variant="update"]:pressed {
    background-color: #1F75CC;
    color: #FFFFFF;
    border-color: #1F75CC;
}

QPushButton[variant="update"]:disabled {
    background-color: rgba(255, 255, 255, 0.02);
    color: #787878;
    border-color: rgba(255, 255, 255, 0.05);
}

QLabel#updateHeaderTitle {
    font-size: 10.5pt;
    font-weight: 600;
    color: #F3F3F3;
}

QLabel#updateVersionPill {
    background-color: rgba(45, 140, 235, 0.18);
    color: #3EA6FF;
    border: 1px solid #2D8CEB;
    border-radius: 4px;
    padding: 2px 8px;
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 8.5pt;
    font-weight: 600;
}

QLabel#updatePublishedLabel {
    color: #B4B4B4;
    font-size: 8.5pt;
}

QPlainTextEdit#updateChangelog {
    background-color: #1A1A1A;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 5px;
    color: #F3F3F3;
    font-family: "Cascadia Mono", "Consolas", "Segoe UI", monospace;
    font-size: 8.5pt;
    padding: 8px;
    selection-background-color: #2D8CEB;
    selection-color: #FFFFFF;
}

QCheckBox, QRadioButton {
    spacing: 6px;
    color: #F3F3F3;
}

QCheckBox:disabled, QRadioButton:disabled {
    color: #787878;
}

QCheckBox::indicator {
    width: 14px;
    height: 14px;
    border-radius: 4px;
    border: 1px solid rgba(255, 255, 255, 0.22);
    background-color: __INPUT_BG__;
}

QCheckBox::indicator:hover {
    border-color: #4CC2FF;
}

QCheckBox::indicator:checked {
    background-color: #2D8CEB;
    border-color: #439BF0;
    image: url("__CHECK__");
}

QRadioButton::indicator {
    width: 14px;
    height: 14px;
    border-radius: 7px;
    border: 1px solid rgba(255, 255, 255, 0.22);
    background-color: __INPUT_BG__;
}

QRadioButton::indicator:hover {
    border-color: #4CC2FF;
}

QRadioButton::indicator:checked {
    border: 1.5px solid #4CC2FF;
    background-color: qradialgradient(
        cx:0.5, cy:0.5, radius:0.5,
        fx:0.5, fy:0.5,
        stop:0 #FFFFFF,
        stop:0.42 #FFFFFF,
        stop:0.52 #2D8CEB,
        stop:1 #2D8CEB
    );
}

QFrame#filterPill {
    background-color: __SURFACE_SUB_BG__;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 5px;
    padding: 1px;
}

QFrame#filterPill QRadioButton {
    padding: 2px 9px;
    border-radius: 4px;
    color: #B4B4B4;
    font-weight: 500;
    spacing: 0px;
}

QFrame#filterPill QRadioButton::indicator {
    width: 0px;
    height: 0px;
    border: none;
    background: transparent;
    margin: 0px;
    padding: 0px;
}

QFrame#filterPill QRadioButton:checked {
    background-color: #2D8CEB;
    color: #FFFFFF;
}

QFrame#filterPill QRadioButton:hover:!checked {
    color: #F3F3F3;
    background-color: __TOOL_HOVER_BG__;
}

QSlider::groove:horizontal {
    height: 4px;
    background: rgba(255, 255, 255, 0.14);
    border-radius: 2px;
}

QSlider::sub-page:horizontal {
    background: #2D8CEB;
    border-radius: 2px;
}

QSlider::handle:horizontal {
    background: #F3F3F3;
    border: 2px solid #4CC2FF;
    width: 10px;
    height: 10px;
    margin: -4px 0;
    border-radius: 5px;
}

QSlider::handle:horizontal:hover {
    background: #FFFFFF;
    border-color: #4CC2FF;
}

QSlider::handle:horizontal:disabled {
    background: #666666;
    border-color: #3A3A3A;
}

QProgressBar {
    background-color: __SURFACE_SUB_BG__;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 3px;
    max-height: 6px;
    min-height: 6px;
    text-align: center;
    color: transparent;
}

QProgressBar::chunk {
    background-color: #4CC2FF;
    border-radius: 2px;
}

QTableWidget {
    background-color: __TABLE_BG__;
    alternate-background-color: __TABLE_ALT_BG__;
    color: #F3F3F3;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 5px;
    gridline-color: rgba(255, 255, 255, 0.06);
    selection-background-color: rgba(45, 140, 235, 0.34);
    selection-color: #F3F3F3;
    outline: none;
}

QTableWidget::item {
    padding: 4px 8px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.05);
}

QTableWidget::item:selected {
    background-color: rgba(45, 140, 235, 0.34);
    color: #F3F3F3;
}

QHeaderView {
    background: transparent;
    border: none;
}

QHeaderView::section {
    background-color: __HEADER_BG__;
    color: #B4B4B4;
    border: none;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    border-right: 1px solid rgba(255, 255, 255, 0.06);
    padding: 4px 8px;
    font-size: 8.5pt;
    font-weight: 600;
}

QHeaderView::section:last {
    border-right: none;
}

QSplitter::handle {
    background-color: __SPLITTER_BG__;
}

QSplitter::handle:horizontal {
    width: 6px;
}

QSplitter::handle:vertical {
    height: 4px;
}

QSplitter::handle:hover {
    background-color: rgba(76, 194, 255, 0.45);
    border-radius: 2px;
}

QScrollBar:vertical {
    background: __SCROLL_TRACK_BG__;
    width: 8px;
    margin: 1px;
    border-radius: 4px;
}

QScrollBar::handle:vertical {
    background: rgba(255, 255, 255, 0.18);
    min-height: 24px;
    border-radius: 4px;
}

QScrollBar::handle:vertical:hover {
    background: rgba(255, 255, 255, 0.28);
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    background: none;
    height: 0px;
}

QScrollBar:horizontal {
    background: __SCROLL_TRACK_BG__;
    height: 8px;
    margin: 1px;
    border-radius: 4px;
}

QScrollBar::handle:horizontal {
    background: rgba(255, 255, 255, 0.18);
    min-width: 24px;
    border-radius: 4px;
}

QScrollBar::handle:horizontal:hover {
    background: rgba(255, 255, 255, 0.28);
}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {
    background: none;
    width: 0px;
}
"""


def _escape_qss_url(path: Path) -> str:
    """Return a POSIX path string safely escaped for double-quoted QSS url()."""
    return path.as_posix().replace("\\", "\\\\").replace('"', '\\"')


def build_studio_dark_qss(*, translucent: bool = False) -> str:
    """Build the Windows 11 Fluent Dark QSS in translucent Mica or opaque Solid Dark mode."""
    assets_dir = runtime_paths.get_ui_assets_dir()
    replacements = {
        "__WINDOW_BG__": "transparent" if translucent else PALETTE_TOKENS["bg_root"],
        "__GUTTER_BG__": "transparent" if translucent else PALETTE_TOKENS["bg_gutter"],
        "__SPLITTER_BG__": "transparent" if translucent else PALETTE_TOKENS["bg_gutter"],
        "__PANEL_BG__": (
            PALETTE_TOKENS["bg_panel_translucent"]
            if translucent
            else PALETTE_TOKENS["bg_panel"]
        ),
        "__HEADER_BG__": (
            PALETTE_TOKENS["bg_header_translucent"]
            if translucent
            else PALETTE_TOKENS["bg_header"]
        ),
        "__INPUT_BG__": (
            "rgba(20, 20, 20, 0.72)" if translucent else PALETTE_TOKENS["bg_input"]
        ),
        "__SURFACE_SUB_BG__": (
            "rgba(20, 20, 20, 0.62)" if translucent else PALETTE_TOKENS["bg_input"]
        ),
        "__CONTROL_BG__": (
            "rgba(255, 255, 255, 0.055)"
            if translucent
            else PALETTE_TOKENS["bg_control"]
        ),
        "__CONTROL_HOVER_BG__": (
            "rgba(255, 255, 255, 0.095)"
            if translucent
            else PALETTE_TOKENS["bg_control_hover"]
        ),
        "__CONTROL_PRESSED_BG__": (
            "rgba(255, 255, 255, 0.035)"
            if translucent
            else PALETTE_TOKENS["bg_control_pressed"]
        ),
        "__TOOL_BG__": (
            "rgba(255, 255, 255, 0.045)"
            if translucent
            else PALETTE_TOKENS["bg_header"]
        ),
        "__TOOL_HOVER_BG__": (
            "rgba(255, 255, 255, 0.085)"
            if translucent
            else PALETTE_TOKENS["bg_control_hover"]
        ),
        "__TOOL_PRESSED_BG__": (
            "rgba(255, 255, 255, 0.035)"
            if translucent
            else PALETTE_TOKENS["bg_control_pressed"]
        ),
        "__TABLE_BG__": "rgba(22, 22, 22, 0.55)" if translucent else "#1B1B1B",
        "__TABLE_ALT_BG__": (
            "rgba(255, 255, 255, 0.025)"
            if translucent
            else PALETTE_TOKENS["bg_panel"]
        ),
        "__DROPDOWN_BTN_BG__": (
            "rgba(255, 255, 255, 0.04)"
            if translucent
            else PALETTE_TOKENS["bg_header"]
        ),
        "__SCROLL_TRACK_BG__": (
            "rgba(0, 0, 0, 0.22)" if translucent else PALETTE_TOKENS["bg_input"]
        ),
        "__CHEVRON_DOWN__": _escape_qss_url(assets_dir / "chevron_down.svg"),
        "__CHEVRON_UP__": _escape_qss_url(assets_dir / "chevron_up.svg"),
        "__CHECK__": _escape_qss_url(assets_dir / "check.svg"),
    }
    qss = _STUDIO_DARK_QSS_TEMPLATE
    for placeholder, value in replacements.items():
        qss = qss.replace(placeholder, value)
    return qss


STUDIO_DARK_QSS = build_studio_dark_qss()


def build_studio_palette() -> QPalette:
    """Create a Windows 11 Fluent Dark QPalette matching Muzhen's palette tokens."""
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor("#191919"))
    palette.setColor(QPalette.ColorRole.WindowText, QColor("#F3F3F3"))
    palette.setColor(QPalette.ColorRole.Base, QColor("#202020"))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#1A1A1A"))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor("#2C2C2C"))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor("#F3F3F3"))
    palette.setColor(QPalette.ColorRole.Text, QColor("#F3F3F3"))
    palette.setColor(QPalette.ColorRole.Button, QColor("#2D2D2D"))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor("#F3F3F3"))
    palette.setColor(QPalette.ColorRole.BrightText, QColor("#FFFFFF"))
    palette.setColor(QPalette.ColorRole.Light, QColor("#454545"))
    palette.setColor(QPalette.ColorRole.Midlight, QColor("#363636"))
    palette.setColor(QPalette.ColorRole.Mid, QColor("#2C2C2C"))
    palette.setColor(QPalette.ColorRole.Dark, QColor("#232323"))
    palette.setColor(QPalette.ColorRole.Shadow, QColor("#0B0B0B"))
    palette.setColor(QPalette.ColorRole.Highlight, QColor("#2D8CEB"))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#FFFFFF"))
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor("#787878"))

    palette.setColor(
        QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor("#787878")
    )
    palette.setColor(
        QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor("#787878")
    )
    palette.setColor(
        QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, QColor("#787878")
    )
    return palette


def apply_studio_theme(app: QApplication, *, translucent: bool = False) -> None:
    """Apply Fusion style, Windows 11 Fluent Dark palette, font stack, and QSS."""
    app.setStyle("Fusion")
    app.setPalette(build_studio_palette())
    font = QFont()
    font.setFamilies(["Segoe UI Variable Text", "Segoe UI", "Microsoft YaHei UI"])
    font.setPointSizeF(9.5)
    app.setFont(font)
    app.setProperty("_muzhen_translucent_qss", bool(translucent))
    app.setStyleSheet(build_studio_dark_qss(translucent=translucent))
