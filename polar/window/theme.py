"""Colours and sizes of the window. Panels take them from here, never as numbers of their own."""

from __future__ import annotations

from pathlib import Path

BACKGROUND = "#101418"
SURFACE = "#171d23"
RAISED = "#202830"
LINE = "#2d3741"
TEXT = "#e6ebef"
MUTED = "#93a1ad"
ACCENT = "#4cc2d6"
GOOD, WARN, BAD = "#4fb477", "#e0a93b", "#e5605e"
# Data. In this order, never by rank; at most eight in one picture.
SERIES = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767"]
NEGATIVE, NEUTRAL, POSITIVE = "#e66767", "#383835", "#3987e5"  # weights, differences
GAP = 12

SMALL, NORMAL, LARGE, HUGE = 11, 13, 15, 22  # sizes of the type
FAINT = "#5d6a76"  # for what may be overlooked: grid labels that repeat, switched off things
HOVER = "#263039"
SELECTED = "#1d3a43"  # the accent, laid thinly over the surface

_here = Path(__file__).parent.as_posix()
STYLE = f"""
* {{ outline: none; }}
QWidget {{ color: {TEXT}; }}
QMainWindow, QDialog, QMessageBox {{ background: {BACKGROUND}; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; border: none; }}
QToolTip {{ background: {RAISED}; color: {TEXT}; border: 1px solid {LINE}; padding: 6px 8px; }}

QPushButton {{ background: {RAISED}; border: 1px solid {LINE}; border-radius: 5px; padding: 0 12px; min-height: 26px; }}
QPushButton:hover {{ background: {HOVER}; }}
QPushButton:pressed {{ background: {LINE}; }}
QPushButton:focus {{ border-color: {ACCENT}; }}
QPushButton:disabled {{ color: {FAINT}; background: transparent; }}
QPushButton[look="main"] {{ background: {ACCENT}; border-color: {ACCENT}; color: #06262c; font-weight: 600; }}
QPushButton[look="main"]:hover {{ background: #6bd0e1; }}
QPushButton[look="main"]:focus {{ border-color: {TEXT}; }}
QPushButton[look="main"]:disabled {{ background: {RAISED}; border-color: {LINE}; color: {FAINT}; }}
QPushButton[look="quiet"] {{ background: transparent; border-color: transparent; color: {MUTED}; padding: 0 8px; }}
QPushButton[look="quiet"]:hover {{ color: {TEXT}; background: {RAISED}; }}
QPushButton[look="quiet"]:focus {{ border-color: {LINE}; }}
QPushButton[look="part"] {{ background: transparent; border: none; border-radius: 4px; color: {MUTED}; padding: 0 10px; min-height: 22px; }}
QPushButton[look="part"]:hover {{ color: {TEXT}; }}
QPushButton[look="part"]:checked {{ background: {LINE}; color: {TEXT}; }}

QLineEdit, QComboBox, QAbstractSpinBox, QPlainTextEdit, QTextEdit {{
  background: {BACKGROUND}; border: 1px solid {LINE}; border-radius: 5px; padding: 0 8px; min-height: 26px;
  selection-background-color: {ACCENT}; selection-color: #06262c; }}
QLineEdit:hover, QComboBox:hover, QAbstractSpinBox:hover {{ border-color: #3f4c58; }}
QLineEdit:focus, QComboBox:focus, QAbstractSpinBox:focus, QPlainTextEdit:focus, QTextEdit:focus {{ border-color: {ACCENT}; }}
QLineEdit:disabled, QComboBox:disabled, QAbstractSpinBox:disabled {{ color: {MUTED}; background: transparent; border-color: transparent; }}
QLineEdit[state="changed"], QComboBox[state="changed"] {{ border-color: {ACCENT}; background: {SELECTED}; }}
QLineEdit[state="wrong"] {{ border-color: {BAD}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox::down-arrow {{ image: url("{_here}/chevron.png"); width: 10px; height: 10px; }}
QComboBox::down-arrow:disabled {{ image: none; }}
QComboBox QAbstractItemView {{ background: {RAISED}; border: 1px solid {LINE}; selection-background-color: {SELECTED}; selection-color: {TEXT}; padding: 4px; }}

QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator, QAbstractItemView::indicator {{ width: 14px; height: 14px; border: 1px solid #4a5865; border-radius: 4px; background: {BACKGROUND}; }}
QCheckBox::indicator:hover, QCheckBox:focus::indicator {{ border-color: {ACCENT}; }}
QCheckBox::indicator:checked, QAbstractItemView::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; image: url("{_here}/tick.png"); }}
QCheckBox::indicator:disabled {{ border-color: {LINE}; }}
QCheckBox:disabled {{ color: {FAINT}; }}

QSlider::groove:horizontal {{ height: 3px; background: {LINE}; border-radius: 1px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 1px; }}
QSlider::handle:horizontal {{ width: 12px; height: 12px; margin: -5px 0; border-radius: 6px; background: {TEXT}; }}

QTabWidget::pane {{ border: none; }}
QTabBar {{ background: transparent; }}
QTabBar::tab {{ background: transparent; color: {MUTED}; padding: 9px 2px 8px 2px; margin-right: 20px; border-bottom: 2px solid transparent; }}
QTabBar::tab:hover {{ color: {TEXT}; }}
QTabBar::tab:disabled {{ color: {FAINT}; border-bottom-color: transparent; }}
QTabBar::tab:selected:enabled {{ color: {TEXT}; border-bottom-color: {ACCENT}; }}

QTableView, QTreeView, QListView {{ background: transparent; border: none; gridline-color: {LINE}; selection-background-color: {SELECTED}; selection-color: {TEXT}; alternate-background-color: {SURFACE}; }}
QHeaderView {{ background: transparent; }}
QHeaderView::section {{ background: transparent; color: {MUTED}; border: none; border-bottom: 1px solid {LINE}; padding: 4px 8px; font-weight: 400; }}
QTableCornerButton::section {{ background: transparent; border: none; }}

QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
QScrollBar::handle {{ background: {LINE}; border-radius: 3px; margin: 2px; min-height: 28px; min-width: 28px; }}
QScrollBar::handle:hover {{ background: #465360; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

QSplitter::handle {{ background: {LINE}; }}
QMenu {{ background: {RAISED}; border: 1px solid {LINE}; padding: 4px; }}
QMenu::item {{ padding: 5px 14px; border-radius: 4px; }}
QMenu::item:selected {{ background: {SELECTED}; }}
QMenu::item:disabled {{ color: {FAINT}; background: transparent; }}
QMenu::separator {{ height: 1px; background: {LINE}; margin: 4px 8px; }}
"""


def tint(colour: str, share: float):
    """The colour, partly see-through. (Qt reads "#rrggbbaa" in another order than most.)"""
    from PySide6.QtGui import QColor

    out = QColor(colour)
    out.setAlphaF(share)
    return out


def apply(app) -> None:
    """Gives the whole program its look."""
    from PySide6.QtGui import QColor, QFont, QPalette

    app.setStyle("Fusion")
    font = QFont(app.font())
    font.setPixelSize(NORMAL)
    font.setFeature(QFont.Tag("tnum"), 1)  # all digits equally wide, so that numbers stand in columns
    app.setFont(font)
    palette, role = QPalette(), QPalette.ColorRole
    for r, colour in ((role.Window, BACKGROUND), (role.Base, BACKGROUND), (role.AlternateBase, SURFACE), (role.Button, RAISED), (role.ToolTipBase, RAISED),
                      (role.WindowText, TEXT), (role.Text, TEXT), (role.ButtonText, TEXT), (role.ToolTipText, TEXT), (role.PlaceholderText, FAINT),
                      (role.Highlight, ACCENT), (role.HighlightedText, "#06262c"), (role.Link, ACCENT)):
        palette.setColor(r, QColor(colour))
    for r in (role.Text, role.WindowText, role.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, r, QColor(FAINT))
    app.setPalette(palette)
    app.setStyleSheet(STYLE)
