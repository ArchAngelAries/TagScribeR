"""Text fields that grow, everywhere: installed once on the QApplication, so a new field needs nothing.

* A one-line field gets a small button at its right end (and F4) that opens its text in a large editor.
* A text box gets a handle under its text: drag it to make the box taller or shorter, double-click it to go back.
  The height is remembered.

Left alone: number boxes, dropdowns, passwords and keys, read-only one-line fields, search boxes (property
"no_expand"), and text boxes that already grow with a dialog's own edge.
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, Qt
from PySide6.QtGui import QAction, QColor, QPainter
from PySide6.QtWidgets import (QAbstractSpinBox, QApplication, QComboBox, QDialog, QDialogButtonBox, QLabel, QLineEdit,
                               QPlainTextEdit, QTextBrowser, QTextEdit, QVBoxLayout, QWidget)

from tabs import theme

KEY = "ui.text_heights"
MAX_SMALLEST = 44            # a box never shrinks below about two lines
UNLIMITED = 16777215         # QWIDGETSIZE_MAX
NARROW = 150                 # px: a one-line field narrower than this keeps its room for the text


def one_line(text: str) -> str:
    """The editor's text as a one-line field takes it: line breaks become spaces, nothing else changes."""
    return " ".join(part.strip() for part in text.splitlines() if part.strip()) if "\n" in text else text


def field_name(widget) -> str:
    """A stable name for a field, "CaptionTab.prompt_input": its attribute on the widget that made it. "" if none."""
    own = widget.property("field_name")
    if own:
        return str(own)
    p = widget.parentWidget()
    while p is not None:
        for name, value in vars(p).items():
            if value is widget:
                return f"{type(p).__name__}.{name}"
        p = p.parentWidget()
    return ""


class LargeEditor(QDialog):
    """A one-line field's text with room to read and write it."""

    def __init__(self, line: QLineEdit):
        super().__init__(line.window())
        self.setWindowTitle(line.accessibleName() or "Edit text")
        self.resize(720, 360)
        lay = QVBoxLayout(self)
        self.edit = QPlainTextEdit(line.text())
        self.edit.setPlaceholderText(line.placeholderText())
        self.edit.moveCursor(self.edit.textCursor().MoveOperation.End)
        lay.addWidget(self.edit)
        note = QLabel("This is a one-line field: line breaks become spaces. Ctrl+Enter keeps the text, Esc cancels.")
        theme.set_role(note, "secondary")
        note.setWordWrap(True)
        lay.addWidget(note)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
        ok = QAction(self)
        ok.setShortcuts(["Ctrl+Return", "Ctrl+Enter"])
        ok.triggered.connect(self.accept)
        self.addAction(ok)
        self.edit.setFocus()


def open_large(line: QLineEdit) -> None:
    dlg = LargeEditor(line)
    if dlg.exec() == QDialog.Accepted:
        text = one_line(dlg.edit.toPlainText())
        if text != line.text():
            line.selectAll()
            line.insert(text)            # as typing does it: undo works and the field's own signals fire
            line.editingFinished.emit()
    dlg.deleteLater()


class Handle(QWidget):
    """The strip under a text box's text that sets its height."""
    HEIGHT = 9

    def __init__(self, box):
        super().__init__(box)
        self.box = box
        self.name = field_name(box)
        self._before = (box.minimumHeight(), box.maximumHeight())
        self._drag = None
        self.setCursor(Qt.SizeVerCursor)
        self.setToolTip("Drag to make this box taller or shorter. Double-click for its usual size.")
        m = box.viewportMargins()
        box.setViewportMargins(m.left(), m.top(), m.right(), m.bottom() + self.HEIGHT)
        height = _heights().get(self.name)
        if self.name and isinstance(height, int):
            self.set_height(height)
        self.place()
        self.show()

    def place(self):
        r = self.box.rect()
        self.setGeometry(QRect(1, r.height() - self.HEIGHT - 1, r.width() - 2, self.HEIGHT))
        self.raise_()

    def set_height(self, h: int):
        self.box.setFixedHeight(max(MAX_SMALLEST, min(int(h), 2000)))

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._drag = (e.globalPosition().y(), self.box.height())

    def mouseMoveEvent(self, e):
        if self._drag:
            self.set_height(self._drag[1] + round(e.globalPosition().y() - self._drag[0]))

    def mouseReleaseEvent(self, _e):
        if self._drag and self.box.height() != self._drag[1]:
            _remember(self.name, self.box.height())
        self._drag = None

    def mouseDoubleClickEvent(self, _e):
        self._drag = None
        self.box.setMinimumHeight(self._before[0])
        self.box.setMaximumHeight(self._before[1])
        self.box.updateGeometry()
        _remember(self.name, None)

    def paintEvent(self, _e):
        p = QPainter(self)
        c = QColor(theme.color("text_secondary"))
        c.setAlpha(210 if self.underMouse() else 120)
        p.setPen(Qt.NoPen)
        p.setBrush(c)
        mid = self.rect().center() - QPoint(13, 1)
        p.drawRoundedRect(QRect(mid.x(), mid.y(), 26, 3), 1.5, 1.5)

    def enterEvent(self, _e):
        self.update()

    def leaveEvent(self, _e):
        self.update()


def _heights() -> dict:
    from core.config import settings
    saved = settings().get(KEY, {})
    return saved if isinstance(saved, dict) else {}


def _remember(name: str, height: int | None) -> None:
    if not name:
        return
    from core.config import settings
    saved = {k: v for k, v in _heights().items() if k != name}
    if height is not None:
        saved[name] = height
    settings().set(KEY, saved)


class Expander(QObject):
    """The application-wide filter that gives each field its button or handle when it is first shown."""

    @staticmethod
    def _wants_button(w) -> bool:
        return (isinstance(w, QLineEdit) and not isinstance(w.parent(), (QComboBox, QAbstractSpinBox))
                and w.echoMode() == QLineEdit.Normal and not w.isReadOnly() and w.validator() is None
                and not w.property("no_expand"))

    @staticmethod
    def _wants_handle(w) -> bool:
        if not isinstance(w, (QPlainTextEdit, QTextEdit)) or w.property("no_expand"):
            return False
        capped = w.maximumHeight() < UNLIMITED        # the window's edge cannot make this one taller
        return capped or not (isinstance(w, QTextBrowser) or isinstance(w.window(), QDialog))

    def eventFilter(self, obj, event):
        t = event.type()
        if t == QEvent.Show and not event.spontaneous():
            if not isinstance(obj, (QLineEdit, QPlainTextEdit, QTextEdit)) or obj.property("expander"):
                return False
            if self._wants_button(obj):
                obj.setProperty("expander", True)
                self._add_button(obj)
            elif self._wants_handle(obj):
                obj.setProperty("expander", True)
                obj._expand_handle = Handle(obj)
        elif t == QEvent.Resize and isinstance(obj, QLineEdit):
            act = getattr(obj, "_expand_action", None)
            if act is not None:                       # no room for it: F4 still works
                act.setVisible(obj.width() >= NARROW)
        elif t == QEvent.Resize:
            handle = getattr(obj, "_expand_handle", None) if isinstance(obj, (QPlainTextEdit, QTextEdit)) else None
            if handle is not None:
                handle.place()
        elif t == QEvent.KeyPress and event.key() == Qt.Key_F4 and event.modifiers() == Qt.NoModifier \
                and isinstance(obj, QLineEdit) and obj.property("expander"):
            open_large(obj)
            return True
        return False

    @staticmethod
    def _add_button(line: QLineEdit):
        from tabs.icons import icon
        act = QAction(icon("expand"), "Open in a large editor (F4)", line)
        act.triggered.connect(lambda _=False: open_large(line))
        line.addAction(act, QLineEdit.TrailingPosition)
        line._expand_action = act
        act.setVisible(line.width() >= NARROW)


def install(app: QApplication) -> Expander:
    e = Expander(app)
    app.installEventFilter(e)
    return e
