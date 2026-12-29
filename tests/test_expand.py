"""Every text field can be made larger: the one-line fields' editor and the text boxes' handle."""
import pytest

QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from tabs import expand  # noqa: E402


@pytest.fixture
def app():
    a = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    e = expand.install(a)
    yield a
    a.removeEventFilter(e)


class Panel(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        lay = QtWidgets.QVBoxLayout(self)
        self.line, self.search, self.key = (QtWidgets.QLineEdit() for _ in range(3))
        self.search.setProperty("no_expand", True)
        self.key.setEchoMode(QtWidgets.QLineEdit.Password)
        self.combo, self.spin = QtWidgets.QComboBox(), QtWidgets.QSpinBox()
        self.combo.setEditable(True)
        self.box = QtWidgets.QPlainTextEdit()
        self.box.setFixedHeight(90)
        for w in (self.line, self.search, self.key, self.combo, self.spin, self.box):
            lay.addWidget(w)
        self.show()


def test_which_fields_get_a_button(app):
    p = Panel()
    assert [a.toolTip() for a in p.line.actions()] == ["Open in a large editor (F4)"]
    for w in (p.search, p.key, p.combo.lineEdit(), p.spin.lineEdit()):
        assert not w.actions()
    p.hide(), p.show()
    assert len(p.line.actions()) == 1                    # shown again: still one


def test_the_large_editor_writes_back_one_line_and_can_be_undone(app, monkeypatch):
    p = Panel()
    p.line.setText("a short prompt")
    edited = []
    p.line.textEdited.connect(edited.append)

    def fill(dlg):
        assert dlg.edit.toPlainText() == "a short prompt"
        dlg.edit.setPlainText("first line,\n  second line\n\n")
        return QtWidgets.QDialog.Accepted
    monkeypatch.setattr(expand.LargeEditor, "exec", fill)
    p.line.setFocus()
    QTest.keyClick(p.line, Qt.Key_F4)
    assert p.line.text() == "first line, second line" and edited == ["first line, second line"]
    p.line.undo()
    assert p.line.text() == "a short prompt"
    monkeypatch.setattr(expand.LargeEditor, "exec", lambda d: d.edit.setPlainText("x") or QtWidgets.QDialog.Rejected)
    expand.open_large(p.line)
    assert p.line.text() == "a short prompt"


def test_text_without_line_breaks_is_kept_exactly():
    assert expand.one_line("  two  spaces, kept  ") == "  two  spaces, kept  "


def _mouse(w, kind, y, button=Qt.LeftButton):
    pos = QPointF(5, 3)
    w.event(QMouseEvent(kind, pos, QPointF(5, y), button, button, Qt.NoModifier))


def test_the_handle_resizes_remembers_and_resets(app):
    p = Panel()
    h = p.box._expand_handle
    assert h.name == "Panel.box"
    _mouse(h, QEvent.MouseButtonPress, 100)
    _mouse(h, QEvent.MouseMove, 220)
    _mouse(h, QEvent.MouseButtonRelease, 220)
    assert p.box.height() == 210 or p.box.maximumHeight() == 210
    again = Panel()
    assert again.box.maximumHeight() == 210              # remembered for the next window
    _mouse(again.box._expand_handle, QEvent.MouseButtonDblClick, 0)
    assert again.box.maximumHeight() == 90 and Panel().box.maximumHeight() == 90


def test_a_box_that_fills_a_dialog_has_no_handle(app):
    d = QtWidgets.QDialog()
    box = QtWidgets.QPlainTextEdit(d)
    d.show()
    assert not hasattr(box, "_expand_handle")
    capped = QtWidgets.QTextBrowser(d)
    capped.setMaximumHeight(150)
    capped.show()
    assert capped._expand_handle                         # the dialog's edge would not make this one taller
