"""A closed browser panel no longer hears the shared undo stack (it used to raise on a deleted button)."""
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication


def test_the_undo_stack_does_not_call_a_deleted_browser_panel(monkeypatch):
    import sys
    from tabs.workspace.browser import DatasetBrowser
    from tabs.workspace.context import WorkspaceContext
    _app = QApplication.instance() or QApplication([])
    ctx = WorkspaceContext()
    panel = DatasetBrowser(ctx)
    ctx.undo_stack.redoTextChanged.emit("edit")
    assert "Redo edit" in panel.btn_redo.toolTip()
    panel.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda *a: errors.append(a))
    monkeypatch.setattr(sys, "unraisablehook", lambda a: errors.append(a))
    ctx.undo_stack.undoTextChanged.emit("x")
    ctx.undo_stack.redoTextChanged.emit("x")
    assert not errors
