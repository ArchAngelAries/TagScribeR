"""The main window's two layouts: Classic (the 200 px sidebar) and Studio.

Studio is one thin frame around the pictures: a narrow rail with a mark that glides to the current page, and a bar that
says what is true everywhere in the app: the page, the open folder, what is left to do, and what is running. Every
page, shortcut and control of the Classic layout is the same; switching is immediate and loses nothing.
"""
from __future__ import annotations

import os

from PySide6.QtCore import QRect, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QFont, QLinearGradient, QPainter, QRadialGradient
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QListWidget, QMenu, QPushButton, QStyle, QStyledItemDelegate,
                               QVBoxLayout, QWidget)

from tabs import icons, theme
from tabs.motion import Spring

KEY = "ui.layout"
CHOICES = (("Classic", "classic"), ("Studio", "studio"))
RAIL, ROW, UNLIMITED = 100, 70, 16777215
PURPOSE = ("Look through a dataset, tag it and check its health.",
           "Let a vision model write captions, then review them.",
           "Crop, resize and adjust copies; your originals stay as they are.",
           "Collect pictures into sets and export them for training.",
           "See, edit or clean what a picture file says about itself.",
           "Train a LoRA on the open folder.",
           "How TagScribeR looks, and where it finds things.")
_windows: list = []


def is_studio() -> bool:
    from core.config import settings
    return settings().get(KEY, "classic") == "studio"


class RailDelegate(QStyledItemDelegate):
    """An icon over its word; the current page's mark is drawn by the rail itself, because it moves."""

    def sizeHint(self, _option, _index) -> QSize:
        return QSize(RAIL - 8, ROW)

    def paint(self, p, option, index) -> None:
        on = bool(option.state & (QStyle.State_Selected | QStyle.State_MouseOver))
        r = option.rect
        p.save()
        color = theme.qcolor("text_primary" if on else "text_secondary")
        here = bool(option.state & QStyle.State_Selected)
        ic = index.data(Qt.DecorationRole)
        if ic is not None:
            record = icons.lookup(ic)
            ink = theme.color("text_on_accent") if here else color.name()
            drawn = icons.icon(record[0], ink) if record else ic
            drawn.paint(p, QRect(r.center().x() - 12, r.top() + 12, 24, 24))
        f = QFont(option.font)
        f.setPointSizeF(8.5)
        f.setWeight(QFont.DemiBold if here else QFont.Normal)
        p.setFont(f)
        p.setPen(color)
        p.drawText(r.adjusted(-4, 45, 4, 0), Qt.AlignHCenter | Qt.AlignTop, index.data(Qt.DisplayRole))
        if option.state & QStyle.State_HasFocus and option.state & QStyle.State_KeyboardFocusChange:
            p.setPen(theme.qcolor("focus"))
            p.drawRoundedRect(QRectF(r).adjusted(3, 3, -3, -3), 10, 10)
        p.restore()


class NavList(QListWidget):
    """The page list. In Studio it is the rail."""

    def __init__(self):
        super().__init__()
        self.studio = False
        self._plain = self.itemDelegate()
        self._rail = RailDelegate(self)
        self._mark = Spring(self, lambda _v: self.viewport().update(), response=0.26)
        self.currentRowChanged.connect(self._moved)

    def set_studio(self, on: bool) -> None:
        self.studio = on
        self.setItemDelegate(self._rail if on else self._plain)
        self.setMouseTracking(on)
        self.scheduleDelayedItemsLayout()
        self._mark.jump(max(0, self.currentRow()) * ROW)

    def _moved(self, row: int) -> None:
        if row >= 0:
            self._mark.to(row * ROW)

    def paintEvent(self, event):
        if self.studio and self.count():
            p = QPainter(self.viewport())
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(Qt.NoPen)
            top = self.visualItemRect(self.item(0)).top() + self._mark.value
            tile = QRectF(self.visualItemRect(self.item(0)).center().x() - 27, top + 5, 54, 38)
            glow = QRadialGradient(tile.center(), 50)               # the mark lights what is around it
            c = theme.qcolor("accent")
            for stop, a in ((0.0, 90), (0.55, 34), (1.0, 0)):
                c.setAlpha(a)
                glow.setColorAt(stop, c)
            p.setBrush(glow)
            p.drawEllipse(tile.center(), 50, 50)
            sweep = QLinearGradient(tile.topLeft(), tile.bottomRight())
            sweep.setColorAt(0, theme.qcolor("accent"))
            sweep.setColorAt(1, theme.qcolor("accent_2"))
            p.setBrush(sweep)
            p.drawRoundedRect(tile, 14, 14)
            p.end()
        super().paintEvent(event)


class JobChip(QPushButton):
    """What is running, on every page: words, and a thin line that fills. A click goes to it."""

    def __init__(self):
        super().__init__()
        self.setObjectName("job_chip")
        self.fraction = None

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.fraction is None:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        w = self.width() - 24
        p.setBrush(theme.qcolor("border_subtle"))
        p.drawRoundedRect(QRectF(12, self.height() - 6, w, 2), 1, 1)
        p.setBrush(theme.qcolor("accent"))
        p.drawRoundedRect(QRectF(12, self.height() - 6, max(2.0, w * self.fraction), 2), 1, 1)


class TopBar(QWidget):
    def __init__(self, window):
        super().__init__()
        from tabs.workspace.context import workspace
        self.win, self.ctx = window, workspace()
        self.setObjectName("top_bar")
        self.setAttribute(Qt.WA_StyledBackground)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(22, 14, 18, 14)
        lay.setSpacing(8)
        words = QVBoxLayout()
        words.setSpacing(0)
        self.title, self.purpose = QLabel(), QLabel()
        self.title.setObjectName("page_title")
        self.purpose.setObjectName("page_purpose")
        self.purpose.setMinimumWidth(60)
        words.addWidget(self.title)
        words.addWidget(self.purpose)
        lay.addLayout(words, 1)
        self.job = JobChip()
        self.job.clicked.connect(self._go_to_job)
        self.folder = self._chip("Open or switch the dataset folder")
        icons.set(self.folder, "folder")
        self.folder.setMenu(QMenu(self.folder))
        self.folder.menu().aboutToShow.connect(self._fill_folder_menu)
        self.pictures = self._chip("Show every picture (clears the filter)", "")
        self.missing = self._chip("Show only the pictures that have no caption yet", "missing:caption")
        self.unsaved = self._chip("Show only the pictures with unsaved changes", "is:unsaved")
        self.command = self._chip("Find and run any action, filter or help topic (Ctrl+K)")
        self.command.setText("Search or run…   Ctrl K")
        self.command.clicked.connect(window.open_palette)
        icons.set(self.command, "scan")
        for w in (self.job, self.folder, self.pictures, self.missing, self.unsaved, self.command):
            lay.addWidget(w)
        self._soon = QTimer(self, singleShot=True, interval=120)
        self._soon.timeout.connect(self.refresh)
        for sig in (self.ctx.session_changed, self.ctx.dirty_changed):
            sig.connect(self._soon.start)
        self.ctx.entries_changed.connect(self._later)
        self.ctx.entries_removed.connect(self._later)
        self._jobs = QTimer(self, interval=700)
        self._jobs.timeout.connect(self.refresh_job)

    def _chip(self, tip: str, query: str | None = None) -> QPushButton:
        b = QPushButton()
        b.setProperty("chip", True)
        b.setToolTip(tip)
        b.setCursor(Qt.PointingHandCursor)
        if query is not None:
            b.clicked.connect(lambda _=False, q=query: self._filter(q))
        return b

    def _later(self, *_):
        self._soon.start()

    def showEvent(self, event):
        super().showEvent(event)
        self._jobs.start()
        self.refresh()
        self.refresh_job()

    def hideEvent(self, event):
        super().hideEvent(event)
        self._jobs.stop()

    def set_page(self, index: int, name: str) -> None:
        self.title.setText(name)
        self.purpose.setText(PURPOSE[index] if 0 <= index < len(PURPOSE) else "")

    def _filter(self, query: str) -> None:
        if getattr(self.win.stack.currentWidget(), "browser", None) is None:
            self.win.sidebar.setCurrentRow(0)
        self.win._active_browser().set_filter(query)

    def _fill_folder_menu(self) -> None:
        menu = self.folder.menu()
        menu.clear()
        menu.addAction("Open folder…", lambda: self.win._active_browser().select_folder())
        recent = self.ctx.recent_folders()
        if recent:
            menu.addSeparator()
        for f in recent:
            menu.addAction(f.replace("&", "&&"), lambda f=f: self.ctx.confirm_discard(self.win) and self.ctx.open_folder(
                f, self.ctx.cfg.get("ui.recursive_scan", False), self.win))

    def refresh(self) -> None:
        has = self.ctx.session is not None
        for w in (self.pictures, self.missing, self.unsaved):
            w.setVisible(has)
        if not has:
            self.folder.setText("Open a folder")
            return
        name = os.path.basename(str(self.ctx.folder).rstrip("\\/")) or str(self.ctx.folder)
        self.folder.setText((name if len(name) <= 28 else name[:27] + "…").replace("&", "&&"))
        self.folder.setToolTip(f"{self.ctx.folder}\nOpen or switch the dataset folder")
        c = self.ctx.model.counts()
        self.pictures.setText(f"{c['images']:,} picture{'' if c['images'] == 1 else 's'}")
        self.missing.setText(f"{c['missing']:,} without caption")
        self.missing.setVisible(c["missing"] > 0)
        self.unsaved.setText(f"{c['unsaved']:,} unsaved")
        self.unsaved.setVisible(c["unsaved"] > 0)

    def refresh_job(self) -> None:
        from inference import worker
        train, bar, text = self.win.tab_train, None, ""
        if train.state in ("running", "pausing"):
            text, bar, self._job_row = train.headline() or "Training", train.progress, 5
        elif worker.any_running():
            text, bar, self._job_row = "Captioning", self.win.tab_caption.progress_bar, 1
            if bar.maximum() > 0 and self.win.tab_caption.isVisible() | (bar.value() > 0):
                text = f"Captioning {bar.value():,} of {bar.maximum():,}"
        self.job.setVisible(bool(text))
        if text:
            self.job.setText(text)
            known = bar.maximum() > bar.minimum()
            self.job.fraction = max(0.0, min(1.0, bar.value() / bar.maximum())) if known else None
            self.job.setToolTip("Go to the running job")
            self.job.update()

    def _go_to_job(self) -> None:
        self.win.sidebar.setCurrentRow(getattr(self, "_job_row", 0))


def attach(window) -> None:
    """Give a main window its top bar and page movement, and put it in the layout chosen in Settings."""
    window._page_spring = Spring(window, lambda v: _place_page(window, v), response=0.24)
    _windows.append(window)
    window.destroyed.connect(lambda *_: _windows.remove(window) if window in _windows else None)
    apply(window, is_studio())


def _place_page(window, v: float) -> None:
    page = window.stack.currentWidget()
    if page is not None:
        page.move(0, round(v))


def page_changed(window, index: int, before: int) -> None:
    window.top_bar.set_page(index, window.sidebar.item(index).text() if window.sidebar.item(index) else "")
    if window.sidebar.studio and window.isVisible() and index != before:
        s = window._page_spring
        s.stop()
        s.value = 34.0 if index > before else -34.0      # arrives from the side of the rail it lies on
        s.to(0)


def apply(window, studio: bool) -> None:
    side = window.sidebar_container
    window.sidebar.set_studio(studio)
    side.setProperty("studio", studio)
    side.setFixedWidth(RAIL if studio else 200)
    window.sidebar.setIconSize(QSize(22, 22) if studio else window._nav_icon_size)
    window.top_bar.setVisible(studio)
    window.btn_help.setText("Help" if studio else "Help / Manual")
    window.support_bar.set_compact(studio)
    for i in range(window.stack.count()):                # room between the pane's edge and what is on it
        lay = window.stack.widget(i).layout()
        if lay is not None:
            if not hasattr(window.stack.widget(i), "_classic_margins"):
                window.stack.widget(i)._classic_margins = lay.contentsMargins()
            if studio:
                lay.setContentsMargins(16, 14, 14, 8)
            else:
                lay.setContentsMargins(window.stack.widget(i)._classic_margins)
    for w in [x for x in window.findChildren(QWidget) if hasattr(x, "set_studio") and x is not window.sidebar]:
        w.set_studio(studio)                             # a page part with a Studio form of its own (may move widgets)
    for w in window.findChildren(QWidget):
        measure = w.property("measure")                  # a form no wider than it reads well
        if measure:
            w.setMaximumWidth(int(measure) if studio else UNLIMITED)
        if w.property("studio_hides"):                   # its job is done by the top bar
            w.setVisible(not studio)
        if w.property("studio_only"):
            w.setVisible(studio)
    page_changed(window, window.stack.currentIndex(), window.stack.currentIndex())


def set_layout(name: str) -> None:
    """Remember the layout and switch every open window to it."""
    from core.config import settings
    settings().set(KEY, name)
    theme.set_studio(name == "studio")
    for w in list(_windows):
        apply(w, name == "studio")
