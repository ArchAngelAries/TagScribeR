"""Pieces that only the Studio layout shows: the training dashboard's head and the grid's opening screen."""
from __future__ import annotations

import os

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QLinearGradient, QPainter, QRadialGradient
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from tabs import icons, theme
from tabs.motion import Spring


def sweep(rect: QRectF, alpha: int = 255) -> QLinearGradient:
    """The signature gradient across `rect`."""
    g = QLinearGradient(rect.topLeft(), QPointF(rect.right(), rect.top() + rect.height() * 0.35))
    g.setColorAt(0, theme.qcolor("accent", alpha))
    g.setColorAt(1, theme.qcolor("accent_2", alpha))
    return g


class RunHero(QWidget):
    """The run at a glance: how far, how long still, and four figures that matter. `show_run` takes plain texts."""

    H, SMALL = 188, 112                     # with and without the figures

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("run_hero")
        self.setProperty("studio_only", True)
        self.setMinimumWidth(320)
        self.setFixedHeight(self.SMALL)
        self.title, self.note, self.fraction, self.live = "Ready to train", "", None, False
        self.tiles: list[tuple[str, str, str]] = []            # (label, value, "" | "warning")
        self._bar = Spring(self, lambda _v: self.update(), response=0.5, tolerance=0.001)
        self.setToolTip("How far the run is, and the time left at its present speed. Heat is the graphics card's hottest "
                        "point; the clock is its present speed. When a card gets too hot it lowers its clock, and "
                        "training slows down.")
        self.hide()

    def show_run(self, title: str, note: str = "", fraction: float | None = None, tiles=(), live: bool = False) -> None:
        self.title, self.note, self.fraction, self.live = title, note, fraction, live
        self.tiles = list(tiles)
        self.setFixedHeight(self.H if self.tiles else self.SMALL)
        self.setAccessibleName(". ".join([title, note] + [f"{a} {b}" for a, b, _c in self.tiles]))
        target = max(0.0, min(1.0, fraction or 0.0))
        if target < self._bar.value or not self.isVisible():
            self._bar.jump(target)
        else:
            self._bar.to(target)
        self.update()

    def _font(self, points: float, weight) -> QFont:
        f = QFont(self.font())
        f.setPointSizeF(points)
        f.setWeight(weight)
        return f

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        box = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setPen(theme.qcolor("text_primary", 26))
        p.setBrush(theme.qcolor("text_primary", 13))
        p.drawRoundedRect(box, 18, 18)
        if self.live:                                           # a running job glows from its corner
            glow = QRadialGradient(box.topLeft(), box.width() * 0.7)
            glow.setColorAt(0, theme.qcolor("accent", 52))
            glow.setColorAt(1, theme.qcolor("accent", 0))
            p.setPen(Qt.NoPen)
            p.setBrush(glow)
            p.drawRoundedRect(box, 18, 18)
        inner = box.adjusted(20, 14, -20, -16)
        big = f"{int(self._bar.value * 100)}%" if self.fraction is not None else ""
        x = inner.left()
        if big:
            f = self._font(34, QFont.Bold)
            w = QFontMetrics(f).horizontalAdvance("100%") + 14
            p.setFont(f)
            p.setPen(theme.qcolor("text_primary"))
            p.drawText(QRectF(x, inner.top(), w, 58), Qt.AlignLeft | Qt.AlignVCenter, big)
            x += w
        for text, f, key, y, h in ((self.title, self._font(15, QFont.DemiBold), "text_primary", 5, 26),
                                   (self.note, self._font(10, QFont.Normal), "text_secondary", 31, 20)):
            p.setFont(f)
            p.setPen(theme.qcolor(key))
            r = QRectF(x, inner.top() + y, inner.right() - x, h)
            if key == "text_secondary" and self.fraction is None:       # a message: all of it
                p.drawText(QRectF(x, r.top() + 2, r.width(), inner.bottom() - r.top()), Qt.TextWordWrap, text)
            else:
                p.drawText(r, Qt.AlignLeft | Qt.AlignVCenter,
                           QFontMetrics(f).elidedText(text, Qt.ElideRight, int(r.width())))
        if self.fraction is None:
            return
        track = QRectF(inner.left(), inner.top() + 66, inner.width(), 8)
        p.setPen(Qt.NoPen)
        p.setBrush(theme.qcolor("text_primary", 26))
        p.drawRoundedRect(track, 4, 4)
        if self._bar.value > 0:
            done = QRectF(track.left(), track.top(), max(8.0, track.width() * self._bar.value), track.height())
            if self.live:
                halo = QRadialGradient(QPointF(done.right() - 4, done.center().y()), 26)
                halo.setColorAt(0, theme.qcolor("accent_2", 130))
                halo.setColorAt(1, theme.qcolor("accent_2", 0))
                p.setBrush(halo)
                p.drawEllipse(QPointF(done.right() - 4, done.center().y()), 26, 26)
            p.setBrush(sweep(track))
            p.drawRoundedRect(done, 4, 4)
        if not self.tiles:
            return
        gap, top = 8, track.bottom() + 14
        w = (inner.width() - gap * (len(self.tiles) - 1)) / len(self.tiles)
        label, value = self._font(8.5, QFont.Normal), self._font(14, QFont.DemiBold)
        for i, (name, text, state) in enumerate(self.tiles):
            r = QRectF(inner.left() + i * (w + gap), top, w, inner.bottom() - top)
            p.setPen(Qt.NoPen)
            p.setBrush(theme.qcolor("warning", 38) if state else theme.qcolor("text_primary", 13))
            p.drawRoundedRect(r, 11, 11)
            t = r.adjusted(11, 6, -8, -6)
            p.setFont(label)
            p.setPen(theme.qcolor("text_secondary"))
            p.drawText(t, Qt.AlignLeft | Qt.AlignTop, name)
            p.setFont(value)
            p.setPen(theme.qcolor(state or "text_primary"))
            p.drawText(t, Qt.AlignLeft | Qt.AlignBottom,
                       QFontMetrics(value).elidedText(text, Qt.ElideRight, int(t.width())))


class HeatWatch:
    """The card's heat and clock for the dashboard, read only while a run is going (core/gpu_sensors.py)."""

    def __init__(self):
        self._monitor, self._last = None, []

    def start(self) -> None:
        from PySide6.QtGui import QGuiApplication
        if self._monitor is None and QGuiApplication.platformName() != "offscreen":      # tests, screenshots
            from core.gpu_sensors import Monitor
            self._monitor = Monitor(every=3.0).start()

    def stop(self) -> None:
        if self._monitor is not None:
            self._monitor.stop()
        self._monitor, self._last = None, []

    def tiles(self) -> list[tuple[str, str, str]]:
        if self._monitor is None:
            return []
        self._last = (self._last + self._monitor.take())[-6:]
        return heat_tiles(self._last, self._monitor.best_clock)


def heat_tiles(readings, best_clock: int) -> list[tuple[str, str, str]]:
    from core.gpu_sensors import heat_problem
    if not readings:
        return []
    slow = "warning" if heat_problem(readings, best_clock) else ""
    now = readings[-1]
    return [("Heat", f"{now.temp} °C", slow), ("Too hot: clock" if slow else "GPU clock", f"{now.clock / 1000:.2f} GHz", slow)]


class EmptyState(QWidget):
    """What the grid says before a folder is open."""

    def __init__(self, browser):
        super().__init__(browser.view.viewport())
        self.browser = browser
        self.setObjectName("empty_state")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 226, 24, 24)
        lay.setSpacing(12)
        title = QLabel("Bring your pictures in")
        title.setObjectName("hero_title")
        title.setAlignment(Qt.AlignCenter)
        text = QLabel("Open a folder to look through it, caption it and train on it. Nothing in it changes until you save.")
        text.setAlignment(Qt.AlignCenter)
        text.setWordWrap(True)
        theme.set_role(text, "secondary")
        self.open = QPushButton("Open a folder")
        self.open.setProperty("btnSize", "large")
        theme.set_variant(self.open, "primary")
        icons.set(self.open, "open", "on_accent")
        self.open.setMinimumSize(210, 50)
        self.open.setToolTip("Choose a dataset folder (Ctrl+O). It opens in every tab.")
        self.open.clicked.connect(browser.select_folder)
        for w in (title, text):
            lay.addWidget(w)
        lay.addSpacing(8)
        lay.addWidget(self.open, 0, Qt.AlignHCenter)
        self.recent = QHBoxLayout()
        self.recent.setAlignment(Qt.AlignCenter)
        lay.addSpacing(6)
        lay.addLayout(self.recent)
        lay.addStretch(1)
        self.hide()

    def refresh(self, studio: bool) -> None:
        self.setVisible(studio and self.browser.ctx.session is None)
        if self.isHidden():
            return
        self.setGeometry(self.browser.view.viewport().rect())
        while self.recent.count():
            self.recent.takeAt(0).widget().deleteLater()
        for f in self.browser.ctx.recent_folders()[:3]:
            name = os.path.basename(str(f).rstrip("\\/")) or str(f)
            b = QPushButton((name if len(name) <= 24 else name[:23] + "…").replace("&", "&&"))
            b.setProperty("chip", True)
            icons.set(b, "recent")
            b.setToolTip(f"Open {f}")
            b.clicked.connect(lambda _=False, f=f: self.browser.open_recent(f))
            self.recent.addWidget(b)

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        c = QPointF(self.width() / 2, 166)
        glow = QRadialGradient(c, 150)
        glow.setColorAt(0, theme.qcolor("accent", 60))
        glow.setColorAt(1, theme.qcolor("accent", 0))
        p.setPen(Qt.NoPen)
        p.setBrush(glow)
        p.drawEllipse(c, 150, 150)
        for angle, alpha in ((-14, 90), (11, 150), (0, 255)):         # three pictures, fanned out
            p.save()
            p.translate(c)
            p.rotate(angle)
            p.translate(angle * 1.7, 0)
            card = QRectF(-38, -46, 76, 92)
            p.setBrush(sweep(card, alpha))
            p.drawRoundedRect(card, 13, 13)
            p.restore()
        icons.icon("gallery", theme.color("text_on_accent")).paint(p, QRectF(c.x() - 18, c.y() - 18, 36, 36).toRect())


def soft_corners(pm, radius: int = 14):
    """`pm` with rounded corners in the Studio layout, unchanged elsewhere."""
    if not theme.is_studio() or pm.isNull():
        return pm
    from PySide6.QtGui import QBrush, QPixmap
    out = QPixmap(pm.size())
    out.setDevicePixelRatio(pm.devicePixelRatio())
    out.fill(QColor(0, 0, 0, 0))
    p = QPainter(out)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(QBrush(pm))
    p.drawRoundedRect(QRectF(QPointF(0, 0), pm.deviceIndependentSize()), radius, radius)
    p.end()
    return out
