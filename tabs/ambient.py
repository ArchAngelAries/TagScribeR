"""The light behind the app (Studio layout): a soft, deep glow that takes its colours from the open pictures.

`Ambient` is the window's ground. It paints a few wide glows over the theme's darkest colour; the panels on top are
translucent, so the whole app is tinted by what you are looking at. The colours come from the thumbnails already in
memory, change softly when another picture is picked, and are held to a strength at which every text still reads.
Nothing moves while nothing changes, so it costs nothing during a training run.

`dark_title_bar` gives a window's own Windows title bar the colour of the theme.
"""
from __future__ import annotations

import colorsys
import os
import random

from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap, QRadialGradient
from PySide6.QtWidgets import QWidget

from tabs import theme
from tabs.motion import Spring

W, H = 96, 60                         # the light is this small and drawn large: it has no edges to lose
STRENGTH = {True: 0.42, False: 0.30}  # dark theme, light theme: the most a glow may cover the ground
# where the three glows sit (centre x, y and radius as parts of the window's width)
PLACES = ((0.04, -0.05, 0.62), (1.02, 0.10, 0.55), (0.62, 1.12, 0.60))


def picture_colors(img: QImage, count: int = 3) -> list[str]:
    """The colours a picture is remembered by: its vivid ones first, each from another part of the wheel."""
    if img.isNull():
        return []
    small = img.convertToFormat(QImage.Format_RGB32).scaled(24, 24, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
    bins: dict[int, list] = {}
    for y in range(24):
        for x in range(24):
            c = small.pixelColor(x, y)
            h, s, v, _a = c.getHsvF()
            weight = s * s * v
            if h < 0 or weight < 0.02:
                continue
            b = bins.setdefault(int(h * 12) % 12, [0.0, 0.0, 0.0, 0.0])
            for i, part in enumerate((1.0, c.redF(), c.greenF(), c.blueF())):
                b[i] += weight * part
    out: list[str] = []
    for _i, (w, r, g, b) in sorted(bins.items(), key=lambda kv: -kv[1][0])[:count]:
        h, s, v = colorsys.rgb_to_hsv(r / w, g / w, b / w)
        out.append(QColor.fromHsvF(h, min(1.0, max(0.55, s * 1.25)), max(0.72, v)).name())
    return out


def readable_alpha(color: str, t: theme.Tokens) -> float:
    """How strongly `color` may light the ground so that the quiet text on it (and on the glass over it) still reads."""
    a = STRENGTH[t.dark]
    while a > 0.02 and theme.contrast(t.text_secondary, theme.blend(color, t.bg_hover, a)) < 4.5:
        a -= 0.02
    return max(0.0, a)


def light(colors: list[str], t: theme.Tokens) -> QImage:
    img = QImage(W, H, QImage.Format_RGB32)
    img.fill(QColor(t.bg_app))
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    for color, (x, y, r) in zip(colors, PLACES):
        c = QColor(color)
        g = QRadialGradient(QPointF(x * W, y * H), r * W)
        a = readable_alpha(color, t)
        for stop, part in ((0.0, 1.0), (0.35, 0.62), (0.7, 0.18), (1.0, 0.0)):
            c.setAlphaF(a * part)
            g.setColorAt(stop, c)
        p.fillRect(img.rect(), g)
    p.end()
    return img


def _grain() -> QPixmap:
    """A trace of film grain: a wide dark gradient on an 8-bit screen would otherwise show its steps."""
    rng = random.Random(7)
    img = QImage(128, 128, QImage.Format_ARGB32_Premultiplied)
    for y in range(128):
        for x in range(128):
            a = rng.randrange(0, 5)
            img.setPixel(x, y, (a << 24) | ((a << 16 | a << 8 | a) if rng.random() < 0.5 else 0))
    return QPixmap.fromImage(img)


class Ambient(QWidget):
    """The window's central widget. Outside the Studio layout it is an ordinary, unpainted widget."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("ambient")
        self.colors: list[str] = []
        self._now: QImage | None = None
        self._from: QImage | None = None
        self._large: QPixmap | None = None
        self._noise: QPixmap | None = None
        self._fade = Spring(self, self._faded, value=1.0, response=0.9, tolerance=0.02)
        theme.notifier().changed.connect(self._retheme)

    def _retheme(self) -> None:
        self._now = self._from = self._large = None
        self.update()

    def set_colors(self, colors: list[str]) -> None:
        if colors == self.colors:
            return
        self.colors = list(colors)
        if not theme.is_studio() or self._now is None:
            self._retheme()
            return
        self._from, self._now = self._mixed(), light(self._chosen(), theme.tokens())
        self._fade.stop()
        self._fade.value = 0.0
        self._fade.to(1.0)

    def _chosen(self) -> list[str]:
        own = [theme.color("accent"), theme.color("accent_2"), theme.color("accent")]
        return (self.colors + own[len(self.colors):])[:3]

    def _mixed(self) -> QImage:
        if self._from is None or self._fade.value >= 1.0:
            return self._now
        out = self._from.copy()
        p = QPainter(out)
        p.setOpacity(max(0.0, min(1.0, self._fade.value)))
        p.drawImage(0, 0, self._now)
        p.end()
        return out

    def _faded(self, value: float) -> None:
        if value >= 1.0:
            self._from = None
        self._large = None
        self.update()

    def ground(self) -> QPixmap:
        """The light at the window's size."""
        if self._now is None:
            self._now = light(self._chosen(), theme.tokens())
        if self._large is None or self._large.size() != self.size():
            pm = QPixmap(self.size())
            p = QPainter(pm)
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            p.drawImage(QRectF(pm.rect()), self._mixed(), QRectF(1, 1, W - 2, H - 2))
            if self._noise is None:
                self._noise = _grain()
            p.drawTiledPixmap(pm.rect(), self._noise)
            p.end()
            self._large = pm
        return self._large

    def paintEvent(self, event):
        if theme.is_studio():
            r = event.rect()
            QPainter(self).drawPixmap(r, self.ground(), r)


class PictureLight(QObject):
    """Keeps an Ambient in the colours of the picked picture, or of the folder's first ones."""

    def __init__(self, ambient: Ambient, ctx, browsers):
        super().__init__(ambient)
        self.ambient, self.ctx, self.key = ambient, ctx, ""
        self._soon = QTimer(self, singleShot=True, interval=140)
        self._soon.timeout.connect(self.refresh)
        for b in browsers:
            b.current_changed.connect(self._picked)
        ctx.session_changed.connect(self._opened)
        ctx.loader.ready.connect(self._loaded)

    def _picked(self, key: str) -> None:
        self.key = key
        self._soon.start()

    def _opened(self) -> None:
        self.key = ""
        self._soon.start()

    def _loaded(self, key: str) -> None:
        if not self.ambient.colors or key == self.key:
            self._soon.start()

    def refresh(self) -> None:
        s = self.ctx.session
        if s is None or not theme.is_studio():
            self.ambient.set_colors([])
            return
        from PySide6.QtGui import QPixmapCache
        keys = [self.key] if self.key else [e.key for e in s.entries[:12]]
        colors: list[str] = []
        for key in keys:
            for tier in (384, 768):
                pm = QPixmapCache.find(self.ctx.loader._cache_key(key, tier))
                if pm is not None and not pm.isNull():
                    colors += picture_colors(pm.toImage(), 3 if self.key else 1)
                    break
            if len(colors) >= 3:
                break
        if colors:
            self.ambient.set_colors(colors[:3])


# -- the title bar -----------------------------------------------------------------------------------------------------
def dark_title_bar(window) -> bool:
    """Windows' own title bar in the theme's colour (Windows 11) or at least dark (Windows 10). Classic themes keep the
    system's."""
    if os.name != "nt" or theme.is_legacy():
        return False
    from PySide6.QtGui import QGuiApplication
    if QGuiApplication.platformName() != "windows":
        return False
    try:
        import ctypes
        t = theme.tokens()

        def put(attribute: int, value: int) -> int:
            v = ctypes.c_int(value)
            return ctypes.windll.dwmapi.DwmSetWindowAttribute(ctypes.c_void_p(int(window.winId())), attribute,
                                                              ctypes.byref(v), 4)

        def ref(hex_color: str) -> int:
            c = QColor(hex_color)
            return c.red() | c.green() << 8 | c.blue() << 16
        done = put(20, int(t.dark)) == 0         # DWMWA_USE_IMMERSIVE_DARK_MODE
        put(35, ref(t.bg_app))                   # DWMWA_CAPTION_COLOR (Windows 11; refused harmlessly before it)
        put(36, ref(t.text_primary))             # DWMWA_TEXT_COLOR
        return done
    except (AttributeError, OSError):
        return False


class TitleBars(QObject):
    """Every window and dialog the app opens gets the theme's title bar as it is shown."""

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Show and isinstance(obj, QWidget) and obj.isWindow() \
                and obj.windowType() in (Qt.Window, Qt.Dialog):
            dark_title_bar(obj)
        return False


def install_title_bars(app) -> TitleBars:
    f = TitleBars(app)
    app.installEventFilter(f)

    def again():
        for w in app.topLevelWidgets():
            if w.isVisible() and w.windowType() in (Qt.Window, Qt.Dialog):
                dark_title_bar(w)
    theme.notifier().changed.connect(again)
    return f
