"""Motion: springs for things that move in space, and nothing else.

* A spring is critically damped: it arrives without bouncing. A new target takes over from the current position and
  speed, so a movement can be changed at any moment and never restarts or jumps.
* Only movement is animated (the size of the picture grid, scrolling, a section opening, a page arriving). Text,
  numbers, colours, lists and the training values change at once.
* Calm: with motion off (Settings, or Windows' own "Animation effects" switch) everything arrives immediately.
"""
from __future__ import annotations

import math
import os
import time

from PySide6.QtCore import QObject, Qt, QTimer

KEY = "ui.motion"                # "auto" (follow the system) | "on" | "off"
CHOICES = (("Follow the system", "auto"), ("On", "on"), ("Off", "off"))
FRAME_MS = 8
MAX_DT = 0.034                   # after a stall the movement goes on from where it was instead of leaping


def advance(x: float, v: float, target: float, response: float, dt: float) -> tuple[float, float]:
    """Position and speed `dt` seconds later: the exact solution, so the result does not depend on the frame rate."""
    w = 2 * math.pi / max(1e-3, response)
    d = x - target
    c = v + w * d
    e = math.exp(-w * dt)
    return target + (d + c * dt) * e, (v - w * c * dt) * e


def _system_animates() -> bool:
    if os.name != "nt":
        return True
    try:
        import ctypes
        on = ctypes.c_int(1)
        ctypes.windll.user32.SystemParametersInfoW(0x1042, 0, ctypes.byref(on), 0)     # SPI_GETCLIENTAREAANIMATION
        return bool(on.value)
    except Exception:
        return True


def calm() -> bool:
    """True when nothing may move."""
    from core.config import settings
    choice = settings().get(KEY, "auto")
    if choice in ("on", "off"):
        return choice == "off"
    from PySide6.QtGui import QGuiApplication
    return QGuiApplication.platformName() == "offscreen" or not _system_animates()


class Spring(QObject):
    """One moving number. `on_value(value)` is called for each frame, `on_rest()` once it has arrived."""

    def __init__(self, parent: QObject, on_value, on_rest=None, value: float = 0.0, response: float = 0.22,
                 tolerance: float = 0.4):
        super().__init__(parent)
        self.on_value, self.on_rest = on_value, on_rest
        self.value = self.target = float(value)
        self.velocity = 0.0
        self.response, self.tolerance = response, tolerance
        self._last = 0.0
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.PreciseTimer)
        self._timer.setInterval(FRAME_MS)
        self._timer.timeout.connect(self._tick)

    @property
    def moving(self) -> bool:
        return self._timer.isActive()

    def to(self, target: float) -> None:
        self.target = float(target)
        if calm():
            self.jump(target)
        elif not self.moving and self.value != self.target:
            self._last = time.perf_counter()
            self._timer.start()

    def jump(self, value: float) -> None:
        """Be there now."""
        self._timer.stop()
        self.value = self.target = float(value)
        self.velocity = 0.0
        self.on_value(self.value)
        if self.on_rest:
            self.on_rest()

    def stop(self) -> None:
        """Stay where it is (someone else took over)."""
        self._timer.stop()
        self.velocity = 0.0
        self.target = self.value

    def _tick(self) -> None:
        now = time.perf_counter()
        dt, self._last = min(MAX_DT, now - self._last), now
        self.step(dt)

    def step(self, dt: float) -> None:
        self.value, self.velocity = advance(self.value, self.velocity, self.target, self.response, dt)
        if abs(self.value - self.target) < self.tolerance and abs(self.velocity) < 30 * self.tolerance:
            self.jump(self.target)
        else:
            self.on_value(self.value)


class WheelGlide(QObject):
    """Mouse-wheel scrolling of an item view that glides instead of stepping. A touchpad already sends smooth pixels and
    is left alone; dragging the scroll bar or using the keyboard takes over at once."""

    def __init__(self, view):
        super().__init__(view)
        self.view = view
        self._set = None
        self.spring = Spring(self, self._apply, response=0.20)

    def wheel(self, event) -> bool:
        """True when the event was used."""
        dy = event.angleDelta().y()
        if not dy or not event.pixelDelta().isNull() or event.modifiers() != Qt.NoModifier or calm():
            return False
        bar = self.view.verticalScrollBar()
        if not self.spring.moving or bar.value() != self._set:
            self.spring.stop()
            self.spring.value = self.spring.target = float(bar.value())
            self._set = bar.value()
        from PySide6.QtWidgets import QApplication
        step = bar.singleStep() * max(1, QApplication.wheelScrollLines())
        target = self.spring.target - dy / 120 * step
        self.spring.to(max(bar.minimum(), min(bar.maximum(), target)))
        return True

    def _apply(self, value: float) -> None:
        bar = self.view.verticalScrollBar()
        if self._set is not None and bar.value() != self._set:      # moved by someone else
            self.spring.stop()
            self._set = None
            return
        bar.setValue(round(value))
        self._set = bar.value()


class Reveal(QObject):
    """Opens and closes a panel by its height, and can turn around half-way."""
    UNLIMITED = 16777215
    TALLEST = 1400               # a longer panel opens at once: gliding past several screens helps nobody

    def __init__(self, body):
        super().__init__(body)
        self.body = body
        self.spring = Spring(self, self._apply, self._rest, response=0.24)

    def show(self, on: bool) -> None:
        b = self.body
        full = b.sizeHint().height()
        if calm() or not b.parentWidget() or not b.parentWidget().isVisible() or full > self.TALLEST:
            self.spring.stop()
            b.setMaximumHeight(self.UNLIMITED)
            b.setVisible(on)
            return
        if not self.spring.moving:
            self.spring.value = 0.0 if on else float(b.height())
        if on:
            b.setMaximumHeight(max(0, round(self.spring.value)))
            b.setVisible(True)
        self.spring.to(full if on else 0)

    def _apply(self, value: float) -> None:
        self.body.setMaximumHeight(max(0, round(value)))

    def _rest(self) -> None:
        if self.spring.target <= 0:
            self.body.setVisible(False)
        self.body.setMaximumHeight(self.UNLIMITED)
