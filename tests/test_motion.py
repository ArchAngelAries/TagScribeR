"""tabs/motion.py: springs that never bounce, can be redirected, and stand still when motion is off."""
import pytest

QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6.QtCore import QObject, QPoint, Qt  # noqa: E402

from tabs import motion  # noqa: E402

app_object = QObject()          # owns the springs of these tests


@pytest.fixture
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def moving(app):
    from core.config import settings
    settings().set(motion.KEY, "on")
    yield app
    settings().set(motion.KEY, "auto")


def test_a_spring_arrives_without_passing_its_target():
    x, v, seen = 0.0, 0.0, []
    for _ in range(80):
        x, v = motion.advance(x, v, 100.0, 0.22, 0.008)
        seen.append(x)
    assert seen == sorted(seen) and max(seen) <= 100.0 and seen[-1] > 99.9


def test_the_frame_rate_does_not_change_the_movement():
    one = motion.advance(0.0, 0.0, 100.0, 0.22, 0.064)
    x = (0.0, 0.0)
    for _ in range(8):
        x = motion.advance(*x, 100.0, 0.22, 0.008)
    assert x == pytest.approx(one)


def test_a_new_target_keeps_position_and_speed(moving):
    seen = []
    s = motion.Spring(app_object, seen.append, response=0.3)
    s.to(100)
    for _ in range(6):
        s.step(0.008)
    x, v = s.value, s.velocity
    s.to(-50)
    assert (s.value, s.velocity) == (x, v) and v > 0
    s.step(0.001)
    assert abs(s.value - x) < 1.0                        # turns around, does not jump
    for _ in range(400):
        s.step(0.008)
        if not s.moving:
            break
    assert s.value == -50 and not s.moving


def test_calm_arrives_at_once(app):
    from core.config import settings
    settings().set(motion.KEY, "off")
    seen, rest = [], []
    s = motion.Spring(app_object, seen.append, lambda: rest.append(1))
    s.to(40)
    assert seen == [40.0] and rest == [1] and not s.moving
    settings().set(motion.KEY, "auto")
    assert motion.calm()                                 # the offscreen test platform never animates by itself


def test_a_panel_closes_and_reopens_half_way(moving):
    from tabs.common import CollapsibleSection
    sec = CollapsibleSection("Part")
    label = QtWidgets.QLabel("text")
    label.setMinimumHeight(200)
    sec.body_layout.addWidget(label)
    sec.show()
    sec.toggle.setChecked(True)
    r = sec._reveal
    assert sec.body.isVisible() and sec.body.maximumHeight() < 200
    for _ in range(5):
        r.spring.step(0.008)
    half = r.spring.value
    sec.toggle.setChecked(False)
    assert r.spring.value == half
    for _ in range(400):
        r.spring.step(0.008)
        if not r.spring.moving:
            break
    assert not sec.body.isVisible() and sec.body.maximumHeight() == r.UNLIMITED


class _Wheel:
    def __init__(self, notches, pixels=QPoint()):
        self.n, self.p = notches, pixels

    def angleDelta(self):
        return QPoint(0, 120 * self.n)

    def pixelDelta(self):
        return self.p

    def modifiers(self):
        return Qt.NoModifier


def test_the_wheel_glides_and_lets_go(moving):
    view = QtWidgets.QListWidget()
    view.addItems([str(i) for i in range(500)])
    view.setVerticalScrollMode(view.ScrollMode.ScrollPerPixel)
    view.show()
    moving.processEvents()
    g, bar = motion.WheelGlide(view), view.verticalScrollBar()
    assert g.wheel(_Wheel(-1)) and g.wheel(_Wheel(-1))
    step = bar.singleStep() * QtWidgets.QApplication.wheelScrollLines()
    assert g.spring.target == 2 * step                   # notches add up while it moves
    g.spring.step(0.02)
    bar.setValue(bar.maximum())                          # the user drags the bar
    g.spring.step(0.02)
    assert bar.value() == bar.maximum() and not g.spring.moving
    assert not g.wheel(_Wheel(-1, QPoint(0, -7)))        # a touchpad is smooth already
