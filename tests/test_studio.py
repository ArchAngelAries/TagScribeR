"""The Studio look: the picture wall, the light behind the app, the training dashboard and the opening screen."""
import random
from types import SimpleNamespace

import pytest

QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtGui import QColor, QImage  # noqa: E402

from core.gpu_sensors import Reading  # noqa: E402
from tabs import ambient, shell, studio, theme  # noqa: E402
from tabs.workspace import wall  # noqa: E402
from tests.conftest import make_image  # noqa: E402


@pytest.fixture(scope="module")
def app():
    a = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield a
    theme.set_studio(False)
    from tabs.settings import apply_theme
    apply_theme("dark_teal.xml")


@pytest.fixture
def window(app):
    import main
    from core.config import settings
    from tabs.settings import apply_theme
    settings().update({"ui.layout": "studio", "ui.theme": "tagscriber_dark", "ui.classic_theme": ""})
    theme.set_studio(True, restyle=False)
    apply_theme("tagscriber_dark")
    w = main.MainWindow()
    w.resize(1400, 900)
    w.show()
    yield w
    shell.set_layout("classic")
    w.close()


def test_every_full_row_of_the_wall_fills_the_width():
    rng = random.Random(1)
    for width in (320, 900, 1711):
        shapes = [rng.choice((0.2, 0.56, 0.75, 1.0, 1.5, 1.78, 5.0)) for _ in range(200)]
        out = wall.rows(shapes, width, 200)
        assert len(out) == len(shapes)
        x, full = 0, 0
        for i, (w, h) in enumerate(out):
            assert 0 < w <= width and 8 <= h <= 200 * wall.STRETCH
            x += w
            assert x <= width
            if x == width:
                x, full = 0, full + 1
            elif i + 1 < len(out) and out[i + 1][1] != h:
                raise AssertionError("a row in the middle does not fill the width")
        assert full > 5


def test_the_wall_takes_one_picture_none_and_unknown_shapes():
    assert wall.rows([], 500, 200) == []
    assert wall.rows([1.0], 500, 200) == [(200 + wall.PAD, 200)]
    assert len(wall.rows([0, None, 1.0], 500, 200)) == 3


@pytest.mark.parametrize("t", [theme.DARK, theme.LIGHT], ids=lambda t: t.name)
def test_text_reads_whatever_colour_the_picture_has(app, t):
    for hue in range(0, 360, 15):
        color = QColor.fromHsv(hue, 255, 255).name()
        a = ambient.readable_alpha(color, t)
        for ground in (t.bg_app, t.bg_surface, t.bg_hover):
            lit = theme.blend(color, ground, a)
            assert theme.contrast(t.text_secondary, lit) >= 4.5 and theme.contrast(t.text_primary, lit) >= 7


def test_the_light_takes_the_colours_of_the_picture(app):
    img = QImage(60, 60, QImage.Format_RGB32)
    img.fill(QColor("#c02020"))
    for y in range(20):
        for x in range(60):
            img.setPixelColor(x, y, QColor("#2040d0"))
    first, second = ambient.picture_colors(img)[:2]
    assert QColor(first).hue() in (*range(0, 12), *range(348, 360)) and 215 < QColor(second).hue() < 245
    img.fill(QColor("#808080"))
    assert ambient.picture_colors(img) == [] == ambient.picture_colors(QImage())


def test_heat_turns_orange_only_when_it_slows_the_card():
    fine = [Reading(2100, 84)] * 4
    assert studio.heat_tiles(fine, 2110) == [("Heat", "84 °C", ""), ("GPU clock", "2.10 GHz", "")]
    assert studio.heat_tiles([Reading(1400, 110)] * 4, 2110)[0][2] == "warning"
    assert studio.heat_tiles([], 0) == []


def test_the_wall_and_the_opening_screen_follow_the_layout(window, tmp_path):
    from tabs.workspace.context import workspace
    b = window.tab_gallery.browser
    workspace().session_changed.emit()
    empty = workspace().session is None
    assert b.delegate.wall is not None and b._empty.isHidden() is not empty
    for i, size in enumerate(((400, 200), (200, 400), (300, 300))):
        make_image(tmp_path / f"p{i}.png", size=size)
    workspace().open_folder(str(tmp_path), False, window)
    b.shown_keys()
    assert b._empty.isHidden()
    for e in workspace().session.entries:
        e.width, e.height = {"p0": (400, 200), "p1": (200, 400), "p2": (300, 300)}[e.name.rsplit(".", 1)[0]]
    b._on_dimensions([])
    QtWidgets.QApplication.processEvents()
    wide, tall = (b.view.visualRect(b._proxy.index(i, 0)) for i in (0, 1))
    assert wide.width() > 2 * tall.width() and wide.height() == tall.height()
    b.view.grab()
    shell.set_layout("classic")
    assert b.delegate.wall is None and b.view.gridSize().width() == b.delegate.card_width


def test_the_dashboard_tells_the_run_and_the_log_moves(window):
    t = window.tab_train
    assert t.run_tabs.tabText(t.run_tabs.indexOf(t.log_panel)) == "Log" and not t.hero.isHidden()
    t.run, t.stage_index = SimpleNamespace(stages=[("Training", [])], run_dir=None, output_name="x"), 0
    t.state = "running"
    t._last_step = {"step": 150, "total_steps": 600, "epoch": 3, "total_epochs": 10, "eta_text": "21:27",
                    "speed_text": "3.02 s/it", "average_loss_text": "0.12"}
    t._update_hero()
    assert (t.hero.title, t.hero.note, t.hero.fraction) == ("About 21 min left", "Step 150 of 600", 0.25)
    assert ("Speed", "3.02 s/it", "") in t.hero.tiles
    window.sidebar.setCurrentRow(5)
    t.hero.grab()
    t.state, t.run = "idle", None
    t._update_hero()
    assert t.hero.title == "Ready to train" and not t.hero.tiles
    shell.set_layout("classic")
    assert t.run_tabs.indexOf(t.log_panel) < 0 and t.run_split.indexOf(t.log_panel) >= 0 and t.hero.isHidden()
