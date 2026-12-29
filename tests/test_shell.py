"""The Studio and Classic layouts of the main window (tabs/shell.py): same pages, switched at any time."""
import pytest

QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from tabs import shell, theme  # noqa: E402
from tabs.train import plain_time  # noqa: E402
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
    settings().update({"ui.layout": "classic", "ui.theme": "dark_teal.xml", "ui.classic_theme": ""})
    theme.set_studio(False)
    w = main.MainWindow()
    w.show()
    yield w
    shell.set_layout("classic")
    w.close()


def _choose(window, layout):
    c = window.tab_settings.combo_layout
    c.setCurrentIndex(c.findData(layout))


def test_switching_layouts_keeps_the_page_and_brings_the_theme_back(window):
    from core.config import settings
    assert not window.sidebar.studio and not window.top_bar.isVisible() and window.sidebar_container.width() == 200
    window.sidebar.setCurrentRow(3)
    _choose(window, "studio")
    assert window.sidebar.studio and window.top_bar.isVisible() and window.sidebar_container.width() == shell.RAIL
    assert window.stack.currentIndex() == 3 and window.top_bar.title.text() == "Datasets"
    assert settings().get("ui.theme") == "tagscriber_dark" and theme.is_studio()
    assert not window.tab_datasets.browser.btn_open.isVisible()
    _choose(window, "classic")
    assert settings().get("ui.theme") == "dark_teal.xml" and not theme.is_studio()
    assert window.stack.currentIndex() == 3 and window.sidebar_container.width() == 200
    assert window.tab_datasets.browser.btn_open.isVisible() and window.btn_help.text() == "Help / Manual"


def test_the_top_bar_counts_and_filters(window, tmp_path):
    from tabs.workspace.context import workspace
    d = tmp_path / "set"
    for i in range(3):
        make_image(d / f"p{i}.png")
    (d / "p0.txt").write_text("a tag", encoding="utf-8")
    _choose(window, "studio")
    workspace().open_folder(str(d), False, window)
    window.top_bar.refresh()
    assert window.top_bar.folder.text() == "set" and window.top_bar.pictures.text() == "3 pictures"
    assert window.top_bar.missing.text() == "2 without caption" and not window.top_bar.unsaved.isVisible()
    window.sidebar.setCurrentRow(6)                      # Settings has no grid: the chip goes to the Gallery
    window.top_bar.missing.click()
    assert window.stack.currentIndex() == 0 and len(window.tab_gallery.browser.shown_keys()) == 2
    window.top_bar.pictures.click()
    assert len(window.tab_gallery.browser.shown_keys()) == 3


def test_every_page_says_what_it_is_for():
    import main
    assert len(shell.PURPOSE) == len(main.SIDEBAR_TABS)


@pytest.mark.parametrize("t", [theme.DARK, theme.LIGHT], ids=lambda t: t.name)
def test_studio_text_reads_on_its_surfaces(t):
    qss = theme.studio_qss(t)
    assert qss.count("{") == qss.count("}") and "None" not in qss
    ground = theme.blend(t.accent, t.bg_app, 0.10)
    quiet = theme.blend(t.text_primary, t.bg_raised, 0.05)
    track = t.color("bar_track")
    for fg, bg in ((t.text_primary, ground), (t.text_secondary, ground), (t.text_secondary, t.accent_subtle),
                   (t.text_primary, quiet), (t.text_primary, t.accent_subtle),
                   (t.text_primary, theme.blend(t.accent, track, 0.32)),
                   (t.text_primary, theme.blend(t.warning, track, 0.32))):
        assert theme.contrast(fg, bg) >= 4.5, (fg, bg)


def test_the_run_in_plain_words():
    assert [plain_time(s) for s in ("1:21:27", "21:27", "00:40", "59:45", "?", "")] == [
        "1 h 21 min", "21 min", "1 min", "1 h 0 min", "", ""]


def test_cards_are_measured_in_the_font_they_are_drawn_with(window):
    b = window.tab_gallery.browser
    _choose(window, "studio")
    _choose(window, "classic")
    QtWidgets.QApplication.processEvents()
    fm = b.delegate._metrics()[0]
    assert b.delegate._font.family() == b.view.font().family()
    assert b.view.gridSize().height() == b.delegate.card_width + b.delegate.text_height()
    assert b.delegate.text_height() >= 3 * fm.lineSpacing()
