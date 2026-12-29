"""DatasetBrowser: toolbar + virtualized grid + status line over the shared workspace.

Embedded by Gallery and Auto Caption (and later other tools). Each browser has
its own selection, filter, sort and zoom; data, undo and saving are shared via
the WorkspaceContext.
"""
from __future__ import annotations

import os

from PySide6.QtCore import QEvent, QItemSelectionModel, QModelIndex, QPersistentModelIndex, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QCursor, QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit,
                               QListView, QMenu, QPushButton, QSlider, QToolButton, QVBoxLayout, QWidget)

from core.query import compile_query
from tabs import theme
from tabs.common import ClickToDeselect, SelectAllToggle, confirm
from tabs.workspace.context import WorkspaceContext
from tabs.workspace.delegate import CardDelegate
from tabs.workspace.model import ENTRY_ROLE, KEY_ROLE, SORT_MODES, FilterProxy

MIN_CARD, MAX_CARD, DEFAULT_CARD, ZOOM_STEP = 100, 720, 220, 40

QUERY_HELP = (
    "Filter examples:\n"
    "  smile                  caption or file name contains 'smile'\n"
    "  tag:\"long hair\"        has that exact tag      -tag:blurry   lacks it\n"
    "  tag:*hair              wildcard tag\n"
    "  missing:caption        no caption       is:unsaved   edited, not saved\n"
    "  res:<768               shorter side under 768 px   (also w: h: mp:)\n"
    "  ar:>1.5                wide images (width/height)\n"
    "  tags:>40  len:<20      tag count / caption length\n"
    "  name:img_*  ext:png    file name / type\n"
    "  flag:blurry            Health scan results (duplicate, similar, blurry, lowres, crop, any)\n"
    "Combine terms with spaces; prefix any term with - to negate it."
)

_clipboard: dict[str, str | None] = {"caption": None}


class DatasetBrowser(QWidget):
    selection_changed = Signal(list)     # selected keys (grid order)
    current_changed = Signal(str)        # key of the focused image
    menu_about_to_show = Signal(QMenu, list)  # lets the host tab add context actions

    def __init__(self, ctx: WorkspaceContext, size_key: str = "ui.thumbnail_size", parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.size_key = size_key

        self._proxy = FilterProxy(self)
        self._proxy.deferred = True          # not shown yet: rows are worked out when the browser is shown or read
        self._proxy.setSourceModel(ctx.model)
        self._status_pending = False
        self._sel_timer = QTimer(self, singleShot=True, interval=0)    # one selection signal per burst
        self._sel_timer.timeout.connect(self._flush_selection)
        self.delegate = CardDelegate(ctx.loader, self, job_state=ctx.job_state)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)

        bar = QHBoxLayout()
        self.btn_open = QPushButton("📂 Open Folder")
        self.btn_open.setToolTip("Open a dataset folder (Ctrl+O). It opens in every tab.")
        theme.set_variant(self.btn_open, "secondary", legacy="open")
        self.btn_open.clicked.connect(self.select_folder)
        self.btn_recent = QToolButton()
        from tabs import icons
        icons.set(self.btn_recent, "recent")
        if not icons.available():
            self.btn_recent.setText("▾")
        self.btn_recent.setToolTip("Recent folders")
        self.btn_recent.setPopupMode(QToolButton.InstantPopup)
        self.btn_recent.setMenu(QMenu(self.btn_recent))
        self.btn_recent.menu().aboutToShow.connect(self._fill_recent_menu)
        self.chk_recursive = QCheckBox("Subfolders")
        self.chk_recursive.setToolTip("Also load images from subfolders (applies when a folder is opened)")
        self.chk_recursive.setChecked(ctx.cfg.get("ui.recursive_scan", False))
        self.inp_filter = QLineEdit()
        self.inp_filter.setProperty("no_expand", True)
        self.inp_filter.setPlaceholderText("Filter…  e.g.  tag:1girl -tag:blurry missing:caption res:<768   (Ctrl+F)")
        self.inp_filter.setToolTip(QUERY_HELP)
        self.inp_filter.setClearButtonEnabled(True)
        self._filter_timer = QTimer(self, singleShot=True, interval=250)
        self._filter_timer.timeout.connect(self.apply_filter)
        self.inp_filter.textChanged.connect(lambda _: self._filter_timer.start())
        self.combo_sort = QComboBox()
        self.combo_sort.addItems(list(SORT_MODES))
        self.combo_sort.setToolTip("Sort order")
        self.combo_sort.currentTextChanged.connect(self._apply_sort)
        self.btn_desc = QToolButton(text="↓", checkable=True)
        self.btn_desc.setToolTip("Reverse sort order")
        self.btn_desc.toggled.connect(lambda _: self._apply_sort(self.combo_sort.currentText()))
        self.btn_open.setProperty("studio_hides", True)      # the Studio layout has one folder button for all pages
        self.btn_recent.setProperty("studio_hides", True)
        for w in (self.btn_open, self.btn_recent, self.chk_recursive):
            bar.addWidget(w)
        bar.addWidget(self.inp_filter, 1)
        self.btn_filters = QToolButton(text="★")
        self.btn_filters.setToolTip("Saved filters — built-in shortcuts plus filters you save for this folder")
        self.btn_filters.setPopupMode(QToolButton.InstantPopup)
        self.btn_filters.setMenu(QMenu(self.btn_filters))
        self.btn_filters.menu().aboutToShow.connect(self._fill_filter_menu)
        bar.addWidget(self.btn_filters)
        from tabs.help import help_button
        bar.addWidget(help_button("filter", self, "Filter syntax and examples"))
        bar.addWidget(self.combo_sort)
        bar.addWidget(self.btn_desc)
        lay.addLayout(bar)

        bar2 = QHBoxLayout()
        self.btn_undo = QPushButton("↶ Undo")
        self.btn_undo.setEnabled(ctx.undo_stack.canUndo())
        self.btn_undo.clicked.connect(ctx.undo)
        self.btn_redo = QPushButton("↷ Redo")
        self.btn_redo.setEnabled(ctx.undo_stack.canRedo())
        self.btn_redo.clicked.connect(ctx.redo)
        ctx.undo_stack.canUndoChanged.connect(self.btn_undo.setEnabled)
        ctx.undo_stack.canRedoChanged.connect(self.btn_redo.setEnabled)
        ctx.undo_stack.undoTextChanged.connect(self._undo_text)   # methods, not lambdas: Qt drops them with
        ctx.undo_stack.redoTextChanged.connect(self._redo_text)   # the panel; the undo stack outlives it
        self.btn_save = QPushButton("💾 Save")
        theme.set_variant(self.btn_save, "primary", legacy="save")
        self.btn_save.setToolTip("Save changed captions to disk (Ctrl+S). Previous versions are backed up.")
        self.btn_save.clicked.connect(self.save)
        self.btn_collection = QPushButton("📦 Copy to Collection")
        self.btn_collection.setToolTip("Copy the selected images and captions into a Dataset Collection")
        self.btn_collection.clicked.connect(lambda: ctx.copy_to_collection(self, self.selected_keys()))
        for w in (self.btn_undo, self.btn_redo, self.btn_save, self.btn_collection):
            bar2.addWidget(w)
        self.extra_toolbar = QHBoxLayout()  # host tabs add their own quick actions here
        bar2.addLayout(self.extra_toolbar)
        bar2.addStretch()
        self.chk_captions = QCheckBox("Captions")
        self.chk_captions.setChecked(True)
        self.chk_captions.setToolTip("Show caption text on cards")
        self.chk_captions.toggled.connect(self._toggle_captions)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(MIN_CARD, MAX_CARD)
        self.slider.setValue(max(MIN_CARD, min(MAX_CARD, ctx.cfg.get(size_key, DEFAULT_CARD))))
        self.slider.setFixedWidth(150)
        self.slider.setToolTip("Thumbnail size — also Ctrl + mouse wheel over the grid, Ctrl+= / Ctrl+- / Ctrl+0")
        self.slider.valueChanged.connect(self._zoom_to)
        bar2.addWidget(self.chk_captions)
        self.lbl_size = QLabel("Size")
        bar2.addWidget(self.lbl_size)
        bar2.addWidget(self.slider)
        lay.addLayout(bar2)

        self.view = QListView()
        self.view.setModel(self._proxy)
        self.view.setItemDelegate(self.delegate)
        self.delegate.view = self.view
        self.view.setViewMode(QListView.IconMode)
        self.view.setResizeMode(QListView.Adjust)
        self.view.setMovement(QListView.Static)
        self.view.setUniformItemSizes(True)
        self.view.setSelectionMode(QListView.ExtendedSelection)
        self.view.setLayoutMode(QListView.SinglePass)      # about 2 ms for 10,000 cards, and zooming needs all of them
        self.view.setMouseTracking(True)
        self.view.setSpacing(0)
        self.view.setVerticalScrollMode(QListView.ScrollPerPixel)
        self.view.verticalScrollBar().setSingleStep(40)
        self.view.setContextMenuPolicy(Qt.CustomContextMenu)
        self.view.customContextMenuRequested.connect(self._context_menu)
        self.view.selectionModel().selectionChanged.connect(self._on_selection)
        self.view.selectionModel().currentChanged.connect(
            lambda cur, _prev: cur.isValid() and self.current_changed.emit(cur.data(KEY_ROLE)))
        self.view.setObjectName("imageGrid")
        theme.legacy_style(self.view, "grid")
        self.view.viewport().installEventFilter(self)
        self.view.installEventFilter(self)
        self._deselect = ClickToDeselect(self.view)        # click a selected image again to deselect it
        self._select_toggle = SelectAllToggle(self.view)   # Ctrl+A again deselects all; Ctrl+Shift+A deselects all
        lay.addWidget(self.view, 1)
        self.lbl_status = QLabel("Open a folder to start.")
        theme.set_role(self.lbl_status, "secondary", legacy="grid_status")
        lay.addWidget(self.lbl_status)

        from tabs.motion import Spring, WheelGlide
        self._zoom = Spring(self, self._zoom_step, self._zoom_done, value=self.slider.value(), response=0.20)
        self._zoom_anchor = None
        self._glide = WheelGlide(self.view)
        self._size_save_timer = QTimer(self, singleShot=True, interval=600)
        self._size_save_timer.timeout.connect(lambda: ctx.cfg.set(self.size_key, self.slider.value()))
        self._empty = None                      # the Studio layout's opening screen
        self._come = Spring(self, self._hover_step, response=0.22, tolerance=0.02)
        self._set_card_size(self.slider.value())
        for sig in (self._proxy.layoutChanged, self._proxy.modelReset, self._proxy.rowsInserted, self._proxy.rowsRemoved):
            sig.connect(self._wall_changed)

        ctx.session_changed.connect(self._on_session_changed)
        ctx.dirty_changed.connect(self.update_status)
        ctx.dimensions_loaded.connect(self._on_dimensions)
        self._setup_hotkeys()
        if ctx.session is not None:
            self._on_session_changed()

    # ------------------------------------------------------------------ hidden / shown
    @property
    def proxy(self) -> FilterProxy:
        """The filtered, sorted rows. Reading them brings a browser that was hidden while the data changed up to date."""
        self.ensure_fresh()
        return self._proxy

    @property
    def is_stale(self) -> bool:
        return self._proxy.stale

    def ensure_fresh(self) -> None:
        """Sort and filter now if the data (or the sort / filter) changed while this browser was hidden."""
        if self._proxy.stale:
            self._show_filter_errors(self._proxy.configure(
                self.combo_sort.currentText(), self.btn_desc.isChecked(), self.inp_filter.text()))
            self.update_status()

    def _undo_text(self, text: str) -> None:
        self.btn_undo.setToolTip(f"Undo {text} (Ctrl+Z)")

    def _redo_text(self, text: str) -> None:
        self.btn_redo.setToolTip(f"Redo {text} (Ctrl+Y)")

    def showEvent(self, event):
        super().showEvent(event)
        self._proxy.deferred = False
        self.ensure_fresh()
        if self._status_pending:
            self.update_status()

    def hideEvent(self, event):
        super().hideEvent(event)
        self._proxy.deferred = True

    # ------------------------------------------------------------------ hotkeys
    def _setup_hotkeys(self):
        def sc(seq, fn, widget=None, ctx=Qt.WidgetWithChildrenShortcut):
            s = QShortcut(QKeySequence(seq), widget or self)
            s.setContext(ctx)
            s.activated.connect(fn)

        sc("Ctrl+S", self.save)
        sc("Ctrl+Z", self.ctx.undo)
        sc("Ctrl+Y", self.ctx.redo)
        sc("Ctrl+Shift+Z", self.ctx.redo)
        sc("Ctrl+F", lambda: (self.inp_filter.setFocus(), self.inp_filter.selectAll()))
        sc("Ctrl+O", self.select_folder)
        sc("Ctrl+=", lambda: self.zoom(1))
        sc("Ctrl++", lambda: self.zoom(1))
        sc("Ctrl+-", lambda: self.zoom(-1))
        sc("Ctrl+0", lambda: self.slider.setValue(DEFAULT_CARD))
        sc("Ctrl+Shift+C", self.copy_caption)
        sc("Ctrl+Shift+V", self.paste_caption)
        sc("Del", lambda: self.run_operation("Clear captions", lambda t: ""), self.view, Qt.WidgetShortcut)
        sc("Shift+Del", lambda: self.ctx.trash(self, self.selected_keys()), self.view, Qt.WidgetShortcut)

    # ------------------------------------------------------------------ folder
    def select_folder(self):
        if not self.ctx.confirm_discard(self):
            return
        folder = QFileDialog.getExistingDirectory(self, "Select Image Folder", self.ctx.cfg.get("ui.last_folder"))
        if folder:
            self.ctx.open_folder(folder, self.chk_recursive.isChecked(), self)

    def open_recent(self, folder: str) -> None:
        if self.ctx.confirm_discard(self):
            self.ctx.open_folder(folder, self.chk_recursive.isChecked(), self)

    def _fill_recent_menu(self):
        menu = self.btn_recent.menu()
        menu.clear()
        recent = self.ctx.recent_folders()
        if not recent:
            menu.addAction("(no recent folders)").setEnabled(False)
        for f in recent:
            menu.addAction(f, lambda f=f: self.ctx.confirm_discard(self)
                           and self.ctx.open_folder(f, self.chk_recursive.isChecked(), self))

    def _on_session_changed(self):
        self.chk_recursive.setChecked(self.ctx.cfg.get("ui.recursive_scan", False))
        self._sel_timer.stop()
        self._proxy.stale = True             # the model was reset: the rows of the new folder are not worked out yet
        if not self._proxy.deferred:         # a hidden browser waits until it is shown or read
            self.ensure_fresh()
        else:
            self._status_pending = True
        if self._empty is not None:
            self._empty.refresh(self.delegate.wall is not None)
        self.selection_changed.emit([])

    # ------------------------------------------------------------------ the picture wall (Studio layout)
    def set_studio(self, on: bool) -> None:
        """Studio shows every picture in its own shape; Classic keeps the grid of equal squares."""
        if on == (self.delegate.wall is not None):
            return
        from tabs.workspace.wall import Wall
        self.delegate.wall = Wall(self.view, ENTRY_ROLE) if on else None
        self.view.setUniformItemSizes(not on)
        self.view.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn if on else Qt.ScrollBarAsNeeded)   # a steady width
        self.lbl_size.setVisible(not on)
        if on and self._empty is None:
            from tabs.studio import EmptyState
            self._empty = EmptyState(self)
        if self._empty is not None:
            self._empty.refresh(on)
        self._set_card_size(self.delegate.card_width)

    def _wall_changed(self, *_):
        if self.delegate.wall is not None:
            self.delegate.wall.stale = True

    def _hover_to(self, pos) -> None:
        index = self.view.indexAt(pos) if pos is not None else QModelIndex()
        old = self.delegate.hover[0]
        if (old is None and not index.isValid()) or (old is not None and old == index):
            return
        if old is not None and old.isValid():
            self.view.update(QModelIndex(old))
        self._come.stop()
        self._come.value = 0.0
        self.delegate.hover = (QPersistentModelIndex(index) if index.isValid() else None, 0.0)
        if index.isValid():
            self._come.to(1.0)

    def _hover_step(self, value: float) -> None:
        index = self.delegate.hover[0]
        if index is not None and index.isValid():
            self.delegate.hover = (index, value)
            self.view.update(QModelIndex(index))

    def _on_dimensions(self, _keys):
        if self.delegate.wall is not None:
            self.delegate.wall.stale = True
            self.view.scheduleDelayedItemsLayout()
        if self._proxy.query.needs_info or "flag:" in self._proxy.query_text or self.combo_sort.currentText() in (
                "Width", "Height", "Megapixels", "Aspect ratio"):
            self._proxy.invalidate()
            if self._proxy.deferred:
                self._proxy.stale = True
            else:
                self.update_status()

    # ------------------------------------------------------------------ view
    def _set_card_size(self, w: int):
        self.delegate.set_card_width(w)
        if self.delegate.wall is not None:
            self.delegate.wall.height = max(60, round(w * 0.86))
            self.view.setGridSize(QSize())
        else:
            self.view.setGridSize(QSize(w, w + self.delegate.text_height()))
        self.view.doItemsLayout()
        self._size_save_timer.start()

    def _fit_text(self):
        """The caption's lines are as tall as the theme's font: size the cards again when that changed."""
        w = self.delegate.card_width
        if self.delegate.wall is not None or self.view.gridSize().height() != w + self.delegate.text_height():
            self._set_card_size(w)

    def _zoom_to(self, w: int):
        """Glide to a card size, keeping the picture under the pointer (or in the middle) where it is."""
        many = self.delegate.wall is not None and self._proxy.rowCount() > 1500      # rows of shapes: one step
        if not self.view.isVisible() or many:
            self._zoom.stop()
            self._zoom.value = self._zoom.target = float(w)
            self._set_card_size(w)
            return
        if self._zoom_anchor is None:
            vp = self.view.viewport()
            pos = vp.mapFromGlobal(QCursor.pos())
            if not vp.rect().contains(pos):
                pos = vp.rect().center()
            index = self.view.indexAt(pos)
            if index.isValid():
                r = self.view.visualRect(index)
                self._zoom_anchor = (QPersistentModelIndex(index), (pos.y() - r.top()) / max(1, r.height()), pos.y())
        self.delegate.gliding = True
        self._zoom.to(w)

    def _zoom_step(self, value: float):
        w = max(MIN_CARD, min(MAX_CARD, round(value)))
        if w == self.delegate.card_width:
            return
        self._set_card_size(w)
        if self._zoom_anchor and self._zoom_anchor[0].isValid():
            index, part, y = self._zoom_anchor
            r = self.view.visualRect(QModelIndex(index))
            bar = self.view.verticalScrollBar()
            bar.setValue(bar.value() + round(r.top() + part * r.height() - y))

    def _zoom_done(self):
        self._zoom_anchor = None
        self.delegate.settle()
        self.view.viewport().update()

    def zoom(self, direction: int):
        self.slider.setValue(self.slider.value() + direction * ZOOM_STEP)

    def eventFilter(self, obj, event):
        if obj is self.view and event.type() in (QEvent.FontChange, QEvent.StyleChange):
            QTimer.singleShot(0, self, self._fit_text)         # once the new font is in force
        if obj is self.view.viewport() and event.type() == QEvent.Resize and self._empty is not None:
            self._empty.setGeometry(obj.rect())
        if obj is self.view.viewport() and self.delegate.wall is not None and event.type() in (
                QEvent.MouseMove, QEvent.Leave):
            self._hover_to(event.position().toPoint() if event.type() == QEvent.MouseMove else None)
        if obj is self.view.viewport() and event.type() == QEvent.Wheel and event.modifiers() & Qt.ControlModifier:
            self.zoom(1 if event.angleDelta().y() > 0 else -1)
            return True
        if obj is self.view.viewport() and event.type() == QEvent.Wheel and self._glide.wheel(event):
            return True
        return super().eventFilter(obj, event)

    def _toggle_captions(self, on: bool):
        self.delegate.show_captions = on
        self._set_card_size(self.slider.value())

    def _apply_sort(self, name: str):
        if self._proxy.deferred:
            self._proxy.set_sort_mode(name, self.btn_desc.isChecked(), apply=False)
            self._proxy.stale = True
        else:
            self._proxy.set_sort_mode(name, self.btn_desc.isChecked())

    def set_filter(self, text: str):
        self.inp_filter.setText(text)
        self.apply_filter()

    def _fill_filter_menu(self):
        from core.projects import BUILTIN_FILTERS
        menu = self.btn_filters.menu()
        menu.clear()
        for name, q in BUILTIN_FILTERS.items():
            menu.addAction(name, lambda q=q: self.set_filter(q))
        project = self.ctx.project
        saved = project.filters() if project else {}
        if saved:
            menu.addSeparator()
            for name, q in saved.items():
                menu.addAction(f"★ {name}", lambda q=q: self.set_filter(q)).setToolTip(q)
        menu.addSeparator()
        a = menu.addAction("Save current filter for this folder…", self._save_filter)
        a.setEnabled(bool(project and self.inp_filter.text().strip()))
        if saved:
            sub = menu.addMenu("Delete saved filter")
            for name in saved:
                sub.addAction(name, lambda n=name: project.delete_filter(n))

    def _save_filter(self):
        from PySide6.QtWidgets import QInputDialog
        q = self.inp_filter.text().strip()
        if not q or not self.ctx.project:
            return
        name, ok = QInputDialog.getText(self, "Save filter", f"Name for “{q}”:")
        if ok and name.strip():
            self.ctx.project.save_filter(name, q)
            self.flash(f"Saved filter '{name.strip()}' for this folder.")

    def apply_filter(self, *_):
        deferred = self._proxy.deferred
        errors = self._proxy.set_query(self.inp_filter.text(), apply=not deferred)
        if deferred:
            self._proxy.stale = True
        self._show_filter_errors(errors)
        self.update_status()

    def _show_filter_errors(self, errors: list[str]) -> None:
        self.inp_filter.setStyleSheet(f"QLineEdit {{ border: 1px solid {theme.color('card_missing')}; }}" if errors else "")
        self.inp_filter.setToolTip(("\n".join(errors) + "\n\n" if errors else "") + QUERY_HELP)

    # ------------------------------------------------------------------ selection
    def selected_keys(self) -> list[str]:
        self.ensure_fresh()
        rows = sorted(self.view.selectionModel().selectedIndexes(), key=lambda i: i.row())
        return [i.data(KEY_ROLE) for i in rows]

    def shown_keys(self) -> list[str]:
        self.ensure_fresh()
        return [self._proxy.index(r, 0).data(KEY_ROLE) for r in range(self._proxy.rowCount())]

    def keys_for_scope(self, scope: str) -> list[str]:
        if not self.ctx.session:
            return []
        if scope == "all":
            return [e.key for e in self.ctx.session.entries]
        return self.shown_keys() if scope == "shown" else self.selected_keys()

    def _on_selection(self, *_):
        self._sel_timer.start()             # a burst of selection changes (select_matching, a drag) makes one signal

    def _flush_selection(self):
        self.selection_changed.emit(self.selected_keys())
        self.update_status()

    def select_all(self):
        self.ensure_fresh()
        self.view.selectAll()

    def deselect_all(self):
        self.view.clearSelection()

    def toggle_select_all(self):
        """What Ctrl+A does in the grid: select every shown image, or deselect them all when all are selected."""
        self.ensure_fresh()
        self._select_toggle.toggle()

    def select_matching(self, query: str):
        self.ensure_fresh()
        q = compile_query(query)
        sel = self.view.selectionModel()
        sel.clearSelection()
        for r in range(self._proxy.rowCount()):
            idx = self._proxy.index(r, 0)
            if q.predicate(idx.data(ENTRY_ROLE)):
                sel.select(idx, QItemSelectionModel.Select)

    def select_keys(self, keys) -> int:
        """Select exactly these images (those currently shown); returns how many were selected."""
        self.ensure_fresh()
        wanted = set(keys)
        sel = self.view.selectionModel()
        sel.clearSelection()
        first = None
        for r in range(self._proxy.rowCount()):
            idx = self._proxy.index(r, 0)
            if idx.data(KEY_ROLE) in wanted:
                sel.select(idx, QItemSelectionModel.Select)
                first = first or idx
        if first is not None:
            self.view.scrollTo(first)
        return len(self.selected_keys())

    def navigate(self, step: int):
        self.ensure_fresh()
        n = self._proxy.rowCount()
        if not n:
            return
        cur = self.view.currentIndex()
        row = (cur.row() + step) % n if cur.isValid() else 0
        idx = self._proxy.index(row, 0)
        self.view.setCurrentIndex(idx)
        self.view.selectionModel().select(idx, QItemSelectionModel.ClearAndSelect)
        self.view.scrollTo(idx)

    # ------------------------------------------------------------------ operations
    def run_operation(self, description: str, fn, scope: str = "selected") -> int:
        keys = self.keys_for_scope(scope)
        if not keys:
            self.flash("Nothing to apply to — " + ("select some images first." if scope == "selected"
                                                    else "no images are shown."))
            return 0
        changes = self.ctx.apply_transform(keys, fn, description)
        if description.startswith("Clear") and changes and not confirm(
                self, "Clear captions", f"Clear {len(changes)} caption(s)? (You can undo this.)", destructive=True):
            return 0
        n = self.ctx.push(changes, f"{description} ({len(changes)})")
        self.flash(f"{description}: {n} caption(s) changed — unsaved." if n else f"{description}: nothing changed.")
        return n

    def save(self) -> bool:
        ok = self.ctx.save(self)
        if ok:
            n = getattr(self.ctx, "last_save_count", 0)
            self.flash(f"Saved {n} caption(s)." if n else "No unsaved changes.")
        return ok

    def copy_caption(self):
        keys = self.selected_keys()
        if keys and self.ctx.session:
            _clipboard["caption"] = self.ctx.session.get(keys[0]).text
            QApplication.clipboard().setText(_clipboard["caption"])
            self.flash("Caption copied. Select images and press Ctrl+Shift+V to paste it onto them.")

    def paste_caption(self):
        text = _clipboard["caption"] if _clipboard["caption"] is not None else QApplication.clipboard().text()
        if text is not None:
            self.run_operation("Paste caption", lambda _t: text)

    # ------------------------------------------------------------------ context menu
    def _context_menu(self, pos):
        idx = self.view.indexAt(pos)
        keys = self.selected_keys()
        menu = QMenu(self)
        if idx.isValid():
            key = idx.data(KEY_ROLE)
            menu.addAction("Open image", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(key)))
            menu.addAction("Show in folder", lambda: _reveal(key))
            menu.addSeparator()
        self.menu_about_to_show.emit(menu, keys)
        if keys:
            menu.addAction("Copy caption\tCtrl+Shift+C", self.copy_caption)
            paste = menu.addAction(f"Paste caption to {len(keys)} image(s)\tCtrl+Shift+V", self.paste_caption)
            paste.setEnabled(_clipboard["caption"] is not None or bool(QApplication.clipboard().text()))
            menu.addAction("Clear caption(s)\tDel", lambda: self.run_operation("Clear captions", lambda t: ""))
            menu.addSeparator()
            menu.addAction("Copy to collection…", lambda: self.ctx.copy_to_collection(self, keys))
            menu.addAction(f"Move {len(keys)} to Recycle Bin…\tShift+Del", lambda: self.ctx.trash(self, keys))
            menu.addSeparator()
        menu.addAction("Select all\tCtrl+A", self.select_all)
        menu.addAction("Deselect all\tCtrl+Shift+A", self.deselect_all).setEnabled(bool(keys))
        menu.addAction("Select images missing captions", lambda: self.select_matching("missing:caption"))
        menu.addAction("Select unsaved", lambda: self.select_matching("is:unsaved"))
        menu.exec(self.view.viewport().mapToGlobal(pos))
        menu.deleteLater()

    # ------------------------------------------------------------------ status
    def update_status(self):
        s = self.ctx.session
        if not s:
            self.lbl_status.setText("Open a folder to start.")
            self.btn_save.setText("Save")
            return
        if self._proxy.deferred:             # hidden: nobody sees the line; it is written when the browser is shown
            self._status_pending = True
            return
        self._status_pending = False
        self.ensure_fresh()                  # (writes the line itself when it had to catch up)
        st = self.ctx.model.counts()         # running totals, not a pass over the folder
        shown = self._proxy.rowCount()
        selected = sum(r.height() * r.width() for r in self.view.selectionModel().selection())
        parts = [f"{shown} of {st['images']} shown" if shown != st["images"] else f"{st['images']} images",
                 f"{selected} selected", f"{st['missing']} missing captions"]
        if st["unsaved"]:
            parts.append(f"● {st['unsaved']} unsaved")
        self.lbl_status.setText("   ·   ".join(parts) + f"      {self.ctx.folder}")
        self.btn_save.setText(f"Save ({st['unsaved']})" if st["unsaved"] else "Save")

    def flash(self, msg: str):
        self.lbl_status.setText(msg)
        QTimer.singleShot(4000, self.update_status)


def _reveal(path: str):
    if os.name == "nt":
        import subprocess
        subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])
    else:
        QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(path)))
