"""Auto Caption tab: caption images with local VLMs or OpenAI-compatible APIs.

All inference runs through ``inference`` (providers + ModelManager +
BatchWorker); this module is only UI. Loaded models are reused across runs.
"""
from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QMenu, QToolButton, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QInputDialog, QLabel, QLineEdit,
                               QMessageBox, QProgressBar, QPlainTextEdit, QPushButton, QScrollArea, QSpinBox, QSplitter,
                               QTabWidget, QTextEdit, QVBoxLayout, QWidget)

from core import paths
from core.config import settings
from core.secrets import ApiProfile, ApiProfileStore, clean_key, key_problem, remember_secret
from inference import models as model_catalog
from inference.base import CaptionRequest, GenerationParams, ProviderSpec
from inference.manager import manager
from inference.openai_api import key_exposure_warning, url_host
from core.presets import PresetError, caption_presets
from inference.prompts import DEFAULT_PRESET
from inference.worker import (SAVE_APPEND, SAVE_NONE, SAVE_OVERWRITE, SAVE_PREPEND, SAVE_SKIP_EXISTING,
                              BatchJob, combine, start_job)
from tabs import icons, theme
from tabs.common import CollapsibleSection, confirm, hint_label, run_in_background, show_job_summary
from tabs.workspace.browser import DatasetBrowser
from tabs.workspace.context import JOB_FAILED, JOB_QUEUED, JOB_WORKING, workspace

log = logging.getLogger(__name__)

SAVE_MODES = [
    ("Overwrite existing captions", SAVE_OVERWRITE),
    ("Skip images that already have a caption", SAVE_SKIP_EXISTING),
    ("Append to existing captions", SAVE_APPEND),
    ("Prepend to existing captions", SAVE_PREPEND),
]


class CaptionTab(QWidget):
    def __init__(self):
        super().__init__()
        self.cfg = settings()
        self.ctx = workspace()
        self.selected_paths: list[str] = []
        self.worker = None
        self.profiles = ApiProfileStore()
        self._local_entries: list[tuple[str, str, float, str]] = []  # (label, model id/path, GB, notes)

        layout = QHBoxLayout(self)
        splitter = QSplitter(Qt.Horizontal)

        # ---------------- LEFT: shared dataset browser ----------------
        self.browser = DatasetBrowser(self.ctx, size_key="ui.caption_thumbnail_size")
        self.browser.selection_changed.connect(self.on_selection)
        self.ctx.session_changed.connect(lambda: self._on_session_changed_review())
        self.ctx.session_changed.connect(lambda: self._load_project_settings())
        self.btn_select_uncaptioned = QPushButton("Select Uncaptioned")
        self.btn_select_uncaptioned.setToolTip("Select every image that has no caption yet")
        self.btn_select_uncaptioned.clicked.connect(self.select_uncaptioned)
        self.browser.extra_toolbar.addWidget(self.btn_select_uncaptioned)
        left = self.browser

        # ---------------- RIGHT: controls ----------------
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right = QWidget()
        right.setMinimumWidth(360)
        right_scroll.setMinimumWidth(392)  # content + scrollbar: never clip controls
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        right.setMaximumWidth(460)
        rl = QVBoxLayout(right)
        right_scroll.setWidget(right)

        # 1. Model source
        self.tab_source = QTabWidget()
        self.tab_source.addTab(self._build_local_tab(), "Local model")
        self.tab_source.addTab(self._build_api_tab(), "API / Server")
        from tabs.help import HelpDialog, help_button
        corner = help_button("models", self.tab_source, "Which model should I use? / How do I connect a server?")
        corner.clicked.disconnect()
        corner.clicked.connect(lambda: HelpDialog.open_topic(self.window(),
                                                             ("models", "api")[self.tab_source.currentIndex()]))
        self.tab_source.setCornerWidget(corner, Qt.TopRightCorner)
        rl.addWidget(self.tab_source)

        # 2. Instructions
        grp_prompt = QGroupBox("Instructions")
        lp = QVBoxLayout(grp_prompt)
        row_help = QHBoxLayout()
        row_help.addWidget(hint_label("Tell the model what to write. Presets are tuned for common dataset styles."), 1)
        row_help.addWidget(help_button("caption", grp_prompt, "How Auto Caption works"))
        lp.addLayout(row_help)
        self.presets = caption_presets()
        preset_row = QHBoxLayout()
        self.combo_template = QComboBox()
        self.combo_template.setToolTip("Caption preset. Built-in presets are listed first; ★ marks your own.\n"
                                       "Edit the text below freely, then 💾 to save it as your own preset.")
        self.btn_preset_save = QToolButton(text="💾")
        self.btn_preset_save.setToolTip("Save the current instructions as a preset (yours are kept until you delete them)")
        self.btn_preset_save.clicked.connect(self.save_preset)
        self.btn_preset_menu = QToolButton()
        icons.set(self.btn_preset_menu, "more")
        if not icons.available():
            self.btn_preset_menu.setText("...")
        self.btn_preset_menu.setToolTip("Rename, delete, revert, import or export presets")
        self.btn_preset_menu.setPopupMode(QToolButton.InstantPopup)
        self.btn_preset_menu.setMenu(QMenu(self.btn_preset_menu))
        self.btn_preset_menu.menu().aboutToShow.connect(self._fill_preset_menu)
        preset_row.addWidget(self.combo_template, 1)
        preset_row.addWidget(self.btn_preset_save)
        preset_row.addWidget(self.btn_preset_menu)
        lp.addLayout(preset_row)
        self.lbl_preset_state = hint_label("")
        lp.addWidget(self.lbl_preset_state)
        self.prompt_input = QTextEdit()
        self.prompt_input.setFixedHeight(90)
        self.prompt_input.setPlaceholderText("What should the model write about each image?")
        lp.addWidget(self.prompt_input)
        self.chk_tag_output = QCheckBox("Output is a tag list")
        self.chk_tag_output.setToolTip("Tick for presets that produce comma-separated tags: appending/prepending then "
                                       "merges tags without duplicates instead of adding a sentence.")
        lp.addWidget(self.chk_tag_output)
        self.sec_system = CollapsibleSection("System prompt (optional)")
        self.system_input = QTextEdit()
        self.system_input.setFixedHeight(60)
        self.system_input.setPlaceholderText("e.g. You are an expert dataset captioner. Never refuse.")
        self.system_input.textChanged.connect(self._update_preset_state)
        self.sec_system.body_layout.addWidget(self.system_input)
        lp.addWidget(self.sec_system)
        self.sec_subject = CollapsibleSection("Subject & tag hints")
        fs = QFormLayout()
        self.inp_subject = QLineEdit()
        self.inp_subject.setPlaceholderText("e.g. ohwx woman, or a character name")
        self.inp_subject.setToolTip("The model calls the subject this instead of 'a woman' / 'a person'. "
                                    "Use your LoRA trigger word.")
        self.chk_subject_first = QCheckBox("Start every caption with it")
        self.chk_subject_first.setToolTip("Guaranteed: if the model forgets, TagScribeR adds it at the start.")
        self.chk_tag_hints = QCheckBox("Use each image's current tags as hints")
        self.chk_tag_hints.setToolTip("Tag → caption recipe: run Auto Tag in the Gallery first; those tags then guide "
                                      "the model toward accurate details. Pick 'Append' to keep the tags too.")
        fs.addRow("Subject:", self.inp_subject)
        fs.addRow(self.chk_subject_first)
        fs.addRow(self.chk_tag_hints)
        self.sec_subject.body_layout.addLayout(fs)
        self.sec_subject.body_layout.addWidget(hint_label(
            "Recipe: Gallery → Batch → Auto Tag the images, then caption here with tag hints on."))
        lp.addWidget(self.sec_subject)
        rl.addWidget(grp_prompt)

        # 3. Generation
        grp_gen = QGroupBox("Generation")
        lg = QFormLayout(grp_gen)
        self.spin_tokens = QSpinBox()
        self.spin_tokens.setRange(16, 32768)
        self.spin_tokens.setToolTip("Upper limit on caption length (in tokens). Raise it for very detailed captions "
                                    "or for reasoning models.")
        self.spin_temp = QDoubleSpinBox()
        self.spin_temp.setRange(0.0, 2.0)
        self.spin_temp.setSingleStep(0.1)
        self.spin_temp.setToolTip("0 = deterministic. Higher = more varied wording.")
        self.combo_save = QComboBox()
        for label, mode in SAVE_MODES:
            self.combo_save.addItem(label, mode)
        lg.addRow("Max tokens:", self.spin_tokens)
        lg.addRow("Temperature:", self.spin_temp)
        lg.addRow("If captioned:", self.combo_save)
        self.chk_review = QCheckBox("Review before applying")
        self.chk_review.setToolTip("Collect AI captions in a review queue instead of saving them: compare each with the "
                                   "current caption, edit, then accept or reject. Nothing is written until you accept "
                                   "and Save.")
        lg.addRow(self.chk_review)
        self.combo_save.setToolTip("What to do with images that already have a caption")
        self.sec_adv_gen = CollapsibleSection("Advanced sampling")
        fa = QFormLayout()
        self.spin_top_p = QDoubleSpinBox()
        self.spin_top_p.setRange(0.05, 1.0)
        self.spin_top_p.setSingleStep(0.05)
        self.spin_top_k = QSpinBox()
        self.spin_top_k.setRange(0, 500)
        self.spin_top_k.setToolTip("0 = model default")
        self.spin_rep = QDoubleSpinBox()
        self.spin_rep.setRange(1.0, 2.0)
        self.spin_rep.setSingleStep(0.05)
        self.spin_max_side = QSpinBox()
        self.spin_max_side.setRange(256, 4096)
        self.spin_max_side.setSingleStep(128)
        self.spin_max_side.setSuffix(" px")
        self.spin_max_side.setToolTip("Images are downscaled to this longest side before inference. "
                                      "Lower = faster and less VRAM; higher = more fine detail.")
        self.btn_model_defaults = QPushButton("Use model's recommended settings")
        self.btn_model_defaults.clicked.connect(self.apply_model_defaults)
        fa.addRow("Top P:", self.spin_top_p)
        fa.addRow("Top K:", self.spin_top_k)
        fa.addRow("Repetition penalty:", self.spin_rep)
        fa.addRow("Max image size:", self.spin_max_side)
        from inference.image_budget import BUDGET_CHOICES
        self.combo_detail = QComboBox()
        for label, pixels in BUDGET_CHOICES:
            self.combo_detail.addItem(label, pixels)
        self.combo_detail.setToolTip(
            "Shrinks each picture to at most this many pixels before it is captioned, on top of Max image size. "
            "Models that turn every patch of the picture into tokens (the Qwen family) answer faster with fewer "
            "pixels; small text and fine detail are the first things lost. Models that read every picture at one "
            "fixed size lose nothing. Full size changes nothing.")
        fa.addRow("Picture detail:", self.combo_detail)
        fa.addRow(self.btn_model_defaults)
        self.sec_adv_gen.body_layout.addLayout(fa)
        lg.addRow(self.sec_adv_gen)
        rl.addWidget(grp_gen)

        # 4. Run
        self.btn_run = QPushButton()
        self.btn_run.setFixedHeight(48)
        self.btn_run.setProperty("btnSize", "large")     # not "size": that is QWidget's own property
        self.btn_run.clicked.connect(self.toggle_process_state)
        rl.addWidget(self.btn_run)
        self.btn_review = QPushButton("📝 Review proposals")
        theme.set_variant(self.btn_review, "primary", legacy="teal")
        self.btn_review.setToolTip("Compare AI captions with the current ones and accept or reject them")
        self.btn_review.clicked.connect(self.open_review)
        self.btn_review.setVisible(False)
        rl.addWidget(self.btn_review)
        self.pending: dict[str, str] = {}   # key -> generated caption awaiting review
        self.review_dialog = None
        self.progress_bar = QProgressBar()
        self.progress_bar.setAlignment(Qt.AlignCenter)
        self.progress_bar.setFormat("%v / %m")
        rl.addWidget(self.progress_bar)
        # live numbers of a running job (speed, time left, requests in flight) and Pause beside them
        speed_row = QHBoxLayout()
        self.lbl_speed = QLabel("")
        self.lbl_speed.setTextFormat(Qt.PlainText)
        self.lbl_speed.setToolTip("While a job runs: pictures done, pictures per minute over the latest results, the "
                                  "time left, and how many requests are sent at a time.")
        theme.set_role(self.lbl_speed, "secondary", legacy="status")
        self.btn_pause = QPushButton("Pause")
        self.btn_pause.setEnabled(False)
        self.btn_pause.setToolTip("Pause: nothing new is started; captions being written finish and are saved. "
                                  "Resume continues where it stopped (Ctrl+P).")
        self.btn_pause.clicked.connect(self.toggle_pause)
        speed_row.addWidget(self.lbl_speed, 1)
        speed_row.addWidget(self.btn_pause)
        rl.addLayout(speed_row)
        self.lbl_status = QLabel("Ready")
        self.lbl_status.setWordWrap(True)
        theme.set_role(self.lbl_status, "secondary", legacy="status")
        rl.addWidget(self.lbl_status)

        self.sec_log = CollapsibleSection("Log")
        # plain text only: server and model text is untrusted and must never be read as HTML (no remote images / links)
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumBlockCount(4000)
        self.log_box.setFixedHeight(150)
        self.sec_log.body_layout.addWidget(self.log_box)
        rl.addWidget(self.sec_log)
        rl.addStretch()

        splitter.addWidget(left)
        splitter.addWidget(right_scroll)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter)

        self._restore_settings()
        self.combo_template.currentIndexChanged.connect(self.apply_template)
        self.presets.subscribe(lambda: self._fill_presets(self.combo_template.currentData()))
        self.prompt_input.textChanged.connect(self._on_prompt_edited)
        self.refresh_models()
        self.reload_profiles()
        self._update_run_button()
        self.setup_hotkeys()

        self.idle_timer = QTimer(self)
        self.idle_timer.timeout.connect(self._check_idle_unload)
        self.idle_timer.start(60_000)

    # ------------------------------------------------------------------ UI build
    def _build_local_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        row = QHBoxLayout()
        self.combo_model = QComboBox()
        self.combo_model.setMinimumWidth(200)
        self.combo_model.currentIndexChanged.connect(self._on_model_changed)
        self.btn_refresh = QPushButton("🔄")
        self.btn_refresh.setFixedWidth(32)
        self.btn_refresh.setToolTip("Rescan model folders")
        self.btn_refresh.clicked.connect(self.refresh_models)
        self.btn_browse_path = QPushButton("📂")
        self.btn_browse_path.setFixedWidth(32)
        self.btn_browse_path.setToolTip("Use a model folder from anywhere on disk")
        self.btn_browse_path.clicked.connect(self.browse_model_path)
        row.addWidget(self.combo_model, 1)
        row.addWidget(self.btn_refresh)
        row.addWidget(self.btn_browse_path)
        lay.addLayout(row)
        self.lbl_model_info = hint_label("")
        lay.addWidget(self.lbl_model_info)
        btns = QHBoxLayout()
        self.btn_download = QPushButton("⬇️ Download")
        self.btn_download.clicked.connect(self.start_download)
        self.btn_unload = QPushButton("🧹 Free VRAM")
        self.btn_unload.setToolTip("Unload the model from GPU memory (it reloads on the next run)")
        self.btn_unload.clicked.connect(self.force_cleanup)
        btns.addWidget(self.btn_download)
        btns.addWidget(self.btn_unload)
        lay.addLayout(btns)
        self.lbl_loaded = hint_label("No model loaded")
        lay.addWidget(self.lbl_loaded)

        self.sec_adv_model = CollapsibleSection("Model options")
        f = QFormLayout()
        self.combo_device = QComboBox()
        self.combo_device.addItem("Auto (best GPU)", "auto")
        self.combo_dtype = QComboBox()
        for label, val in (("Auto", "auto"), ("bfloat16", "bfloat16"), ("float16", "float16"), ("float32", "float32")):
            self.combo_dtype.addItem(label, val)
        self.combo_quant = QComboBox()
        for label, val in (("None", "none"), ("8-bit (bitsandbytes)", "8bit"), ("4-bit (bitsandbytes)", "4bit")):
            self.combo_quant.addItem(label, val)
        self.spin_batch = QSpinBox()
        self.spin_batch.setRange(1, 32)
        self.spin_batch.setToolTip("Images processed together on the GPU. 2–8 is usually faster; "
                                   "reduce if you run out of memory (TagScribeR retries one-by-one automatically).")
        self.chk_thinking = QCheckBox("Allow reasoning ('thinking') mode")
        self.chk_thinking.setToolTip("Qwen3.5+ models can reason before answering. Slower and rarely better for captions.")
        self.chk_trust = QCheckBox("Allow this model to run its own code")
        self.chk_trust.setToolTip("Only for the model selected above, and only needed for the few models that ship "
                                  "their own Python files because Transformers has no built-in version of them. "
                                  "It runs that code on your computer. Remembered per model (and revision).")
        self.chk_trust.toggled.connect(self._on_trust_toggled)
        self.lbl_trust = hint_label("")
        f.addRow("Device:", self.combo_device)
        f.addRow("Precision:", self.combo_dtype)
        f.addRow("Quantization:", self.combo_quant)
        f.addRow("Batch size:", self.spin_batch)
        f.addRow(self.chk_thinking)
        f.addRow(self.chk_trust)
        f.addRow(self.lbl_trust)
        self.sec_adv_model.body_layout.addLayout(f)
        lay.addWidget(self.sec_adv_model)
        lay.addStretch()
        run_in_background(self._list_devices, self._fill_devices)
        return w

    def _build_api_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        row = QHBoxLayout()
        self.combo_presets = QComboBox()
        self.combo_presets.currentIndexChanged.connect(self.apply_api_preset)
        self.btn_save_preset = QPushButton("💾")
        self.btn_save_preset.setFixedWidth(32)
        self.btn_save_preset.setToolTip("Save as profile (the key goes to Windows Credential Manager)")
        self.btn_save_preset.clicked.connect(self.save_api_preset)
        self.btn_del_preset = QPushButton("🗑️")
        self.btn_del_preset.setFixedWidth(32)
        self.btn_del_preset.setToolTip("Delete profile")
        self.btn_del_preset.clicked.connect(self.delete_api_preset)
        row.addWidget(self.combo_presets, 1)
        row.addWidget(self.btn_save_preset)
        row.addWidget(self.btn_del_preset)
        lay.addLayout(row)
        form = QFormLayout()
        self.inp_api_url = QLineEdit("http://127.0.0.1:1234/v1")
        self.inp_api_key = QLineEdit()
        self.inp_api_key.setProperty("no_expand", True)          # a key is never shown large
        self.inp_api_key.setEchoMode(QLineEdit.Password)
        self.inp_api_key.setPlaceholderText("not needed for local servers")
        self._key_host = ""      # host the key in the field was entered for
        self.inp_api_url.textEdited.connect(self._on_api_url_edited)
        self.inp_api_key.textEdited.connect(self._on_api_key_edited)
        self.lbl_api_warn = hint_label("")
        theme.set_role(self.lbl_api_warn, "warning", legacy="warn")
        model_row = QHBoxLayout()
        self.inp_api_model = QComboBox()
        self.inp_api_model.setEditable(True)
        self.inp_api_model.setToolTip("Model name/ID on the server")
        self.btn_fetch_models = QPushButton("List")
        self.btn_fetch_models.setToolTip("Ask the server which models it offers (also tests the connection)")
        self.btn_fetch_models.clicked.connect(self.fetch_api_models)
        model_row.addWidget(self.inp_api_model, 1)
        model_row.addWidget(self.btn_fetch_models)
        self.spin_concurrency = QSpinBox()
        self.spin_concurrency.setRange(1, 16)
        self.spin_concurrency.setToolTip("How many requests are sent at the same time. More only helps when the "
                                         "server works on several at once. With the box below ticked this is the "
                                         "number TagScribeR starts with.")
        self.chk_auto_parallel = QCheckBox("Find the best number of parallel requests")
        self.chk_auto_parallel.setToolTip(
            "TagScribeR starts with the number above, then tries one more and keeps it only if captions really come "
            "faster. A server that handles one request at a time ends at 1; a server with parallel slots (LM "
            "Studio's Max Concurrent Predictions, llama.cpp's -np) ends at its slot count. It backs off by itself "
            "when the server reports overload.")
        self.spin_max_parallel = QSpinBox()
        self.spin_max_parallel.setRange(1, 32)
        self.spin_max_parallel.setToolTip("The automatic setting never sends more requests at a time than this.")
        self.chk_auto_parallel.toggled.connect(self.spin_max_parallel.setEnabled)
        self.chk_loop_guard = QCheckBox("Stop a reply that repeats itself")
        self.chk_loop_guard.setToolTip(
            "Reads the reply while it is written and stops it when the model starts repeating the same phrase. The "
            "caption is kept up to the first repeat, and the summary says how many were cut. Saves the time a "
            "runaway reply would take up to the token limit. Off: replies are read whole, as before.")
        form.addRow("URL:", self.inp_api_url)
        form.addRow("Key:", self.inp_api_key)
        form.addRow("Model:", model_row)
        form.addRow("Parallel requests:", self.spin_concurrency)
        form.addRow(self.chk_auto_parallel)
        form.addRow("At most:", self.spin_max_parallel)
        form.addRow(self.chk_loop_guard)
        lay.addLayout(form)
        lay.addWidget(self.lbl_api_warn)
        lay.addWidget(hint_label("Works with LM Studio, Ollama, llama.cpp server, KoboldCpp, vLLM and cloud "
                                 "APIs. Use this for GGUF models (e.g. JoyCaption GGUF in LM Studio)."))
        lay.addStretch()
        return w

    # ------------------------------------------------------------------ settings
    def _restore_settings(self):
        c = self.cfg
        preset = c.get("caption.prompt_template")
        if self.presets.get(preset) is None:
            preset = "My custom prompt" if self.presets.get("My custom prompt") else DEFAULT_PRESET
        self._fill_presets(preset)
        data = self.presets.get(preset) or {}
        working = c.get("caption.working_prompt")
        self.prompt_input.setPlainText(working or data.get("prompt", ""))
        self.system_input.setPlainText(c.get("caption.system_prompt"))
        self.chk_tag_output.setChecked(c.get("caption.tag_output", data.get("output") == "tags"))
        self.inp_subject.setText(c.get("caption.subject", ""))
        self.chk_subject_first.setChecked(c.get("caption.subject_first", False))
        self.chk_tag_hints.setChecked(c.get("caption.tag_hints", False))
        self.chk_review.setChecked(c.get("caption.review", False))
        if self.inp_subject.text() or self.chk_tag_hints.isChecked():
            self.sec_subject.toggle.setChecked(True)
        self.spin_tokens.setValue(c.get("caption.max_tokens"))
        self.spin_temp.setValue(c.get("caption.temperature"))
        self.spin_top_p.setValue(c.get("caption.top_p"))
        self.spin_top_k.setValue(c.get("caption.top_k", 0))
        self.spin_rep.setValue(c.get("caption.repetition_penalty", 1.05))
        self.spin_max_side.setValue(c.get("caption.max_image_side"))
        self.spin_batch.setValue(c.get("local.batch_size", 1))
        self.spin_concurrency.setValue(c.get("api.concurrency", 1))
        self.chk_auto_parallel.setChecked(bool(c.get("api.auto_parallel", True)))
        self.spin_max_parallel.setValue(int(c.get("api.max_parallel", 8) or 8))
        self.spin_max_parallel.setEnabled(self.chk_auto_parallel.isChecked())
        self.chk_loop_guard.setChecked(bool(c.get("api.loop_guard", False)))
        i = self.combo_detail.findData(int(c.get("caption.max_image_pixels", 0) or 0))
        self.combo_detail.setCurrentIndex(i if i >= 0 else 0)
        self.chk_thinking.setChecked(c.get("local.thinking", False))
        i = self.combo_save.findData(c.get("caption.save_mode", SAVE_OVERWRITE))
        self.combo_save.setCurrentIndex(max(0, i))
        for combo, key in ((self.combo_dtype, "local.dtype"), (self.combo_quant, "local.quantization")):
            j = combo.findData(c.get(key))
            combo.setCurrentIndex(max(0, j))
        self.tab_source.setCurrentIndex(1 if c.get("caption.source", "local") == "api" else 0)

    def _save_settings(self):
        self.cfg.update({
            "caption.prompt_template": self.combo_template.currentData() or DEFAULT_PRESET,
            "caption.working_prompt": self.prompt_input.toPlainText(),
            "caption.tag_output": self.chk_tag_output.isChecked(),
            "caption.subject": self.inp_subject.text().strip(),
            "caption.subject_first": self.chk_subject_first.isChecked(),
            "caption.tag_hints": self.chk_tag_hints.isChecked(),
            "caption.review": self.chk_review.isChecked(),
            "caption.system_prompt": self.system_input.toPlainText(),
            "caption.max_tokens": self.spin_tokens.value(),
            "caption.temperature": self.spin_temp.value(),
            "caption.top_p": self.spin_top_p.value(),
            "caption.top_k": self.spin_top_k.value(),
            "caption.repetition_penalty": self.spin_rep.value(),
            "caption.max_image_side": self.spin_max_side.value(),
            "caption.save_mode": self.combo_save.currentData(),
            "caption.source": "api" if self.tab_source.currentIndex() == 1 else "local",
            "caption.last_model": self.combo_model.currentData() or "",
            "local.batch_size": self.spin_batch.value(),
            "local.dtype": self.combo_dtype.currentData(),
            "local.quantization": self.combo_quant.currentData(),
            "local.device": self.combo_device.currentData() or "auto",
            "local.thinking": self.chk_thinking.isChecked(),
            "api.concurrency": self.spin_concurrency.value(),
            "api.auto_parallel": self.chk_auto_parallel.isChecked(),
            "api.max_parallel": self.spin_max_parallel.value(),
            "api.loop_guard": self.chk_loop_guard.isChecked(),
            "caption.max_image_pixels": int(self.combo_detail.currentData() or 0),
        })

    # ------------------------------------------------------------------ hotkeys
    def setup_hotkeys(self):
        QShortcut(QKeySequence("Ctrl+Return"), self).activated.connect(self.run_process)
        QShortcut(QKeySequence("Ctrl+Enter"), self).activated.connect(self.run_process)
        QShortcut(QKeySequence("Esc"), self).activated.connect(self.abort_process)
        QShortcut(QKeySequence("Ctrl+P"), self).activated.connect(self.toggle_pause)

    # ------------------------------------------------------------------ devices / models
    @staticmethod
    def _list_devices():
        from core import hardware
        return [(d.label, d.id) for d in hardware.detect_devices()]

    def _fill_devices(self, devices):
        for label, dev_id in devices:
            self.combo_device.addItem(label, dev_id)
        i = self.combo_device.findData(self.cfg.get("local.device"))
        self.combo_device.setCurrentIndex(max(0, i))

    def refresh_models(self):
        self.combo_model.blockSignals(True)
        self.combo_model.clear()
        self.combo_model.addItem("Scanning model folders…")
        self.combo_model.blockSignals(False)
        extra = self.cfg.get("local.model_dirs")
        run_in_background(lambda: model_catalog.discover_local_models(extra), self._fill_models,
                          lambda e: self.log(f"Model scan failed: {e}"))

    def _fill_models(self, local_models):
        last = self.cfg.get("caption.last_model", "")
        self.combo_model.blockSignals(True)
        self.combo_model.clear()
        self._entries = {}
        installed_paths = set()
        if local_models:
            self.combo_model.addItem("── Installed ──")
            self.combo_model.model().item(self.combo_model.count() - 1).setEnabled(False)
            for m in local_models:
                key = str(m.path)
                installed_paths.add(m.path.name.lower())
                self.combo_model.addItem(icons.icon("folder"), f"{m.name}  ({m.approx_gb:.1f} GB)", key)
                self._entries[key] = {"path": key, "gb": m.approx_gb,
                                      "notes": f"{m.model_type} · {m.path.parent}", "catalog": None}
        custom = self.cfg.get("caption.custom_model_path", "")
        if custom and Path(custom).is_dir() and custom not in self._entries:
            self.combo_model.addItem(icons.icon("folder"), f"{Path(custom).name} (custom)", custom)
            self._entries[custom] = {"path": custom, "gb": 0, "notes": custom, "catalog": None}
        self.combo_model.addItem("── Download ──")
        self.combo_model.model().item(self.combo_model.count() - 1).setEnabled(False)
        for c in model_catalog.CATALOG:
            local = model_catalog.catalog_local_path(c.repo_id)
            partial = model_catalog.catalog_partial_path(c.repo_id) if local is None else None
            cached = local is None and partial is None and model_catalog.hf_fully_cached(c.repo_id)
            if local is not None and str(local) in self._entries:
                self._entries[str(local)]["catalog"] = c
                continue
            target = str(local) if local else c.repo_id
            mark = icons.icon("installed" if (local or cached) else "cloud")
            incomplete = "  - incomplete, resume download" if partial else ""
            self.combo_model.addItem(mark, f"{c.label}  ({c.approx_gb:.0f} GB){incomplete}", target)
            self._entries[target] = {"path": target, "gb": c.approx_gb, "notes": c.notes, "catalog": c,
                                     "downloaded": bool(local or cached), "partial": bool(partial)}
        self.combo_model.blockSignals(False)
        idx = self.combo_model.findData(last) if last else -1
        if idx < 0:
            idx = next((i for i in range(self.combo_model.count()) if self.combo_model.itemData(i)), 0)
        self.combo_model.setCurrentIndex(idx)
        self._on_model_changed()
        self.log(f"Found {len(local_models)} local model(s) in: " +
                 ", ".join(str(d) for d in model_catalog.model_search_dirs(self.cfg.get("local.model_dirs"))))

    def _current_entry(self) -> dict | None:
        return getattr(self, "_entries", {}).get(self.combo_model.currentData())

    def _on_model_changed(self, *_):
        e = self._current_entry()
        if not e:
            self.lbl_model_info.setText("")
            self.btn_download.setEnabled(False)
            return
        is_remote = not Path(e["path"]).is_dir() and not e.get("downloaded", False)
        self.btn_download.setEnabled(is_remote)
        self.btn_download.setText(("Download (resume)" if e.get("partial") else "Download") if is_remote
                                  else "Available")
        icons.set(self.btn_download, "download" if is_remote else "installed")
        vram = ""
        try:
            from core import hardware
            dev = hardware.detect_devices()[0] if hardware.detect_devices.cache_info().currsize else None
            if dev and dev.total_memory and e["gb"]:
                fits = e["gb"] + 1.5 <= dev.total_memory / 2**30
                vram = "  ✓ fits your GPU" if fits else "  ⚠ likely too large for your GPU in bf16"
        except Exception:
            pass
        cat = e.get("catalog")
        extra = ""
        if e.get("partial"):
            extra += "  Download was interrupted: click Download (resume) to finish it."
        if cat is not None and cat.gated and is_remote:
            extra += (f"  Gated model: accept the licence at https://huggingface.co/{cat.repo_id} and log in "
                      "('hf auth login' or the HF_TOKEN variable) before downloading.")
        self.lbl_model_info.setText((e["notes"] or "") + vram + extra)
        self.btn_model_defaults.setEnabled(cat is not None)
        self._refresh_trust(e)

    def _trust_target(self, e: dict | None) -> tuple[str, str]:
        """(model id, revision) under which this entry's custom-code opt-in is remembered."""
        if not e:
            return "", ""
        cat = e.get("catalog")
        return e["path"], (cat.revision if cat is not None else "")

    def _refresh_trust(self, e: dict | None = None):
        """The custom-code box applies to the selected model only, and only if it really needs custom code."""
        from inference.transformers_vlm import is_trusted, needs_remote_code, read_local_config
        e = e if e is not None else self._current_entry()
        model, rev = self._trust_target(e)
        needs = bool(model) and needs_remote_code(read_local_config(model))
        self.chk_trust.blockSignals(True)
        self.chk_trust.setEnabled(needs)
        self.chk_trust.setChecked(needs and is_trusted(self.cfg.get("local.trusted_models"), model, rev))
        self.chk_trust.blockSignals(False)
        if needs:
            self.lbl_trust.setText("This model ships its own Python code. Allow it only if you trust its source: "
                                   "the code runs on your computer when the model loads.")
        else:
            self.lbl_trust.setText("Not needed for this model (it uses a built-in Transformers architecture; any "
                                   "code the repo ships is ignored).")

    def _on_trust_toggled(self, on: bool):
        from inference.transformers_vlm import trust_key
        e = self._current_entry()
        model, rev = self._trust_target(e)
        if not model:
            return
        if on and not confirm(self, "Run this model's own code?",
                              f"'{Path(model).name or model}' contains Python code that will run on your computer "
                              "with your permissions when the model loads.\n\nOnly continue if you trust where this "
                              "model came from. The choice applies to this model only.", destructive=True):
            self.chk_trust.blockSignals(True)
            self.chk_trust.setChecked(False)
            self.chk_trust.blockSignals(False)
            return
        key = trust_key(model, rev)
        trusted = [t for t in self.cfg.get("local.trusted_models") if t != key]
        if on:
            trusted.append(key)
        self.cfg.set("local.trusted_models", trusted)

    def apply_model_defaults(self):
        e = self._current_entry()
        c = e.get("catalog") if e else None
        if not c:
            return
        self.spin_temp.setValue(c.temperature)
        self.spin_top_p.setValue(c.top_p)
        self.spin_top_k.setValue(c.top_k)
        self.log(f"Applied recommended sampling for {c.label}.")

    def browse_model_path(self):
        folder = QFileDialog.getExistingDirectory(self, "Select a model folder (containing config.json)")
        if not folder:
            return
        if not (Path(folder) / "config.json").is_file():
            QMessageBox.warning(self, "Not a model folder", "That folder has no config.json — pick the folder "
                                "that directly contains the model files.")
            return
        self.cfg.set("caption.custom_model_path", folder)
        self.cfg.set("caption.last_model", folder)
        self.refresh_models()

    def start_download(self):
        e = self._current_entry()
        if not e or not e.get("catalog"):
            return
        cat = e["catalog"]
        repo = cat.repo_id
        self.btn_download.setEnabled(False)
        self.btn_download.setText("Checking size…")

        def on_size(size):
            size_txt = f"{size / 2**30:.1f} GB" if size else f"about {e['gb']:.0f} GB"
            target = (model_catalog.catalog_partial_path(repo) if e.get("partial") else None) or \
                paths.DEFAULT_MODELS_DIR / repo.split("/")[-1]      # resume where the partial download is
            verb = "Resume the download of" if e.get("partial") else "Download"
            if not confirm(self, "Download model",
                           f"{verb} {e['catalog'].label} ({size_txt}) from Hugging Face into\n{target}?"):
                self._on_model_changed()
                return
            self.btn_download.setText("Downloading…")
            self.log(f"Downloading {repo} → {target} ({size_txt}). This can take a while.")
            self.set_status(f"Downloading {e['catalog'].label} ({size_txt})…")

            def done(_):
                self.log("✅ Download complete.")
                self.set_status("Download complete")
                self.cfg.set("caption.last_model", str(target))
                self.refresh_models()

            def failed(err):
                reason = model_catalog.describe_download_error(err, cat)
                self.log(f"❌ Download failed: {reason}")
                self.set_status("Download failed. Partial files are resumed next time (use Download (resume)).")
                if reason != str(err):
                    QMessageBox.warning(self, "Download failed", reason)
                self.refresh_models()

            run_in_background(lambda: model_catalog.download_model(repo, target, revision=cat.revision,
                                                                   remote_code=cat.remote_code), done, failed)

        run_in_background(lambda: model_catalog.remote_size_bytes(repo, cat.revision), on_size,
                          lambda _: on_size(None))

    def force_cleanup(self):
        if manager().unload_all():
            self.log("🧹 Models unloaded; GPU memory released.")
            self.lbl_loaded.setText("No model loaded")
        else:
            QMessageBox.information(self, "Busy", "A job is running. Abort it first, then free VRAM.")

    def _check_idle_unload(self):
        minutes = self.cfg.get("local.idle_unload_minutes")
        if manager().unload_if_idle(minutes):
            self.log(f"Model unloaded after {minutes} idle minutes.")
            self.lbl_loaded.setText("No model loaded")

    def cleanup_worker(self):
        """Called on app exit."""
        if self.worker:
            self.worker.cancel()

    # ------------------------------------------------------------------ API profiles
    def reload_profiles(self):
        self.profiles.load()
        self.combo_presets.blockSignals(True)
        self.combo_presets.clear()
        self.combo_presets.addItem("Select profile…")
        self.combo_presets.addItems(sorted(self.profiles.profiles))
        self.combo_presets.blockSignals(False)
        last = self.cfg.get("api.last_profile", "")
        if last in self.profiles.profiles:
            self.combo_presets.setCurrentText(last)

    def apply_api_preset(self):
        p = self.profiles.profiles.get(self.combo_presets.currentText())
        if p:
            self.inp_api_url.setText(p.base_url)
            self.inp_api_key.setText(p.api_key)
            self._key_host = url_host(p.base_url) if p.api_key else ""
            self.inp_api_model.setCurrentText(p.model)
            self.cfg.set("api.last_profile", p.name)
            self._update_api_warning()

    def _on_api_key_edited(self, _text=""):
        text = self.inp_api_key.text()
        if text != clean_key(text):                  # a pasted key often carries a space or a line break at its end
            self.inp_api_key.setText(clean_key(text))
        remember_secret(self.inp_api_key.text())     # so the log can never show it
        self._key_host = url_host(self.inp_api_url.text())
        self._update_api_warning()

    def _on_api_url_edited(self, _text=""):
        """A key is only ever sent to the host it was entered for: changing the host clears it."""
        host = url_host(self.inp_api_url.text())
        if self.inp_api_key.text() and not self._key_host and host:
            self._key_host = host                  # a key typed before any address belongs to the first one
        elif self.inp_api_key.text() and self._key_host and host != self._key_host:
            self.inp_api_key.clear()
            self._key_host = ""
            self.set_status("The API key was cleared because the server address changed. Enter the key again "
                            "if the new server needs one.")
        self._update_api_warning()

    def _update_api_warning(self):
        key = self.inp_api_key.text()
        self.lbl_api_warn.setText(key_problem(key) or key_exposure_warning(self.inp_api_url.text(), key))

    def save_api_preset(self):
        current = self.combo_presets.currentText()
        default = current if current in self.profiles.profiles else ""
        name, ok = QInputDialog.getText(self, "Save API profile", "Profile name:", text=default)
        if not ok or not name.strip():
            return
        problem = key_problem(self.inp_api_key.text())
        if problem:
            self.set_status(problem)
            self._update_api_warning()
            return
        old = self.profiles.profiles.get(name.strip())   # keep its timeout / retries when re-saving
        extra = {"timeout": old.timeout, "max_retries": old.max_retries} if old else {}
        self.profiles.upsert(ApiProfile(name=name.strip(), base_url=self.inp_api_url.text().strip(),
                                        model=self.inp_api_model.currentText().strip(),
                                        api_key=clean_key(self.inp_api_key.text()), **extra))
        self.reload_profiles()
        self.combo_presets.setCurrentText(name.strip())

    def delete_api_preset(self):
        name = self.combo_presets.currentText()
        if name in self.profiles.profiles and confirm(self, "Delete profile", f"Delete API profile '{name}'?"):
            self.profiles.delete(name)
            self.reload_profiles()

    def fetch_api_models(self):
        problem = key_problem(self.inp_api_key.text())
        if problem:
            self.set_status(problem)
            return
        url, key = self.inp_api_url.text().strip(), clean_key(self.inp_api_key.text()) or "not-needed"
        self.btn_fetch_models.setEnabled(False)

        def fetch():
            from openai import OpenAI
            client = OpenAI(base_url=url, api_key=key, timeout=15, max_retries=0)
            return sorted(m.id for m in client.models.list())

        def done(ids):
            self.btn_fetch_models.setEnabled(True)
            current = self.inp_api_model.currentText()
            self.inp_api_model.clear()
            self.inp_api_model.addItems(ids)
            if current:
                self.inp_api_model.setCurrentText(current)
            self.log(f"✅ Connected: {len(ids)} model(s) available at {url}")

        def failed(err):
            self.btn_fetch_models.setEnabled(True)
            self.log(f"❌ Could not list models at {url}: {err}")
            QMessageBox.warning(self, "Connection failed", f"Could not reach {url}\n\n{err}")

        run_in_background(fetch, done, failed)

    # ------------------------------------------------------------------ prompt
    def _fill_presets(self, select: str | None = None):
        self.combo_template.blockSignals(True)
        self.combo_template.clear()
        for name in self.presets.names():
            self.combo_template.addItem(name if self.presets.is_builtin(name) else f"★ {name}", name)
        i = self.combo_template.findData(select) if select else -1
        self.combo_template.setCurrentIndex(i if i >= 0 else max(0, self.combo_template.findData(DEFAULT_PRESET)))
        self.combo_template.blockSignals(False)
        self._update_preset_state()

    def apply_template(self):
        """Load the chosen preset into the editor (and its saved generation settings, if any)."""
        name = self.combo_template.currentData()
        data = self.presets.get(name) if name else None
        if not data:
            return
        self.prompt_input.blockSignals(True)
        self.prompt_input.setPlainText(data.get("prompt", ""))
        self.prompt_input.blockSignals(False)
        if not self.presets.is_builtin(name):
            self.system_input.setPlainText(data.get("system_prompt", ""))  # built-ins leave yours alone
        self.chk_tag_output.setChecked(data.get("output") == "tags")
        for key, widget in (("max_tokens", self.spin_tokens), ("temperature", self.spin_temp),
                            ("top_p", self.spin_top_p), ("top_k", self.spin_top_k),
                            ("repetition_penalty", self.spin_rep)):
            if key in data:
                widget.setValue(data[key])
        if "save_mode" in data:
            i = self.combo_save.findData(data["save_mode"])
            if i >= 0:
                self.combo_save.setCurrentIndex(i)
        self._update_preset_state()

    def _on_prompt_edited(self):
        self._update_preset_state()

    def _update_preset_state(self):
        if not hasattr(self, "lbl_preset_state"):
            return
        name = self.combo_template.currentData()
        data = self.presets.get(name) if name else None
        builtin = bool(name) and self.presets.is_builtin(name)
        edited = bool(data) and (self.prompt_input.toPlainText() != data.get("prompt", "") or
                                 (not builtin and self.system_input.toPlainText() != data.get("system_prompt", "")))
        if edited:
            self.lbl_preset_state.setText("● Edited — Save (disk icon) keeps it as " + ("a new preset." if builtin else
                                                                          "this preset or a new one."))
        else:
            self.lbl_preset_state.setText("Built-in preset" if builtin else ("Your preset" if data else ""))

    def _current_preset_data(self, include_generation: bool) -> dict:
        data = {"prompt": self.prompt_input.toPlainText().strip(),
                "system_prompt": self.system_input.toPlainText().strip(),
                "output": "tags" if self.chk_tag_output.isChecked() else "prose"}
        if include_generation:
            data.update(max_tokens=self.spin_tokens.value(), temperature=self.spin_temp.value(),
                        top_p=self.spin_top_p.value(), top_k=self.spin_top_k.value(),
                        repetition_penalty=self.spin_rep.value(), save_mode=self.combo_save.currentData())
        return data

    def save_preset(self):
        if not self.prompt_input.toPlainText().strip():
            QMessageBox.information(self, "Save preset", "Write some instructions first.")
            return
        current = self.combo_template.currentData() or ""
        suggested = current if current and not self.presets.is_builtin(current) else \
            self.presets.unique_name(f"{current} (mine)" if current else "My preset")
        dlg = QDialog(self)
        dlg.setWindowTitle("Save caption preset")
        form = QFormLayout(dlg)
        name_edit = QLineEdit(suggested)
        name_edit.selectAll()
        chk_gen = QCheckBox("Also save generation settings (tokens, temperature, sampling, existing-caption mode)")
        chk_gen.setChecked(bool(self.presets.get(current) and "temperature" in self.presets.get(current)))
        form.addRow("Name:", name_edit)
        form.addRow(chk_gen)
        form.addRow(hint_label("Your presets are stored in user_data\\caption_presets.json and stay until you delete "
                               "them. Built-in presets can't be overwritten."))
        btns = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        form.addRow(btns)
        accepted = bool(dlg.exec())
        name, with_generation = name_edit.text().strip(), chk_gen.isChecked()
        dlg.deleteLater()                       # built per use: never kept alive under the tab
        if not accepted:
            return
        if self.presets.get(name) is not None and not self.presets.is_builtin(name) and name != current:
            if not confirm(self, "Replace preset?", f"A preset named '{name}' already exists. Replace it?"):
                return
        try:
            saved = self.presets.save(name, self._current_preset_data(with_generation))
        except PresetError as e:
            QMessageBox.warning(self, "Save preset", str(e))
            return
        self._fill_presets(saved)
        self.log(f"Saved caption preset '{saved}'.")

    def _fill_preset_menu(self):
        menu = self.btn_preset_menu.menu()
        menu.clear()
        name = self.combo_template.currentData()
        mine = bool(name) and not self.presets.is_builtin(name)
        a = menu.addAction("Rename preset…", self.rename_preset)
        a.setEnabled(mine)
        a = menu.addAction("Delete preset…", self.delete_preset)
        a.setEnabled(mine)
        menu.addAction("Revert text to saved preset", self.apply_template)
        menu.addSeparator()
        menu.addAction("Import presets…", self.import_presets)
        a = menu.addAction("Export my presets…", self.export_presets)
        a.setEnabled(bool(self.presets.user))

    def rename_preset(self):
        old = self.combo_template.currentData()
        new, ok = QInputDialog.getText(self, "Rename preset", "New name:", text=old)
        if ok and new.strip() and new.strip() != old:
            try:
                self._fill_presets(self.presets.rename(old, new))
            except PresetError as e:
                QMessageBox.warning(self, "Rename preset", str(e))

    def delete_preset(self):
        name = self.combo_template.currentData()
        if name and confirm(self, "Delete preset", f"Delete your preset '{name}'? This can't be undone.",
                            destructive=True):
            try:
                self.presets.delete(name)
            except PresetError as e:
                QMessageBox.warning(self, "Delete preset", str(e))
                return
            self._fill_presets(DEFAULT_PRESET)
            self.apply_template()

    def import_presets(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import caption presets", "", "TagScribeR presets (*.json)")
        if not path:
            return
        try:
            added = self.presets.import_file(Path(path))
        except PresetError as e:
            QMessageBox.warning(self, "Import presets", str(e))
            return
        QMessageBox.information(self, "Import presets",
                                f"Imported {len(added)} preset(s)." + ("\n" + "\n".join(added) if added else
                                                                     "\nAll of them were already present."))

    def export_presets(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export my caption presets", "tagscriber_caption_presets.json",
                                              "TagScribeR presets (*.json)")
        if path:
            n = self.presets.export(Path(path))
            self.log(f"Exported {n} preset(s) to {path}")

    # ------------------------------------------------------------------ grid
    def load_folder(self):
        self.browser.select_folder()

    def open_folder(self, folder: str):
        if self.ctx.confirm_discard(self):
            self.ctx.open_folder(folder, self.browser.chk_recursive.isChecked(), self)

    def on_selection(self, keys: list[str]):
        self.selected_paths = keys
        self._update_run_button()

    def select_all(self):
        self.browser.select_all()

    def select_uncaptioned(self):
        self.browser.select_matching("missing:caption")

    def has_unsaved_changes(self) -> bool:
        return self.ctx.has_unsaved()

    # ------------------------------------------------------------------ run
    def _update_run_button(self):
        if self.worker is not None:
            self.btn_run.setText("Abort  (Esc)")
            theme.set_variant(self.btn_run, "danger", legacy="abort")
            icons.set(self.btn_run, "stop", "on_accent")
        else:
            n = len(self.selected_paths)
            self.btn_run.setText(f"Caption {n} Selected  (Ctrl+Enter)" if n else "Select images to caption")
            theme.set_variant(self.btn_run, "primary", legacy="run")
            icons.set(self.btn_run, "run", "on_accent")
        self.browser.btn_open.setEnabled(self.worker is None)

    def _on_job_stats(self, s) -> None:
        """The live line under the progress bar: speed, time left, and how many requests are in flight."""
        if not isinstance(s, dict):
            return
        parts = [f"{s.get('processed', 0)} / {s.get('total', 0)}"]
        if s.get("per_minute"):
            parts.append(f"{s['per_minute']:.1f} images/min")
        if s.get("eta_text"):
            parts.append(f"about {s['eta_text']} left")
        if s.get("parallel_state"):
            parts.append(str(s["parallel_state"]))
        elif s.get("parallel", 0) > 1:
            parts.append(f"{s['parallel']} at a time")
        if s.get("paused"):
            parts.append("paused")
        self.lbl_speed.setText(" · ".join(parts))

    def toggle_pause(self) -> None:
        """Pause: nothing new is started, what is being written finishes and is saved. Resume continues."""
        if self.worker is None:
            return
        if self.worker.paused:
            self.worker.resume()
            self.btn_pause.setText("Pause")
            self.log("Resumed.")
        else:
            self.worker.pause()
            self.btn_pause.setText("Resume")
            self.set_status("Paused: captions being written finish and are saved.")
            self.log("Paused.")

    def abort_process(self):
        if self.worker is not None:
            self.worker.cancel()
            self.set_status("Stopping after the current image…")
            self.log("🛑 Abort requested.")

    def toggle_process_state(self):
        if self.worker is not None:
            self.abort_process()
        else:
            self.run_process()

    def _build_spec(self) -> ProviderSpec | None:
        if self.tab_source.currentIndex() == 0:
            e = self._current_entry()
            if not e:
                QMessageBox.information(self, "No model", "Choose a model first.")
                return None
            if not Path(e["path"]).is_dir() and not e.get("downloaded"):
                QMessageBox.information(self, "Download needed",
                                        f"{e['catalog'].label if e.get('catalog') else e['path']} isn't downloaded "
                                        "yet. Click Download first.")
                return None
            return ProviderSpec.make(
                "transformers", e["path"], device=self.combo_device.currentData() or "auto",
                dtype=self.combo_dtype.currentData(), quantization=self.combo_quant.currentData(),
                batch_size=self.spin_batch.value(), thinking=self.chk_thinking.isChecked(),
                trust_remote_code=self.chk_trust.isChecked() and self.chk_trust.isEnabled(),
                revision=(e["catalog"].revision if e.get("catalog") is not None else ""),
                attention=self.cfg.get("local.attention"))
        url = self.inp_api_url.text().strip()
        model = self.inp_api_model.currentText().strip()
        if not url or not model:
            QMessageBox.information(self, "API settings", "Enter the server URL and model name.")
            return None
        problem = key_problem(self.inp_api_key.text())
        if problem:
            QMessageBox.information(self, "API settings", problem)
            return None
        timeout, retries = self._api_limits(url)
        return ProviderSpec.make("openai", model, base_url=url, api_key=clean_key(self.inp_api_key.text()),
                                 concurrency=self.spin_concurrency.value(), timeout=timeout, max_retries=retries,
                                 auto_parallel=self.chk_auto_parallel.isChecked(),
                                 max_parallel=self.spin_max_parallel.value(),
                                 loop_guard=self.chk_loop_guard.isChecked(),
                                 image_first=bool(self.cfg.get("api.image_first", False)))

    def _api_limits(self, url: str) -> tuple[float, int]:
        """Timeout and retries from the selected profile (when the URL is still that profile's), else defaults."""
        from inference.openai_api import DEFAULT_TIMEOUT, effective_retries
        p = self.profiles.profiles.get(self.combo_presets.currentText())
        if p is not None and p.base_url.strip() == url:
            return float(p.timeout or DEFAULT_TIMEOUT), effective_retries(url, p.max_retries)
        return DEFAULT_TIMEOUT, effective_retries(url, None)

    def run_process(self):
        if self.worker is not None:
            return
        if not self.selected_paths:
            self.set_status("Select some images first.")
            return
        prompt = self.prompt_input.toPlainText().strip()
        if not prompt:
            QMessageBox.information(self, "Instructions", "Enter instructions for the model.")
            return
        spec = self._build_spec()
        if spec is None:
            return
        mode = self.combo_save.currentData()
        ordered = list(self.selected_paths)  # grid order
        session = self.ctx.session
        self.ctx.commit_pending_edits()
        dirty = [k for k in ordered if session.get(k) and session.get(k).dirty]
        if dirty:
            # Merge modes must build on what the user sees, so unsaved edits are saved first.
            if not confirm(self, "Unsaved edits",
                           f"{len(dirty)} selected caption(s) have unsaved edits. Save them before captioning?"):
                return
            if not self.ctx.save(self, dirty):
                return
        review = self.chk_review.isChecked()
        if review and mode == SAVE_SKIP_EXISTING:
            ordered = [k for k in ordered if not (session.get(k) and session.get(k).has_caption)]
            if not ordered:
                QMessageBox.information(self, "Nothing to caption", "All selected images already have captions.")
                return
        if mode == SAVE_OVERWRITE and not review:  # review mode writes nothing until accepted
            existing = sum(1 for k in ordered if session.get(k) and session.get(k).has_caption)
            if existing and not confirm(
                    self, "Overwrite captions?",
                    f"{existing} of the {len(ordered)} selected images already have captions, which will be "
                    "replaced.\n\nPrevious versions are backed up to user_data\\caption_backups.\n\nContinue?",
                    destructive=True):
                return
        self._save_settings()
        self._store_project_settings()
        request = CaptionRequest(
            prompt=prompt, system_prompt=self.system_input.toPlainText(),
            params=GenerationParams(max_new_tokens=self.spin_tokens.value(), temperature=self.spin_temp.value(),
                                    top_p=self.spin_top_p.value(), top_k=self.spin_top_k.value(),
                                    repetition_penalty=self.spin_rep.value()),
            max_image_side=self.spin_max_side.value(), strip_thinking=self.cfg.get("caption.strip_thinking"),
            max_image_pixels=int(self.combo_detail.currentData() or 0))
        tag_mode = self.chk_tag_output.isChecked()
        subject = self.inp_subject.text().strip()
        prompts = None
        if subject or self.chk_tag_hints.isChecked():
            from inference.prompts import build_prompt
            prompts = {}
            for k in ordered:
                e = session.get(k)
                hints = e.text if (self.chk_tag_hints.isChecked() and e is not None) else ""
                prompts[k] = build_prompt(prompt, subject=subject,
                                          start_with_subject=self.chk_subject_first.isChecked(), tags=hints)
        self._review_job = review
        self._review_mode, self._review_tag_mode = mode, tag_mode
        job = BatchJob(paths=[Path(p) for p in ordered], spec=spec, request=request,
                       save_mode=SAVE_NONE if review else mode,
                       tag_mode=tag_mode, title="Captioning", prompts=prompts,
                       ensure_prefix=subject if (subject and self.chk_subject_first.isChecked()) else "")
        self.ctx.set_job_state(ordered, JOB_QUEUED)
        self._job_keys = ordered
        self._job_generation = self.ctx.generation
        self.progress_bar.setMaximum(len(ordered))
        self.progress_bar.setValue(0)
        self.worker = start_job(job)
        self.worker.status.connect(self.set_status)
        self.worker.status.connect(self.log)
        self.worker.progress.connect(lambda done, total: self.progress_bar.setValue(done))
        self.worker.stats.connect(self._on_job_stats)
        self.btn_pause.setText("Pause")
        self.btn_pause.setEnabled(True)
        self.worker.item_done.connect(self.on_item_done)
        self.worker.item_failed.connect(self.on_item_failed)
        self.worker.item_skipped.connect(lambda p, r: self._mark(p, None))
        self.worker.items_started.connect(lambda keys: self._mark_many(keys, JOB_WORKING))
        self.worker.finished.connect(self.on_job_finished)
        self._update_run_button()
        self.log(f"▶ Captioning {len(ordered)} image(s) with {spec.model}")

    def _same_folder(self) -> bool:
        return self.ctx.generation == getattr(self, "_job_generation", -1)

    def _mark(self, path, state):
        if self._same_folder():
            self.ctx.set_job_state([path], state)

    def _mark_many(self, keys, state):
        if self._same_folder():
            self.ctx.set_job_state(keys, state)

    def on_item_done(self, path, text):
        if not self._same_folder():
            return
        if getattr(self, "_review_job", False):
            self.pending[path] = text
            self.ctx.set_job_state([path], "review")
            self._update_review_button()
            if self.review_dialog is not None and self.review_dialog.isVisible():
                self.review_dialog.add_items([self._review_item(path)])
            return
        self.ctx.reload_from_disk([path])  # the worker already saved it safely
        self.ctx.set_job_state([path], None)

    # ------------------------------------------------------------------ per-folder settings
    def _load_project_settings(self):
        """Each dataset remembers its own trigger word, preset and tag-hint choice."""
        p = self.ctx.project
        if p is None:
            return
        # The subject is dataset-specific: always take it from this folder (empty if none), so one
        # dataset's trigger word can never leak into another's captions.
        self.inp_subject.setText(p.get("subject", ""))
        self.chk_subject_first.setChecked(p.get("subject_first", False))
        self.chk_tag_hints.setChecked(p.get("tag_hints", False))
        preset = p.get("caption_preset")
        if preset and self.presets.get(preset) is not None and preset != self.combo_template.currentData():
            self._fill_presets(preset)
            self.apply_template()
        if self.inp_subject.text() or self.chk_tag_hints.isChecked():
            self.sec_subject.toggle.setChecked(True)
        if p.get("subject") or preset:
            self.log(f"Loaded this folder's caption settings (subject: {p.get('subject') or '—'}).")

    def _store_project_settings(self):
        p = self.ctx.project
        if p is None:
            return
        for key, value in (("subject", self.inp_subject.text().strip()),
                           ("subject_first", self.chk_subject_first.isChecked()),
                           ("tag_hints", self.chk_tag_hints.isChecked()),
                           ("caption_preset", self.combo_template.currentData() or "")):
            p.set(key, value)

    # ------------------------------------------------------------------ review queue
    def _review_item(self, key: str) -> tuple[str, str, str]:
        e = self.ctx.session.get(key) if self.ctx.session else None
        current = e.text if e else ""
        proposed = combine(current, self.pending[key], self._review_mode_for(), self._review_tag_mode)
        return key, current, proposed

    def _review_mode_for(self) -> str:
        mode = getattr(self, "_review_mode", SAVE_OVERWRITE)
        return SAVE_OVERWRITE if mode == SAVE_SKIP_EXISTING else mode

    def _update_review_button(self):
        n = len(self.pending)
        self.btn_review.setVisible(n > 0)
        self.btn_review.setText(f"Review {n} proposal(s)")

    def open_review(self):
        if not self.pending or not self.ctx.session:
            return
        from tabs.review import ReviewDialog
        items = [self._review_item(k) for k in self.pending if self.ctx.session.get(k) is not None]
        if self.review_dialog is not None and self.review_dialog.isVisible():
            self.review_dialog.add_items(items)
            self.review_dialog.raise_()
            return
        self.review_dialog = ReviewDialog(items, self)
        self.review_dialog.accepted_item.connect(self._accept_proposal)
        self.review_dialog.rejected_item.connect(self._reject_proposal)
        self.review_dialog.show()

    def _accept_proposal(self, key: str, old: str, new: str):
        self.pending.pop(key, None)
        self.ctx.set_job_state([key], None)
        e = self.ctx.session.get(key) if self.ctx.session else None
        if e is not None and new != e.text:
            self.ctx.push({key: (e.text, new)}, f"Accept AI caption: {Path(key).name}")
        self._update_review_button()

    def _reject_proposal(self, key: str):
        self.pending.pop(key, None)
        self.ctx.set_job_state([key], None)
        self._update_review_button()

    def _on_session_changed_review(self):
        if self.pending:
            self.log(f"Discarded {len(self.pending)} unreviewed proposal(s) because another folder was opened.")
        self.pending.clear()
        if self.review_dialog is not None:
            self.review_dialog.close()
        self._update_review_button()

    def on_item_failed(self, path, reason):
        self._mark(path, JOB_FAILED)
        self.log(f"❌ {Path(path).name}: {reason}")

    def on_job_finished(self, summary):
        self.worker = None
        self.btn_pause.setText("Pause")
        self.btn_pause.setEnabled(False)
        if self._same_folder():
            leftover = [k for k in getattr(self, "_job_keys", []) if self.ctx.job_state.get(k) in (JOB_QUEUED, JOB_WORKING)]
            self.ctx.set_job_state(leftover, None)
        self._update_run_button()
        self.set_status(summary.text())
        self.log(("✅ " if not summary.failed and not summary.fatal else "⚠ ") + summary.text())
        name = manager().loaded_model_name()
        self.lbl_loaded.setText(f"Loaded: {name}" if name else "No model loaded")
        show_job_summary(self, summary)
        if getattr(self, "_review_job", False) and self.pending and self._same_folder():
            self.open_review()

    # ------------------------------------------------------------------ manual actions
    def save_edits(self):
        return self.browser.save()

    # ------------------------------------------------------------------ log
    def set_status(self, msg: str):
        self.lbl_status.setText(msg)

    def log(self, msg: str):
        self.log_box.appendPlainText(str(msg))

