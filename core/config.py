"""Application settings: defaults, validation, versioned migration, atomic saves.

Settings are a flat dict of dotted keys (``"caption.max_tokens"``) persisted to
``user_data/settings.json``. Defaults live in code; the file only needs to hold
what the user changed, but we write the full merged set for readability.

* Unknown keys in the file are preserved (forward compatibility).
* Values of the wrong type fall back to the default instead of crashing.
* A corrupt file is renamed to ``settings.json.corrupt-<n>`` and defaults are used.
* On first run, the pre-modernization ``config.json`` / ``user_tags.txt`` are
  imported (the old files are left in place).
"""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

from core import paths
from core.caption_io import atomic_write_text, read_text_file

log = logging.getLogger(__name__)

SCHEMA_VERSION = 2

DEFAULTS: dict[str, Any] = {
    # Appearance
    "ui.theme": "tagscriber_dark",
    "ui.classic_theme": "dark_teal.xml",   # the theme Classic comes back to
    "ui.thumbnail_size": 220,
    "ui.layout": "studio",           # studio | classic (tabs/shell.py)
    "ui.motion": "auto",             # auto (follow the system) | on | off (tabs/motion.py)
    "ui.text_heights": {},           # text boxes the user made taller or shorter (tabs/expand.py)
    "health.resolution": 1024,
    "health.similarity": 6,
    "ui.scale": 1.0,                 # whole-interface zoom (accessibility); applied at startup
    "ui.last_folder": "",
    "ui.recent_folders": [],
    "ui.recursive_scan": False,
    # Captions
    "caption.extension": ".txt",
    "caption.separator": ",",
    "caption.backups": True,
    # AI generation defaults
    "caption.max_tokens": 512,
    "caption.temperature": 0.7,
    "caption.top_p": 0.9,
    "caption.max_image_side": 1536,
    "caption.prompt_template": "Detailed Description",
    "caption.custom_prompt": "",     # legacy (migrated to a named preset)
    "caption.working_prompt": "",    # current instruction text, possibly edited
    "caption.tag_output": False,
    "caption.subject": "",
    "caption.subject_first": False,
    "caption.tag_hints": False,
    "caption.review": False,
    "caption.system_prompt": "",
    "caption.strip_thinking": True,
    "caption.top_k": 0,
    "caption.repetition_penalty": 1.05,
    "caption.save_mode": "overwrite",
    "caption.source": "local",       # local | api
    "caption.last_model": "",
    "caption.custom_model_path": "",
    "api.concurrency": 1,
    "api.auto_parallel": True,       # find the best number of parallel requests by measuring (starts at api.concurrency)
    "api.max_parallel": 8,           # ... never more than this
    "api.loop_guard": False,         # stream replies and stop one that repeats itself
    "api.image_first": False,        # picture before the instruction in the request
    "caption.max_image_pixels": 0,   # pixel budget per picture on top of caption.max_image_side; 0 = none
    "api.last_profile": "",
    "local.batch_size": 2,
    "local.thinking": False,
    "local.trust_remote_code": False,   # legacy global switch: no longer read (trust is per model)
    "local.trusted_models": [],         # per-model custom-code opt-ins: "<repo id or folder>@<revision or ''>"
    # Local inference
    "local.model_dirs": [],          # extra folders to scan for HF-format models
    "local.device": "auto",          # auto | cuda:N | cpu
    "local.dtype": "auto",           # auto | bfloat16 | float16 | float32
    "local.quantization": "none",    # none | 8bit | 4bit (requires bitsandbytes)
    "local.attention": "auto",       # auto | sdpa | eager | flash_attention_2
    "local.idle_unload_minutes": 0,  # 0 = keep loaded until the user frees it
    # Tagger
    "tagger.model": "SmilingWolf/wd-eva02-large-tagger-v3",
    "tagger.general_threshold": 0.35,
    "tagger.character_threshold": 0.85,
    "tagger.max_tags": 50,
    "tagger.underscores_to_spaces": True,
    "tagger.escape_parentheses": False,
    "tagger.include_rating": False,
    "tagger.blacklist": "",
    "tagger.device": "auto",         # auto | cpu
    "tagger.batch_size": 8,          # images per run of the tagger model
    "tagger.mode": "append",         # ignore | append | overwrite
    "tagger.prepend": "",
    "tagger.last_preset": "",
    "tagger.append": "",
    # Datasets / outputs
    "paths.collections_dir": "",     # '' = <app>/Dataset Collections
    "paths.edits_dir": "",           # '' = <app>/Image Edits
}


def _coerce(key: str, value: Any) -> Any:
    """Return value if compatible with the default's type, else the default."""
    default = DEFAULTS.get(key)
    if default is None:
        return value
    if isinstance(default, bool):
        return value if isinstance(value, bool) else default
    if isinstance(default, int):
        if isinstance(value, bool):
            return default
        if isinstance(value, (int, float)):
            return int(value)
        return default
    if isinstance(default, float):
        if isinstance(value, bool):
            return default
        return float(value) if isinstance(value, (int, float)) else default
    if isinstance(default, str):
        return value if isinstance(value, str) else default
    if isinstance(default, list):
        return list(value) if isinstance(value, list) else list(default)
    return value


class Settings:
    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else paths.SETTINGS_FILE
        self._lock = threading.RLock()
        self._values: dict[str, Any] = {}
        self.load()

    # -- persistence ---------------------------------------------------
    def load(self) -> None:
        with self._lock:
            data: dict[str, Any] = {}
            if self.path.is_file():
                try:
                    raw = json.loads(read_text_file(self.path))
                    if not isinstance(raw, dict):
                        raise ValueError("settings root is not an object")
                    data = raw
                except (OSError, ValueError) as e:
                    self._quarantine(e)
            else:
                data = self._import_legacy()
            data = self._migrate(data)
            values = dict(DEFAULTS)
            for k, v in data.items():
                if k.startswith("_"):
                    continue
                values[k] = _coerce(k, v)
            self._values = values

    def _quarantine(self, err: Exception) -> None:
        n = 1
        while (dest := self.path.with_name(f"{self.path.name}.corrupt-{n}")).exists():
            n += 1
        try:
            self.path.rename(dest)
            log.error("Settings file was unreadable (%s); moved to %s and using defaults.", err, dest)
        except OSError:
            log.error("Settings file was unreadable (%s); using defaults.", err)

    def _migrate(self, data: dict[str, Any]) -> dict[str, Any]:
        version = data.get("_schema", 0)
        if not isinstance(version, int):
            version = 0
        # Schema changes go here as `if version < N: ...`.
        if version < 2 and data.get("ui.layout") != "studio":
            # The Studio look opens for everyone once. The theme in use is kept for Classic, one click away in Settings.
            old = str(data.get("ui.theme") or "dark_teal.xml")
            data["ui.layout"] = "studio"
            data["ui.classic_theme"] = "" if old.startswith("tagscriber_") else old
            if not old.startswith("tagscriber_"):
                data["ui.theme"] = "tagscriber_light" if old.startswith("light_") else "tagscriber_dark"
        data["_schema"] = SCHEMA_VERSION
        return data

    def _import_legacy(self) -> dict[str, Any]:
        data: dict[str, Any] = {}
        legacy = paths.LEGACY_CONFIG_FILE
        if legacy.is_file():
            try:
                old = json.loads(read_text_file(legacy))
                mapping = {
                    "theme": "ui.theme",
                    "ai_max_tokens": "caption.max_tokens",
                    "ai_temperature": "caption.temperature",
                    "ai_top_p": "caption.top_p",
                    "default_prompt_template": "caption.prompt_template",
                }
                for old_k, new_k in mapping.items():
                    if old_k in old:
                        data[new_k] = old[old_k]
                log.info("Imported legacy settings from %s", legacy)
            except (OSError, ValueError) as e:
                log.warning("Could not import legacy config %s: %s", legacy, e)
        return data

    def save(self) -> None:
        with self._lock:
            out = {"_schema": SCHEMA_VERSION, **dict(sorted(self._values.items()))}
            try:
                atomic_write_text(self.path, json.dumps(out, indent=2, ensure_ascii=False))
            except OSError as e:
                log.error("Could not save settings to %s: %s", self.path, e)

    # -- access --------------------------------------------------------
    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            if key in self._values:
                return self._values[key]
            return DEFAULTS.get(key, default)

    def set(self, key: str, value: Any, save: bool = True) -> None:
        with self._lock:
            self._values[key] = _coerce(key, value)
            if save:
                self.save()

    def update(self, values: dict[str, Any]) -> None:
        with self._lock:
            for k, v in values.items():
                self._values[k] = _coerce(k, v)
            self.save()


_settings: Settings | None = None


def settings() -> Settings:
    """Process-wide settings instance."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


# -- quick tags (simple newline-delimited list) -----------------------------
DEFAULT_QUICK_TAGS = ["masterpiece", "best quality", "4k", "photo", "illustration",
                      "scenery", "portrait", "simple background", "solo", "1girl", "1boy"]


def load_quick_tags() -> list[str]:
    for candidate in (paths.QUICK_TAGS_FILE, paths.LEGACY_TAGS_FILE):
        if candidate.is_file():
            try:
                tags = [ln.strip() for ln in read_text_file(candidate).splitlines() if ln.strip()]
                return list(dict.fromkeys(tags))
            except OSError as e:
                log.warning("Could not read quick tags %s: %s", candidate, e)
    return list(DEFAULT_QUICK_TAGS)


_quick_tag_listeners: list = []


def on_quick_tags_changed(fn) -> None:
    """Register a callback run after the quick-tag list changes (keeps every open list in sync)."""
    _quick_tag_listeners.append(fn)


def save_quick_tags(tags: list[str]) -> None:
    """Replace the whole list (order is preserved; duplicates and blanks dropped)."""
    atomic_write_text(paths.QUICK_TAGS_FILE, "\n".join(dict.fromkeys(t.strip() for t in tags if t.strip())) + "\n")
    for fn in list(_quick_tag_listeners):
        try:
            fn()
        except Exception:
            log.exception("Quick-tag listener failed")


# Edits always start from what's on disk, so a stale list in one panel can never
# resurrect a tag deleted in another.
def add_quick_tag(tag: str) -> bool:
    tag = tag.strip()
    tags = load_quick_tags()
    if not tag or tag in tags:
        return False
    save_quick_tags(tags + [tag])
    return True


def remove_quick_tags(remove: list[str]) -> int:
    drop = {t.strip() for t in remove}
    tags = load_quick_tags()
    kept = [t for t in tags if t not in drop]
    if len(kept) != len(tags):
        save_quick_tags(kept)
    return len(tags) - len(kept)
