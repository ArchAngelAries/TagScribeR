"""Resuming must train the whole dataset, whatever happened to its cache in between; every state can be kept; training
sizes can be given as a pixel side. CPU only, on the tiny random family."""
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from tests.test_training_smoke import _run_stages, _values, setup  # noqa: E402,F401
from training import pipeline  # noqa: E402


def _paused(desc, data, models, tmp, **over):
    vals = _values(tmp, SAMPLE_ENABLED=False, **over)
    run = pipeline.build_run(desc, vals, data, models)
    pipeline.request_pause(run.run_dir)
    _run_stages(run)
    pipeline.clear_pause(run.run_dir)
    return vals, run.run_dir, run.run_dir / "tiny_lora-000001-state"


def _steps(rd):
    """{epoch: number of steps that really ran a forward} from the per-image loss log."""
    out = {}
    for line in (rd / "loss_log" / "per_image_loss.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        out[r["epoch"]] = out.get(r["epoch"], 0) + 1
    return out


def _cache_dir(rd):
    return Path(json.loads((rd / "dataset.json").read_text(encoding="utf-8"))["datasets"][0]["cache_directory"])


@pytest.mark.parametrize("damage", ["other_size", "deleted_some", "deleted_all"])
def test_resume_trains_every_picture(setup, damage):  # noqa: F811
    desc, data, models, tmp = setup
    vals, rd, state = _paused(desc, data, models, tmp)
    full = _steps(rd)[1]
    if damage == "other_size":          # another run cached the same folder at another size in between
        other = pipeline.build_run(desc, {**vals, "LORA_NAME": "other", "DATASET_MEGAPIXELS": "0.005"}, data, models)
        other.stages = other.stages[:2]
        _run_stages(other)
    else:
        files = sorted(_cache_dir(rd).glob("*.safetensors"))
        for f in files if damage == "deleted_all" else files[:3]:
            f.unlink()
    _run_stages(pipeline.build_run(desc, vals, data, models, resume=str(state)))
    assert _steps(rd) == {1: full, 2: full, 3: full}


def test_resume_encodes_a_caption_edited_since(setup):  # noqa: F811
    from training.dataset import _text_cache_caption
    desc, data, models, tmp = setup
    vals, rd, state = _paused(desc, data, models, tmp)
    Path(data, "img00.txt").write_text("a caption written after the pause", encoding="utf-8")
    _run_stages(pipeline.build_run(desc, vals, data, models, resume=str(state)))
    te = next(_cache_dir(rd).glob("img00_*_te.safetensors"))
    assert _text_cache_caption(str(te)) == "a caption written after the pause"


def test_a_full_cache_loads_no_model(setup, monkeypatch):  # noqa: F811
    """Checking the cache on a resume must cost nothing when it is complete: neither encoder is loaded."""
    desc, data, models, tmp = setup
    vals, _rd, state = _paused(desc, data, models, tmp)
    from tests.tiny_family import TinyDriver
    drv = TinyDriver

    def boom(*_a, **_k):
        raise AssertionError("an encoder was loaded for a complete cache")
    monkeypatch.setattr(drv, "load_vae", boom)
    monkeypatch.setattr(drv, "load_text_encoder", boom)
    run = pipeline.build_run(desc, vals, data, models, resume=str(state))
    run.stages = [s for s in run.stages if s[0] != "Training"]
    assert run.stages
    _run_stages(run)


def test_a_resume_with_more_pictures_continues_at_the_epoch(setup):  # noqa: F811
    import shutil
    desc, data, models, tmp = setup
    vals, rd, state = _paused(desc, data, models, tmp)
    n = _steps(rd)[1]
    for ext in ("txt", "png"):
        shutil.copy(Path(data, f"img00.{ext}"), Path(data, f"img99.{ext}"))
    _run_stages(pipeline.build_run(desc, vals, data, models, resume=str(state)))
    assert _steps(rd) == {1: n, 2: n + 1, 3: n + 1}
    end = json.loads((rd / "tiny_lora-000003-state" / "training_state.json").read_text(encoding="utf-8"))
    assert end["global_step"] == 3 * (n + 1)


@pytest.mark.parametrize("keep_all", [False, True])
def test_keep_every_state(setup, keep_all):  # noqa: F811
    desc, data, models, tmp = setup
    vals = _values(tmp, SAMPLE_ENABLED=False, MAX_TRAIN_EPOCHS=5, KEEP_LAST_N_STATES=2, KEEP_ALL_STATES=keep_all)
    run = pipeline.build_run(desc, vals, data, models)
    _run_stages(run)
    kept = sorted(p.name for p in run.run_dir.glob("tiny_lora-*-state"))
    assert len(kept) == (5 if keep_all else 3)          # the end-of-run state is written after the last pruning


@pytest.mark.parametrize("value,side", [("256 px", 256), ("512 px", 512), ("768 px", 768), ("1024 px", 1024),
                                        ("0.25", 496), ("0.5", 704), ("0.98 (native)", 976), ("", 496), (None, 496)])
def test_training_size(value, side):
    from training.dataset import training_side
    assert training_side(value) == side


def test_every_offered_size_plans_on_every_family():
    """No family's memory plan or buckets break at the sizes on offer (256 px is below every measured figure)."""
    from training import params as P, quant, registry
    from training.dataset import training_side
    for desc in registry.training_families(include_hidden=True):
        for opt in P.BY_KEY["DATASET_MEGAPIXELS"].options:
            side = training_side(opt)
            assert side % desc.bucket_step == 0 or side >= desc.bucket_step
            for v in (desc.train_memory or {}).values():
                assert quant._peak(v, side * side / 1e6) > 0, (desc.key, opt)
