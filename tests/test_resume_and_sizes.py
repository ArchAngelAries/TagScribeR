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


# ---- small start: the first part of a run at a smaller size -----------------------------------------------------------
def test_small_start_applies_only_where_it_should():
    from training import params as P, registry
    krea, h3 = registry.get("krea2"), registry.get("minimax_h3")
    on = {**P.defaults(), "DATASET_MEGAPIXELS": "768 px", "STAGE_MP": "512 px"}
    side = pipeline.small_start_side
    assert side(krea, on) == 512 and side(krea, {**on, "STAGE_MP": "0.25"}) == 496
    assert side(krea, P.defaults()) == 0                                       # off by default
    assert side(krea, {**on, "DATASET_MEGAPIXELS": "512 px"}) == 0             # not smaller
    assert side(krea, {**on, "DATASET_BATCH_SIZE": 2}) == 0
    assert side(krea, {**on, "FAMILY_SLIDER": True}) == 0
    assert side(h3, on) == 0
    assert pipeline.small_start_until({"STAGE_UNTIL": "50%"}) == 0.5 and pipeline.small_start_until({}) == 0.3


def test_small_share_blends():
    from training.train import small_share
    got = [small_share(e, 20, 0.3, 0.1) for e in range(20)]
    assert got[:5] == [1.0] * 5 and 0 < got[6] < got[5] < 1 and got[7:] == [0.0] * 13


def test_small_start_trains_small_then_full_and_resumes(setup, monkeypatch):  # noqa: F811
    desc, data, models, tmp = setup
    monkeypatch.setattr(pipeline, "small_start_side", lambda d, v: 64)         # the tiny family trains tiny pictures
    vals = _values(tmp, SAMPLE_ENABLED=False, MAX_TRAIN_EPOCHS=4, STAGE_UNTIL="50%")
    run = pipeline.build_run(desc, vals, data, models)
    assert [s[0] for s in run.stages] == ["Caching latents", "Caching text", "Caching latents (64 px)", "Training"]
    from tests.tiny_family import TinyDriver
    seen, real = [], TinyDriver.training_loss

    def spy(self, dit, latents, *a, **k):
        seen.append(latents.shape[-2] * latents.shape[-1])
        return real(self, dit, latents, *a, **k)
    monkeypatch.setattr(TinyDriver, "training_loss", spy)
    _run_stages(run)
    n = len(seen) // 4
    assert max(seen[:2 * n]) < min(seen[2 * n:])                               # small first, then the full size
    small = Path(json.loads((run.run_dir / "dataset_small.json").read_text())["datasets"][0]["cache_directory"])
    assert small.name.endswith("-64px") and not list(small.glob("*_te.safetensors"))   # captions are cached once
    first, seen[:] = list(seen), []
    _run_stages(pipeline.build_run(desc, vals, data, models, resume=str(run.run_dir / "tiny_lora-000003-state")))
    assert seen == first[3 * n:]


def test_exact_attention_trim_equals_the_masked_window(monkeypatch):
    from training.families.krea2 import attention as A
    q, k, v = (torch.randn(1, 100, h, 16) for h in (4, 2, 2))
    mask = torch.zeros(1, 60, dtype=torch.bool)
    mask[:, :13] = True
    out = {}
    for mult, padded in ((1, False), (64, False), (64, True)):
        monkeypatch.setattr(A, "TRIM_MULTIPLE", mult)
        monkeypatch.setattr(A, "KEEP_PADDED", padded)
        p = A.AttentionParams.create_attention_params_from_mask(40, mask)
        assert p.uniform_seqlen == (None if padded else 53 if mult == 1 else 64)
        out[mult, padded] = A.attention(q, k, v, p)[:, :53]
    assert torch.allclose(out[1, False], out[64, False], atol=1e-6)
    assert torch.allclose(out[1, False], out[64, True], atol=1e-6)
