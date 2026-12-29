"""Fixes and features taken over from the upstream trainer after 9.4: the Muon optimizer, memory on Radeon cards."""
import pytest

torch = pytest.importorskip("torch")

from training.optimizers import MUON_DEFAULT_ARGS, create_optimizer, parse_optimizer_args  # noqa: E402


def _pairs(n=6):
    torch.manual_seed(1)
    shapes = [(8, 64), (64, 8), (8, 64), (64, 8), (4, 32), (32, 32)][:n]
    return [torch.nn.Parameter(torch.randn(s)) for s in shapes]


@pytest.mark.skipif(not hasattr(torch.optim, "Muon"), reason="needs torch.optim.Muon")
def test_batched_muon_is_pytorchs_muon():
    a, b = _pairs(), _pairs()
    ours, label = create_optimizer("muon", a, 1e-3)
    ref = torch.optim.Muon(b, lr=1e-3, **parse_optimizer_args(MUON_DEFAULT_ARGS))
    assert type(ours).__name__ == "BatchedMuon" and label == "muon"
    for step in range(4):
        torch.manual_seed(step)
        for p, q in zip(a, b):
            p.grad = torch.randn_like(p)
            q.grad = p.grad.clone()
        ours.step(), ref.step()
    for p, q in zip(a, b):
        assert torch.allclose(p, q, atol=2e-5)           # bf16 iterations, batched or one by one


def test_muon_takes_groups_other_shapes_and_resumes():
    ps = _pairs(2) + [torch.nn.Parameter(torch.randn(4, 3, 3))]
    opt, _ = create_optimizer("muon", [{"params": ps, "lr": 1e-3}], 1e-3)
    assert type(opt).__name__ == "Muon"                  # a LoKR / convolution shape: the general form
    for p in ps:
        p.grad = torch.randn_like(p)
    before = [p.detach().clone() for p in ps]
    opt.step()
    assert all(not torch.equal(p, q) for p, q in zip(ps, before))
    again, _ = create_optimizer("muon", [{"params": ps, "lr": 1e-3}], 1e-3)
    again.load_state_dict(opt.state_dict())
    assert torch.equal(again.state[ps[0]]["momentum_buffer"], opt.state[ps[0]]["momentum_buffer"])


def test_a_mistyped_muon_argument_stops_the_run():
    with pytest.raises(ValueError, match="could not create muon"):
        create_optimizer("muon", _pairs(), 1e-3, "momentun=0.9")


def test_every_family_offers_muon_and_no_preset_moved_to_it():
    from training import registry
    from training.params import BY_KEY
    assert "muon" in BY_KEY["OPTIMIZER_TYPE"].options and BY_KEY["OPTIMIZER_TYPE"].default == "adamw8bit"
    assert "muon" in registry.get("krea2").optimizers
    for preset in dict(registry.get("krea2").presets).values():
        assert preset.get("OPTIMIZER_TYPE") != "muon"


# ---- expandable memory segments corrupt memory on consumer Radeon cards --------------------------------------------
def test_expandable_segments_stay_off_on_consumer_radeon_cards(monkeypatch, tmp_path):
    from core import hardware
    monkeypatch.delenv("TAGSCRIBER_NO_EXPANDABLE", raising=False)
    monkeypatch.setattr(hardware, "_installed_torch_version", lambda: "2.12.0+rocm7.15")
    assert not hardware.expandable_ok(["gfx1100"]) and not hardware.expandable_ok([])
    assert hardware.expandable_ok(["gfx942"]) and not hardware.expandable_ok(["gfx942", "gfx1201"])
    for i, v in enumerate((0, 90402, 110000)):
        (tmp_path / str(i)).mkdir()
        (tmp_path / str(i) / "properties").write_text(f"simd_count 4\ngfx_target_version {v}\n")
    assert hardware._kfd_archs(str(tmp_path)) == ["gfx942", "gfx1100"]
    monkeypatch.setattr(hardware, "_kfd_archs", lambda: [])
    for f in ("_expose_pip_rocm_sdk", "_select_bitsandbytes_rocm"):
        monkeypatch.setattr(hardware, f, lambda: None)
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    hardware.apply_runtime_env()
    import os
    assert os.environ["PYTORCH_ALLOC_CONF"] == "garbage_collection_threshold:0.8"
    monkeypatch.setattr(hardware, "_installed_torch_version", lambda: "2.12.0+cu130")
    assert hardware.expandable_ok()                      # NVIDIA keeps them


# ---- previews decode in tiles on AMD ---------------------------------------------------------------------------------
def test_the_preview_decode_is_tiled_on_rocm_only(monkeypatch):
    from training.families.krea2 import vae as V

    class Fake(V.AutoencoderKLQwenImage):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.w = torch.nn.Parameter(torch.zeros(1))
            self.z_dim, self.latents_mean, self.latents_std = 2, [0.0, 0.0], [1.0, 1.0]
            self.use_tiling = False
            self.tile_sample_min_height = self.tile_sample_min_width = 256
            self.tile_sample_stride_height = self.tile_sample_stride_width = 192
            self.seen = []

        dtype = torch.float32

        def decode(self, z, return_dict=True):
            self.seen.append((self.use_tiling, self.tile_sample_min_height, self.tile_sample_stride_width))
            return (torch.zeros(1, 3, 1, 8, 8),)

    for rocm, want in ((True, (True, 512, 384)), (False, (False, 256, 192))):
        monkeypatch.setattr(V, "ROCM", rocm)
        v = Fake()
        assert v.decode_to_pixels(torch.zeros(1, 2, 1, 4, 4)).shape == (1, 3, 8, 8)
        assert v.seen == [want] and not v.use_tiling and v.tile_sample_min_height == 256   # its own settings are back


# ---- Adaptive LR: one noisy epoch does not cut the rate, and a rate that failed is not tried again -------------------
# the loss series are the ones Fizgig's own checks replay (checks/test_adaptive_lr_smoothing.py, _ceiling.py)
JITTER = [.1498, .1542, .1445, .1477, .1400, .1383, .1362, .1409, .1384, .1310, .1378, .1360, .1324, .1312, .1370,
          .1240, .1301, .1226, .1236, .1274, .1210, .1273, .1254, .1279, .1194, .1162, .1327, .1181, .1269, .1185]
FAILED_PROBE = [0.2269, 0.2134, 0.2093, 0.2122, 0.2191, 0.2270]
BETTER = [0.199 - 0.004 * i for i in range(14)]


def _replay(losses, lo, hi, state=None, lr=None, first=0):
    from training.adaptive_lr import AdaptiveLR
    net = torch.nn.Linear(4, 4)
    opt = torch.optim.SGD(net.parameters(), lr=lr or (lo * hi) ** 0.5)
    a = AdaptiveLR(lo, hi)
    a.load_state_dict(state)
    lrs = []
    for e, loss in enumerate(losses, start=first):
        a.epoch_boundary(e, loss, net, opt)
        lrs.append(opt.param_groups[0]["lr"])
    return a, lrs


def test_a_jittery_falling_loss_does_not_walk_the_rate_to_min():
    _a, lrs = _replay(JITTER, 1e-4, 8e-4)
    assert min(lrs[:20]) > 1e-4 and max(lrs) > 2.83e-4


def test_a_probe_that_led_to_a_cut_caps_later_probes_also_after_a_resume():
    import json
    a, lrs = _replay(FAILED_PROBE, 2e-4, 4e-4)
    assert lrs[2] == pytest.approx(3.536e-4, rel=1e-3) and lrs[5] == pytest.approx(2e-4)
    assert a.ceiling == pytest.approx(2.828e-4, rel=1e-3)
    state = json.loads(json.dumps(a.state_dict()))
    b, later = _replay(BETTER, 2e-4, 4e-4, state=state, lr=lrs[-1], first=len(FAILED_PROBE))
    assert max(later) == pytest.approx(a.ceiling, rel=1e-3)
    c, up = _replay([0.30 - 0.01 * i for i in range(20)], 2e-4, 4e-4)
    assert c.ceiling is None and max(up) == pytest.approx(4e-4)


def test_the_loss_chart_still_reads_the_adaptive_line(caplog):
    import logging
    from training.progress import _ADAPTIVE_RE
    with caplog.at_level(logging.INFO):
        _replay(FAILED_PROBE, 2e-4, 4e-4)
    lines = [r.getMessage() for r in caplog.records if "[adaptive_lr]" in r.getMessage()]
    assert len(lines) == len(FAILED_PROBE) and all(_ADAPTIVE_RE.search(ln) for ln in lines)
    assert "ceiling 2.83e-04 learned" in lines[-1]


def test_the_real_tiled_decode_gives_the_whole_picture(monkeypatch):
    from training.families.krea2 import vae as V
    torch.manual_seed(0)
    v = V.AutoencoderKLQwenImage(base_dim=8, z_dim=16, dim_mult=[1, 2, 4, 4], num_res_blocks=1, attn_scales=[],
                                 temperal_downsample=[False, True, True], input_channels=3).eval().requires_grad_(False)
    calls = []
    real = v.tiled_decode
    monkeypatch.setattr(v, "tiled_decode", lambda *a, **k: calls.append(1) or real(*a, **k))
    big, small = torch.randn(1, 16, 1, 96, 80), torch.randn(1, 16, 1, 64, 48)
    monkeypatch.setattr(V, "ROCM", False)
    whole, whole_small = v.decode_to_pixels(big), v.decode_to_pixels(small)
    assert not calls
    monkeypatch.setattr(V, "ROCM", True)
    tiled = v.decode_to_pixels(big)
    assert calls == [1] and tiled.shape == whole.shape == (1, 3, 768, 640)
    assert torch.isfinite(tiled).all() and not v.use_tiling
    assert (tiled - whole).abs().mean() < 0.02            # the same picture, not only the same size
    assert torch.equal(v.decode_to_pixels(small), whole_small) and calls == [1]     # 512 px and below: in one piece


# ---- one bad loss or gradient costs that step alone ----------------------------------------------------------------
def test_a_loss_that_is_not_a_number_leaves_the_average():
    from training.train_utils import LossRecorder
    r = LossRecorder()
    for i, x in enumerate((1.0, float("nan"), 3.0)):
        r.add(epoch=0, step=i, loss=x)
    assert r.moving_average == 2.0
    r.add(epoch=1, step=1, loss=5.0)
    assert r.moving_average == 3.0
    gone = LossRecorder()
    gone.add(epoch=0, step=0, loss=float("inf"))
    assert gone.moving_average != gone.moving_average          # a run that has blown up says so, not 0


def test_the_loss_graph_survives_a_bad_step(tmp_path):
    from training.step_log import StepLog, StepReader, read
    log = StepLog(str(tmp_path), "x")
    for i, x in enumerate((1.0, float("nan"), 3.0), 1):
        log.add(i, 1, x)
    log.flush()
    assert [p[2] for p in read(log.path)["points"]] == [1.0, 3.0]
    assert StepReader(log.path).poll() == read(log.path)


def test_a_step_with_bad_gradients_leaves_the_lora_alone(tmp_path, monkeypatch, caplog):
    """Clipping by a nan norm would turn the whole LoRA into nan; the step is skipped and the run goes on."""
    from safetensors.torch import load_file

    import tests.test_training_smoke as smoke
    from training import pipeline
    desc = smoke.register()
    data, models = smoke.make_dataset(str(tmp_path / "scratch")), smoke.write_models(str(tmp_path / "models"))
    real, calls = torch.nn.utils.clip_grad_norm_, []

    def clip(params, limit, *a, **k):
        params = list(params)
        calls.append(1)
        if len(calls) == 2:
            params[0].grad.fill_(float("nan"))
        return real(params, limit, *a, **k)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clip)
    run = pipeline.build_run(desc, smoke._values(tmp_path, SAMPLE_ENABLED=False, SAMPLE_PROMPT=""), data, models)
    with caplog.at_level("WARNING"):
        smoke._run_stages(run)
    assert len(calls) > 3 and "this update is skipped" in caplog.text
    lora = load_file(str(run.run_dir / "tiny_lora.safetensors"))
    assert all(torch.isfinite(v).all() for v in lora.values())
    assert any(v.abs().sum() > 0 for k, v in lora.items() if "lora_up" in k)


def test_steps_that_get_slower_are_reported(caplog):
    from training.train import _SlowSteps
    big, small = torch.zeros(1, 16, 64, 64), torch.zeros(1, 16, 32, 32)
    s = _SlowSteps()
    with caplog.at_level("WARNING"):
        for i in range(40):
            s.step(3.7 if i % 2 else 1.5, big if i % 2 else small)     # two sizes: not a slowdown
        assert not caplog.records
        for _ in range(12):
            s.step(6.5, big)
        assert len(caplog.records) == 1 and "getting slower" in caplog.text
        for _ in range(12):
            s.step(15.0, big)
        assert len(caplog.records) == 2
    ups = _SlowSteps()
    caplog.clear()
    for t in [9.0] * 10 + [3.0] * 30:                                   # a warm-up is not a slowdown
        ups.step(t, big)
    assert not caplog.records


def test_came_runs_at_the_rate_it_is_given_and_is_offered_everywhere():
    from training import registry
    from training.came import CAME
    from training.optimizers import optimizer_lr, owns_its_rate
    p = torch.nn.Parameter(torch.zeros(64, 8))
    opt, label = create_optimizer("came", [p], 5e-5, MUON_DEFAULT_ARGS)     # Muon's leftover args are dropped
    assert isinstance(opt, CAME) and label == "came" and not owns_its_rate(opt) and optimizer_lr(opt) == 5e-5
    p.grad = torch.randn(64, 8)
    opt.step()
    assert p.abs().sum() > 0 and torch.isfinite(p).all()
    opt.param_groups[0]["lr"] = 0.0
    before = p.detach().clone()
    opt.step()
    assert torch.equal(p.detach(), before)
    with pytest.raises(ValueError, match="could not create came"):
        create_optimizer("came", [p], 5e-5, "bettas=1")
    for fam in ("krea2", "qwen_image21", "moss_image", "minimax_h3", "anima", "sdxl"):
        desc = registry.get(fam)
        name, preset = next((n, v) for n, v in desc.presets if "CAME" in n)
        assert "came" in desc.optimizers and desc.presets[0][0] != name
        assert (preset["OPTIMIZER_TYPE"], preset["LEARNING_RATE"], preset["ADAPTIVE_LR"]) == ("came", 5e-5, False)


def test_krea2_vae_keeps_no_frame_cache_for_a_still():
    from training.families.krea2.vae import AutoencoderKLQwenImage
    torch.manual_seed(0)
    vae = AutoencoderKLQwenImage(base_dim=8, z_dim=16, dim_mult=[1, 2, 4, 4], num_res_blocks=1, attn_scales=[],
                                 temperal_downsample=[False, True, True]).eval()
    seen = []
    for part in (vae.encoder, vae.decoder):
        real = part.forward
        part.forward = lambda x, feat_cache=None, feat_idx=[0], real=real: (
            seen.append(feat_cache is None), real(x, feat_cache=feat_cache, feat_idx=feat_idx))[1]
    with torch.no_grad():
        z = vae.encode(torch.rand(1, 3, 1, 32, 32))["latent_dist"].mean
        still = vae.decode(z)["sample"]
        assert seen == [True, True]
        vae.clear_cache()
        vae._conv_idx = [0]                               # the old way, with the cache: the same pixels
        old = vae.decoder(vae.post_quant_conv(z), feat_cache=vae._feat_map, feat_idx=vae._conv_idx).clamp(-1, 1)
        assert torch.equal(still, old)


# ---- TagScribeR's own: spare VRAM instead of computing blocks twice, and the later half of the blocks ----------------
def test_blocks_kept_in_spare_memory_give_the_same_gradients():
    import tests.test_training_krea2 as k2
    from training.families.krea2.model import SingleStreamDiT
    dit = SingleStreamDiT(k2.TINY).float()
    torch.manual_seed(0)
    for p in dit.parameters():
        torch.nn.init.normal_(p, std=0.05)
    dit.enable_gradient_checkpointing(True)
    n, txt = 16, 8
    img = torch.randn(1, n, k2.TINY.channels * k2.TINY.patch ** 2)
    ctx = torch.randn(1, txt, k2.TINY.txtlayers, k2.TINY.txtdim)
    pos, mask = torch.zeros(1, n + txt, 3), torch.ones(1, n + txt, dtype=torch.bool)
    grads, runs = [], []
    real = [b.forward for b in dit.blocks]
    for spare in (0, 256 * dit.KEEP_BYTES, 10 ** 12):                   # none, one block, all of them
        count = [0]
        for b, f in zip(dit.blocks, real):
            b.forward = lambda *a, f=f, **k: (count.__setitem__(0, count[0] + 1), f(*a, **k))[1]
        dit.spare_bytes = spare
        dit.zero_grad()
        dit(img, ctx, torch.tensor([0.4]), pos, mask).square().mean().backward()
        grads.append([p.grad.clone() for p in dit.parameters() if p.grad is not None])
        runs.append(count[0])
    total = len(dit.blocks)
    assert runs == [2 * total, 2 * total - 1, total]                     # kept blocks ran once
    for other in grads[1:]:
        assert all(torch.equal(a, b) for a, b in zip(grads[0], other))


def test_spare_memory_respects_its_limits():
    from training import registry
    from training.families.krea2.model import KREA2_CONFIG, SingleStreamDiT
    with torch.device("meta"):
        dit = SingleStreamDiT(KREA2_CONFIG)
    drv = registry.get("krea2").load_driver()
    assert dit.blocks_to_keep(512) == 0                                  # off unless asked
    assert drv.use_spare_memory(dit, 4 * 1024 ** 3, "fp8") == "" and dit.spare_bytes == 0
    assert "at 256 px" in drv.use_spare_memory(dit, 4 * 1024 ** 3, "bf16")
    small, big = dit.blocks_to_keep(512), dit.blocks_to_keep(4352)
    assert 28 > small > big and small * 512 * dit.KEEP_BYTES <= 4 * 1024 ** 3
    dit.blocks_to_swap = 4
    assert dit.blocks_to_keep(512) == 0


def test_lean_nf4_layers_give_the_same_numbers(monkeypatch):
    bnb = pytest.importorskip("bitsandbytes.functional")
    from training.modules import nf4
    torch.manual_seed(0)
    lin = torch.nn.Linear(16, 24, bias=False)
    lin.weight.requires_grad_(False)
    dense = lin.weight.data.clone()
    monkeypatch.setattr(bnb, "dequantize_nf4", lambda packed, state: dense)      # no GPU in the suite
    lin._is_nf4, lin._nf4_packed, lin._nf4_state = True, None, None
    lin.forward = nf4.nf4_linear_forward_patch.__get__(lin, type(lin))
    out = []
    for lean in (False, True):
        assert nf4.lean_nf4(lin, lean) == 1
        x = torch.randn(2, 5, 16, generator=torch.Generator().manual_seed(3)).requires_grad_()
        y = lin(x)
        y.square().sum().backward()
        out.append((y.detach(), x.grad))
    assert type(y.grad_fn).__name__ == "_LeanNF4Backward"
    assert torch.equal(out[0][0], out[1][0]) and torch.allclose(out[0][1], out[1][1])


def test_the_later_half_and_spare_memory_reach_the_run(tmp_path):
    import json

    import tests.test_training_smoke as smoke
    from training import params as P
    from training import presets, registry
    desc = registry.get("krea2")
    quick = next(v for n, v in desc.presets if "quicker steps" in n)
    vals, _ = presets.apply(quick, P.defaults(), desc)
    assert vals["KREA2_SPARE_VRAM"] is True and vals["KREA2_TRAIN_PART"] == P.KREA2_PARTS[1]
    back, _ = presets.apply(dict(desc.presets)["◆ Quick start (rank 8, adaptive LR)"], vals, desc)
    assert back["KREA2_TRAIN_PART"] == P.KREA2_PARTS[0]                  # another preset trains every block again
    for key in ("KREA2_TRAIN_PART", "KREA2_SPARE_VRAM"):
        assert P.family_shows(P.BY_KEY[key], desc) and not P.family_shows(P.BY_KEY[key], registry.get("sdxl"))
    from training import pipeline
    data = smoke.make_dataset(str(tmp_path / "scratch"))
    models = {f.pref_key: str(tmp_path / "none.safetensors") for f in desc.model_files}
    vals.update(LORA_OUTPUT_DIR=str(tmp_path / "runs"), LORA_NAME="t", SAMPLE_ENABLED=False)
    kw = json.loads((pipeline.build_run(desc, vals, data, models).run_dir / "train_config.json").read_text("utf-8"))["train"]
    assert kw["train_blocks"] == [f"block_{i}" for i in range(14, 28)] and kw["spare_vram"] is True
    vals["FAMILY_SLIDER"] = True
    kw = json.loads((pipeline.build_run(desc, vals, data, models).run_dir / "train_config.json").read_text("utf-8"))["train"]
    assert "train_blocks" not in kw and "spare_vram" not in kw


# ---- VAE memory on AMD ---------------------------------------------------------------------------------------------
def test_large_convolutions_in_bands_give_the_same_picture(monkeypatch):
    import torch.nn.functional as F

    from training.modules import rocm_conv
    plain2, plain3 = F.conv2d, F.conv3d
    calls = []
    monkeypatch.setattr(rocm_conv, "BAND_BYTES", 40_000)
    monkeypatch.setattr(rocm_conv, "_orig", {})
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    assert rocm_conv.install() is False and F.conv2d is plain2               # not a ROCm build of torch (CPU suite)
    try:
        monkeypatch.setattr(F, "conv2d", lambda *a, **k: (calls.append(1), plain2(*a, **k))[1])
        assert rocm_conv.install(force=True)
        torch.manual_seed(0)
        x2, w2 = torch.randn(1, 4, 37, 21, dtype=torch.float64), torch.randn(6, 4, 3, 3, dtype=torch.float64)
        for stride, pad in ((1, 1), (2, 1), (1, 0), (2, (0, 1))):
            calls.clear()
            assert torch.allclose(F.conv2d(x2, w2, None, stride, pad), plain2(x2, w2, None, stride, pad), atol=1e-12)
            assert len(calls) > 1                                            # it really was split
        x3, w3 = torch.randn(1, 4, 2, 25, 17, dtype=torch.float64), torch.randn(5, 4, 1, 3, 3, dtype=torch.float64)
        assert torch.allclose(F.conv3d(x3, w3, None, 1, (0, 1, 1)), plain3(x3, w3, None, 1, (0, 1, 1)), atol=1e-12)
    finally:
        F.conv2d, F.conv3d = plain2, plain3


def test_the_latent_cache_hands_memory_back_on_amd_only(monkeypatch):
    from training import cache
    freed = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: freed.append(1))
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    cache.release_between_pictures()
    assert not freed
    monkeypatch.setattr(torch.version, "hip", "7.1", raising=False)
    cache.release_between_pictures()
    assert freed == [1]


def test_only_kept_blocks_use_the_lean_nf4_form():
    from training.families.krea2.model import SingleStreamDiT
    dit = SingleStreamDiT.__new__(SingleStreamDiT)
    torch.nn.Module.__init__(dit)
    dit.blocks = torch.nn.ModuleList(torch.nn.Sequential(torch.nn.Linear(4, 4)) for _ in range(4))
    for b in dit.blocks:
        b[0]._is_nf4 = True
    dit.blocks_to_swap, dit._lean_from = 0, None
    lean = lambda: [bool(getattr(b[0], "_nf4_lean", False)) for b in dit.blocks]  # noqa: E731
    dit.spare_bytes = 0
    assert dit._keep_from(100) == 4 and lean() == [False] * 4
    dit.spare_bytes = 2 * 100 * dit.KEEP_BYTES
    assert dit._keep_from(100) == 2 and lean() == [False, False, True, True]
    assert dit._keep_from(200) == 3 and lean() == [False, False, False, True]      # a larger picture keeps fewer
    dit.spare_bytes = 0
    assert dit._keep_from(100) == 4 and lean() == [False] * 4


def test_the_krea2_text_encoder_is_dropped_without_a_copy():
    from training.families.krea2 import embedder as E
    cls = next(c for c in vars(E).values() if isinstance(c, type) and "unload" in vars(c))
    enc = cls.__new__(cls)
    if isinstance(enc, torch.nn.Module):
        torch.nn.Module.__init__(enc)
    model = torch.nn.Linear(4, 4)
    enc.model = model
    enc.unload()
    assert model.weight.device.type == "meta" and not hasattr(enc, "model")
