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
