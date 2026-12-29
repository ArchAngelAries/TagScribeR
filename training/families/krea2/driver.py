# Ported from Fizgig (https://github.com/shootthesound/Fizgig) src/fizgig/krea2/trainer.py (compute_loss,
# load_dit_for_training, encode_sample_prompts, sample_previews_on_dit), krea2/caching.py and krea2/sampling.py.
# Copyright 2026 Peter Neill. Licensed under the Apache License, Version 2.0 (see THIRD_PARTY_NOTICES.md).
# Changes for TagScribeR: Fizgig has no FamilyDriver for Krea 2 - this class puts its Krea 2 code behind the family
# interface (loading, quantisation and the LoRA come from the generic layer; the objective, conditioning and sampler
# are Fizgig's). Brought level with Fizgig 7.0.1 krea2/driver.py (commit 1c8ec88): the loss in the original's bf16
# dtype order under autocast, one caption per forward when caching, bf16 INT8 scales, other trainers' LoRA names;
# compile decided by the shared loop on the empty card (compile_plan, Krea 2's own rule) and applied after the LoRA.
# Slider hooks from Fizgig 7.0.1 krea2/driver.py (loss_at's diff_ref weighting, noise_latents, predict); noise_latents
# returns "t" as a float (the bf16 tensor rides as "tt").
"""Krea 2 driver for the training family layer (training/driver.py).

* conditioning: Qwen3-VL-4B, 12 hidden-state layers -> {"hidden_states": (512, 12, 2560), "attention_mask": (512,)}
  stored at a FIXED shape (as Fizgig's cache does, ~30 MB per caption), so items stack into batches; the loss drops
  the interior padding per sample (sampling.gather_valid_text) and masks what is left
* latents: Qwen-Image VAE (16 ch, /8), normalised with the VAE's latents_mean / std, (16, h, w)
* training: flow matching, x_t = (1 - t) x0 + t noise, target = noise - x0, logit-normal t with the resolution-
  dependent shift and an optional [min_t, max_t] window (sampling.sample_krea2_timesteps)
* sliders: image pairs weight each token's error by how much the poles differ there (training_loss diff_ref); prompt
  pairs go through noise_latents / predict
* sampling: Euler with the shifted schedule, optional CFG; the Turbo LoRA's schedule pins mu = 1.15
* LoRA: every Linear of the DiT (264); only the 28 main blocks' Linears are quantised (INT8 / NF4)
"""
import logging
import re

import numpy as np
import torch
import torch.nn.functional as F

from training.driver import Block, BlockGroup, FamilyDriver
from training.families.krea2 import sampling as S

logger = logging.getLogger(__name__)

_BLOCK_MODULES = ("attn.wq", "attn.wk", "attn.wv", "attn.gate", "attn.wo", "mlp.gate", "mlp.up", "mlp.down")
# Everything outside the main blocks (Fizgig: LoRA wraps every Linear of the DiT, krea2/trainer.py
# load_dit_for_training -> create_network(None, "lora_unet", ...))
_IO_IN = ("first", "tmlp.0", "tmlp.2", "tproj.1", "txtmlp.1", "txtmlp.3")
_IO_OUT = ("last.linear",)
_TXT_BLOCKS = {"layerwise": "txtfusion.layerwise_blocks", "refiner": "txtfusion.refiner_blocks"}


class Krea2Driver(FamilyDriver):

    _compile_requested = False      # set by compile_plan: the cuDNN switch in after_epoch stands down
    warmup_note = True             # Fizgig krea2/trainer.py: the [warm-up] console note in epochs 1 and 2

    def compile_targets(self, dit):
        return dit.blocks

    def use_spare_memory(self, dit, spare_bytes, precision=""):
        if precision == "fp8" or dit.blocks_to_swap:
            return ""                  # an fp8 layer would hold its unpacked weight; swapped blocks have none to spare
        if precision == "nf4":
            from training.modules.nf4 import lean_nf4
            lean_nf4(dit)
        dit.spare_bytes = max(0, int(spare_bytes))
        n = {side: dit.blocks_to_keep((side // 16) ** 2 + 256) for side in (256, 512, 1024)}
        return ", ".join(f"{k} at {side} px" for side, k in n.items()) + f" of {len(dit.blocks)} blocks"

    def compile_blocks(self, dit, boundary="inside", blocks_to_swap=0, precision=""):
        from training.compile import is_rocm
        from training.families.krea2 import attention
        n = super().compile_blocks(dit, boundary, blocks_to_swap, precision)
        attention.KEEP_PADDED = bool(n) and is_rocm()
        return n

    def compile_plan(self, mode, total_steps, precision, blocks_to_swap, mp=0.25, batch=1):
        """Krea 2's own measured rule (training/compile.py should_compile / compile_boundary, Fizgig
        utils/capabilities.py): its compiled-memory figures place the checkpoint inside the graph where it fits and
        outside where it does not."""
        from training import compile as C
        if mode == "auto":
            do, why = C.should_compile(total_steps, precision, blocks_to_swap, mp=mp, batch=batch)
            do = "inside" if do is True else do
        elif mode == "outside":
            do, why = "outside", ""
        else:
            do = C.compile_boundary(precision, mp=mp, batch=batch)
            why = ("on: inside-the-graph won't fit at this token load - compiling with the checkpoint OUTSIDE the "
                   "region instead." if do == "outside" else "")
        self._compile_requested = bool(do)
        return do, why

    def optimizer_params(self, net, optimizer_type, lr, optimizer_args):
        """Automagic v3 keeps one rate per parameter GROUP, so the LoRA is split by module family (txtfusion / attn / mlp /
        io), each finding its own rate instead of one compromise for all 264 modules, and its sign window is 16: the
        8-step default reads Krea 2's per-step gradient noise as overshoot (batch one, logit-normal timesteps across
        the full range, bucketed resolutions - consecutive steps are genuinely different problems). Fizgig
        krea2/trainer.py:2559-2587 (Peter, 17 Sep 2026). An explicit polarity_history in Optimizer Args wins."""
        if str(optimizer_type or "").lower() != "automagic3":
            return super().optimizer_params(net, optimizer_type, lr, optimizer_args)
        from training.lora import TRAINABLE
        from training.optimizers import family_groups
        items = [("lora_unet_" + self.lora_key_name(full).replace(".", "_"),
                  [p for p in w.adapters[TRAINABLE].parameters() if p.requires_grad])
                 for full, w in net.wrapped.items() if TRAINABLE in w.adapters]
        groups, counts = family_groups(items, lr)
        if "polarity_history" not in (optimizer_args or ""):
            optimizer_args = ((optimizer_args or "") + " polarity_history=16").strip()
            logger.info("[optimizer] Automagic v3: sign window 16 (this family's default - the 8-step window reads "
                        "Krea 2's per-step gradient noise as overshoot). Set polarity_history in Optimizer Args to "
                        "override.")
        return (groups or net.parameters()), optimizer_args, counts

    def after_epoch(self, epoch, steps_remaining):
        """Attention backend: cuDNN's kernel is ~6% faster per step but costs ~1.3 s per distinct sequence shape to plan,
        so it only wins on runs long enough to amortise that. After a full epoch every shape the dataset produces has
        been seen. SUPPRESSED when compile was asked for: flipping the backend mid-run changes the branch every compiled
        block traced (Fizgig krea2/trainer.py:3321-3335)."""
        if self._compile_requested:
            return
        from training.modules.sdpa import consider_training_backend
        switch = consider_training_backend(steps_remaining)
        if switch:
            n_shapes, needed = switch
            logger.info(f"[attention] switching to the cuDNN backend for the rest of the run - {n_shapes} distinct "
                        f"sequence shape(s), which pays back within {needed} steps and this run has more left. "
                        f"Expect a slower first pass over each shape while it plans, then ~6% faster steps.")

    # Every cached caption has the same shape (512 padded tokens + mask), so a bucket's items stack into a batch
    # (Fizgig trains Krea 2 at dataset batch size > 1 the same way; its VRAM is +2.4 GB per extra image).
    supports_batching = True

    # INT8 scales computed in bf16, exactly as the original trainer's apply_int8_training quantises Krea 2 (Fizgig
    # 7.0.1 krea2/driver.py): a run starts from the same INT8 weights as a Fizgig Krea 2 run
    int8_fp32_scales = False

    # ---- models ---------------------------------------------------------------------------------
    def load_dit(self, path, device):
        from training.families.krea2.model import load_krea2_dit
        return load_krea2_dit(path, device=device).eval().requires_grad_(False)

    def max_blocks_to_swap(self, dit=None):
        return len(dit.blocks) - 2 if dit is not None else self.description.n_blocks - 2

    def enable_block_swap(self, dit, num_blocks, device, supports_backward=True):
        dit.enable_block_swap(num_blocks, device, supports_backward)
        dit.move_to_device_except_swap_blocks(device)

    def block_swap_mode(self, dit, inference):
        if inference:
            dit.switch_block_swap_for_inference()
        else:
            dit.switch_block_swap_for_training()

    def load_vae(self, path, device):
        from training.families.krea2.vae_loader import load_vae
        return load_vae(path, input_channels=3, device=device).eval().requires_grad_(False)

    def load_text_encoder(self, path, device):
        """Qwen3-VL-4B as Fizgig loads it: bf16, or the fp8_scaled file with its language Linears kept fp8 (no
        expansion to bf16 at load)."""
        from training.families.krea2.embedder import Krea2TextEncoder
        return Krea2TextEncoder(path, device=torch.device(device))

    def unload_text_encoder(self, te):
        te.unload()

    def enable_gradient_checkpointing(self, dit, on=True):
        dit.enable_gradient_checkpointing(on)

    # ---- encoding -------------------------------------------------------------------------------
    @torch.no_grad()
    def encode_images(self, vae, images):
        """Fizgig krea2/caching.py encode_and_save_latents: pixels in [-1, 1] -> the VAE's mode, normalised."""
        x = torch.stack([torch.from_numpy(np.ascontiguousarray(a[..., :3])) for a in images])
        x = x.permute(0, 3, 1, 2).unsqueeze(2) / 127.5 - 1.0                  # (B, 3, 1, H, W)
        z = vae.encode_pixels_to_latents(x.to(vae.device, dtype=vae.dtype))   # (B, 16, 1, h, w)
        return [lat.squeeze(1).to(torch.bfloat16).cpu() for lat in z]

    @torch.no_grad()
    def encode_text(self, te, captions):
        """One caption per forward, as Fizgig 7.0.1 (krea2/driver.py): a batched forward rounds a bf16 step or two
        differently, so a caption's conditioning would depend on which captions shared its batch."""
        out = []
        for cap in captions:
            hiddens, mask = te.encode([cap])
            out.append({"hidden_states": hiddens[0].to(torch.bfloat16).cpu(), "attention_mask": mask[0].cpu()})
        return out

    # ---- training -------------------------------------------------------------------------------
    _PATCH = 2              # Krea 2's DiT patch (Fizgig noise_latents hard-codes it too: it gets no model)

    @staticmethod
    def _draw(latents, generator, patch, min_t, max_t):
        """The noise (CPU fp32), then t: Fizgig's RNG order (krea2/driver.py training_loss / noise_latents)."""
        bsz = latents.shape[0]
        noise = torch.randn(latents.shape, generator=generator)
        n_tokens = (latents.shape[-2] // patch) * (latents.shape[-1] // patch)
        t = S.sample_krea2_timesteps(bsz, n_tokens, "cpu", min_timestep=min_t, max_timestep=max_t, generator=generator)
        return noise, t

    @staticmethod
    def _mix(latents, noise, t):
        """The original compute_loss's mix in its dtype order: latent, noise and t in bf16. -> (x0, noise, t, x_t)."""
        bf = torch.bfloat16
        x0 = latents.to(dtype=bf)
        noise = noise.to(device=latents.device, dtype=bf)
        t_bf = t.to(latents.device).to(bf)
        t4 = t_bf.view(-1, 1, 1, 1)
        return x0, noise, t_bf, (1.0 - t4) * x0 + t4 * noise

    def _forward(self, dit, noised, t_bf, cond):
        """The DiT's velocity tokens (B, N, 16 * patch^2) for a noised latent at t (B,), under bf16 autocast (Fizgig
        7.0.1 krea2/driver.py _forward)."""
        device = noised.device
        txt, txtmask = self._text(cond, device)
        img_tokens, pos, mask = S.prepare(noised, txt.shape[1], dit.config.patch, txtmask)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            return dit(img=img_tokens, context=txt, t=t_bf, pos=pos, mask=mask)

    def training_loss(self, dit, latents, cond, generator, *, min_t=0.0, max_t=1.0, refs=None, diff_ref=None,
                      diff_weight=0.0):
        """Fizgig krea2/trainer.py compute_loss. latents (B, 16, h, w); cond: hidden_states (B, 512, 12, 2560) and
        attention_mask (B, 512) as cached. diff_ref / diff_weight: an image-pair slider's other pole (loss_at)."""
        if refs:
            raise RuntimeError("Krea 2 has no edit / reference training in this port")
        patch = dit.config.patch
        noise, t = self._draw(latents, generator, patch, min_t, max_t)
        # Fizgig 7.0.1 krea2/driver.py loss_at: the original compute_loss's arithmetic in its dtype order - latent,
        # noise and t in bf16, the mix and the target in bf16, the DiT under bf16 autocast, the MSE in fp32
        x0, noise, t_bf, noised = self._mix(latents, noise, t)
        target = S.patchify(noise - x0, patch)                                 # flow-matching velocity, bf16
        pred = self._forward(dit, noised, t_bf, cond)
        if diff_ref is not None and diff_weight > 0.0:
            # Fizgig 7.0.1 krea2/driver.py loss_at, image-pair sliders: each token's error weighted by how much the
            # two poles differ there (r = d / mean d, capped at 8, mixed in by diff_weight, renormalised to mean 1)
            d = S.patchify((x0 - diff_ref.to(device=x0.device, dtype=torch.bfloat16)).abs(), patch)
            d = d.float().mean(dim=-1)
            dm = d.mean(dim=1, keepdim=True)
            r = (d / dm.clamp_min(1e-8)).clamp(max=8.0)
            w = (1.0 - float(diff_weight)) + float(diff_weight) * r
            w = w / w.mean(dim=1, keepdim=True).clamp_min(1e-8)
            w = torch.where(dm > 1e-6, w, torch.ones_like(w))      # identical pair: uniform, never all-zero
            se = (pred.float() - target.float()).pow(2).mean(dim=-1)
            loss = (se * w).mean()
        else:
            loss = F.mse_loss(pred.float(), target.float())
        return loss, {"t": float(t_bf.float().mean())}

    # ---- prompt-pair sliders (Fizgig 7.0.1 krea2/driver.py noise_latents / predict) -----------------------------
    def noise_latents(self, latents, generator, *, min_t=0.0, max_t=1.0):
        """A noised practice latent drawn as training_loss draws one (noise, then t), mixed in bf16."""
        noise, t = self._draw(latents, generator, self._PATCH, min_t, max_t)
        _x0, _noise, t_bf, noised = self._mix(latents, noise, t)
        return {"xt": noised, "tt": t_bf, "t": float(t_bf.float().mean())}

    def predict(self, dit, state, cond):
        """The DiT's velocity tokens at a noise_latents() state (the space of training_loss's patchified target)."""
        return self._forward(dit, state["xt"], state["tt"], cond)

    # ---- sampling -------------------------------------------------------------------------------
    @torch.no_grad()
    def initial_noise(self, seed, width, height):
        return S.initial_noise(seed, S.roundup(width, 16, "width"), S.roundup(height, 16, "height"))

    @staticmethod
    def _text(cond, device):
        """One caption's conditioning (unbatched, as the preview loop holds it) -> gathered, batched tensors."""
        h, m = cond["hidden_states"], cond["attention_mask"]
        if h.dim() == 3:
            h, m = h[None], m[None]
        return S.gather_valid_text(h.to(device=device, dtype=torch.bfloat16), m.to(device))

    @torch.no_grad()
    def generate(self, dit, cond, width, height, *, steps, seed, cfg=1.0, neg_cond=None, sigmas=None, options=(),
                 noise=None, on_step=None, refs=None):
        device = next(dit.parameters()).device
        txt, txtmask = self._text(cond, device)
        untxt = untxtmask = None
        if neg_cond is not None and cfg > 1.0:
            untxt, untxtmask = self._text(neg_cond, device)
        mu = dict(options).get("mu")            # the Turbo LoRA's pinned schedule shift; None = from the resolution
        return S.sample_latents(dit, txt, txtmask, untxt=untxt, untxtmask=untxtmask, device=device, width=width,
                               height=height, steps=steps, cfg_scale=cfg, seed=seed, mu=mu, noise=noise,
                               on_step=on_step)

    @torch.no_grad()
    def decode(self, vae, latents, width, height):
        from PIL import Image
        px = vae.decode_to_pixels(latents.to(vae.device))[0]                   # (3, H, W) in [0, 1]
        return Image.fromarray((px * 255.0).permute(1, 2, 0).cpu().float().numpy().round().astype(np.uint8))

    # ---- full fine-tune (training/ft.py) ------------------------------------------------------------
    def ft_spec(self, dit):
        # Fizgig 8.7.3 krea2/driver.py:40-47: the original's component windows (balanced: attention ~30% of a block,
        # the MLP split in its three matrices), text fusion trained throughout, and its measured NF4-trunk planner
        # calibration
        from training.ft import FTSpec
        return FTSpec(blocks="blocks", components=("attn", "mlp.gate", "mlp.up", "mlp.down"),
                      always_on=("txtfusion",), overhead_gb=9.5, trunk_gb_per_block=0.217,
                      stream_base_gb=3.2,      # measured 30 Sep: 2.7 GB worst window (12 GB card) + 0.5 slack
                      calib_mp=0.25, act_gb_per_mp=3.2)   # 0.25 -> 0.98 MP measured +2.2 GB (3.0 GB/MP)

    # ---- LoRA and the block map -------------------------------------------------------------------
    def block_map(self, dit=None):
        """Main blocks, the text-fusion stack and the input / output layers - every Linear of the model (the LoRA is
        all-Linear). With `dit`, only modules it has."""
        names = {n for n, _ in dit.named_modules()} if dit is not None else None

        def keep(mods):
            return [m for m in mods if names is None or m in names]
        n_main = len(dit.blocks) if dit is not None else self.description.n_blocks
        main = [Block(f"block_{i}", f"Block {i}", keep([f"blocks.{i}.{m}" for m in _BLOCK_MODULES]))
                for i in range(n_main)]
        fusion = []
        for kind, prefix in _TXT_BLOCKS.items():
            for i in range(2):
                fusion.append(Block(f"txtfusion_{kind}_{i}", f"{kind.capitalize()} block {i + 1}",
                                    keep([f"{prefix}.{i}.{m}" for m in _BLOCK_MODULES])))
            if kind == "layerwise":
                fusion.append(Block("txtfusion_projector", "Layer projector", keep(["txtfusion.projector"])))
        return [BlockGroup("Main blocks", main), BlockGroup("Text fusion", fusion),
                BlockGroup("Input / output", [Block("io_in", "Input embedders", keep(list(_IO_IN))),
                                              Block("io_out", "Output layer", keep(list(_IO_OUT)))])]

    # diffusers naming (OneTrainer, AI-Toolkit, diffusers exports) -> Krea 2's own, on flattened names (Fizgig
    # krea2/driver.py _ALIASES, restored in 6.8.2; the table of networks.lora._KREA2_DIFFUSERS_RENAMES, Fizgig #50)
    _ALIASES = ((r"^transformer_blocks_(\d+)_", r"blocks_\1_"), (r"^text_fusion_", "txtfusion_"),
                (r"_attn_to_out_0$", "_attn_wo"), (r"_attn_to_gate$", "_attn_gate"), (r"_attn_to_q$", "_attn_wq"),
                (r"_attn_to_k$", "_attn_wk"), (r"_attn_to_v$", "_attn_wv"), (r"_ff_up$", "_mlp_up"),
                (r"_ff_gate$", "_mlp_gate"), (r"_ff_down$", "_mlp_down"), (r"^img_in$", "first"),
                (r"^final_layer_linear$", "last_linear"), (r"^txt_in_linear_1$", "txtmlp_1"),
                (r"^txt_in_linear_2$", "txtmlp_3"), (r"^time_embed_linear_1$", "tmlp_0"),
                (r"^time_embed_linear_2$", "tmlp_2"), (r"^time_mod_proj$", "tproj_1"))

    def alias_flat(self, flat):
        out = flat
        for pat, new in self._ALIASES:
            out = re.sub(pat, new, out)
        return out if out != flat else None

    def quant_target_names(self, dit):
        """Fizgig quantises only `blocks.` minus mod. / norm / txtfusion (krea2/utils.py KREA2_FP8_OPTIMIZATION_*):
        the main blocks' Linears. The text-fusion stack, embedders and output layer stay bf16."""
        return [m for b in self.block_map(dit)[0].blocks for m in b.modules]
