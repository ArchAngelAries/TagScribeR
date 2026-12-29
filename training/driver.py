# Ported from Fizgig (https://github.com/shootthesound/Fizgig) src/fizgig/families/driver.py
# Copyright 2026 Peter Neill. Licensed under the Apache License, Version 2.0 (see THIRD_PARTY_NOTICES.md).
# Changes for TagScribeR: `configure` (driver options) and `lora_key_name` (kohya key names that differ from module
# paths, SDXL), `supports_batching` (batch size > 1 for fixed-length conditioning, e.g. SDXL), Conv2d LoRA
# targets (lora_target_names may name Conv2d modules; training/lora.py wraps both) and `quant_target_names` (a family
# whose LoRA covers more Linears than it quantises, e.g. Krea 2) `optimizer_params` (Krea 2's Automagic v3 groups) and
# `prepare_training` / `after_epoch` (a last model transform before the first step; Krea 2's attention-backend switch).
# Brought level with Fizgig 7.0.1 (commit 1c8ec88), defaults unchanged in behaviour: `options` / `set_options`,
# `batch_cond`, `step_policy`, `after_optimizer_step`, `run_metadata`, `frozen_file_added`, `park_for` / `unpark`,
# `save_preview`, `plan_run`, `auto_uncompiled_precision`, `load_planned` (+ `loads_quantized`, `int8_fp32_scales`), `alias_flat`,
# `compile_targets` / `compile_blocks` / `compile_plan` (shared torch.compile, decided on the empty card),
# `park_for_preview` / `load_preview_checkpoint` / `unpark_after_preview` (previews on a preview checkpoint),
# `convert_lora_state_dict`; Fizgig 8.0.3's `practice_latent` (a prompt slider's practice item, the default being what
# train.py used to inline); Fizgig 8.7.3's fine-tune hooks `ft_spec` / `ft_backend` / `ft_card_plan` / `ft_cycle` /
# `ft_source_unfit` / `install_ft_streamer` (training/ft.py). Not yet (they arrive with their features): clips,
# legacy state order, `cache_stage`.
"""FamilyDriver: the one interface a new model family implements.

The generic code - caching, training, previews, the LoRA layer and the Train tab - talks to a family ONLY through
its FamilyDescription (facts) and its FamilyDriver (model code). A new family is: a description + a driver + its
model package. Nothing else changes to add it.

Conventions every driver follows:
* Latents are (C, h, w) tensors in the family's normalised space (what the model is trained on).
* Conditioning is a dict of tensors per caption, keys chosen by the driver; the generic cache stores it as-is
  and hands the same dict back (batched, leading dim = batch size) to training_loss / generate.
* Images in and out are uint8 RGB numpy arrays (H, W, 3) / PIL images.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Block:
    """One block of a model's LoRA map: a stable id (used in presets, sidecars and saved states), a display label
    in the model's own terms, and the dotted names (relative to the DiT) of the Linears it covers."""
    id: str
    label: str
    modules: list = field(default_factory=list)


@dataclass
class BlockGroup:
    """A named section of blocks (e.g. "Double blocks", "Text fusion", "Refiner", SDXL's "Input blocks")."""
    label: str
    blocks: list = field(default_factory=list)


class FamilyDriver:
    """Subclass per family. `description` is the family's FamilyDescription."""

    description = None

    def configure(self, **options) -> None:
        """Family-specific run options (train_family's `driver_options`, e.g. SDXL's min-SNR gamma), applied once
        right after the driver is created. The default ignores them; a family that offers options overrides this."""

    # ---- family training options (Fizgig's --family_option KEY=VALUE) -----------------------------------------
    options = {}

    def set_options(self, options: dict) -> None:
        """The run's family option pairs, before the dataset is built (an option may shape it). TagScribeR's typed
        options from training/params.py DRIVER_OPTIONS go to configure() instead."""
        self.options = dict(options)

    def optimizer_params(self, net, optimizer_type: str, lr: float, optimizer_args: str):
        """(params or param groups, optimizer args, {group: module count}) for create_optimizer. The default is the
        flat parameter list and the user's args. A family whose optimizer wants structure (Krea 2: Automagic v3 keeps
        one rate per group and Fizgig splits the LoRA by module family) overrides this."""
        return net.parameters(), optimizer_args, {}

    def prepare_training(self, dit, net, *, precision: str, blocks_to_swap: int, total_steps: int, megapixels: float,
                         batch_size: int) -> None:
        """Called once the model, every frozen adapter and the trainable adapter are in place, before the first step: the
        family's last chance to transform the model (torch.compile, if asked for, runs right after it). total_steps
        = items x epochs; megapixels = the largest bucket in use. The default does nothing."""

    def after_epoch(self, epoch: int, steps_remaining: int) -> None:
        """Called at every epoch boundary (Krea 2: the cuDNN attention switch). The default does nothing."""

    def after_optimizer_step(self) -> None:
        """Called after every optimizer step (Fizgig: the H3 adapter-relative LR ramp reads the adapter's new size)."""

    def run_metadata(self) -> dict:
        """Extra ss_* keys this run's family options put in every saved LoRA. Default: none."""
        return {}

    def step_policy(self, batch: dict, epoch: int) -> tuple:
        """(skip, lr_multiplier) for this item's step in 1-based `epoch`: skip = no forward, no loss, no record; the
        multiplier scales the optimizer LR for the step, averaged over an accumulation window. Default: (False, 1.0)."""
        return False, 1.0

    def batch_cond(self, batch: dict, device) -> dict:
        """The conditioning dict training_loss gets for one loaded item: the cached `cond__` entries, batched. A
        family that keeps its own cache layout maps its keys here."""
        return {k[len("cond__"):]: v.to(device) for k, v in batch.items() if k.startswith("cond__")}

    def frozen_file_added(self, dit, path: str, strength: float, role: str) -> int:
        """A frozen LoRA file (role "adapter", "context" or "speed") has been added to the family LoRA. A family whose
        LoRAs carry weights the family LoRA cannot wrap applies them here and returns how many it applied (so a file
        that matched nothing at all can be told from one that only had such weights). Default: nothing, 0."""
        return 0

    # ---- room beside the training model (preview decode) -----------------------------------------------
    def park_for(self, dit, device, need_gb, purpose: str):
        """Make `need_gb` free next to the resident training model (None = the driver's own figure for a preview
        decode). None (the default) = the shared rule (small cards park the whole model on CPU for a decode);
        anything else is a token for unpark, the driver having done (or decided against) its own park."""
        return None

    def unpark(self, dit, device, token) -> None:
        """Undo park_for."""

    def save_preview(self, result, path: str) -> list:
        """Write one decoded preview at `path` and return the files written. Default: the PNG."""
        result.save(path)
        return [path]

    # ---- training previews on the preview checkpoint (descriptions with train_preview_checkpoint) ------------
    def park_for_preview(self, dit, device):
        """Free VRAM on the training model for the preview checkpoint; returns a token for unpark_after_preview."""
        raise NotImplementedError

    def load_preview_checkpoint(self, path, device, int8=False):
        """The preview checkpoint, frozen, ready to render beside the parked training model -> (model, swapped
        blocks)."""
        raise NotImplementedError

    def unpark_after_preview(self, dit, device, token) -> None:
        """Put the training model back exactly as training had it."""
        raise NotImplementedError

    # ---- torch.compile (descriptions with compiles=True) ------------------------------------------------
    def compile_targets(self, dit):
        """The ModuleList of transformer blocks torch.compile replaces in place. The model's forward must call a
        block that has `_handles_checkpointing` directly, without its own checkpoint."""
        raise NotImplementedError

    def use_spare_memory(self, dit, spare_bytes: int, precision: str = "") -> str:
        """Let blocks keep their activations in `spare_bytes` of VRAM instead of being computed twice. Returns what the
        log should say, "" when this family cannot (the default)."""
        return ""

    def compile_blocks(self, dit, boundary: str = "inside", blocks_to_swap: int = 0, precision: str = "") -> int:
        """torch.compile the transformer blocks, in place, after every adapter has patched the forwards. `boundary`
        places the gradient checkpoint inside or outside the compiled region. Refuses (logs, runs eager) what it
        cannot compile: block swap, no triton, no host C compiler, fp8 on a GPU without fp8 kernels."""
        from training.compile import compile_blocks
        return compile_blocks(dit, blocks_to_swap, fp8_scaled=precision == "fp8", boundary=boundary,
                              blocks=self.compile_targets(dit), fullgraph=self.description.compile_fullgraph)

    def compile_plan(self, mode: str, total_steps: int, precision: str, blocks_to_swap: int, mp: float = 0.25,
                     batch: int = 1) -> tuple:
        """(False | "inside" | "outside", why) for Compile Blocks `mode` ("auto" / "on" / "outside"), decided on the
        empty card. On always compiles, at the description's boundary; Auto compiles once the run is longer than the
        description's measured payback for this base precision, and never where the machine cannot."""
        d = self.description
        if mode == "outside":
            return "outside", ""
        if mode != "auto":
            b, why = self._compile_fit(precision, mp, d.compile_boundary)
            if not b:                       # On still compiles: the leanest boundary, with a warning
                return "outside", ("on: " + why.replace(" - running uncompiled", "") +
                                   " - compiling with the checkpoint outside the graph anyway (it may run out of "
                                   "memory; Off or Auto avoid that)")
            return b, (why if b != d.compile_boundary else "")
        from training.compile import compile_blocker
        blocked = compile_blocker(blocks_to_swap)
        if blocked:
            return False, blocked
        pay = (d.compile_payback_steps or {}).get(precision)
        if not pay:
            return False, (f"not measured for the {precision.upper()} base on {d.display_name}; Compile Blocks On "
                           "still compiles")
        if total_steps < pay:
            return False, (f"{total_steps} steps on the {precision.upper()} path - compile pays back after ~{pay}, "
                           "so this run is quicker uncompiled")
        b, fit = self._compile_fit(precision, mp, d.compile_boundary)
        if not b:
            return False, fit
        return b, (f"{total_steps} steps on the {precision.upper()} path - compile pays back within ~{pay} steps and "
                   f"this run is longer" + (f"; {fit}" if fit else ""))

    def _compile_fit(self, precision, mp, preferred):
        """(boundary, why) by the description's measured compiled peaks (compile_memory) against free VRAM: the
        preferred boundary if it fits, else the checkpoint outside the graph, else (False, why). A family without
        compiled figures keeps its boundary."""
        mem = (self.description.compile_memory or {}).get(precision)
        if not mem:
            return preferred, ""
        from training.quant import _peak, free_vram_gb
        budget = free_vram_gb() - 1.5
        order = [preferred] + [b for b in ("inside", "outside") if b != preferred]
        for b in order:
            if b in mem and _peak((mem[b], 0.0), mp) <= budget:
                return b, ("" if b == preferred else
                           f"the checkpoint goes {b} the compiled region ({_peak((mem[b], 0.0), mp):.1f} GB at "
                           f"{mp:.2f} MP, measured)")
        need = min(_peak((v, 0.0), mp) for v in mem.values())
        return False, (f"compiled it needs ~{need:.1f} GB at {mp:.2f} MP and {budget + 1.5:.1f} GB is free - running "
                       f"uncompiled")

    # ---- the base model's plan and load (optional) ---------------------------------------------------
    int8_fp32_scales = True           # False: INT8 scales computed in bf16 (Krea 2's original trainer)
    loads_quantized = False           # True: the file already is the base precision - load it, no quantise, no swap

    def plan_run(self, precision: str, blocks_to_swap: int, *, run: dict) -> Optional[tuple]:
        """The family's own Auto plan, or None for the shared one (quant.plan over the description's train_memory).
        Called when the precision is "auto" or the swap is -1; `run` carries what the plan may weigh. Returns
        (precision, blocks_to_swap, why)."""
        return None

    def auto_uncompiled_precision(self, dit_path: str, precision: str) -> Optional[str]:
        """A precision that beats Auto's pick when this run is not compiled, or None. Klein: its INT8 base is slower
        than BFL's fp8 file uncompiled, so an fp8 file trains as it is."""
        return None

    def load_planned(self, path, device, precision: str, blocks_to_swap: int) -> Optional[tuple]:
        """Load the base at `precision` with `blocks_to_swap` streamed, the driver's own way - (dit, swapped) - or
        None for the shared load (quant.load_base: load_dit, quantise, enable_block_swap)."""
        return None

    def trainable_blocks(self):
        """Block ids (driver.block_map) the trainable adapter covers; None = every target. A family with block
        targeting (Klein's Model Area) returns its configured selection."""
        return None

    # ---- models ---------------------------------------------------------------------------------
    def load_dit(self, path: str, device):
        """The diffusion transformer in bf16, frozen, ready for LoRA wrapping (gradient checkpointing available).
        INT8 / NF4 are applied afterwards by families/quant.py to the block map's Linears; the driver only loads."""
        raise NotImplementedError

    # ---- block swap (optional) --------------------------------------------------------------------
    def max_blocks_to_swap(self, dit=None) -> int:
        """How many blocks may stream between CPU and GPU; 0 = the family has no block swap."""
        return 0

    def enable_block_swap(self, dit, num_blocks: int, device, supports_backward: bool = True) -> None:
        """Stream `num_blocks` blocks: called with the model on CPU; leaves everything else on `device`."""
        raise NotImplementedError

    def block_swap_mode(self, dit, inference: bool) -> None:
        """Forward-only streaming for previews (inference=True), back to training layout after."""

    def load_vae(self, path: str, device):
        raise NotImplementedError

    def load_text_encoder(self, path: str, device):
        """The text encoder, for encode_text only - captioning is TagScribeR's captioners' job, so an encoder can
        leave out anything encoding does not use (an LM head, a vision tower)."""
        raise NotImplementedError

    def unload_text_encoder(self, te) -> None:
        """Free the encoder's VRAM (caching and preview-prompt encoding load it, then drop it)."""
        raise NotImplementedError

    def enable_gradient_checkpointing(self, dit, on: bool = True) -> None:
        raise NotImplementedError

    # ---- encoding (the generic cache calls these) -----------------------------------------------
    def encode_images(self, vae, images: list) -> list:
        """uint8 (H, W, 3) arrays, all the same size -> list of (C, h, w) latents."""
        raise NotImplementedError

    def encode_text(self, te, captions: list) -> list:
        """captions -> list of conditioning dicts (tensors on CPU)."""
        raise NotImplementedError

    # ---- edit training (optional) -----------------------------------------------------------------
    supports_references = False       # reference ("before") images: pair datasets and edit previews

    def load_reference_text_encoder(self, path: str, device):
        """The text encoder able to read reference images (encode_text_with_references)."""
        raise NotImplementedError

    def encode_text_with_references(self, te, captions: list, references: list) -> list:
        """captions + one list of uint8 (H, W, 3) reference images per caption, each already at the size its latent
        uses -> conditioning dicts. training_loss / generate get the references' latents as refs=."""
        raise NotImplementedError

    # ---- training -------------------------------------------------------------------------------
    # True when every caption's conditioning has the same shape (e.g. SDXL's 77-token CLIP chunks), so items of one
    # bucket can be stacked into a batch. False (the Fizgig default) = batch size 1, which the loss watch needs anyway.
    supports_batching = False
    warmup_note = False               # say every 30 s of the first two epochs that slow early steps are normal

    def training_loss(self, dit, latents, cond: dict, generator, *, min_t: float = 0.0, max_t: float = 1.0,
                      refs=None, diff_ref=None, diff_weight: float = 0.0):
        """One training forward. latents (B, C, h, w) on device (B = 1 unless supports_batching), cond = the cached dict (batched), refs = the pair's
        reference latents [(1, C, rh, rw), ...] (edit training) or None. diff_ref / diff_weight (image-pair sliders,
        Fizgig 7.0.1): weight each token's error by how much latents and diff_ref differ there, so the slider learns
        what changes between the poles and not what they share.
        Returns (loss tensor, info dict e.g. {"t": 0.63}). Owns the family's noise/target/timestep rules."""
        raise NotImplementedError

    # ---- sliders (descriptions with slider_training; Fizgig 7.0.1) -------------------------------------
    def slider_setup(self, dataset) -> None:
        """A slider run's data is known (an image-pair dataset, or a prompt slider's practice bank)."""

    def still_renders(self):
        """A context in which generate() renders stills, whatever the previews are set to (a prompt slider's practice
        pictures). Families whose previews are always stills need nothing."""
        import contextlib
        return contextlib.nullcontext()

    def practice_latent(self, vae, latents, res):
        """A prompt slider's practice item: generate()'s latents -> one training latent as the cache holds it,
        (1, C, ...) on the CPU. Pictures go through the decoder and back (the cache's own encoding). Fizgig 8.0.3 hook:
        a clip family overrides it to encode the render as a clip."""
        import numpy as np
        img = self.decode(vae, latents, res, res)
        return self.encode_images(vae, [np.array(img)])[0][None].cpu()

    def slider_preview(self, frames, multipliers):
        """One preview's decoded results at each strength -> what save_preview writes, or None for the shared
        side-by-side strip."""
        return None

    def noise_latents(self, latents, generator, *, min_t: float = 0.0, max_t: float = 1.0) -> dict:
        """A noised training input for latents (1, C, h, w), drawn by the family's own timestep rule (prompt
        sliders). Opaque to the caller apart from "t"; handed back to predict()."""
        raise NotImplementedError

    def predict(self, dit, state: dict, cond: dict):
        """The model's prediction at a noise_latents() state for this conditioning (batched dict), in the space of
        the training target."""
        raise NotImplementedError

    # ---- sampling -------------------------------------------------------------------------------
    def initial_noise(self, seed: int, width: int, height: int):
        """The seed's starting noise (CPU float32), exactly what generate() draws for this seed. The workbench
        slerps two of these for seed travel and passes the result back as generate(noise=...)."""
        raise NotImplementedError

    def generate(self, dit, cond: dict, width: int, height: int, *, steps: int, seed: int, cfg: float = 1.0,
                 neg_cond: Optional[dict] = None, sigmas=None, options=(), noise=None, on_step=None, refs=None):
        """Denoise one image from noise (refs: reference latents for an edit, with conditioning from
        encode_text_with_references); returns latents in the driver's own layout (fed to decode).
        sigmas / options: an explicit schedule and driver-specific sampler options (e.g. from a speed LoRA's
        SamplingSettings); a driver ignores what it doesn't use. noise: a start from initial_noise() (or a blend of
        two) instead of the seed's. on_step(done, total): called before every step; it may raise to abort."""
        raise NotImplementedError

    def pad_conditioning(self, conds: list) -> list:
        """Optional (prompt travel): the conditioning dicts brought to one shape so they can be blended, e.g. padded
        with a validity mask. Tensors that are blended are floating point; booleans are combined as a union. A
        driver without it has no prompt travel."""
        raise NotImplementedError

    def decode(self, vae, latents, width: int, height: int):
        """-> PIL.Image (RGB)."""
        raise NotImplementedError

    # ---- LoRA and the block map -------------------------------------------------------------------
    def block_map(self, dit=None) -> list:
        """The model's LoRA structure in its OWN terms: ordered BlockGroups of Blocks. The workbench builds its
        slider panel, greying, presets and bake mapping from this, so a family with named areas (text fusion,
        refiners, SDXL-style input/middle/output blocks) overrides it. Default: one group of `n_blocks` numbered
        blocks from the description, each covering the description's LoRA modules (filtered to those in `dit`)."""
        d = self.description
        names = {n for n, _ in dit.named_modules()} if dit is not None else None
        blocks = []
        for i in range(d.n_blocks):
            mods = [f"{d.block_prefix}.{i}.{m}" for m in d.lora.block_modules]
            if names is not None:
                mods = [m for m in mods if m in names]
            blocks.append(Block(f"block_{i}", f"Block {i}", mods))
        return [BlockGroup("Blocks", blocks)]

    def lora_target_names(self, dit) -> list:
        """Dotted module names (relative to dit) of the Linears (or Conv2d) a LoRA wraps: every module in the block
        map."""
        return [m for g in self.block_map(dit) for b in g.blocks for m in b.modules]

    def alias_flat(self, flat: str):
        """Another trainer's name for one of this model's Linears (e.g. diffusers naming from OneTrainer or
        AI-Toolkit), flattened with dots as underscores -> this model's flattened name, or None. The loaders look the
        result up among the model's own Linears, so a family only lists its renames."""
        return None

    def convert_lora_state_dict(self, sd: dict) -> dict:
        """A LoRA file's tensors before the reader looks at them: a family whose ecosystem stores some modules in
        another layout (Klein's diffusers q / k / v for its fused qkv) converts them here. Default: unchanged."""
        return sd

    def lora_key_name(self, module_path: str) -> str:
        """The dotted module name a kohya-format LoRA file uses for a module (default: the module's own path). A
        family whose in-memory names differ from the names its LoRA ecosystem expects (SDXL: diffusers names vs
        the original LDM / SGM names A1111 and ComfyUI load) overrides this; `lora_unet_` + this name with dots as
        underscores is the file key stem."""
        return module_path

    def quant_target_names(self, dit) -> list:
        """Dotted names of the Linears INT8 / NF4 quantise: by default the LoRA targets. A family whose LoRA covers
        small or delicate Linears it would rather keep bf16 (Krea 2's text fusion, embedders and output layer)
        overrides this with the heavy repeated ones."""
        return self.lora_target_names(dit)

    # ---- full fine-tune (optional: training/ft.py; Fizgig 8.7.3 families/driver.py:314-355) ------------------------
    def ft_spec(self, dit):
        """The family's fine-tune declaration (training.ft.FTSpec), or None: no fine-tune. Descriptions that set
        finetune=True return one."""
        return None

    def ft_backend(self, dit, device, src, group):
        """The fine-tune's model-side backend (training.ft.SharedBackend's surface), or None for the shared one. A
        family whose base file and trunk differ from the shared bf16 + NF4 path brings its own (H3)."""
        return None

    def ft_card_plan(self, path, free_gb, mp=None, options=None, max_parts=0):
        """The fine-tune card's estimate before anything loads: (windows, stream) for this file on a card with
        `free_gb` free, or None. Default: the shared planner over the file's header (training.ft.plan_from_file).
        max_parts: the Train tab's cap on parts per window (0 = as many as fit)."""
        from training.ft import plan_from_file
        spec = self.ft_spec(None)
        if spec is None:
            return None
        plan = plan_from_file(path, spec, free_gb, mp=mp, max_parts=max_parts)
        return (plan[0], plan[1]) if plan else None

    def ft_cycle(self, cycle: int, offset: int, total: int) -> None:
        """The fine-tune's rotation cycle is known (`cycle` epochs; `offset` epochs done before this leg; `total`
        epochs this leg runs): a family whose options land on epochs (H3's retirement) snaps them here."""

    def ft_source_unfit(self, path):
        """Why `path` cannot be fine-tuned by this family, or None. Default: the shared rule (a bf16 file)."""
        from training.ft import source_unfit_reason
        return source_unfit_reason(path)

    def install_ft_streamer(self, dit, streamer) -> None:
        """Hand the fine-tune's block streamer to the model: it implements the block-swap interface the forward
        already calls (wait_for_block / submit_move_blocks_forward). The default suits the common
        `offloader` + `blocks_to_swap` convention; a family without block swap cannot stream (small cards then refuse
        up front)."""
        if not self.max_blocks_to_swap(dit):
            raise RuntimeError(f"{self.description.display_name} has no block swap, so a fine-tune cannot stream "
                               f"frozen blocks on this card - it needs more free VRAM")
        old = getattr(dit, "offloader", None)
        for fn in ("remove", "remove_hooks"):
            if old is not None and hasattr(old, fn):
                getattr(old, fn)()
        dit.offloader = streamer
        dit.blocks_to_swap = 1

    def block_of(self, module_name: str) -> Optional[str]:
        """The block id a module belongs to, or None for modules outside the map (e.g. a speed LoRA's extras)."""
        idx = getattr(self, "_block_index", None)
        if idx is None:
            idx = self._block_index = {m: b.id for g in self.block_map() for b in g.blocks for m in b.modules}
        return idx.get(module_name)
