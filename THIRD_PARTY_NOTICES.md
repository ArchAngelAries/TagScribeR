# Third-party notices

TagScribeR as a whole is licensed under the GNU General Public License v3.0 (see [LICENSE](LICENSE)). It includes code adapted from the projects below; Apache-2.0 and MIT code may be combined into a GPL-3.0 work, and the notices here are kept as those licences require.

Each component stays under its upstream licence; the
full Apache License 2.0 text is in [licenses/Apache-2.0.txt](licenses/Apache-2.0.txt). Every ported file carries a
header naming its source file and the changes made for TagScribeR.

---

## Fizgig: Apache License 2.0

Upstream: https://github.com/shootthesound/Fizgig

```
Fizgig - Klein 9B LoRA Trainer & Workbench
Copyright 2026 Peter Neill

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0
```

TagScribeR's native training package (`training/`) is a port of Fizgig's standard family layer and the modules it
uses:

| TagScribeR | Fizgig source |
|---|---|
| `training/description.py`, `driver.py`, `registry.py` | `src/fizgig/families/description.py`, `driver.py`, `registry.py` |
| `training/train.py`, `cache.py`, `lora.py`, `quant.py`, `loss_watch.py` | `src/fizgig/families/train.py`, `cache.py`, `lora.py`, `quant.py`, `loss_watch.py` |
| `training/adaptive_lr.py` | `src/fizgig/krea2/trainer.py` (`AdaptiveLR`) + the clip-ratio signal of `src/fizgig/training/trainer.py`; later `src/fizgig/training/adaptive_lr.py` |
| `training/muon.py` | `src/fizgig/training/muon.py` (adapted from PyTorch's `torch.optim.Muon`, see below) |
| `training/modules/rocm_conv.py` | `src/fizgig/modules/rocm_conv.py` (large VAE convolutions in bands on AMD) |
| `training/came.py` | `src/fizgig/training/came.py` (the official CAME implementation, MIT, see below) |
| `core/hardware.py` (`expandable_ok`, `_kfd_archs`) | `src/fizgig/utils/rocm_alloc.py` |
| `training/dataset.py` | `src/fizgig/dataset/image_dataset.py`, `config.py` (image-only subset) |
| `training/ema.py`, `optimizers.py`, `metadata.py`, `progress.py`, `train_utils.py`, `loss_logger.py` | the same-named modules in `src/fizgig/training/` |
| `training/compile.py` | `src/fizgig/families/compile.py`, `src/fizgig/krea2/trainer.py` (`_compile_blocks`), `src/fizgig/utils/capabilities.py` (compile rules and their measured constants) |
| `training/families/klein/lora_convert.py` | `src/fizgig/networks/lora.py` (diffusers Flux / OneTrainer / PEFT LoRA names for Klein) |
| `training/hf_cache.py` | `src/fizgig/utils/hf_cache.py` (cache-first Hugging Face loading) |
| `training/modules/offloading.py`, `int8_train.py`, `int8.py`, `nf4.py`, `sdpa.py`, `compile_util.py` | `src/fizgig/modules/` |
| `training/modules/fp8.py` | `src/fizgig/krea2/fp8_optimization_utils.py`, `krea2/utils.py` (adapted by Fizgig from musubi-tuner) |
| `training/ft.py` | `src/fizgig/families/ft.py` (the full fine-tune: rotating component windows on an NF4 trunk) |
| `training/modules/rotation.py` | `src/fizgig/krea2/rotation.py` (the window schedule, the planner and the block streamer) |
| `training/modules/safetensors_io.py` | `src/fizgig/krea2/safetensors_utils.py` (lazy header reader and streamed writer; adapted by Fizgig from musubi-tuner, Apache-2.0) |
| `training/families/qwen_image21/` | `src/fizgig/families/qwen_image.py` and `src/fizgig/qwen_image21/` |
| `training/families/krea2/` | `src/fizgig/krea2/` (`model.py`, `sampling.py`, `vae.py`, `vae_loader.py`, `embedder.py`, `trainer.py`, `caching.py`, `utils.py`), `lora_trainer_gui.py` (presets, model paths), `scripts/fetch_models.py`, `utils/capabilities.py` (measured memory) |
| `core/vram_monitor.py`, `tabs/memory_bar.py` | `src/fizgig/utils/vram_monitor.py` and the status bar of `lora_trainer_gui.py` (VRAM / RAM readers, peak marker; redrawn in Qt) |

The training presets, parameter names and defaults (`training/params.py`) follow Fizgig's Training tab.

Not copied: Fizgig's `detect_gpu.py` is GPL-3.0 (from comfyui-rocm) and is deliberately **not** included.
TagScribeR detects GPUs with its own `core/hardware.py`.

## Krea 2 (ai-toolkit, musubi-tuner, diffusers)

`training/families/krea2/` is Fizgig's Krea 2 code, ported, and carries its upstream credits:

- **ai-toolkit (Ostris, LLC), MIT** (the licence text is in the ai-toolkit section below): the single-stream MMDiT
  backbone (`model.py`, from `extensions_built_in/diffusion_models/krea2/src/mmdit.py`) and the functional
  flow-matching sampler (`sampling.py`, from `extensions_built_in/diffusion_models/flux2/src/sampling.py`).
- **musubi-tuner (kohya-ss and contributors), Apache License 2.0**: the training hooks in `model.py` (gradient
  checkpointing, block-swap wiring), the flow-matching timestep recipe (`krea2_shift`) in `sampling.py`, the attention
  dispatch and length trim in `attention.py`, and the Qwen-Image VAE key conversion and loader in `vae_loader.py`.
- **Diffusers / the Qwen-Image Team, Wan Team and The HuggingFace Team, Apache License 2.0**: `vae.py` is Fizgig's copy
  of diffusers' `AutoencoderKLQwenImage`, kept with its original header.

The Krea 2, Qwen-Image VAE and Qwen3-VL-4B weights are not included; the publishers' licences apply when you download
them.

## MiniMax H3 (Fizgig, with code that derives from ComfyUI)

`training/families/minimax_h3/` ports Fizgig's MiniMax H3 trainer for still-image LoRA training
(`src/fizgig/minimax/`). Its training recipe follows Ostris's ai-toolkit (MIT), which is listed below.

Provenance to be aware of: Fizgig's own file headers describe its H3 model and VAE code as faithful ports of
ComfyUI's `comfy/ldm/minimax/model.py` and `vae.py`, and the sampler's res_multistep step follows
`comfy/k_diffusion`. ComfyUI (https://github.com/comfyanonymous/ComfyUI) is licensed under the GNU General Public
License v3.0. `training/families/minimax_h3/model.py`, `vae.py` and `sampling.py` carry that provenance in their
headers. This concerns the source code only. It is separate from the licence of the MiniMax H3 model weights, which
are not included and whose terms the MiniMax team sets.

- **larryvrh's ComfyUI-MiniMax-H3-Turbo node, Apache License 2.0**: `training/families/minimax_h3/turbo.py` ports
  Fizgig's run-time AdaLN injection for the Turbo LoRA and other frozen files (`src/fizgig/minimax/common.py`:
  `_load_h3_egrid`, `_turbo_adaln_forward`, `turbo_adaln_patch`, `turbo_adaln_unpatch`; `minimax/driver.py`:
  `_adaln_pairs`), which Fizgig's source attributes to that node.
  `training/families/minimax_h3/assets/h3_silu_temb_grid.safetensors` (5.5 MB: the full model's silu(t_emb) rows on a
  1025-point grid) is the data file Fizgig bundles from the same node (`src/fizgig/assets/`, byte-identical). The
  Turbo LoRA itself (`larryvrh/MiniMax-H3-Turbo-Lora`) is not included.

## FLUX.2 Klein (Black Forest Labs FLUX): Apache License 2.0

Upstream: https://github.com/black-forest-labs/flux. Copyright Black Forest Labs.

`training/families/klein/model.py` and `vae.py` are ported from Fizgig's Klein model code (`src/fizgig/klein/`), which
is based on FLUX's reference model code. `driver.py`, `sampling.py` and `embedder.py` port Fizgig's Klein trainer
recipe (`src/fizgig/training/trainer.py`, `src/fizgig/networks/lora_klein.py`).

Model weights are not included and have their own licences (FLUX.2 Klein Base 9B and the FLUX.2 autoencoder are gated
by Black Forest Labs).

## MOSS-Image (Fizgig, OpenMOSS, Qwen / HuggingFace transformers, Black Forest Labs): Apache License 2.0

`training/families/moss_image/` ports Fizgig v8.7.3's MOSS-Image family (`src/fizgig/families/moss_image.py`,
`src/fizgig/moss_image/`, `src/fizgig/families/base_check.py`), and carries its upstream credits:

| TagScribeR | Source |
|---|---|
| `training/families/moss_image/description.py`, `driver.py`, `sampling.py` | Fizgig `families/moss_image.py`, `moss_image/driver.py`, `moss_image/sampling.py` (Copyright 2026 Peter Neill, Apache-2.0) |
| `training/families/moss_image/base_check.py` | Fizgig `families/base_check.py` (rewritten without torch) |
| `training/families/moss_image/model.py` | Fizgig `moss_image/model.py`, itself ported from `pipeline_moss_image.py` shipped with the OpenMOSS-Team/MOSS-Image-Base weights (Copyright 2026 OpenMOSS, Apache-2.0, https://github.com/OpenMOSS/MOSS-Image) |
| `training/families/moss_image/embedder.py` | Fizgig `moss_image/embedder.py`, whose Qwen3.5 text model is ported from huggingface/transformers `models/qwen3_5/modeling_qwen3_5.py` (Copyright 2025 The Qwen Team and The HuggingFace Inc. team, Apache-2.0) |
| `training/modules/flux2_vae.py` | Fizgig `flux3/autoencoder.py`, vendored from black-forest-labs/flux-3-image-klein `src/flux3/autoencoder.py` (Copyright Black Forest Labs, Apache-2.0); the FLUX.2 autoencoder shared by MOSS-Image (and, in time, Klein) |

Provenance to be aware of: the MOSS-Image sampler's res_multistep step uses `_res_multistep_coeffs` from
`training/families/minimax_h3/sampling.py`, whose provenance is ComfyUI's `comfy/k_diffusion` (GPL-3.0, see the
MiniMax H3 section). The int8 ConvRot decode it loads ComfyUI's repacked files with is `training/families/minimax_h3/
weights.py` (Fizgig, Apache-2.0). The MOSS-Image weights (Apache-2.0), the Qwen3.5-9B text encoder, the FLUX.2
autoencoder, Kromoss and the Turbo LoRAs are not included; their publishers' licences apply when you download them.

## SDXL family (diffusers, kohya-ss sd-scripts): Apache License 2.0

`training/families/sdxl/` is original TagScribeR code with no Fizgig counterpart. The loop, the caching design and the
timestep-window semantics around it are Fizgig's. It uses and references:

- **diffusers** (Apache-2.0, https://github.com/huggingface/diffusers): the UNet, VAE and CLIP model classes and the
  single-file checkpoint converters are called as a library, and the Euler and DDPM formulas follow its schedulers.
  The vendored UNet, VAE and text-encoder configs come from `stabilityai/stable-diffusion-xl-base-1.0`.
- **kohya-ss/sd-scripts** (Apache-2.0, https://github.com/kohya-ss/sd-scripts): the LoRA target lists, the kohya key
  format, and the min-SNR and noise-offset formulas.
- **ComfyUI** (GPL-3.0) was read only as a reference for LoRA key names. No ComfyUI code is included.
- Zero-terminal-SNR follows Lin et al. 2023, "Common Diffusion Noise Schedules and Sample Steps are Flawed".

## Anima (kohya-ss sd-scripts, NVIDIA Cosmos-Predict2): Apache License 2.0

`training/families/anima/` is original TagScribeR code with no Fizgig counterpart. Its model is written to load the
Anima checkpoint's own layout, and its facts come from:

- **kohya-ss/sd-scripts** (Apache-2.0): the architecture, tokenisation, training objective and LoRA key facts. The
  attention and adapter structure is re-implemented, not copied.
- **NVIDIA Cosmos-Predict2** (Apache-2.0, Copyright 2025 NVIDIA): module and parameter names and the RoPE formula,
  re-implemented.
- **diffusion-pipe** and **ComfyUI** (GPL-3.0) were read for facts only. No code from either is included.

The VAE is the Qwen-Image VAE already listed under Krea 2. Anima's weights are under the circlestone-labs
non-commercial licence.

## Diffusers / Qwen-Image 2.1: Apache License 2.0

Upstream: https://github.com/huggingface/diffusers. Copyright 2026 The Qwen Team, the Qwen-Image Team and The
HuggingFace Team.

`training/families/qwen_image21/model.py` (the Qwen Image 2.1 transformer) and `vae.py` (its VAE) were ported from
diffusers by Fizgig (`transformer_qwenimage21.py`, `autoencoder_kl_qwenimage21.py`) and are carried over with their
headers. The sampler follows diffusers' `QwenImage21Pipeline` / `FlowMatchEulerDiscreteScheduler`.

Model weights are not included and have their own licences: Qwen Image 2.1 is under the Qwen Research License
(non-commercial).

## musubi-tuner: Apache License 2.0

Upstream: https://github.com/kohya-ss/musubi-tuner. Copyright the musubi-tuner authors (kohya-ss and contributors).

Fizgig credits musubi-tuner for its block-swap offloader design. `training/modules/offloading.py` follows the same
design. Fizgig's audit lists it as kohya / musubi lineage by inspection.

## ai-toolkit (Ostris, LLC): MIT License

Upstream: https://github.com/ostris/ai-toolkit

`training/automagic3.py` (the Automagic v3 optimizer) is kept as upstream's `toolkit/optimizers/automagic3.py`,
vendored by Fizgig, under a header describing how it is constructed.

```
MIT License

Copyright (c) 2024 Ostris, LLC

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## CAME (Yang Luo) — MIT License

Upstream: https://github.com/yangluo7/CAME

`training/came.py` (by way of Fizgig's `src/fizgig/training/came.py`) is vendored from `came_pytorch/CAME.py` under the MIT License:

```
MIT License

Copyright (c) 2023 Yang Luo

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## PyTorch (`torch.optim.Muon`) — BSD 3-Clause License

Upstream: https://github.com/pytorch/pytorch

`training/muon.py` is adapted from PyTorch's `torch/optim/_muon.py` (2.10), used when `torch.optim.Muon` itself can't take the parameters. PyTorch's licence:

```
From PyTorch:

Copyright (c) 2016-     Facebook, Inc            (Adam Paszke)
Copyright (c) 2014-     Facebook, Inc            (Soumith Chintala)
Copyright (c) 2011-2014 Idiap Research Institute (Ronan Collobert)
Copyright (c) 2012-2014 Deepmind Technologies    (Koray Kavukcuoglu)
Copyright (c) 2011-2012 NEC Laboratories America (Koray Kavukcuoglu)
Copyright (c) 2011-2013 NYU                      (Clement Farabet)
Copyright (c) 2006-2010 NEC Laboratories America (Ronan Collobert, Leon Bottou, Iain Melvin, Jason Weston)
Copyright (c) 2006      Idiap Research Institute (Samy Bengio)
Copyright (c) 2001-2004 Idiap Research Institute (Ronan Collobert, Samy Bengio, Johnny Mariethoz)

From Caffe2:

Copyright (c) 2016-present, Facebook Inc. All rights reserved.

All contributions by Facebook:
Copyright (c) 2016 Facebook Inc.

All contributions by Google:
Copyright (c) 2015 Google Inc.
All rights reserved.

All contributions by Yangqing Jia:
Copyright (c) 2015 Yangqing Jia
All rights reserved.

All contributions by Kakao Brain:
Copyright 2019-2020 Kakao Brain

All contributions by Cruise LLC:
Copyright (c) 2022 Cruise LLC.
All rights reserved.

All contributions by Tri Dao:
Copyright (c) 2024 Tri Dao.
All rights reserved.

All contributions by Arm:
Copyright (c) 2021, 2023-2025 Arm Limited and/or its affiliates

All contributions from Caffe:
Copyright(c) 2013, 2014, 2015, the respective contributors
All rights reserved.

All other contributions:
Copyright(c) 2015, 2016 the respective contributors
All rights reserved.

Caffe2 uses a copyright model similar to Caffe: each contributor holds
copyright over their contributions to Caffe2. The project versioning records
all such contribution and copyright details. If a contributor wants to further
mark their specific copyright on a particular contribution, they should
indicate their copyright solely in the commit message of the change when it is
committed.

All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

3. Neither the names of Facebook, Deepmind Technologies, NYU, NEC Laboratories America
   and IDIAP Research Institute nor the names of its contributors may be
   used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```
