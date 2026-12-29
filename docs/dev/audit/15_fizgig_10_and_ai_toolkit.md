# Audit 15: Fizgig 10 and AI Toolkit against TagScribeR (2026-12-29)

Read-only. Fizgig from `c11134a2` (v9.4.0) to `36c93b6f` (Fizgig 10, 769 commits): every commit title was read, and the
diffs of the ones under "Taken over now". The "still missing" list comes from titles and commit messages: treat its
figures and effort as leads. AI Toolkit at `0f955ad`: its configuration classes and folder structure were read, not its
training loops, its memory manager or its Krea 2 code. "Missing" was checked in TagScribeR's code by search. Upstream figures are theirs, on NVIDIA
unless said.

## Taken over now

| What | Fizgig | In TagScribeR |
|---|---|---|
| A loss that is not a number leaves the average, the graph and the per-image watch | `372d9456`, `d379d3d5` | `train_utils.py`, `step_log.py`, `loss_logger.py` |
| Warning when steps get slower (1.6x, 3x) | `858397d1` | `train.py` `_SlowSteps`; time per token, not per latent, so mixed sizes do not trigger it |
| CAME, and a Style preset on it for six families | `e647523b`, `648028cd` and siblings | `came.py`; added beside the existing Style presets, none replaced |
| Krea 2 VAE keeps no frame cache for a still | `3d22809f` | `krea2/vae.py` |
| Large convolutions in bands on ROCm | `f63f2dd9` | `modules/rocm_conv.py`, all families |
| The latent cache hands memory back per picture on ROCm | `79ffd963` | `cache.py` |
| Krea 2 text encoder dropped without a copy to RAM | `5c61c1ff` | `krea2/embedder.py` |

TagScribeR's own differences, as questions for the owner (each works as described until they say otherwise):

- A step whose gradient norm is not finite is skipped. Upstream only repairs the average.
- The slower-steps warning measures time per token, with 256 tokens assumed for the caption (Krea 2's typical length).
- Upstream's Krea 2 Style preset **is** the CAME one. Here it sits beside the older Adaptive LR one, with the same values.
- The banded convolutions have no switch in Settings, only `TAGSCRIBER_ROCM_BANDS=0`.

## Fizgig: still missing, in the order I would take them

1. **Masked training and "background kept"** (`30cfef43`, `768f9c55`): upstream reports up to 30 % faster and it is the
   base for several other features. Large: mask files, tools, loader, loss.
2. **The longest caption counted in Auto** (`1e1bc2a4`): 0.41 GB per 100 tokens for a LoRA past 300. Small.
3. **Prodigy + Schedule-Free** (`0e932462`, `908643ab`): needs averaged weights in saves and previews. Medium.
4. **Send-only block swap** (`adc108a4`, `29e756e1`): 1.5x on an RTX 5090 while swapping. Helps only runs that swap;
   Krea 2 on NF4 at 20 GB does not. Medium.
5. **Block swap with unequal blocks** (`c32a33b9`), **the resume folder check at Start** (`3bf461ab`), **`{trigger}` in
   preview prompts** (`235e7432`), **the learning rate on every step of the log** (`1c1b91a0`). Small each.
6. **Compact Krea 2 text cache** (`47ed3af9`): disk space only (30 MB a caption now).
7. **To check:** the MIOpen switch (`d68c5934`, AMD only), presets carrying the LoRA name (`843612f2`), `78eb013e`, and
   whether every `ss_*` recipe field is written (most are).
8. **Several captions per picture, Revise captions** (`f7b44de5`), Automagic v4, per-optimizer arguments (`fafbeb26`).
9. **New families:** Z-Image, Flux 3 Image Klein, Fibo 2, Ideogram 4.6, SenseNova U1.6, MiniMax H3 Image, Anima 2.9B.

Not planned unless the owner asks: Fizgig's web interface, Stream Deck support, remote pods and helpers, its LoRA
workbench.

## AI Toolkit

| Area | AI Toolkit | TagScribeR |
|---|---|---|
| Captioning, tagging, dataset health, editing, metadata cleaning | a captioner and simple dataset pages | **ahead** |
| Adaptive LR on the epoch loss, per-image loss watch, hard images, recaptioning | no equal setting found | **ahead** |
| Presets, preflight checks, help | configuration files and a web form | **ahead** |
| AMD on Windows | no such path found | **ahead** |
| Queue, live samples, loss graph | yes, in a web interface | yes |
| LoRA, LoKR, EMA, 4-bit and 8-bit bases, block offloading | yes | yes |
| DoRA | yes | missing |
| Differential Output Preservation, blank-prompt preservation | yes | missing (on the roadmap) |
| Masks (`mask_path`, `alpha_mask`, inverted-mask prior) | yes | missing (first in the list above) |
| Loss types beside MSE (MAE, pseudo-Huber, wavelet) | yes | missing |
| Differential guidance, optimal noise pairing | yes | missing; experimental there |
| Validation loss on held-out pictures | yes | missing; the most useful one for "when do I stop?" |
| Flip and other augmentations, several datasets in one run | yes | missing |
| Krea 2 with reference pictures (edit training) | yes | missing for Krea 2; Klein and Qwen Image 2.1 have it |
| Concept and ultimate sliders | yes | prompt and image-pair sliders |
| Image families only there | Chroma, HiDream, Qwen Image and Edit, Flux.2, Z-Image, OmniGen2, Ideogram 4, Wan 2.2, LTX-2 and more | missing |
| Video, audio and language models | yes | MiniMax H3 stills only |

The short version: TagScribeR is behind on the number of model families, on masks, on regularisation (DOP) and on
validation. It is ahead on preparing datasets, on guidance and on AMD.

## Speed: what was measured (RX 7900 XT 20 GB, Windows, ROCm, NF4, rank 8, random weights)

The large matrix multiplications already run at the card's rated speed (about 50 TFLOPS in bf16, forward and backward;
fp16 is slower). At 1024 px they are most of the step. **At 256 px they are only about half of the forward pass**; the
rest is per-layer work (unpacking NF4, normalisation, attention set-up, many small calls) that has not been attacked yet.
One candidate was tested: the LoRA's multiplications in bf16 instead of fp32 (upstream's 9.2.0 idea) made no
difference here (1.45 to 1.66 s against 1.44 to 1.59 s, alternating order). Everything else so far does less
work or keeps the card cool.

| Seconds per step | 256 px | 512 px |
|---|---|---|
| All blocks (as before) | 1.5 | 3.3 to 3.7 |
| All blocks, spare VRAM used | 1.44 (plain 1.54 to 1.63 in the same run) | not measured |
| Later half | 1.0 | 1.9 to 2.2 |
| Later half, spare VRAM used | 0.73 to 0.82 | 1.8 to 1.9 |

- **Spare VRAM:** gradients are bit-identical to the plain step (checked on the real NF4 kernels, 256 and 512 px).
  Keeping all 28 blocks at 256 px filled the card and took 3.5 s, hence the 2.5 GB margin.
- **The later half** is a different LoRA. Its step is faster; whether its result is as good is unknown.
- **Heat:** the hotspot reaches 105 to 111 C within a minute and the clock falls from about 2.1 to 1.3 or 1.4 GHz. The
  same 256 px step goes from 1.5 to 2.2 s. Cooling is therefore worth as much as the software changes, and adds to them.
- **Captions** share the sequence with the picture. At 256 px (256 picture tokens) a 200-token caption is 44 % of it.
- **Convolutions in bands** with a random-weight Krea 2 VAE at 768 px: the same pixels, decode 0.72 to 0.36 s, 3.5 to
  3.1 GB (one run each, bands second).

50x per step is not reachable at equal work. What can add up: 512 px instead of 1024 (about 3x per step, measured
earlier), the later half (about 1.7x), a cool card (up to 1.5x), and fewer steps with a recipe that learns faster (CAME,
Adaptive LR), which only real runs can judge.
