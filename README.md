# TagScribeR

<img width="512" height="512" alt="TagScribeR logo" src="https://github.com/user-attachments/assets/c94898af-b851-49f0-9f72-f40587b739b8" />

**TagScribeR** is a local, GPU-accelerated studio for building AI training datasets and training LoRAs on them. Browse and filter thousands of images, caption them with current vision-language models or booru taggers, fix and clean them, then train, all in one app.

It runs natively on **AMD Radeon (ROCm, Windows and Linux)** and **NVIDIA (CUDA)**, with a CPU fallback. Nothing leaves your machine unless you point it at an API yourself.

![Gallery](docs/screenshots/01_gallery.png)

> **Tested on one machine.** This version was built and tested on Windows 11 with an AMD Radeon RX 7900 XT (20 GB) on
> ROCm. The NVIDIA (CUDA), Linux and CPU paths are written to work and are covered by automated tests where that is
> possible, but the author has no NVIDIA hardware to run them on. If something is wrong on your setup, please
> [open an issue](#-contributing-and-feedback).

<p>
  <a href="#-installation">Install</a> ·
  <a href="#-quick-start">Quick start</a> ·
  <a href="#-training-a-lora">Training</a> ·
  <a href="https://www.patreon.com/c/ArchAngelAries">Patreon</a> ·
  <a href="https://ko-fi.com/archangelaries">Ko-fi</a>
</p>

---

## Contents

- [What's new](#-whats-new)
- [Features](#-features)
- [Installation](#-installation): [AMD Radeon](#amd-radeon-rocm) · [NVIDIA](#nvidia-cuda) · [Linux](#linux) · [No GPU](#no-gpu)
- [Quick start](#-quick-start)
- [Training a LoRA](#-training-a-lora)
- [Your data is safe](#-your-data-is-safe)
- [Troubleshooting](#-troubleshooting)
- [Roadmap](#-roadmap)
- [Contributing and feedback](#-contributing-and-feedback)
- [Credits and licence](#-credits-and-licence)

---

## 🆕 What's new

This release is a rebuild of TagScribeR 2.1. The old app was a set of separate tabs around a caption box; this one
is a dataset studio with training built in.

**A new foundation**

- **Python 3.12, `uv` and current PyTorch**, with AMD's native ROCm wheels on Windows and Linux, CUDA on NVIDIA and
  a CPU fallback. The installer detects your GPU and picks the build.
- **One shared workspace.** The folder you open is open in every tab. The grid is virtualised, so thousands of images
  scroll smoothly.
- **Data safety everywhere.** Atomic caption saves with daily backups, undo and redo, deletes to the Recycle Bin,
  copies that never overwrite, and API keys in the OS keychain instead of a file.
- **Settings in `user_data\`**, which updates never touch. Old 2.1 settings, quick tags and API presets are imported.

**Captioning**

- **Current vision models** through Transformers 5 (Qwen3-VL, Qwen3.5, Gemma 4, JoyCaption and others), any
  OpenAI-compatible server, and the WD v3 taggers.
- **A review queue** with a word-level diff, so nothing an AI writes replaces your caption until you accept it.
- **Caption recipes and presets:** a required subject or trigger word, existing tags as hints, your own presets.
- **Faster large jobs on API servers** (LM Studio, llama.cpp, vLLM, cloud): TagScribeR finds the best number of
  parallel requests by measuring, prepares pictures ahead on helper threads, can shrink pictures to a pixel budget
  and can stop a reply that repeats itself. A live line shows pictures per minute and the time left, and a job can
  be paused and resumed. `tools/bench_caption.py` measures your own server on generated test pictures. (Tested
  against a simulated server so far; the gain on a real model is for that benchmark to show.)

**Dataset tools**

- **Search-style filters** with saved filters per folder, batch tag editing and tag statistics.
- **Dataset health:** duplicates and near-duplicates, blur, low resolution and a bucket preview.
- **Metadata tools:** a privacy audit, lossless cleanup, authorship templates and embedded prompts to captions.
  Cleaning removes location, device and identity data wherever a file can hide it (GPS, maker notes, IPTC, extended
  XMP, embedded previews, content credentials, data appended after the picture) and re-reads each file to confirm.
- **Image editor and export** built on the same workspace, with metadata-preserving edits.

**Training (new)**

- **Native LoRA training** inside the app: built-in presets, an adaptive learning rate, per-image hard-image
  tracking, EMA, pause and resume, previews and memory planning. (Where the engine comes from:
  [Credits and licence](#-credits-and-licence).)
- **Eleven model families** across seven architectures. See [Model families](#model-families).
- **Slider LoRAs** (a dial between two looks, from image pairs or prompts), **Edit LoRAs** from before/after pairs
  (with extra reference pictures on Klein and Qwen Image 2.1) and a **full fine-tune** of the base model for most
  families. The full fine-tune is new and has not been run on real weights yet.
- **fp8, INT8 and 4-bit bases** chosen automatically from your free VRAM, with block swap as the last resort.
- **A VRAM and RAM bar** under every tab, with a marker for the peak of the current run.
- **A fix for streaked previews on AMD.** PyTorch's built-in attention gives wrong results on ROCm for the very wide
  attention head inside image VAEs. That left bright horizontal streaks in previews and made cached latents slightly
  inaccurate. TagScribeR computes that one layer itself. Measured on an RX 7900 XT against a CPU reference, the encode
  error fell from about 0.04-0.06 to 0.005.

**Training, wave 2** - unit-tested on tiny test models only, not yet run on real hardware

- **A loss graph of every step**, smoothed, with the epoch averages, the learning rate and the epoch starts.
- **Sample now and Save now** (Ctrl+Shift+S / Ctrl+Shift+D) while a run trains, a **Checkpoints** list, and the
  **prompt each preview was made with** shown under it.
- **Prompt sliders: change the prompts while they train** (Ctrl+Shift+L).
- **Edit LoRAs with extra pictures** (Klein up to 3, Qwen Image 2.1 up to 9) and Klein's Steps / CFG following the
  Distilled tick.

**Privacy and safety**

- **API keys** live in the OS keychain, are tied to the server they were saved for, never appear in the log file
  and are really deleted when you clear them.
- **Share without leaking:** "Copy log for sharing" replaces your user name and folders with placeholders, and
  "Export for sharing" saves a training preset without paths or personal text. LoRA files carry no paths.
- **Untrusted text stays text:** captions, file metadata and server replies are never interpreted as markup.
- A full security and privacy review is in [docs/dev/audit](docs/dev/audit/14_security_privacy_safety_review.md).

**Speed and memory (Krea 2, and AMD cards)**

- **Use spare VRAM for speed** computes blocks once instead of twice when your card has room, with the same result, and
  the **quicker steps** preset trains the later half of the model. In a synthetic test on an RX 7900 XT a 256 px
  step went from 1.5 to about 0.8 seconds with both; the quality of half-model LoRAs has not been compared yet.
- **Less VRAM on AMD** for previews and for caching pictures, and a warning when steps get slower during a run.
- **Muon and CAME** optimizers, with a CAME preset for styles.

**Everyday use**

- **Ctrl+K command palette, a searchable Help Center** (F1 opens help for the current tab) and tooltips on every
  control. A simple view for beginners and "Show all settings" for everything else.
- **Text fields that grow.** Drag the handle under any text box, or press F4 in a one-line field for a large editor.
- **A new look.** Every picture is shown in its own shape on a wall that fills the window, a soft light behind the app
  takes its colours from the picture you pick, and the Train tab has a dashboard with progress, time left, speed, loss
  and the graphics card's heat and clock. Light and dark. The layout and themes from before are one choice away
  (Settings, Appearance, Layout: Classic).
- **A quicker workspace:** coming back to the Gallery, reopening a folder and sorting large folders no longer
  freeze the window (measured on generated folders of 5,000 pictures; more of this is planned).
- **Over 1,000 automated tests**, which never touch your GPU, so they are safe to run while you train.

---

## ✨ Features

### Dataset workspace

One folder is open in every tab, so you can tag, caption, edit and train without reopening anything.

- **Fast grid** for thousands of images, with zoomable thumbnails (Ctrl + mouse wheel).
- **Search-style filters:** `tag:1girl -tag:blurry missing:caption res:<768`. Save filters per folder.
- **Batch editing:** add, remove, replace and reorder tags across a selection; tag statistics with rename and merge.
- **Undo and redo** for every caption change. Nothing is written until you save.

![Batch editing](docs/screenshots/02_gallery_batch.png)

### Dataset health

Finds exact and near-duplicates, blurry and low-resolution images, and previews the aspect-ratio buckets for your training resolution.

![Dataset health](docs/screenshots/03_health.png)

### AI captioning

- **Local vision models** through Hugging Face Transformers: Qwen3-VL, Qwen3.5, Gemma 4, JoyCaption and other image-text-to-text models.
- **Any OpenAI-compatible server:** LM Studio, llama.cpp, Ollama or a cloud API (use this for GGUF models).
- **WD auto-tagging:** SmilingWolf v3 taggers with thresholds, a blacklist and presets.
- **Recipes:** a subject or trigger word the model must use, and each image's existing tags passed as hints.
- **Review before applying:** a word-level diff of each AI caption against the current one; accept or reject per image.
- **Presets:** built-in instruction presets plus your own.

![Auto Caption](docs/screenshots/04_auto_caption.png)

![API captioning](docs/screenshots/05_auto_caption_api.png)

### Image editor

Rotate, flip, resize, crop to a size or aspect ratio, and convert, with a live before/after preview. Edits are saved as copies by default and keep their captions, colour profiles and EXIF.

![Image Editor](docs/screenshots/06_image_editor.png)

### Collections and export

Gather finished images and captions into training folders, or export a training-ready copy (resized to buckets, cleaned, with kohya-style folder names).

![Datasets and export](docs/screenshots/07_datasets_export.png)

### Metadata tools

A privacy audit (GPS, device serials, AI prompts and workflows), lossless cleanup that never re-encodes pixels, authorship templates, and embedded A1111 / ComfyUI / NovelAI / InvokeAI prompts turned into captions.

![Metadata](docs/screenshots/08_metadata.png)

### Native LoRA training

Train on the open dataset with TagScribeR's native training engine. See [Training a LoRA](#-training-a-lora).

![Train tab](docs/screenshots/09_train_setup.png)

### Built for speed and accessibility

A Ctrl+K command palette, a searchable Help Center (F1 opens help for the current tab), tooltips on every control, and interface scaling up to 200%.

![Command palette](docs/screenshots/13_command_palette.png)

![Help Center](docs/screenshots/14_help_center.png)

---

## 🚀 Installation

**You need:** Windows 10/11 or Linux, [Python 3.12](https://www.python.org/downloads/), and [Git](https://git-scm.com/).

```cmd
git clone https://github.com/ArchAngelAries/TagScribeR.git
cd TagScribeR
install.bat
```

The installer creates a `venv\` folder, detects your GPU and installs the matching PyTorch build. Then launch with **`start.bat`**.

| Your GPU | What gets installed |
|---|---|
| AMD Radeon on Windows | AMD's native ROCm wheels: `torch 2.12.0+rocm7.15`, built for your exact chip |
| AMD Radeon on Linux | AMD's multi-arch ROCm 7.14 wheels |
| NVIDIA | PyTorch with CUDA 12.8 (RTX 20 to 50 series) |
| None | CPU build |

### AMD Radeon (ROCm)

Supported: RX 7000 and RX 9000 series, Radeon PRO W7000, and Ryzen AI APUs (including Strix Halo). RX 6000 cards are detected but are less tested.

1. Update to a current **AMD Adrenalin** driver.
2. Run `install.bat`. It reads your GPU and picks its architecture (for example `gfx1100` for the RX 7900 series, `gfx1201` for the RX 9070).
3. If it can't tell which GPU you have, pass the architecture yourself:

   ```cmd
   install.bat --arch gfx1100
   ```

Other AMD options:

```cmd
install.bat --no-bnb           :: skip bitsandbytes (8-bit optimizers and 8/4-bit model loading)
install.bat --experimental     :: use AMD's newest, unpinned ROCm nightlies
```

No separate ROCm or HIP SDK install is needed. The app sets the ROCm environment itself when it starts.

bitsandbytes is installed by default. On Windows with an AMD card it is a community ROCm build ([0xDELUXA/bitsandbytes_win_rocm](https://github.com/0xDELUXA/bitsandbytes_win_rocm)). It is built by neither AMD nor TagScribeR. The installer downloads the wheel and checks it against a pinned SHA-256 before installing; a mismatch stops the install.

### NVIDIA (CUDA)

1. Update to a current NVIDIA driver.
2. Run `install.bat`. It installs the CUDA 12.8 build of PyTorch.

To force it (for example on a machine with both vendors):

```cmd
install.bat --backend cuda
```

### Linux

```bash
git clone https://github.com/ArchAngelAries/TagScribeR.git
cd TagScribeR
./install.sh        # same options as install.bat
./start.sh
```

On Debian and Ubuntu, Qt also needs `sudo apt-get install libxcb-cursor0`.

### No GPU

```cmd
install.bat --backend cpu
```

Captioning with a local model is slow on CPU. Use the API source in Auto Caption instead (LM Studio, Ollama or a cloud API). Training needs a GPU.

### Updating

Run **`update.bat`**. It pulls the latest code and refreshes dependencies without touching your PyTorch build. Your settings live in `user_data\`, which git never touches.

> **Upgrading from TagScribeR 2.1?** Run `install.bat` again. Your old venv is renamed to `venv-old\` (not deleted), and your settings, quick tags and API presets are imported on first launch. API keys move into Windows Credential Manager. Once you've checked that, delete the old `api_presets.json`, which held them in plain text.

---

## 🧭 Quick start

1. **Open a folder** in the Gallery (Ctrl+O). It opens in every tab.
2. **Caption:**
   - *Auto Caption* for natural-language captions. Pick a model (Download fetches it and shows the size first), choose an instruction preset, press **Caption** (Ctrl+Enter).
   - *Gallery → Batch → Auto tag* for booru-style tags.
3. **Refine** in the Gallery: edit one image in *Inspect*, or many at once in *Batch*.
4. **Save** with Ctrl+S.
5. **Check** the set with *Health*, then **train** it in the *Train* tab.

Press **Ctrl+K** anywhere to find any action, filter or help topic by typing a few letters. Press **F1** for help on the current tab.

Captions are stored the way trainers expect: `image.png` and `image.txt` side by side.

---

## 🎓 Training a LoRA

The Train tab trains the dataset folder you have open, with built-in presets, an adaptive learning rate and per-image hard-image tracking.

1. Pick a **family** and set its **model files** once (each row has a *Get* button that opens the download page).
2. Load a **preset**. The ◆ presets are built in; the ones marked *Community* are starting points, not measured recipes. You can save your own and import preset files.
3. Set the **LoRA name**, check the preview prompts, and press **Start Training**.

The tab opens in a simple view with only the essentials. Tick **Show all settings** to control every option.

![A run in progress](docs/screenshots/10_train_running.png)

What you get while it runs:

- **Adaptive learning rate.** You give a minimum and maximum; it probes up while the loss improves, backs off on a plateau, and rolls back if training turns unstable.
- **Sample previews** after each epoch, rendered with the LoRA so far. Every saved epoch is a usable LoRA.
- **Memory bar.** Live VRAM and RAM use at the bottom of the window, on every tab, with a marker for the peak.
- **Hard images.** Per-image loss tracking flags images that never learn. Fix the caption in the window and the run picks it up at the next epoch. It can also re-caption images that stay hard for you.
- **Pause and resume** at any epoch, a **run queue**, and resumable state for training more epochs later.
- **Automatic memory planning.** It picks a base precision (bf16, 8-bit or 4-bit) and block swapping from your free VRAM.

![Sample previews](docs/screenshots/11_train_samples.png)

![Hard images](docs/screenshots/12_hard_images.png)

Training runs as separate processes, so the app stays responsive and a crash can't take it down. Each run lives in its own folder: `<output folder>\<LoRA name>\` with checkpoints, `sample\`, `loss_log\` and `run.log`.

### Model families

| Family | Recipe |
|---|---|
| Krea 2 | Recipes and memory figures measured upstream |
| Qwen Image 2.1 (including edit LoRAs from before/after pairs) | Recipes and memory figures measured upstream |
| MiniMax H3 (still images only) | Upstream recipes |
| FLUX.2 Klein Base 9B | Upstream recipes, with model-area block targeting |
| MOSS-Image | Upstream recipes (an earlier version of them) |
| SDXL 1.0, Pony Diffusion V6 XL, Illustrious-XL, NoobAI-XL (eps and v-pred) | Upstream recipes first, then community starting points |
| Anima | Upstream recipes first, then community starting points |

"Upstream" is the open-source trainer parts of the engine are adapted from (see
[Credits and licence](#-credits-and-licence)); "measured upstream" means measured there, on NVIDIA cards, not by
TagScribeR.

**What has actually been run.** Krea 2 has been trained end to end on real weights on the author's RX 7900 XT: an
fp8-scaled RAW checkpoint on the INT8 base, 60 images at 0.25 MP, with checkpoints, resume states and both preview
engines. On that card its step speed matched the upstream trainer's (about 4.9 s per step in the first minutes of
the same run in each). **Every other family is experimental:** the code is ported and unit-tested on small random models, but
nobody has trained it on real weights yet. Reports are very welcome.

The SDXL family and Anima are TagScribeR's own code. For both, the upstream recipes are listed first; the presets
marked *Community* are starting points, not measured recipes. The developer notes under `docs/dev/` say which
upstream version each adapted part comes from. Model weights are not included and have their own licences.

### How much VRAM

On the author's 20 GB card, Krea 2 on the INT8 base held about 13 GB in use and 17.5 GB reserved at 0.25 MP, and
1024 x 1024 previews peaked at 19.5 GB. Training at 0.5 MP ran at the limit of the card. Watch the memory bar: if VRAM
stays pinned at the top, training is spilling into system memory and each step gets much slower.

---

## 🛡️ Your data is safe

- **Atomic saves with backups.** The first version of every caption overwritten each day is copied to `user_data\caption_backups\<date>\`.
- **Deletes go to the Recycle Bin.** Copies never overwrite; name clashes get a ` (2)` suffix.
- **Image edits default to copies** in `Image Edits\`.
- **API keys** are kept in Windows Credential Manager (or your OS keychain), not in files.
- **Local by default.** Images are only sent anywhere if you choose an API source.

---

## 🔧 Troubleshooting

- **Logs:** `user_data\logs\tagscriber.log`. *Settings → System & diagnostics* shows the detected GPU and library versions (*Copy report* for bug reports).
- **Recovering a caption:** look in `user_data\caption_backups\<date>\`.
- **First image is slow (about 20 s) on AMD:** one-time kernel selection after a model loads. Later images take about a second.
- **Qwen3.5 logs "falling back to its reference PyTorch implementation":** expected on ROCm. Output is correct. Use batch size 2 to 4, or Qwen3-VL for top speed.
- **Out of GPU memory:** lower *Max image size*, use a smaller model, or close ComfyUI / Forge, which keep models in VRAM. A failed batch is retried one image at a time.
- **Training falls back from AdamW 8-bit to AdamW:** bitsandbytes is missing. Run `update.bat`, which installs it.
- **Training looks stuck at the start:** the first steps and the first preview are the slowest. The console says so
  during the first two epochs. The status line above the console shows the live step, speed and ETA.
- **Training is much slower than expected:** read the `[speed]` line the console prints after each epoch. A clock far
  below its best with the card at its temperature limit means the card is slowing itself down: improve airflow, or lower
  the power limit or undervolt in the driver's tuning page. Then check the memory bar. VRAM pinned at the top means the card is full.
  Lower *Training size*, pick a smaller *Base precision*, or lower the preview size. Close other apps that hold
  VRAM, and avoid running anything else on the GPU during a run.
- **The same run is slower than in another trainer:** compare *Training size* first. Twice the megapixels is far
  more than twice the work per step.
- **Latents are encoded again though nothing changed:** expected once after updating. Caches written before the VAE
  attention fix are replaced.
- **Preview images show faint horizontal streaks (AMD):** update. This was the VAE attention problem described under
  [What's new](#-whats-new). If you still see it, please open an issue with a preview attached.
- **The VRAM bar says "stats unavailable":** no reader works on this machine. On NVIDIA it uses NVML or `nvidia-smi`;
  on AMD Windows a system performance counter; on AMD Linux `amd-smi` or `rocm-smi`.
- **A model says it needs custom code:** tick *Allow this model to run its own code* in Model options (it is enabled only
  for models that need it, and remembered per model), but only for sources you trust.
- **`install.bat` can't find Python 3.12:** install it from python.org (or `py install 3.12`) and run the installer again.

Developer notes: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Run the tests with `venv\Scripts\python -m pytest`.

---

## 🗺️ Roadmap

Planned, roughly in this order. Nothing here is promised by a date.

**Training**

- Masked training, presets built on Muon, MOSS-Image's newer recipes, training maps, a validation loss, and more
  model families (Z-Image Turbo and Base, Flux 3 Image Klein, Fibo 2.0).
- The remaining Krea 2 features (the NVIDIA fp8 fast path, Turbo-checkpoint previews, reference modules).
- The remaining MiniMax H3 features (video clips, audio and voice, its full fine-tune, 4-bit HQQ).
- Workbench tools: face-aware tools and face likeness compare first, then LoRA comparison and repair.

**Image editor**

- A cleanup brush that removes unwanted objects, text overlays and marks from images you own or have the rights to,
  with automatic detection of marked images in Dataset Health.
- Background removal and replacement with clean edges (no halos or colour spill).
- Smart crop to the subject at training bucket ratios, upscaling and restoration, and repeatable batch edit recipes.

**Datasets and training**

- A bucket preview and a "will this fit, and how long will it take" check before a run starts.
- Dataset balance and caption consistency reports, find and replace across captions, and dataset versions tied to
  the run that used them.
- A guided first run, run comparison, a checkpoint tester across epochs, and a publish helper.

**Support considerations**

- NVIDIA, Linux and macOS need testers. See the note at the top of this page.
- New model families are added as plug-in style packages under `training/families/`. Requests are welcome.

Tell us what you want, and what you don't: [open an issue](https://github.com/ArchAngelAries/TagScribeR/issues).

---

## 🙌 Contributing and feedback

Issues and pull requests are welcome, from bug reports to whole features.

- **Found a bug?** [Open an issue](https://github.com/ArchAngelAries/TagScribeR/issues) with what you did, what
  happened, and the report from *Settings → System & diagnostics → Copy report*. For training problems, attach the
  run's `run.log`.
- **Have an NVIDIA card or Linux?** A report that something works is as useful as a report that it doesn't.
- **Want a feature, or think one is unnecessary?** Say so in an issue. The roadmap follows what people use.
- **Want to support development?** TagScribeR is free for everyone. If it saves you time, there is
  [Patreon](https://www.patreon.com/c/ArchAngelAries) and [Ko-fi](https://ko-fi.com/archangelaries). The app has two
  small buttons for the same pages at the bottom of its sidebar; they open your browser and send nothing.
- **Sending a pull request?** Run the tests first (`venv\Scripts\python -m pytest`), and keep the notices in
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) accurate if you bring in code from another project.

Before sharing logs or screenshots, check them for folder names or anything else personal.

---

## 🤝 Credits and licence

TagScribeR is an independent project. It is not affiliated with, endorsed by or a version of any other trainer or
tool. It learns from good open-source work and says where each piece comes from:

- **Training engine:** parts of the native training code are adapted from [Fizgig](https://github.com/shootthesound/Fizgig) (Apache-2.0, © 2026 Peter Neill), and TagScribeR follows that project for which models and training features are worth supporting. Its ROCm environment follows the same stack. TagScribeR's training would not exist without it. Preset files written by Fizgig use the same setting names and import as they are. Every adapted file names its source; the full list is in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **Code that both build on:** [musubi-tuner](https://github.com/kohya-ss/musubi-tuner) and [sd-scripts](https://github.com/kohya-ss/sd-scripts) (kohya-ss), [ai-toolkit](https://github.com/ostris/ai-toolkit) (Ostris), [Diffusers](https://github.com/huggingface/diffusers) (Hugging Face), [FLUX](https://github.com/black-forest-labs/flux) (Black Forest Labs) and [ComfyUI](https://github.com/comfyanonymous/ComfyUI).
- **GUI:** [PySide6](https://pypi.org/project/PySide6/), [qt-material](https://pypi.org/project/qt-material/), [QtAwesome](https://github.com/spyder-ide/qtawesome).
- **AI backend:** [Hugging Face Transformers](https://huggingface.co/docs/transformers/index), [ONNX Runtime](https://onnxruntime.ai/), [WD Taggers](https://huggingface.co/SmilingWolf).
- **AMD support:** [ROCm for Windows](https://github.com/ROCm/TheRock).

**Licence:** TagScribeR is free software under the [GNU General Public License v3.0](LICENSE). Use it, change it and share it freely; if you redistribute it or a modified version, keep the source open under the same licence. The licence covers the program only: the LoRAs, captions and images you make with it are yours. Code adapted from other projects keeps its original notices in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Model weights are not included and have their own licences.

Created by **ArchAngelAries**.

**Acknowledgement.** The rebuild in this release (the shared workspace, the captioning and dataset tools, the native
training engine, the tests and this documentation) was written with Anthropic's **Claude Opus 5.5** working
alongside the author. Earlier versions were assisted by Google's Gemini and Anthropic's Claude.
