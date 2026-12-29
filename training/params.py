"""The Train tab's parameters: Fizgig's setting keys, defaults, option labels and groups, plus help text.

Keys are Fizgig's GUI keys (NETWORK_DIM, ADAPTIVE_LR_MIN, KREA2_LOSS_WATCH, ...) so a Fizgig preset JSON applies
here unchanged, and values are stored the way Fizgig stores them (combo labels such as "2e-4 - rank 4/8 only" or
"Auto (detect from GPU)"; numbers as typed). Defaults come from Fizgig's settings defaults
(lora_trainer_gui.py:2083-2211) and widget initialisers (docs/FIZGIG_TRAINING_AUDIT.md section 4.4).

`preset=False` marks values that are not part of a preset (Fizgig's _NON_TRAINING_ENTRY_KEYS: the Samples tab,
resume) - they belong to the run, not the recipe. The TagScribeR caption-augmentation extension (CAPTION_*) is off
by default; with it off, runs are Fizgig's.

Importable without torch or Qt.
"""
from __future__ import annotations

from dataclasses import dataclass, field

BOOL, INT, FLOAT, TEXT, CHOICE, PATH, DIR, MULTILINE = "bool", "int", "float", "text", "choice", "path", "dir", "multiline"

PRECISION_LABELS = {"auto": "Auto (fits your free VRAM)", "bf16": "bf16 (full precision)",
                    "fp8": "fp8 (8-bit float, as fp8 checkpoints ship)",
                    "int8": "INT8 (8-bit, fastest)", "nf4": "4-bit NF4 (smallest)"}
NETWORK_LABELS = {"lora": "LoRA (standard)", "lokr": "LoKR (Kronecker)"}
EMA_OPTIONS = ("Off", "0.98 (recommended)", "0.99 (stronger)", "0.995 (long runs only)")
EMA_SHORT = "Short run (window = ¼ of the run)"   # Fizgig 7.0.1's _FAMILY_EMA_SHORT (families with ema_short_run)
SWAP_AUTO = "Auto (detect from GPU)"
SCHEDULERS = ("constant", "constant_with_warmup", "cosine", "cosine_with_restarts", "linear", "polynomial")
OPTIMIZER_NOTES = {
    "adamw8bit": "AdamW, 8-bit state (default - the validated recipe; needs bitsandbytes)",
    "adamw": "AdamW, fp32 state",
    "pagedadamw8bit": "AdamW8bit that pages state to CPU under pressure (bitsandbytes)",
    "ademamix8bit": "AdEMAMix - second slow EMA, aimed at long runs (bitsandbytes)",
    "pagedademamix8bit": "AdEMAMix8bit with CPU paging (bitsandbytes)",
    "lion8bit": "Lion - sign updates; use about 1/10 of the AdamW learning rate (bitsandbytes)",
    "automagic3": "Automagic v3 - sets its own learning rate; the LR box is its start (1e-6 recommended)",
    "muon": "Muon - evens out the directions of each update; same learning rates as AdamW, no extra package",
    "came": "CAME - bigger steps where the updates agree; made for styles at a fixed 5e-5, no extra package",
}

KREA2_PARTS = ("All blocks (recommended)", "Later half (blocks 14-27, quicker steps)")

# MiniMax H3's choices, Fizgig 7.0.1's labels (families/minimax.py _STRUCTURE and OPTIONS)
H3_STRUCTURES = ("Likeness and Style — 60% clean-end", "Model default, movement — 8% clean-end", "Custom")
H3_BASES = ("First/last frame (fl2va) — standard", "Reference (ref2va)")
H3_ADAPTERS = ("Circlestone — best for photos", "Ostris — best for videos", "Off")
H3_RAMPS = ("Off", "0.003 (slow build)", "0.005 (recommended)", "0.01 (fast build)")

# the Edit pairs card's "What the edit uses" choice, Fizgig's strings (8.1.1 families/launch.py); pipeline.py repeats
# them (a test keeps the two equal) because it imports this module
EDIT_PHOTO_ONLY, EDIT_WITH_EXTRAS = "The photo only", "The photo + extra pictures"

# the Fine-tune card (Fizgig 8.7.3 families/launch.py:336-337 FT_WINDOW_SIZES, families/form.py:39 FT_REG_MULT): how
# many parts of the model train together (0 = as many as the card holds), and the regularisation set's LR multipliers.
# pipeline.py reads the labels from here (it imports this module)
FT_WINDOW_SIZES = (("Auto - as few windows as fit", 0), ("At most 3 parts per window", 3),
                   ("At most 2 parts per window", 2), ("One part per window (most headroom)", 1))
FT_REG_MULT = ("0.05", "0.1", "0.2", "0.3", "0.5", "0.75", "1.0")

# the Samples tick for a family's preview checkpoint: its description's preview_checkpoint_tick (Fizgig 8.x), else
# Klein's wording, which is what TagScribeR has always shown
SAMPLE_CHECKPOINT_TICK = "Preview with the Distilled model (4 steps, as ComfyUI renders)"


def preview_checkpoint_tick(desc) -> str:
    return str(getattr(desc, "preview_checkpoint_tick", "") or SAMPLE_CHECKPOINT_TICK)


GROUPS = ("Output", "Training Parameters", "Fine-tune", "Hard images", "Optimizer", "Memory & Precision", "Timesteps",
          "Dataset", "Caption augmentation (extension)", "Metadata", "Samples")


@dataclass(frozen=True)
class Param:
    key: str
    label: str
    kind: str
    default: object
    group: str
    tip: str = ""
    options: tuple = ()
    strict: bool = False           # a saved value the family doesn't offer is refused (Fizgig _STRICT_COMBO_KEYS)
    preset: bool = True            # carried by presets (False = run-only, like Fizgig's Samples tab)
    minimum: float | None = None
    maximum: float | None = None
    advanced: bool = False         # collapsed by default in the UI
    family_only: str = ""          # "adapter" | "ema" | "precision" | "lokr" | "edit" | "edit_multi" | "speed" | "finetune" | "option": shown when the
    #                                family declares that feature


P = Param
PARAMS: tuple[Param, ...] = (
    # ---- output ----------------------------------------------------------------------------------
    P("LORA_OUTPUT_DIR", "Output folder", DIR, "", "Output",
      "Where checkpoints, samples and the run's logs are written. Each run gets its own subfolder named after the "
      "LoRA. Empty = user_data/training_runs."),
    P("LORA_NAME", "LoRA name", TEXT, "my_lora", "Output",
      "The file name of the trained LoRA (no extension). Epoch checkpoints are <name>-000012.safetensors, the final "
      "one <name>.safetensors."),
    # ---- training parameters ----------------------------------------------------------------------
    P("LEARNING_RATE", "Learning rate", FLOAT, 4e-4, "Training Parameters",
      "How big each training step is. Ignored while Adaptive LR is on (the run starts at the geometric middle of "
      "Min and Max). With Automagic v3 this is only its starting rate.", minimum=0.0),
    P("ADAPTIVE_LR", "Adaptive LR", BOOL, False, "Training Parameters",
      "The adaptive learning rate. Each epoch it compares the loss and how fast the LoRA's weights grow: it "
      "probes up x1.25 after two improving epochs, halves on a plateau, and on instability (weights growing >30% "
      "in an epoch, or more than half the steps clipped) halves AND blends the weights 70/30 back to the previous "
      "epoch. The run starts at sqrt(Min x Max); the LR box and the scheduler are ignored."),
    P("ADAPTIVE_LR_MIN", "Min LR", CHOICE, "1e-5", "Training Parameters",
      "The lowest rate Adaptive LR may use. The higher floors are only safe for low-rank LoRAs.",
      options=("1e-5", "5e-5", "1e-4", "2e-4 - rank 4/8 only", "3e-4 - low-rank only"), strict=True),
    P("ADAPTIVE_LR_MAX", "Max LR", CHOICE, "4e-4", "Training Parameters",
      "The highest rate Adaptive LR may probe up to.", options=("1e-4", "2e-4", "3e-4", "4e-4"), strict=True),
    P("NETWORK_TYPE", "Network type", CHOICE, NETWORK_LABELS["lora"], "Training Parameters",
      "LoRA: two small matrices per layer (rank x alpha). LoKR: a Kronecker-product adapter (LyCORIS), sized by its "
      "factor instead of a rank.", options=tuple(NETWORK_LABELS.values()), strict=True, family_only="lokr"),
    P("NETWORK_DIM", "Network rank", INT, 4, "Training Parameters",
      "LoRA rank: capacity. 4-8 for one subject, 16 for larger or mixed datasets, 32 for big style sets. Higher "
      "ranks learn faster but overcook sooner and make bigger files.", minimum=1, maximum=1024),
    P("NETWORK_ALPHA", "Network alpha", FLOAT, 4, "Training Parameters",
      "Scales the LoRA's effect: scale = alpha / rank. The built-in presets use alpha = rank (scale 1).", minimum=0),
    P("LOKR_FACTOR", "LoKR factor", INT, 8, "Training Parameters",
      "LoKR only: the small Kronecker factor is about factor x factor. Larger = smaller file, less capacity.",
      minimum=1, maximum=64, family_only="lokr"),
    P("MAX_TRAIN_EPOCHS", "Epochs", INT, 12, "Training Parameters",
      "How many passes over the dataset. Every saved epoch is a usable LoRA, so you can pick an earlier one if the "
      "last is overcooked.", minimum=1, maximum=10000),
    P("SAVE_EVERY_N_EPOCHS", "Save every N epochs", INT, 1, "Training Parameters",
      "Write a checkpoint <name>-NNNNNN.safetensors every N epochs (the final file is always written).",
      minimum=0, maximum=1000),
    P("SEED", "Seed", INT, 42, "Training Parameters",
      "Makes noise and data order repeatable: the same seed and settings give the same run.", minimum=0),
    P("FAMILY_TRAINING_ADAPTER", "Use the training adapter", BOOL, True, "Training Parameters",
      "A frozen helper LoRA that is on for every training step, off for previews and never saved into your file. "
      "It keeps training stable on families that need it.", family_only="adapter"),
    P("FAMILY_EMA", "Weight averaging (EMA)", CHOICE, "0.98 (recommended)", "Training Parameters",
      "Checkpoints and previews come from a running average of the adapter's recent steps instead of whichever "
      "step the epoch ended on - smoother, usually better. Training itself runs on the raw weights. MiniMax H3 also "
      "offers Short run: the average covers about the last quarter of the run, for runs too short for 0.98 to "
      "settle.", options=EMA_OPTIONS, family_only="ema"),
    P("CONTEXT_LORA_PATH", "Companion LoRA (frozen)", PATH, "", "Training Parameters",
      "Optional: an existing LoRA kept frozen and active while you train, so the new LoRA learns to work on top "
      "of it (e.g. a face on a style). It is never saved into the output. LoRA, LoKR and LoHa files from most "
      "trainers load (kohya, diffusers, OneTrainer, AI-Toolkit naming).", advanced=True),
    P("CONTEXT_LORA_STRENGTH", "Companion LoRA strength", FLOAT, 1.0, "Training Parameters",
      "The companion LoRA's strength during training and previews.", minimum=0.0, maximum=2.0, advanced=True),
    P("FAMILY_EDIT", "Edit LoRA (before/after pairs)", BOOL, False, "Training Parameters",
      "Train an edit (e.g. a colour grade) from pairs: the dataset folder holds the edited images, the originals "
      "folder holds the matching originals with the same file names.", family_only="edit"),
    # Slider LoRAs (Fizgig 7.0.1's FAMILY_SLIDER_* keys): the LoRA's strength becomes a dial between two looks
    P("FAMILY_SLIDER", "Slider LoRA (strength is a dial)", BOOL, False, "Training Parameters",
      "Train a slider: at strength +1 the LoRA pushes one way, at -1 the other, 0 is the base model. From image pairs "
      "(the dataset folder is the +1 end, the -1 end folder holds the same pictures changed the other way, same file "
      "names) or from prompts (no dataset: the model renders practice pictures of a base prompt). A slider is always "
      "a plain LoRA; Adaptive LR, EMA, hard-image tracking and gradient accumulation are off for it. Previews show the "
      "dial at -1, 0 and +1 side by side.", family_only="slider"),
    P("FAMILY_SLIDER_SOURCE", "Slider from", CHOICE, "pairs", "Training Parameters",
      "pairs = image pairs (the dataset folder and the -1 end folder); prompts = a base prompt and what each end "
      "adds (no dataset needed).", options=("pairs", "prompts"), strict=True, preset=False, family_only="slider"),
    P("FAMILY_SLIDER_DIR", "Slider -1 end folder", DIR, "", "Training Parameters",
      "Image-pair sliders: the folder with each dataset picture's -1 version, the same file name and the same crop. "
      "The dataset folder is the +1 end.", preset=False, family_only="slider"),
    P("FAMILY_SLIDER_BASE", "Slider base prompt", TEXT, "", "Training Parameters",
      "Prompt sliders: what the picture is, e.g. 'a photo of a woman'. Previews show the dial on this prompt.",
      preset=False, family_only="slider"),
    P("FAMILY_SLIDER_POS", "+1 end adds", TEXT, "", "Training Parameters",
      "Prompt sliders: what the +1 end adds to the base prompt, e.g. 'smiling'.", preset=False, family_only="slider"),
    P("FAMILY_SLIDER_NEG", "-1 end adds", TEXT, "", "Training Parameters",
      "Prompt sliders: what the -1 end adds to the base prompt, e.g. 'frowning'.", preset=False, family_only="slider"),
    P("FAMILY_SLIDER_GUIDANCE", "Slider guidance", FLOAT, 0.0, "Training Parameters",
      "Prompt sliders: how far each end is pushed past the plain prompt (0 = the family's default: 3 on Krea 2, 2 "
      "elsewhere). Higher makes a stronger dial, too high turns the picture into something else.", minimum=0.0,
      maximum=20.0, family_only="slider"),
    P("FAMILY_SLIDER_ULTRA", "Train composition blocks only", BOOL, False, "Training Parameters",
      "Krea 2 sliders: train only the composition blocks (blocks 0-7 and the text-fusion blocks), so the slider "
      "holds up at far higher strengths.", advanced=True, family_only="slider_ultra"),
    # Full fine-tune (Fizgig 8.7.3's FAMILY_FT_* keys, families/form.py:65-66 and :466-486): the base model itself
    # trains, one window of its parts at a time (training/ft.py). Not run on AMD hardware
    P("FAMILY_FT", "Fine-tune the whole model", BOOL, False, "Training Parameters",
      "Train the base model itself instead of a LoRA on top of it. The result is a full model file the size of the "
      "base, loaded in place of it. The frozen part stays in 4-bit (NF4) and the model trains one window of its parts "
      "at a time, so it fits cards a whole-model fine-tune would not. Needs a 16-bit (bf16 / fp16) or fp32 model "
      "file - not an fp8 or pre-quantised one - plenty of system memory, and a roomy drive (every save is a full "
      "model). Rank, alpha, network type, Adaptive LR, EMA, the timestep range, the companion LoRA and Resume from a "
      "state folder are not used. Ticking it sets the learning rate to the family's fine-tune rate. Not yet run on "
      "AMD hardware.", family_only="finetune"),
    P("FAMILY_FT_ROTATIONS", "Rotations", INT, 10, "Fine-tune",
      "How long the fine-tune runs. Each rotation trains every part of the model once; the console says how many "
      "epochs one rotation is on your card (one, when the whole model fits at once). Replaces Epochs.",
      minimum=1, maximum=10000, family_only="finetune"),
    P("FAMILY_FT_SAVE_EVERY", "Checkpoint + preview every N rotations", INT, 1, "Fine-tune",
      "A full model file is saved (and previews rendered) every N whole rotations, never in the middle of one, so "
      "no saved file has some parts trained more than others. Each save is as large as the model file.",
      minimum=1, maximum=10000, family_only="finetune"),
    P("FAMILY_FT_ROTATE_EVERY", "Epochs per part before the next", INT, 1, "Fine-tune",
      "How many epochs each window trains before the next one takes its place. 1 = move on every epoch.",
      minimum=1, maximum=1000, advanced=True, family_only="finetune"),
    P("FAMILY_FT_MAX_PARTS", "Window size", CHOICE, FT_WINDOW_SIZES[0][0], "Fine-tune",
      "How many parts train together. Auto packs as many as your card holds - the whole model at once when it fits, "
      "so nothing rotates. A smaller cap means more windows and more memory to spare, if Auto runs too close to "
      "your card's limit.", options=tuple(lab for lab, _ in FT_WINDOW_SIZES), strict=True, advanced=True,
      family_only="finetune"),
    P("FAMILY_FT_FUSED", "Step each weight as its gradient arrives (less memory, recommended)", BOOL, True,
      "Fine-tune",
      "Each weight is stepped the moment its gradient arrives and the gradient is freed at once, so only one "
      "gradient is ever held (several GB saved on the large models). Gradient clipping and gradient accumulation "
      "are off with it, because both need every gradient at the same time.", advanced=True, family_only="finetune"),
    P("FAMILY_FT_REG_DIR", "Regularisation images (optional)", DIR, "", "Fine-tune",
      "A folder of ordinary photos of the broader class (men, women, people) with normal detailed captions. They "
      "hold the model's sense of that class in place while your images train - a full fine-tune moves every "
      "weight, so nothing else bounds that drift. Use real photos, not model output: generated images anchor the "
      "model to its own artifacts. Leave empty to train without one.", family_only="finetune_reg"),
    P("FAMILY_FT_REG_MULT", "Regularisation LR x", CHOICE, "0.2", "Fine-tune",
      "The regularisation photos train at this fraction of the learning rate: 0.1-0.3 keeps them a light anchor; "
      "at 1.0 they are a second subject set.", options=FT_REG_MULT, family_only="finetune_reg"),
    P("FAMILY_FAST_ID", "Train identity blocks only", BOOL, False, "Training Parameters",
      "Train only the blocks measured to carry a character's identity (Qwen Image 2.1: blocks 10-14). About 1.5x "
      "faster per step, with likeness very close to a full-model LoRA. For characters and faces, not styles. Not "
      "used for an Edit LoRA.", family_only="fast_id"),
    # TagScribeR's own (Krea 2): fewer blocks to train, and spare VRAM instead of computing blocks twice
    P("KREA2_TRAIN_PART", "Blocks to train", CHOICE, KREA2_PARTS[0], "Training Parameters",
      "All blocks: the full recipe. The later half: the LoRA lives in blocks 14-27 only, so the gradient stops halfway. "
      "A step took about 30% less time on an RX 7900 XT, and about 45% less together with Use spare VRAM for speed "
      "(synthetic test at 256 px). It learns differently and nobody has compared the results yet: try it on a dataset "
      "you know. Not used for sliders or a full fine-tune.", options=KREA2_PARTS, strict=True, family_only="option"),
    P("KREA2_SPARE_VRAM", "Use spare VRAM for speed", BOOL, False, "Memory & Precision",
      "Normally every block is computed twice per step to save memory. This keeps as many blocks in memory as fit in the "
      "VRAM your run leaves free (2.5 GB always stays free), so they are computed once. The training itself does not "
      "change. About 10% less time per step at 256 px on a 20 GB card with every block trained. It helps most at small training sizes; with little room to spare it does nothing. Not used with "
      "Blocks to swap, Compile blocks, an fp8 base, sliders or a full fine-tune.", family_only="option"),
    # Edit LoRAs with extra reference pictures (Fizgig 8.1.1 / 8.1.2), for families whose description has
    # edit_references > 1 (Klein 4, Qwen Image 2.1 10); the strings are pipeline.EDIT_PHOTO_ONLY / EDIT_WITH_EXTRAS
    P("FAMILY_EDIT_PICTURES", "Edit inputs", CHOICE, EDIT_PHOTO_ONLY, "Training Parameters",
      "The photo only: an edit that changes how a photo looks (a grade, a relight, a retouch). The photo + extra "
      "pictures: an edit that brings something from other pictures into it (a person, an object, a place).\n"
      "Your edited photos and their captions are in the dataset folder (photo.png, photo.txt). The Originals folder "
      "holds photo.png at the same crop. The Extra pictures folder holds photo_1.png, photo_2.png ... (any size or "
      "shape; each is resized to the target's pixel count in its own shape). Up to 3 extras for Klein, 9 for Qwen "
      "Image 2.1. Extras may also sit in the Originals folder. Names are not case-sensitive.",
      options=(EDIT_PHOTO_ONLY, EDIT_WITH_EXTRAS), strict=True, family_only="edit_multi"),
    P("FAMILY_EDIT_DIR", "Originals folder", DIR, "", "Training Parameters",
      "Edit LoRA: the folder of original ('before') images, each named like its edited version.",
      family_only="edit"),
    P("FAMILY_EDIT_EXTRAS_DIR", "Extra pictures folder", DIR, "", "Training Parameters",
      "The pictures to bring into the edits (a person, an object, a place). Name each after the photo it belongs "
      "to, adding _1, _2 ...: for beach.png its extras are beach_1.png, beach_2.png. The number is the order the "
      "model sees them in (beach_1 is the second picture after the original): say so in the edit instruction, e.g. "
      "'Put the man from the second picture into this scene.' A photo can have none (it trains as a normal pair) "
      "or up to 3 extras for Klein, 9 for Qwen Image 2.1. Any size or file type. The edit preview photo's own "
      "extras are test_1.png, test_2.png ... in this folder (for test.png). Names are not case-sensitive.",
      family_only="edit_multi"),
    # ---- loss watch -------------------------------------------------------------------------------
    P("KREA2_LOSS_WATCH", "Track hard images", BOOL, False, "Hard images",
      "Watch each image's loss through the run (normalised for the noise level) and flag images that never learn "
      "(stuck), learn oddly (suspect) or are done early (exhausted). See them in Hard images. Batch size 1 only."),
    P("KREA2_PER_IMAGE_LR", "Per-image learning rate", BOOL, False, "Hard images",
      "Also scale each image's step by its verdict: stuck images train gentler (x0.5 down to x0.1), easy ones a "
      "little harder (x1.1). Needs Track hard images."),
    P("KREA2_AUTO_RECAPTION", "Recaption images that stay hard", BOOL, False, "Hard images",
      "Between epochs, re-caption stuck images with the captioner chosen below, re-encode them, and continue. Two "
      "failed attempts and an image is set aside. Captions are saved (with backups)."),
    P("KREA2_WARMUP_LOOK", "Ease in visual outliers", BOOL, False, "Hard images",
      "Images marked as look outliers in a look-score file (tagscriber_look_scores.json) start at x0.4 learning rate and ramp to x1.0 over four epochs.", advanced=True),
    # ---- optimizer --------------------------------------------------------------------------------
    P("OPTIMIZER_TYPE", "Optimizer", CHOICE, "adamw8bit", "Optimizer",
      "How the weights are updated. AdamW 8-bit is the recipe validated upstream, not by TagScribeR (it needs the bitsandbytes package; "
      "without it the run falls back to AdamW with a warning).", options=tuple(OPTIMIZER_NOTES), strict=True),
    P("OPTIMIZER_ARGS", "Optimizer args", TEXT, "", "Optimizer",
      "Extra optimizer settings as key=value pairs, e.g. weight_decay=0.01 betas=0.9,0.99", advanced=True),
    P("GRADIENT_ACCUMULATION", "Gradient accumulation", INT, 1, "Optimizer",
      "Average the gradients of N steps before each update - a bigger effective batch without more VRAM.",
      minimum=1, maximum=256),
    P("MAX_GRAD_NORM", "Max grad norm", FLOAT, 1.0, "Optimizer",
      "Clip the gradient's size to this (0 = no clipping). Also feeds Adaptive LR's clip-ratio stability signal.",
      minimum=0.0),
    P("LR_SCHEDULER", "LR scheduler", CHOICE, "constant", "Optimizer",
      "How the learning rate changes over the run (off while Adaptive LR or Automagic is on).",
      options=SCHEDULERS, strict=True, advanced=True),
    P("LR_WARMUP_STEPS", "Warmup steps", INT, 0, "Optimizer",
      "Ramp the learning rate up from 0 over this many optimizer steps (not with Adaptive LR).", minimum=0,
      advanced=True),
    # ---- memory & precision -----------------------------------------------------------------------
    P("FAMILY_PRECISION", "Base precision", CHOICE, PRECISION_LABELS["auto"], "Memory & Precision",
      "The frozen base model's precision. Auto picks the most precise one that fits your free VRAM (quantising "
      "costs no speed; swapping blocks costs 25-65%).", options=tuple(PRECISION_LABELS.values()), strict=True,
      family_only="precision"),
    P("BLOCKS_SWAP", "Blocks to swap", CHOICE, SWAP_AUTO, "Memory & Precision",
      "Stream this many model blocks between system RAM and the GPU to fit a smaller card (slower). Auto uses as "
      "few as fit. Not with 4-bit NF4.", options=(SWAP_AUTO, "0", "4", "8", "12", "16", "20", "24", "30")),
    # Krea 2 (Fizgig lora_trainer_gui.py:5853-5880, krea2/trainer.py): torch.compile of the DiT blocks. A driver option.
    P("COMPILE_BLOCKS", "Compile blocks (torch.compile)", CHOICE, "Auto", "Memory & Precision",
      "Auto turns torch.compile on only when this run is long enough to repay it. It fuses the per-matmul quantise / "
      "dequantise work that bounds the quantised paths but costs a compile pause first, so a short run is slower "
      "overall. Krea 2 (measured upstream on NVIDIA, not by TagScribeR): about 2x per step on INT8, 1.28x on 4-bit, break-even about "
      "600 steps on INT8, 1200 on 4-bit. Qwen Image 2.1: 1.43x on INT8, 1.15x on bf16, no extra memory; Auto compiles "
      "runs of 300+ steps on INT8 and 800+ on bf16, never 4-bit (On still does). It mainly benefits NVIDIA cards: "
      "on AMD ROCm Auto leaves it OFF (On overrides that: about 5% faster per step on an RX 7900 XT, after a pause for each new picture shape). Needs Triton "
      "and, on Windows, the C++ Build Tools. Never used with Blocks to swap. Outside = On with the gradient "
      "checkpoint kept outside the compiled region (the high-resolution fit, chosen automatically when needed).",
      options=("Auto", "On", "Off", "Outside"), advanced=True, family_only="option"),
    P("SAVE_STATE", "Save state at each checkpoint", BOOL, True, "Memory & Precision",
      "Also save the optimizer and training state with each checkpoint, so a run can be resumed or extended."),
    P("SAVE_STATE_ON_TRAIN_END", "Save state at the end", BOOL, True, "Memory & Precision",
      "Save a resumable state when the run finishes (to train more epochs later)."),
    P("KEEP_LAST_N_STATES", "Keep last N states", INT, 2, "Memory & Precision",
      "Older state folders are deleted to save disk space (at least 1 is always kept). Ignored while Keep every "
      "state is on.", minimum=1, maximum=1000),
    P("KEEP_ALL_STATES", "Keep every state", BOOL, False, "Memory & Precision",
      "Never delete a state folder: one stays for each saved checkpoint, so you can resume from any of them. Needs "
      "Save state at each checkpoint. They add up: a Krea 2 state is about 300 MB at rank 8 and 600 MB at rank 16."),
    # ---- timesteps --------------------------------------------------------------------------------
    P("MIN_TIMESTEP", "Noise range min", FLOAT, 0.0, "Timesteps",
      "The lowest noise level trained (0-1). Raising it trains only coarse structure.", minimum=0.0, maximum=1.0,
      advanced=True),
    P("MAX_TIMESTEP", "Noise range max", FLOAT, 1.0, "Timesteps",
      "The highest noise level trained (0-1). Lowering it trains only fine detail / style.", minimum=0.0,
      maximum=1.0, advanced=True),
    # SDXL-family extensions (TagScribeR, NOT Fizgig: kohya sd-scripts options). All default OFF, so a run with them
    # untouched is the plain recipe. Passed to the driver as driver_options (see DRIVER_OPTIONS).
    P("SDXL_MIN_SNR_GAMMA", "Min-SNR gamma", FLOAT, 0.0, "Timesteps",
      "Extension (off = 0). Down-weights the easy, low-noise timesteps so the loss is balanced across noise levels "
      "(Hang et al. 2023, kohya's --min_snr_gamma). 5 is the usual value; try it if training looks unstable or "
      "converges slowly. Applies to SDXL-family models only.", minimum=0.0, maximum=20.0, advanced=True,
      family_only="option"),
    P("SDXL_NOISE_OFFSET", "Noise offset", FLOAT, 0.0, "Timesteps",
      "Extension (off = 0). Adds a small per-channel brightness shift to the training noise so the LoRA can learn "
      "very dark and very bright images (kohya's --noise_offset). 0.03-0.05 is typical; leave off for v-prediction "
      "models that already use zero-terminal-SNR. Applies to SDXL-family models only.", minimum=0.0, maximum=1.0,
      advanced=True, family_only="option"),
    P("SDXL_LOCON", "Also train convolutions (LoCon)", BOOL, False, "Training Parameters",
      "Extension (off). Besides the attention and feed-forward layers, also train the 3x3 convolutions of the "
      "ResNet blocks and the up / down samplers (kohya's conv_dim / LyCORIS LoCon), at the same rank. Bigger file, "
      "more capacity for style; the file still loads in A1111 and ComfyUI. Applies to SDXL-family models only.",
      advanced=True, family_only="option"),
    # FLUX.2 Klein extensions: Fizgig's keys and defaults (lora_trainer_gui.py settings 2158-2165, PRESETS 1877-1898,
    # ARCHITECTURES["Flux 2 Klein Base 9B"] timestep_sampling flux2_shift). Passed to the driver as driver_options.
    P("TARGET_LAYERS", "Model area to train", CHOICE, "Full Model", "Training Parameters",
      "Which part of the model the LoRA trains (Klein). Identity = single blocks 1-16, Style and Style+Composition = "
      "all 8 double blocks + single 0-1, Details = single blocks 12-23, Custom = the blocks named below. Style also "
      "pairs with late timesteps (0-0.4).",
      options=("Full Model", "Identity", "Style", "Style+Composition", "Details", "Custom"), strict=True,
      family_only="option"),
    P("TRAINING_BLOCKS", "Custom blocks", TEXT, "", "Training Parameters",
      "Model area Custom only: comma-separated blocks, e.g. double_0, double_1, single_5 (8 "
      "double blocks 0-7, 24 single blocks 0-23). Empty trains the full model.", advanced=True,
      family_only="option"),
    P("TIMESTEP_SAMPLING", "Timestep sampling", CHOICE, "flux2_shift", "Timesteps",
      "How noise levels are drawn each step. flux2_shift (default) is the resolution-shifted sigmoid Klein uses; "
      "the others are alternatives: sigma, uniform, sigmoid, shift, flux_shift, logsnr, qinglong_flux.",
      options=("sigma", "uniform", "sigmoid", "shift", "flux_shift", "flux2_shift", "logsnr", "qinglong_flux"),
      strict=True, advanced=True, family_only="option"),
    P("DISCRETE_FLOW_SHIFT", "Flow shift", FLOAT, 3.0, "Timesteps",
      "Only for timestep sampling 'shift': the fixed shift t = t*s / (1 + (s-1)*t).", minimum=0.0, maximum=20.0,
      advanced=True, family_only="option"),
    P("SIGMOID_SCALE", "Sigmoid scale", FLOAT, 1.0, "Timesteps",
      "Scales the random number before the sigmoid (sigmoid, shift, flux_shift, flux2_shift, qinglong_flux); "
      "larger spreads the noise levels toward both ends.", minimum=0.0, maximum=20.0, advanced=True,
      family_only="option"),
    P("LOGIT_MEAN", "Logit mean", FLOAT, 0.0, "Timesteps", "logsnr and qinglong_flux sampling: the mean of the "
      "log signal-to-noise draw.", minimum=-20.0, maximum=20.0, advanced=True, family_only="option"),
    P("LOGIT_STD", "Logit std", FLOAT, 1.0, "Timesteps", "logsnr and qinglong_flux sampling: the spread of the "
      "log signal-to-noise draw.", minimum=0.0, maximum=20.0, advanced=True, family_only="option"),
    P("ATTENTION_MECHANISM", "Attention mechanism", CHOICE, "sdpa", "Memory & Precision",
      "sdpa runs on any GPU. flash3 needs flash-attn and a Hopper or Blackwell card (H100, RTX 5090).",
      options=("sdpa", "flash3"), strict=True, advanced=True, family_only="option"),
    P("PRESERVE_DISTRIBUTION", "Preserve distribution shape", BOOL, False, "Timesteps",
      "With a noise range set: keep drawing until the noise levels fall inside it (the natural curve, cut off) "
      "instead of squeezing the whole curve into the range.", advanced=True, family_only="option"),
    # MiniMax H3 options: Fizgig 7.0.1's family options (families/minimax.py OPTIONS), their H3_* keys and labels, so
    # its presets import unchanged; the old MINIMAX_* keys are mapped by training/presets.py. Passed to the driver as
    # driver_options (DRIVER_OPTIONS below).
    P("H3_TRAIN_BASE", "Training base", CHOICE, H3_BASES[0], "Training Parameters",
      "MiniMax H3: the model the LoRA trains on. First/last frame (fl2va) is the standard base. Reference (ref2va) "
      "is a different fine-tune, the one ComfyUI's Reference-to-Video workflow loads: pick it if the LoRA will be "
      "used there (set the DiT (reference) file under Model files).", options=H3_BASES, family_only="option"),
    P("H3_STRUCTURE", "Noise emphasis", CHOICE, H3_STRUCTURES[0], "Timesteps",
      "MiniMax H3: how the run spreads its steps over the noise range. Likeness and Style puts 60% of the steps on "
      "nearly clean images (the tuned default for stills). Model default is the reference trainer's schedule, "
      "weighted to movement and composition (8%). Custom uses the Low-noise share below.", options=H3_STRUCTURES,
      family_only="option"),
    P("H3_LOWNOISE_PCT", "Low-noise share (%)", FLOAT, 60.0, "Timesteps",
      "MiniMax H3, Noise emphasis Custom only: the share of steps drawn from the clean half of the noise range "
      "(below sigma 0.5), where detail and identity are learned. 50 is the plain uniform schedule. It maps to "
      "the schedule shift (1 - P) / P.", minimum=1.0, maximum=99.0, family_only="option"),
    P("H3_HIGHNOISE_LR_PCT", "High-noise learning rate (%)", FLOAT, 100.0, "Timesteps",
      "MiniMax H3: scales the learning rate of the steps in the noisy half (sigma 0.5 and above): pose, framing, "
      "face shape. Best left at 100 unless you are experimenting. Values outside 0-100 are clamped. "
      "No effect with Automagic v3, which sets its own rate.", advanced=True, family_only="option"),
    P("H3_LIKENESS_MODE", "Blocks preset", CHOICE, "Default", "Training Parameters",
      "MiniMax H3: which of the 50 blocks the LoRA trains. Default = blocks 20-49: high quality, versatile, best at "
      "keeping the model's priors, and the quickest steps. More Blocks = 6-49: less preservation of the priors; may "
      "help a motion concept, not a likeness upgrade. Blocks 0-5 stay out either way (they deform anatomy and "
      "colour). Off = the blocks you type in Blocks to train.",
      options=("Default", "More Blocks", "Off · hand-pick the blocks in Blocks to train"), family_only="option"),
    P("H3_BLOCKS", "Blocks to train", TEXT, "all", "Training Parameters",
      "MiniMax H3, Blocks preset Off only: blocks as numbers and ranges, e.g. 6-49 or 3-12, 14-15, 22, 31-33 "
      "(0-49; 'all' = every block, h3blk_N ids work too). Measured answers: 6-49 for the whole model (More Blocks) "
      "and 20-49 for likeness (Default). A typo stops the run instead of training a different set.", advanced=True,
      family_only="option"),
    P("H3_ADAPTER", "Training adapter", CHOICE, H3_ADAPTERS[0], "Training Parameters",
      "MiniMax H3: a frozen helper LoRA that de-distills the base while yours learns: on at 1.0 for every training "
      "step, off for previews, never in your saved file. Circlestone (one file for both bases) trains sharper LoRAs "
      "from photos. Ostris learns a video look faster; for a still-image dataset Circlestone is the better pick. Set "
      "the file under Model files.", options=H3_ADAPTERS, family_only="option"),
    P("H3_ADAPTER_RAMP", "LoRA-size-relative learning rate", CHOICE, H3_RAMPS[0], "Optimizer",
      "MiniMax H3: makes the learning rate a ceiling the run climbs toward. Each step is held at this fraction of "
      "the LoRA's current size, starting at 10% of the rate and rising as the LoRA grows (a new LoRA is easily "
      "damaged by a full step). Set the learning rate where you want to end up. No effect with Automagic v3.",
      options=H3_RAMPS, advanced=True, family_only="option"),
    P("H3_TRAIN_REFINER", "Train the text token refiner", BOOL, False, "Training Parameters",
      "MiniMax H3, recommended off: the refiner sets how every prompt is read; training it softens output and makes "
      "previews judder between epochs. It does not affect trigger words. It trains only with Blocks preset "
      "Off and Blocks to train 'all' (the other modes stop the backward before it).", advanced=True,
      family_only="option"),
    # MOSS-Image's two options (Fizgig 8.7.3 families/moss_image.py:260-271, its keys and labels)
    P("MOSS_LORA_SFT", "Train attention only", BOOL, False, "Training Parameters",
      "MOSS-Image: a LoRA or a fine-tune trains only attention (q, k, v, o), not the feed-forward layers. "
      "Recommended when the model you train on is MOSS-Image SFT or a fine-tune of it, where training the "
      "feed-forward layers breaks anatomy. Uses less VRAM, so a fine-tune fits a smaller card. On the Base model "
      "(the usual choice) leave it off: there it may cost quality or slow convergence.", family_only="option"),
    P("MOSS_LOWNOISE_PCT", "Low-noise share (% of steps)", TEXT, "30", "Timesteps",
      "MOSS-Image: the share of training steps on nearly-clean images (noise below half), where faces and fine "
      "detail are refined. 30 is the default, an experimental figure from upstream; empty = the model's own schedule, "
      "about 11%. A number strictly between 0 and 100.", family_only="option"),
    # ---- dataset ----------------------------------------------------------------------------------
    P("DATASET_MEGAPIXELS", "Training size", CHOICE, "0.25", "Dataset",
      "The training resolution: a pixel side (512 px = the area of a 512x512 square) or an area in megapixels (0.5 is "
      "704x704). Pictures keep their shape: they are grouped by aspect ratio at about this many pixels. Higher = "
      "sharper but slower and more VRAM. 256 px is the fastest and good for a quick test; it learns shapes and "
      "colours, not fine detail.",
      options=("256 px", "512 px", "768 px", "1024 px", "0.25", "0.37", "0.5", "0.75", "1.0", "1.5", "2.0", "2.4", "3.0", "4.2")),
    P("STAGE_MP", "Small start size", CHOICE, "Off", "Dataset",
      "Trains the first part of the run at this smaller size and the rest at Training size. The small steps are much "
      "faster and teach shape and pose; the full-size part adds the detail. The likeness can arrive a little later, so "
      "allow a few more epochs. Must be below Training size. Ordinary LoRA runs at batch size 1 only: not edits, "
      "sliders or fine-tunes. The small copies are cached beside the full-size ones.",
      options=("Off", "256 px", "512 px", "768 px", "0.25", "0.37", "0.5", "0.75"), family_only="stages"),
    P("STAGE_UNTIL", "Small start lasts", CHOICE, "30%", "Dataset",
      "The share of the epochs trained at Small start size. The change to the full size is spread over a tenth of the "
      "run.", options=("20%", "30%", "50%", "70%"), family_only="stages"),
    P("DATASET_BATCH_SIZE", "Batch size", INT, 1, "Dataset",
      "Images per step. Families with variable-length conditioning (Qwen Image) train at 1 - use Gradient "
      "accumulation for a bigger effective batch. Hard-image tracking needs 1.", minimum=1, maximum=64),
    P("DATASET_CAPTION_EXT", "Caption extension", TEXT, ".txt", "Dataset",
      "The caption file next to each image (image.png + image.txt).", advanced=True),
    P("ENABLE_BUCKET", "Aspect-ratio buckets", BOOL, True, "Dataset",
      "Group images by aspect ratio so nothing is squashed (off = everything cropped to a square).", advanced=True),
    P("BUCKET_NO_UPSCALE", "Never upscale", BOOL, True, "Dataset",
      "Images smaller than the target keep their own size instead of being enlarged.", advanced=True),
    P("DATASET_REPEATS", "Repeats", INT, 1, "Dataset",
      "Show each image this many times per epoch.", minimum=1, maximum=100, advanced=True),
    # ---- caption augmentation (TagScribeR extension, off by default) ----------------------------------
    P("CAPTION_SHUFFLE_VARIANTS", "Shuffled tag variants", INT, 0, "Caption augmentation (extension)",
      "TagScribeR extension (off = 0). Cache this many shuffled-tag versions of each caption and pick one at random "
      "each step - common for booru-tag datasets. Costs one text-encoder pass per variant at caching time.",
      minimum=0, maximum=16, advanced=True),
    P("CAPTION_KEEP_TOKENS", "Keep first N tags", INT, 0, "Caption augmentation (extension)",
      "With shuffling: the first N comma-separated tags (e.g. your trigger word) stay in front.", minimum=0,
      maximum=32, advanced=True),
    P("CAPTION_DROPOUT", "Caption dropout", FLOAT, 0.0, "Caption augmentation (extension)",
      "TagScribeR extension (off = 0). The fraction of steps trained with an empty caption (MiniMax H3's reference "
      "trainer uses 0.05). Helps a LoRA work without its exact caption.", minimum=0.0, maximum=0.5, advanced=True),
    # ---- metadata ---------------------------------------------------------------------------------
    P("METADATA_TITLE", "Title", TEXT, "", "Metadata", "Shown by model browsers. Empty = the LoRA name.",
      advanced=True),
    P("METADATA_AUTHOR", "Author", TEXT, "", "Metadata", "Your name or handle.", advanced=True),
    P("METADATA_DESCRIPTION", "Description", TEXT, "", "Metadata",
      "Empty = the last preview prompt.", advanced=True),
    P("METADATA_LICENSE", "License", TEXT, "", "Metadata",
      "e.g. the base model's licence. Qwen Image 2.1 is under the Qwen Research License (non-commercial).",
      advanced=True),
    P("METADATA_TAGS", "Tags", TEXT, "", "Metadata", "Comma-separated keywords.", advanced=True),
    P("METADATA_TRIGGER_PHRASE", "Trigger phrase", TEXT, "", "Metadata",
      "The word that activates the LoRA. Empty = the dataset's subject / trigger from Auto Caption.", advanced=True),
    P("METADATA_THUMBNAIL", "Thumbnail", TEXT, "", "Metadata",
      "Empty = each checkpoint carries its own epoch's preview. 'off' = no thumbnail, or an image path.",
      advanced=True),
    # ---- samples (run-only, not in presets) ----------------------------------------------------------
    P("SAMPLE_ENABLED", "Render previews", BOOL, True, "Samples",
      "Render sample images during training with the LoRA so far (on the training model itself; a preview failure "
      "never stops the run).", preset=False),
    P("SAMPLE_PROMPT", "Preview prompts", MULTILINE, "A high quality photo", "Samples",
      "One prompt per line. Include your trigger word. Lines starting with # are ignored.", preset=False),
    P("SAMPLE_WIDTH", "Width", INT, 0, "Samples", "Preview width (0 = the family default).", preset=False,
      minimum=0, maximum=4096),
    P("SAMPLE_HEIGHT", "Height", INT, 0, "Samples", "Preview height (0 = the family default).", preset=False,
      minimum=0, maximum=4096),
    P("SAMPLE_STEPS", "Steps", INT, 0, "Samples", "Sampling steps (0 = the family default).", preset=False,
      minimum=0, maximum=200),
    P("SAMPLE_SEED", "Seed", INT, 1234, "Samples",
      "Preview seed (each prompt adds 1). 0 = a new random seed every round.", preset=False, minimum=0),
    P("SAMPLE_EVERY_N_EPOCHS", "Every N epochs", INT, 1, "Samples", "0 = no previews during training.",
      preset=False, minimum=0, maximum=1000),
    P("SAMPLE_AT_FIRST", "Preview before training", BOOL, True, "Samples",
      "Render a set before the first step - the base model's look, for comparison.", preset=False),
    P("SAMPLE_CFG_SCALE", "CFG", FLOAT, 0.0, "Samples",
      "Guidance scale (0 = the family default; with a speed LoRA, its own CFG). Above 1 the negative prompt is used.", preset=False, minimum=0.0,
      maximum=30.0),
    P("SAMPLE_NEGATIVE", "Negative prompt", TEXT,
      "blurry, low detail, noisy, washed out, oversaturated, distorted anatomy, extra limbs, duplicate objects, text, "
      "watermark, logo, frame, cropped subject, flat lighting, muddy colors", "Samples",
      "Used only when CFG is above 1.", preset=False),
    P("FAMILY_TURBO_STRENGTH", "Turbo LoRA strength", FLOAT, -1.0, "Samples",
      "The family's speed LoRA for fast previews (needs its file under Model files). 0 = previews without it; "
      "-1 = the family default.", preset=False, minimum=-1.0, maximum=2.0, family_only="speed"),
    # MiniMax H3's Turbo row (Fizgig 7.0.1 "N steps at M%": FAMILY_TURBO_STEPS / FAMILY_TURBO_PACE; Steps stays the
    # plain-model count)
    P("FAMILY_TURBO_STEPS", "Turbo steps", INT, 6, "Samples",
      "Preview steps with the Turbo LoRA (needs its file under Model files). Steps above is the count without it.",
      preset=False, minimum=1, maximum=200, family_only="turbo_pace"),
    P("FAMILY_TURBO_PACE", "Turbo strength (%)", FLOAT, 75.0, "Samples",
      "The Turbo LoRA's strength in previews, in percent (75 is the pairing fast ComfyUI renders use). 0 = previews "
      "without it, at the plain Steps. Clamped to 200.", preset=False, minimum=0.0, family_only="turbo_pace"),
    # Klein's Distilled previews (Fizgig 7.0.1 "Use Distilled model for samples", CACHE_SAMPLE_MODEL, inference INT8)
    P("SAMPLE_USE_DISTILLED", SAMPLE_CHECKPOINT_TICK, BOOL, True, "Samples",
      "Render previews on the Distilled model (set its file under Model files): 4 steps, no CFG, ComfyUI's Euler "
      "simple schedule, so they look like ComfyUI renders of your LoRA. The training model steps aside while they "
      "render. Ticking it (with its file set) moves Steps and CFG to the Distilled's own 4 and 1; unticking it moves "
      "them back to the training model's. A Steps or CFG you typed is kept, unless it equals one of the two defaults "
      "(the plain model's or the Distilled's), which the tab and the trainer treat as untouched. "
      "CFG above 1 brings the negative prompt. Without the file, previews use the training model.", preset=False, family_only="preview_ckpt"),
    P("CACHE_SAMPLE_MODEL", "Keep the sample model in RAM", CHOICE, "auto", "Samples",
      "Keeps the ~10 GB Distilled model in system RAM between epochs so it isn't read from disk every time (a few "
      "seconds per epoch saved). auto = only when at least 18 GB of RAM is free; off = reload each time. Only used "
      "when the Distilled model isn't block-swapped (24 GB+ cards).", options=("auto", "on", "off"), preset=False,
      advanced=True, family_only="preview_ckpt"),
    P("PREVIEW_INT8", "INT8 sample model", BOOL, False, "Samples",
      "Quantise the Distilled sample model to INT8 at load: less VRAM and faster previews on GPUs with INT8 matmuls "
      "(NVIDIA 30-series and newer). Previews only; training is not affected.", preset=False, advanced=True,
      family_only="preview_ckpt"),
    P("FAMILY_EDIT_REF", "Edit preview photo", PATH, "", "Samples",
      "Edit LoRA: the photo every preview applies the edit to (empty = the first original).", preset=False,
      family_only="edit"),
    P("FAMILY_EDIT_CAPTION", "Edit instruction", TEXT, "", "Samples",
      "Edit LoRA: the preview instruction (empty = the first edited image's caption).", preset=False,
      family_only="edit"),
)

BY_KEY: dict[str, Param] = {p.key: p for p in PARAMS}

# family-extension parameters -> the keyword `driver.configure()` receives (see FamilyDescription.family_options)
DRIVER_OPTIONS = {"SDXL_MIN_SNR_GAMMA": "min_snr_gamma", "SDXL_NOISE_OFFSET": "noise_offset", "SDXL_LOCON": "locon"}
DRIVER_OPTIONS.update({"TARGET_LAYERS": "target_layers", "TRAINING_BLOCKS": "training_blocks",
                       "TIMESTEP_SAMPLING": "timestep_sampling", "DISCRETE_FLOW_SHIFT": "discrete_flow_shift",
                       "SIGMOID_SCALE": "sigmoid_scale", "LOGIT_MEAN": "logit_mean", "LOGIT_STD": "logit_std",
                       "PRESERVE_DISTRIBUTION": "preserve_distribution"})
DRIVER_OPTIONS.update({"COMPILE_BLOCKS": "compile_blocks"})
DRIVER_OPTIONS.update({"ATTENTION_MECHANISM": "attention_mechanism"})
DRIVER_OPTIONS.update({"MOSS_LORA_SFT": "lora_sft", "MOSS_LOWNOISE_PCT": "lownoise_pct"})
DRIVER_OPTIONS.update({"H3_STRUCTURE": "structure", "H3_LOWNOISE_PCT": "lownoise_pct",
                       "H3_HIGHNOISE_LR_PCT": "highnoise_lr_pct", "H3_LIKENESS_MODE": "likeness_mode",
                       "H3_BLOCKS": "blocks", "H3_ADAPTER_RAMP": "adapter_ramp", "H3_TRAIN_REFINER": "train_token_refiner"})
PRESET_KEYS = tuple(p.key for p in PARAMS if p.preset)


def defaults() -> dict:
    return {p.key: p.default for p in PARAMS}


def options_for(param: Param, desc=None) -> tuple:
    """The options a family offers for a choice parameter (Fizgig filters optimizers, network types, precisions)."""
    if desc is None:
        return param.options
    if param.key == "OPTIMIZER_TYPE":
        return tuple(desc.optimizers)
    if param.key == "NETWORK_TYPE":
        return tuple(NETWORK_LABELS[t] for t in desc.network_types if t in NETWORK_LABELS)
    if param.key == "FAMILY_PRECISION":
        return (PRECISION_LABELS["auto"],) + tuple(PRECISION_LABELS[p] for p in desc.precisions)
    if param.key == "FAMILY_EMA" and desc.ema_short_run:
        return param.options + (EMA_SHORT,)
    return param.options


def first_token(value) -> str:
    return str(value).split(" ")[0]


def match_option(value, options) -> str | None:
    """Fizgig's combobox rule: an exact option, else the option whose first token matches ("2e-4" selects
    "2e-4 - rank 4/8 only"), else None."""
    s = str(value)
    if s in options:
        return s
    tok = first_token(s)
    for opt in options:
        if first_token(opt) == tok:
            return str(opt)
    return None


# Keys whose value is a place on disk. A preset that sets one is worth a note (presets.apply).
PATH_KEYS = ("LORA_OUTPUT_DIR", "FAMILY_EDIT_DIR", "FAMILY_EDIT_EXTRAS_DIR", "FAMILY_SLIDER_DIR", "FAMILY_FT_REG_DIR",
             "CONTEXT_LORA_PATH", "METADATA_THUMBNAIL")

# Image file extensions a caption file must never use (writing a caption there would overwrite the picture).
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".jxl", ".avif"}


def check_caption_ext(value) -> str:
    """The caption extension if it can be one (".txt"); "" passes (the default is used). Raises ValueError for an
    image extension - a caption written there replaces the image - or for one that is not ".something"."""
    ext = "" if value is None else str(value).strip()
    if not ext:
        return ext
    image_exts = set(_IMAGE_EXTS)
    try:
        from training.dataset import IMAGE_EXTENSIONS
        image_exts |= {e.lower() for e in IMAGE_EXTENSIONS}
    except Exception:  # noqa: BLE001 - dataset needs numpy; the fixed list above already covers the image types
        pass
    if not ext.startswith(".") or ext == "." or "/" in ext or "\\" in ext:
        raise ValueError(f"Caption extension {ext!r} must look like .txt (a dot, then letters)")
    if ext.lower() in image_exts:
        raise ValueError(f"Caption extension {ext!r} is an image type - captions written there would overwrite "
                         f"your pictures. Use .txt or .caption")
    return ext


def coerce(param: Param, value):
    """A stored value as the parameter's type (Fizgig stores numbers as typed strings). Raises ValueError."""
    if param.kind == BOOL:
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return bool(value)
    if param.kind == INT:
        v = int(float(str(value).strip()))
    elif param.kind == FLOAT:
        v = float(str(value).strip())
    else:
        if param.key == "DATASET_CAPTION_EXT":
            return check_caption_ext(value)
        return "" if value is None else str(value)
    if param.minimum is not None and v < param.minimum:
        raise ValueError(f"{param.label} must be at least {param.minimum:g}")
    if param.maximum is not None and v > param.maximum:
        raise ValueError(f"{param.label} must be at most {param.maximum:g}")
    return v


def family_shows(param: Param, desc) -> bool:
    """Whether the family declares the feature a family_only parameter belongs to."""
    f = param.family_only
    if not f or desc is None:
        return True
    if f == "adapter":
        return bool(desc.training_adapter)
    if f == "ema":
        return bool(desc.ema_default)
    if f == "precision":
        return len(desc.precisions) > 1
    if f == "lokr":
        return "lokr" in desc.network_types
    if f == "edit":
        return bool(desc.edit_training)
    if f == "edit_multi":
        return bool(desc.edit_training and int(getattr(desc, "edit_references", 1)) > 1)
    if f == "preview_ckpt":
        return bool(desc.train_preview_checkpoint)
    if f == "fast_id":
        return bool(desc.identity_blocks)
    if f == "slider":
        return bool(desc.slider_training)
    if f == "slider_ultra":
        return bool(desc.slider_training and desc.slider_ultra_blocks)
    if f == "finetune":
        return bool(getattr(desc, "finetune", False))
    if f == "finetune_reg":
        return bool(getattr(desc, "finetune", False) and getattr(desc, "ft_regularisation", True))
    if f == "speed":
        return bool(desc.preview_speed()) and not desc.samples_turbo_pace
    if f == "turbo_pace":
        return bool(desc.preview_speed()) and desc.samples_turbo_pace
    if f == "stages":
        return bool(getattr(desc, "size_stages", True))
    if f == "option":
        return param.key in desc.family_options
    return True


@dataclass
class ApplyReport:
    applied: dict = field(default_factory=dict)
    refused: list = field(default_factory=list)      # (key, value, reason) - shown as console / status lines
    ignored: list = field(default_factory=list)      # unknown keys (forward / backward compatibility)
    notes: list = field(default_factory=list)        # info lines, e.g. a legacy key that was mapped (not a refusal)
    # (key, what it switches on) for a training mode this app does not have yet: the whole preset was refused
    blocked: list = field(default_factory=list)

    def messages(self) -> list:
        return [f"[preset] refused: {k} switches on {what}, which TagScribeR cannot train yet - nothing was changed "
                f"(it would otherwise run as an ordinary LoRA)" for k, what in self.blocked] + [f"[preset] {k}: saved value {v!r} isn't offered here - keeping the current one ({why})"
                for k, v, why in self.refused] + list(self.notes)
