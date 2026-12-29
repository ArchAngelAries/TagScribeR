# Ported from Fizgig (https://github.com/shootthesound/Fizgig) src/fizgig/families/cache.py (with the batching and
# stale-cache cleanup of src/fizgig/scripts/cache_latents.py / cache_text.py).
# Copyright 2026 Peter Neill. Licensed under the Apache License, Version 2.0 (see THIRD_PARTY_NOTICES.md).
# Changes for TagScribeR: reads the run's dataset.json (training/dataset.py) instead of a TOML; `[cache] stage i/N`
# progress lines for the Train tab; the optional caption-shuffle variants and caption-dropout empty caption.
"""Caching for any family: VAE latents or text conditioning, through the family driver.

    python -m training.cache --family qwen_image21 --stage latents --dataset RUN/dataset.json --model VAE
    python -m training.cache --family qwen_image21 --stage text    --dataset RUN/dataset.json --model TE

Latents are stored as `latent_{h}x{w}` (+ `latent_control_{i}_{h}x{w}` for edit pairs: the first at the target's
bucket, a multi-picture edit's extra references at their own shape); conditioning as `cond__<driver key>` with the
caption in the metadata, so --skip_existing re-encodes exactly the captions that changed. Cache files whose image is
gone are removed afterwards (unless --keep_cache).
"""
import argparse
import logging
import os
import re
import sys

import torch

logger = logging.getLogger("training.cache")
FORMAT_VERSION = "1.0.0"
# Bumped when the way latents are ENCODED changes, so --skip_existing re-encodes caches written the old way.
#   2: the VAEs' wide single-head attention is computed correctly (training/modules/wide_attention.py). Caches
#      without this mark may have been encoded through the broken built-in attention on AMD ROCm.
LATENT_REV = "2"


def release_between_pictures():
    """On AMD (ROCm) hand the allocator's cache back after each picture (Fizgig #389): every picture is encoded at its own
    bucket shape, AMD's convolutions keep a large work buffer per shape, and the pile spills to slow shared memory."""
    if getattr(torch.version, "hip", None) and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _clean(t, what, key):
    t = t.detach().cpu().contiguous()
    if t.is_floating_point() and torch.isnan(t).any():
        logger.warning(f"NaN in {what} for {key} - replaced with 0")
        t[torch.isnan(t)] = 0
    return t


def _dtype_str(dt) -> str:
    return str(dt).replace("torch.", "")


def source_stamp(path) -> str:
    """'mtime_ns:bytes' of an image file ("" if it cannot be read): what a cache records about the picture it was
    made from, so an in-place edit at the same pixel size is noticed."""
    try:
        st = os.stat(path)
    except (OSError, TypeError):
        return ""
    return f"{st.st_mtime_ns}:{st.st_size}"


def control_stamps(item) -> str:
    """The same stamp for each of an item's partner (before / other-pole) images, comma-joined."""
    return ",".join(source_stamp(p) for p in (item.control_paths or []))


def save_latents(desc, item, latent, controls=()):
    from safetensors.torch import save_file
    _, h, w = latent.shape
    os.makedirs(os.path.dirname(item.latent_cache_path), exist_ok=True)
    sd = {f"latent_{h}x{w}": _clean(latent, "latent", item.item_key)}
    for i, c in enumerate(controls):
        sd[f"latent_control_{i}_{c.shape[-2]}x{c.shape[-1]}"] = _clean(c, "control latent", item.item_key)
    save_file(sd, item.latent_cache_path, metadata={
        "architecture": desc.arch_id, "width": str(item.original_size[0]), "height": str(item.original_size[1]),
        "dtype": _dtype_str(latent.dtype), "format_version": FORMAT_VERSION, "latent_rev": LATENT_REV,
        "source_stamp": source_stamp(item.image_path), "control_stamps": control_stamps(item)})


def latent_rev(path) -> str:
    """The encoder revision a latent cache was written with ("" for caches from before the mark). Header only."""
    try:
        from safetensors import safe_open
        with safe_open(path, framework="pt") as f:
            return (f.metadata() or {}).get("latent_rev", "")
    except Exception:
        return ""


def _newer_than(files, cache_path) -> bool:
    """Is any of `files` newer than the cache file (Fizgig 8.4.0's rule, scripts/cache_latents.py `_newer`)?"""
    try:
        cache_t = os.path.getmtime(cache_path)
        return any(os.path.getmtime(p) > cache_t for p in files if p)
    except (OSError, TypeError, ValueError):
        return False


def _stamps_differ(old, new, files, cache_path) -> bool:
    """Do two comma-joined 'mtime_ns:bytes' stamps describe changed files? A size change always counts. A change of
    the time alone counts only when a file is also newer than the cache: FAT32 shifts reported times by an hour at a
    daylight-saving change and cloud sync re-touches files, which must not re-encode a whole dataset."""
    if old == new:
        return False
    a, b = old.split(","), new.split(",")
    if len(a) != len(b) or any(x.partition(":")[2] != y.partition(":")[2] for x, y in zip(a, b)):
        return True
    return _newer_than(files, cache_path)


def latent_source_changed(path, item) -> bool:
    """Was the picture (or a partner image) changed after this latent cache was written? A cache with a stamp is
    compared with the files' mtime_ns and size now. A cache from before the stamp is judged the way Fizgig 8.4.0 does
    (scripts/cache_latents.py `_newer`): re-encoded only if the image is newer than the cache file, otherwise KEPT -
    no one-time full re-encode of every existing cache."""
    try:
        from safetensors import safe_open
        with safe_open(path, framework="pt") as f:
            md = f.metadata() or {}
    except Exception:
        return False
    if "source_stamp" in md:
        return (_stamps_differ(md.get("source_stamp", ""), source_stamp(item.image_path), [item.image_path], path)
                or _stamps_differ(md.get("control_stamps", ""), control_stamps(item), item.control_paths or [], path))
    return _newer_than([item.image_path, *(item.control_paths or [])], path)


def _ref_sizes(item):
    """'WxH,WxH' of an item's before-images as cached (the text cache is only valid at these)."""
    return ",".join(f"{c.shape[1]}x{c.shape[0]}" for c in (item.control_content or []))


def save_cond(desc, item, cond, refs="", path=None, caption=None, stamp=""):
    """Write one conditioning file (the item's own text cache unless `path` is given, e.g. a shuffle variant)."""
    from safetensors.torch import save_file
    path = path or item.text_encoder_output_cache_path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    md = {"architecture": desc.arch_id, "caption1": item.caption if caption is None else caption,
          "format_version": FORMAT_VERSION}
    if desc.text_cache_rev:
        md["text_rev"] = desc.text_cache_rev
    if refs:
        md["reference_sizes"] = refs
    if stamp:
        md["reference_stamp"] = stamp
    tmp = path + ".tmp"
    save_file({f"cond__{k}": _clean(v, k, item.item_key) for k, v in cond.items()}, tmp, metadata=md)
    os.replace(tmp, path)          # the trainer may read this file mid-run (loss-watch caption fixes)


def cached_matches(path, caption, refs="", rev="", stamp="", partners=()):
    """An existing text cache that still fits: same caption, same before-image sizes and the family's current text
    encoding revision (FamilyDescription.text_cache_rev). With `stamp` (the before-images' mtime_ns and size), a
    cache that recorded one must agree (_stamps_differ); a cache from before the stamp is kept unless a partner image
    is newer than it (the latent caches' fallback)."""
    from safetensors import safe_open
    try:
        with safe_open(path, framework="pt") as f:
            md = f.metadata() or {}
    except Exception:
        return False
    if not (md.get("caption1") == caption and md.get("reference_sizes", "") == refs and md.get("text_rev", "") == rev):
        return False
    if not stamp:
        return True
    if "reference_stamp" not in md:
        return not _newer_than(partners, path)
    return not _stamps_differ(md["reference_stamp"], stamp, partners, path)


def _control_count(path):
    """How many before-image latents a latent cache holds (0 if unreadable). Header only."""
    from safetensors import safe_open
    try:
        with safe_open(path, framework="pt") as f:
            return sum(1 for k in f.keys() if k.startswith("latent_control_"))
    except Exception:
        return 0


def _has_controls(path):
    return _control_count(path) > 0


def encode_captions(driver, te, desc, dataset, items, *, skip_existing=False, references=False, on_progress=None,
                    load_te=None):
    """Encode each item's caption (and, with the shuffle extension on, its variants) into the text cache. With
    `references`, items carry control_content and the encoder sees the before-images. Returns files written.
    `load_te` (with te=None): called for the encoder only when there is something to encode."""
    from training.dataset import shuffle_variants, text_cache_path
    cfg = dataset.config
    jobs = []                      # (item, caption, path)
    for it in items:
        jobs.append((it, it.caption, it.text_encoder_output_cache_path))
        if dataset.variants:
            for i, v in enumerate(shuffle_variants(it.caption, dataset.variants, int(cfg["caption_keep_tokens"]),
                                                   cfg["caption_separator"])):
                jobs.append((it, v, text_cache_path(it.cache_directory, it.item_key, dataset.arch, i)))
            # variants beyond what this caption yields (too few tags, or a smaller count) must not linger
            n = len(shuffle_variants(it.caption, dataset.variants, int(cfg["caption_keep_tokens"]),
                                     cfg["caption_separator"]))
            for i in range(n, 64):
                stale = text_cache_path(it.cache_directory, it.item_key, dataset.arch, i)
                if not os.path.exists(stale):
                    break
                os.remove(stale)
    todo = []
    for it, cap, path in jobs:
        refs = _ref_sizes(it) if references else ""
        stamp = control_stamps(it) if references else ""
        if skip_existing and os.path.exists(path) and cached_matches(path, cap, refs, desc.text_cache_rev, stamp,
                                                                     it.control_paths or []):
            continue
        todo.append((it, cap, path, refs))
    written = 0
    if te is None and load_te is not None and todo:
        te = load_te()
    if references:
        for n, (it, cap, path, refs) in enumerate(todo, 1):
            c = driver.encode_text_with_references(te, [cap], [it.control_content])[0]
            save_cond(desc, it, c, refs, path=path, caption=cap, stamp=control_stamps(it))
            written += 1
            if on_progress:
                on_progress(n, len(todo))
        return written
    # 8 captions per call, or the batch a driver asks for (MOSS-Image: 4096, Fizgig's cache_stage - its streamed text
    # encoder then moves each layer to the GPU once per group instead of once per 8 captions)
    step = max(1, int(getattr(driver, "text_cache_batch_size", 8) or 8))
    for i in range(0, len(todo), step):
        chunk = todo[i:i + step]
        for (it, cap, path, refs), c in zip(chunk, driver.encode_text(te, [cap for _, cap, _, _ in chunk])):
            save_cond(desc, it, c, path=path, caption=cap)
            written += 1
        if on_progress:
            on_progress(min(i + step, len(todo)), len(todo))
    return written


def _remove_stale(dataset, items, keep_cache):
    """Delete this family's cache files whose image is no longer in the dataset (or whose size changed)."""
    import glob

    from training.dataset import EMPTY_KEY
    keep = {os.path.normcase(os.path.abspath(p)) for it in items
            for p in (it.latent_cache_path, it.text_encoder_output_cache_path)}
    keys = {(os.path.normcase(os.path.abspath(it.cache_directory)), it.item_key) for it in items}
    arch = dataset.arch
    latent_re = re.compile(rf"^(.+)_\d{{4,}}x\d{{4,}}_{re.escape(arch)}\.safetensors$")     # latent_cache_path
    text_re = re.compile(rf"^(.+)_{re.escape(arch)}_te(_s\d+)?\.safetensors$")             # text_cache_path
    for d in dataset.config["datasets"]:
        cdir = d["cache_directory"]
        ncdir = os.path.normcase(os.path.abspath(cdir))
        for f in glob.glob(os.path.join(glob.escape(cdir), "*.safetensors")):
            name = os.path.basename(f)
            if name.startswith(f"{EMPTY_KEY}_{arch}_te"):
                continue
            # only the names THIS family writes (an image stem may itself contain "_<arch>": another family's cache)
            m = latent_re.match(name) or text_re.match(name)
            if m is None:
                continue
            nf = os.path.normcase(os.path.abspath(f))
            if nf in keep:
                continue
            if m.re is text_re and m.group(2):      # a shuffle variant: kept while its item exists
                if (ncdir, m.group(1)) in keys:
                    continue
            if keep_cache:
                logger.info(f"Keeping stale cache: {name}")
                continue
            try:
                os.remove(f)
                logger.info(f"Removed stale cache: {name}")
            except OSError as e:
                logger.warning(f"could not remove stale cache {name}: {e}")


def run_latents(desc, driver, dataset, model_path, device, *, skip_existing=False, keep_cache=False):
    items = dataset.source_items()
    if not items:
        raise SystemExit("No captioned images found in the dataset folder(s).")
    from training.dataset import latent_cache_matches_reso
    todo = []
    for it in items:
        if skip_existing and os.path.exists(it.latent_cache_path):
            ok = latent_cache_matches_reso(it.latent_cache_path, it.bucket_size, desc.spatial_factor)
            # a cache from before the pairs (or extra pictures) were added, or after they were removed, no longer fits
            if (ok and _control_count(it.latent_cache_path) == len(it.control_paths or [])
                    and latent_rev(it.latent_cache_path) == LATENT_REV
                    and not latent_source_changed(it.latent_cache_path, it)):
                continue
        todo.append(it)
    logger.info(f"[cache] latents: {len(items)} image(s), {len(todo)} to encode")
    done = 0
    print(f"[cache] latents 0/{len(todo)}", flush=True)
    if not todo:                     # a complete cache (every resume checks it) costs no model load
        _remove_stale(dataset, items, keep_cache)
        return 0
    vae = driver.load_vae(model_path, device)
    for batch in dataset.latent_batches(todo, batch_size=1):
        for it, z in zip(batch, driver.encode_images(vae, [it.content for it in batch])):
            # one at a time: a multi-reference edit's extra pictures have their own shapes, and a driver may stack its
            # batch (Klein) (Fizgig 8.1.1 families/cache.py:184-187)
            ctrl = [driver.encode_images(vae, [c])[0] for c in (it.control_content or [])]
            save_latents(desc, it, z, ctrl)
        release_between_pictures()
        done += len(batch)
        print(f"[cache] latents {done}/{len(todo)}", flush=True)
    del vae
    _remove_stale(dataset, items, keep_cache)
    return done


def run_text(desc, driver, dataset, model_path, device, *, skip_existing=False, keep_cache=False, slider=False):
    """slider: the control folder is a slider's other pole - its captions are encoded plainly, not as edit pairs."""
    from training.dataset import empty_cache_path
    items = dataset.source_items()
    if not items:
        raise SystemExit("No captioned images found in the dataset folder(s).")
    pairs = any(it.control_paths for it in items) and not slider
    loaded = []

    def load_te():                       # on first need: a complete cache (every resume checks it) loads nothing
        if not loaded:
            loaded.append(driver.load_reference_text_encoder(model_path, device) if pairs
                          else driver.load_text_encoder(model_path, device))
        return loaded[0]
    progress = lambda n, total: print(f"[cache] text {n}/{total}", flush=True)  # noqa: E731
    try:
        if pairs:
            for it in items:                 # the encoder must see each before-image at its latent's size
                dataset.load_pixels(it)
        written = encode_captions(driver, None, desc, dataset, items, skip_existing=skip_existing,
                                  references=pairs, on_progress=progress, load_te=load_te)
        if dataset.caption_dropout and not pairs:
            from types import SimpleNamespace
            for cdir in {it.cache_directory for it in items}:
                path = empty_cache_path(cdir, desc.arch_id)
                if not (skip_existing and os.path.exists(path) and cached_matches(path, "", rev=desc.text_cache_rev)):
                    stub = SimpleNamespace(item_key="(empty caption)", caption="")
                    save_cond(desc, stub, driver.encode_text(load_te(), [""])[0], path=path)
        elif dataset.caption_dropout:
            logger.warning("[cache] caption dropout is off for edit pairs (the empty caption has no before-image)")
    finally:
        if loaded:
            driver.unload_text_encoder(loaded[0])
    logger.info(f"[cache] text: {written} caption(s) encoded")
    _remove_stale(dataset, items, keep_cache)
    return written


def main(argv=None):
    p = argparse.ArgumentParser(description="Cache latents or text conditioning for a model family")
    p.add_argument("--family", required=True, help="family key, e.g. qwen_image21")
    p.add_argument("--stage", required=True, choices=["latents", "text"])
    p.add_argument("--dataset", required=True, help="the run's dataset.json")
    p.add_argument("--model", required=True, help="the VAE (latents) or text encoder (text) file")
    p.add_argument("--device", default=os.environ.get("TAGSCRIBER_TRAINING_DEVICE") or None)
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument("--keep_cache", action="store_true")
    p.add_argument("--slider", action="store_true",
                   help="the control folder holds a slider's other pole: cache its latents, encode captions plainly "
                        "(not as edit pairs)")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    import json

    from training import quant
    from training.dataset import TrainingDataset
    from training.registry import get
    quant.apply_vram_cap()
    desc = get(args.family)
    if desc is None or not desc.training_ready:
        raise SystemExit(f"unknown or untrainable family {args.family!r}")
    driver = desc.load_driver()
    with open(args.dataset, encoding="utf-8") as f:
        cfg = json.load(f)
    dataset = TrainingDataset(cfg, desc.arch_id, desc.spatial_factor, desc.bucket_step)
    if dataset.has_control and args.slider and not desc.slider_training:
        raise SystemExit(f"{desc.display_name} has no slider training")
    if dataset.has_control and not args.slider and not driver.supports_references:
        raise SystemExit(f"{desc.display_name} has no edit training: remove the originals folder from the run")
    if dataset.has_control:
        # a slider pairs one photo with one; an edit takes up to the family's references (Fizgig 8.1.1
        # families/cache.py:164-170)
        limit = 1 if args.slider else max(1, int(getattr(desc, "edit_references", 1)))
        # every image needs its partner (Fizgig dataset/image_dataset.py:716-719): one without would train as plain
        # text-to-image inside an edit / slider run
        lone = [it.item_key for it in dataset.source_items() if not it.control_paths]
        if lone:
            raise SystemExit(f"{len(lone)} image(s) have no partner image in the "
                             + ("other end's" if args.slider else "originals") + f" folder (e.g. "
                             f"{', '.join(lone[:3])}): name each partner like its image (photo.png)")
        many = [it.item_key for it in dataset.source_items() if len(it.control_paths) > limit]
        if many:
            raise SystemExit(f"{len(many)} image(s) match more than {limit} partner image(s) (e.g. "
                             f"{', '.join(many[:3])}): {desc.display_name} takes "
                             + ("one partner per image, named the same" if limit == 1 else
                                f"up to {limit} (photo.png, then photo_1.png, photo_2.png ...)"))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    with torch.no_grad():
        if args.stage == "latents":
            run_latents(desc, driver, dataset, args.model, device, skip_existing=args.skip_existing,
                        keep_cache=args.keep_cache)
        else:
            run_text(desc, driver, dataset, args.model, device, skip_existing=args.skip_existing,
                     keep_cache=args.keep_cache, slider=args.slider)


if __name__ == "__main__":
    main()
