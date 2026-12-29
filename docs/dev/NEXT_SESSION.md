# Next session: where the work stands (handoff, 2026-11-10)

> **2026-12-29:** start with `audit/15_fizgig_10_and_ai_toolkit.md`. For the owner to check: the new look on a real
> screen (title bar colour, motion, light theme); Krea 2 at 256 or 512 px with Use spare VRAM for speed on and off (compare the
> `[speed]` lines and shared memory); the "quicker steps" and "Style, CAME optimizer" presets against a known dataset.
>
> **2026-12-28:** newer state is in PORT_PLAN ("State on 2026-12-28") and in section 3 of `UI_UX_REDESIGN.md` (what
> the Studio layout has and lacks). The work is on `port/v8-wave2`, not merged. For the owner to check on the real
> card: a Krea 2 run at 256 or 512 px and its `[speed]` lines; pausing and resuming it; a preview; Muon if wanted;
> whether a size that used to fit now runs out of memory or spills to shared memory (expandable segments are off);
> whether Adaptive LR, which now averages 3 epochs, still raises and cuts the rate sensibly;
> the Studio layout and its motion on a real screen.

Read `CLAUDE.md` (standing rules; rule 10 is new: TagScribeR's own names, see `docs/dev/NAMING.md`), then
`docs/dev/PORT_PLAN.md` (the one tracked roadmap: its "Now" section has the decisions, the order of work and the
questions waiting for the owner). This file is the short version; PORT_PLAN wins where they differ.

## State

- **`main` was fast-forwarded to `port/v8-wave2` on 2026-11-10 with the owner's go** (commit `31592f4`): the public
  repo shows the current state. New work goes on a work branch again; merge to `main` only with the owner's go.
- Upstream reference: `.claude/fizgig-src`. Committed code is adapted from v8.7.3 (`9162fb20`); the target for new
  work is just past v9.4.0 (`c11134a2`). Read files with `git -C .claude/fizgig-src show <commit>:<path>`.
- Studies to work from: `audit/12` (training core, fixes F1-F13, port order), `audit/13` (new model families and
  tools), `audit/14` (security, privacy, safety), `UI_UX_REDESIGN.md` (the "Trace" direction, measured freezes, a
  nine-stage plan, `mockups/tagscriber_trace_mockup.html`), `CAPTION_SPEED.md` (captioning speed).
- Nothing in training has been run on real weights by this project since the owner's Krea 2 runs; the full
  fine-tune and MOSS-Image are tested on tiny CPU models only.

## Done since the last handoff (all pushed unless listed under "In the working tree")

- The full fine-tune and MOSS-Image, reviewed; audit-12 fixes F1, F2's guard, F4, F5, F8, F12, F13.
- Ctrl+A toggles select all / none.
- TagScribeR's own names: labels, built-in preset names (diamond marker), help, messages; one Credits topic; the
  README's credits; `tests/test_naming.py` guards it.
- Token themes "TagScribeR dark" / "TagScribeR light" in Settings (reviewed, nine findings fixed); `dark_teal`
  stays the default and is pinned by tests. Not yet looked at on a real screen.
- Patreon and Ko-fi links at the bottom of the sidebar (`core/support.py`, `tabs/support_bar.py`).
- The security and privacy pass (audit 14): keys bound to their host and really deleted, a redacting log filter,
  allow-list metadata cleaning with a re-read check, untrusted text shown as plain text, "Copy log for sharing" and
  "Export for sharing", preset imports that ask before applying paths, a validated pause sidecar, bounded
  safetensors header readers, atomic LoRA saves, windows / menus deleted after use, a stricter release check.

## Finished after that note (all pushed)

- **UI stage 0, "stop the freezes":** returning to the Gallery, reopening a folder and sorting no longer re-read or
  re-sort everything (`tools/bench_ui.py` prints the numbers). Start-up (about 3 s) and the first open of a large
  folder are not faster yet: stages 2 and 3 of `UI_UX_REDESIGN.md`.
- **Captioning speed:** the new request pipeline in `inference/`, wired into the Auto Caption tab (parallel requests
  found by measuring, Picture detail, Stop a reply that repeats itself, the live speed line, Pause / Resume).
  Simulated only. Not wired yet (`CAPTION_SPEED.md` section 7): the "Check server" button, the picture-detail hint,
  the suggested max-tokens hint, "picture before the instruction", the tagger's images-per-run box.
- **The app icon** rebuilt at every taskbar size (`tools/make_icon.py`); **screenshots and README** refreshed.
- **Commit identity:** this repository commits as the owner's GitHub no-reply address. Commits pushed before
  2026-11-10 keep the old address; the owner chose not to rewrite history.

## Verifying a commit while agents edit in parallel

Run the suite on the exact commit in a temporary worktree, not in the working tree:
`git worktree add --detach <temp>/wt HEAD`, run pytest there with the repo's venv, then
`git worktree remove --force <temp>/wt`. Widget tests must not leave windows open (`tests/conftest.py` closes them
per module; before that fix the theme tests took minutes after the tab tests).

## For the owner to check on real hardware

1. An ordinary Krea 2 run on this branch (still pending): stage 1's numerics, the Loss tab, Save now / Sample now.
   Built-in presets have new names (the first is now "Quick start"); their values did not change.
2. The two new themes on a real screen (Settings, Appearance): text sharpness, the sidebar icons, switching back
   and forth.
3. `tools/bench_caption.py` against LM Studio once the captioning work is committed (`CAPTION_SPEED.md` says how
   and which LM Studio settings matter).
4. A fine-tune is NOT ready to be trusted (tiny CPU model only; it needs a bf16 model file).

## Next work, in order

1. The owner's checks below, then whatever they report.
2. UI stages 1-4 of `UI_UX_REDESIGN.md` (the workspace joins the theme; sort / filter / open off the UI thread; the
   shell with job chips; the thumbnail pipeline), each after the owner's answers to its questions.
3. Training catch-up per PORT_PLAN: F6 / F7 with one cache revision, F3, then Muon and the preset move, F9 / F10,
   the fine-tune and MOSS-Image at the target, mask awareness and start warnings, then new families.
4. Audit 14's open items: a pixel limit for very large pictures, cache cleanup in Settings, the app-crash case.

## Questions waiting for the owner

PORT_PLAN lists the training ones. `UI_UX_REDESIGN.md` ends with thirteen (layout opt-in, the default theme for new
installs, softer outlines, job notifications ...). Audit 14 ends with six. The commit e-mail in the public history
is the owner's decision (a history rewrite needs a force push).

## Working style (the owner's)

The lead plans, integrates and checks; Sonnet subagents do narrow execution (one set of files each); Fable subagents
audit, design, and review every batch before it is committed. Never two agents on one file. No agent runs the app
against the real `user_data/`, opens the owner's images, loads a model or sends a request to the owner's LM Studio.
Usage is limited: commit early, keep the number of Fable agents small, and stop at a commit when the owner asks.
