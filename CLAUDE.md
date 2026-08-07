# Project memory

Shared context for this repo, tracked in git so every environment reads the
same thing. Update it when a decision changes, not just when code changes.

## What this project is

Fine-tuning a Piper (VITS) Turkish TTS voice from YouTube-sourced audio of a
single narrator, targeting on-device inference via SherpaTTS on Android.
`report.md` is the lab notebook — experiment history, results, and what was
learned. Read it before proposing changes to the pipeline; most of the
non-obvious constants in the scripts exist because an earlier experiment went
wrong in a specific way.

## Multi-environment setup

Work happens from more than one place — laptop (WSL2/Linux, RTX 4070 Laptop
8 GB) and hosted GPU notebooks (Kaggle preferred, see `notebooks/`).

**Only this repo is shared.** Each environment has its own `~/TTS` directory,
and nothing under it is synced or in git — no audio, no checkpoints, no
`.onnx`. That is deliberate: the source audio isn't redistributable, and
checkpoints are large. Consequences worth remembering:

- **`TTS_RUN_TAG` distinguishes artifacts.** Defaults to the short hostname,
  set it to something meaningful (`kaggle-exp3`) for real runs. It namespaces
  `TTS_OUTPUT_DIR` and prefixes the `export.sh` deploy subdir. Without it,
  `step_9000.ckpt` from two machines collide by name while differing in
  content — the failure that A/B listening tests cannot survive.
- **Don't split one experiment across environments.** Pick one machine per
  run. Lightning's `version_N` numbering is per-disk and won't line up.
- **Findings go in `report.md`, context goes here.** Those two files are the
  only continuity between environments. An insight left in a chat session is
  lost when the container is reclaimed.

## Layout and configuration

Directory layout and the full environment-variable table are in `README.md` —
they are the same on every machine, rooted at `~/TTS`. Don't duplicate that
table here; update the README instead.

## Things that fail silently

Ranked by how much time they cost when missed:

1. **Foreign-word filter silently inactive.** `build_dataset.py` calls
   `load_drop_set()`, which skips missing files without error. If
   `auto_drop_tokens.txt` / `review_tokens.txt` aren't present in the dataset
   dir, the build succeeds and produces a normal-looking `metadata.csv` — with
   every English loanword phonemized by Turkish letter-to-sound rules. Check
   for `Foreign-word filter active: N drop tokens` in the output. These two
   files hold a human review pass and are not in git; they must be carried to
   any new environment by hand.
2. **YouTube auto-dub.** Always pin the original audio track
   (`yt-dlp -f 'ba[language=tr]/ba'`) and verify with `-F` first. Without it
   you clone an AI dub instead of the real narrator, and it isn't obvious
   until you listen closely.
3. **Deploy-dir and display-name collisions.** `TTS_RUN_TAG` handles the
   directory. SherpaTTS lists voices by `TTS_DISPLAY_NAME`, so set that per
   export too when comparing checkpoints on the phone.
4. **A "resume" that didn't resume.** Verify against the live process command
   line, not the launcher's log echo — see `report.md`.

## Working agreements

- Scripts are env-var driven with laptop-shaped defaults. Add a new variable
  rather than hardcoding a path, and document it in the README table.
- `scripts/_env.sh` resolves the Python environment. It activates
  `$TTS_VENV` when present and otherwise falls back to system `python3`, which
  is what makes the same scripts run unchanged on Kaggle and Colab. Don't
  reintroduce a hard venv requirement.
- Never commit audio, checkpoints, or `.onnx` files. The `.gitignore` covers
  them; keep it that way.
- The source audio and the trained voice involve a real person who did not
  consent to voice cloning. `report.md` treats that as an open ethical issue,
  not a solved one. Keep any hosted dataset **private**, and don't add steps
  that publish audio or models.
