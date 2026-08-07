#!/usr/bin/env bash
# Shared environment resolution, sourced by run_pipeline.sh / train.sh / export.sh.
#
# Exports two things:
#
#   SITE_PACKAGES  -> the site-packages dir holding torch / nvidia wheels, so
#                     callers can build their own LD_LIBRARY_PATH from it.
#   TTS_RUN_TAG    -> short label identifying *where* this run happened.
#
# Two Python modes, picked automatically:
#
#   1. Venv mode (laptop / WSL): $TTS_VENV/bin/activate exists -> activate it
#      and take site-packages from inside the venv.
#   2. System mode (Kaggle / Colab): no venv -> use whatever python3 is on
#      PATH and ask it where site-packages lives. Managed notebook runtimes
#      install into the system interpreter and creating a venv there just
#      hides the preinstalled CUDA-enabled torch.
#
# Callers build LD_LIBRARY_PATH themselves rather than having it set here,
# because the required CUDA major version differs per stage: ctranslate2
# (faster-whisper) is built against CUDA 12, PyTorch ships CUDA 13.
#
# TTS_RUN_TAG defaults to the short hostname. It exists because artifacts are
# NOT synced between machines - each environment has its own ~/TTS - so
# without a tag a `step_9000.ckpt` trained on a laptop and one trained on
# Kaggle produce identically-named output and deploy dirs, and silently
# overwrite each other. That is the worst possible failure mode for A/B
# listening tests, where the whole point is telling two checkpoints apart.
# Set it explicitly for something more meaningful than a hostname:
#   TTS_RUN_TAG=kaggle-exp3 bash scripts/train.sh

TTS_VENV="${TTS_VENV:-$HOME/TTS/piper1-gpl/.venv}"
TTS_RUN_TAG="${TTS_RUN_TAG:-$(hostname -s 2>/dev/null || echo local)}"
export TTS_RUN_TAG

if [[ -f "$TTS_VENV/bin/activate" ]]; then
  # shellcheck disable=SC1090,SC1091
  source "$TTS_VENV/bin/activate"
  SITE_PACKAGES="$(find "$TTS_VENV/lib" -maxdepth 2 -name 'site-packages' -type d | head -1)"
else
  echo "No venv at $TTS_VENV - using system python3 ($(command -v python3 || echo 'NOT FOUND'))" >&2
  # Prefer the site dir that actually contains torch/nvidia; on Kaggle and
  # Colab getsitepackages() returns several and the first is often the empty
  # /usr/lib/python3/dist-packages.
  SITE_PACKAGES="$(python3 - <<'PY' 2>/dev/null || true
import os, site
cands = []
try:
    cands.extend(site.getsitepackages())
except Exception:
    pass
try:
    cands.append(site.getusersitepackages())
except Exception:
    pass
for c in cands:
    if os.path.isdir(os.path.join(c, "nvidia")) or os.path.isdir(os.path.join(c, "torch")):
        print(c)
        break
else:
    print(cands[0] if cands else "")
PY
)"
fi

if [[ -z "$SITE_PACKAGES" ]] || [[ ! -d "$SITE_PACKAGES" ]]; then
  echo "ERROR: could not resolve a site-packages dir." >&2
  echo "  TTS_VENV=$TTS_VENV (no bin/activate found there)" >&2
  echo "  and system python3 reported nothing usable." >&2
  exit 1
fi
export SITE_PACKAGES
