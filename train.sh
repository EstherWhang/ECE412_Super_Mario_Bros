#!/bin/bash
# Trains DiffWave and saves everything it prints to logs/. Install DiffWave first (see README.md).
# Run from the repo root: bash train.sh [max_steps]
mkdir -p logs
log="logs/train-$(date +%Y%m%d-%H%M%S).txt"  # .txt because .gitignore skips *.log
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 TQDM_MININTERVAL=30
export PYTHONWARNINGS=ignore::UserWarning:torchaudio._backend.utils  # repeats every epoch, would add ~58 MB
{
  date; git rev-parse HEAD; nvidia-smi; python --version; python -m pip freeze
  echo "--- local edits to DiffWave"
  git -C "$(python -c 'import os, diffwave.params as p; print(os.path.dirname(p.__file__))')" --no-pager diff
  echo "--- training"
  python -m diffwave models data/training --max_steps "${1:-100000}"
  code=$?
  echo "exit code: $code"; date
  exit $code
} 2>&1 | tee "$log"
exit "${PIPESTATUS[0]}"
