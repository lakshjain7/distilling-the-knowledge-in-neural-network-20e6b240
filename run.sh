#!/usr/bin/env bash
set -euo pipefail

# Minimal reproduction of arXiv:1503.02531 (knowledge distillation) on MNIST.
# Trains a CNN teacher, then a small MLP student two ways (distilled vs hard-label)
# and writes the comparison to EVAL.md + .openresearch/artifacts/.

PY=python
command -v "$PY" >/dev/null 2>&1 || PY=python3

"$PY" -m pip install --quiet --upgrade pip
"$PY" -m pip install --quiet torch torchvision

"$PY" distill_torch.py \
  --teacher-epochs 5 \
  --student-epochs 8 \
  --temperature 4.0 \
  --alpha 0.5
