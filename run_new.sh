#!/usr/bin/env bash
# Swin-T and ViG-Ti baselines only (no DINOv3 needed). Finished runs are skipped automatically.
set -e
SEEDS="42 123 2026 3407 7777"
T="python train.py --splits splits.csv --seeds $SEEDS"
for m in swin_t vig_ti; do
  $T --model $m --amme 0 --tag $m
  $T --model $m --amme 1 --tag ${m}_amme
done
