#!/usr/bin/env bash
# FINAL PROTOCOL.  Edit ROOT, then:  bash run_all.sh      (Windows: Git Bash / WSL, or paste the commands one by one)
#  1) cleaned original Training pool        2) stratified 80/20 train/val (fixed seed)
#  3) original Testing folder = independent test (never used for training / tuning)
#  4) five training seeds on the SAME split 5) 5-fold CV on the training pool only 6) final evaluation
set -e
ROOT="/content/brain-tumor-mri-dataset"           # folder that contains Training/ and Testing/
SEEDS="42 123 2026 3407 7777"
T="python train.py --splits splits.csv --seeds $SEEDS"

# 0) split + cleaning. Expected on the real Nickparvar data: Training 5,712 (1321/1339/1595/1457) and Testing 1,311 (300/306/405/300). INSPECT splits.removed.csv
python prep.py --root $ROOT --out splits.csv --protocol official --hamming 6 --drop-hamming 2 --within-train group --folds 5

# 1) baselines, original preprocessing vs +AMME
for m in resnet50 efficientnet_b0 vit_b_16 swin_t vig_ti; do
  $T --model $m --amme 0 --tag $m
  $T --model $m --amme 1 --tag ${m}_amme
done
$T --model dino_cls --amme 0 --tag dino_cls
$T --model dino_cls --amme 1 --tag dino_cls_amme

# 2) proposed model + paper ablations
$T --model morphograph --tag full
$T --model morphograph --amme 1 --lambda-proto 0 --tag amme_mas_graph
$T --model morphograph --amme 1 --graph none --lambda-proto 0 --tag amme_mas_nograph
$T --model morphograph --amme 0 --graph none --lambda-proto 0 --tag mas_only
$T --model morphograph --amme 0 --tag full_noAMME

# 3) reviewer ablations
$T --model morphograph --select random --tag randomK
$T --model morphograph --select norm   --tag normK
$T --model morphograph --select all    --tag allTokens
$T --model morphograph --graph random  --tag randomEdges
$T --model morphograph --no-gate       --tag nogate
$T --model morphograph --weights 0 0.5 0.5 --tag no_spatial
$T --model morphograph --weights 0.5 0 0.5 --tag no_shape
$T --model morphograph --weights 0.5 0.5 0 --tag no_boundary

# 4) sensitivity grid -> choose K,k on VALIDATION only (select_config.py); report the chosen one on test afterwards
for K in 16 32 48 64 96 128; do for k in 3 5 8 10; do
  $T --model morphograph --K $K --k $k --tag K${K}_k${k}
done; done
python select_config.py --runs runs --pattern "K*_k*"

# 5) 5-fold CV on the training pool only (independent test excluded), one seed per fold
for f in 0 1 2 3 4; do
  python train.py --splits splits.csv --seeds 42 --fold $f --model dino_cls --amme 0 --tag cv_dino_cls
  python train.py --splits splits.csv --seeds 42 --fold $f --model morphograph --tag cv_full
done
python cv_summary.py --runs runs --tags cv_dino_cls cv_full --names "DINOv3+Classifier" "DINOv3-MorphoGraph" --ref cv_full --out results_cv

# 6) final evaluation on the independent test set: metrics, calibration (ECE/NLL/Brier), paired tests
python evaluate.py --runs runs --out results --ref full \
  --models resnet50 resnet50_amme efficientnet_b0 efficientnet_b0_amme vit_b_16 vit_b_16_amme swin_t swin_t_amme vig_ti vig_ti_amme dino_cls dino_cls_amme full \
  --names ResNet-50 ResNet-50+AMME EfficientNet-B0 EfficientNet-B0+AMME ViT ViT+AMME Swin-T Swin-T+AMME ViG-Ti ViG-Ti+AMME "DINOv3+Classifier" "DINOv3+AMME" "DINOv3-MorphoGraph"
python evaluate.py --runs runs --out results_ablation --ref full \
  --models dino_cls dino_cls_amme mas_only amme_mas_nograph amme_mas_graph full randomK normK allTokens randomEdges nogate full_noAMME no_spatial no_shape no_boundary

# 7) explainability + measured cost
python explain.py --run runs/full/seed42 --splits splits.csv --n 8 --out explain
python benchmark.py --model morphograph --amme
python benchmark.py --model dino_cls
