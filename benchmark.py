"""MEASURED computational cost (replaces the 'estimated' numbers).  CPU or GPU, batch size 1.

  python benchmark.py --model morphograph --encoder facebook/dinov3-vits16-pretrain-lvd1689m --amme
Reports: trainable / total params, GFLOPs (fvcore if installed), latency mean±std (ms), peak RSS (MB).
Wall-clock training time is stored in runs/<tag>/seed*/config.json (train_seconds).
"""
import argparse
import time

import numpy as np
import psutil
import torch

from amme import AMME
from models import DINOV3_DEFAULT, DinoClassifier, DinoModel, FrozenEncoder, MorphoGraphHead, build_baseline, n_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="morphograph", choices=["morphograph", "dino_cls", "resnet50", "efficientnet_b0", "vit_b_16"])
    ap.add_argument("--encoder", default=DINOV3_DEFAULT)
    ap.add_argument("--K", type=int, default=64); ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--hid", type=int, default=512)
    ap.add_argument("--amme", action="store_true", help="include AMME preprocessing in the latency")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=10); ap.add_argument("--runs", type=int, default=100)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.model in ("morphograph", "dino_cls"):
        enc = FrozenEncoder(a.encoder)
        head = MorphoGraphHead(enc.dim, 4, a.K, a.k, a.hid) if a.model == "morphograph" else DinoClassifier(enc.dim)
        model = DinoModel(enc, head)
    else:
        model = build_baseline(a.model, pretrained=False)
    model.eval()
    x = torch.randn(1, 3, 224, 224)
    raw = (np.random.rand(256, 256) * 255).astype(np.uint8)
    amme = AMME(sigma_max=0.2) if a.amme else None

    print(f"trainable params: {n_params(model) / 1e6:.3f} M | total: {n_params(model, False) / 1e6:.3f} M")
    try:
        from fvcore.nn import FlopCountAnalysis
        print(f"FLOPs (fvcore counts MACs): {FlopCountAnalysis(model, x).total() / 1e9:.2f} G")
    except Exception as e:  # fvcore optional
        print("FLOPs: fvcore not available ->", type(e).__name__)

    proc, ts = psutil.Process(), []
    peak = proc.memory_info().rss
    with torch.no_grad():
        for i in range(a.warmup + a.runs):
            t0 = time.perf_counter()
            if amme is not None:
                amme(raw)
            model(x)
            if i >= a.warmup:
                ts.append((time.perf_counter() - t0) * 1000)
            peak = max(peak, proc.memory_info().rss)
    print(f"latency: {np.mean(ts):.1f} ± {np.std(ts):.1f} ms/image (n={a.runs}, threads={torch.get_num_threads()}, AMME={'in' if amme else 'not in'}) | peak RSS {peak / 2**20:.0f} MB")


if __name__ == "__main__":
    main()
