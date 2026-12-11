"""Models: frozen DINOv3 encoder, MorphoGraph head, DINOv3+Classifier baseline, torchvision baselines."""
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

DINOV3_DEFAULT = "facebook/dinov3-vits16-pretrain-lvd1689m"  # gated on HF: accept the licence + `huggingface-cli login`


# ------------------------------------------------------------------------------------------------
# Frozen foundation encoder
# ------------------------------------------------------------------------------------------------
class _Dummy(nn.Module):
    """Tiny random ViT-like stub so the whole pipeline can be smoke-tested without downloads."""

    def __init__(self, dim=64, patch=16):
        super().__init__()
        self.config = types.SimpleNamespace(hidden_size=dim, patch_size=patch, num_register_tokens=0)
        self.emb = nn.Conv2d(3, dim, patch, patch)

    def forward(self, pixel_values, output_attentions=False):
        t = self.emb(pixel_values).flatten(2).transpose(1, 2)
        h = torch.cat([t.mean(1, keepdim=True), t], 1)
        att = (torch.softmax(h @ h.transpose(1, 2) / h.shape[-1] ** 0.5, -1)[:, None],) * 2 if output_attentions else None
        return types.SimpleNamespace(last_hidden_state=h, attentions=att)


class FrozenEncoder(nn.Module):
    """Returns (cls [B,d], patch tokens [B,M,d]); register tokens are dropped.  Optionally attentions."""

    def __init__(self, name=DINOV3_DEFAULT, eager=False):
        super().__init__()
        self.name = name
        if name == "dummy":
            self.m = _Dummy()
        else:
            from transformers import AutoModel
            self.m = AutoModel.from_pretrained(name, **({"attn_implementation": "eager"} if eager else {}))
        c = self.m.config
        self.dim, self.patch, self.R = c.hidden_size, c.patch_size, getattr(c, "num_register_tokens", 0)
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    def train(self, mode=True):  # frozen: always eval (no dropout / drift)
        return super().train(False)

    @torch.no_grad()
    def forward(self, x, return_attn=False):
        o = self.m(pixel_values=x, output_attentions=return_attn)
        h = o.last_hidden_state
        out = (h[:, 0], h[:, 1 + self.R:])
        return out + (o.attentions,) if return_attn else out

    def grid(self, size=224):
        return size // self.patch


# ------------------------------------------------------------------------------------------------
# Proposed head: morphology-aware Top-K selection -> kNN graph -> GNN -> GMP -> classifier
# ------------------------------------------------------------------------------------------------
class MorphoGraphHead(nn.Module):
    def __init__(self, d, n_cls=4, K=64, k=5, hid=512, layers=2, weights=(1 / 3, 1 / 3, 1 / 3),
                 select="learned", graph="knn", gate=True, score_temp=1.0, d_z=128, dropout=0.1):
        super().__init__()
        assert select in ("learned", "random", "norm", "all") and graph in ("knn", "random", "none")
        self.K, self.k, self.select_mode, self.graph_mode, self.gate = K, k, select, graph, gate
        self.score_temp = score_temp
        self.register_buffer("w3", torch.tensor(weights, dtype=torch.float32))   # alpha, beta, gamma (fixed)
        self.scorer = nn.Linear(d, 3)                                             # spatial / shape / boundary projections
        dims = [d] + [hid] * layers
        self.gnn = nn.ModuleList(nn.Linear(dims[i], dims[i + 1]) for i in range(layers))
        self.drop = nn.Dropout(dropout)
        self.cls = nn.Linear(hid, n_cls)
        self.proj = nn.Sequential(nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, d_z))  # training-only branch
        self.prototypes = nn.Parameter(torch.randn(n_cls, d_z) * 0.02)

    # -- morphology-aware scoring + Top-K (Eq. 9-17) ---------------------------------------------
    def select(self, t):
        B, M, d = t.shape
        S = torch.sigmoid(self.scorer(t))                           # [B,M,3]
        s = (S * self.w3).sum(-1)                                   # Eq. 12
        q = torch.softmax(s / self.score_temp, dim=1)               # Eq. 13 (over all M tokens)
        K = M if self.select_mode == "all" else min(self.K, M)
        if self.select_mode == "learned":
            idx = q.topk(K, dim=1).indices                          # non-differentiable index choice
        elif self.select_mode == "random":
            idx = torch.rand(B, M, device=t.device).topk(K, dim=1).indices
        elif self.select_mode == "norm":                            # non-learned baseline: feature norm
            idx = t.norm(dim=-1).topk(K, dim=1).indices
        else:
            idx = torch.arange(M, device=t.device).expand(B, M)
        q_sel = q.gather(1, idx)
        qbar = q_sel / (q_sel.sum(1, keepdim=True) + 1e-8)          # Eq. 16 (renormalise over selected set)
        g = K * qbar                                                # Eq. 17 (mean ~ 1)
        h0 = t.gather(1, idx.unsqueeze(-1).expand(-1, -1, d))
        if self.gate:
            h0 = h0 * g.unsqueeze(-1)                               # Eq. 18  -> gradient reaches the scorer here
        return h0, idx, q, g

    # -- sparse cosine kNN graph, symmetrised, self-loops, sym. normalisation (Eq. 19-27) ----------
    def adjacency(self, h):
        B, K, _ = h.shape
        eye = torch.eye(K, device=h.device).unsqueeze(0)
        if self.graph_mode == "none":
            return eye.expand(B, -1, -1)
        hn = F.normalize(h, dim=-1)
        sim = hn @ hn.transpose(1, 2)
        if self.graph_mode == "random":
            sim = torch.rand_like(sim)
        kk = min(self.k, K - 1)
        vals, nb = sim.masked_fill(eye.bool(), float("-inf")).topk(kk, dim=-1)
        A = torch.zeros_like(sim).scatter_(2, nb, vals.clamp(min=0))  # clamp: negative weights break D^-1/2
        A = torch.maximum(A, A.transpose(1, 2)) + eye
        dinv = A.sum(-1).clamp(min=1e-8).pow(-0.5)
        return dinv.unsqueeze(-1) * A * dinv.unsqueeze(1)

    def forward(self, tok, cls=None, return_aux=False):
        h0, idx, q, g = self.select(tok)
        Ah = self.adjacency(h0)
        h = h0
        for lin in self.gnn:                                         # Eq. 29
            h = self.drop(F.gelu(Ah @ lin(h)))
        z_g = h.mean(1)                                              # GMP (Eq. 2)
        out = {"logits": self.cls(z_g), "z_g": z_g}
        if self.training or return_aux:
            out["z"] = self.proj(z_g)
        if return_aux:
            out.update(h=h, idx=idx, q=q, g=g, adj=Ah)
        return out

    def proto_logits(self, z, tau=0.1):                              # Eq. 36-37
        return F.normalize(z, dim=-1) @ F.normalize(self.prototypes, dim=-1).T / tau


class DinoClassifier(nn.Module):
    """Baseline: [CLS ; mean patch token] -> MLP.  Same frozen encoder, no selection / graph."""

    def __init__(self, d, n_cls=4, hid=512, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * d, hid), nn.GELU(), nn.Dropout(dropout), nn.Linear(hid, n_cls))

    def forward(self, tok, cls=None, return_aux=False):
        return {"logits": self.net(torch.cat([cls, tok.mean(1)], -1))}


class DinoModel(nn.Module):
    """encoder + head, image -> dict (used by explain / benchmark)."""

    def __init__(self, enc, head):
        super().__init__()
        self.enc, self.head = enc, head

    def forward(self, x, return_aux=False):
        cls, tok = self.enc(x)
        return self.head(tok, cls, return_aux=return_aux)


# ------------------------------------------------------------------------------------------------
# End-to-end torchvision baselines (ImageNet-pretrained, full fine-tuning)
# ------------------------------------------------------------------------------------------------
def build_baseline(name, n_cls=4, pretrained=True):
    import torchvision.models as tvm
    if name == "resnet50":
        m = tvm.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, n_cls)
    elif name == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights="IMAGENET1K_V1" if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_cls)
    elif name == "vit_b_16":
        m = tvm.vit_b_16(weights="IMAGENET1K_V1" if pretrained else None)
        m.heads.head = nn.Linear(m.heads.head.in_features, n_cls)
    elif name == "swin_t":
        m = tvm.swin_t(weights="IMAGENET1K_V1" if pretrained else None)
        m.head = nn.Linear(m.head.in_features, n_cls)
    elif name == "vig_ti":
        # Pyramid ViG-Ti (Han et al., NeurIPS 2022). Needs the folder `vig_pytorch/` (pyramid_vig.py + gcn_lib/)
        # copied from github.com/huawei-noah/Efficient-AI-Backbones next to models.py
        import os
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).parent / "vig_pytorch"))
        from pyramid_vig import pvig_ti_224_gelu
        m = pvig_ti_224_gelu(pretrained=False)
        if pretrained:
            ck = os.environ.get("VIG_CKPT", str(Path(__file__).parent / "vig_pytorch" / "pvig_ti_78.5.pth.tar"))
            sd = torch.load(ck, map_location="cpu", weights_only=False)
            sd = sd.get("state_dict", sd)
            print("ViG load:", m.load_state_dict(sd, strict=False))
        m.prediction[-1] = nn.Conv2d(m.prediction[-1].in_channels, n_cls, 1)
    else:
        raise ValueError(name)
    return m


def n_params(m, trainable=True):
    return sum(p.numel() for p in m.parameters() if (p.requires_grad or not trainable))
