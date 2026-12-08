"""PyTorch neural architectures (V1-V4) and leak-free training utilities for V3."""
import copy
import time
import numpy as np
import torch
import torch.nn as nn
from scipy.special import logit, expit
from sklearn.metrics import roc_auc_score, log_loss
try:
    from . import utils_paired as up
except ImportError:
    import utils_paired as up


class WideDeepBB(nn.Module):
    def __init__(self, d, h1=128, h2=64, p=0.35):
        super().__init__()
        self.lin = nn.Linear(d, 1)
        nn.init.constant_(self.lin.bias, -1.53)
        self.mlp = nn.Sequential(
            nn.Linear(d, h1), nn.SiLU(), nn.Dropout(p),
            nn.Linear(h1, h2), nn.SiLU(), nn.Dropout(p),
            nn.Linear(h2, 1),
        )

    def forward(self, x):
        return self.lin(x).squeeze(-1) + self.mlp(x).squeeze(-1)


class BatchEnsembleLinear(nn.Module):
    """Rank-1 BatchEnsemble Linear layer with k parallel heads (TabM style)."""
    def __init__(self, in_features, out_features, k=16):
        super().__init__()
        self.k = k
        self.W = nn.Parameter(torch.empty(in_features, out_features))
        nn.init.kaiming_uniform_(self.W, a=np.sqrt(5))
        self.R = nn.Parameter(torch.ones(k, in_features) + 0.05 * torch.randn(k, in_features))
        self.S = nn.Parameter(torch.ones(k, out_features) + 0.05 * torch.randn(k, out_features))
        self.bias = nn.Parameter(torch.zeros(k, out_features))

    def forward(self, x):
        # x: [B, k, in_features] -> [B, k, out_features]
        xr = x * self.R.unsqueeze(0)
        out = torch.einsum("bki,io->bko", xr, self.W)
        return out * self.S.unsqueeze(0) + self.bias.unsqueeze(0)


class TabMBatchEnsembleBB(nn.Module):
    """V2: TabM-style BatchEnsemble (k=16 heads) on PlainBB + true categorical embeddings."""
    def __init__(self, d_bb, cat_sizes, emb_dim=8, k=16, h=128, p=0.25):
        super().__init__()
        self.k = k
        self.embs = nn.ModuleList([nn.Embedding(n, emb_dim) for n in cat_sizes])
        self.lin = nn.Linear(d_bb, 1)
        nn.init.constant_(self.lin.bias, -1.53)
        d_in = d_bb + len(cat_sizes) * emb_dim
        self.be1 = BatchEnsembleLinear(d_in, h, k=k)
        self.be2 = BatchEnsembleLinear(h, h, k=k)
        self.head = BatchEnsembleLinear(h, 1, k=k)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(p)

    def forward_all_heads(self, x_bb, x_cat):
        e = torch.cat([m(x_cat[:, i]) for i, m in enumerate(self.embs)], dim=1)
        x = torch.cat([x_bb, e], dim=1)
        xk = x.unsqueeze(1).expand(-1, self.k, -1)
        h = self.drop(self.act(self.be1(xk)))
        h = self.drop(self.act(self.be2(h)))
        z_heads = self.head(h).squeeze(-1)  # [B, k]
        z_lin = self.lin(x_bb)              # [B, 1]
        return z_lin + z_heads

    def forward(self, x_bb, x_cat):
        return self.forward_all_heads(x_bb, x_cat).mean(dim=1)


class MultiIndexWideDeepBB(nn.Module):
    """V3: WideDeepBB + explicit multi-index additive head sum_{m=1..4} g_m(u_m^T x_bb)."""
    def __init__(self, d, m_idx=4, h1=128, h2=64, p=0.35):
        super().__init__()
        self.lin = nn.Linear(d, 1)
        nn.init.constant_(self.lin.bias, -1.53)
        self.u_proj = nn.Linear(d, m_idx, bias=False)
        self.g_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, 1))
            for _ in range(m_idx)
        ])
        self.mlp = nn.Sequential(
            nn.Linear(d, h1), nn.SiLU(), nn.Dropout(p),
            nn.Linear(h1, h2), nn.SiLU(), nn.Dropout(p),
            nn.Linear(h2, 1),
        )

    def forward(self, x):
        z_lin = self.lin(x).squeeze(-1)
        u = self.u_proj(x)  # [B, m_idx]
        z_idx = sum(g(u[:, i:i+1]).squeeze(-1) for i, g in enumerate(self.g_heads))
        z_mlp = self.mlp(x).squeeze(-1)
        return z_lin + z_idx + z_mlp


class WideShallowBB(nn.Module):
    """V4: Wider & shallower (h=512, 2 layers: Linear(d,512)->SiLU->Dropout->Linear(512,1))."""
    def __init__(self, d, h=512, p=0.20):
        super().__init__()
        self.lin = nn.Linear(d, 1)
        nn.init.constant_(self.lin.bias, -1.53)
        self.mlp = nn.Sequential(
            nn.Linear(d, h), nn.SiLU(), nn.Dropout(p),
            nn.Linear(h, 1),
        )

    def forward(self, x):
        return self.lin(x).squeeze(-1) + self.mlp(x).squeeze(-1)


def _predict_probs(model, X_bb_t, X_cat_t=None, bs=16384):
    model.eval()
    preds = []
    with torch.no_grad():
        for s in range(0, X_bb_t.shape[0], bs):
            if X_cat_t is None:
                z = model(X_bb_t[s:s + bs])
            else:
                z = model(X_bb_t[s:s + bs], X_cat_t[s:s + bs])
            preds.append(torch.sigmoid(z))
    return np.clip(torch.cat(preds).cpu().numpy(), 1e-6, 1.0 - 1e-6)


def train_single_nn_seed(
    arch_name, d_bb, X_tr_t, y_tr_t, X_va_t=None, y_va=None, X_te_t=None,
    X_cat_tr_t=None, X_cat_va_t=None, X_cat_te_t=None, cat_sizes=None,
    seed=42, device="cuda", fixed_epochs=None
):
    """Train one seed of arch_name with EMA; uses early stopping on val LL if X_va_t is provided."""
    torch.manual_seed(seed)
    if arch_name == "WideDeepBB":
        net = WideDeepBB(d_bb, h1=128, h2=64, p=0.35).to(device)
        epochs, bs, lr, ema_decay = (fixed_epochs or 11), 1024, 1.5e-3, 0.995
        opt = torch.optim.AdamW([
            {"params": list(net.lin.parameters()), "weight_decay": 5e-4},
            {"params": list(net.mlp.parameters()), "weight_decay": 0.03},
        ], lr=lr)
    elif arch_name == "TabM_k16":
        net = TabMBatchEnsembleBB(d_bb, cat_sizes=cat_sizes, emb_dim=8, k=16, h=128, p=0.25).to(device)
        epochs, bs, lr, ema_decay = (fixed_epochs or 12), 2048, 2.0e-3, 0.992
        lin_p = list(net.lin.parameters()) + list(net.embs.parameters())
        be_p = list(net.be1.parameters()) + list(net.be2.parameters()) + list(net.head.parameters())
        opt = torch.optim.AdamW([
            {"params": lin_p, "weight_decay": 5e-4},
            {"params": be_p, "weight_decay": 0.02},
        ], lr=lr)
    elif arch_name == "MultiIndexBB":
        net = MultiIndexWideDeepBB(d_bb, m_idx=4, h1=128, h2=64, p=0.35).to(device)
        epochs, bs, lr, ema_decay = (fixed_epochs or 11), 1024, 1.5e-3, 0.995
        nonlin_p = list(net.u_proj.parameters()) + list(net.g_heads.parameters()) + list(net.mlp.parameters())
        opt = torch.optim.AdamW([
            {"params": list(net.lin.parameters()), "weight_decay": 1e-4},
            {"params": nonlin_p, "weight_decay": 0.04},
        ], lr=lr)
    elif arch_name == "WideShallowBB":
        net = WideShallowBB(d_bb, h=512, p=0.20).to(device)
        epochs, bs, lr, ema_decay = (fixed_epochs or 20), 4096, 1.75e-3, 0.990
        opt = torch.optim.AdamW([
            {"params": list(net.lin.parameters()), "weight_decay": 5e-4},
            {"params": list(net.mlp.parameters()), "weight_decay": 0.03},
        ], lr=lr)
    else:
        raise ValueError(f"Unknown arch_name: {arch_name}")

    ema = copy.deepcopy(net)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = X_tr_t.shape[0]
    best_ll, best_ep, best_va_p, best_state = 999.0, epochs, None, None

    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, device=device)
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            opt.zero_grad()
            if arch_name == "TabM_k16":
                z_heads = net.forward_all_heads(X_tr_t[idx], X_cat_tr_t[idx])  # [B, k]
                yb = y_tr_t[idx].unsqueeze(1).expand_as(z_heads)
                loss = nn.functional.binary_cross_entropy_with_logits(z_heads, yb)
            else:
                z = net(X_tr_t[idx])
                loss = nn.functional.binary_cross_entropy_with_logits(z, y_tr_t[idx])
            loss.backward()
            opt.step()
            if ep >= 2:
                with torch.no_grad():
                    for pe, pc in zip(ema.parameters(), net.parameters()):
                        pe.mul_(ema_decay).add_(pc, alpha=1.0 - ema_decay)
        if ep < 2:
            ema.load_state_dict(net.state_dict())
        sched.step()

        if X_va_t is not None:
            pv = _predict_probs(ema, X_va_t, X_cat_va_t)
            ll = log_loss(y_va, pv)
            if ll < best_ll:
                best_ll, best_ep, best_va_p = ll, ep + 1, pv
                best_state = {k: v.detach().clone() for k, v in ema.state_dict().items()}

    if X_va_t is not None and best_state is not None:
        ema.load_state_dict(best_state)
    te_p = _predict_probs(ema, X_te_t, X_cat_te_t) if X_te_t is not None else None
    return best_va_p, te_p, best_ep
