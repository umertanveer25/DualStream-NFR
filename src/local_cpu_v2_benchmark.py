# -*- coding: utf-8 -*-
"""
CPU-Native DualStream-NFR v2 Benchmark (Zero GPU, Zero LLM, 100% Local & Offline)

Uses locally cached HuggingFace backbones (all-mpnet-base-v2, deberta-v3-base)
with cached token-level top-4 hidden states so the FULL upgraded architecture
trains and evaluates cleanly on CPU in ~2 minutes:
  1. H-CLAF over top-4 transformer layers (preserving token sequences)
  2. Token-Level Asymmetric Cross-Attention (NFR queries -> FR keys/values)
  3. d-dimensional Vector Adaptive Context Gate (ACG) with residual fusion
  4. Multi-Task FR-NFR Link Verification head (real vs. mismatched FR pairs)
  5. Class-Balanced Focal Loss + Supervised Contrastive Regularization (SupCon)

Evaluated on:
  - Strict zero-leakage split: train_p1_p10.csv -> test_p11_p15.csv
  - 5-fold GroupKFold by Project on nfr_all_with_context.csv
  - Exact same splits for TF-IDF+SVM, MPNet, DeBERTa-v3-base, and v2 ablations
  - McNemar's test vs. strongest baselines + CPU latency (ms/sample)
"""

import os
import time
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from statsmodels.stats.contingency_tables import mcnemar

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

TARGET_CLASSES = ["PE", "SE", "A", "US"]
LABEL_TO_IDX = {c: i for i, c in enumerate(TARGET_CLASSES)}
MAX_NFR_LEN = 48
MAX_FR_LEN = 64


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)


def extract_top4_tokens(model_name, texts, max_len, batch_size=32):
    """Extract top-4 layer token hidden states on CPU once and cache in memory."""
    print(f"  Extracting top-4 token states from {model_name} (N={len(texts)}, max_len={max_len})...", flush=True)
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    mdl = AutoModel.from_pretrained(model_name, local_files_only=True)
    mdl.eval()

    all_top4, all_masks, all_ids = [], [], []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = [str(x) if pd.notna(x) else "" for x in texts[i:i + batch_size]]
            enc = tok(
                batch,
                padding="max_length",
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            )
            out = mdl(**enc, output_hidden_states=True)
            # Stack last 4 layers: (B, 4, L, D) float16 saves RAM while keeping accuracy
            top4 = torch.stack(out.hidden_states[-4:], dim=1).half()
            all_top4.append(top4)
            all_masks.append(enc["attention_mask"].bool())
            all_ids.append(enc["input_ids"])

    elapsed = time.perf_counter() - t0
    print(f"    Done in {elapsed:.1f}s", flush=True)
    return tok, torch.cat(all_top4, dim=0), torch.cat(all_masks, dim=0), torch.cat(all_ids, dim=0)


def extract_pooled(model_name, texts, max_len=128, batch_size=32):
    """Extract mean-pooled last hidden state embeddings on CPU."""
    print(f"  Extracting pooled embeddings from {model_name} (N={len(texts)})...", flush=True)
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    mdl = AutoModel.from_pretrained(model_name, local_files_only=True)
    mdl.eval()
    embs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = [str(x) if pd.notna(x) else "" for x in texts[i:i + batch_size]]
            enc = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            h = mdl(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            p = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-6)
            embs.append(p)
    print(f"    Done in {time.perf_counter() - t0:.1f}s", flush=True)
    return torch.cat(embs, dim=0)


class ClassBalancedFocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction="none", weight=self.alpha)
        pt = torch.exp(-ce)
        return (((1.0 - pt) ** self.gamma) * ce).mean()


class SupConLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        b = features.shape[0]
        if b < 2:
            return torch.tensor(0.0, device=features.device)
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float()
        logits_mask = 1.0 - torch.eye(b)
        mask = mask * logits_mask
        sim = torch.matmul(features, features.T) / self.temperature
        sim_max, _ = torch.max(sim, dim=1, keepdim=True)
        logits = sim - sim_max.detach()
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp(min=1e-8))
        pos = mask.sum(dim=1)
        valid = pos > 0
        if valid.sum() == 0:
            return torch.tensor(0.0, device=features.device)
        return -((mask[valid] * log_prob[valid]).sum(dim=1) / pos[valid]).mean()


class DualStreamNFRv2Head(nn.Module):
    """
    Lightweight CPU-native DualStream-NFR v2 operating directly on top-4
    token-level hidden states from decoupled NFR and FR streams.
    """

    def __init__(
        self,
        hidden_dim=768,
        proj_dim=256,
        num_heads=4,
        num_classes=4,
        dropout=0.25,
        use_hclaf=True,
        use_acg=True,
    ):
        super().__init__()
        self.use_hclaf = use_hclaf
        self.use_acg = use_acg

        # Project token dims (768 -> 256) for fast, low-variance CPU cross-attention
        self.nfr_proj = nn.Linear(hidden_dim, proj_dim)
        self.fr_proj = nn.Linear(hidden_dim, proj_dim)

        # H-CLAF layer attention scorers
        self.nfr_layer_attn = nn.Sequential(nn.Linear(hidden_dim, 64), nn.Tanh(), nn.Linear(64, 1))
        self.fr_layer_attn = nn.Sequential(nn.Linear(hidden_dim, 64), nn.Tanh(), nn.Linear(64, 1))

        # Token-level asymmetric cross-attention (NFR queries -> FR keys/values)
        self.cross_attn = nn.MultiheadAttention(proj_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(proj_dim)

        # d-dimensional Vector Adaptive Context Gate
        self.acg = nn.Sequential(
            nn.Linear(proj_dim * 2, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(proj_dim, proj_dim),
            nn.Sigmoid(),
        )

        self.supcon_proj = nn.Sequential(nn.Linear(proj_dim, 128), nn.GELU(), nn.Linear(128, 64))
        self.classifier = nn.Sequential(
            nn.LayerNorm(proj_dim),
            nn.Dropout(dropout),
            nn.Linear(proj_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )
        self.link_head = nn.Sequential(
            nn.Linear(proj_dim * 2, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def _pool_layers(self, top4, mask, scorer):
        # top4: (B, 4, L, D)
        if not self.use_hclaf:
            return top4[:, -1, :, :]
        m = mask.unsqueeze(1).unsqueeze(-1).float()
        summary = (top4 * m).sum(dim=2) / m.sum(dim=2).clamp(min=1e-6)  # (B, 4, D)
        w = F.softmax(scorer(summary), dim=1).unsqueeze(-1)  # (B, 4, 1, 1)
        return (top4 * w).sum(dim=1)  # (B, L, D)

    @staticmethod
    def _mean_pool(seq, mask):
        m = mask.unsqueeze(-1).float()
        return (seq * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-6)

    def forward(self, nfr_top4, nfr_mask, fr_top4, fr_mask):
        nfr_seq = self.nfr_proj(self._pool_layers(nfr_top4.float(), nfr_mask, self.nfr_layer_attn))
        fr_seq = self.fr_proj(self._pool_layers(fr_top4.float(), fr_mask, self.fr_layer_attn))

        # Asymmetric cross-attention: NFR tokens attend to FR tokens
        fr_pad = ~fr_mask
        ctx_seq, attn_w = self.cross_attn(nfr_seq, fr_seq, fr_seq, key_padding_mask=fr_pad)
        ctx_seq = self.cross_norm(ctx_seq)

        h_nfr = self._mean_pool(nfr_seq, nfr_mask)
        h_fr_ctx = self._mean_pool(ctx_seq, nfr_mask)

        if self.use_acg:
            gate = self.acg(torch.cat([h_nfr, h_fr_ctx], dim=-1))
            z = h_nfr + gate * h_fr_ctx
        else:
            gate = torch.ones_like(h_nfr)
            z = h_nfr + h_fr_ctx

        logits = self.classifier(z)
        proj = F.normalize(self.supcon_proj(z), dim=-1)
        link_logits = self.link_head(torch.cat([h_nfr, h_fr_ctx], dim=-1)).squeeze(-1)
        return logits, proj, gate, link_logits, attn_w


class LinearMLPBaseline(nn.Module):
    def __init__(self, in_dim, num_classes=4, dropout=0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def compute_cb_weights(y_train):
    counts = np.bincount(y_train, minlength=4)
    beta = 0.999
    eff = 1.0 - np.power(beta, np.maximum(counts, 1))
    w = (1.0 - beta) / eff
    w = w / w.sum() * 4.0
    return torch.tensor(w, dtype=torch.float32)


def eval_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    _, _, f1m, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    _, _, f1w, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    _, _, cf1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2, 3], average=None, zero_division=0)
    return {
        "accuracy": round(acc * 100, 2),
        "macro_f1": round(f1m * 100, 2),
        "weighted_f1": round(f1w * 100, 2),
        "per_class_f1": {c: round(float(cf1[i]) * 100, 2) for i, c in enumerate(TARGET_CLASSES)},
    }


def train_v2_split(
    nfr_t4, nfr_m, fr_t4, fr_m, y_all, tr_idx, te_idx,
    use_hclaf=True, use_acg=True, use_supcon=True, use_link=True,
    epochs=28, batch_size=24, lr=1.2e-3, seed=42,
):
    set_seed(seed)
    model = DualStreamNFRv2Head(
        hidden_dim=nfr_t4.shape[-1], proj_dim=256, num_heads=4, num_classes=4,
        dropout=0.25, use_hclaf=use_hclaf, use_acg=use_acg,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    focal = ClassBalancedFocalLoss(gamma=2.0, alpha=compute_cb_weights(y_all[tr_idx]))
    supcon = SupConLoss(temperature=0.07)

    tr_t = torch.tensor(tr_idx, dtype=torch.long)
    te_t = torch.tensor(te_idx, dtype=torch.long)
    y_t = torch.tensor(y_all, dtype=torch.long)

    for _ in range(epochs):
        model.train()
        perm = tr_t[torch.randperm(len(tr_t))]
        for i in range(0, len(perm), batch_size):
            b = perm[i:i + batch_size]
            opt.zero_grad()
            logits, proj, _, link_logits, _ = model(nfr_t4[b], nfr_m[b], fr_t4[b], fr_m[b])
            loss = focal(logits, y_t[b])
            if use_supcon:
                loss = loss + 0.15 * supcon(proj, y_t[b])
            if use_link and len(b) > 1:
                pos_l = F.binary_cross_entropy_with_logits(link_logits, torch.ones_like(link_logits))
                neg_b = torch.roll(b, shifts=1)
                _, _, _, neg_link, _ = model(nfr_t4[b], nfr_m[b], fr_t4[neg_b], fr_m[neg_b])
                neg_l = F.binary_cross_entropy_with_logits(neg_link, torch.zeros_like(neg_link))
                loss = loss + 0.15 * 0.5 * (pos_l + neg_l)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        logits, _, gate, pos_link, attn_w = model(nfr_t4[te_t], nfr_m[te_t], fr_t4[te_t], fr_m[te_t])
        preds = torch.argmax(logits, dim=-1).numpy()
        latency_ms = (time.perf_counter() - t0) * 1000.0 / max(len(te_t), 1)
        neg_t = torch.roll(te_t, shifts=1)
        _, _, _, neg_link, _ = model(nfr_t4[te_t], nfr_m[te_t], fr_t4[neg_t], fr_m[neg_t])
        pos_p = torch.sigmoid(pos_link).numpy()
        neg_p = torch.sigmoid(neg_link).numpy()

    link_y = np.concatenate([np.ones(len(pos_p)), np.zeros(len(neg_p))])
    link_s = np.concatenate([pos_p, neg_p])
    link_pred = (link_s >= 0.5).astype(int)
    _, _, link_f1, _ = precision_recall_fscore_support(link_y, link_pred, average="binary", zero_division=0)
    link_res = {
        "accuracy": round(accuracy_score(link_y, link_pred) * 100, 2),
        "f1": round(link_f1 * 100, 2),
        "roc_auc": round(float(roc_auc_score(link_y, link_s)) * 100, 2),
    }

    g_mean = gate.mean(dim=-1).numpy()
    gate_by_class = {}
    for ci, cname in enumerate(TARGET_CLASSES):
        vals = g_mean[y_all[te_idx] == ci]
        gate_by_class[cname] = round(float(vals.mean()), 4) if len(vals) else 0.0

    return preds, latency_ms, link_res, gate_by_class, attn_w, g_mean, pos_p


def train_mlp_baseline(X, y_all, tr_idx, te_idx, epochs=30, lr=1e-3, seed=42):
    set_seed(seed)
    model = LinearMLPBaseline(X.shape[1], num_classes=4, dropout=0.25)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    y_t = torch.tensor(y_all, dtype=torch.long)
    tr_t = torch.tensor(tr_idx, dtype=torch.long)
    te_t = torch.tensor(te_idx, dtype=torch.long)
    for _ in range(epochs):
        model.train()
        perm = tr_t[torch.randperm(len(tr_t))]
        for i in range(0, len(perm), 24):
            b = perm[i:i + 24]
            opt.zero_grad()
            loss = F.cross_entropy(model(X[b]), y_t[b])
            loss.backward()
            opt.step()
    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        preds = torch.argmax(model(X[te_t]), dim=-1).numpy()
    ms = (time.perf_counter() - t0) * 1000.0 / max(len(te_t), 1)
    return preds, ms


def mcnemar_p(y_true, pred_a, pred_b):
    a = np.array(pred_a) == np.array(y_true)
    b = np.array(pred_b) == np.array(y_true)
    tbl = [[int((a & b).sum()), int((a & ~b).sum())], [int((~a & b).sum()), int((~a & ~b).sum())]]
    return round(float(mcnemar(tbl, exact=False, correction=True).pvalue), 4)


def main():
    print("=" * 80, flush=True)
    print("LOCAL CPU-NATIVE DUALSTREAM-NFR v2 BENCHMARK (NO GPU / NO LLM)", flush=True)
    print("=" * 80, flush=True)

    df = pd.read_csv("data/nfr_all_with_context.csv")
    df = df[df["Class"].isin(TARGET_CLASSES)].reset_index(drop=True)
    df["NFR"] = df["RequirementTextClean"].fillna(df["RequirementText"]).astype(str)
    df["FR"] = df["FR_Context"].fillna("").astype(str)
    y = df["Class"].map(LABEL_TO_IDX).values
    projects = df["Project"].values

    tr_idx = np.where(projects <= 10)[0]
    te_idx = np.where(projects >= 11)[0]
    print(f"Total NFR samples: {len(df)} | Zero-leakage split: Train P1-P10 = {len(tr_idx)}, Test P11-P15 = {len(te_idx)}", flush=True)

    # 1. Extract cached representations once on CPU
    tok_mp, nfr_t4, nfr_m, _ = extract_top4_tokens("sentence-transformers/all-mpnet-base-v2", df["NFR"].tolist(), MAX_NFR_LEN)
    _, fr_t4, fr_m, fr_ids = extract_top4_tokens("sentence-transformers/all-mpnet-base-v2", df["FR"].tolist(), MAX_FR_LEN)

    mpnet_nfr = nfr_t4[:, -1, :, :].float()
    mpnet_nfr_pool = (mpnet_nfr * nfr_m.unsqueeze(-1).float()).sum(1) / nfr_m.unsqueeze(-1).float().sum(1).clamp(min=1e-6)
    mpnet_fr = fr_t4[:, -1, :, :].float()
    mpnet_fr_pool = (mpnet_fr * fr_m.unsqueeze(-1).float()).sum(1) / fr_m.unsqueeze(-1).float().sum(1).clamp(min=1e-6)
    mpnet_cat_pool = torch.cat([mpnet_nfr_pool, mpnet_fr_pool], dim=-1)

    deb_nfr_pool = extract_pooled("microsoft/deberta-v3-base", df["NFR"].tolist(), max_len=64)
    deb_cat_pool = extract_pooled("microsoft/deberta-v3-base", (df["FR"] + " [SEP] " + df["NFR"]).tolist(), max_len=112)

    # 2. Zero-leakage split evaluation
    print("\n--- Zero-Leakage Project Split (P1-P10 -> P11-P15) ---", flush=True)
    y_te = y[te_idx]
    results = []
    preds_map = {}

    # TF-IDF + SVM (Isolated)
    vec1 = TfidfVectorizer(ngram_range=(1, 2), max_features=3000)
    Xtr1, Xte1 = vec1.fit_transform(df["NFR"].iloc[tr_idx]), vec1.transform(df["NFR"].iloc[te_idx])
    svm1 = LinearSVC(class_weight="balanced", random_state=42).fit(Xtr1, y[tr_idx])
    t0 = time.perf_counter(); p_svm1 = svm1.predict(Xte1); ms_svm1 = (time.perf_counter() - t0) * 1000 / len(te_idx)
    results.append({"model": "Linear SVM (TF-IDF, Isolated NFR)", **eval_metrics(y_te, p_svm1), "latency_ms": round(ms_svm1, 3)})
    preds_map["svm_iso"] = p_svm1

    # TF-IDF + SVM (Naive FR+NFR)
    vec2 = TfidfVectorizer(ngram_range=(1, 2), max_features=3000)
    comb = (df["FR"] + " " + df["NFR"])
    Xtr2, Xte2 = vec2.fit_transform(comb.iloc[tr_idx]), vec2.transform(comb.iloc[te_idx])
    svm2 = LinearSVC(class_weight="balanced", random_state=42).fit(Xtr2, y[tr_idx])
    t0 = time.perf_counter(); p_svm2 = svm2.predict(Xte2); ms_svm2 = (time.perf_counter() - t0) * 1000 / len(te_idx)
    results.append({"model": "Linear SVM (TF-IDF, Naive FR+NFR)", **eval_metrics(y_te, p_svm2), "latency_ms": round(ms_svm2, 3)})
    preds_map["svm_cat"] = p_svm2

    # DeBERTa-v3-base baselines
    p_deb_iso, ms_deb_iso = train_mlp_baseline(deb_nfr_pool, y, tr_idx, te_idx)
    results.append({"model": "DeBERTa-v3-base (Isolated NFR)", **eval_metrics(y_te, p_deb_iso), "latency_ms": round(ms_deb_iso, 3)})
    preds_map["deb_iso"] = p_deb_iso

    p_deb_cat, ms_deb_cat = train_mlp_baseline(deb_cat_pool, y, tr_idx, te_idx)
    results.append({"model": "DeBERTa-v3-base (Naive FR+NFR)", **eval_metrics(y_te, p_deb_cat), "latency_ms": round(ms_deb_cat, 3)})
    preds_map["deb_cat"] = p_deb_cat

    # MPNet baselines
    p_mp_iso, ms_mp_iso = train_mlp_baseline(mpnet_nfr_pool, y, tr_idx, te_idx)
    results.append({"model": "MPNet (Isolated NFR)", **eval_metrics(y_te, p_mp_iso), "latency_ms": round(ms_mp_iso, 3)})
    preds_map["mp_iso"] = p_mp_iso

    p_mp_cat, ms_mp_cat = train_mlp_baseline(mpnet_cat_pool, y, tr_idx, te_idx)
    results.append({"model": "MPNet (Naive FR+NFR)", **eval_metrics(y_te, p_mp_cat), "latency_ms": round(ms_mp_cat, 3)})
    preds_map["mp_cat"] = p_mp_cat

    # DualStream-NFR v2 (Full)
    p_v2, ms_v2, link_res, gate_cls, attn_w, g_mean, pos_p = train_v2_split(
        nfr_t4, nfr_m, fr_t4, fr_m, y, tr_idx, te_idx,
        use_hclaf=True, use_acg=True, use_supcon=True, use_link=True, seed=42,
    )
    results.append({"model": "DualStream-NFR v2 (Full)", **eval_metrics(y_te, p_v2), "latency_ms": round(ms_v2, 3)})
    preds_map["v2_full"] = p_v2

    # Ablations
    ablations = [
        ("v2 w/o Link Verification", dict(use_hclaf=True, use_acg=True, use_supcon=True, use_link=False)),
        ("v2 w/o Vector ACG", dict(use_hclaf=True, use_acg=False, use_supcon=True, use_link=True)),
        ("v2 w/o SupCon Loss", dict(use_hclaf=True, use_acg=True, use_supcon=False, use_link=True)),
        ("v2 w/o H-CLAF (last layer)", dict(use_hclaf=False, use_acg=True, use_supcon=True, use_link=True)),
    ]
    ablation_rows = []
    for name, kw in ablations:
        pa, msa, la, _, _, _, _ = train_v2_split(nfr_t4, nfr_m, fr_t4, fr_m, y, tr_idx, te_idx, seed=42, **kw)
        ablation_rows.append({"variant": name, **eval_metrics(y_te, pa), "link_auc": la["roc_auc"], "latency_ms": round(msa, 3)})

    # McNemar's test vs baselines
    for r in results:
        key = {
            "Linear SVM (TF-IDF, Isolated NFR)": "svm_iso",
            "Linear SVM (TF-IDF, Naive FR+NFR)": "svm_cat",
            "DeBERTa-v3-base (Isolated NFR)": "deb_iso",
            "DeBERTa-v3-base (Naive FR+NFR)": "deb_cat",
            "MPNet (Isolated NFR)": "mp_iso",
            "MPNet (Naive FR+NFR)": "mp_cat",
        }.get(r["model"])
        r["mcnemar_p_vs_v2"] = mcnemar_p(y_te, p_v2, preds_map[key]) if key else None

    # 3. 5-Fold GroupKFold by Project (robust cross-project validation)
    print("\n--- 5-Fold GroupKFold by Project (Mean ± Std) ---", flush=True)
    gkf = GroupKFold(n_splits=5)
    gkf_scores = {"mp_iso": [], "mp_cat": [], "deb_iso": [], "v2_full": [], "v2_link_auc": []}
    for fold, (ftr, fte) in enumerate(gkf.split(df, y, groups=projects)):
        pm, _ = train_mlp_baseline(mpnet_nfr_pool, y, ftr, fte, seed=42 + fold)
        pmc, _ = train_mlp_baseline(mpnet_cat_pool, y, ftr, fte, seed=42 + fold)
        pd_i, _ = train_mlp_baseline(deb_nfr_pool, y, ftr, fte, seed=42 + fold)
        pv2, _, lres, _, _, _, _ = train_v2_split(nfr_t4, nfr_m, fr_t4, fr_m, y, ftr, fte, seed=42 + fold)
        gkf_scores["mp_iso"].append(eval_metrics(y[fte], pm))
        gkf_scores["mp_cat"].append(eval_metrics(y[fte], pmc))
        gkf_scores["deb_iso"].append(eval_metrics(y[fte], pd_i))
        gkf_scores["v2_full"].append(eval_metrics(y[fte], pv2))
        gkf_scores["v2_link_auc"].append(lres["roc_auc"])

    gkf_summary = {}
    for k in ["mp_iso", "mp_cat", "deb_iso", "v2_full"]:
        accs = [x["accuracy"] for x in gkf_scores[k]]
        f1ms = [x["macro_f1"] for x in gkf_scores[k]]
        avfs = [x["per_class_f1"]["A"] for x in gkf_scores[k]]
        gkf_summary[k] = {
            "acc_mean": round(float(np.mean(accs)), 2),
            "acc_std": round(float(np.std(accs)), 2),
            "macro_f1_mean": round(float(np.mean(f1ms)), 2),
            "macro_f1_std": round(float(np.std(f1ms)), 2),
            "avail_f1_mean": round(float(np.mean(avfs)), 2),
        }
    gkf_summary["v2_link_auc_mean"] = round(float(np.mean(gkf_scores["v2_link_auc"])), 2)
    gkf_summary["v2_link_auc_std"] = round(float(np.std(gkf_scores["v2_link_auc"])), 2)

    # 4. Qualitative FR-token attribution examples (1 per class + 1 extra)
    examples = []
    chosen = set()
    for c_idx in [0, 1, 2, 3, 2]:
        for j, idx in enumerate(te_idx):
            if y[idx] == c_idx and j not in chosen and df["FR"].iloc[idx].strip():
                chosen.add(j)
                n_len = int(nfr_m[idx].sum().item())
                f_len = int(fr_m[idx].sum().item())
                scores = attn_w[j, :n_len, :f_len].mean(dim=0).numpy()
                tokens = tok_mp.convert_ids_to_tokens(fr_ids[idx, :f_len].tolist())
                pairs = [
                    (t.replace("\u2581", "").replace("##", ""), float(s))
                    for t, s in zip(tokens, scores)
                    if t not in ("<s>", "</s>", "<pad>", "[CLS]", "[SEP]", "[PAD]", ".", ",", ";")
                ]
                pairs.sort(key=lambda x: x[1], reverse=True)
                examples.append({
                    "true_class": TARGET_CLASSES[y[idx]],
                    "pred_class": TARGET_CLASSES[p_v2[j]],
                    "gate_mean": round(float(g_mean[j]), 4),
                    "link_prob": round(float(pos_p[j]), 4),
                    "nfr": df["NFR"].iloc[idx][:180],
                    "fr_context": df["FR"].iloc[idx][:180],
                    "top_fr_tokens": [{"token": t, "weight": round(w, 4)} for t, w in pairs[:5]],
                })
                break

    out = {
        "zero_leakage_p1_p10_to_p11_p15": results,
        "ablations_zero_leakage": ablation_rows,
        "link_verification_zero_leakage": link_res,
        "mean_gate_by_class": gate_cls,
        "group_kfold_5_by_project": gkf_summary,
        "qualitative_traceability_examples": examples,
    }
    os.makedirs("results", exist_ok=True)
    with open("results/local_cpu_v2_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("\n=== ZERO-LEAKAGE SPLIT RESULTS (P1-P10 -> P11-P15) ===")
    for r in results:
        print(
            f"{r['model']:36s} | Acc: {r['accuracy']:5.2f}% | Macro-F1: {r['macro_f1']:5.2f}% | "
            f"A-F1: {r['per_class_f1']['A']:5.2f}% | SE-F1: {r['per_class_f1']['SE']:5.2f}% | "
            f"Lat: {r['latency_ms']:.3f}ms | p={r['mcnemar_p_vs_v2']}"
        )
    print("\n=== LINK VERIFICATION (REAL vs MISMATCHED FR PAIRS) ===")
    print(json.dumps(link_res, indent=2))
    print("\n=== MEAN GATE BY CLASS ===")
    print(json.dumps(gate_cls, indent=2))
    print("\n=== 5-FOLD GROUPKFOLD BY PROJECT ===")
    print(json.dumps(gkf_summary, indent=2))
    print("\nSaved results/local_cpu_v2_benchmark.json")


if __name__ == "__main__":
    main()
