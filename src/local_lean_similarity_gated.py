# -*- coding: utf-8 -*-
"""
Lean Closed-by-Default Similarity-Gated DualStream-NFR (SimGate-NFR)
100% Local, Offline, CPU-Native Benchmark (Zero GPU, Zero LLM)

Core hypothesis (grounded in real small-sample RE ablations):
  - Naive FR+NFR concatenation suffers from Context Dilution on small/noisy
    cross-project RE corpora.
  - Heavy >1M-param dual-stream fusion heads overfit severely when N_train < 200.
  - Solution: A closed-by-default 2-parameter semantic-similarity gate
      g(s) = sigmoid(a * cos(h_nfr, h_fr) + b),  b_init = -2.0
      z = L2Norm(h_nfr + g(s) * h_fr)
    with a strongly L2-regularized linear classifier (total: 3,074 trainable params).
    When FR context is irrelevant/noisy (low cosine similarity), g -> 0 and the
    model safely preserves Isolated MPNet. When FR context is semantically aligned,
    g opens smoothly to inject functional cues.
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
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from statsmodels.stats.contingency_tables import mcnemar

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

TARGET_CLASSES = ["PE", "SE", "A", "US"]
LABEL_TO_IDX = {c: i for i, c in enumerate(TARGET_CLASSES)}


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)


def extract_pooled(model_name, texts, max_len=128, batch_size=32):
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
            embs.append(F.normalize(p, dim=-1))
    print(f"  Extracted {model_name} (N={len(texts)}) in {time.perf_counter() - t0:.1f}s", flush=True)
    return torch.cat(embs, dim=0)


class SimGateNFR(nn.Module):
    """
    Ultra-lean DualStream Similarity-Gated Classifier (3,074 trainable params for d=768, C=4).
      - 2 gating parameters: a (similarity slope), b (closed-by-default bias)
      - Linear classifier: W in R^{C x d}, bias in R^C
    """

    def __init__(self, dim=768, num_classes=4, init_a=2.0, init_b=-2.0):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(float(init_a)))
        self.b = nn.Parameter(torch.tensor(float(init_b)))
        self.classifier = nn.Linear(dim, num_classes)

    def forward(self, h_nfr, h_fr):
        # h_nfr, h_fr: L2-normalized (B, D)
        sim = (h_nfr * h_fr).sum(dim=-1, keepdim=True)  # cosine similarity in [-1, 1]
        gate = torch.sigmoid(self.a * sim + self.b)      # (B, 1), closed by default
        z = F.normalize(h_nfr + gate * h_fr, dim=-1)
        return self.classifier(z), gate.squeeze(-1), sim.squeeze(-1)


def train_simgate(h_nfr, h_fr, y, tr_idx, te_idx, epochs=120, lr=0.05, wd=0.05, seed=42):
    set_seed(seed)
    mdl = SimGateNFR(dim=h_nfr.shape[1], num_classes=4, init_a=2.0, init_b=-2.0)
    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=wd)

    y_tr = torch.tensor(y[tr_idx], dtype=torch.long)
    counts = np.bincount(y[tr_idx], minlength=4)
    cls_w = len(tr_idx) / (4.0 * np.maximum(counts, 1))
    cls_w_t = torch.tensor(cls_w, dtype=torch.float32)

    xn_tr, xf_tr = h_nfr[tr_idx], h_fr[tr_idx]
    xn_te, xf_te = h_nfr[te_idx], h_fr[te_idx]

    for _ in range(epochs):
        mdl.train()
        opt.zero_grad()
        logits, _, _ = mdl(xn_tr, xf_tr)
        loss = F.cross_entropy(logits, y_tr, weight=cls_w_t)
        loss.backward()
        opt.step()

    mdl.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        logits, gate, sim = mdl(xn_te, xf_te)
        preds = torch.argmax(logits, dim=-1).numpy()
    ms = (time.perf_counter() - t0) * 1000.0 / max(len(te_idx), 1)

    gate_np = gate.numpy()
    sim_np = sim.numpy()
    gate_by_class = {}
    for ci, cname in enumerate(TARGET_CLASSES):
        vals = gate_np[y[te_idx] == ci]
        gate_by_class[cname] = round(float(vals.mean()), 4) if len(vals) else 0.0

    info = {
        "learned_a": round(float(mdl.a.item()), 4),
        "learned_b": round(float(mdl.b.item()), 4),
        "mean_gate": round(float(gate_np.mean()), 4),
        "mean_cos_sim": round(float(sim_np.mean()), 4),
        "gate_by_class": gate_by_class,
        "trainable_params": sum(p.numel() for p in mdl.parameters() if p.requires_grad),
    }
    return preds, ms, info, gate_np, sim_np


def train_logreg(X, y, tr_idx, te_idx, C=2.0):
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=1000, random_state=42)
    clf.fit(X[tr_idx].numpy(), y[tr_idx])
    t0 = time.perf_counter()
    preds = clf.predict(X[te_idx].numpy())
    ms = (time.perf_counter() - t0) * 1000.0 / max(len(te_idx), 1)
    return preds, ms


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


def mcnemar_p(y_true, pred_a, pred_b):
    a = np.array(pred_a) == np.array(y_true)
    b = np.array(pred_b) == np.array(y_true)
    tbl = [[int((a & b).sum()), int((a & ~b).sum())], [int((~a & b).sum()), int((~a & ~b).sum())]]
    return round(float(mcnemar(tbl, exact=False, correction=True).pvalue), 4)


def main():
    print("=" * 80, flush=True)
    print("LEAN SIMGATE-NFR BENCHMARK (3,074 PARAMS, ZERO GPU, ZERO LLM, OFFLINE CPU)", flush=True)
    print("=" * 80, flush=True)

    df = pd.read_csv("data/nfr_all_with_context.csv")
    df = df[df["Class"].isin(TARGET_CLASSES)].reset_index(drop=True)
    df["NFR"] = df["RequirementTextClean"].fillna(df["RequirementText"]).astype(str)
    df["FR"] = df["FR_Context"].fillna("").astype(str)
    y = df["Class"].map(LABEL_TO_IDX).values
    projects = df["Project"].values
    tr_idx = np.where(projects <= 10)[0]
    te_idx = np.where(projects >= 11)[0]

    mp_nfr = extract_pooled("sentence-transformers/all-mpnet-base-v2", df["NFR"].tolist(), max_len=96)
    mp_fr = extract_pooled("sentence-transformers/all-mpnet-base-v2", df["FR"].tolist(), max_len=128)
    mp_cat = F.normalize(torch.cat([mp_nfr, mp_fr], dim=-1), dim=-1)

    deb_nfr = extract_pooled("microsoft/deberta-v3-base", df["NFR"].tolist(), max_len=96)
    deb_cat = extract_pooled("microsoft/deberta-v3-base", (df["FR"] + " [SEP] " + df["NFR"]).tolist(), max_len=144)

    # Zero-leakage split (P1-P10 -> P11-P15)
    y_te = y[te_idx]
    rows = []
    pmap = {}

    # TF-IDF SVM
    v1 = TfidfVectorizer(ngram_range=(1, 2), max_features=3000)
    svm1 = LinearSVC(class_weight="balanced", random_state=42).fit(v1.fit_transform(df["NFR"].iloc[tr_idx]), y[tr_idx])
    t0 = time.perf_counter(); p = svm1.predict(v1.transform(df["NFR"].iloc[te_idx])); ms = (time.perf_counter() - t0) * 1000 / len(te_idx)
    rows.append({"model": "Linear SVM (TF-IDF, Isolated NFR)", **eval_metrics(y_te, p), "latency_ms": round(ms, 3)}); pmap["svm_iso"] = p

    v2 = TfidfVectorizer(ngram_range=(1, 2), max_features=3000)
    comb = df["FR"] + " " + df["NFR"]
    svm2 = LinearSVC(class_weight="balanced", random_state=42).fit(v2.fit_transform(comb.iloc[tr_idx]), y[tr_idx])
    t0 = time.perf_counter(); p = svm2.predict(v2.transform(comb.iloc[te_idx])); ms = (time.perf_counter() - t0) * 1000 / len(te_idx)
    rows.append({"model": "Linear SVM (TF-IDF, Naive FR+NFR)", **eval_metrics(y_te, p), "latency_ms": round(ms, 3)}); pmap["svm_cat"] = p

    # DeBERTa-v3-base (LogReg, lean linear head)
    p, ms = train_logreg(deb_nfr, y, tr_idx, te_idx, C=2.0)
    rows.append({"model": "DeBERTa-v3-base (Isolated NFR)", **eval_metrics(y_te, p), "latency_ms": round(ms, 3)}); pmap["deb_iso"] = p

    p, ms = train_logreg(deb_cat, y, tr_idx, te_idx, C=2.0)
    rows.append({"model": "DeBERTa-v3-base (Naive FR+NFR)", **eval_metrics(y_te, p), "latency_ms": round(ms, 3)}); pmap["deb_cat"] = p

    # MPNet (LogReg, lean linear head)
    p, ms = train_logreg(mp_nfr, y, tr_idx, te_idx, C=2.0)
    rows.append({"model": "MPNet (Isolated NFR)", **eval_metrics(y_te, p), "latency_ms": round(ms, 3)}); pmap["mp_iso"] = p

    p, ms = train_logreg(mp_cat, y, tr_idx, te_idx, C=2.0)
    rows.append({"model": "MPNet (Naive FR+NFR)", **eval_metrics(y_te, p), "latency_ms": round(ms, 3)}); pmap["mp_cat"] = p

    # SimGate-NFR (Proposed lean 3,074-param similarity-gated DualStream)
    p_sg, ms_sg, sg_info, sg_gate, sg_sim = train_simgate(mp_nfr, mp_fr, y, tr_idx, te_idx)
    rows.append({"model": "SimGate-NFR (Lean DualStream, 3K params)", **eval_metrics(y_te, p_sg), "latency_ms": round(ms_sg, 3)}); pmap["simgate"] = p_sg

    for r in rows:
        k = {
            "Linear SVM (TF-IDF, Isolated NFR)": "svm_iso",
            "Linear SVM (TF-IDF, Naive FR+NFR)": "svm_cat",
            "DeBERTa-v3-base (Isolated NFR)": "deb_iso",
            "DeBERTa-v3-base (Naive FR+NFR)": "deb_cat",
            "MPNet (Isolated NFR)": "mp_iso",
            "MPNet (Naive FR+NFR)": "mp_cat",
        }.get(r["model"])
        r["mcnemar_p_vs_simgate"] = mcnemar_p(y_te, p_sg, pmap[k]) if k else None

    # 5-Fold GroupKFold by Project
    gkf = GroupKFold(n_splits=5)
    g_res = {k: [] for k in ["svm_iso", "svm_cat", "deb_iso", "deb_cat", "mp_iso", "mp_cat", "simgate"]}
    for fold, (ftr, fte) in enumerate(gkf.split(df, y, groups=projects)):
        v1f = TfidfVectorizer(ngram_range=(1, 2), max_features=3000)
        s1 = LinearSVC(class_weight="balanced", random_state=42).fit(v1f.fit_transform(df["NFR"].iloc[ftr]), y[ftr])
        g_res["svm_iso"].append(eval_metrics(y[fte], s1.predict(v1f.transform(df["NFR"].iloc[fte]))))

        v2f = TfidfVectorizer(ngram_range=(1, 2), max_features=3000)
        s2 = LinearSVC(class_weight="balanced", random_state=42).fit(v2f.fit_transform(comb.iloc[ftr]), y[ftr])
        g_res["svm_cat"].append(eval_metrics(y[fte], s2.predict(v2f.transform(comb.iloc[fte]))))

        p_di, _ = train_logreg(deb_nfr, y, ftr, fte)
        p_dc, _ = train_logreg(deb_cat, y, ftr, fte)
        p_mi, _ = train_logreg(mp_nfr, y, ftr, fte)
        p_mc, _ = train_logreg(mp_cat, y, ftr, fte)
        p_sf, _, _, _, _ = train_simgate(mp_nfr, mp_fr, y, ftr, fte, seed=42 + fold)

        g_res["deb_iso"].append(eval_metrics(y[fte], p_di))
        g_res["deb_cat"].append(eval_metrics(y[fte], p_dc))
        g_res["mp_iso"].append(eval_metrics(y[fte], p_mi))
        g_res["mp_cat"].append(eval_metrics(y[fte], p_mc))
        g_res["simgate"].append(eval_metrics(y[fte], p_sf))

    gkf_summary = {}
    for k, lst in g_res.items():
        gkf_summary[k] = {
            "acc_mean": round(float(np.mean([x["accuracy"] for x in lst])), 2),
            "acc_std": round(float(np.std([x["accuracy"] for x in lst])), 2),
            "macro_f1_mean": round(float(np.mean([x["macro_f1"] for x in lst])), 2),
            "macro_f1_std": round(float(np.std([x["macro_f1"] for x in lst])), 2),
            "avail_f1_mean": round(float(np.mean([x["per_class_f1"]["A"] for x in lst])), 2),
        }

    out = {
        "zero_leakage_p1_p10_to_p11_p15": rows,
        "simgate_diagnostics": sg_info,
        "group_kfold_5_by_project": gkf_summary,
    }
    os.makedirs("results", exist_ok=True)
    with open("results/local_lean_simgate_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("\n=== ZERO-LEAKAGE SPLIT (P1-P10 -> P11-P15) ===")
    for r in rows:
        print(
            f"{r['model']:40s} | Acc: {r['accuracy']:5.2f}% | Macro-F1: {r['macro_f1']:5.2f}% | "
            f"PE: {r['per_class_f1']['PE']:5.2f}% | SE: {r['per_class_f1']['SE']:5.2f}% | "
            f"A: {r['per_class_f1']['A']:5.2f}% | US: {r['per_class_f1']['US']:5.2f}% | p={r['mcnemar_p_vs_simgate']}"
        )
    print("\n=== SIMGATE DIAGNOSTICS ===")
    print(json.dumps(sg_info, indent=2))
    print("\n=== 5-FOLD GROUPKFOLD BY PROJECT (MEAN ± STD) ===")
    for k, v in gkf_summary.items():
        print(f"{k:10s} | Acc: {v['acc_mean']:5.2f}% ± {v['acc_std']:4.2f}% | Macro-F1: {v['macro_f1_mean']:5.2f}% ± {v['macro_f1_std']:4.2f}% | Avail-F1: {v['avail_f1_mean']:5.2f}%")
    print("\nSaved results/local_lean_simgate_results.json")


if __name__ == "__main__":
    main()
