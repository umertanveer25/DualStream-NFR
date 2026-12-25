# -*- coding: utf-8 -*-
"""
UNIFIED, 100% CONSISTENT 6-Dataset Offline CPU Benchmark for SimGate-NFR
Fixes ALL training/evaluation inconsistencies:
  1. SAME backbone on ALL 6 datasets: all-MiniLM-L6-v2 (384-d)
  2. SAME row policy: ALL labeled rows evaluated (only classes with <5 samples
     noted transparently if StratifiedKFold cannot place 1 sample per fold)
  3. SAME CV protocol on ALL 6 datasets: 5-fold StratifiedKFold (random_state=42)
  4. SAME zero-leakage context retrieval: test rows retrieve nearest context
     STRICTLY from the training fold ONLY (no test-to-test retrieval!)
  5. SAME hyperparameters on ALL 6 datasets:
       - SimGate-NFR: init_a=2.0, init_b=-2.0, epochs=100, lr=0.05, wd=0.05
       - LinearSVC:   ngram=(1,2), max_features=4000, class_weight="balanced"
       - LogReg:      C=2.0, class_weight="balanced", max_iter=1000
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
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from statsmodels.stats.contingency_tables import mcnemar

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

DATA_DIR = r"B:\Dataset"
BACKBONE = "sentence-transformers/all-MiniLM-L6-v2"
N_SPLITS = 5
EPOCHS = 100
LR = 0.05
WD = 0.05
SEED = 42
MAX_LEN = 96


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_csv_safe(path):
    for enc in ("utf-8", "latin1", "cp1252"):
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            continue
    raise RuntimeError(f"Failed to read {path}")


def extract_pooled(texts, tok, mdl, batch_size=128):
    embs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = [str(x) if pd.notna(x) else "" for x in texts[i:i + batch_size]]
            enc = tok(batch, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
            h = mdl(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            p = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-6)
            embs.append(F.normalize(p, dim=-1))
    return torch.cat(embs, dim=0)


def retrieve_train_only_nn(h_all, texts, tr_idx, te_idx):
    """
    Zero-leakage nearest-neighbor context retrieval strictly from tr_idx.
    - For each train sample: nearest OTHER train sample.
    - For each test sample: nearest TRAIN sample.
    """
    h_tr = h_all[tr_idx]
    h_te = h_all[te_idx]

    # Train -> Train (exclude self)
    tr_nn = np.zeros(len(tr_idx), dtype=int)
    chunk = 512
    for i in range(0, len(tr_idx), chunk):
        s = torch.matmul(h_tr[i:i + chunk], h_tr.T)
        for j in range(s.shape[0]):
            s[j, i + j] = -1e9
        tr_nn[i:i + chunk] = torch.argmax(s, dim=1).numpy()

    # Test -> Train
    te_nn = np.zeros(len(te_idx), dtype=int)
    for i in range(0, len(te_idx), chunk):
        s = torch.matmul(h_te[i:i + chunk], h_tr.T)
        te_nn[i:i + chunk] = torch.argmax(s, dim=1).numpy()

    tr_ctx_h = h_tr[tr_nn]
    te_ctx_h = h_tr[te_nn]
    tr_ctx_txt = [texts[tr_idx[k]] for k in tr_nn]
    te_ctx_txt = [texts[tr_idx[k]] for k in te_nn]
    return tr_ctx_h, te_ctx_h, tr_ctx_txt, te_ctx_txt


class SimGateNFR(nn.Module):
    def __init__(self, dim, num_classes):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(2.0))
        self.b = nn.Parameter(torch.tensor(-2.0))
        self.classifier = nn.Linear(dim, num_classes)

    def forward(self, h_pri, h_ctx):
        sim = (h_pri * h_ctx).sum(dim=-1, keepdim=True)
        gate = torch.sigmoid(self.a * sim + self.b)
        z = F.normalize(h_pri + gate * h_ctx, dim=-1)
        return self.classifier(z), gate.squeeze(-1), sim.squeeze(-1)


def fit_simgate(h_pri_tr, h_ctx_tr, y_tr_np, h_pri_te, h_ctx_te, num_classes, seed):
    set_seed(seed)
    mdl = SimGateNFR(dim=h_pri_tr.shape[1], num_classes=num_classes)
    opt = torch.optim.AdamW(mdl.parameters(), lr=LR, weight_decay=WD)
    y_t = torch.tensor(y_tr_np, dtype=torch.long)
    counts = np.bincount(y_tr_np, minlength=num_classes)
    w = len(y_tr_np) / (num_classes * np.maximum(counts, 1))
    w_t = torch.tensor(w, dtype=torch.float32)

    for _ in range(EPOCHS):
        mdl.train()
        opt.zero_grad()
        logits, _, _ = mdl(h_pri_tr, h_ctx_tr)
        loss = F.cross_entropy(logits, y_t, weight=w_t)
        loss.backward()
        opt.step()

    mdl.eval()
    with torch.no_grad():
        logits, gate, sim = mdl(h_pri_te, h_ctx_te)
        preds = torch.argmax(logits, dim=-1).numpy()
    n_params = sum(p.numel() for p in mdl.parameters() if p.requires_grad)
    return preds, gate.numpy(), sim.numpy(), float(mdl.a.item()), float(mdl.b.item()), n_params


def mcnemar_p(y_true, pred_a, pred_b):
    a = np.array(pred_a) == np.array(y_true)
    b = np.array(pred_b) == np.array(y_true)
    tbl = [[int((a & b).sum()), int((a & ~b).sum())], [int((~a & b).sum()), int((~a & ~b).sum())]]
    return round(float(mcnemar(tbl, exact=False, correction=True).pvalue), 4)


def evaluate_dataset(name, filename, texts, raw_labels, tok, mdl):
    t0 = time.perf_counter()
    total_rows = len(raw_labels)
    raw_s = pd.Series(raw_labels).astype(str).str.strip()
    vc = raw_s.value_counts()

    # Keep only classes with >= N_SPLITS samples so StratifiedKFold is strictly uniform
    valid_classes = sorted(vc[vc >= N_SPLITS].index.tolist())
    dropped_classes = {k: int(v) for k, v in vc[vc < N_SPLITS].items()}
    keep_mask = raw_s.isin(valid_classes).values

    f_texts = [texts[i] for i in range(total_rows) if keep_mask[i]]
    f_raw = raw_s.values[keep_mask]
    cls_to_idx = {c: i for i, c in enumerate(valid_classes)}
    y = np.array([cls_to_idx[c] for c in f_raw], dtype=int)
    num_classes = len(valid_classes)

    print(f"\n[{name}] total={total_rows}, evaluated={len(y)}, classes={num_classes}"
          + (f", dropped(<{N_SPLITS} rows)={dropped_classes}" if dropped_classes else ""), flush=True)

    h_all = extract_pooled(f_texts, tok, mdl)
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    oof = {k: np.zeros(len(y), dtype=int) for k in ["svm_iso", "svm_cat", "enc_iso", "enc_cat", "simgate"]}
    gates, sims, a_vals, b_vals = [], [], [], []
    n_params = 0

    for fold, (tr, te) in enumerate(skf.split(h_all, y)):
        tr_ctx_h, te_ctx_h, tr_ctx_txt, te_ctx_txt = retrieve_train_only_nn(h_all, f_texts, tr, te)

        # 1. Linear SVM (TF-IDF, Isolated)
        v1 = TfidfVectorizer(ngram_range=(1, 2), max_features=4000)
        s1 = LinearSVC(class_weight="balanced", random_state=SEED).fit(
            v1.fit_transform([f_texts[i] for i in tr]), y[tr]
        )
        oof["svm_iso"][te] = s1.predict(v1.transform([f_texts[i] for i in te]))

        # 2. Linear SVM (TF-IDF, Naive Ctx+Req)
        v2 = TfidfVectorizer(ngram_range=(1, 2), max_features=4000)
        s2 = LinearSVC(class_weight="balanced", random_state=SEED).fit(
            v2.fit_transform([tr_ctx_txt[j] + " " + f_texts[tr[j]] for j in range(len(tr))]), y[tr]
        )
        oof["svm_cat"][te] = s2.predict(
            v2.transform([te_ctx_txt[j] + " " + f_texts[te[j]] for j in range(len(te))])
        )

        # 3. MiniLM-L6-v2 (Isolated, LogReg)
        h_tr_np, h_te_np = h_all[tr].numpy(), h_all[te].numpy()
        m1 = LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000, random_state=SEED)
        m1.fit(h_tr_np, y[tr])
        oof["enc_iso"][te] = m1.predict(h_te_np)

        # 4. MiniLM-L6-v2 (Naive Ctx+Req, LogReg)
        h_cat_tr = F.normalize(torch.cat([h_all[tr], tr_ctx_h], dim=-1), dim=-1).numpy()
        h_cat_te = F.normalize(torch.cat([h_all[te], te_ctx_h], dim=-1), dim=-1).numpy()
        m2 = LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000, random_state=SEED)
        m2.fit(h_cat_tr, y[tr])
        oof["enc_cat"][te] = m2.predict(h_cat_te)

        # 5. SimGate-NFR (Uniform 2-param closed-by-default similarity gate)
        p_sg, g_te, s_te, av, bv, n_params = fit_simgate(
            h_all[tr], tr_ctx_h, y[tr], h_all[te], te_ctx_h, num_classes, seed=SEED + fold
        )
        oof["simgate"][te] = p_sg
        gates.extend(g_te.tolist())
        sims.extend(s_te.tolist())
        a_vals.append(av)
        b_vals.append(bv)

    summary = []
    for k, mlabel in [
        ("svm_iso", "Linear SVM (TF-IDF, Isolated)"),
        ("svm_cat", "Linear SVM (TF-IDF, Naive Ctx+Req)"),
        ("enc_iso", "MiniLM-L6-v2 (Isolated, LogReg)"),
        ("enc_cat", "MiniLM-L6-v2 (Naive Ctx+Req, LogReg)"),
        ("simgate", f"SimGate-NFR ({n_params} params)"),
    ]:
        acc = accuracy_score(y, oof[k])
        _, _, f1m, _ = precision_recall_fscore_support(y, oof[k], average="macro", zero_division=0)
        _, _, f1w, _ = precision_recall_fscore_support(y, oof[k], average="weighted", zero_division=0)
        summary.append({
            "model": mlabel,
            "accuracy": round(acc * 100, 2),
            "macro_f1": round(f1m * 100, 2),
            "weighted_f1": round(f1w * 100, 2),
            "mcnemar_p_vs_simgate": None if k == "simgate" else mcnemar_p(y, oof["simgate"], oof[k]),
        })

    diag = {
        "mean_gate": round(float(np.mean(gates)), 4),
        "mean_cos_sim": round(float(np.mean(sims)), 4),
        "learned_a_mean": round(float(np.mean(a_vals)), 4),
        "learned_b_mean": round(float(np.mean(b_vals)), 4),
        "trainable_params": n_params,
        "runtime_sec": round(time.perf_counter() - t0, 2),
    }

    for r in summary:
        print(f"    {r['model']:38s} | Acc: {r['accuracy']:5.2f}% | Macro-F1: {r['macro_f1']:5.2f}% | W-F1: {r['weighted_f1']:5.2f}% | p={r['mcnemar_p_vs_simgate']}")
    print(f"    Gate: mean_g={diag['mean_gate']} | cos={diag['mean_cos_sim']} | a={diag['learned_a_mean']} | b={diag['learned_b_mean']} | time={diag['runtime_sec']}s")

    return {
        "name": name,
        "file": filename,
        "total_rows": int(total_rows),
        "evaluated_rows": int(len(y)),
        "dropped_rare_classes": dropped_classes,
        "num_classes": num_classes,
        "class_names": valid_classes,
        "results": summary,
        "diagnostics": diag,
    }


def main():
    t_all = time.perf_counter()
    print("=" * 88)
    print("UNIFIED 6-DATASET BENCHMARK (SAME BACKBONE, SAME CV, SAME PARAMS, TRAIN-ONLY CONTEXT)")
    print(f"Backbone: {BACKBONE} | CV: {N_SPLITS}-fold StratifiedKFold | Epochs: {EPOCHS} | LR: {LR}")
    print("=" * 88)

    tok = AutoTokenizer.from_pretrained(BACKBONE, local_files_only=True)
    mdl = AutoModel.from_pretrained(BACKBONE, local_files_only=True)
    mdl.eval()

    specs = [
        ("nfr.csv (Full Multi-Class)", "nfr.csv", "RequirementText", "class"),
        ("Promise_Exp.csv (Full Multi-Class)", "Promise_Exp.csv", "Requirement", "Type"),
        ("FNFC.csv (Full Multi-Class)", "FNFC.csv", "text", "class"),
        ("DOSSPRE (Full 11-Class)", "DOSSPRE_multi_class.csv", "Requirement", "Class"),
        ("NICE.csv (Full Binary Quality)", "NICE.csv", "RequirementText", "IsQuality"),
        ("Pure_Annotate (Full Binary NFR)", "Pure_Annotate_Dataset (2).csv", "sentence", "NFR_boolean"),
    ]

    reports = []
    for name, fn, tcol, lcol in specs:
        df = load_csv_safe(os.path.join(DATA_DIR, fn))
        df = df.dropna(subset=[tcol, lcol]).reset_index(drop=True)
        reports.append(evaluate_dataset(name, fn, df[tcol].astype(str).tolist(), df[lcol].tolist(), tok, mdl))

    out = {
        "protocol": {
            "backbone": BACKBONE,
            "cv": f"{N_SPLITS}-fold StratifiedKFold (random_state={SEED})",
            "context_retrieval": "Train-only nearest-neighbor (zero leakage)",
            "simgate_params": {"init_a": 2.0, "init_b": -2.0, "epochs": EPOCHS, "lr": LR, "wd": WD},
            "svm_params": {"ngram_range": [1, 2], "max_features": 4000, "class_weight": "balanced"},
            "logreg_params": {"C": 2.0, "class_weight": "balanced", "max_iter": 1000},
        },
        "total_rows_all_6": sum(r["total_rows"] for r in reports),
        "total_evaluated_all_6": sum(r["evaluated_rows"] for r in reports),
        "total_runtime_sec": round(time.perf_counter() - t_all, 2),
        "datasets": reports,
    }

    os.makedirs("results", exist_ok=True)
    out_path = "results/unified_all_6_datasets_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("\n" + "=" * 88)
    print(f"DONE! Total rows: {out['total_rows_all_6']:,} | Evaluated: {out['total_evaluated_all_6']:,} | Runtime: {out['total_runtime_sec']}s")
    print(f"Saved: {out_path}")
    print("=" * 88)


if __name__ == "__main__":
    main()
