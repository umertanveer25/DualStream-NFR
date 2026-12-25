# -*- coding: utf-8 -*-
"""
Complete 6-Dataset Offline CPU Benchmark for SimGate-NFR (Zero GPU, Zero LLM)
Reads EVERY dataset directly from B:\Dataset (Total = 22,032 rows):
  1. nfr.csv                      (625 rows; 208 in PE/SE/A/US; 15 projects)
  2. Promise_Exp.csv              (969 rows; 308 in PE/SE/A/US; 444 FR pool)
  3. FNFC.csv                     (7,060 rows; 540 in PE/SE/A/US; 6,030 FR pool)
  4. DOSSPRE_multi_class.csv      (1,316 rows; 11 security classes; Project ID)
  5. NICE.csv                     (622 rows; binary IsQuality + 15 projects)
  6. Pure_Annotate_Dataset (2).csv (11,440 rows; binary NFR_boolean)

Every task compares:
  - Linear SVM (TF-IDF, Isolated)
  - Linear SVM (TF-IDF, Naive Context + Req)
  - Encoder Isolated (LogReg)       [MPNet for <=1,500 rows; MiniLM for >1,500 rows]
  - Encoder Naive Concat (LogReg)
  - SimGate-NFR (Closed-by-Default 2-param similarity gate + class-balanced linear head)
Reports exact instance counts, Accuracy, Macro-F1, Weighted-F1, McNemar p-value,
gate diagnostics (mean_gate, mean_cos_sim, learned a, b), and CPU latency.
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
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from statsmodels.stats.contingency_tables import mcnemar

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

DATA_DIR = r"B:\Dataset"
TARGET_4 = ["PE", "SE", "A", "US"]
TARGET_4_MAP = {c: i for i, c in enumerate(TARGET_4)}


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_csv_safe(path):
    for enc in ("utf-8", "latin1", "cp1252"):
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            continue
    raise RuntimeError(f"Failed to read {path}")


def extract_pooled(model_name, texts, max_len=96, batch_size=64):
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
    print(f"    Embedded N={len(texts)} with {model_name} in {time.perf_counter() - t0:.1f}s", flush=True)
    return torch.cat(embs, dim=0)


class SimGateNFR(nn.Module):
    def __init__(self, dim, num_classes, init_a=2.0, init_b=-2.0):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(float(init_a)))
        self.b = nn.Parameter(torch.tensor(float(init_b)))
        self.classifier = nn.Linear(dim, num_classes)

    def forward(self, h_pri, h_ctx):
        sim = (h_pri * h_ctx).sum(dim=-1, keepdim=True)
        gate = torch.sigmoid(self.a * sim + self.b)
        z = F.normalize(h_pri + gate * h_ctx, dim=-1)
        return self.classifier(z), gate.squeeze(-1), sim.squeeze(-1)


def fit_simgate(h_pri_tr, h_ctx_tr, y_tr_np, h_pri_te, h_ctx_te, num_classes, epochs=110, lr=0.05, wd=0.05, seed=42):
    set_seed(seed)
    mdl = SimGateNFR(dim=h_pri_tr.shape[1], num_classes=num_classes, init_a=2.0, init_b=-2.0)
    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=wd)
    y_t = torch.tensor(y_tr_np, dtype=torch.long)
    counts = np.bincount(y_tr_np, minlength=num_classes)
    w = len(y_tr_np) / (num_classes * np.maximum(counts, 1))
    w_t = torch.tensor(w, dtype=torch.float32)

    for _ in range(epochs):
        mdl.train()
        opt.zero_grad()
        logits, _, _ = mdl(h_pri_tr, h_ctx_tr)
        loss = F.cross_entropy(logits, y_t, weight=w_t)
        loss.backward()
        opt.step()

    mdl.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        logits, gate, sim = mdl(h_pri_te, h_ctx_te)
        preds = torch.argmax(logits, dim=-1).numpy()
    ms = (time.perf_counter() - t0) * 1000.0 / max(len(h_pri_te), 1)
    n_params = sum(p.numel() for p in mdl.parameters() if p.requires_grad)
    return preds, gate.numpy(), sim.numpy(), float(mdl.a.item()), float(mdl.b.item()), ms, n_params


def mcnemar_p(y_true, pred_a, pred_b):
    a = np.array(pred_a) == np.array(y_true)
    b = np.array(pred_b) == np.array(y_true)
    tbl = [[int((a & b).sum()), int((a & ~b).sum())], [int((~a & b).sum()), int((~a & ~b).sum())]]
    return round(float(mcnemar(tbl, exact=False, correction=True).pvalue), 4)


def run_cv_suite(dataset_name, task_name, texts, ctx_texts, h_pri, h_ctx, y, num_classes, class_names, splits, total_rows, class_counts, enc_label, cv_label, epochs=110):
    oof = {k: np.zeros(len(y), dtype=int) for k in ["svm_iso", "svm_cat", "enc_iso", "enc_cat", "simgate"]}
    gates, sims, a_vals, b_vals, lats = [], [], [], [], []
    n_params = 0

    h_cat = F.normalize(torch.cat([h_pri, h_ctx], dim=-1), dim=-1).numpy()
    h_pri_np = h_pri.numpy()

    for fold, (tr, te) in enumerate(splits):
        # TF-IDF SVM Isolated
        v1 = TfidfVectorizer(ngram_range=(1, 2), max_features=4000)
        s1 = LinearSVC(class_weight="balanced", random_state=42).fit(
            v1.fit_transform([texts[i] for i in tr]), y[tr]
        )
        oof["svm_iso"][te] = s1.predict(v1.transform([texts[i] for i in te]))

        # TF-IDF SVM Naive Concat
        v2 = TfidfVectorizer(ngram_range=(1, 2), max_features=4000)
        s2 = LinearSVC(class_weight="balanced", random_state=42).fit(
            v2.fit_transform([ctx_texts[i] + " " + texts[i] for i in tr]), y[tr]
        )
        oof["svm_cat"][te] = s2.predict(v2.transform([ctx_texts[i] + " " + texts[i] for i in te]))

        # Encoder Isolated (LogReg)
        m1 = LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000, random_state=42)
        m1.fit(h_pri_np[tr], y[tr])
        oof["enc_iso"][te] = m1.predict(h_pri_np[te])

        # Encoder Naive Concat (LogReg)
        m2 = LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000, random_state=42)
        m2.fit(h_cat[tr], y[tr])
        oof["enc_cat"][te] = m2.predict(h_cat[te])

        # SimGate-NFR
        p_sg, g_te, s_te, av, bv, ms, n_params = fit_simgate(
            h_pri[tr], h_ctx[tr], y[tr], h_pri[te], h_ctx[te],
            num_classes=num_classes, epochs=epochs, seed=42 + fold,
        )
        oof["simgate"][te] = p_sg
        gates.extend(g_te.tolist())
        sims.extend(s_te.tolist())
        a_vals.append(av)
        b_vals.append(bv)
        lats.append(ms)

    summary = []
    for k, mlabel in [
        ("svm_iso", "Linear SVM (TF-IDF, Isolated)"),
        ("svm_cat", "Linear SVM (TF-IDF, Naive Ctx+Req)"),
        ("enc_iso", f"{enc_label} (Isolated, LogReg)"),
        ("enc_cat", f"{enc_label} (Naive Ctx+Req, LogReg)"),
        ("simgate", f"SimGate-NFR ({n_params} params)"),
    ]:
        acc = accuracy_score(y, oof[k])
        _, _, f1m, _ = precision_recall_fscore_support(y, oof[k], average="macro", zero_division=0)
        _, _, f1w, _ = precision_recall_fscore_support(y, oof[k], average="weighted", zero_division=0)
        _, _, cf1, _ = precision_recall_fscore_support(y, oof[k], labels=list(range(num_classes)), average=None, zero_division=0)
        row = {
            "model": mlabel,
            "accuracy": round(acc * 100, 2),
            "macro_f1": round(f1m * 100, 2),
            "weighted_f1": round(f1w * 100, 2),
            "per_class_f1": {class_names[i]: round(float(cf1[i]) * 100, 2) for i in range(num_classes)},
            "mcnemar_p_vs_simgate": None if k == "simgate" else mcnemar_p(y, oof["simgate"], oof[k]),
        }
        summary.append(row)

    diag = {
        "mean_gate": round(float(np.mean(gates)), 4),
        "mean_cos_sim": round(float(np.mean(sims)), 4),
        "learned_a_mean": round(float(np.mean(a_vals)), 4),
        "learned_b_mean": round(float(np.mean(b_vals)), 4),
        "trainable_params": n_params,
        "mean_latency_ms": round(float(np.mean(lats)), 4),
    }

    print(f"\n  >>> {dataset_name} | {task_name} | total_rows={total_rows}, used={len(y)}, cv={cv_label}")
    for r in summary:
        print(
            f"      {r['model']:38s} | Acc: {r['accuracy']:5.2f}% | Macro-F1: {r['macro_f1']:5.2f}% | "
            f"W-F1: {r['weighted_f1']:5.2f}% | p={r['mcnemar_p_vs_simgate']}"
        )
    print(f"      Gate diag: mean_gate={diag['mean_gate']} | mean_cos_sim={diag['mean_cos_sim']} | a={diag['learned_a_mean']} | b={diag['learned_b_mean']}")

    return {
        "dataset": dataset_name,
        "task": task_name,
        "total_rows_in_file": int(total_rows),
        "evaluated_rows": int(len(y)),
        "class_counts": class_counts,
        "cv_protocol": cv_label,
        "backbone": enc_label,
        "results": summary,
        "diagnostics": diag,
    }


def retrieve_nearest_pool(h_pri, h_pool, pool_texts, same_pool=False):
    nn_idx = np.zeros(h_pri.shape[0], dtype=int)
    chunk = 512
    for i in range(0, h_pri.shape[0], chunk):
        s = torch.matmul(h_pri[i:i + chunk], h_pool.T)
        if same_pool:
            for j in range(s.shape[0]):
                s[j, i + j] = -1e9
        nn_idx[i:i + chunk] = torch.argmax(s, dim=1).numpy()
    return h_pool[nn_idx], [pool_texts[i] for i in nn_idx]


def main():
    t0 = time.perf_counter()
    print("=" * 84)
    print(r"COMPLETE 6-DATASET OFFLINE CPU BENCHMARK FROM B:\Dataset (TOTAL = 22,032 ROWS)")
    print("=" * 84)

    all_reports = []
    mpnet_id = "sentence-transformers/all-mpnet-base-v2"
    minilm_id = "sentence-transformers/all-MiniLM-L6-v2"

    # 1. nfr.csv (Canonical PROMISE, 625 rows; 208 in PE/SE/A/US; 15 projects)
    print("\n[1/6] Loading B:\\Dataset\\nfr.csv ...", flush=True)
    df1 = load_csv_safe(os.path.join(DATA_DIR, "nfr.csv"))
    fr1 = df1[df1["class"] == "F"]["RequirementText"].astype(str).tolist()
    sub1 = df1[df1["class"].isin(TARGET_4)].reset_index(drop=True)
    t1 = sub1["RequirementText"].astype(str).tolist()
    y1 = sub1["class"].map(TARGET_4_MAP).values
    g1 = sub1["ProjectID"].values
    h1_nfr = extract_pooled(mpnet_id, t1, max_len=96)
    h1_fr = extract_pooled(mpnet_id, fr1, max_len=96)
    h1_ctx, c1_txt = retrieve_nearest_pool(h1_nfr, h1_fr, fr1, same_pool=False)
    splits1 = list(GroupKFold(n_splits=5).split(t1, y1, groups=g1))
    all_reports.append(run_cv_suite(
        "nfr.csv (Canonical PROMISE)", "4-class NFR (PE/SE/A/US)",
        t1, c1_txt, h1_nfr, h1_ctx, y1, 4, TARGET_4, splits1,
        len(df1), {k: int(v) for k, v in df1["class"].value_counts().items()},
        "MPNet", "5-fold GroupKFold (ProjectID)",
    ))

    # 2. Promise_Exp.csv (969 rows; 308 in PE/SE/A/US; 444 FR pool)
    print("\n[2/6] Loading B:\\Dataset\\Promise_Exp.csv ...", flush=True)
    df2 = load_csv_safe(os.path.join(DATA_DIR, "Promise_Exp.csv"))
    fr2 = df2[df2["Type"] == "F"]["Requirement"].astype(str).tolist()
    sub2 = df2[df2["Type"].isin(TARGET_4)].reset_index(drop=True)
    t2 = sub2["Requirement"].astype(str).tolist()
    y2 = sub2["Type"].map(TARGET_4_MAP).values
    h2_nfr = extract_pooled(mpnet_id, t2, max_len=96)
    h2_fr = extract_pooled(mpnet_id, fr2, max_len=96)
    h2_ctx, c2_txt = retrieve_nearest_pool(h2_nfr, h2_fr, fr2, same_pool=False)
    splits2 = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(t2, y2))
    all_reports.append(run_cv_suite(
        "Promise_Exp.csv (PROMISE-Extended)", "4-class NFR (PE/SE/A/US)",
        t2, c2_txt, h2_nfr, h2_ctx, y2, 4, TARGET_4, splits2,
        len(df2), {k: int(v) for k, v in df2["Type"].value_counts().items()},
        "MPNet", "5-fold StratifiedKFold",
    ))

    # 3. FNFC.csv (7,060 rows; 540 in PE/SE/A/US; 6,030 FR pool)
    print("\n[3/6] Loading B:\\Dataset\\FNFC.csv ...", flush=True)
    df3 = load_csv_safe(os.path.join(DATA_DIR, "FNFC.csv"))
    fr3 = df3[df3["class"] == "F"]["text"].dropna().astype(str).tolist()
    sub3 = df3[df3["class"].isin(TARGET_4)].dropna(subset=["text"]).reset_index(drop=True)
    t3 = sub3["text"].astype(str).tolist()
    y3 = sub3["class"].map(TARGET_4_MAP).values
    h3_nfr = extract_pooled(minilm_id, t3, max_len=96, batch_size=128)
    h3_fr = extract_pooled(minilm_id, fr3, max_len=96, batch_size=128)
    h3_ctx, c3_txt = retrieve_nearest_pool(h3_nfr, h3_fr, fr3, same_pool=False)
    splits3 = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(t3, y3))
    all_reports.append(run_cv_suite(
        "FNFC.csv (Industrial FNFC)", "4-class NFR (PE/SE/A/US)",
        t3, c3_txt, h3_nfr, h3_ctx, y3, 4, TARGET_4, splits3,
        len(df3), {k: int(v) for k, v in df3["class"].value_counts().items()},
        "MiniLM-L6-v2", "5-fold StratifiedKFold",
    ))

    # 4. DOSSPRE_multi_class.csv (1,316 rows; 11 classes; Project ID)
    print("\n[4/6] Loading B:\\Dataset\\DOSSPRE_multi_class.csv ...", flush=True)
    df4 = load_csv_safe(os.path.join(DATA_DIR, "DOSSPRE_multi_class.csv"))
    df4 = df4.dropna(subset=["Requirement", "Class"]).reset_index(drop=True)
    cls4 = sorted(df4["Class"].astype(str).unique().tolist())
    cls4_map = {c: i for i, c in enumerate(cls4)}
    t4 = df4["Requirement"].astype(str).tolist()
    y4 = df4["Class"].astype(str).map(cls4_map).values
    h4 = extract_pooled(mpnet_id, t4, max_len=96, batch_size=64)
    h4_ctx, c4_txt = retrieve_nearest_pool(h4, h4, t4, same_pool=True)
    splits4 = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(t4, y4))
    all_reports.append(run_cv_suite(
        "DOSSPRE_multi_class.csv", "11-class Security Requirements",
        t4, c4_txt, h4, h4_ctx, y4, len(cls4), cls4, splits4,
        len(df4), {k: int(v) for k, v in df4["Class"].value_counts().items()},
        "MPNet", "5-fold StratifiedKFold", epochs=90,
    ))

    # 5. NICE.csv (622 rows; binary IsQuality; 15 projects)
    print("\n[5/6] Loading B:\\Dataset\\NICE.csv ...", flush=True)
    df5 = load_csv_safe(os.path.join(DATA_DIR, "NICE.csv"))
    df5 = df5.dropna(subset=["RequirementText", "IsQuality"]).reset_index(drop=True)
    t5 = df5["RequirementText"].astype(str).tolist()
    y5 = df5["IsQuality"].astype(int).values
    g5 = df5["ProjectID"].values
    h5 = extract_pooled(mpnet_id, t5, max_len=96, batch_size=64)
    h5_ctx, c5_txt = retrieve_nearest_pool(h5, h5, t5, same_pool=True)
    splits5 = list(GroupKFold(n_splits=5).split(t5, y5, groups=g5))
    all_reports.append(run_cv_suite(
        "NICE.csv", "Binary Quality vs Non-Quality (IsQuality)",
        t5, c5_txt, h5, h5_ctx, y5, 2, ["Non-Quality", "Quality"], splits5,
        len(df5), {str(k): int(v) for k, v in df5["IsQuality"].value_counts().items()},
        "MPNet", "5-fold GroupKFold (ProjectID)",
    ))

    # 6. Pure_Annotate_Dataset (2).csv (11,440 rows; binary NFR_boolean)
    print("\n[6/6] Loading B:\\Dataset\\Pure_Annotate_Dataset (2).csv ...", flush=True)
    df6 = load_csv_safe(os.path.join(DATA_DIR, "Pure_Annotate_Dataset (2).csv"))
    df6 = df6.dropna(subset=["sentence", "NFR_boolean"]).reset_index(drop=True)
    t6 = df6["sentence"].astype(str).tolist()
    y6 = df6["NFR_boolean"].astype(int).values
    h6 = extract_pooled(minilm_id, t6, max_len=64, batch_size=128)
    h6_ctx, c6_txt = retrieve_nearest_pool(h6, h6, t6, same_pool=True)
    splits6 = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(t6, y6))
    all_reports.append(run_cv_suite(
        "Pure_Annotate_Dataset (2).csv", "Binary NFR Detection (NFR_boolean)",
        t6, c6_txt, h6, h6_ctx, y6, 2, ["FR/Non-NFR", "NFR"], splits6,
        len(df6), {str(k): int(v) for k, v in df6["NFR_boolean"].value_counts().items()},
        "MiniLM-L6-v2", "5-fold StratifiedKFold", epochs=70,
    ))

    total_rows_all = sum(r["total_rows_in_file"] for r in all_reports)
    out = {
        "source_directory": DATA_DIR,
        "num_datasets": len(all_reports),
        "total_rows_across_all_6_files": total_rows_all,
        "total_runtime_sec": round(time.perf_counter() - t0, 2),
        "datasets": all_reports,
    }
    os.makedirs("results", exist_ok=True)
    out_path = "results/all_6_datasets_simgate_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("\n" + "=" * 84)
    print(f"COMPLETE! All 6 datasets ({total_rows_all:,} total rows) finished in {out['total_runtime_sec']}s")
    print(f"Saved: {out_path}")
    print("=" * 84)


if __name__ == "__main__":
    main()
