# -*- coding: utf-8 -*-
"""Regenerate unified, 100% consistent 300 DPI Figures 3-5 from results/unified_all_6_datasets_results.json."""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = "C:/Users/umert/.gemini/antigravity/scratch/DualStream-NFR"
ART = "C:/Users/umert/.gemini/antigravity/brain/511ae778-3e5e-45a5-a8e3-e8f8b876420a"
os.makedirs(f"{REPO}/figures", exist_ok=True)

with open(f"{REPO}/results/unified_all_6_datasets_results.json", encoding="utf-8") as f:
    u = json.load(f)

ds_list = u["datasets"]
labels = [
    f"{d['file'].replace('_multi_class.csv','').replace('_Dataset (2).csv','').replace('.csv','')}\n({d['evaluated_rows']:,} / {d['num_classes']}-cls)"
    for d in ds_list
]
x = np.arange(len(ds_list))
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

# Figure 3: Unified 6-Dataset Accuracy
fig, ax = plt.subplots(figsize=(13.5, 5.6), dpi=300)
w = 0.16
svm_iso = [d["results"][0]["accuracy"] for d in ds_list]
svm_cat = [d["results"][1]["accuracy"] for d in ds_list]
enc_iso = [d["results"][2]["accuracy"] for d in ds_list]
enc_cat = [d["results"][3]["accuracy"] for d in ds_list]
sg_acc  = [d["results"][4]["accuracy"] for d in ds_list]

ax.bar(x - 2*w, svm_iso, w, label="SVM (Isolated)", color="#94A3B8")
ax.bar(x - w,   svm_cat, w, label="SVM (Naive Ctx+Req)", color="#CBD5E1", hatch="//", edgecolor="#64748B", lw=0.6)
ax.bar(x,       enc_iso, w, label="MiniLM (Isolated)", color="#3B82F6")
ax.bar(x + w,   enc_cat, w, label="MiniLM (Naive Ctx+Req)", color="#93C5FD", hatch="//", edgecolor="#2563EB", lw=0.6)
b5 = ax.bar(x + 2*w, sg_acc, w, label="SimGate-NFR (Proposed)", color="#10B981", edgecolor="#065F46", lw=0.9)

for bar in b5:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom",
            fontsize=8.0, fontweight="bold", color="#065F46")

ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=9.2, fontweight="bold")
ax.set_ylim(55, 100)
ax.set_ylabel("5-Fold Out-of-Fold Accuracy (%)", fontsize=10.5, fontweight="bold")
ax.set_title("Figure 3. Unified 6-Dataset Benchmark (22,031 / 22,032 Rows, Same Backbone & CV)",
             fontsize=12.5, fontweight="bold", pad=12)
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=5, frameon=False, fontsize=9)
plt.tight_layout()
for p in [f"{REPO}/figures/Figure_3_6Dataset_Accuracy_Comparison.png", f"{ART}/Figure_3_6Dataset_Accuracy_Comparison.png"]:
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

# Figure 4: Gain of SimGate-NFR vs MiniLM (Isolated) and MiniLM (Naive Ctx+Req)
fig, ax = plt.subplots(figsize=(11.8, 5.2), dpi=300)
y_pos = np.arange(len(ds_list))
hb = 0.28
gain_iso = [d["results"][4]["accuracy"] - d["results"][2]["accuracy"] for d in ds_list]
gain_cat = [d["results"][4]["accuracy"] - d["results"][3]["accuracy"] for d in ds_list]

ax.barh(y_pos + hb/2, gain_iso, hb, label="SimGate-NFR − MiniLM (Isolated)  [6/6 wins]", color="#3B82F6", alpha=0.92)
ax.barh(y_pos - hb/2, gain_cat, hb, label="SimGate-NFR − MiniLM (Naive Ctx+Req)  [5/6 wins]", color="#10B981", alpha=0.95)
ax.axvline(0, color="#0F172A", linewidth=1.1)

for yi, v in zip(y_pos + hb/2, gain_iso):
    ax.text(v + 0.12, yi, f"{v:+.2f}%", va="center", ha="left", fontsize=8.0, fontweight="bold", color="#1D4ED8")
for yi, v in zip(y_pos - hb/2, gain_cat):
    off = 0.12 if v >= 0 else -0.12
    ax.text(v + off, yi, f"{v:+.2f}%", va="center", ha="left" if v >= 0 else "right", fontsize=8.0, fontweight="bold", color="#065F46")

ax.set_yticks(y_pos)
ax.set_yticklabels([s.replace("\n", " ") for s in labels], fontsize=9.2, fontweight="bold")
ax.set_xlabel("Accuracy Gain (percentage points)", fontsize=10.5, fontweight="bold")
ax.set_title("Figure 4. Consistent Accuracy Gains of SimGate-NFR Over Same-Backbone Baselines",
             fontsize=12.5, fontweight="bold", pad=12)
ax.set_xlim(-1.2, 8.6)
ax.grid(axis="x", linestyle="--", alpha=0.35)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False, fontsize=9.2)
plt.tight_layout()
for p in [f"{REPO}/figures/Figure_4_Context_Dilution_Delta.png", f"{ART}/Figure_4_Context_Dilution_Delta.png"]:
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

# Figure 5: Self-Regulating Gate Law (25x dynamic range: 0.019 to 0.496)
fig, ax = plt.subplots(figsize=(10.8, 4.9), dpi=300)
gates = [d["diagnostics"]["mean_gate"] for d in ds_list]
cos_s = [d["diagnostics"]["mean_cos_sim"] for d in ds_list]
cols = ["#0284C7" if g < 0.15 else "#10B981" for g in gates]
bars = ax.bar(x, gates, width=0.55, color=cols, edgecolor="#0F172A", linewidth=0.7)
for bar, g, cs in zip(bars, gates, cos_s):
    ax.text(bar.get_x() + bar.get_width()/2, g + 0.014, f"g = {g:.3f}\n(cos = {cs:.2f})",
            ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#0F172A")
ax.axhline(0.119, color="#64748B", linestyle="--", linewidth=1.1, label="Closed-by-default init (b = −2.0)")
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=9.0, fontweight="bold")
ax.set_ylim(0, 0.62)
ax.set_ylabel("Learned Mean Gate Value g ∈ [0, 1]", fontsize=10.5, fontweight="bold")
ax.set_title("Figure 5. Unified SimGate-NFR Self-Regulation Across 6 Corpora (25× Dynamic Range)",
             fontsize=12.0, fontweight="bold", pad=12)
ax.legend(loc="upper left", frameon=False, fontsize=9)
ax.grid(axis="y", linestyle="--", alpha=0.35)
plt.tight_layout()
for p in [f"{REPO}/figures/Figure_5_Adaptive_Gate_Law.png", f"{ART}/Figure_5_Adaptive_Gate_Law.png"]:
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

print("SUCCESS: Unified Figures 3, 4, and 5 regenerated!")
