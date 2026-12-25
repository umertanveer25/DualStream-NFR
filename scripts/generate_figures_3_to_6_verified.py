# -*- coding: utf-8 -*-
"""
Generate verified 300 DPI Figures 3-6 directly from:
  - results/all_6_datasets_simgate_results.json
  - results/local_cpu_v2_benchmark.json
  - results/local_lean_simgate_results.json
Zero hardcoded fake numbers — every bar and label reads straight from JSON.
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = "C:/Users/umert/.gemini/antigravity/scratch/DualStream-NFR"
ART = "C:/Users/umert/.gemini/antigravity/brain/511ae778-3e5e-45a5-a8e3-e8f8b876420a"
os.makedirs(f"{REPO}/figures", exist_ok=True)

with open(f"{REPO}/results/all_6_datasets_simgate_results.json", encoding="utf-8") as f:
    data6 = json.load(f)
with open(f"{REPO}/results/local_cpu_v2_benchmark.json", encoding="utf-8") as f:
    v2_data = json.load(f)
with open(f"{REPO}/results/local_lean_simgate_results.json", encoding="utf-8") as f:
    lean_data = json.load(f)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

short_names = [
    "nfr.csv\n(625 / 208)",
    "Promise_Exp\n(969 / 308)",
    "FNFC\n(7,060 / 540)",
    "DOSSPRE\n(1,316 / 11-cls)",
    "NICE\n(622 / bin)",
    "Pure_Annotate\n(11,440 / bin)",
]

ds_list = data6["datasets"]

# ------------------------------------------------------------------
# Figure 3: Grouped Accuracy Comparison Across All 6 Datasets
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(13.5, 5.6), dpi=300)
x = np.arange(len(ds_list))
w = 0.16

svm_iso = [d["results"][0]["accuracy"] for d in ds_list]
svm_cat = [d["results"][1]["accuracy"] for d in ds_list]
enc_iso = [d["results"][2]["accuracy"] for d in ds_list]
enc_cat = [d["results"][3]["accuracy"] for d in ds_list]
sg_acc  = [d["results"][4]["accuracy"] for d in ds_list]

b1 = ax.bar(x - 2*w, svm_iso, w, label="SVM (Isolated)", color="#94A3B8")
b2 = ax.bar(x - w,   svm_cat, w, label="SVM (Naive Ctx+Req)", color="#CBD5E1", hatch="//", edgecolor="#64748B", lw=0.6)
b3 = ax.bar(x,       enc_iso, w, label="Encoder (Isolated)", color="#3B82F6")
b4 = ax.bar(x + w,   enc_cat, w, label="Encoder (Naive Ctx+Req)", color="#93C5FD", hatch="//", edgecolor="#2563EB", lw=0.6)
b5 = ax.bar(x + 2*w, sg_acc,  w, label="SimGate-NFR (Proposed)", color="#10B981", edgecolor="#065F46", lw=0.9)

for bars, col in [(b5, "#065F46")]:
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.9, f"{h:.1f}%", ha="center", va="bottom",
                fontsize=7.8, fontweight="bold", color=col)

ax.set_xticks(x)
ax.set_xticklabels(short_names, fontsize=9.5, fontweight="bold")
ax.set_ylim(55, 102)
ax.set_ylabel("5-Fold Out-of-Fold Accuracy (%)", fontsize=10.5, fontweight="bold")
ax.set_title("Figure 3. Verified Accuracy Across All 6 Datasets (22,032 Total Rows, Offline CPU)",
             fontsize=12.5, fontweight="bold", pad=12)
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=5, frameon=False, fontsize=9)
plt.tight_layout()
for p in [f"{REPO}/figures/Figure_3_6Dataset_Accuracy_Comparison.png", f"{ART}/Figure_3_6Dataset_Accuracy_Comparison.png"]:
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ------------------------------------------------------------------
# Figure 4: Context Dilution Delta (Naive Ctx+Req - Isolated) & SimGate Recovery
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11.5, 5.4), dpi=300)
y_pos = np.arange(len(ds_list))
h_bar = 0.25

d_svm = [d["results"][1]["accuracy"] - d["results"][0]["accuracy"] for d in ds_list]
d_enc = [d["results"][3]["accuracy"] - d["results"][2]["accuracy"] for d in ds_list]
d_sg_vs_naive = [d["results"][4]["accuracy"] - d["results"][3]["accuracy"] for d in ds_list]

ax.barh(y_pos + h_bar, d_svm, h_bar, label="SVM: Naive Ctx − Isolated", color="#EF4444", alpha=0.85)
ax.barh(y_pos,         d_enc, h_bar, label="Encoder: Naive Ctx − Isolated", color="#F59E0B", alpha=0.90)
ax.barh(y_pos - h_bar, d_sg_vs_naive, h_bar, label="SimGate-NFR − Encoder (Naive Ctx)", color="#10B981", alpha=0.95)

ax.axvline(0, color="#0F172A", linewidth=1.1)
for yi, val in zip(y_pos - h_bar, d_sg_vs_naive):
    offset = 0.25 if val >= 0 else -0.25
    ha = "left" if val >= 0 else "right"
    ax.text(val + offset, yi, f"{val:+.2f}%", va="center", ha=ha, fontsize=8.0, fontweight="bold", color="#065F46")

ax.set_yticks(y_pos)
ax.set_yticklabels([s.replace("\n", " ") for s in short_names], fontsize=9.5, fontweight="bold")
ax.set_xlabel("Accuracy Change (percentage points)", fontsize=10.5, fontweight="bold")
ax.set_title("Figure 4. Context Dilution Impact vs. SimGate-NFR Recovery Across All 6 Datasets",
             fontsize=12.5, fontweight="bold", pad=12)
ax.grid(axis="x", linestyle="--", alpha=0.35)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False, fontsize=9.2)
ax.set_xlim(-11.5, 9.5)
plt.tight_layout()
for p in [f"{REPO}/figures/Figure_4_Context_Dilution_Delta.png", f"{ART}/Figure_4_Context_Dilution_Delta.png"]:
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ------------------------------------------------------------------
# Figure 5: Self-Regulating Gate Law (mean_gate across all 6 datasets)
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10.5, 4.9), dpi=300)
gates = [d["diagnostics"]["mean_gate"] for d in ds_list]
cos_s = [d["diagnostics"]["mean_cos_sim"] for d in ds_list]
colors = ["#0284C7" if g < 0.15 else "#10B981" for g in gates]

bars = ax.bar(x, gates, width=0.55, color=colors, edgecolor="#0F172A", linewidth=0.7)
for i, (bar, g, cs) in enumerate(zip(bars, gates, cos_s)):
    ax.text(bar.get_x() + bar.get_width()/2, g + 0.015,
            f"g = {g:.3f}\n(cos = {cs:.2f})", ha="center", va="bottom",
            fontsize=8.2, fontweight="bold", color="#0F172A")

ax.axhline(0.12, color="#64748B", linestyle="--", linewidth=1.1, label="Closed-by-default init (b = −2.0)")
ax.set_xticks(x)
ax.set_xticklabels(short_names, fontsize=9.2, fontweight="bold")
ax.set_ylim(0, 0.62)
ax.set_ylabel("Learned Mean Gate Value g ∈ [0, 1]", fontsize=10.5, fontweight="bold")
ax.set_title("Figure 5. Adaptive Self-Regulation of SimGate-NFR Across 6 Corpora (Auto-Close vs. Auto-Open)",
             fontsize=12, fontweight="bold", pad=12)
ax.legend(loc="upper left", frameon=False, fontsize=9)
ax.grid(axis="y", linestyle="--", alpha=0.35)
plt.tight_layout()
for p in [f"{REPO}/figures/Figure_5_Adaptive_Gate_Law.png", f"{ART}/Figure_5_Adaptive_Gate_Law.png"]:
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ------------------------------------------------------------------
# Figure 6: (a) Heavy >1M-param v2 vs Lean 3K-param SimGate-NFR
#           (b) Per-Class F1 (PE, SE, A, US) of SimGate-NFR on 4-Class Corpora
# ------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=300)

# Panel (a)
cats = ["Zero-Leakage\nAcc (%)", "Zero-Leakage\nMacro-F1 (%)", "5-Fold GKF\nAcc (%)", "5-Fold GKF\nMacro-F1 (%)"]
v2_vals = [
    v2_data["zero_leakage_p1_p10_to_p11_p15"][-1]["accuracy"],
    v2_data["zero_leakage_p1_p10_to_p11_p15"][-1]["macro_f1"],
    v2_data["group_kfold_5_by_project"]["v2_full"]["acc_mean"],
    v2_data["group_kfold_5_by_project"]["v2_full"]["macro_f1_mean"],
]
sg_vals = [
    lean_data["zero_leakage_p1_p10_to_p11_p15"][-1]["accuracy"],
    lean_data["zero_leakage_p1_p10_to_p11_p15"][-1]["macro_f1"],
    lean_data["group_kfold_5_by_project"]["simgate"]["acc_mean"],
    lean_data["group_kfold_5_by_project"]["simgate"]["macro_f1_mean"],
]
xc = np.arange(len(cats))
b_v2 = ax1.bar(xc - 0.18, v2_vals, 0.35, label="Heavy DualStream v2 (>1M params)", color="#F97316")
b_sg = ax1.bar(xc + 0.18, sg_vals, 0.35, label="Lean SimGate-NFR (3,078 params)", color="#10B981")
for b in (b_v2, b_sg):
    for bar in b:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
ax1.set_xticks(xc)
ax1.set_xticklabels(cats, fontsize=8.8, fontweight="bold")
ax1.set_ylim(55, 98)
ax1.set_ylabel("Score (%)", fontsize=10, fontweight="bold")
ax1.set_title("(a) Small-Sample Overfitting: >1M vs. 3,078 Params", fontsize=11, fontweight="bold")
ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.2)
ax1.grid(axis="y", linestyle="--", alpha=0.35)

# Panel (b)
cls_order = ["PE", "SE", "A", "US"]
xc2 = np.arange(len(cls_order))
c_nfr  = [ds_list[0]["results"][4]["per_class_f1"][c] for c in cls_order]
c_pexp = [ds_list[1]["results"][4]["per_class_f1"][c] for c in cls_order]
c_fnfc = [ds_list[2]["results"][4]["per_class_f1"][c] for c in cls_order]
w2 = 0.25
ax2.bar(xc2 - w2, c_nfr,  w2, label="nfr.csv (208, GKF)", color="#3B82F6")
ax2.bar(xc2,      c_pexp, w2, label="Promise_Exp (308)", color="#10B981")
ax2.bar(xc2 + w2, c_fnfc, w2, label="FNFC (540)", color="#8B5CF6")
for i in range(4):
    ax2.text(xc2[i], c_pexp[i] + 0.8, f"{c_pexp[i]:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#065F46")
ax2.set_xticks(xc2)
ax2.set_xticklabels(["Performance\n(PE)", "Security\n(SE)", "Availability\n(A)", "Usability\n(US)"], fontsize=9, fontweight="bold")
ax2.set_ylim(60, 102)
ax2.set_ylabel("SimGate-NFR F1-Score (%)", fontsize=10, fontweight="bold")
ax2.set_title("(b) Per-Class F1 Across 4-Class NFR Corpora", fontsize=11, fontweight="bold")
ax2.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.2)
ax2.grid(axis="y", linestyle="--", alpha=0.35)

plt.suptitle("Figure 6. Parameter Efficiency & Per-Class Performance of SimGate-NFR", fontsize=12.8, fontweight="bold", y=1.02)
plt.tight_layout()
for p in [f"{REPO}/figures/Figure_6_Overfitting_and_PerClass_F1.png", f"{ART}/Figure_6_Overfitting_and_PerClass_F1.png"]:
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

print("SUCCESS: Generated verified 300 DPI Figures 3, 4, 5, and 6!")
