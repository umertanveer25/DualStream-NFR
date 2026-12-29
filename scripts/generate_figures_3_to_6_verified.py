# -*- coding: utf-8 -*-
"""Regenerate verified 600 DPI Figures 3-6 (no in-image captions) plus a 2x3 combined panel figure."""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = r"C:\Users\umert\.gemini\antigravity\scratch\DualStream-NFR"
ART = r"C:\Users\umert\.gemini\antigravity\brain\511ae778-3e5e-45a5-a8e3-e8f8b876420a"
TEX_FIGS = r"C:\Users\umert\.gemini\antigravity\brain\511ae778-3e5e-45a5-a8e3-e8f8b876420a\scratch\dual_revised\Figures"

os.makedirs(os.path.join(REPO, "figures"), exist_ok=True)
os.makedirs(TEX_FIGS, exist_ok=True)

with open(os.path.join(REPO, "results", "unified_all_6_datasets_results.json"), encoding="utf-8") as f:
    u = json.load(f)
with open(os.path.join(REPO, "results", "all_6_datasets_simgate_results.json"), encoding="utf-8") as f:
    a6 = json.load(f)
with open(os.path.join(REPO, "results", "local_cpu_v2_benchmark.json"), encoding="utf-8") as f:
    v2 = json.load(f)
with open(os.path.join(REPO, "results", "local_lean_simgate_results.json"), encoding="utf-8") as f:
    lean = json.load(f)

ds_list = u["datasets"]

def short_label(fname):
    s = fname.replace("_multi_class.csv", "").replace("_Dataset (2).csv", "").replace(".csv", "")
    if s == "nfr":
        return "PROMISE-NFR"
    if s == "Promise_Exp":
        return "Promise_Exp"
    if s == "Pure_Annotate":
        return "Pure_Ann."
    return s

labels = [f"{short_label(d['file'])}\n({d['evaluated_rows']:,} / {d['num_classes']}-cls)" for d in ds_list]
labels_compact = [
    f"{'PROMISE' if short_label(d['file'])=='PROMISE-NFR' else ('P_Exp' if short_label(d['file'])=='Promise_Exp' else ('Pure' if short_label(d['file'])=='Pure_Ann.' else short_label(d['file'])))}\n({d['evaluated_rows']:,})"
    for d in ds_list
]
labels_flat = [f"{short_label(d['file'])} ({d['evaluated_rows']:,})" for d in ds_list]
x = np.arange(len(ds_list))

# Extract unified data
svm_iso_acc = [d["results"][0]["accuracy"] for d in ds_list]
svm_cat_acc = [d["results"][1]["accuracy"] for d in ds_list]
enc_iso_acc = [d["results"][2]["accuracy"] for d in ds_list]
enc_cat_acc = [d["results"][3]["accuracy"] for d in ds_list]
sg_acc      = [d["results"][4]["accuracy"] for d in ds_list]

svm_iso_f1  = [d["results"][0]["macro_f1"] for d in ds_list]
svm_cat_f1  = [d["results"][1]["macro_f1"] for d in ds_list]
enc_iso_f1  = [d["results"][2]["macro_f1"] for d in ds_list]
enc_cat_f1  = [d["results"][3]["macro_f1"] for d in ds_list]
sg_f1       = [d["results"][4]["macro_f1"] for d in ds_list]

gain_iso = [d["results"][4]["accuracy"] - d["results"][2]["accuracy"] for d in ds_list]
gain_cat = [d["results"][4]["accuracy"] - d["results"][3]["accuracy"] for d in ds_list]

gates = [d["diagnostics"]["mean_gate"] for d in ds_list]
cos_s = [d["diagnostics"]["mean_cos_sim"] for d in ds_list]

# Extract overfitting comparison (heavy >1M vs lean 3,078-param SimGate-NFR)
v2_zl = next(r for r in v2["zero_leakage_p1_p10_to_p11_p15"] if "DualStream" in r["model"])
sg_zl = next(r for r in lean["zero_leakage_p1_p10_to_p11_p15"] if "SimGate" in r["model"])
v2_gkf = v2["group_kfold_5_by_project"]["v2_full"]
sg_gkf = lean["group_kfold_5_by_project"]["simgate"]

heavy_vals = [v2_zl["accuracy"], v2_zl["macro_f1"], v2_gkf["acc_mean"], v2_gkf["macro_f1_mean"]]
lean_vals  = [sg_zl["accuracy"], sg_zl["macro_f1"], sg_gkf["acc_mean"], sg_gkf["macro_f1_mean"]]

# Extract per-class F1 for the 3 core 4-class corpora
classes = ["PE", "SE", "A", "US"]
class_labels = ["Performance\n(PE)", "Security\n(SE)", "Availability\n(A)", "Usability\n(US)"]
f1_promise = [a6["datasets"][0]["results"][4]["per_class_f1"][c] for c in classes]
f1_pexp    = [a6["datasets"][1]["results"][4]["per_class_f1"][c] for c in classes]
f1_fnfc    = [a6["datasets"][2]["results"][4]["per_class_f1"][c] for c in classes]

# Global styling
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["savefig.dpi"] = 600

def save_all(fig, filename):
    for d in (os.path.join(REPO, "figures"), ART, TEX_FIGS):
        fig.savefig(os.path.join(d, filename), dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)

# ------------------------------------------------------------------
# Drawing helpers (no figure captions inside image)
# ------------------------------------------------------------------
def draw_accuracy(ax, show_legend=True, compact=False):
    w = 0.16
    fs_val = 6.2 if compact else 7.8
    fs_tick = 7.4 if compact else 9.0
    ax.bar(x - 2*w, svm_iso_acc, w, label="SVM (Isolated)", color="#94A3B8")
    ax.bar(x - w,   svm_cat_acc, w, label="SVM (Naive Ctx+Req)", color="#CBD5E1", hatch="//", edgecolor="#64748B", lw=0.5)
    ax.bar(x,       enc_iso_acc, w, label="MiniLM (Isolated)", color="#3B82F6")
    ax.bar(x + w,   enc_cat_acc, w, label="MiniLM (Naive Ctx+Req)", color="#93C5FD", hatch="//", edgecolor="#2563EB", lw=0.5)
    b5 = ax.bar(x + 2*w, sg_acc, w, label="SimGate-NFR", color="#10B981", edgecolor="#065F46", lw=0.8)
    for bar in b5:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.7, f"{h:.1f}%", ha="center", va="bottom",
                fontsize=fs_val, fontweight="bold", color="#065F46")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_compact if compact else labels, fontsize=fs_tick, fontweight="bold")
    ax.set_ylim(55, 102)
    ax.set_ylabel("5-Fold OOF Accuracy (%)", fontsize=8.8 if compact else 10.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    if show_legend:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=5, frameon=False, fontsize=8.5)

def draw_macro_f1(ax, compact=False):
    w = 0.16
    fs_val = 6.2 if compact else 7.8
    fs_tick = 7.4 if compact else 9.0
    ax.bar(x - 2*w, svm_iso_f1, w, label="SVM (Isolated)", color="#94A3B8")
    ax.bar(x - w,   svm_cat_f1, w, label="SVM (Naive Ctx+Req)", color="#CBD5E1", hatch="//", edgecolor="#64748B", lw=0.5)
    ax.bar(x,       enc_iso_f1, w, label="MiniLM (Isolated)", color="#3B82F6")
    ax.bar(x + w,   enc_cat_f1, w, label="MiniLM (Naive Ctx+Req)", color="#93C5FD", hatch="//", edgecolor="#2563EB", lw=0.5)
    b5 = ax.bar(x + 2*w, sg_f1, w, label="SimGate-NFR", color="#10B981", edgecolor="#065F46", lw=0.8)
    for bar in b5:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.9, f"{h:.1f}%", ha="center", va="bottom",
                fontsize=fs_val, fontweight="bold", color="#065F46")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_compact if compact else labels, fontsize=fs_tick, fontweight="bold")
    ax.set_ylim(32, 102)
    ax.set_ylabel("5-Fold OOF Macro-F1 (%)", fontsize=8.8 if compact else 10.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

def draw_gain(ax, compact=False):
    y_pos = np.arange(len(ds_list))
    hb = 0.30
    fs_val = 6.6 if compact else 8.0
    fs_tick = 7.6 if compact else 9.2
    ax.barh(y_pos + hb/2, gain_iso, hb, label="SimGate-NFR − MiniLM (Iso.) [6/6]", color="#3B82F6", alpha=0.92)
    ax.barh(y_pos - hb/2, gain_cat, hb, label="SimGate-NFR − MiniLM (Naive) [5/6]", color="#10B981", alpha=0.95)
    ax.axvline(0, color="#0F172A", linewidth=1.0)
    for yi, v in zip(y_pos + hb/2, gain_iso):
        ax.text(v + 0.12, yi, f"{v:+.2f}%", va="center", ha="left", fontsize=fs_val, fontweight="bold", color="#1D4ED8")
    for yi, v in zip(y_pos - hb/2, gain_cat):
        off = 0.12 if v >= 0 else -0.12
        ax.text(v + off, yi, f"{v:+.2f}%", va="center", ha="left" if v >= 0 else "right",
                fontsize=fs_val, fontweight="bold", color="#065F46")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_flat, fontsize=fs_tick, fontweight="bold")
    ax.set_xlabel("Accuracy Gain (percentage points)", fontsize=8.8 if compact else 10.5, fontweight="bold")
    ax.set_xlim(-1.4, 8.9)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right" if compact else "upper center",
              bbox_to_anchor=(1.0, 1.0) if compact else (0.5, -0.16),
              ncol=1 if compact else 2, frameon=compact, fontsize=6.9 if compact else 9.0,
              facecolor="white", edgecolor="#E2E8F0")

def draw_gate(ax, compact=False):
    cols = ["#0284C7" if g < 0.15 else "#10B981" for g in gates]
    bars = ax.bar(x, gates, width=0.55, color=cols, edgecolor="#0F172A", linewidth=0.7)
    fs_val = 6.5 if compact else 8.2
    fs_tick = 7.4 if compact else 9.0
    for bar, g, cs in zip(bars, gates, cos_s):
        ax.text(bar.get_x() + bar.get_width()/2, g + 0.014, f"{g:.3f}\n({cs:.2f})",
                ha="center", va="bottom", fontsize=fs_val, fontweight="bold", color="#0F172A")
    ax.axhline(0.119, color="#64748B", linestyle="--", linewidth=1.0, label="Init b = −2.0 (0.119)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_compact if compact else labels, fontsize=fs_tick, fontweight="bold")
    ax.set_ylim(0, 0.62)
    ax.set_ylabel("Mean Gate Value g ∈ [0, 1]", fontsize=8.8 if compact else 10.5, fontweight="bold")
    ax.legend(loc="upper left", frameon=False, fontsize=7.4 if compact else 9.0)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

def draw_overfit(ax, compact=False):
    ox = np.arange(4)
    w = 0.34
    o_labels = ["Zero-Leak\nAcc (%)", "Zero-Leak\nMacro-F1", "5-Fold GKF\nAcc (%)", "5-Fold GKF\nMacro-F1"]
    b1 = ax.bar(ox - w/2, heavy_vals, w, label="Over-Param. Head (>1M params)", color="#F97316", edgecolor="#9A3412", lw=0.6)
    b2 = ax.bar(ox + w/2, lean_vals,  w, label="SimGate-NFR (3,078 params)", color="#10B981", edgecolor="#065F46", lw=0.6)
    fs_val = 6.8 if compact else 8.2
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.7, f"{h:.1f}", ha="center", va="bottom",
                fontsize=fs_val, fontweight="bold", color="#0F172A")
    ax.set_xticks(ox)
    ax.set_xticklabels(o_labels, fontsize=7.8 if compact else 9.0, fontweight="bold")
    ax.set_ylim(55, 102 if compact else 98)
    ax.set_ylabel("Score (%)", fontsize=8.8 if compact else 10.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left" if compact else "lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.2 if compact else 8.5)

def draw_perclass(ax, compact=False):
    cx = np.arange(len(classes))
    w = 0.25
    ax.bar(cx - w, f1_promise, w, label="PROMISE-NFR (208, GKF)", color="#3B82F6")
    b_pe = ax.bar(cx, f1_pexp, w, label="Promise_Exp (308)", color="#10B981")
    ax.bar(cx + w, f1_fnfc, w, label="FNFC (540)", color="#8B5CF6")
    fs_val = 6.4 if compact else 7.8
    for bar in b_pe:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.7, f"{h:.1f}", ha="center", va="bottom",
                fontsize=fs_val, fontweight="bold", color="#065F46")
    ax.set_xticks(cx)
    ax.set_xticklabels(class_labels, fontsize=7.8 if compact else 9.0, fontweight="bold")
    ax.set_ylim(60, 108 if compact else 102)
    ax.set_ylabel("SimGate-NFR F1-Score (%)", fontsize=8.8 if compact else 10.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper center" if compact else "lower right",
              ncol=2 if compact else 1, frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.8 if compact else 8.2)

# ------------------------------------------------------------------
# 1. Regenerate individual Figures 3, 4, 5, 6 at 600 DPI (NO captions)
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(13.5, 5.2), dpi=600)
draw_accuracy(ax, show_legend=True, compact=False)
plt.tight_layout()
save_all(fig, "Figure_3_6Dataset_Accuracy_Comparison.png")

fig, ax = plt.subplots(figsize=(11.8, 4.9), dpi=600)
draw_gain(ax, compact=False)
plt.tight_layout()
save_all(fig, "Figure_4_Context_Dilution_Delta.png")

fig, ax = plt.subplots(figsize=(10.8, 4.6), dpi=600)
draw_gate(ax, compact=False)
plt.tight_layout()
save_all(fig, "Figure_5_Adaptive_Gate_Law.png")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=600)
draw_overfit(ax1, compact=False)
ax1.text(0.02, 0.96, "(a)", transform=ax1.transAxes, fontsize=11, fontweight="bold", va="top")
draw_perclass(ax2, compact=False)
ax2.text(0.02, 0.96, "(b)", transform=ax2.transAxes, fontsize=11, fontweight="bold", va="top")
plt.tight_layout(w_pad=2.5)
save_all(fig, "Figure_6_Overfitting_and_PerClass_F1.png")

# ------------------------------------------------------------------
# 2. Create combined 2x3 figure at 600 DPI (NO captions inside image)
# ------------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.6), dpi=600)

draw_accuracy(axes[0, 0], show_legend=False, compact=True)
axes[0, 0].text(-0.12, 1.04, "(a)", transform=axes[0, 0].transAxes, fontsize=11.5, fontweight="bold")

draw_macro_f1(axes[0, 1], compact=True)
axes[0, 1].text(-0.12, 1.04, "(b)", transform=axes[0, 1].transAxes, fontsize=11.5, fontweight="bold")

draw_gain(axes[0, 2], compact=True)
axes[0, 2].text(-0.16, 1.04, "(c)", transform=axes[0, 2].transAxes, fontsize=11.5, fontweight="bold")

draw_gate(axes[1, 0], compact=True)
axes[1, 0].text(-0.12, 1.04, "(d)", transform=axes[1, 0].transAxes, fontsize=11.5, fontweight="bold")

draw_overfit(axes[1, 1], compact=True)
axes[1, 1].text(-0.12, 1.04, "(e)", transform=axes[1, 1].transAxes, fontsize=11.5, fontweight="bold")

draw_perclass(axes[1, 2], compact=True)
axes[1, 2].text(-0.12, 1.04, "(f)", transform=axes[1, 2].transAxes, fontsize=11.5, fontweight="bold")

# Single shared legend for panels (a) and (b) centered cleanly at top
handles, leg_labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 1.02),
           ncol=5, frameon=False, fontsize=9.2)

plt.tight_layout(rect=[0, 0, 1, 0.97], h_pad=2.4, w_pad=2.2)
save_all(fig, "Figure_3_to_6_Combined_2x3_600dpi.png")

print("SUCCESS: All 600 DPI figures (Fig 3-6 individual + 2x3 combined) saved!")
