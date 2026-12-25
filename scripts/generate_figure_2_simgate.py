# -*- coding: utf-8 -*-
"""Generate publication-ready Figure 2: SimGate-NFR Architecture (300 DPI)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(14.5, 6.2), dpi=300)
ax.set_xlim(0, 14.5)
ax.set_ylim(0, 6.2)
ax.axis("off")
fig.patch.set_facecolor("white")

def box(x, y, w, h, title, subtitle="", fc="#F4F7FB", ec="#2C3E50", lw=1.6, title_color="#1A252F", sub_color="#34495E", t_fs=10.5, s_fs=8.5, r=0.14):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.04,rounding_size={r}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
    ax.add_patch(p)
    if subtitle:
        ax.text(x + w/2, y + h*0.64, title, ha="center", va="center", fontsize=t_fs,
                fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w/2, y + h*0.30, subtitle, ha="center", va="center", fontsize=s_fs,
                color=sub_color, zorder=4, linespacing=1.25)
    else:
        ax.text(x + w/2, y + h/2, title, ha="center", va="center", fontsize=t_fs,
                fontweight="bold", color=title_color, zorder=4)

def arrow(x1, y1, x2, y2, color="#2C3E50", lw=1.6, style="-|>", rad=0.0, label=None, lx=None, ly=None, lfs=8.2, ls="-"):
    a = FancyArrowPatch((x1, y1), (x2, y2),
                        arrowstyle=f"{style},head_length=6.5,head_width=4.0",
                        connectionstyle=f"arc3,rad={rad}",
                        color=color, linewidth=lw, linestyle=ls, zorder=2)
    ax.add_patch(a)
    if label:
        ax.text(lx if lx is not None else (x1 + x2)/2,
                ly if ly is not None else (y1 + y2)/2 + 0.16,
                label, ha="center", va="center", fontsize=lfs, color=color,
                fontweight="bold", bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.9), zorder=5)

# Title Banner
ax.text(7.25, 5.80, "SimGate-NFR: Closed-by-Default Similarity-Gated Dual-Stream Architecture",
        ha="center", va="center", fontsize=14.5, fontweight="bold", color="#0F172A")
ax.text(7.25, 5.42, "3,078 Trainable Parameters  |  Zero GPU  |  Zero LLM  |  43 s Offline CPU Execution (all-mpnet-base-v2 Backbone)",
        ha="center", va="center", fontsize=9.8, color="#475569")

# Background container for Trainable Head
trainable_bg = FancyBboxPatch((6.10, 0.85), 8.00, 4.10,
                              boxstyle="round,pad=0.06,rounding_size=0.18",
                              facecolor="#F8FAFC", edgecolor="#0284C7",
                              linewidth=1.5, linestyle="--", zorder=1)
ax.add_patch(trainable_bg)
ax.text(10.10, 4.74, "Trainable Lightweight Head (3,078 Parameters Total)",
        ha="center", va="center", fontsize=10, fontweight="bold", color="#0369A1")

# Background container for Frozen Encoders
frozen_bg = FancyBboxPatch((2.65, 0.85), 3.05, 4.10,
                           boxstyle="round,pad=0.06,rounding_size=0.18",
                           facecolor="#F1F5F9", edgecolor="#64748B",
                           linewidth=1.3, linestyle=":", zorder=1)
ax.add_patch(frozen_bg)
ax.text(4.175, 4.74, "Frozen Backbone (Offline)",
        ha="center", va="center", fontsize=9.8, fontweight="bold", color="#475569")

# Stream A (Top): NFR
box(0.35, 3.35, 1.95, 1.05, "Stream A: NFR", "Target quality constraint\n(max_len = 96 tokens)",
    fc="#E0F2FE", ec="#0369A1", title_color="#0C4A6E")
box(2.85, 3.35, 2.65, 1.05, "MPNet Encoder (Frozen)", "Mean Pooling + L2-Norm\nOutput: h_NFR ∈ R^768",
    fc="#FFFFFF", ec="#475569", title_color="#1E293B")

# Stream B (Bottom): FR Context
box(0.35, 1.25, 1.95, 1.05, "Stream B: FR Context", "Linked functional trace\n(max_len = 128 tokens)",
    fc="#FEF3C7", ec="#B45309", title_color="#78350F")
box(2.85, 1.25, 2.65, 1.05, "MPNet Encoder (Frozen)", "Mean Pooling + L2-Norm\nOutput: h_FR ∈ R^768",
    fc="#FFFFFF", ec="#475569", title_color="#1E293B")

# Arrows Input -> Frozen Encoder
arrow(2.34, 3.87, 2.81, 3.87, "#0369A1")
arrow(2.34, 1.77, 2.81, 1.77, "#B45309")

# Cosine Similarity Block (Middle)
box(6.35, 2.25, 2.05, 1.15, "Cosine Similarity", "s = h_NFR · h_FR ∈ [-1, 1]\n(Dataset mean: 0.2233)",
    fc="#EDE9FE", ec="#6D28D9", title_color="#4C1D95", t_fs=10, s_fs=8.2)

# Arrows Encoders -> Cosine Similarity
arrow(5.54, 3.65, 6.32, 3.05, "#0369A1", label="ĥ_NFR", lx=5.88, ly=3.54, lfs=7.8)
arrow(5.54, 2.00, 6.32, 2.60, "#B45309", label="ĥ_FR", lx=5.88, ly=2.12, lfs=7.8)

# 2-Param Closed-by-Default Similarity Gate
box(8.85, 2.05, 2.15, 1.20, "Similarity Gate (2 params)", "g(s) = σ(a · s + b)\nInit: a=2.0, b=-2.0 (closed)\nLearned: a=0.34, b=-2.80",
    fc="#DCFCE7", ec="#15803D", title_color="#14532D", t_fs=9.8, s_fs=7.8)

arrow(8.44, 2.75, 8.81, 2.75, "#6D28D9", label="s", ly=2.96, lfs=8.5)

# Residual Gated Fusion node
box(8.98, 3.74, 1.88, 0.76, "Residual Fusion", "z = Norm(ĥ_NFR + g · ĥ_FR)",
    fc="#FFFFFF", ec="#0F766E", title_color="#134E4A", t_fs=9.6, s_fs=7.7)

# Top bypass arrow for clean NFR residual
arrow(5.54, 4.10, 8.94, 4.12, "#0369A1", label="Clean NFR Residual Path", lx=7.25, ly=4.32, lfs=8.0)

# Bottom path from FR into Residual Fusion via element-wise gate
arrow(5.54, 1.50, 9.92, 1.50, "#B45309", ls="--", lw=1.4, label="FR Context Vector (scaled by g)", lx=7.75, ly=1.30, lfs=7.7)
arrow(9.92, 1.50, 9.92, 2.01, "#B45309", ls="--", lw=1.4)

# Gate -> Residual Fusion
arrow(9.92, 3.29, 9.92, 3.70, "#15803D", label="g · ĥ_FR  (mean g=0.062)", lx=10.02, ly=3.50, lfs=7.3)

# Linear Classifier + Output
box(11.42, 2.55, 2.48, 1.25, "Linear Classifier", "W ∈ R^(4×768) + bias\n(3,076 params, class-bal CE)\nClasses: PE | SE | A | US",
    fc="#FEE2E2", ec="#B91C1C", title_color="#7F1D1D", t_fs=10, s_fs=8.0)

arrow(10.90, 4.12, 11.46, 3.55, "#0F766E", label="z ∈ R^768", lx=11.34, ly=4.00, lfs=7.6)

# Output pill
box(11.42, 1.18, 2.48, 0.92, "Predicted NFR + Trace Score", "Zero-leak Acc: 79.55% (F1: 81.31%)\n5-Fold GroupKFold: 85.04% (A: 92.06%)",
    fc="#E0E7FF", ec="#3730A3", title_color="#1E1B4B", t_fs=9.0, s_fs=7.1)

arrow(12.66, 2.51, 12.66, 2.14, "#B91C1C")

# Bottom takeaway footnote
ax.text(7.25, 0.42,
        "Diagnostic property: Because b = -2.8011 keeps g ≈ 0.062 on weakly aligned FR traces (mean cos sim = 0.2233), "
        "SimGate-NFR prevents Context Dilution\nand beats both Naive FR+NFR (+2.28% zero-leakage, +1.87% 5-fold) and Heavy >1M-param DualStream v2 (+9.10% zero-leakage, +8.38% 5-fold).",
        ha="center", va="center", fontsize=8.3, color="#334155", style="italic")

plt.tight_layout(pad=0.3)

out_repo = "C:/Users/umert/.gemini/antigravity/scratch/DualStream-NFR/figures/Figure_2_SimGate_NFR_Architecture.png"
out_art = "C:/Users/umert/.gemini/antigravity/brain/511ae778-3e5e-45a5-a8e3-e8f8b876420a/Figure_2_SimGate_NFR_Architecture.png"
os.makedirs(os.path.dirname(out_repo), exist_ok=True)
fig.savefig(out_repo, dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig(out_art, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("Saved Figure 2 successfully!")
