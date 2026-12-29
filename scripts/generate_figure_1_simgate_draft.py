# -*- coding: utf-8 -*-
"""Draft 600 DPI 3-panel Figure 1: (a) Isolated, (b) Naive Concatenation, (c) Decoupled SimGate-NFR.
No LLM prompt elements, no figure caption baked inside image.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = r"C:\Users\umert\.gemini\antigravity\brain\511ae778-3e5e-45a5-a8e3-e8f8b876420a\Figure_1_Input_Formulations_Proposed_600dpi.png"

plt.rcParams["font.family"] = "DejaVu Sans"
fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.4), dpi=600)
fig.patch.set_facecolor("white")

def box(ax, x, y, w, h, title, sub="", fc="#F8FAFC", ec="#334155", lw=1.2, ls="-",
        tcolor="#0F172A", scolor="#475569", tsize=9.2, ssize=7.4, bold=True, pad=0.015):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad={pad},rounding_size=0.03",
                       facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3)
    ax.add_patch(p)
    if sub:
        ax.text(x + w/2, y + h*0.62, title, ha="center", va="center",
                fontsize=tsize, fontweight="bold" if bold else "normal", color=tcolor, zorder=4)
        ax.text(x + w/2, y + h*0.30, sub, ha="center", va="center",
                fontsize=ssize, color=scolor, zorder=4)
    else:
        ax.text(x + w/2, y + h/2, title, ha="center", va="center",
                fontsize=tsize, fontweight="bold" if bold else "normal", color=tcolor, zorder=4)

def arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.4, ls="-"):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=5,head_width=3.2",
                        color=color, linewidth=lw, linestyle=ls, zorder=2, mutation_scale=1.0)
    ax.add_patch(a)

def setup_panel(ax, label, subtitle, accent="#334155", bg="#FFFFFF"):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    card = FancyBboxPatch((0.02, 0.03), 0.96, 0.87, boxstyle="round,pad=0.01,rounding_size=0.03",
                          facecolor=bg, edgecolor=accent, linewidth=1.35, zorder=1)
    ax.add_patch(card)
    header = FancyBboxPatch((0.02, 0.82), 0.96, 0.09, boxstyle="round,pad=0.01,rounding_size=0.025",
                            facecolor=accent, edgecolor=accent, linewidth=1.0, zorder=2)
    ax.add_patch(header)
    ax.text(0.5, 0.865, f"{label}  {subtitle}", ha="center", va="center",
            fontsize=10.2, fontweight="bold", color="white", zorder=3)

# ------------------------------------------------------------------
# Panel (a): Isolated (NFR-Only)
# ------------------------------------------------------------------
ax = axes[0]
setup_panel(ax, "(a)", "Isolated (NFR-Only)", accent="#475569", bg="#F8FAFC")

box(ax, 0.14, 0.65, 0.72, 0.11, "NFR Text Only",
    "\"System shall produce results promptly.\"", fc="#EFF6FF", ec="#2563EB")
box(ax, 0.14, 0.48, 0.72, 0.10, "FR Context Omitted",
    "No linked functional requirement used", fc="#F1F5F9", ec="#94A3B8", ls="--",
    tcolor="#64748B", scolor="#64748B", lw=1.1)
box(ax, 0.18, 0.31, 0.64, 0.10, "Frozen Encoder",
    "MPNet / MiniLM  →  h_NFR", fc="#FFFFFF", ec="#334155")
box(ax, 0.22, 0.15, 0.56, 0.10, "Linear Classifier",
    "Predicted NFR class", fc="#E2E8F0", ec="#334155")

# Direct clean arrow along left margin from NFR Text -> Frozen Encoder
ax.plot([0.125, 0.08, 0.08, 0.155], [0.705, 0.705, 0.36, 0.36], color="#2563EB", lw=1.5, zorder=2)
arrow(ax, 0.135, 0.36, 0.168, 0.36, color="#2563EB", lw=1.5)
arrow(ax, 0.50, 0.295, 0.50, 0.265, color="#334155", lw=1.5)

# Property note pill
box(ax, 0.10, 0.062, 0.80, 0.048, "Clean signal, but discards functional grounding",
    fc="#F1F5F9", ec="#CBD5E1", lw=0.9, tsize=7.2, tcolor="#475569", bold=False, pad=0.01)

# ------------------------------------------------------------------
# Panel (b): Naive Concatenation (FR + NFR)
# ------------------------------------------------------------------
ax = axes[1]
setup_panel(ax, "(b)", "Naive Concatenation (FR + NFR)", accent="#B45309", bg="#FFFBEB")

box(ax, 0.10, 0.60, 0.80, 0.15, "Merged Single Sequence",
    "[FR] \"Display events in vertical table...\"\n[SEP] [NFR] \"Produce results promptly.\"",
    fc="#FEF3C7", ec="#D97706", tsize=9.1, ssize=7.0)
box(ax, 0.16, 0.39, 0.68, 0.12, "Single Frozen Encoder",
    "Joint self-attention over FR + NFR tokens\nh_cat = Encoder(FR + NFR)",
    fc="#FFFFFF", ec="#B45309", ssize=7.2)
box(ax, 0.22, 0.20, 0.56, 0.10, "Linear Classifier",
    "Predicted NFR class", fc="#FDE68A", ec="#B45309")

arrow(ax, 0.50, 0.585, 0.50, 0.525, color="#B45309", lw=1.5)
arrow(ax, 0.50, 0.375, 0.50, 0.315, color="#B45309", lw=1.5)

# Risk pill
box(ax, 0.10, 0.065, 0.80, 0.075, "Context Dilution Risk",
    "Verbose FR tokens dominate noisy pairs and degrade NFR cues",
    fc="#FEE2E2", ec="#DC2626", lw=1.0, tsize=8.0, ssize=6.7, tcolor="#991B1B", scolor="#7F1D1D")

# ------------------------------------------------------------------
# Panel (c): Proposed Decoupled SimGate-NFR
# ------------------------------------------------------------------
ax = axes[2]
setup_panel(ax, "(c)", "Decoupled SimGate-NFR (Proposed)", accent="#047857", bg="#ECFDF5")

# Stream A & B
box(ax, 0.07, 0.655, 0.39, 0.105, "Stream A: NFR", "Target quality text",
    fc="#EFF6FF", ec="#2563EB", tsize=8.5, ssize=6.8)
box(ax, 0.54, 0.655, 0.39, 0.105, "Stream B: FR", "Linked FR context",
    fc="#FEF3C7", ec="#D97706", tsize=8.5, ssize=6.8)

# Two frozen encoders
box(ax, 0.07, 0.50, 0.39, 0.095, "Frozen Encoder", "h_NFR (L2-norm)",
    fc="#FFFFFF", ec="#2563EB", tsize=8.0, ssize=6.8)
box(ax, 0.54, 0.50, 0.39, 0.095, "Frozen Encoder", "h_FR (L2-norm)",
    fc="#FFFFFF", ec="#D97706", tsize=8.0, ssize=6.8)

# Cosine gate
box(ax, 0.54, 0.34, 0.39, 0.095, "Similarity Gate", "g = σ(a·s + b), b₀=−2",
    fc="#D1FAE5", ec="#059669", tsize=7.9, ssize=6.6, tcolor="#065F46")

# Residual fusion
box(ax, 0.10, 0.20, 0.80, 0.075, "Residual Fusion:  z = Norm(h_NFR + g · h_FR)",
    fc="#FFFFFF", ec="#047857", tsize=7.7, tcolor="#065F46")

# Classifier
box(ax, 0.18, 0.068, 0.64, 0.082, "Linear Classifier (3,078 params)",
    "Class-balanced CE  →  Predicted NFR",
    fc="#A7F3D0", ec="#047857", tsize=7.9, ssize=6.5, tcolor="#064E3B")

# Arrows
arrow(ax, 0.265, 0.64, 0.265, 0.608, color="#2563EB", lw=1.4)
arrow(ax, 0.735, 0.64, 0.735, 0.608, color="#D97706", lw=1.4)
# h_NFR -> Residual Fusion (clean path)
arrow(ax, 0.265, 0.485, 0.265, 0.288, color="#2563EB", lw=1.5)
# h_NFR -> Similarity Gate (cosine s)
arrow(ax, 0.472, 0.535, 0.528, 0.405, color="#7C3AED", lw=1.3, ls="--")
ax.text(0.50, 0.47, "s", fontsize=7.8, fontweight="bold", color="#6D28D9", ha="center", va="center",
        bbox=dict(boxstyle="circle,pad=0.18", facecolor="white", edgecolor="#C4B5FD", lw=0.7), zorder=5)
# h_FR -> Similarity Gate
arrow(ax, 0.735, 0.485, 0.735, 0.448, color="#D97706", lw=1.4)
# Gate -> Residual Fusion
arrow(ax, 0.735, 0.325, 0.735, 0.288, color="#059669", lw=1.5)
# Fusion -> Classifier
arrow(ax, 0.50, 0.185, 0.50, 0.163, color="#047857", lw=1.5)

plt.tight_layout(w_pad=1.6)
fig.savefig(OUT, dpi=600, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("DRAFT_OK:", OUT)
