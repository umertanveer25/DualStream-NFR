# -*- coding: utf-8 -*-
"""
DualStream-NFR v2: Token-Level Asymmetric Cross-Attention, Vector Adaptive
Context Gating (ACG), Multi-Task FR-NFR Link Verification, LoRA Fine-Tuning,
and Class-Balanced Focal + Supervised Contrastive Optimization.

Evaluated under strict zero-leakage project splits (train_p1_p10 vs test_p11_p15).
"""

import os
import time
import json
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

try:
    from peft import LoraConfig, get_peft_model, TaskType
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False

TARGET_CLASSES = ["PE", "SE", "A", "US"]
LABEL_TO_IDX = {c: i for i, c in enumerate(TARGET_CLASSES)}


class PairedNFRDataset(Dataset):
    def __init__(self, nfr_texts, fr_texts, labels, tokenizer, max_nfr_len=64, max_fr_len=128):
        self.nfr_texts = list(nfr_texts)
        self.fr_texts = list(fr_texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_nfr_len = max_nfr_len
        self.max_fr_len = max_fr_len

    def __len__(self):
        return len(self.nfr_texts)

    def __getitem__(self, idx):
        nfr_enc = self.tokenizer(
            self.nfr_texts[idx],
            padding="max_length",
            truncation=True,
            max_length=self.max_nfr_len,
            return_tensors="pt",
        )
        fr_enc = self.tokenizer(
            self.fr_texts[idx],
            padding="max_length",
            truncation=True,
            max_length=self.max_fr_len,
            return_tensors="pt",
        )
        return {
            "nfr_input_ids": nfr_enc["input_ids"].squeeze(0),
            "nfr_attention_mask": nfr_enc["attention_mask"].squeeze(0),
            "fr_input_ids": fr_enc["input_ids"].squeeze(0),
            "fr_attention_mask": fr_enc["attention_mask"].squeeze(0),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }


class HierarchicalCrossLayerFusion(nn.Module):
    """H-CLAF: Parameterized layer-attention across top-K transformer layers."""

    def __init__(self, hidden_dim=768, num_layers=4, temp=1.0):
        super().__init__()
        self.num_layers = num_layers
        self.temp = temp
        self.layer_scorer = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(self, hidden_states, attention_mask):
        # hidden_states: tuple of (B, L_seq, D); take last num_layers
        top_layers = torch.stack(hidden_states[-self.num_layers:], dim=1)  # (B, K, L_seq, D)
        b, k, s, d = top_layers.shape

        # Compute layer importance from masked mean-pooled layer summaries
        mask_exp = attention_mask.unsqueeze(1).unsqueeze(-1).float()  # (B, 1, L_seq, 1)
        layer_summary = (top_layers * mask_exp).sum(dim=2) / mask_exp.sum(dim=2).clamp(min=1e-6)  # (B, K, D)
        scores = self.layer_scorer(layer_summary) / self.temp  # (B, K, 1)
        alpha = F.softmax(scores, dim=1).unsqueeze(-1)  # (B, K, 1, 1)

        fused_seq = (top_layers * alpha).sum(dim=1)  # (B, L_seq, D)
        return fused_seq, alpha.squeeze(-1).squeeze(-1)


class DualStreamNFRv2(nn.Module):
    """
    Upgraded DualStream-NFR architecture:
    1. Decoupled NFR and FR encoders (optional LoRA fine-tuning).
    2. Hierarchical Cross-Layer Attention Fusion (H-CLAF) preserving token sequences.
    3. Token-Level Asymmetric Cross-Attention (NFR queries -> FR keys/values) for phrase-level traceability.
    4. d-dimensional Vector Adaptive Context Gate (ACG) with residual fusion: z = h_nfr + g * h_fr_ctx.
    5. Multi-task classification + FR-NFR link verification head + L2-normalized projection for SupCon.
    """

    def __init__(self, model_name="sentence-transformers/all-mpnet-base-v2", num_classes=4, num_heads=8, dropout=0.20, use_lora=True):
        super().__init__()
        self.nfr_encoder = AutoModel.from_pretrained(model_name)
        self.fr_encoder = AutoModel.from_pretrained(model_name)

        if use_lora and PEFT_AVAILABLE:
            lora_cfg = LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION,
                r=8,
                lora_alpha=16,
                lora_dropout=0.1,
                target_modules=["q", "v", "query", "value"],
            )
            try:
                self.nfr_encoder = get_peft_model(self.nfr_encoder, lora_cfg)
                self.fr_encoder = get_peft_model(self.fr_encoder, lora_cfg)
            except Exception:
                # Fallback: unfreeze top 2 encoder layers if target module names differ
                self._unfreeze_top_layers(self.nfr_encoder, n=2)
                self._unfreeze_top_layers(self.fr_encoder, n=2)
        else:
            self._unfreeze_top_layers(self.nfr_encoder, n=2)
            self._unfreeze_top_layers(self.fr_encoder, n=2)

        hidden_dim = self.nfr_encoder.config.hidden_size
        self.hidden_dim = hidden_dim

        self.nfr_hclaf = HierarchicalCrossLayerFusion(hidden_dim=hidden_dim, num_layers=4)
        self.fr_hclaf = HierarchicalCrossLayerFusion(hidden_dim=hidden_dim, num_layers=4)

        # Token-level asymmetric cross-attention: NFR tokens query FR tokens
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.cross_norm = nn.LayerNorm(hidden_dim)

        # d-dimensional Vector Adaptive Context Gate: g in [0, 1]^d
        self.acg = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )

        # Projection head for Supervised Contrastive Learning
        self.proj_head = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.GELU(),
            nn.Linear(256, 128),
        )

        # NFR Classifier
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

        # Auxiliary FR-NFR traceability link verification head
        self.link_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    @staticmethod
    def _unfreeze_top_layers(encoder, n=2):
        for p in encoder.parameters():
            p.requires_grad = False
        if hasattr(encoder, "encoder") and hasattr(encoder.encoder, "layer"):
            for layer in encoder.encoder.layer[-n:]:
                for p in layer.parameters():
                    p.requires_grad = True

    @staticmethod
    def _masked_mean_pool(seq, mask):
        m = mask.unsqueeze(-1).float()
        return (seq * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-6)

    def forward(self, nfr_input_ids, nfr_attention_mask, fr_input_ids, fr_attention_mask):
        nfr_out = self.nfr_encoder(
            input_ids=nfr_input_ids,
            attention_mask=nfr_attention_mask,
            output_hidden_states=True,
        )
        fr_out = self.fr_encoder(
            input_ids=fr_input_ids,
            attention_mask=fr_attention_mask,
            output_hidden_states=True,
        )

        nfr_seq, _ = self.nfr_hclaf(nfr_out.hidden_states, nfr_attention_mask)
        fr_seq, _ = self.fr_hclaf(fr_out.hidden_states, fr_attention_mask)

        # Token-level cross-attention (NFR queries attend to FR keys/values)
        fr_key_padding_mask = fr_attention_mask == 0
        attn_ctx, attn_weights = self.cross_attn(
            query=nfr_seq,
            key=fr_seq,
            value=fr_seq,
            key_padding_mask=fr_key_padding_mask,
        )
        attn_ctx = self.cross_norm(attn_ctx)

        h_nfr = self._masked_mean_pool(nfr_seq, nfr_attention_mask)
        h_fr_aligned = self._masked_mean_pool(attn_ctx, nfr_attention_mask)

        # Vector Adaptive Context Gate (element-wise residual gating)
        gate_vec = self.acg(torch.cat([h_nfr, h_fr_aligned], dim=-1))
        z = h_nfr + gate_vec * h_fr_aligned

        logits = self.classifier(z)
        proj = F.normalize(self.proj_head(z), dim=-1)
        link_logits = self.link_head(torch.cat([h_nfr, h_fr_aligned], dim=-1)).squeeze(-1)

        return {
            "logits": logits,
            "proj": proj,
            "gate": gate_vec,
            "link_logits": link_logits,
            "attn_weights": attn_weights,
        }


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
        device = features.device
        b = features.shape[0]
        if b < 2:
            return torch.tensor(0.0, device=device)

        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)
        logits_mask = 1.0 - torch.eye(b, device=device)
        mask = mask * logits_mask

        sim = torch.matmul(features, features.T) / self.temperature
        sim_max, _ = torch.max(sim, dim=1, keepdim=True)
        logits = sim - sim_max.detach()

        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp(min=1e-8))

        pos_per_row = mask.sum(dim=1)
        valid = pos_per_row > 0
        if valid.sum() == 0:
            return torch.tensor(0.0, device=device)

        mean_log_prob_pos = (mask[valid] * log_prob[valid]).sum(dim=1) / pos_per_row[valid]
        return -mean_log_prob_pos.mean()


def train_and_evaluate(
    train_csv="data/train_p1_p10.csv",
    test_csv="data/test_p11_p15.csv",
    model_name="sentence-transformers/all-mpnet-base-v2",
    epochs=15,
    batch_size=16,
    lr=3e-5,
    supcon_weight=0.15,
    link_weight=0.10,
    seed=42,
    out_json="results/v2_dualstream_results.json",
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df_tr = pd.read_csv(train_csv)
    df_te = pd.read_csv(test_csv)
    df_tr = df_tr[df_tr["Class"].isin(TARGET_CLASSES)].reset_index(drop=True)
    df_te = df_te[df_te["Class"].isin(TARGET_CLASSES)].reset_index(drop=True)

    text_col = "RequirementTextClean" if "RequirementTextClean" in df_tr.columns else "RequirementText"
    ctx_col = "FR_Context" if "FR_Context" in df_tr.columns else text_col

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tr_ds = PairedNFRDataset(
        df_tr[text_col], df_tr[ctx_col].fillna(""), df_tr["Class"].map(LABEL_TO_IDX), tokenizer
    )
    te_ds = PairedNFRDataset(
        df_te[text_col], df_te[ctx_col].fillna(""), df_te["Class"].map(LABEL_TO_IDX), tokenizer
    )

    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
    te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False)

    y_train = df_tr["Class"].map(LABEL_TO_IDX).values
    counts = np.bincount(y_train, minlength=4)
    beta = 0.999
    effective_num = 1.0 - np.power(beta, counts)
    cb_weights = (1.0 - beta) / np.maximum(effective_num, 1e-6)
    cb_weights = cb_weights / cb_weights.sum() * 4.0
    cb_weights_t = torch.tensor(cb_weights, dtype=torch.float32, device=device)

    model = DualStreamNFRv2(model_name=model_name, num_classes=4).to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01
    )
    focal_fn = ClassBalancedFocalLoss(gamma=2.0, alpha=cb_weights_t)
    supcon_fn = SupConLoss(temperature=0.07)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch in tr_loader:
            nfr_ids = batch["nfr_input_ids"].to(device)
            nfr_mask = batch["nfr_attention_mask"].to(device)
            fr_ids = batch["fr_input_ids"].to(device)
            fr_mask = batch["fr_attention_mask"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            out = model(nfr_ids, nfr_mask, fr_ids, fr_mask)
            loss_cls = focal_fn(out["logits"], labels)
            loss_sc = supcon_fn(out["proj"], labels)

            # Positive link (real FR) + negative link (shuffled FR in batch)
            pos_link = F.binary_cross_entropy_with_logits(
                out["link_logits"], torch.ones_like(out["link_logits"])
            )
            if nfr_ids.size(0) > 1:
                perm = torch.roll(torch.arange(nfr_ids.size(0), device=device), shifts=1)
                neg_out = model(nfr_ids, nfr_mask, fr_ids[perm], fr_mask[perm])
                neg_link = F.binary_cross_entropy_with_logits(
                    neg_out["link_logits"], torch.zeros_like(neg_out["link_logits"])
                )
                loss_link = 0.5 * (pos_link + neg_link)
            else:
                loss_link = pos_link

            loss = loss_cls + supcon_weight * loss_sc + link_weight * loss_link
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch + 1:02d}/{epochs} | Loss: {total_loss / len(tr_loader):.4f}", flush=True)

    model.eval()
    y_true, y_pred, gate_means = [], [], []
    link_true, link_probs = [], []
    traceability_examples = []
    t0 = time.perf_counter()
    sample_offset = 0
    with torch.no_grad():
        for batch in te_loader:
            nfr_ids = batch["nfr_input_ids"].to(device)
            nfr_mask = batch["nfr_attention_mask"].to(device)
            fr_ids = batch["fr_input_ids"].to(device)
            fr_mask = batch["fr_attention_mask"].to(device)

            out = model(nfr_ids, nfr_mask, fr_ids, fr_mask)
            preds = torch.argmax(out["logits"], dim=-1).cpu().numpy()
            y_pred.extend(preds.tolist())
            y_true.extend(batch["label"].numpy().tolist())
            g_mean = out["gate"].mean(dim=-1).cpu().numpy()
            gate_means.extend(g_mean.tolist())

            # Positive link scores
            pos_p = torch.sigmoid(out["link_logits"]).cpu().numpy()
            link_probs.extend(pos_p.tolist())
            link_true.extend([1] * len(pos_p))

            # Shuffled negative link scores for link-verification evaluation
            if nfr_ids.size(0) > 1:
                perm = torch.roll(torch.arange(nfr_ids.size(0), device=device), shifts=1)
                neg_out = model(nfr_ids, nfr_mask, fr_ids[perm], fr_mask[perm])
                neg_p = torch.sigmoid(neg_out["link_logits"]).cpu().numpy()
                link_probs.extend(neg_p.tolist())
                link_true.extend([0] * len(neg_p))

            # Save up to 5 qualitative FR-token attribution examples
            attn_w = out["attn_weights"]  # (B, L_nfr, L_fr)
            for j in range(nfr_ids.size(0)):
                if len(traceability_examples) < 5:
                    n_len = int(nfr_mask[j].sum().item())
                    f_len = int(fr_mask[j].sum().item())
                    fr_scores = attn_w[j, :n_len, :f_len].mean(dim=0).cpu().numpy()
                    tokens = tokenizer.convert_ids_to_tokens(fr_ids[j, :f_len].cpu().tolist())
                    pairs = [(t.replace("\u2581", "").replace("##", ""), float(s)) for t, s in zip(tokens, fr_scores) if t not in ("<s>", "</s>", "<pad>", "[CLS]", "[SEP]", "[PAD]")]
                    pairs.sort(key=lambda x: x[1], reverse=True)
                    top_tokens = [{"token": t, "weight": round(w, 4)} for t, w in pairs[:5]]
                    row_idx = sample_offset + j
                    traceability_examples.append({
                        "nfr_text": str(df_te.iloc[row_idx][text_col]),
                        "fr_text": str(df_te.iloc[row_idx][ctx_col]),
                        "true_class": TARGET_CLASSES[int(batch["label"][j].item())],
                        "pred_class": TARGET_CLASSES[int(preds[j])],
                        "gate_mean": round(float(g_mean[j]), 4),
                        "link_prob": round(float(pos_p[j]), 4),
                        "top_fr_tokens": top_tokens,
                    })
            sample_offset += nfr_ids.size(0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(len(y_true), 1)

    acc = accuracy_score(y_true, y_pred)
    _, _, f1_macro, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    _, _, f1_weighted, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    _, _, class_f1s, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2, 3], average=None, zero_division=0
    )

    link_preds = [1 if p >= 0.5 else 0 for p in link_probs]
    link_acc = accuracy_score(link_true, link_preds)
    _, _, link_f1, _ = precision_recall_fscore_support(link_true, link_preds, average="binary", zero_division=0)
    try:
        link_auc = roc_auc_score(link_true, link_probs)
    except Exception:
        link_auc = 0.0

    # Mean gate value per true class (for interpretability table)
    gate_by_class = {}
    for ci, cname in enumerate(TARGET_CLASSES):
        vals = [g for g, yt in zip(gate_means, y_true) if yt == ci]
        gate_by_class[cname] = round(float(np.mean(vals)), 4) if vals else 0.0

    metrics = {
        "model": "DualStream-NFR-v2 (Token Cross-Attn + Vector ACG + LoRA + SupCon + LinkVer)",
        "device": str(device),
        "accuracy": round(acc * 100, 2),
        "macro_f1": round(f1_macro * 100, 2),
        "weighted_f1": round(f1_weighted * 100, 2),
        "per_class_f1": {c: round(float(class_f1s[i]) * 100, 2) for i, c in enumerate(TARGET_CLASSES)},
        "link_verification": {
            "accuracy": round(link_acc * 100, 2),
            "f1": round(link_f1 * 100, 2),
            "roc_auc": round(float(link_auc) * 100, 2),
        },
        "mean_gate_by_class": gate_by_class,
        "mean_latency_ms_per_sample": round(elapsed_ms, 2),
        "traceability_examples": traceability_examples,
        "y_true": y_true,
        "y_pred": y_pred,
    }
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("y_true", "y_pred")}, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", default="data/train_p1_p10.csv")
    parser.add_argument("--test_csv", default="data/test_p11_p15.csv")
    parser.add_argument("--model_name", default="sentence-transformers/all-mpnet-base-v2")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-5)
    args = parser.parse_args()
    train_and_evaluate(
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        model_name=args.model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )
