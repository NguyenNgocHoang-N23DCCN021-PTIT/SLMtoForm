"""
Sinh bộ 5 biểu đồ khoa học chuẩn xuất bản (300 DPI) và bảng phân tích theo đặc trưng
từ dữ liệu thực nghiệm thực tế lưu trong slm_viet_form_research/results/.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from metrics import evaluate_predictions

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
CKPT_DIR = ROOT / "checkpoints"
FIG_DIR = ROOT / "figures"

plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def get_metric(d: dict, *keys: str, default: float = 0.0) -> float:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return float(cur) if isinstance(cur, (int, float)) else default


def plot_fig1_noise_robustness(base_m: dict, slm_m: dict) -> None:
    """Biểu đồ Small-Multiples 3 khung ngang (Zero crossing lines, không cần bảng chú thích rối)."""
    models = [
        ("GLiNER multi-v2.1 (0-shot)", [get_metric(base_m, "gliner_multi_v2_1", s, "slot_f1") for s in ("phoatis_test_clean", "phoatis_test_no_accent", "phoatis_test_chat_noisy")], "#94A3B8", False),
        ("Qwen2.5-0.5B (0-shot)", [get_metric(base_m, "qwen25_0_5b_base", "zeroshot", s, "slot_f1") for s in ("phoatis_test_clean", "phoatis_test_no_accent", "phoatis_test_chat_noisy")], "#94A3B8", False),
        ("JointIDSF + PhoBERT-v2", [get_metric(base_m, "jointidsf_phobert", s, "slot_f1") for s in ("phoatis_test_clean", "phoatis_test_no_accent", "phoatis_test_chat_noisy")], "#64748B", False),
        ("Qwen2.5-3B 4-bit (3-shot)", [get_metric(base_m, "qwen25_3b_base", "3shot", s, "slot_f1") for s in ("phoatis_test_clean", "phoatis_test_no_accent", "phoatis_test_chat_noisy")], "#D97706", False),
        ("Cascade (Restorer → JointIDSF)", [get_metric(base_m, "cascade_restorer_jointidsf", s, "slot_f1") for s in ("phoatis_test_clean", "phoatis_test_no_accent", "phoatis_test_chat_noisy")], "#0284C7", False),
        ("Ours: Iter 3 (Aggressive DPO)", [get_metric(slm_m, "qwen25_0_5b_iter3_sft_dpo", "test", s, "slot_f1") for s in ("phoatis_test_clean", "phoatis_test_no_accent", "phoatis_test_chat_noisy")], "#10B981", True),
        ("Ours: Iter 4b (Safe-DPO)", [get_metric(slm_m, "qwen25_0_5b_iter4b_best_sft_dpo", "test", s, "slot_f1") for s in ("phoatis_test_clean", "phoatis_test_no_accent", "phoatis_test_chat_noisy")], "#DC2626", True),
        ("Ours: Iter 4a (Max-F1, r=32)", [get_metric(slm_m, "qwen25_0_5b_iter4a_sft_full_r32", "test", s, "slot_f1") for s in ("phoatis_test_clean", "phoatis_test_no_accent", "phoatis_test_chat_noisy")], "#2563EB", True),
    ]

    titles = [
        "(a) Clean (Có dấu chuẩn)",
        "(b) No-Accent (Mất dấu 100%)",
        "(c) Chat-Noisy (Viết tắt + Mất dấu)",
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.6), dpi=300, sharey=True)
    y = np.arange(len(models))
    labels = [m[0] for m in models]
    colors = [m[2] for m in models]
    is_ours = [m[3] for m in models]

    for col_idx, ax in enumerate(axes):
        vals = [m[1][col_idx] for m in models]
        bars = ax.barh(y, vals, height=0.62, color=colors, edgecolor="none", zorder=3)
        ax.axhline(4.5, color="#CBD5E1", linestyle="--", linewidth=1.0, zorder=2)

        for bar, val, bold in zip(bars, vals, is_ours):
            ax.text(
                val + 1.5,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%",
                va="center",
                ha="left",
                fontsize=8.3,
                fontweight="bold" if bold else "normal",
                color="#0F172A" if bold else "#334155",
            )

        ax.set_title(titles[col_idx], fontsize=10.2, fontweight="bold", color="#0F172A", pad=8)
        ax.set_xlim(0, 112)
        ax.set_xlabel("Strict Slot F1 (%)", fontsize=9, fontweight="bold", color="#334155")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#334155")
        ax.spines["bottom"].set_color("#334155")
        ax.grid(axis="x", linestyle="--", linewidth=0.6, color="#E2E8F0", zorder=0)
        ax.tick_params(axis="x", labelsize=8.5, colors="#334155")

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=9)
    for tick_lbl, bold in zip(axes[0].get_yticklabels(), is_ours):
        if bold:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color("#0F172A")
        else:
            tick_lbl.set_color("#334155")

    fig.suptitle(
        "Độ bền vững trước Nhiễu Văn bản Tiếng Việt trên PhoATIS (Strict Accented Slot F1)",
        fontsize=11.8, fontweight="bold", color="#0F172A", y=1.02,
    )
    fig.tight_layout(w_pad=1.4)
    fig.savefig(FIG_DIR / "fig1_noise_robustness_f1.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_hallucination_and_zeroshot(base_m: dict, slm_m: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6), dpi=300)

    # Panel A: Null Hallucination Rate (thấp hơn là tốt hơn)
    models_nhr = [
        "0.5B\n(0-shot)",
        "0.5B\n(3-shot)",
        "3B\n(3-shot)",
        "Iter1\n(SFT-Clean)",
        "Iter2\n(SFT-Noisy)",
        "Iter3\n(SFT+DPO)",
        "Iter4b\n(Best DPO)",
    ]
    nhr_atis = [
        get_metric(base_m, "qwen25_0_5b_base", "zeroshot", "phoatis_test_chat_noisy", "null_hallucination_rate"),
        get_metric(base_m, "qwen25_0_5b_base", "3shot", "phoatis_test_chat_noisy", "null_hallucination_rate"),
        get_metric(base_m, "qwen25_3b_base", "3shot", "phoatis_test_chat_noisy", "null_hallucination_rate"),
        get_metric(slm_m, "qwen25_0_5b_iter1_sft_clean", "test", "phoatis_test_chat_noisy", "null_hallucination_rate"),
        get_metric(slm_m, "qwen25_0_5b_iter2_sft_multinoise", "test", "phoatis_test_chat_noisy", "null_hallucination_rate"),
        get_metric(slm_m, "qwen25_0_5b_iter3_sft_dpo", "test", "phoatis_test_chat_noisy", "null_hallucination_rate"),
        get_metric(slm_m, "qwen25_0_5b_iter4b_best_sft_dpo", "test", "phoatis_test_chat_noisy", "null_hallucination_rate"),
    ]
    nhr_phoner = [
        get_metric(base_m, "qwen25_0_5b_base", "zeroshot", "phoner_test_chat_noisy", "null_hallucination_rate"),
        get_metric(base_m, "qwen25_0_5b_base", "3shot", "phoner_test_chat_noisy", "null_hallucination_rate"),
        get_metric(base_m, "qwen25_3b_base", "3shot", "phoner_test_chat_noisy", "null_hallucination_rate"),
        get_metric(slm_m, "qwen25_0_5b_iter1_sft_clean", "test", "phoner_test_chat_noisy", "null_hallucination_rate"),
        get_metric(slm_m, "qwen25_0_5b_iter2_sft_multinoise", "test", "phoner_test_chat_noisy", "null_hallucination_rate"),
        get_metric(slm_m, "qwen25_0_5b_iter3_sft_dpo", "test", "phoner_test_chat_noisy", "null_hallucination_rate"),
        get_metric(slm_m, "qwen25_0_5b_iter4b_best_sft_dpo", "test", "phoner_test_chat_noisy", "null_hallucination_rate"),
    ]

    x = np.arange(len(models_nhr))
    w = 0.36
    b1 = ax1.bar(x - w / 2, nhr_atis, w, label="PhoATIS Chat-Noisy", color="#3B82F6")
    b2 = ax1.bar(x + w / 2, nhr_phoner, w, label="PhoNER Zero-shot Noisy", color="#F97316")
    ax1.set_xticks(x)
    ax1.set_xticklabels(models_nhr, fontsize=8)
    ax1.set_ylabel("Null Hallucination Rate (% ↓ thấp là tốt)", fontsize=9.5, fontweight="bold")
    ax1.set_title("(a) Giảm Tỷ lệ Bịa đặt vào Ô Trống (Null Hallucination)", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.5)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7)

    # Panel B: Zero-shot Cross-Schema Transfer trên PhoNER_COVID19
    models_zs = [
        "GLiNER\nmulti-v2.1",
        "Qwen-0.5B\n(3-shot)",
        "Qwen-3B\n(3-shot)",
        "Iter1\n(SFT-Clean)",
        "Iter3\n(SFT+DPO)",
        "Iter4a\n(Full SFT)",
        "Iter4b\n(Best DPO)",
    ]
    zs_clean = [
        get_metric(base_m, "gliner_multi_v2_1", "phoner_test_clean", "slot_f1"),
        get_metric(base_m, "qwen25_0_5b_base", "3shot", "phoner_test_clean", "slot_f1"),
        get_metric(base_m, "qwen25_3b_base", "3shot", "phoner_test_clean", "slot_f1"),
        get_metric(slm_m, "qwen25_0_5b_iter1_sft_clean", "test", "phoner_test_clean", "slot_f1"),
        get_metric(slm_m, "qwen25_0_5b_iter3_sft_dpo", "test", "phoner_test_clean", "slot_f1"),
        get_metric(slm_m, "qwen25_0_5b_iter4a_sft_full_r32", "test", "phoner_test_clean", "slot_f1"),
        get_metric(slm_m, "qwen25_0_5b_iter4b_best_sft_dpo", "test", "phoner_test_clean", "slot_f1"),
    ]
    zs_noisy = [
        get_metric(base_m, "gliner_multi_v2_1", "phoner_test_chat_noisy", "slot_f1"),
        get_metric(base_m, "qwen25_0_5b_base", "3shot", "phoner_test_chat_noisy", "slot_f1"),
        get_metric(base_m, "qwen25_3b_base", "3shot", "phoner_test_chat_noisy", "slot_f1"),
        get_metric(slm_m, "qwen25_0_5b_iter1_sft_clean", "test", "phoner_test_chat_noisy", "slot_f1"),
        get_metric(slm_m, "qwen25_0_5b_iter3_sft_dpo", "test", "phoner_test_chat_noisy", "slot_f1"),
        get_metric(slm_m, "qwen25_0_5b_iter4a_sft_full_r32", "test", "phoner_test_chat_noisy", "slot_f1"),
        get_metric(slm_m, "qwen25_0_5b_iter4b_best_sft_dpo", "test", "phoner_test_chat_noisy", "slot_f1"),
    ]

    x2 = np.arange(len(models_zs))
    c1 = ax2.bar(x2 - w / 2, zs_clean, w, label="PhoNER Zero-shot Clean", color="#10B981")
    c2 = ax2.bar(x2 + w / 2, zs_noisy, w, label="PhoNER Zero-shot Chat-Noisy", color="#DC2626")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(models_zs, fontsize=8)
    ax2.set_ylabel("Strict Slot Micro-F1 (% ↑ cao là tốt)", fontsize=9.5, fontweight="bold")
    ax2.set_title("(b) Tổng quát hóa Zero-shot sang Biểu mẫu Y tế (PhoNER)", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.5)
    for bars in (c1, c2):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_null_hallucination_and_zeroshot.png", dpi=300)
    plt.close(fig)


def plot_fig3_training_convergence() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.2), dpi=300)

    sft_runs = [
        ("qwen25_0_5b_iter1_sft_clean", "Iter1: SFT-v1 (Clean, r=16)", "#64748B"),
        ("qwen25_0_5b_iter2_sft_multinoise", "Iter2: SFT-v2 (Multi-Noise, r=24)", "#10B981"),
        ("qwen25_0_5b_iter4a_sft_full_r32", "Iter4a: Full SFT-v2 (2ep, r=32)", "#DC2626"),
    ]
    for folder, lbl, col in sft_runs:
        lp = CKPT_DIR / folder / "train_log.json"
        if lp.exists():
            hist = json.loads(lp.read_text(encoding="utf-8"))
            steps = [h["step"] for h in hist]
            losses = [h["loss"] for h in hist]
            ax1.plot(steps, losses, "o-", label=lbl, color=col, linewidth=2, markersize=4)

    ax1.set_xlabel("Optimizer Steps", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Completion-Only Cross-Entropy Loss", fontsize=9.5, fontweight="bold")
    ax1.set_title("(a) Quá trình Hội tụ Hàm mất mát Pha SFT", fontsize=10.5, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.5)

    dpo_runs = [
        ("qwen25_0_5b_iter3_sft_dpo", "Iter3: Anchor-DPO (β=0.15)", "#10B981"),
        ("qwen25_0_5b_iter4b_best_sft_dpo", "Iter4b: Calib. Anchor-DPO (β=0.08)", "#DC2626"),
    ]
    for folder, lbl, col in dpo_runs:
        lp = CKPT_DIR / folder / "train_log.json"
        if lp.exists():
            hist = json.loads(lp.read_text(encoding="utf-8"))
            steps = [h["step"] for h in hist]
            accs = [h["reward_accuracy_pct"] for h in hist]
            ax2.plot(steps, accs, "s-", label=f"{lbl} (Pref Acc %)", color=col, linewidth=2, markersize=4.5)

    ax2.set_xlabel("DPO Optimizer Steps", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Preference Reward Accuracy (%)", fontsize=9.5, fontweight="bold")
    ax2.set_title("(b) Độ chính xác Phân biệt Chosen > Rejected Pha DPO", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(45, 103)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_training_convergence.png", dpi=300)
    plt.close(fig)


def plot_fig4_feature_stratified() -> dict[str, Any]:
    preds_dir = RESULTS_DIR / "predictions"
    models_to_compare = [
        ("qwen25_0_5b_iter1_sft_clean", "Iter1 (SFT-Clean)", "#94A3B8"),
        ("qwen25_0_5b_iter2_sft_multinoise", "Iter2 (SFT-MultiNoise)", "#3B82F6"),
        ("qwen25_0_5b_iter3_sft_dpo", "Iter3 (SFT+DPO)", "#10B981"),
        ("qwen25_0_5b_iter4b_best_sft_dpo", "Iter4b (Best SFT+DPO)", "#DC2626"),
    ]

    distortion_buckets = [
        ("Nhẹ (<65%)", lambda f: f["token_distortion_rate"] < 0.65),
        ("Trung bình (65–85%)", lambda f: 0.65 <= f["token_distortion_rate"] <= 0.85),
        ("Nặng (>85%)", lambda f: f["token_distortion_rate"] > 0.85),
    ]
    null_buckets = [
        ("Ít ô trống (<65%)", lambda f: f["null_ratio"] < 0.65),
        ("Vừa (65–75%)", lambda f: 0.65 <= f["null_ratio"] <= 0.75),
        ("Nhiều ô trống (>75%)", lambda f: f["null_ratio"] > 0.75),
    ]

    strat_stats: dict[str, Any] = {"by_distortion": {}, "by_null_ratio": {}}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4), dpi=300)

    x = np.arange(len(distortion_buckets))
    width = 0.19
    for idx, (m_key, m_lbl, col) in enumerate(models_to_compare):
        pfile = preds_dir / f"{m_key}__phoatis_test_chat_noisy.json"
        if not pfile.exists():
            continue
        rows = json.loads(pfile.read_text(encoding="utf-8"))
        f1_vals = []
        for b_name, cond in distortion_buckets:
            sub = [r for r in rows if cond(r["features"])]
            m = evaluate_predictions([r["gold_json"] for r in sub], [r["parsed_pred"] for r in sub]) if sub else {"slot_f1": 0.0}
            f1_vals.append(m["slot_f1"])
            strat_stats["by_distortion"].setdefault(m_key, {})[b_name] = m["slot_f1"]

        ax1.bar(x + (idx - 1.5) * width, f1_vals, width, label=m_lbl, color=col)

    ax1.set_xticks(x)
    ax1.set_xticklabels([b[0] for b in distortion_buckets], fontsize=9)
    ax1.set_ylabel("Strict Slot F1 (%)", fontsize=9.5, fontweight="bold")
    ax1.set_title("(a) Slot F1 theo Mức độ Biến dạng Từ vựng (Token Distortion)", fontsize=10, fontweight="bold")
    ax1.set_ylim(0, 105)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8)

    x2 = np.arange(len(null_buckets))
    for idx, (m_key, m_lbl, col) in enumerate(models_to_compare):
        pfile = preds_dir / f"{m_key}__phoatis_test_chat_noisy.json"
        if not pfile.exists():
            continue
        rows = json.loads(pfile.read_text(encoding="utf-8"))
        em_vals = []
        for b_name, cond in null_buckets:
            sub = [r for r in rows if cond(r["features"])]
            m = evaluate_predictions([r["gold_json"] for r in sub], [r["parsed_pred"] for r in sub]) if sub else {"exact_form_match": 0.0}
            em_vals.append(m["exact_form_match"])
            strat_stats["by_null_ratio"].setdefault(m_key, {})[b_name] = m["exact_form_match"]

        ax2.bar(x2 + (idx - 1.5) * width, em_vals, width, label=m_lbl, color=col)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([b[0] for b in null_buckets], fontsize=9)
    ax2.set_ylabel("Exact Form Match (%)", fontsize=9.5, fontweight="bold")
    ax2.set_title("(b) Exact Form Match theo Tỷ lệ Ô Trống (Null-Slot Ratio)", fontsize=10, fontweight="bold")
    ax2.set_ylim(0, 105)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_feature_stratified_analysis.png", dpi=300)
    plt.close(fig)
    return strat_stats


def plot_fig5_pareto(base_m: dict, slm_m: dict) -> None:
    """Biểu đồ Small-Multiples 3 khung ngang so sánh đa mục tiêu:
      (a) Hiệu năng Chat-Noisy Slot F1 (% ↑ cao là tốt)
      (b) Độ an toàn chống bịa đặt NHR (% ↓ thấp là tốt)
      (c) Tài nguyên GPU cục bộ Peak VRAM (MB ↓ thấp là tốt)
    Hoàn toàn không có đường chồng lấn hay mũi tên rối mắt.
    """
    rows = [
        # (label, f1, nhr, vram, color, is_ours)
        (
            "Qwen2.5-0.5B (0-shot)",
            get_metric(base_m, "qwen25_0_5b_base", "zeroshot", "phoatis_test_chat_noisy", "slot_f1"),
            get_metric(base_m, "qwen25_0_5b_base", "zeroshot", "phoatis_test_chat_noisy", "null_hallucination_rate"),
            get_metric(base_m, "qwen25_0_5b_base", "zeroshot", "meta", "vram_mb", default=1160),
            "#94A3B8", False,
        ),
        (
            "Qwen2.5-0.5B (3-shot)",
            get_metric(base_m, "qwen25_0_5b_base", "3shot", "phoatis_test_chat_noisy", "slot_f1"),
            get_metric(base_m, "qwen25_0_5b_base", "3shot", "phoatis_test_chat_noisy", "null_hallucination_rate"),
            get_metric(base_m, "qwen25_0_5b_base", "3shot", "meta", "vram_mb", default=1160),
            "#94A3B8", False,
        ),
        (
            "JointIDSF + PhoBERT-v2*",
            get_metric(base_m, "jointidsf_phobert", "phoatis_test_chat_noisy", "slot_f1"),
            get_metric(base_m, "jointidsf_phobert", "phoatis_test_chat_noisy", "null_hallucination_rate"),
            get_metric(base_m, "jointidsf_phobert", "meta", "vram_mb", default=1849),
            "#64748B", False,
        ),
        (
            "Qwen2.5-3B 4-bit (3-shot)",
            get_metric(base_m, "qwen25_3b_base", "3shot", "phoatis_test_chat_noisy", "slot_f1"),
            get_metric(base_m, "qwen25_3b_base", "3shot", "phoatis_test_chat_noisy", "null_hallucination_rate"),
            get_metric(base_m, "qwen25_3b_base", "3shot", "meta", "vram_mb", default=2380),
            "#D97706", False,
        ),
        (
            "Cascade (Restorer → JointIDSF)*",
            get_metric(base_m, "cascade_restorer_jointidsf", "phoatis_test_chat_noisy", "slot_f1"),
            get_metric(base_m, "cascade_restorer_jointidsf", "phoatis_test_chat_noisy", "null_hallucination_rate"),
            get_metric(base_m, "cascade_restorer_jointidsf", "meta", "vram_mb", default=1849),
            "#0284C7", False,
        ),
        (
            "Ours: Iter 3 (Aggressive DPO)",
            get_metric(slm_m, "qwen25_0_5b_iter3_sft_dpo", "test", "phoatis_test_chat_noisy", "slot_f1"),
            get_metric(slm_m, "qwen25_0_5b_iter3_sft_dpo", "test", "phoatis_test_chat_noisy", "null_hallucination_rate"),
            get_metric(slm_m, "qwen25_0_5b_iter3_sft_dpo", "test", "meta", "vram_mb", default=1172),
            "#10B981", True,
        ),
        (
            "Ours: Iter 4b (Safe-DPO)",
            get_metric(slm_m, "qwen25_0_5b_iter4b_best_sft_dpo", "test", "phoatis_test_chat_noisy", "slot_f1"),
            get_metric(slm_m, "qwen25_0_5b_iter4b_best_sft_dpo", "test", "phoatis_test_chat_noisy", "null_hallucination_rate"),
            get_metric(slm_m, "qwen25_0_5b_iter4b_best_sft_dpo", "test", "meta", "vram_mb", default=1195),
            "#DC2626", True,
        ),
        (
            "Ours: Iter 4a (Max-F1, r=32)",
            get_metric(slm_m, "qwen25_0_5b_iter4a_sft_full_r32", "test", "phoatis_test_chat_noisy", "slot_f1"),
            get_metric(slm_m, "qwen25_0_5b_iter4a_sft_full_r32", "test", "phoatis_test_chat_noisy", "null_hallucination_rate"),
            get_metric(slm_m, "qwen25_0_5b_iter4a_sft_full_r32", "test", "meta", "vram_mb", default=1195),
            "#2563EB", True,
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.7), dpi=300, sharey=True)
    y = np.arange(len(rows))
    labels = [r[0] for r in rows]
    colors = [r[4] for r in rows]
    is_ours = [r[5] for r in rows]

    specs = [
        ("(a) Hiệu năng Chat-Noisy F1 (% ↑)", [r[1] for r in rows], 106, lambda v: f"{v:.1f}%", "Strict Slot F1 (%)"),
        ("(b) Tự bịa đặt Ô trống — NHR (% ↓)", [r[2] for r in rows], 64, lambda v: f"{v:.2f}%", "Null Hallucination Rate (%)"),
        ("(c) Tài nguyên GPU — Peak VRAM (MB ↓)", [r[3] for r in rows], 2950, lambda v: f"{v:.0f} MB", "Peak Inference VRAM (MB)"),
    ]

    for ax, (title, vals, xmax, fmt_fn, xlabel) in zip(axes, specs):
        bars = ax.barh(y, vals, height=0.62, color=colors, edgecolor="none", zorder=3)
        ax.axhline(4.5, color="#CBD5E1", linestyle="--", linewidth=1.0, zorder=2)

        for bar, val, bold in zip(bars, vals, is_ours):
            ax.text(
                val + xmax * 0.015,
                bar.get_y() + bar.get_height() / 2,
                fmt_fn(val),
                va="center",
                ha="left",
                fontsize=8.2,
                fontweight="bold" if bold else "normal",
                color="#0F172A" if bold else "#334155",
            )

        ax.set_title(title, fontsize=10.0, fontweight="bold", color="#0F172A", pad=8)
        ax.set_xlim(0, xmax)
        ax.set_xlabel(xlabel, fontsize=8.8, fontweight="bold", color="#334155")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#334155")
        ax.spines["bottom"].set_color("#334155")
        ax.grid(axis="x", linestyle="--", linewidth=0.6, color="#E2E8F0", zorder=0)
        ax.tick_params(axis="x", labelsize=8.3, colors="#334155")

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=9)
    for tick_lbl, bold in zip(axes[0].get_yticklabels(), is_ours):
        if bold:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color("#0F172A")
        else:
            tick_lbl.set_color("#334155")

    fig.suptitle(
        "So sánh Đa mục tiêu trên PhoATIS Chat-Noisy: Độ chính xác, Chống bịa đặt & Tài nguyên GPU (*Không hỗ trợ Zero-shot)",
        fontsize=11.0, fontweight="bold", color="#0F172A", y=1.02,
    )
    fig.tight_layout(w_pad=1.4)
    fig.savefig(FIG_DIR / "fig5_pareto_efficiency.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    base_m = json.loads((RESULTS_DIR / "baselines_metrics.json").read_text(encoding="utf-8"))
    slm_m = json.loads((RESULTS_DIR / "slm_experiments_metrics.json").read_text(encoding="utf-8"))

    plot_fig1_noise_robustness(base_m, slm_m)
    plot_fig2_hallucination_and_zeroshot(base_m, slm_m)
    plot_fig3_training_convergence()
    strat_stats = plot_fig4_feature_stratified()
    plot_fig5_pareto(base_m, slm_m)

    (RESULTS_DIR / "stratified_feature_metrics.json").write_text(
        json.dumps(strat_stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[OK] Đã sinh toàn bộ 5 biểu đồ nghiên cứu 300 DPI tại:", FIG_DIR)


if __name__ == "__main__":
    main()
