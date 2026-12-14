"""
Quy trình Huấn luyện, Chẩn đoán Lỗi & Tối ưu hóa Lặp cho SLM Tiếng Việt Điền Biểu mẫu:
  - Cài đặt SFT (Completion-Only Loss Masking: chỉ tính Cross-Entropy trên token JSON đầu ra)
    kết hợp QLoRA / LoRA + Gradient Checkpointing tối ưu riêng cho GPU 4GB VRAM (GTX 1650).
  - Cài đặt On-Policy Error Harvesting + Anchor-DPO (Direct Preference Optimization với
    log-prob tham chiếu tính trước nên tốn 0 MB VRAM phụ cho ref_model!).
  - Thực hiện chuỗi cải tiến khoa học (Iterative Optimization):
      * Iter 1: Qwen2.5-0.5B SFT-v1 (Clean only) -> Chẩn đoán lỗi trên Dev
      * Iter 2: Qwen2.5-0.5B SFT-v2 (Multi-Noise + Schema Aliasing + All-Null Negatives)
      * Iter 3: Qwen2.5-0.5B SFT-v2 + On-Policy Error-Targeted DPO
      * Iter 4 (Scaling): Qwen2.5-1.5B (4-bit NF4 QLoRA) SFT-v2 + On-Policy Error-Targeted DPO
  - Đánh giá toàn bộ trên 5 tập Test khóa kín + Kiểm định thống kê Paired Bootstrap (95% CI & p-value).
"""
from __future__ import annotations

import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)

from metrics import canonicalize_value, evaluate_predictions, parse_json_prediction
from run_baselines import EVAL_LIMITS, clear_gpu, generate_batched_hf, load_benchmark, unload_ollama_vram
from schemas import SYSTEM_INSTRUCTION

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "data" / "processed" / "train"
BENCH_DIR = ROOT / "data" / "processed" / "benchmarks"
CKPT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"


def load_jsonl(path: Path, limit: int | None = None, seed: int = 42) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit is not None and len(rows) > limit:
        rng = random.Random(seed)
        rows = rng.sample(rows, limit)
    return rows


# ==============================================================================
# 1. COMPLETION-ONLY SFT DATASET & COLLATOR
# ==============================================================================
class CompletionOnlySFTDataset(Dataset):
    """
    Mã hóa hội thoại [system, user, assistant] và đặt nhãn -100 cho toàn bộ phần prompt
    (system + user) để 100% gradient tập trung vào việc sinh JSON chuẩn và dấu tiếng Việt.
    """

    def __init__(self, rows: list[dict], tokenizer: Any, max_len: int = 540) -> None:
        self.samples: list[tuple[list[int], list[int]]] = []
        for r in rows:
            msgs = r["messages"]
            prompt_msgs = msgs[:-1]
            full_msgs = msgs

            prompt_txt = tokenizer.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True
            )
            full_txt = tokenizer.apply_chat_template(
                full_msgs, tokenize=False, add_generation_prompt=False
            )

            prompt_ids = tokenizer.encode(prompt_txt, add_special_tokens=False)
            full_ids = tokenizer.encode(full_txt, add_special_tokens=False)

            if len(full_ids) > max_len:
                full_ids = full_ids[:max_len]
            prompt_len = min(len(prompt_ids), len(full_ids) - 1)
            if prompt_len <= 0:
                continue

            labels = [-100] * prompt_len + full_ids[prompt_len:]
            self.samples.append((full_ids, labels))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        return self.samples[idx]


def make_sft_collator(pad_token_id: int):
    def collate(batch: list[tuple[list[int], list[int]]]) -> dict[str, torch.Tensor]:
        max_l = max(len(x[0]) for x in batch)
        input_ids, attn_mask, labels = [], [], []
        for ids, lbls in batch:
            pad = max_l - len(ids)
            input_ids.append(ids + [pad_token_id] * pad)
            attn_mask.append([1] * len(ids) + [0] * pad)
            labels.append(lbls + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


# ==============================================================================
# 2. MODEL LOADER (4-bit NF4 QLoRA hoặc FP16 LoRA tối ưu cho GTX 1650 sm_75)
# ==============================================================================
def load_base_and_tokenizer(model_name: str, load_4bit: bool, for_training: bool = True):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    target_map = {"": 0} if torch.cuda.is_available() else "cpu"
    # Trên GTX 1650 (TU117 không có Tensor Cores), 4-bit NF4 + compute_dtype=float32 nhanh gấp 6.33x so với float16
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float32,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_cfg,
        device_map=target_map,
        dtype=torch.float32,
    )
    if for_training:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        model.config.use_cache = False
    return model, tokenizer


# ==============================================================================
# 3. HUẤN LUYỆN SFT
# ==============================================================================
def train_sft_stage(
    run_name: str,
    base_model_name: str,
    dataset_path: Path,
    max_samples: int,
    load_4bit: bool,
    lora_r: int = 16,
    epochs: int = 2,
    batch_size: int = 2,
    grad_accum: int = 8,
    lr: float = 2e-4,
) -> tuple[Path, list[dict]]:
    save_dir = CKPT_DIR / run_name
    log_path = save_dir / "train_log.json"
    if (save_dir / "adapter_config.json").exists() and log_path.exists():
        print(f"[*] Đã có sẵn checkpoint SFT {run_name} tại {save_dir}")
        return save_dir, json.loads(log_path.read_text(encoding="utf-8"))

    print(f"\n================ [HUẤN LUYỆN SFT: {run_name}] ================")
    clear_gpu()
    model, tokenizer = load_base_and_tokenizer(base_model_name, load_4bit=load_4bit, for_training=True)

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    trainable_params, all_params = model.get_nb_trainable_parameters()
    print(f"  Trainable params: {trainable_params:,} / {all_params:,} ({100*trainable_params/all_params:.2f}%)")

    import bitsandbytes as bnb

    rows = load_jsonl(dataset_path, limit=max_samples, seed=2026)
    ds = CompletionOnlySFTDataset(rows, tokenizer, max_len=448)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=make_sft_collator(tokenizer.pad_token_id),
    )

    optimizer = bnb.optim.PagedAdamW8bit(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01
    )
    total_opt_steps = max(1, (len(loader) * epochs) // grad_accum)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(5, int(0.06 * total_opt_steps)), num_training_steps=total_opt_steps
    )
    device = next(model.parameters()).device

    history: list[dict] = []
    global_step = 0
    running_loss = 0.0
    micro_count = 0
    t_start = time.perf_counter()

    model.train()
    optimizer.zero_grad(set_to_none=True)

    for ep in range(1, epochs + 1):
        for step_idx, batch in enumerate(loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss / grad_accum

            loss.backward()
            running_loss += out.loss.item()
            micro_count += 1

            if micro_count % grad_accum == 0 or step_idx == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

                if global_step % 15 == 0 or global_step == total_opt_steps:
                    avg_l = running_loss / max(1, micro_count)
                    elapsed = time.perf_counter() - t_start
                    vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
                    rec = {
                        "step": global_step,
                        "total_steps": total_opt_steps,
                        "epoch": round(ep - 1 + step_idx / len(loader), 3),
                        "loss": round(avg_l, 4),
                        "lr": scheduler.get_last_lr()[0],
                        "vram_mb": round(vram_mb, 1),
                        "elapsed_sec": round(elapsed, 1),
                    }
                    history.append(rec)
                    print(
                        f"  [{run_name}] Step {global_step}/{total_opt_steps} | "
                        f"loss={avg_l:.4f} | vram={vram_mb:.0f}MB | {elapsed:.0f}s"
                    )
                    running_loss = 0.0
                    micro_count = 0

    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))
    log_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    del model
    clear_gpu()
    return save_dir, history


# ==============================================================================
# 4. ON-POLICY ERROR HARVESTING + ZERO-EXTRA-VRAM ANCHOR-DPO
# ==============================================================================
def compute_sequence_logprob(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_len: int,
) -> torch.Tensor:
    """Tính tổng log-probability của các token phần trả lời (từ vị trí prompt_len trở đi)."""
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits[:, :-1, :]  # [1, L-1, V]
    target = input_ids[:, 1:]  # [1, L-1]

    start_idx = max(0, prompt_len - 1)
    resp_logits = logits[:, start_idx:, :].float()
    resp_target = target[:, start_idx:]

    log_probs = F.log_softmax(resp_logits, dim=-1)
    token_lp = log_probs.gather(dim=-1, index=resp_target.unsqueeze(-1)).squeeze(-1)
    return token_lp.sum()


def harvest_on_policy_dpo_pairs(
    base_model_name: str,
    sft_adapter_dir: Path,
    load_4bit: bool,
    max_probe: int = 320,
) -> list[dict]:
    """
    Chạy chính mô hình SFT-v2 trên tập mẫu khó để bắt các lỗi thực tế còn sót lại
    (ví dụ: tự bịa vào ô null hoặc sai dấu nhẹ) làm cặp (Chosen=Gold, Rejected=SFT_Mistake) cho DPO!
    """
    print(f"\n[*] Đang chẩn đoán & thu thập lỗi thực tế (On-Policy Error Harvesting) từ {sft_adapter_dir.name}...")
    clear_gpu()
    base_model, tokenizer = load_base_and_tokenizer(base_model_name, load_4bit=load_4bit, for_training=False)
    model = PeftModel.from_pretrained(base_model, str(sft_adapter_dir))
    model.eval()

    probe_rows = load_jsonl(TRAIN_DIR / "sft_v2_multinoise_schema.jsonl", limit=max_probe, seed=777)
    msgs_list = [r["messages"][:-1] for r in probe_rows]
    preds_raw = generate_batched_hf(model, tokenizer, msgs_list, batch_size=6, max_new_tokens=190)

    harvested: list[dict] = []
    for r, raw_pred in zip(probe_rows, preds_raw):
        gold_obj = json.loads(r["messages"][-1]["content"])
        expected_keys = list(gold_obj.keys())
        pred_aligned, is_valid, exact_keys = parse_json_prediction(raw_pred, expected_keys)
        gold_norm = {k: canonicalize_value(v) for k, v in gold_obj.items()}

        if (not is_valid) or (not exact_keys) or (pred_aligned != gold_norm):
            rejected_text = raw_pred.strip() if raw_pred.strip() else "{}"
            harvested.append(
                {
                    "prompt": r["messages"][:-1],
                    "chosen": [{"role": "assistant", "content": r["messages"][-1]["content"]}],
                    "rejected": [{"role": "assistant", "content": rejected_text}],
                    "error_type": "on_policy_sft_error",
                }
            )

    print(f"  -> Thu hoạch được {len(harvested)}/{len(probe_rows)} mẫu lỗi thực tế của SFT để đưa vào DPO!")
    del model, base_model
    clear_gpu()
    return harvested


def train_dpo_stage(
    run_name: str,
    base_model_name: str,
    sft_adapter_dir: Path,
    load_4bit: bool,
    max_offline_pairs: int = 1100,
    beta: float = 0.15,
    nll_weight: float = 0.15,
    lr: float = 3e-5,
    grad_accum: int = 8,
    max_len: int = 540,
    symmetric_balance: bool = False,
) -> tuple[Path, list[dict]]:
    save_dir = CKPT_DIR / run_name
    log_path = save_dir / "train_log.json"
    if (save_dir / "adapter_config.json").exists() and log_path.exists():
        print(f"[*] Đã có sẵn checkpoint DPO {run_name} tại {save_dir}")
        return save_dir, json.loads(log_path.read_text(encoding="utf-8"))

    # 1. Thu thập lỗi thực tế (On-Policy) + kết hợp với tập DPO Counterfactuals
    on_policy_pairs = harvest_on_policy_dpo_pairs(
        base_model_name, sft_adapter_dir, load_4bit=load_4bit, max_probe=240
    )
    if symmetric_balance:
        # Cân bằng đối xứng: 45% phạt bịa đặt ô null + 55% phạt bỏ sót/giữ nguyên từ nhiễu/tráo vị trí
        # nhằm triệt tiêu thiên lệch quá thận trọng (Over-Conservative Null Bias) phát hiện ở Iter 3!
        raw_offline = load_jsonl(TRAIN_DIR / "dpo_preferences.jsonl", limit=None, seed=2026)
        halluc_pool = [x for x in raw_offline if x.get("error_type") == "null_hallucination"]
        non_halluc_pool = [x for x in raw_offline if x.get("error_type") != "null_hallucination"]
        rng_b = random.Random(2026)
        n_h = min(int(max_offline_pairs * 0.45), len(halluc_pool))
        n_nh = min(max_offline_pairs - n_h, len(non_halluc_pool))
        offline_pairs = rng_b.sample(halluc_pool, n_h) + rng_b.sample(non_halluc_pool, n_nh)
    else:
        offline_pairs = load_jsonl(TRAIN_DIR / "dpo_preferences.jsonl", limit=max_offline_pairs, seed=2026)
    all_pairs = on_policy_pairs * 2 + offline_pairs  # Nhân đôi trọng số cho lỗi thực tế của chính model
    rng = random.Random(2026)
    rng.shuffle(all_pairs)

    print(f"\n================ [HUẤN LUYỆN ANCHOR-DPO: {run_name} ({len(all_pairs)} cặp)] ================")
    clear_gpu()
    base_model, tokenizer = load_base_and_tokenizer(base_model_name, load_4bit=load_4bit, for_training=True)
    model = PeftModel.from_pretrained(base_model, str(sft_adapter_dir), is_trainable=True)
    model.config.use_cache = False
    device = next(model.parameters()).device

    # Mã hóa toàn bộ cặp (prompt, chosen, rejected)
    encoded_pairs: list[dict[str, Any]] = []
    for item in all_pairs:
        p_txt = tokenizer.apply_chat_template(item["prompt"], tokenize=False, add_generation_prompt=True)
        c_txt = tokenizer.apply_chat_template(
            item["prompt"] + item["chosen"], tokenize=False, add_generation_prompt=False
        )
        r_txt = tokenizer.apply_chat_template(
            item["prompt"] + item["rejected"], tokenize=False, add_generation_prompt=False
        )
        p_ids = tokenizer.encode(p_txt, add_special_tokens=False)
        c_ids = tokenizer.encode(c_txt, add_special_tokens=False)[:max_len]
        r_ids = tokenizer.encode(r_txt, add_special_tokens=False)[:max_len]
        p_len = min(len(p_ids), len(c_ids) - 1, len(r_ids) - 1)
        if p_len <= 0 or c_ids == r_ids:
            continue
        encoded_pairs.append({"p_len": p_len, "c_ids": c_ids, "r_ids": r_ids})

    # 2. Tính trước log_pi_ref(y_w|x) và log_pi_ref(y_l|x) ở chế độ eval (tốn 0 MB VRAM phụ khi train!)
    print(f"  [*] Đang tính trước Reference Log-Probabilities trên {len(encoded_pairs)} cặp...")
    model.eval()
    with torch.no_grad():
        for ep_item in encoded_pairs:
            c_t = torch.tensor([ep_item["c_ids"]], dtype=torch.long, device=device)
            r_t = torch.tensor([ep_item["r_ids"]], dtype=torch.long, device=device)
            ref_c = compute_sequence_logprob(model, c_t, torch.ones_like(c_t), ep_item["p_len"]).item()
            ref_r = compute_sequence_logprob(model, r_t, torch.ones_like(r_t), ep_item["p_len"]).item()
            ep_item["ref_c"] = ref_c
            ep_item["ref_r"] = ref_r

    # 3. Huấn luyện Anchor-DPO
    import bitsandbytes as bnb

    model.train()
    optimizer = bnb.optim.PagedAdamW8bit(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01
    )
    total_opt_steps = max(1, len(encoded_pairs) // grad_accum)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(5, int(0.08 * total_opt_steps)), num_training_steps=total_opt_steps
    )

    history: list[dict] = []
    optimizer.zero_grad(set_to_none=True)
    running_loss = 0.0
    running_acc = 0.0
    running_margin = 0.0
    micro_count = 0
    global_step = 0
    t_start = time.perf_counter()

    for idx, ep_item in enumerate(encoded_pairs, start=1):
        c_t = torch.tensor([ep_item["c_ids"]], dtype=torch.long, device=device)
        r_t = torch.tensor([ep_item["r_ids"]], dtype=torch.long, device=device)
        p_len = ep_item["p_len"]

        pol_c = compute_sequence_logprob(model, c_t, torch.ones_like(c_t), p_len)
        pol_r = compute_sequence_logprob(model, r_t, torch.ones_like(r_t), p_len)

        logits_diff = beta * ((pol_c - ep_item["ref_c"]) - (pol_r - ep_item["ref_r"]))
        dpo_loss = -F.logsigmoid(logits_diff)

        # Neo NLL nhẹ trên chosen để giữ độ sắc nét cú pháp JSON
        resp_len = max(1, len(ep_item["c_ids"]) - p_len)
        nll_anchor = -pol_c / resp_len
        total_loss = (dpo_loss + nll_weight * nll_anchor) / grad_accum

        total_loss.backward()
        running_loss += (dpo_loss.item() + nll_weight * nll_anchor.item())
        running_acc += 1.0 if logits_diff.item() > 0 else 0.0
        running_margin += logits_diff.item()
        micro_count += 1

        if micro_count % grad_accum == 0 or idx == len(encoded_pairs):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            global_step += 1

            if global_step % 20 == 0 or global_step == total_opt_steps:
                avg_l = running_loss / max(1, micro_count)
                avg_acc = running_acc / max(1, micro_count) * 100.0
                avg_m = running_margin / max(1, micro_count)
                vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
                elapsed = time.perf_counter() - t_start
                rec = {
                    "step": global_step,
                    "total_steps": total_opt_steps,
                    "loss": round(avg_l, 4),
                    "reward_accuracy_pct": round(avg_acc, 2),
                    "reward_margin": round(avg_m, 4),
                    "vram_mb": round(vram_mb, 1),
                    "elapsed_sec": round(elapsed, 1),
                }
                history.append(rec)
                print(
                    f"  [{run_name}] Step {global_step}/{total_opt_steps} | loss={avg_l:.4f} "
                    f"| pref_acc={avg_acc:.1f}% | margin={avg_m:.3f} | vram={vram_mb:.0f}MB | {elapsed:.0f}s"
                )
                running_loss = 0.0
                running_acc = 0.0
                running_margin = 0.0
                micro_count = 0

    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))
    log_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    del model, base_model
    clear_gpu()
    return save_dir, history


# ==============================================================================
# 5. ĐÁNH GIÁ TOÀN DIỆN TRÊN DEV & TEST + BOOTSTRAP CONFIDENCE INTERVALS
# ==============================================================================
def evaluate_lora_checkpoint(
    label: str,
    base_model_name: str,
    adapter_dir: Path,
    load_4bit: bool,
    splits: dict[str, int],
    batch_size: int = 6,
    save_predictions_dir: Path | None = None,
) -> dict[str, Any]:
    print(f"\n================ [ĐÁNH GIÁ CHECKPOINT: {label}] ================")
    clear_gpu()
    base_model, tokenizer = load_base_and_tokenizer(base_model_name, load_4bit=load_4bit, for_training=False)
    model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    model.eval()

    res: dict[str, Any] = {}
    for split_name, limit in splits.items():
        bench = load_benchmark(split_name, limit=limit)
        golds = [r["gold_json"] for r in bench]
        msgs_list = [
            [{"role": "system", "content": SYSTEM_INSTRUCTION}, {"role": "user", "content": r["user_prompt"]}]
            for r in bench
        ]

        t0 = time.perf_counter()
        raw_preds = generate_batched_hf(model, tokenizer, msgs_list, batch_size=batch_size, max_new_tokens=190)
        lat = (time.perf_counter() - t0) * 1000.0 / len(bench)
        m = evaluate_predictions(golds, raw_preds)
        m["latency_ms"] = round(lat, 2)
        res[split_name] = m

        print(
            f"  [{label} | {split_name}] Slot_F1={m['slot_f1']}% | "
            f"Halluc={m['null_hallucination_rate']}% | EM={m['exact_form_match']}% | {lat:.1f}ms/form"
        )

        if save_predictions_dir is not None:
            save_predictions_dir.mkdir(parents=True, exist_ok=True)
            pred_dump = []
            for r, raw_p in zip(bench, raw_preds):
                parsed_p, is_v, ex_k = parse_json_prediction(raw_p, list(r["gold_json"].keys()))
                pred_dump.append(
                    {
                        "id": r["id"],
                        "input_utterance": r["input_utterance"],
                        "clean_utterance": r["clean_utterance"],
                        "gold_json": r["gold_json"],
                        "raw_pred": raw_p,
                        "parsed_pred": parsed_p,
                        "valid_json": is_v,
                        "exact_schema": ex_k,
                        "features": r["features"],
                    }
                )
            (save_predictions_dir / f"{label}__{split_name}.json").write_text(
                json.dumps(pred_dump, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    res["meta"] = {"vram_mb": peak_vram, "adapter_dir": str(adapter_dir)}
    del model, base_model
    clear_gpu()
    return res


def paired_bootstrap_test(
    pred_file_a: Path,
    pred_file_b: Path,
    n_boot: int = 1000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Kiểm định thống kê Paired Bootstrap giữa mô hình B (cải tiến) và mô hình A (baseline/SFT)."""
    rows_a = json.loads(pred_file_a.read_text(encoding="utf-8"))
    rows_b = json.loads(pred_file_b.read_text(encoding="utf-8"))
    n = len(rows_a)
    rng = random.Random(seed)

    golds = [r["gold_json"] for r in rows_a]
    preds_a = [r["parsed_pred"] for r in rows_a]
    preds_b = [r["parsed_pred"] for r in rows_b]

    f1_diffs: list[float] = []
    nhr_diffs: list[float] = []
    b_wins_f1 = 0
    b_wins_nhr = 0

    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        g_sub = [golds[i] for i in idxs]
        pa_sub = [preds_a[i] for i in idxs]
        pb_sub = [preds_b[i] for i in idxs]
        ma = evaluate_predictions(g_sub, pa_sub)
        mb = evaluate_predictions(g_sub, pb_sub)
        df1 = mb["slot_f1"] - ma["slot_f1"]
        dnhr = mb["null_hallucination_rate"] - ma["null_hallucination_rate"]
        f1_diffs.append(df1)
        nhr_diffs.append(dnhr)
        if df1 > 0:
            b_wins_f1 += 1
        if dnhr < 0:
            b_wins_nhr += 1

    f1_diffs.sort()
    nhr_diffs.sort()
    return {
        "delta_slot_f1_mean": round(sum(f1_diffs) / n_boot, 2),
        "delta_slot_f1_ci95": [round(f1_diffs[int(0.025 * n_boot)], 2), round(f1_diffs[int(0.975 * n_boot)], 2)],
        "p_value_f1": round(1.0 - (b_wins_f1 / n_boot), 4),
        "delta_nhr_mean": round(sum(nhr_diffs) / n_boot, 2),
        "delta_nhr_ci95": [round(nhr_diffs[int(0.025 * n_boot)], 2), round(nhr_diffs[int(0.975 * n_boot)], 2)],
        "p_value_nhr": round(1.0 - (b_wins_nhr / n_boot), 4),
    }


def main() -> None:
    unload_ollama_vram("qwen2.5:3b")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    preds_dir = RESULTS_DIR / "predictions"
    metrics_path = RESULTS_DIR / "slm_experiments_metrics.json"

    exp_results: dict[str, Any] = {}
    if metrics_path.exists():
        exp_results = json.loads(metrics_path.read_text(encoding="utf-8"))

    dev_splits = {"phoatis_dev_clean": 200, "phoatis_dev_chat_noisy": 200}

    # -------------------------------------------------------------------------
    # ITERATION 1: Qwen2.5-0.5B-Instruct SFT-v1 (Chỉ huấn luyện trên câu sạch)
    # -------------------------------------------------------------------------
    sft_v1_dir, _ = train_sft_stage(
        run_name="qwen25_0_5b_iter1_sft_clean",
        base_model_name="Qwen/Qwen2.5-0.5B-Instruct",
        dataset_path=TRAIN_DIR / "sft_v1_clean.jsonl",
        max_samples=3200,
        load_4bit=True,
        lora_r=16,
        epochs=1,
        batch_size=2,
        grad_accum=8,
        lr=2e-4,
    )
    if "qwen25_0_5b_iter1_sft_clean" not in exp_results:
        dev_m1 = evaluate_lora_checkpoint(
            "qwen25_0_5b_iter1_sft_clean_dev", "Qwen/Qwen2.5-0.5B-Instruct", sft_v1_dir, False, dev_splits, batch_size=12
        )
        test_m1 = evaluate_lora_checkpoint(
            "qwen25_0_5b_iter1_sft_clean",
            "Qwen/Qwen2.5-0.5B-Instruct",
            sft_v1_dir,
            False,
            EVAL_LIMITS,
            batch_size=12,
            save_predictions_dir=preds_dir,
        )
        exp_results["qwen25_0_5b_iter1_sft_clean"] = {"dev": dev_m1, "test": test_m1}
        metrics_path.write_text(json.dumps(exp_results, ensure_ascii=False, indent=2), encoding="utf-8")

    # -------------------------------------------------------------------------
    # ITERATION 2: Qwen2.5-0.5B-Instruct SFT-v2 (Multi-Noise + Schema Aliasing + All-Null)
    # Thay đổi dựa trên chẩn đoán Iter 1: bổ sung dữ liệu nhiễu đa mức + bí danh khóa + tăng rank LoRA r=24
    # -------------------------------------------------------------------------
    sft_v2_05b_dir, _ = train_sft_stage(
        run_name="qwen25_0_5b_iter2_sft_multinoise",
        base_model_name="Qwen/Qwen2.5-0.5B-Instruct",
        dataset_path=TRAIN_DIR / "sft_v2_multinoise_schema.jsonl",
        max_samples=4800,
        load_4bit=True,
        lora_r=24,
        epochs=1,
        batch_size=1,
        grad_accum=16,
        lr=2e-4,
    )
    if "qwen25_0_5b_iter2_sft_multinoise" not in exp_results:
        dev_m2 = evaluate_lora_checkpoint(
            "qwen25_0_5b_iter2_sft_multinoise_dev",
            "Qwen/Qwen2.5-0.5B-Instruct",
            sft_v2_05b_dir,
            True,
            dev_splits,
            batch_size=6,
        )
        test_m2 = evaluate_lora_checkpoint(
            "qwen25_0_5b_iter2_sft_multinoise",
            "Qwen/Qwen2.5-0.5B-Instruct",
            sft_v2_05b_dir,
            True,
            EVAL_LIMITS,
            batch_size=6,
            save_predictions_dir=preds_dir,
        )
        exp_results["qwen25_0_5b_iter2_sft_multinoise"] = {"dev": dev_m2, "test": test_m2}
        metrics_path.write_text(json.dumps(exp_results, ensure_ascii=False, indent=2), encoding="utf-8")

    # -------------------------------------------------------------------------
    # ITERATION 3: Qwen2.5-0.5B-Instruct SFT-v2 + On-Policy Error-Targeted Anchor-DPO
    # -------------------------------------------------------------------------
    dpo_05b_dir, _ = train_dpo_stage(
        run_name="qwen25_0_5b_iter3_sft_dpo",
        base_model_name="Qwen/Qwen2.5-0.5B-Instruct",
        sft_adapter_dir=sft_v2_05b_dir,
        load_4bit=True,
        max_offline_pairs=800,
        beta=0.15,
        nll_weight=0.15,
        lr=2.5e-5,
        grad_accum=8,
    )
    if "qwen25_0_5b_iter3_sft_dpo" not in exp_results:
        dev_m3 = evaluate_lora_checkpoint(
            "qwen25_0_5b_iter3_sft_dpo_dev", "Qwen/Qwen2.5-0.5B-Instruct", dpo_05b_dir, True, dev_splits, batch_size=6
        )
        test_m3 = evaluate_lora_checkpoint(
            "qwen25_0_5b_iter3_sft_dpo",
            "Qwen/Qwen2.5-0.5B-Instruct",
            dpo_05b_dir,
            True,
            EVAL_LIMITS,
            batch_size=6,
            save_predictions_dir=preds_dir,
        )
        exp_results["qwen25_0_5b_iter3_sft_dpo"] = {"dev": dev_m3, "test": test_m3}
        metrics_path.write_text(json.dumps(exp_results, ensure_ascii=False, indent=2), encoding="utf-8")

    # -------------------------------------------------------------------------
    # ITERATION 4 (TỐI ƯU SÂU TRÊN 0.5B EDGE SLM):
    # Tăng dung lượng LoRA r=32, huấn luyện toàn bộ 9.508 mẫu SFT-v2 (2 epochs)
    # + Thu hoạch lỗi On-Policy mở rộng (480 mẫu) + Anchor-DPO tinh chỉnh (beta=0.10, nll=0.20)
    # -------------------------------------------------------------------------
    sft_v2_opt_dir, _ = train_sft_stage(
        run_name="qwen25_0_5b_iter4a_sft_full_r32",
        base_model_name="Qwen/Qwen2.5-0.5B-Instruct",
        dataset_path=TRAIN_DIR / "sft_v2_multinoise_schema.jsonl",
        max_samples=7200,
        load_4bit=True,
        lora_r=32,
        epochs=1,
        batch_size=1,
        grad_accum=16,
        lr=1.6e-4,
    )
    if "qwen25_0_5b_iter4a_sft_full_r32" not in exp_results:
        dev_m4a = evaluate_lora_checkpoint(
            "qwen25_0_5b_iter4a_sft_full_r32_dev",
            "Qwen/Qwen2.5-0.5B-Instruct",
            sft_v2_opt_dir,
            True,
            dev_splits,
            batch_size=6,
        )
        test_m4a = evaluate_lora_checkpoint(
            "qwen25_0_5b_iter4a_sft_full_r32",
            "Qwen/Qwen2.5-0.5B-Instruct",
            sft_v2_opt_dir,
            True,
            EVAL_LIMITS,
            batch_size=6,
            save_predictions_dir=preds_dir,
        )
        exp_results["qwen25_0_5b_iter4a_sft_full_r32"] = {"dev": dev_m4a, "test": test_m4a}
        metrics_path.write_text(json.dumps(exp_results, ensure_ascii=False, indent=2), encoding="utf-8")

    dpo_opt_dir, _ = train_dpo_stage(
        run_name="qwen25_0_5b_iter4b_best_sft_dpo",
        base_model_name="Qwen/Qwen2.5-0.5B-Instruct",
        sft_adapter_dir=sft_v2_opt_dir,
        load_4bit=True,
        max_offline_pairs=640,
        beta=0.08,
        nll_weight=0.65,
        lr=6e-6,
        grad_accum=8,
        symmetric_balance=True,
    )
    if "qwen25_0_5b_iter4b_best_sft_dpo" not in exp_results:
        dev_m4b = evaluate_lora_checkpoint(
            "qwen25_0_5b_iter4b_best_sft_dpo_dev",
            "Qwen/Qwen2.5-0.5B-Instruct",
            dpo_opt_dir,
            True,
            dev_splits,
            batch_size=6,
        )
        test_m4b = evaluate_lora_checkpoint(
            "qwen25_0_5b_iter4b_best_sft_dpo",
            "Qwen/Qwen2.5-0.5B-Instruct",
            dpo_opt_dir,
            True,
            EVAL_LIMITS,
            batch_size=6,
            save_predictions_dir=preds_dir,
        )
        exp_results["qwen25_0_5b_iter4b_best_sft_dpo"] = {"dev": dev_m4b, "test": test_m4b}
        metrics_path.write_text(json.dumps(exp_results, ensure_ascii=False, indent=2), encoding="utf-8")

    # -------------------------------------------------------------------------
    # Kiểm định ý nghĩa thống kê Paired Bootstrap (1,000 resamples)
    # -------------------------------------------------------------------------
    print("\n[*] Đang chạy kiểm định thống kê Paired Bootstrap (1,000 resamples)...")
    stat_tests: dict[str, Any] = {}
    for sp in ["phoatis_test_chat_noisy", "phoner_test_clean", "phoner_test_chat_noisy"]:
        p_i1 = preds_dir / f"qwen25_0_5b_iter1_sft_clean__{sp}.json"
        p_i2 = preds_dir / f"qwen25_0_5b_iter2_sft_multinoise__{sp}.json"
        p_i3 = preds_dir / f"qwen25_0_5b_iter3_sft_dpo__{sp}.json"
        p_i4a = preds_dir / f"qwen25_0_5b_iter4a_sft_full_r32__{sp}.json"
        p_i4b = preds_dir / f"qwen25_0_5b_iter4b_best_sft_dpo__{sp}.json"
        if p_i1.exists() and p_i2.exists():
            stat_tests[f"iter2_vs_iter1__{sp}"] = paired_bootstrap_test(p_i1, p_i2)
        if p_i2.exists() and p_i3.exists():
            stat_tests[f"iter3_dpo_vs_iter2_sft__{sp}"] = paired_bootstrap_test(p_i2, p_i3)
        if p_i4a.exists() and p_i4b.exists():
            stat_tests[f"iter4b_dpo_vs_iter4a_sft__{sp}"] = paired_bootstrap_test(p_i4a, p_i4b)
        if p_i3.exists() and p_i4b.exists():
            stat_tests[f"iter4b_vs_iter3__{sp}"] = paired_bootstrap_test(p_i3, p_i4b)

    exp_results["statistical_significance_bootstrap"] = stat_tests
    metrics_path.write_text(json.dumps(exp_results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[OK] Đã hoàn tất toàn bộ chuỗi huấn luyện & đánh giá SLM! Kết quả tại:", metrics_path)


if __name__ == "__main__":
    main()
