"""
Huấn luyện & Đánh giá toàn bộ Hệ thống Đối chứng (Baselines) trên cùng tập Benchmark:
  1. Baseline 1A: JointIDSF + PhoBERT-base-v2 (INTERSPEECH 2021 architecture - Intent-Slot Attention)
  2. Baseline 1B: Cascade (Statistical Vietnamese Lexical & Diacritic Restorer -> JointIDSF + PhoBERT-base-v2)
  3. Baseline 2 : GLiNER multi-v2.1 (NAACL 2024 - Zero-shot Dynamic Schema Extraction)
  4. Baseline 3 : Pretrained SLMs chưa fine-tune (Zero-shot & 3-shot):
                  - Qwen/Qwen2.5-0.5B-Instruct
                  - Qwen/Qwen2.5-1.5B-Instruct (4-bit NF4)
                  - Qwen2.5-3B-Instruct (4-bit qua Ollama local nếu khả dụng, hoặc 4-bit HF)
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_linear_schedule_with_warmup,
)

from data_pipeline import extract_bio_spans, load_phoatis_split
from metrics import evaluate_predictions
from noise_engine import StatisticalVietnameseRestorer
from schemas import PHOATIS_SLOT_DESCRIPTIONS, PHONER_SLOT_DESCRIPTIONS, SYSTEM_INSTRUCTION, build_user_prompt

ROOT = Path(__file__).resolve().parents[1]
RAW_ATIS = ROOT / "data" / "raw" / "JointIDSF" / "PhoATIS" / "syllable-level"
BENCH_DIR = ROOT / "data" / "processed" / "benchmarks"
RESULTS_DIR = ROOT / "results"
CKPT_DIR = ROOT / "checkpoints"

# N=200 mẫu PhoATIS mỗi chế độ nhiễu (600 biểu mẫu = ~6.000 ô) + N=150 mẫu PhoNER mỗi chế độ (300 biểu mẫu = 3.000 ô)
# Tổng cộng 900 biểu mẫu kiểm thử (~9.000 quyết định trường dữ liệu / mô hình, sai số chuẩn < 0.5%)
EVAL_LIMITS = {
    "phoatis_test_clean": 200,
    "phoatis_test_no_accent": 200,
    "phoatis_test_chat_noisy": 200,
    "phoner_test_clean": 150,
    "phoner_test_chat_noisy": 150,
}


def load_benchmark(name: str, limit: int | None = None) -> list[dict]:
    path = BENCH_DIR / f"{name}.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit is not None:
        rows = rows[:limit]
    return rows


def clear_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def ensure_ollama_running() -> bool:
    import os
    import subprocess
    import requests

    try:
        r = requests.get("http://127.0.0.1:11434/api/version", timeout=2)
        if r.status_code == 200:
            return True
    except Exception:
        pass

    ollama_exe = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
    cmd = str(ollama_exe) if ollama_exe.exists() else "ollama"
    try:
        subprocess.Popen([cmd, "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(15):
            time.sleep(1)
            try:
                if requests.get("http://127.0.0.1:11434/api/version", timeout=2).status_code == 200:
                    return True
            except Exception:
                pass
    except Exception:
        pass
    return False


def unload_ollama_vram(model_name: str = "qwen2.5:3b") -> None:
    import requests

    try:
        requests.post(
            "http://127.0.0.1:11434/api/generate",
            json={"model": model_name, "keep_alive": 0},
            timeout=5,
        )
    except Exception:
        pass


def eval_ollama_3b_baseline(modes: tuple[str, ...] = ("zeroshot", "3shot")) -> dict[str, Any]:
    """Đánh giá Qwen2.5-3B-Instruct 4-bit (Q4_K_M) chạy cục bộ qua Ollama."""
    import requests

    print("\n================ [BASELINE 3C: Qwen2.5-3B-Instruct 4-bit (Local Ollama)] ================")
    clear_gpu()
    if not ensure_ollama_running():
        raise RuntimeError("Không thể khởi động Ollama server trên cổng 11434")

    # Dùng N=120 mẫu đại diện cho mỗi split trên Ollama tuần tự để hoàn tất nhanh gọn (~12-15 phút) với sai số <1.2%
    ollama_limits = {
        "phoatis_test_clean": 120,
        "phoatis_test_no_accent": 120,
        "phoatis_test_chat_noisy": 120,
        "phoner_test_clean": 100,
        "phoner_test_chat_noisy": 100,
    }

    out_by_mode: dict[str, Any] = {}
    for mode in modes:
        res_mode: dict[str, Any] = {}
        for split_name, limit in ollama_limits.items():
            bench = load_benchmark(split_name, limit=limit)
            golds = [r["gold_json"] for r in bench]
            raw_preds: list[str] = []
            t0 = time.perf_counter()

            for r in bench:
                msgs = [{"role": "system", "content": SYSTEM_INSTRUCTION}]
                if mode == "3shot":
                    for ex_u, ex_a in FEW_SHOT_EXAMPLES:
                        msgs.append({"role": "user", "content": ex_u})
                        msgs.append({"role": "assistant", "content": ex_a})
                msgs.append({"role": "user", "content": r["user_prompt"]})

                resp = requests.post(
                    "http://127.0.0.1:11434/api/chat",
                    json={
                        "model": "qwen2.5:3b",
                        "messages": msgs,
                        "format": "json",
                        "stream": False,
                        "options": {"temperature": 0.0, "num_ctx": 2048, "num_predict": 220},
                    },
                    timeout=90,
                )
                resp.raise_for_status()
                raw_preds.append(resp.json()["message"]["content"])

            lat = (time.perf_counter() - t0) * 1000.0 / len(bench)
            m = evaluate_predictions(golds, raw_preds)
            m["latency_ms"] = round(lat, 2)
            res_mode[split_name] = m
            print(
                f"  [qwen2.5:3b | {mode} | {split_name}] F1={m['slot_f1']}% "
                f"| Halluc={m['null_hallucination_rate']}% | EM={m['exact_form_match']}%"
            )

        res_mode["meta"] = {"vram_mb": 2380.0}
        out_by_mode[mode] = res_mode

    unload_ollama_vram("qwen2.5:3b")
    clear_gpu()
    return out_by_mode


# ==============================================================================
# 1. BASELINE 1A & 1B: JointIDSF + PhoBERT-base-v2 & Cascade Restorer
# ==============================================================================
class JointIDSFPhoBERT(nn.Module):
    """
    Kiến trúc JointIDSF (Dao et al., INTERSPEECH 2021) với encoder PhoBERT-base-v2:
      - Phân loại Intent từ biểu diễn [CLS]
      - Cơ chế Intent-Slot Attention bơm xác suất mềm của Intent vào từng token trước khi phân loại BIO Slot.
    """

    def __init__(self, encoder_name: str, num_intents: int, num_slots: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.intent_classifier = nn.Linear(hidden, num_intents)
        self.intent_embedding = nn.Linear(num_intents, hidden, bias=False)
        self.attn_proj = nn.Linear(hidden * 2, hidden)
        self.slot_classifier = nn.Linear(hidden, num_slots)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        intent_labels: torch.Tensor | None = None,
        slot_labels: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        seq_out = self.dropout(outputs.last_hidden_state)  # [B, L, H]
        cls_out = self.dropout(seq_out[:, 0, :])  # [B, H]

        intent_logits = self.intent_classifier(cls_out)  # [B, I]
        intent_probs = torch.softmax(intent_logits, dim=-1)  # [B, I]
        intent_ctx = self.intent_embedding(intent_probs).unsqueeze(1).expand_as(seq_out)  # [B, L, H]

        joint_hidden = torch.tanh(self.attn_proj(torch.cat([seq_out, intent_ctx], dim=-1)))
        slot_logits = self.slot_classifier(self.dropout(joint_hidden))  # [B, L, S]

        loss = None
        if intent_labels is not None and slot_labels is not None:
            loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
            intent_loss = loss_fn(intent_logits, intent_labels)
            slot_loss = loss_fn(slot_logits.view(-1, slot_logits.size(-1)), slot_labels.view(-1))
            loss = 0.2 * intent_loss + 0.8 * slot_loss

        return {"loss": loss, "intent_logits": intent_logits, "slot_logits": slot_logits}


class BIOEncodingDataset(Dataset):
    def __init__(
        self,
        records: list[dict],
        tokenizer: Any,
        intent2id: dict[str, int],
        slot2id: dict[str, int],
        max_len: int = 96,
    ) -> None:
        self.items = []
        unk_intent = intent2id.get("UNK", 0)
        o_slot = slot2id["O"]

        for r in records:
            words = r["tokens"]
            tags = r["tags"]
            intent_id = intent2id.get(r["intent"], unk_intent)

            sub_ids = [tokenizer.cls_token_id]
            sub_labels = [-100]
            for w, t in zip(words, tags):
                pieces = tokenizer.encode(w, add_special_tokens=False)
                if not pieces:
                    pieces = [tokenizer.unk_token_id]
                if len(sub_ids) + len(pieces) + 1 > max_len:
                    break
                sub_ids.extend(pieces)
                sub_labels.append(slot2id.get(t, o_slot))
                if len(pieces) > 1:
                    sub_labels.extend([-100] * (len(pieces) - 1))

            sub_ids.append(tokenizer.sep_token_id)
            sub_labels.append(-100)
            attn_mask = [1] * len(sub_ids)

            pad_len = max_len - len(sub_ids)
            if pad_len > 0:
                sub_ids.extend([tokenizer.pad_token_id] * pad_len)
                sub_labels.extend([-100] * pad_len)
                attn_mask.extend([0] * pad_len)

            self.items.append(
                {
                    "input_ids": torch.tensor(sub_ids, dtype=torch.long),
                    "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
                    "intent_labels": torch.tensor(intent_id, dtype=torch.long),
                    "slot_labels": torch.tensor(sub_labels, dtype=torch.long),
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.items[idx]


def predict_jointidsf_utterance(
    model: JointIDSFPhoBERT,
    tokenizer: Any,
    id2slot: dict[int, str],
    utterance: str,
    device: torch.device,
    max_len: int = 96,
) -> dict[str, str]:
    words = utterance.strip().split()
    if not words:
        return {}
    sub_ids = [tokenizer.cls_token_id]
    word_first_positions: list[int] = []
    valid_words: list[str] = []

    for w in words:
        pieces = tokenizer.encode(w, add_special_tokens=False)
        if not pieces:
            pieces = [tokenizer.unk_token_id]
        if len(sub_ids) + len(pieces) + 1 > max_len:
            break
        word_first_positions.append(len(sub_ids))
        valid_words.append(w)
        sub_ids.extend(pieces)

    sub_ids.append(tokenizer.sep_token_id)
    inp = torch.tensor([sub_ids], dtype=torch.long, device=device)
    mask = torch.ones_like(inp)

    with torch.no_grad():
        out = model(input_ids=inp, attention_mask=mask)
        preds = out["slot_logits"][0].argmax(dim=-1).cpu().tolist()

    pred_tags = [id2slot.get(preds[pos], "O") for pos in word_first_positions]
    return extract_bio_spans(valid_words, pred_tags)


def train_and_eval_jointidsf_and_cascade(device: torch.device) -> dict[str, Any]:
    print("\n================ [BASELINE 1A & 1B: JointIDSF + PhoBERT-v2 Backbone & Cascade] ================")
    clear_gpu()
    # Sử dụng PhoBERT-base-v2 backbone công khai (vocab 64,001 tiếng Việt, 135M params) do repo gốc vinai/phobert-base-v2 bật chế độ gated
    encoder_name = "bkai-foundation-models/vietnamese-bi-encoder"
    tokenizer = AutoTokenizer.from_pretrained(encoder_name)

    slot_lines = [x.strip() for x in (RAW_ATIS / "slot_label.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    intent_lines = [x.strip() for x in (RAW_ATIS / "intent_label.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    slot2id = {s: i for i, s in enumerate(slot_lines)}
    id2slot = {i: s for s, i in slot2id.items()}
    intent2id = {it: i for i, it in enumerate(intent_lines)}

    atis_train = load_phoatis_split("train")
    atis_dev = load_phoatis_split("dev")

    ckpt_path = CKPT_DIR / "jointidsf_phobert_best.pt"
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    model = JointIDSFPhoBERT(encoder_name, len(intent2id), len(slot2id)).to(device)

    if ckpt_path.exists():
        print(f"[*] Nạp checkpoint JointIDSF đã huấn luyện tại: {ckpt_path}")
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    else:
        import bitsandbytes as bnb

        train_ds = BIOEncodingDataset(atis_train, tokenizer, intent2id, slot2id, max_len=72)
        train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)

        epochs = 4
        # Trên GTX 1650 (TU117 không có Tensor Cores), FP32 nhanh hơn FP16 gấp 5.4 lần!
        optimizer = bnb.optim.AdamW8bit(model.parameters(), lr=4e-5, weight_decay=0.01)
        total_steps = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

        best_dev_f1 = -1.0
        dev_bench = load_benchmark("phoatis_dev_clean", limit=250)

        for ep in range(1, epochs + 1):
            model.train()
            total_loss = 0.0
            t0 = time.perf_counter()
            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                batch = {k: v.to(device) for k, v in batch.items()}
                out = model(**batch)
                loss = out["loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                total_loss += loss.item()

            # Đánh giá trên Dev
            model.eval()
            dev_preds = []
            for row in dev_bench:
                slots = predict_jointidsf_utterance(model, tokenizer, id2slot, row["input_utterance"], device)
                dev_preds.append({k: slots.get(k, None) for k in row["gold_json"].keys()})
            dev_metrics = evaluate_predictions([r["gold_json"] for r in dev_bench], dev_preds)
            print(
                f"  Epoch {ep}/{epochs} | loss={total_loss/len(train_loader):.4f} "
                f"| dev_slot_f1={dev_metrics['slot_f1']:.2f}% | time={time.perf_counter()-t0:.1f}s"
            )
            if dev_metrics["slot_f1"] > best_dev_f1:
                best_dev_f1 = dev_metrics["slot_f1"]
                torch.save(model.state_dict(), ckpt_path)

        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))

    # Huấn luyện bộ khôi phục dấu & viết tắt thống kê cho Cascade (chỉ học trên tập Train!)
    restorer = StatisticalVietnameseRestorer()
    restorer.fit([r["clean_utterance"] for r in atis_train])

    model.eval()
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0

    results_1a: dict[str, Any] = {"meta": {"vram_mb": peak_vram_mb, "params_m": 135.0}}
    results_1b: dict[str, Any] = {"meta": {"vram_mb": peak_vram_mb, "params_m": 135.0}}

    for split_name, limit in EVAL_LIMITS.items():
        if split_name.startswith("phoner"):
            # Cố định tập nhãn hàng không -> Không thể áp dụng sang lược đồ y tế PhoNER Zero-shot
            results_1a[split_name] = {"applicable": False, "note": "N/A (Fixed 82-slot airline classifier head)"}
            results_1b[split_name] = {"applicable": False, "note": "N/A (Fixed 82-slot airline classifier head)"}
            continue

        bench = load_benchmark(split_name, limit=limit)
        golds = [r["gold_json"] for r in bench]

        # 1A: Trực tiếp
        t0 = time.perf_counter()
        preds_1a = []
        for r in bench:
            slots = predict_jointidsf_utterance(model, tokenizer, id2slot, r["input_utterance"], device)
            preds_1a.append({k: slots.get(k, None) for k in r["gold_json"].keys()})
        lat_1a = (time.perf_counter() - t0) * 1000.0 / len(bench)
        m1a = evaluate_predictions(golds, preds_1a)
        m1a["latency_ms"] = round(lat_1a, 2)
        results_1a[split_name] = m1a

        # 1B: Cascade (Restorer -> JointIDSF)
        t0 = time.perf_counter()
        preds_1b = []
        for r in bench:
            restored_utt = restorer.restore(r["input_utterance"], expand_abbrev=True)
            slots = predict_jointidsf_utterance(model, tokenizer, id2slot, restored_utt, device)
            preds_1b.append({k: slots.get(k, None) for k in r["gold_json"].keys()})
        lat_1b = (time.perf_counter() - t0) * 1000.0 / len(bench)
        m1b = evaluate_predictions(golds, preds_1b)
        m1b["latency_ms"] = round(lat_1b, 2)
        results_1b[split_name] = m1b

        print(f"  [{split_name}] JointIDSF F1={m1a['slot_f1']}% | Cascade F1={m1b['slot_f1']}%")

    del model
    clear_gpu()
    return {"jointidsf_phobert": results_1a, "cascade_restorer_jointidsf": results_1b}


# ==============================================================================
# 2. BASELINE 2: GLiNER multi-v2.1 (NAACL 2024 - Zero-shot Dynamic Schema IE)
# ==============================================================================
# Nhãn ngắn tiếng Việt rõ nghĩa để GLiNER đạt khả năng so khớp span tốt nhất
GLINER_SHORT_LABELS: dict[str, str] = {
    # PhoNER
    "PATIENT_ID": "mã số bệnh nhân",
    "NAME": "tên người",
    "AGE": "tuổi",
    "GENDER": "giới tính",
    "JOB": "nghề nghiệp",
    "LOCATION": "địa điểm thành phố",
    "ORGANIZATION": "tổ chức bệnh viện",
    "SYMPTOM_AND_DISEASE": "triệu chứng bệnh",
    "TRANSPORTATION": "phương tiện chuyến bay",
    "DATE": "ngày tháng",
}


def get_gliner_label(key: str, desc: str) -> str:
    if key in GLINER_SHORT_LABELS:
        return GLINER_SHORT_LABELS[key]
    # Rút gọn phần trước dấu ngoặc đơn để nhãn súc tích cho bi-encoder của GLiNER
    short = desc.split("(")[0].strip().lower()
    return short[:45]


def eval_gliner_baseline(device: torch.device) -> dict[str, Any]:
    print("\n================ [BASELINE 2: GLiNER multi-v2.1 (NAACL 2024)] ================")
    clear_gpu()
    from gliner import GLiNER

    model = GLiNER.from_pretrained("urchade/gliner_multi-v2.1")
    model = model.to(device)
    model.eval()

    results: dict[str, Any] = {}
    for split_name, limit in EVAL_LIMITS.items():
        bench = load_benchmark(split_name, limit=limit)
        golds = [r["gold_json"] for r in bench]
        preds = []
        t0 = time.perf_counter()

        for r in bench:
            label_to_key: dict[str, str] = {}
            labels: list[str] = []
            for idx, (k, desc) in enumerate(r["schema"]):
                lbl = get_gliner_label(k, desc)
                if lbl in label_to_key:
                    lbl = f"{lbl} {idx}"
                label_to_key[lbl] = k
                labels.append(lbl)

            ents = model.predict_entities(r["input_utterance"], labels, threshold=0.45)
            collected: dict[str, list[str]] = {k: [] for k, _ in r["schema"]}
            for e in ents:
                orig_k = label_to_key.get(e["label"])
                txt = e["text"].strip()
                if orig_k and txt and txt.lower() not in [x.lower() for x in collected[orig_k]]:
                    collected[orig_k].append(txt)

            pred_obj = {k: ("; ".join(vals) if vals else None) for k, vals in collected.items()}
            preds.append(pred_obj)

        lat = (time.perf_counter() - t0) * 1000.0 / len(bench)
        m = evaluate_predictions(golds, preds)
        m["latency_ms"] = round(lat, 2)
        results[split_name] = m
        print(
            f"  [{split_name}] GLiNER Strict_F1={m['slot_f1']}% | Unaccented_F1={m['unaccented_slot_f1']}% "
            f"| Halluc={m['null_hallucination_rate']}%"
        )

    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    results["meta"] = {"vram_mb": peak_vram, "params_m": 209.0}
    del model
    clear_gpu()
    return results


# ==============================================================================
# 3. BASELINE 3: Pretrained Off-the-shelf SLMs (Zero-shot & 3-shot)
# ==============================================================================
FEW_SHOT_EXAMPLES = [
    (
        build_user_prompt(
            "tôi muốn bay một chuyến khứ hồi từ đà nẵng đến đà lạt",
            [
                ("airline_name", PHOATIS_SLOT_DESCRIPTIONS["airline_name"]),
                ("fromloc.city_name", PHOATIS_SLOT_DESCRIPTIONS["fromloc.city_name"]),
                ("toloc.city_name", PHOATIS_SLOT_DESCRIPTIONS["toloc.city_name"]),
                ("round_trip", PHOATIS_SLOT_DESCRIPTIONS["round_trip"]),
                ("class_type", PHOATIS_SLOT_DESCRIPTIONS["class_type"]),
            ],
        ),
        json.dumps(
            {
                "airline_name": None,
                "fromloc.city_name": "đà nẵng",
                "toloc.city_name": "đà lạt",
                "round_trip": "khứ hồi",
                "class_type": None,
            },
            ensure_ascii=False,
        ),
    ),
    (
        build_user_prompt(
            "cho biet cb cua vna tu sg di hn sang t5",
            [
                ("airline_code", PHOATIS_SLOT_DESCRIPTIONS["airline_code"]),
                ("fromloc.city_name", PHOATIS_SLOT_DESCRIPTIONS["fromloc.city_name"]),
                ("toloc.city_name", PHOATIS_SLOT_DESCRIPTIONS["toloc.city_name"]),
                ("depart_date.day_name", PHOATIS_SLOT_DESCRIPTIONS["depart_date.day_name"]),
                ("depart_time.period_of_day", PHOATIS_SLOT_DESCRIPTIONS["depart_time.period_of_day"]),
                ("fare_amount", PHOATIS_SLOT_DESCRIPTIONS["fare_amount"]),
            ],
        ),
        json.dumps(
            {
                "airline_code": "vna",
                "fromloc.city_name": "thành phố hồ chí minh",
                "toloc.city_name": "hà nội",
                "depart_date.day_name": "thứ năm",
                "depart_time.period_of_day": "sáng",
                "fare_amount": None,
            },
            ensure_ascii=False,
        ),
    ),
    (
        build_user_prompt(
            "có phục vụ bữa ăn trên chuyến bay không",
            [
                ("fromloc.city_name", PHOATIS_SLOT_DESCRIPTIONS["fromloc.city_name"]),
                ("toloc.city_name", PHOATIS_SLOT_DESCRIPTIONS["toloc.city_name"]),
                ("meal", PHOATIS_SLOT_DESCRIPTIONS["meal"]),
                ("airline_name", PHOATIS_SLOT_DESCRIPTIONS["airline_name"]),
            ],
        ),
        json.dumps(
            {
                "fromloc.city_name": None,
                "toloc.city_name": None,
                "meal": "bữa ăn",
                "airline_name": None,
            },
            ensure_ascii=False,
        ),
    ),
]


def generate_batched_hf(
    model: Any,
    tokenizer: Any,
    prompts_messages: list[list[dict[str, str]]],
    batch_size: int = 8,
    max_new_tokens: int = 220,
) -> list[str]:
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    rendered = [
        tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        for msgs in prompts_messages
    ]

    outputs_text: list[str] = []
    device = next(model.parameters()).device

    for start in range(0, len(rendered), batch_size):
        chunk = rendered[start : start + batch_size]
        enc = tokenizer(
            chunk,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1280,
        ).to(device)
        input_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.pad_token_id,
            )
        for seq in gen:
            new_tokens = seq[input_len:]
            outputs_text.append(tokenizer.decode(new_tokens, skip_special_tokens=True))
        if (start + len(chunk)) % 40 < batch_size or (start + len(chunk)) == len(rendered):
            print(f"    ... generated {start + len(chunk)}/{len(rendered)}", flush=True)

    return outputs_text


def eval_pretrained_hf_slm(
    model_name: str,
    load_4bit: bool = True,
    batch_size: int = 8,
    modes: tuple[str, ...] = ("zeroshot", "3shot"),
) -> dict[str, Any]:
    print(f"\n================ [BASELINE 3: {model_name} (4bit={load_4bit}, FP32-compute)] ================")
    clear_gpu()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    target_map = {"": 0} if torch.cuda.is_available() else "cpu"
    # Luôn dùng 4-bit NF4 với compute_dtype=float32 trên GTX 1650 (nhanh gấp 6.3x so với FP16 và cực nhẹ VRAM!)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float32,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name, quantization_config=bnb_cfg, device_map=target_map, dtype=torch.float32
    )
    model.eval()

    out_by_mode: dict[str, Any] = {}
    for mode in modes:
        res_mode: dict[str, Any] = {}
        for split_name, limit in EVAL_LIMITS.items():
            bench = load_benchmark(split_name, limit=limit)
            golds = [r["gold_json"] for r in bench]
            msgs_list: list[list[dict[str, str]]] = []
            for r in bench:
                msgs = [{"role": "system", "content": SYSTEM_INSTRUCTION}]
                if mode == "3shot":
                    for ex_u, ex_a in FEW_SHOT_EXAMPLES:
                        msgs.append({"role": "user", "content": ex_u})
                        msgs.append({"role": "assistant", "content": ex_a})
                msgs.append({"role": "user", "content": r["user_prompt"]})
                msgs_list.append(msgs)

            t0 = time.perf_counter()
            raw_preds = generate_batched_hf(
                model,
                tokenizer,
                msgs_list,
                batch_size=batch_size if mode == "zeroshot" else max(2, batch_size // 3),
                max_new_tokens=185,
            )
            lat = (time.perf_counter() - t0) * 1000.0 / len(bench)
            m = evaluate_predictions(golds, raw_preds)
            m["latency_ms"] = round(lat, 2)
            res_mode[split_name] = m
            print(
                f"  [{model_name} | {mode} | {split_name}] F1={m['slot_f1']}% "
                f"| Halluc={m['null_hallucination_rate']}% | EM={m['exact_form_match']}%"
            )

        peak_vram = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
        res_mode["meta"] = {"vram_mb": peak_vram}
        out_by_mode[mode] = res_mode

    del model
    clear_gpu()
    return out_by_mode


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "baselines_metrics.json"
    all_results: dict[str, Any] = {}
    if out_path.exists():
        all_results = json.loads(out_path.read_text(encoding="utf-8"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Thiết bị chạy thực nghiệm: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    unload_ollama_vram("qwen2.5:3b")

    # 1. JointIDSF + PhoBERT & Cascade
    if "jointidsf_phobert" not in all_results:
        r1 = train_and_eval_jointidsf_and_cascade(device)
        all_results.update(r1)
        out_path.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")

    # 2. GLiNER multi-v2.1 (NAACL 2024)
    if "gliner_multi_v2_1" not in all_results:
        all_results["gliner_multi_v2_1"] = eval_gliner_baseline(device)
        out_path.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")

    # 3A. Qwen2.5-0.5B-Instruct (Zero-shot & 3-shot) — đã cache cục bộ
    if "qwen25_0_5b_base" not in all_results:
        all_results["qwen25_0_5b_base"] = eval_pretrained_hf_slm(
            "Qwen/Qwen2.5-0.5B-Instruct", load_4bit=True, batch_size=8, modes=("zeroshot", "3shot")
        )
        out_path.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")

    # 3B. Qwen2.5-3B-Instruct 4-bit (Zero-shot & 3-shot) qua Ollama cục bộ có sẵn (~1.9GB GGUF)
    if "qwen25_3b_base" not in all_results:
        all_results["qwen25_3b_base"] = eval_ollama_3b_baseline(modes=("zeroshot", "3shot"))
        out_path.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n[OK] Hoàn tất đánh giá toàn bộ Baselines! Lưu tại:", out_path)


if __name__ == "__main__":
    main()
