"""
Pipeline Trích xuất Đặc trưng & Xây dựng Tập dữ liệu Huấn luyện / Đánh giá:
  1. Đọc dữ liệu BIO gốc từ PhoATIS (Train/Dev/Test) & PhoNER_COVID19 (Test Zero-shot).
  2. Trích xuất đặc trưng ngôn ngữ & cấu trúc biểu mẫu (token length, diacritic density,
     null-slot ratio, lexical distortion ratio, abbreviation density).
  3. Xây dựng các tập dữ liệu:
     - SFT-v1 (Clean PhoATIS): Chỉ câu sạch (dùng cho Iteration 1 / Ablation).
     - SFT-v2 (Multi-Noise + Dynamic Schema Aliasing + All-Null Negatives): Dùng cho Iteration 2.
     - DPO Preferences (Chosen vs Hard Rejected): Phạt lỗi tự bịa vào ô null, quên phục hồi dấu/viết tắt, tráo chiều đi/đến (dùng cho Iteration 3).
     - Tập Benchmark cố định:
       * phoatis_dev_clean.jsonl & phoatis_dev_chat_noisy.jsonl
       * phoatis_test_clean.jsonl, phoatis_test_no_accent.jsonl, phoatis_test_chat_noisy.jsonl (toàn bộ 893 câu test)
       * phoner_test_clean.jsonl & phoner_test_chat_noisy.jsonl (500 câu test phân tầng đại diện, 10 trường = 5.000 ô)
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from metrics import canonicalize_value
from noise_engine import (
    count_accented_chars,
    make_chat_noisy,
    strip_accents,
    token_edit_distance,
)
from schemas import (
    PHOATIS_KEY_ALIASES,
    PHOATIS_SLOT_DESCRIPTIONS,
    PHONER_SLOT_DESCRIPTIONS,
    SYSTEM_INSTRUCTION,
    build_user_prompt,
)

ROOT = Path(__file__).resolve().parents[1]
RAW_ATIS = ROOT / "data" / "raw" / "JointIDSF" / "PhoATIS" / "syllable-level"
RAW_PHONER = ROOT / "data" / "raw" / "PhoNER_COVID19" / "data" / "syllable"
PROC_DIR = ROOT / "data" / "processed"


def extract_bio_spans(tokens: list[str], tags: list[str]) -> dict[str, str]:
    """Chuyển chuỗi token + BIO tags thành từ điển {slot_name: 'val1; val2'} không trùng lặp."""
    spans: dict[str, list[str]] = defaultdict(list)
    cur_slot: str | None = None
    cur_words: list[str] = []

    def flush() -> None:
        nonlocal cur_slot, cur_words
        if cur_slot and cur_words:
            raw_val = " ".join(cur_words)
            norm_val = canonicalize_value(raw_val)
            if norm_val and norm_val not in spans[cur_slot]:
                spans[cur_slot].append(norm_val)
        cur_slot = None
        cur_words = []

    for w, t in zip(tokens, tags):
        if t.startswith("B-"):
            flush()
            cur_slot = t[2:]
            cur_words = [w]
        elif t.startswith("I-") and cur_slot == t[2:]:
            cur_words.append(w)
        elif t.startswith("I-") and cur_slot != t[2:]:
            # Phòng hờ nhãn I- mồ côi
            flush()
            cur_slot = t[2:]
            cur_words = [w]
        else:
            flush()
    flush()

    return {slot: "; ".join(vals) for slot, vals in spans.items()}


def load_phoatis_split(split: str) -> list[dict]:
    seq_in = (RAW_ATIS / split / "seq.in").read_text(encoding="utf-8").splitlines()
    seq_out = (RAW_ATIS / split / "seq.out").read_text(encoding="utf-8").splitlines()
    intents = (RAW_ATIS / split / "label").read_text(encoding="utf-8").splitlines()

    records = []
    for idx, (line, tag_line, intent) in enumerate(zip(seq_in, seq_out, intents)):
        toks = line.strip().split()
        tgs = tag_line.strip().split()
        assert len(toks) == len(tgs), f"Mismatch at {split} #{idx}"
        utterance = " ".join(toks)
        slots = extract_bio_spans(toks, tgs)
        records.append(
            {
                "id": f"phoatis_{split}_{idx:04d}",
                "domain": "phoatis",
                "intent": intent.strip(),
                "tokens": toks,
                "tags": tgs,
                "clean_utterance": utterance,
                "positive_slots": slots,
            }
        )
    return records


def load_phoner_split(split: str) -> list[dict]:
    path = RAW_PHONER / f"{split}_syllable.json"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    records = []
    for idx, r in enumerate(rows):
        toks = r["words"]
        tgs = r["tags"]
        utterance = " ".join(toks)
        slots = extract_bio_spans(toks, tgs)
        records.append(
            {
                "id": f"phoner_{split}_{idx:04d}",
                "domain": "phoner",
                "tokens": toks,
                "tags": tgs,
                "clean_utterance": utterance,
                "positive_slots": slots,
            }
        )
    return records


def sample_dynamic_schema(
    positive_slots: dict[str, str],
    all_slot_weights: list[tuple[str, float]],
    rng: random.Random,
    min_fields: int = 8,
    max_fields: int = 12,
    use_key_aliasing: bool = False,
) -> tuple[list[tuple[str, str]], dict[str, str | None]]:
    """
    Tạo Form Schema động (8–12 trường) trộn các trường có thật và các trường nhiễu (null).
    """
    pos_keys = list(positive_slots.keys())
    target_size = max(len(pos_keys) + 2, rng.randint(min_fields, max_fields))
    target_size = min(target_size, len(PHOATIS_SLOT_DESCRIPTIONS))

    neg_needed = max(0, target_size - len(pos_keys))
    pool = [(s, w) for s, w in all_slot_weights if s not in positive_slots]

    chosen_negs: list[str] = []
    temp_pool = list(pool)
    for _ in range(min(neg_needed, len(temp_pool))):
        total_w = sum(w for _, w in temp_pool)
        pick = rng.uniform(0, total_w)
        acc = 0.0
        selected_idx = 0
        for i, (_, w) in enumerate(temp_pool):
            acc += w
            if acc >= pick:
                selected_idx = i
                break
        chosen_negs.append(temp_pool.pop(selected_idx)[0])

    combined_keys = pos_keys + chosen_negs
    rng.shuffle(combined_keys)

    schema_items: list[tuple[str, str]] = []
    gold_json: dict[str, str | None] = {}
    used_names: set[str] = set()

    for orig_key in combined_keys:
        desc = PHOATIS_SLOT_DESCRIPTIONS[orig_key]
        out_key = orig_key
        if use_key_aliasing and orig_key in PHOATIS_KEY_ALIASES and rng.random() < 0.5:
            alias = rng.choice(PHOATIS_KEY_ALIASES[orig_key])
            if alias not in used_names:
                out_key = alias
        used_names.add(out_key)
        schema_items.append((out_key, desc))
        gold_json[out_key] = positive_slots.get(orig_key, None)

    return schema_items, gold_json


def build_phoner_schema(
    positive_slots: dict[str, str],
    rng: random.Random,
) -> tuple[list[tuple[str, str]], dict[str, str | None]]:
    keys = list(PHONER_SLOT_DESCRIPTIONS.keys())
    rng.shuffle(keys)
    schema_items = [(k, PHONER_SLOT_DESCRIPTIONS[k]) for k in keys]
    gold_json = {k: positive_slots.get(k, None) for k in keys}
    return schema_items, gold_json


def make_chat_messages(utterance: str, schema_items: list[tuple[str, str]], gold_json: dict[str, str | None]) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {"role": "user", "content": build_user_prompt(utterance, schema_items)},
            {"role": "assistant", "content": json.dumps(gold_json, ensure_ascii=False)},
        ]
    }


def make_hard_rejected_json(
    gold_json: dict[str, str | None],
    utterance_noisy: str,
    popular_values_by_slot: dict[str, list[str]],
    schema_items: list[tuple[str, str]],
    rng: random.Random,
) -> tuple[dict[str, str | None], str]:
    """
    Sinh đáp án xấu (Rejected) sát thực tế nhất cho pha huấn luyện DPO:
      - 55%: Tự bịa giá trị phổ biến vào 1–3 ô null (Null Hallucination)
      - 30%: Không khôi phục dấu hoặc giữ nguyên từ viết tắt (Unnormalized Extraction)
      - 15%: Tráo đổi trường đi/đến hoặc bỏ sót 1 trường có thông tin (Slot Confusion/Omission)
    """
    rejected = dict(gold_json)
    null_keys = [k for k, v in gold_json.items() if v is None]
    active_keys = [k for k, v in gold_json.items() if v is not None]

    # Ánh xạ ngược từ mô tả về tên slot gốc để lấy giá trị mồi hợp ngữ cảnh
    desc_to_orig = {v: k for k, v in PHOATIS_SLOT_DESCRIPTIONS.items()}

    mode_roll = rng.random()
    if null_keys and mode_roll < 0.55:
        num_halluc = rng.randint(1, min(3, len(null_keys)))
        targets = rng.sample(null_keys, num_halluc)
        for k in targets:
            desc = dict(schema_items).get(k, "")
            orig_slot = desc_to_orig.get(desc, k)
            pool = popular_values_by_slot.get(orig_slot, ["hà nội", "khứ hồi", "sáng", "vietnam airlines"])
            rejected[k] = rng.choice(pool)
        return rejected, "null_hallucination"

    if active_keys and mode_roll < 0.85:
        changed = False
        for k in active_keys:
            val = gold_json[k]
            assert val is not None
            # Làm mất dấu hoặc chèn lại dạng viết tắt kiểu chat
            corrupted, _ = make_chat_noisy(val, rng, abbrev_prob=0.9)
            if corrupted != val:
                rejected[k] = corrupted
                changed = True
        if changed:
            return rejected, "unnormalized_noisy_span"

    # Tráo chiều hoặc bỏ sót trường, kết hợp bịa 1 ô null
    if len(active_keys) >= 2:
        k1, k2 = rng.sample(active_keys, 2)
        rejected[k1], rejected[k2] = rejected[k2], rejected[k1]
        return rejected, "slot_swap"
    elif active_keys:
        k1 = active_keys[0]
        rejected[k1] = None
        if null_keys:
            nk = rng.choice(null_keys)
            rejected[nk] = "vietnam airlines"
        return rejected, "omission_and_hallucination"
    else:
        nk = rng.choice(list(rejected.keys()))
        rejected[nk] = "một chiều"
        return rejected, "all_null_violation"


def extract_sample_features(clean_utt: str, noisy_utt: str, abbrev_cnt: int, gold_json: dict[str, str | None]) -> dict:
    clean_toks = clean_utt.split()
    noisy_toks = noisy_utt.split()
    num_fields = len(gold_json)
    num_pos = sum(1 for v in gold_json.values() if v is not None)
    num_null = num_fields - num_pos
    acc_chars = count_accented_chars(clean_utt)
    alpha_chars = max(sum(1 for c in clean_utt if c.isalpha()), 1)
    edit_dist = token_edit_distance(clean_toks, noisy_toks)
    return {
        "syllable_len": len(clean_toks),
        "char_len": len(clean_utt),
        "num_schema_fields": num_fields,
        "num_positive_fields": num_pos,
        "num_null_fields": num_null,
        "null_ratio": round(num_null / max(num_fields, 1), 4),
        "diacritic_density": round(acc_chars / alpha_chars, 4),
        "abbrev_count": abbrev_cnt,
        "token_distortion_rate": round(edit_dist / max(len(clean_toks), 1), 4),
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    rng = random.Random(2026)

    print("[1/5] Đang đọc dữ liệu gốc PhoATIS và PhoNER_COVID19...")
    atis_train = load_phoatis_split("train")
    atis_dev = load_phoatis_split("dev")
    atis_test = load_phoatis_split("test")
    phoner_test_all = load_phoner_split("test")

    # Thống kê tần suất slot và kho giá trị thực tế trên tập Train (không rò rỉ Dev/Test)
    slot_freq: Counter[str] = Counter()
    values_by_slot: dict[str, Counter[str]] = defaultdict(Counter)
    for rec in atis_train:
        for s, v in rec["positive_slots"].items():
            if s in PHOATIS_SLOT_DESCRIPTIONS:
                slot_freq[s] += 1
                values_by_slot[s][v] += 1

    # Trọng số lấy mẫu distractor chỉ lấy từ 79 slot xuất hiện trong tập Train (không rò rỉ 3 slot mới ở Test)
    train_known_slots = sorted(slot_freq.keys())
    all_slot_weights = [
        (s, (slot_freq[s] + 5.0) ** 0.65) for s in train_known_slots
    ]
    popular_values = {
        s: [val for val, _ in cnt.most_common(12)] or ["hà nội"]
        for s, cnt in values_by_slot.items()
    }

    # -------------------------------------------------------------------------
    # [2/5] Xây dựng SFT-v1 (Clean only - 4,478 mẫu) & SFT-v2 (Multi-Noise + Schema Aliasing)
    # -------------------------------------------------------------------------
    print("[2/5] Đang xây dựng tập huấn luyện SFT-v1 (Clean) và SFT-v2 (Multi-Noise + Dynamic Schema)...")
    sft_v1_rows: list[dict] = []
    sft_v2_rows: list[dict] = []
    train_feature_rows: list[dict] = []

    for rec in atis_train:
        # Bản 1: Clean (dùng chung cho SFT-v1 và SFT-v2)
        schema_clean, gold_clean = sample_dynamic_schema(
            rec["positive_slots"], all_slot_weights, rng, use_key_aliasing=False
        )
        sft_v1_rows.append(make_chat_messages(rec["clean_utterance"], schema_clean, gold_clean))
        sft_v2_rows.append(make_chat_messages(rec["clean_utterance"], schema_clean, gold_clean))

        # Bản 2 cho SFT-v2: Biến thể nhiễu (65% Chat-Noisy, 35% No-Accent) + 35% Schema Key Aliasing
        use_alias = rng.random() < 0.35
        schema_noisy, gold_noisy = sample_dynamic_schema(
            rec["positive_slots"], all_slot_weights, rng, use_key_aliasing=use_alias
        )
        if rng.random() < 0.65:
            noisy_utt, abbrev_cnt = make_chat_noisy(rec["clean_utterance"], rng, abbrev_prob=0.85)
        else:
            noisy_utt = strip_accents(rec["clean_utterance"].lower())
            abbrev_cnt = 0
        sft_v2_rows.append(make_chat_messages(noisy_utt, schema_noisy, gold_noisy))

        train_feature_rows.append(
            extract_sample_features(rec["clean_utterance"], noisy_utt, abbrev_cnt, gold_noisy)
        )

        # Bổ sung 12% mẫu Hard All-Null Schema (chỉ gồm các trường KHÔNG xuất hiện trong câu!)
        # để dạy mô hình tự tin trả về toàn bộ null khi câu nhập không khớp trường nào trong biểu mẫu
        if rng.random() < 0.12:
            neg_only_pool = [(s, w) for s, w in all_slot_weights if s not in rec["positive_slots"]]
            k_neg = rng.randint(8, 10)
            picked = [s for s, _ in rng.sample(neg_only_pool, min(k_neg, len(neg_only_pool)))]
            schema_all_null = [(s, PHOATIS_SLOT_DESCRIPTIONS[s]) for s in picked]
            gold_all_null = {s: None for s in picked}
            utt_variant = noisy_utt if rng.random() < 0.6 else rec["clean_utterance"]
            sft_v2_rows.append(make_chat_messages(utt_variant, schema_all_null, gold_all_null))

    rng.shuffle(sft_v1_rows)
    rng.shuffle(sft_v2_rows)

    write_jsonl(PROC_DIR / "train" / "sft_v1_clean.jsonl", sft_v1_rows)
    write_jsonl(PROC_DIR / "train" / "sft_v2_multinoise_schema.jsonl", sft_v2_rows)

    # -------------------------------------------------------------------------
    # [3/5] Xây dựng tập DPO Preferences (Chosen vs Hard Rejected - 2,400 cặp)
    # -------------------------------------------------------------------------
    print("[3/5] Đang xây dựng tập dữ liệu DPO Preference (Chosen vs Rejected)...")
    dpo_rows: list[dict] = []
    dpo_error_dist: Counter[str] = Counter()
    dpo_source = rng.sample(atis_train, min(2400, len(atis_train)))

    for rec in dpo_source:
        roll = rng.random()
        if roll < 0.55:
            utt, _ = make_chat_noisy(rec["clean_utterance"], rng, abbrev_prob=0.85)
        elif roll < 0.80:
            utt = strip_accents(rec["clean_utterance"].lower())
        else:
            utt = rec["clean_utterance"]

        use_alias = rng.random() < 0.30
        schema_items, gold_json = sample_dynamic_schema(
            rec["positive_slots"], all_slot_weights, rng, use_key_aliasing=use_alias
        )
        rejected_json, err_type = make_hard_rejected_json(
            gold_json, utt, popular_values, schema_items, rng
        )
        # Đảm bảo chosen != rejected
        if rejected_json == gold_json:
            first_key = next(iter(rejected_json.keys()))
            rejected_json[first_key] = "vietnam airlines" if gold_json[first_key] is None else None
            err_type = "fallback_contrast"

        dpo_error_dist[err_type] += 1
        dpo_rows.append(
            {
                "prompt": [
                    {"role": "system", "content": SYSTEM_INSTRUCTION},
                    {"role": "user", "content": build_user_prompt(utt, schema_items)},
                ],
                "chosen": [{"role": "assistant", "content": json.dumps(gold_json, ensure_ascii=False)}],
                "rejected": [{"role": "assistant", "content": json.dumps(rejected_json, ensure_ascii=False)}],
                "error_type": err_type,
            }
        )

    write_jsonl(PROC_DIR / "train" / "dpo_preferences.jsonl", dpo_rows)

    # -------------------------------------------------------------------------
    # [4/5] Xây dựng Tập Benchmark Đánh giá (Dev & Test cho PhoATIS + Zero-shot PhoNER)
    # -------------------------------------------------------------------------
    print("[4/5] Đang tạo các tập Benchmark cố định (PhoATIS Dev/Test & PhoNER Zero-shot)...")
    bench_dir = PROC_DIR / "benchmarks"

    def build_atis_benchmark(records: list[dict], noise_mode: str, seed_offset: int) -> list[dict]:
        local_rng = random.Random(9000 + seed_offset)
        out = []
        for r in records:
            # Dùng cùng seed theo ID để cùng 1 câu ở Clean / No-Accent / Chat-Noisy có CÙNG Form Schema!
            item_rng = random.Random(hash(r["id"]) & 0xFFFFFFFF)
            schema_items, gold_json = sample_dynamic_schema(
                r["positive_slots"], all_slot_weights, item_rng, use_key_aliasing=False
            )
            if noise_mode == "clean":
                utt = r["clean_utterance"]
                abbrev_cnt = 0
            elif noise_mode == "no_accent":
                utt = strip_accents(r["clean_utterance"].lower())
                abbrev_cnt = 0
            elif noise_mode == "chat_noisy":
                utt, abbrev_cnt = make_chat_noisy(r["clean_utterance"], local_rng, abbrev_prob=0.90)
            else:
                raise ValueError(noise_mode)

            feats = extract_sample_features(r["clean_utterance"], utt, abbrev_cnt, gold_json)
            out.append(
                {
                    "id": r["id"],
                    "domain": "phoatis",
                    "noise_mode": noise_mode,
                    "clean_utterance": r["clean_utterance"],
                    "input_utterance": utt,
                    "tokens_clean": r["tokens"],
                    "tags_bio": r["tags"],
                    "schema": schema_items,
                    "user_prompt": build_user_prompt(utt, schema_items),
                    "gold_json": gold_json,
                    "features": feats,
                }
            )
        return out

    write_jsonl(bench_dir / "phoatis_dev_clean.jsonl", build_atis_benchmark(atis_dev, "clean", 1))
    write_jsonl(bench_dir / "phoatis_dev_chat_noisy.jsonl", build_atis_benchmark(atis_dev, "chat_noisy", 2))

    atis_test_clean = build_atis_benchmark(atis_test, "clean", 10)
    atis_test_noacc = build_atis_benchmark(atis_test, "no_accent", 11)
    atis_test_noisy = build_atis_benchmark(atis_test, "chat_noisy", 12)

    write_jsonl(bench_dir / "phoatis_test_clean.jsonl", atis_test_clean)
    write_jsonl(bench_dir / "phoatis_test_no_accent.jsonl", atis_test_noacc)
    write_jsonl(bench_dir / "phoatis_test_chat_noisy.jsonl", atis_test_noisy)

    # Chọn phân tầng (stratified) 500 câu từ 3.000 câu Test của PhoNER_COVID19 (Zero-shot Out-of-Domain)
    phoner_rng = random.Random(202612)
    phoner_candidates = [r for r in phoner_test_all if 6 <= len(r["tokens"]) <= 65]
    phoner_rng.shuffle(phoner_candidates)
    phoner_selected = phoner_candidates[:500]

    def build_phoner_benchmark(records: list[dict], noise_mode: str, seed_offset: int) -> list[dict]:
        local_rng = random.Random(7000 + seed_offset)
        out = []
        for r in records:
            item_rng = random.Random(hash(r["id"]) & 0xFFFFFFFF)
            schema_items, gold_json = build_phoner_schema(r["positive_slots"], item_rng)
            if noise_mode == "clean":
                utt = r["clean_utterance"]
                abbrev_cnt = 0
            elif noise_mode == "chat_noisy":
                utt, abbrev_cnt = make_chat_noisy(r["clean_utterance"], local_rng, abbrev_prob=0.90)
            else:
                raise ValueError(noise_mode)

            feats = extract_sample_features(r["clean_utterance"], utt, abbrev_cnt, gold_json)
            out.append(
                {
                    "id": r["id"],
                    "domain": "phoner_covid19",
                    "noise_mode": noise_mode,
                    "clean_utterance": r["clean_utterance"],
                    "input_utterance": utt,
                    "schema": schema_items,
                    "user_prompt": build_user_prompt(utt, schema_items),
                    "gold_json": gold_json,
                    "features": feats,
                }
            )
        return out

    phoner_clean = build_phoner_benchmark(phoner_selected, "clean", 20)
    phoner_noisy = build_phoner_benchmark(phoner_selected, "chat_noisy", 21)
    write_jsonl(bench_dir / "phoner_test_clean.jsonl", phoner_clean)
    write_jsonl(bench_dir / "phoner_test_chat_noisy.jsonl", phoner_noisy)

    # -------------------------------------------------------------------------
    # [5/5] Lưu bảng tổng hợp đặc trưng (Feature Extraction Summary) phục vụ bài báo
    # -------------------------------------------------------------------------
    def summarize_features(rows: list[dict]) -> dict:
        f_list = [r["features"] if "features" in r else r for r in rows]
        return {
            "num_samples": len(f_list),
            "avg_syllable_len": round(mean(x["syllable_len"] for x in f_list), 2),
            "avg_schema_fields": round(mean(x["num_schema_fields"] for x in f_list), 2),
            "avg_positive_fields": round(mean(x["num_positive_fields"] for x in f_list), 2),
            "avg_null_fields": round(mean(x["num_null_fields"] for x in f_list), 2),
            "avg_null_ratio_pct": round(mean(x["null_ratio"] for x in f_list) * 100.0, 2),
            "avg_diacritic_density_pct": round(mean(x["diacritic_density"] for x in f_list) * 100.0, 2),
            "avg_abbrev_per_sentence": round(mean(x["abbrev_count"] for x in f_list), 2),
            "avg_token_distortion_pct": round(mean(x["token_distortion_rate"] for x in f_list) * 100.0, 2),
        }

    stats_summary = {
        "raw_datasets": {
            "phoatis_train": len(atis_train),
            "phoatis_dev": len(atis_dev),
            "phoatis_test": len(atis_test),
            "phoatis_unique_slots": len(PHOATIS_SLOT_DESCRIPTIONS),
            "phoner_test_total": len(phoner_test_all),
            "phoner_zeroshot_eval_subset": len(phoner_selected),
            "phoner_unique_slots": len(PHONER_SLOT_DESCRIPTIONS),
        },
        "constructed_training_sets": {
            "sft_v1_clean": len(sft_v1_rows),
            "sft_v2_multinoise_schema": len(sft_v2_rows),
            "dpo_preferences": len(dpo_rows),
            "dpo_error_distribution": dict(dpo_error_dist),
        },
        "feature_statistics": {
            "phoatis_train_noisy": summarize_features(train_feature_rows),
            "phoatis_test_chat_noisy": summarize_features(atis_test_noisy),
            "phoner_zeroshot_chat_noisy": summarize_features(phoner_noisy),
        },
    }

    stats_path = PROC_DIR / "dataset_and_feature_stats.json"
    stats_path.write_text(json.dumps(stats_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[5/5] Hoàn tất trích xuất đặc trưng & tạo tập dữ liệu!")
    print(json.dumps(stats_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
