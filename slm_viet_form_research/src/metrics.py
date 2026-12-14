"""
Bộ tiêu chí đánh giá thống nhất (Unified Evaluation Metrics) cho bài toán
Trích xuất & Chuẩn hóa Dữ liệu Điền Biểu mẫu Tiếng Việt theo Lược đồ Động:
  1. JSON Validity & Schema Compliance Rate (%)
  2. Strict Slot Precision / Recall / Micro-F1 (%) — yêu cầu đúng dấu tiếng Việt & chuẩn hóa
  3. Accent-Insensitive Slot F1 (%) — để bóc tách lỗi thiếu dấu/viết tắt của hướng Extractive
  4. Null Hallucination Rate (NHR %, càng thấp càng tốt) — tỷ lệ tự bịa vào ô null
  5. Exact Form Match (EM %) — đúng tuyệt đối 100% toàn bộ các trường của biểu mẫu
"""
from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

from noise_engine import strip_accents


def canonicalize_value(val: Any) -> str | None:
    """Chuẩn hóa giá trị chuỗi để so khớp công bằng (NFC Unicode, chữ thường, khoảng trắng chuẩn)."""
    if val is None:
        return None
    if isinstance(val, list):
        cleaned_items = [canonicalize_value(x) for x in val]
        cleaned_items = [x for x in cleaned_items if x]
        if not cleaned_items:
            return None
        val = "; ".join(dict.fromkeys(cleaned_items))
    elif not isinstance(val, str):
        val = str(val)

    s = unicodedata.normalize("NFC", val).strip().lower()
    if s in ("", "null", "none", "n/a", "không có", "khong co"):
        return None
    # Chuẩn hóa dấu gạch nối trong ngày tháng (vd: "24 - 7" -> "24-7") và dấu chấm phẩy
    s = re.sub(r"\s*-\s*", "-", s)
    s = re.sub(r"\s*;\s*", "; ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s if s else None


def parse_json_prediction(raw_text: str, expected_keys: list[str]) -> tuple[dict[str, str | None], bool, bool]:
    """
    Trích xuất JSON từ chuỗi sinh của mô hình.
    Trả về: (parsed_dict_aligned_to_schema, is_valid_json, has_exact_schema_keys)
    """
    if not isinstance(raw_text, str):
        return {k: None for k in expected_keys}, False, False

    txt = raw_text.strip()
    # Bóc khối ```json ... ``` nếu model sinh markdown fence
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, flags=re.DOTALL)
    if fence_match:
        txt = fence_match.group(1)
    else:
        start = txt.find("{")
        end = txt.rfind("}")
        if start != -1 and end != -1 and end > start:
            txt = txt[start : end + 1]

    try:
        obj = json.loads(txt)
        if not isinstance(obj, dict):
            return {k: None for k in expected_keys}, False, False
    except Exception:
        return {k: None for k in expected_keys}, False, False

    exact_keys = set(obj.keys()) == set(expected_keys)
    aligned = {k: canonicalize_value(obj.get(k, None)) for k in expected_keys}
    return aligned, True, exact_keys


def evaluate_predictions(
    gold_list: list[dict[str, str | None]],
    pred_raw_or_dicts: list[str | dict[str, Any]],
) -> dict[str, float]:
    """
    Tính toàn bộ các chỉ số đánh giá chuẩn học thuật trên một tập mẫu.
    """
    total_forms = len(gold_list)
    valid_json_count = 0
    exact_schema_count = 0
    exact_form_match_count = 0

    # Strict (có dấu & chuẩn hóa)
    tp_strict = 0
    fp_strict = 0
    fn_strict = 0

    # Unaccented (không xét dấu — để phân tích đóng góp khôi phục dấu)
    tp_noacc = 0
    fp_noacc = 0
    fn_noacc = 0

    # Null Hallucination stats
    total_gold_null_slots = 0
    hallucinated_null_slots = 0
    total_gold_active_slots = 0

    for gold_raw, pred_item in zip(gold_list, pred_raw_or_dicts):
        expected_keys = list(gold_raw.keys())
        gold = {k: canonicalize_value(v) for k, v in gold_raw.items()}

        if isinstance(pred_item, dict):
            is_valid = True
            exact_keys = set(pred_item.keys()) == set(expected_keys)
            pred = {k: canonicalize_value(pred_item.get(k, None)) for k in expected_keys}
        else:
            pred, is_valid, exact_keys = parse_json_prediction(pred_item, expected_keys)

        if is_valid:
            valid_json_count += 1
        if exact_keys:
            exact_schema_count += 1

        all_fields_correct = is_valid
        for k in expected_keys:
            g_val = gold[k]
            p_val = pred[k]

            if g_val is None:
                total_gold_null_slots += 1
                if p_val is not None:
                    hallucinated_null_slots += 1
                    fp_strict += 1
                    fp_noacc += 1
                    all_fields_correct = False
            else:
                total_gold_active_slots += 1
                if p_val is None:
                    fn_strict += 1
                    fn_noacc += 1
                    all_fields_correct = False
                else:
                    if p_val == g_val:
                        tp_strict += 1
                    else:
                        fp_strict += 1
                        fn_strict += 1
                        all_fields_correct = False

                    if strip_accents(p_val) == strip_accents(g_val):
                        tp_noacc += 1
                    else:
                        fp_noacc += 1
                        fn_noacc += 1

        if all_fields_correct:
            exact_form_match_count += 1

    def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        return p * 100.0, r * 100.0, f1 * 100.0

    p_s, r_s, f1_s = prf(tp_strict, fp_strict, fn_strict)
    _, _, f1_na = prf(tp_noacc, fp_noacc, fn_noacc)
    nhr = (hallucinated_null_slots / total_gold_null_slots * 100.0) if total_gold_null_slots > 0 else 0.0

    return {
        "num_forms": total_forms,
        "json_validity_rate": round(valid_json_count / max(total_forms, 1) * 100.0, 2),
        "schema_compliance_rate": round(exact_schema_count / max(total_forms, 1) * 100.0, 2),
        "slot_precision": round(p_s, 2),
        "slot_recall": round(r_s, 2),
        "slot_f1": round(f1_s, 2),
        "unaccented_slot_f1": round(f1_na, 2),
        "null_hallucination_rate": round(nhr, 2),
        "exact_form_match": round(exact_form_match_count / max(total_forms, 1) * 100.0, 2),
        "total_active_slots": total_gold_active_slots,
        "total_null_slots": total_gold_null_slots,
        "hallucinated_null_slots": hallucinated_null_slots,
    }
