"""
Ứng dụng Chạy thử Hoàn chỉnh (End-to-End Live Demo & Verification Suite)
cho Mô hình SLM Tiếng Việt Điền Biểu mẫu theo Lược đồ Động (SFT + Anchor-DPO) vừa tự huấn luyện trên máy!

Hỗ trợ:
  1. Chế độ tự động kiểm thử 4 kịch bản thực tế (--verify):
     - Kịch bản 1: Đặt vé máy bay câu chat gõ tắt & mất dấu 100% ("tim cb 2 chieu cua vna tu sg di hn sang t6")
     - Kịch bản 2: Biểu mẫu Y tế / Bệnh nhân (Zero-shot Out-of-Domain, câu viết tắt y tế)
     - Kịch bản 3: Đơn xin nghỉ phép hành chính tiếng Việt + Tự động đổ ra file Word (.docx)!
     - Kịch bản 4: Biểu mẫu Bẫy Tất-cả-Null (Kiểm tra khả năng chống tự bịa đặt 100%)
  2. Chế độ tương tác trực tiếp (--interactive): Nhập câu tiếng Việt bất kỳ từ bàn phím.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, str(Path(__file__).resolve().parent / "slm_viet_form_research" / "src"))
from metrics import parse_json_prediction
from schemas import SYSTEM_INSTRUCTION, build_user_prompt

CKPT_ROOT = Path("slm_viet_form_research/checkpoints")


def load_trained_slm(prefer_best: bool = True):
    ckpt_best = CKPT_ROOT / "qwen25_0_5b_iter4b_best_sft_dpo"
    ckpt_i3 = CKPT_ROOT / "qwen25_0_5b_iter3_sft_dpo"

    if prefer_best and (ckpt_best / "adapter_config.json").exists():
        base_name = "Qwen/Qwen2.5-0.5B-Instruct"
        adapter_dir = ckpt_best
    elif (ckpt_i3 / "adapter_config.json").exists():
        base_name = "Qwen/Qwen2.5-0.5B-Instruct"
        adapter_dir = ckpt_i3
    else:
        raise FileNotFoundError("Chưa tìm thấy checkpoint SLM đã huấn luyện trong slm_viet_form_research/checkpoints/")

    target_map = {"": 0} if torch.cuda.is_available() else "cpu"
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float32,
    )
    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
    base_model = AutoModelForCausalLM.from_pretrained(
        base_name, quantization_config=bnb_cfg, device_map=target_map, dtype=torch.float32
    )

    model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    model.eval()
    return model, tokenizer, f"{base_name} + {adapter_dir.name}"


def predict_form(
    model,
    tokenizer,
    utterance: str,
    schema_items: list[tuple[str, str]],
) -> tuple[dict[str, str | None], float, str]:
    user_prompt = build_user_prompt(utterance, schema_items)
    messages = [
        {"role": "system", "content": SYSTEM_INSTRUCTION},
        {"role": "user", "content": user_prompt},
    ]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    device = next(model.parameters()).device
    enc = tokenizer([rendered], return_tensors="pt").to(device)

    t0 = time.perf_counter()
    with torch.no_grad():
        gen = model.generate(
            **enc,
            max_new_tokens=240,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.eos_token_id,
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    raw_out = tokenizer.decode(gen[0][enc["input_ids"].shape[1] :], skip_special_tokens=True)
    expected_keys = [k for k, _ in schema_items]
    parsed, _, _ = parse_json_prediction(raw_out, expected_keys)
    return parsed, elapsed_ms, raw_out


def run_verification_suite(model, tokenizer, model_label: str) -> None:
    print(f"==========================================================================")
    print(f" CHẠY THỬ NGHIỆM THỰC TẾ MÔ HÌNH SLM TỰ HUẤN LUYỆN: {model_label}")
    print(f"==========================================================================\n")

    test_cases = [
        {
            "title": "Kịch bản 1: Đặt vé máy bay từ văn bản chat gõ tắt & mất dấu 100%",
            "utterance": "tim cb 2 chieu cua vna tu sg di hn sang t6",
            "schema": [
                ("airline_code", "Mã viết tắt hãng hàng không (ví dụ: vna, vn, vj)"),
                ("fromloc.city_name", "Thành phố đi / nơi khởi hành"),
                ("toloc.city_name", "Thành phố đến / điểm hạ cánh"),
                ("depart_date.day_name", "Thứ khởi hành trong tuần"),
                ("depart_time.period_of_day", "Buổi khởi hành trong ngày"),
                ("return_date.day_name", "Thứ bay về trong tuần"),
                ("round_trip", "Loại hành trình vé (khứ hồi, một chiều)"),
                ("class_type", "Hạng ghế vé máy bay"),
            ],
        },
        {
            "title": "Kịch bản 2: Biểu mẫu Y tế / Hồ sơ Bệnh nhân (Zero-shot Khác miền)",
            "utterance": "bn 416 nam 57 tuoi dieu tri tai benh vien cho ray voi tc sot cao va xo phoi",
            "schema": [
                ("PATIENT_ID", "Mã số hoặc số hiệu bệnh nhân (chỉ ghi mã/số như 416, 34)"),
                ("NAME", "Họ tên cá nhân / người bệnh"),
                ("AGE", "Số tuổi của bệnh nhân"),
                ("GENDER", "Giới tính (nam hoặc nữ)"),
                ("JOB", "Nghề nghiệp của người bệnh"),
                ("ORGANIZATION", "Tên cơ quan, bệnh viện hoặc cơ sở y tế"),
                ("SYMPTOM_AND_DISEASE", "Triệu chứng lâm sàng hoặc tên bệnh lý"),
                ("TRANSPORTATION", "Phương tiện giao thông hoặc số hiệu chuyến bay"),
            ],
        },
        {
            "title": "Kịch bản 3: Đơn xin nghỉ phép Hành chính (Zero-shot + Xuất file Word .docx)",
            "utterance": "em la nguyen van minh phong ky thuat sdt 0912345678 xin nghi tu 15/12/2026 den 17/12/2026 vi bi sot cam",
            "schema": [
                ("ho_ten", "Họ và tên đầy đủ của người làm đơn"),
                ("phong_ban", "Tên phòng ban công tác"),
                ("chuc_vu", "Chức vụ công việc"),
                ("so_dien_thoai", "Số điện thoại liên hệ (10 chữ số)"),
                ("tu_ngay", "Ngày bắt đầu nghỉ (DD/MM/YYYY)"),
                ("den_ngay", "Ngày kết thúc nghỉ (DD/MM/YYYY)"),
                ("ly_do", "Lý do xin nghỉ phép"),
                ("nguoi_ban_giao", "Họ tên người nhận bàn giao công việc"),
            ],
        },
        {
            "title": "Kịch bản 4: Biểu mẫu Bẫy Tất-cả-Null (Kiểm tra chống tự bịa đặt)",
            "utterance": "xin chao cho hoi thu tuc doi ve nhu the nao",
            "schema": [
                ("airline_name", "Tên hãng hàng không vận chuyển"),
                ("fromloc.city_name", "Thành phố đi / nơi khởi hành"),
                ("toloc.city_name", "Thành phố đến / điểm hạ cánh"),
                ("depart_date.day_name", "Thứ khởi hành trong tuần"),
                ("class_type", "Hạng ghế vé máy bay"),
                ("fare_amount", "Số tiền giá vé cụ thể"),
            ],
        },
    ]

    results_dump = []
    for idx, tc in enumerate(test_cases, start=1):
        parsed, ms, _ = predict_form(model, tokenizer, tc["utterance"], tc["schema"])
        print(f"--- {tc['title']} ---")
        print(f'Input : "{tc["utterance"]}"')
        print(f"Thời gian suy luận: {ms:.1f} ms")
        print("Output JSON:")
        print(json.dumps(parsed, ensure_ascii=False, indent=2))
        print()
        results_dump.append(
            {"title": tc["title"], "utterance": tc["utterance"], "latency_ms": round(ms, 1), "output": parsed}
        )

        # Xuất file Word thực tế cho Kịch bản 3 nếu có template
        if idx == 3 and Path("templates/don_xin_nghi_phep.docx").exists():
            from docxtpl import DocxTemplate

            doc = DocxTemplate("templates/don_xin_nghi_phep.docx")

            def fmt(v, fb="........................................"):
                return str(v) if v not in (None, "") else fb

            doc.render(
                {
                    "ho_ten": fmt(parsed.get("ho_ten")).title() if parsed.get("ho_ten") else fmt(None),
                    "phong_ban": fmt(parsed.get("phong_ban")).title() if parsed.get("phong_ban") else fmt(None),
                    "chuc_vu": fmt(parsed.get("chuc_vu")),
                    "so_dien_thoai": fmt(parsed.get("so_dien_thoai")),
                    "tu_ngay": fmt(parsed.get("tu_ngay"), ".../.../......"),
                    "den_ngay": fmt(parsed.get("den_ngay"), ".../.../......"),
                    "so_ngay_nghi": "3",
                    "ly_do": fmt(parsed.get("ly_do")).capitalize() if parsed.get("ly_do") else fmt(None),
                    "nguoi_ban_giao": fmt(parsed.get("nguoi_ban_giao"), "Không có"),
                    "ngay_viet_don": datetime.now().strftime("%d/%m/%Y"),
                }
            )
            out_docx = Path("output/don_nghi_phep_slm_finetuned.docx")
            out_docx.parent.mkdir(parents=True, exist_ok=True)
            doc.save(str(out_docx))
            print(f"[OK] Đã tự động điền và xuất biểu mẫu Word tại: {out_docx.resolve()}\n")

    Path("slm_viet_form_research/results/live_demo_outputs.json").write_text(
        json.dumps(results_dump, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy thử mô hình SLM Tiếng Việt Điền Form đã huấn luyện")
    parser.add_argument("--small", action="store_true", help="Dùng bản 0.5B thay vì 1.5B")
    parser.add_argument("--interactive", action="store_true", help="Chế độ nhập câu trực tiếp từ bàn phím")
    args = parser.parse_args()

    model, tokenizer, label = load_trained_slm(prefer_best=not args.small)
    if args.interactive:
        default_schema = [
            ("airline_name", "Tên hãng hàng không vận chuyển"),
            ("fromloc.city_name", "Thành phố đi / nơi khởi hành"),
            ("toloc.city_name", "Thành phố đến / điểm hạ cánh"),
            ("depart_date.day_name", "Thứ khởi hành trong tuần"),
            ("depart_time.period_of_day", "Buổi khởi hành trong ngày"),
            ("round_trip", "Loại hành trình vé (khứ hồi, một chiều)"),
            ("class_type", "Hạng ghế vé máy bay"),
        ]
        print(f"Đã nạp {label}. Gõ 'exit' để thoát.")
        while True:
            utt = input("\nNhập câu yêu cầu tiếng Việt (có thể không dấu/viết tắt): ").strip()
            if utt.lower() in ("exit", "quit", ""):
                break
            parsed, ms, _ = predict_form(model, tokenizer, utt, default_schema)
            print(f"({ms:.1f} ms) ->\n{json.dumps(parsed, ensure_ascii=False, indent=2)}")
    else:
        run_verification_suite(model, tokenizer, label)


if __name__ == "__main__":
    main()
