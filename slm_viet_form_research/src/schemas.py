"""
Định nghĩa Lược đồ Biểu mẫu (Form Schemas), mô tả tiếng Việt chuẩn cho toàn bộ
79 trường của PhoATIS (INTERSPEECH 2021) và 10 trường của PhoNER_COVID19 (NAACL 2021),
cùng bí danh khóa (Schema Key Aliases) phục vụ huấn luyện tổng quát hóa lược đồ động.
"""
from __future__ import annotations

PHOATIS_SLOT_DESCRIPTIONS: dict[str, str] = {
    "aircraft_code": "Mã loại máy bay (ví dụ: 747, m80)",
    "airline_code": "Mã viết tắt hãng hàng không (ví dụ: vna, vn, vj)",
    "airline_name": "Tên hãng hàng không vận chuyển",
    "airport_code": "Mã sân bay viết tắt",
    "airport_name": "Tên sân bay được đề cập",
    "arrive_date.date_relative": "Mốc ngày hạ cánh tương đối (ví dụ: tuần sau)",
    "arrive_date.day_name": "Thứ trong tuần của ngày hạ cánh (ví dụ: thứ hai, chủ nhật)",
    "arrive_date.day_number": "Ngày dương lịch hạ cánh (ví dụ: ngày 14)",
    "arrive_date.month_name": "Tháng hạ cánh (ví dụ: tháng sáu, tháng 8)",
    "arrive_date.today_relative": "Ngày hạ cánh so với hôm nay (ví dụ: ngày mai, hôm nay)",
    "arrive_time.end_time": "Giờ kết thúc khung thời gian hạ cánh",
    "arrive_time.period_mod": "Từ bổ nghĩa buổi hạ cánh (ví dụ: đầu, cuối)",
    "arrive_time.period_of_day": "Buổi hạ cánh trong ngày (ví dụ: sáng, chiều, tối)",
    "arrive_time.start_time": "Giờ bắt đầu khung thời gian hạ cánh",
    "arrive_time.time": "Giờ hạ cánh cụ thể (ví dụ: 9 giờ tối, 17 giờ)",
    "arrive_time.time_relative": "Quan hệ thời gian hạ cánh (ví dụ: trước, sau, khoảng)",
    "city_name": "Tên thành phố liên quan chung",
    "booking_class": "Hạng đặt chỗ vé máy bay",
    "class_type": "Hạng ghế vé máy bay (ví dụ: hạng nhất, hạng thương gia, hạng phổ thông)",
    "compartment": "Khoang hành khách trên máy bay",
    "connect": "Yêu cầu chuyến bay có nối chuyến / quá cảnh",
    "cost_relative": "Mức giá vé tương đối (ví dụ: rẻ nhất, đắt nhất, dưới)",
    "day_name": "Thứ trong tuần nói chung",
    "day_number": "Ngày trong tháng nói chung",
    "days_code": "Mã ngày hoạt động trong tuần",
    "depart_date.date_relative": "Mốc ngày khởi hành tương đối (ví dụ: tới, tuần sau)",
    "depart_date.day_name": "Thứ khởi hành trong tuần (ví dụ: thứ hai, thứ sáu, chủ nhật)",
    "depart_date.day_number": "Ngày dương lịch khởi hành (ví dụ: ngày 15, 20)",
    "depart_date.month_name": "Tháng khởi hành (ví dụ: tháng 7, tháng tám)",
    "depart_date.today_relative": "Ngày khởi hành so với hôm nay (ví dụ: hôm nay, ngày mai)",
    "depart_date.year": "Năm khởi hành",
    "depart_time.end_time": "Giờ kết thúc khung thời gian khởi hành",
    "depart_time.period_mod": "Từ bổ nghĩa buổi khởi hành (ví dụ: sáng sớm, cuối buổi)",
    "depart_time.period_of_day": "Buổi khởi hành trong ngày (ví dụ: sáng, buổi chiều, buổi tối, đêm)",
    "depart_time.start_time": "Giờ bắt đầu khung thời gian khởi hành",
    "depart_time.time": "Giờ khởi hành cụ thể (ví dụ: 8 giờ sáng, 5 giờ chiều)",
    "depart_time.time_relative": "Quan hệ thời gian khởi hành (ví dụ: trước, sau, vào khoảng)",
    "economy": "Yêu cầu vé hạng phổ thông / tiết kiệm",
    "fare_amount": "Số tiền giá vé cụ thể (ví dụ: 2 triệu đồng)",
    "fare_basis_code": "Mã cơ sở giá vé hàng không (ví dụ: q, y, qo)",
    "flight_days": "Các ngày có lịch bay trong tuần (ví dụ: hàng ngày)",
    "flight_mod": "Đặc tính chuyến bay (ví dụ: sớm nhất, đầu tiên, cuối cùng, bay thẳng)",
    "flight_number": "Số hiệu chuyến bay cụ thể",
    "flight_stop": "Số điểm dừng hoặc yêu cầu bay thẳng / không dừng",
    "flight_time": "Thời lượng bay hoặc lịch giờ bay",
    "fromloc.airport_code": "Mã sân bay khởi hành",
    "fromloc.airport_name": "Tên sân bay khởi hành (ví dụ: sân bay nội bài, tân sơn nhất)",
    "fromloc.city_name": "Thành phố đi / nơi khởi hành",
    "fromloc.state_code": "Mã bang/vùng nơi khởi hành",
    "fromloc.state_name": "Tên bang/tỉnh nơi khởi hành",
    "meal": "Yêu cầu phục vụ bữa ăn trên chuyến bay",
    "meal_code": "Mã ký hiệu suất ăn",
    "meal_description": "Loại bữa ăn cụ thể (ví dụ: bữa sáng, bữa trưa, bữa tối, đồ ăn nhẹ)",
    "mod": "Từ bổ nghĩa điều kiện truy vấn",
    "month_name": "Tên tháng nói chung",
    "or": "Từ nối lựa chọn (hoặc)",
    "period_of_day": "Buổi trong ngày nói chung",
    "restriction_code": "Mã điều kiện hạn chế vé",
    "return_date.date_relative": "Mốc ngày bay về tương đối",
    "return_date.day_name": "Thứ bay về trong tuần",
    "return_date.day_number": "Ngày dương lịch bay về",
    "return_date.month_name": "Tháng bay về",
    "return_date.today_relative": "Ngày bay về so với hôm nay",
    "return_time.period_mod": "Từ bổ nghĩa buổi bay về",
    "return_time.period_of_day": "Buổi bay về trong ngày",
    "round_trip": "Loại hành trình vé (ví dụ: khứ hồi, một chiều)",
    "state_code": "Mã bang/vùng nói chung",
    "state_name": "Tên bang/tỉnh nói chung",
    "stoploc.airport_code": "Mã sân bay nối chuyến / quá cảnh",
    "stoploc.airport_name": "Tên sân bay nối chuyến / quá cảnh",
    "stoploc.city_name": "Thành phố nối chuyến / điểm dừng trung gian",
    "stoploc.state_code": "Mã bang/vùng điểm quá cảnh",
    "time": "Thời gian cụ thể nói chung",
    "time_relative": "Quan hệ thời gian nói chung",
    "today_relative": "Mốc ngày tương đối so với hôm nay",
    "toloc.airport_code": "Mã sân bay đến",
    "toloc.airport_name": "Tên sân bay đến (hạ cánh)",
    "toloc.city_name": "Thành phố đến / điểm hạ cánh",
    "toloc.country_name": "Quốc gia đến",
    "toloc.state_code": "Mã bang/vùng nơi đến",
    "toloc.state_name": "Tên bang/tỉnh nơi đến",
    "transport_type": "Loại phương tiện trung chuyển mặt đất (ví dụ: taxi, xe buýt, xe thuê)",
}

# 10 trường biểu mẫu y tế / dịch tễ của PhoNER_COVID19 (Zero-shot Out-of-Domain)
PHONER_SLOT_DESCRIPTIONS: dict[str, str] = {
    "PATIENT_ID": "Mã số hoặc số hiệu bệnh nhân (chỉ ghi mã/số như 416, 34, BN17; không kèm chữ 'bệnh nhân')",
    "NAME": "Họ tên hoặc tên viết tắt của cá nhân / người bệnh (ví dụ: H.T.P, Nguyễn Văn A)",
    "AGE": "Số tuổi của bệnh nhân hoặc người liên quan (chỉ ghi con số, ví dụ: 47, 51)",
    "GENDER": "Giới tính được nêu rõ trong câu (nam hoặc nữ)",
    "JOB": "Nghề nghiệp, vị trí công việc của người bệnh (ví dụ: bán tạp hoá, tiếp viên, bác sĩ)",
    "LOCATION": "Địa điểm, địa chỉ, phường/quận, tỉnh/thành phố hoặc quốc gia (nhiều nơi phân tách bằng '; ')",
    "ORGANIZATION": "Tên cơ quan, bệnh viện, sở y tế hoặc tổ chức (ví dụ: Bệnh viện Chợ Rẫy, Sở Y tế Bình Thuận)",
    "SYMPTOM_AND_DISEASE": "Triệu chứng lâm sàng hoặc tên bệnh lý ghi nhận (ví dụ: sốt, ho, xơ phổi rất nhiều)",
    "TRANSPORTATION": "Phương tiện giao thông hoặc số hiệu chuyến bay/chuyến xe (ví dụ: VN54, VJ458)",
    "DATE": "Ngày tháng hoặc mốc thời gian cụ thể trong câu (ví dụ: 24-7, 29-2; nhiều mốc phân tách bằng '; ')",
}

# Bí danh khóa tiếng Việt / trung tính để ép SLM học đọc mô tả lược đồ (GoLLIE-style Schema Aliasing)
PHOATIS_KEY_ALIASES: dict[str, list[str]] = {
    "fromloc.city_name": ["thanh_pho_di", "diem_khoi_hanh", "origin_city"],
    "toloc.city_name": ["thanh_pho_den", "diem_den", "destination_city"],
    "stoploc.city_name": ["diem_qua_canh", "thanh_pho_noi_chuyen", "stopover_city"],
    "airline_name": ["hang_hang_khong", "ten_hang_bay", "carrier_name"],
    "airline_code": ["ma_hang_bay", "ky_hieu_hang"],
    "depart_date.day_name": ["thu_khoi_hanh", "ngay_thu_di"],
    "depart_date.day_number": ["ngay_di_duong_lich", "so_ngay_di"],
    "depart_date.month_name": ["thang_khoi_hanh", "thang_bay_di"],
    "depart_time.period_of_day": ["buoi_khoi_hanh", "khung_buoi_di"],
    "depart_time.time": ["gio_khoi_hanh", "thoi_gian_bay_di"],
    "arrive_time.time": ["gio_ha_canh", "thoi_gian_den"],
    "arrive_date.day_name": ["thu_ha_canh", "ngay_thu_den"],
    "return_date.day_name": ["thu_bay_ve", "ngay_thu_ve"],
    "round_trip": ["loai_hanh_trinh", "kieu_ve"],
    "class_type": ["hang_ghe", "loai_ghe"],
    "cost_relative": ["muc_gia_tuong_doi", "tieu_chi_gia"],
    "fare_amount": ["so_tien_ve", "gia_ve"],
    "flight_mod": ["dac_tinh_chuyen_bay", "yeu_cau_chuyen"],
    "flight_number": ["so_hieu_chuyen_bay", "ma_chuyen_bay"],
    "meal_description": ["loai_bua_an", "suat_an"],
    "transport_type": ["phuong_tien_mat_dat", "xe_trung_chuyen"],
}

SYSTEM_INSTRUCTION = (
    "Bạn là mô hình trích xuất và chuẩn hóa dữ liệu điền biểu mẫu tiếng Việt theo lược đồ động (Form Schema). "
    "Đọc 'Câu nhập' (có thể bị mất dấu hoặc viết tắt) và 'Form Schema', sau đó chỉ trả về đúng 1 đối tượng JSON duy nhất:\n"
    "1. Trường có thông tin trong câu: điền giá trị tiếng Việt chuẩn đã khôi phục đầy đủ dấu và bung từ viết tắt. "
    "Nếu cùng một trường có nhiều giá trị khác nhau trong câu, nối chúng theo thứ tự xuất hiện bằng '; '.\n"
    "2. Trường KHÔNG được nhắc tới trong câu: bắt buộc gán giá trị null (tuyệt đối không tự suy diễn hay bịa giá trị mặc định)."
)


def build_user_prompt(utterance: str, schema_items: list[tuple[str, str]]) -> str:
    schema_lines = "\n".join(f"- {key}: {desc}" for key, desc in schema_items)
    return f'Câu nhập: "{utterance}"\n\nForm Schema:\n{schema_lines}'
