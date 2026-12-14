"""
Tạo file mẫu Word (.docx) cho Đơn xin nghỉ phép chuẩn tiếng Việt
với các biến Jinja2 để docxtpl tự động điền từ JSON của SLM.
"""
from pathlib import Path
from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH


def create_leave_form_template(output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()

    # Cài font mặc định Times New Roman (chuẩn văn bản hành chính Việt Nam)
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(13)

    # Quốc hiệu - Tiêu ngữ
    p1 = doc.add_paragraph()
    p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = p1.add_run("CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM\n")
    r1.bold = True
    r1.font.size = Pt(13)
    r2 = p1.add_run("Độc lập - Tự do - Hạnh phúc\n")
    r2.bold = True
    r2.font.size = Pt(13)
    r3 = p1.add_run("-------------------")
    r3.font.size = Pt(12)

    # Tiêu đề đơn
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_before = Pt(12)
    title.paragraph_format.space_after = Pt(12)
    rt = title.add_run("ĐƠN XIN NGHỈ PHÉP")
    rt.bold = True
    rt.font.size = Pt(16)

    # Kính gửi
    kg = doc.add_paragraph()
    r_kg = kg.add_run("Kính gửi: ")
    r_kg.bold = True
    kg.add_run("Ban Giám đốc và Phòng Nhân sự")

    # Các trường thông tin (Jinja2 placeholders)
    fields = [
        ("Họ và tên: ", "{{ ho_ten }}"),
        ("Phòng ban: ", "{{ phong_ban }}"),
        ("Chức vụ: ", "{{ chuc_vu }}"),
        ("Số điện thoại liên hệ: ", "{{ so_dien_thoai }}"),
        ("Thời gian xin nghỉ: ", "Từ ngày {{ tu_ngay }} đến hết ngày {{ den_ngay }} (Tổng: {{ so_ngay_nghi }} ngày)"),
        ("Lý do xin nghỉ: ", "{{ ly_do }}"),
        ("Người nhận bàn giao công việc: ", "{{ nguoi_ban_giao }}"),
    ]

    for label, placeholder in fields:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(6)
        rl = p.add_run(label)
        rl.bold = True
        p.add_run(placeholder)

    # Cam kết
    cam_ket = doc.add_paragraph()
    cam_ket.paragraph_format.space_before = Pt(8)
    cam_ket.add_run(
        "Tôi cam kết đã sắp xếp và bàn giao đầy đủ công việc trong thời gian nghỉ phép. "
        "Kính mong Ban Giám đốc và Phòng Nhân sự xem xét chấp thuận.\n"
        "Tôi xin chân thành cảm ơn!"
    )

    # Ngày ký và chữ ký
    sign = doc.add_paragraph()
    sign.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    sign.paragraph_format.space_before = Pt(16)
    sign.add_run("Ngày {{ ngay_viet_don }}\n").italic = True
    rs = sign.add_run("Người làm đơn\n\n\n")
    rs.bold = True
    sign.add_run("{{ ho_ten }}")

    doc.save(str(output_path))
    print(f"[OK] Đã tạo template Word tại: {output_path}")


if __name__ == "__main__":
    create_leave_form_template(Path("templates/don_xin_nghi_phep.docx"))
