"""Generate the 20-slide Seminar presentation (.pptx) with embedded real charts & verified metrics.

Produces:
    reports/Talking_Pictures_for_the_Blind_Seminar.pptx

All numbers strictly match:
    - reports/unified_team_ablation.md (6-model Test N=236 & Verified Gold-60)
    - reports/tai_judge_eval.md (6-model gemini-3.5-flash-lite Judge N=50)
    - reports/sang_history_eval.md & reports/sang_tts_e2_eval.md
    - reports/dat_quality_gate_eval.md & reports/dat_eda_report.md
    - reports/final_seminar_20_slides.md

Usage:
    python reports/build_seminar_pptx.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHARTS_DIR = PROJECT_ROOT / "reports" / "charts"
OUT_PPTX = PROJECT_ROOT / "reports" / "Talking_Pictures_for_the_Blind_Seminar.pptx"

# Editorial Academic Palette (Vietnamese History + Modern AI)
NAVY = RGBColor(15, 31, 61)        # #0F1F3D
NAVY_MID = RGBColor(29, 53, 87)    # #1D3557
IVORY = RGBColor(250, 248, 244)    # #FAF8F4
WHITE = RGBColor(255, 255, 255)    # #FFFFFF
BORDER = RGBColor(220, 226, 235)   # #DCE2EB
INK = RGBColor(24, 34, 48)         # #182230
MUTED = RGBColor(82, 96, 117)      # #526075
CRIMSON = RGBColor(185, 28, 28)    # #B91C1C
GOLD = RGBColor(217, 119, 6)       # #D97706
GOLD_SOFT = RGBColor(254, 243, 199)# #FEF3C7
TEAL = RGBColor(15, 118, 110)      # #0F766E
TEAL_SOFT = RGBColor(204, 251, 241)# #CCFBF1
BLUE = RGBColor(29, 78, 216)       # #1D4ED8
BLUE_SOFT = RGBColor(219, 234, 254)# #DBEAFE
PURPLE = RGBColor(126, 34, 206)    # #7E22CE
PURPLE_SOFT = RGBColor(243, 232, 255)
RED_SOFT = RGBColor(254, 226, 226)
ROW_ALT = RGBColor(244, 247, 251)
ROW_HI = RGBColor(232, 245, 238)

FONT_NAME = "Segoe UI"

TRACK_COLORS = {
    "Tài": (BLUE, BLUE_SOFT),
    "Bản": (TEAL, TEAL_SOFT),
    "Đạt": (GOLD, GOLD_SOFT),
    "Sang": (PURPLE, PURPLE_SOFT),
    "Cả nhóm": (NAVY, BLUE_SOFT),
}


def _set_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_rect(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor,
    line_color: Optional[RGBColor] = None,
    line_pt: float = 0.75,
    rounded: bool = False,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(
        shape_type, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    if rounded:
        try:
            shp.adjustments[0] = 0.06
        except Exception:
            pass
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if line_color is not None:
        shp.line.color.rgb = line_color
        shp.line.width = Pt(line_pt)
    else:
        shp.line.fill.background()
    return shp


def _add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str = "",
    font_size: float = 12,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = INK,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    margin: Tuple[float, float, float, float] = (0.04, 0.04, 0.04, 0.04),
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left, tf.margin_right, tf.margin_top, tf.margin_bottom = [Inches(m) for m in margin]
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        r = p.add_run()
        r.text = text
        r.font.name = FONT_NAME
        r.font.size = Pt(font_size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color
    return tb


def _add_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    items: Sequence[Tuple[str, str]],
    font_size: float = 11.5,
    lead_color: RGBColor = NAVY,
    body_color: RGBColor = INK,
    space_after: float = 6,
    bullet_char: str = "▸ ",
):
    tb = _add_textbox(slide, left, top, width, height, margin=(0.05, 0.05, 0.04, 0.04))
    tf = tb.text_frame
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.15
        if bullet_char:
            rb = p.add_run()
            rb.text = bullet_char
            rb.font.name = FONT_NAME
            rb.font.size = Pt(font_size)
            rb.font.bold = True
            rb.font.color.rgb = GOLD if lead_color == NAVY else lead_color
        if lead:
            rl = p.add_run()
            rl.text = lead + (" " if body else "")
            rl.font.name = FONT_NAME
            rl.font.size = Pt(font_size)
            rl.font.bold = True
            rl.font.color.rgb = lead_color
        if body:
            rt = p.add_run()
            rt.text = body
            rt.font.name = FONT_NAME
            rt.font.size = Pt(font_size)
            rt.font.color.rgb = body_color
    return tb


def _add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: Optional[str] = None,
    accent: RGBColor = NAVY,
    fill_color: RGBColor = WHITE,
    title_size: float = 12.5,
):
    _add_rect(slide, left, top, width, height, fill_color, line_color=BORDER, line_pt=0.9, rounded=True)
    if accent is not None:
        _add_rect(slide, left + 0.02, top + 0.02, width - 0.04, 0.06, accent)
    if title:
        _add_textbox(
            slide,
            left + 0.14,
            top + 0.12,
            width - 0.28,
            0.34,
            text=title,
            font_size=title_size,
            bold=True,
            color=accent,
        )


def _add_picture_fit(
    slide,
    img_path: Path,
    left: float,
    top: float,
    max_w: float,
    max_h: float,
    caption: Optional[str] = None,
    framed: bool = True,
):
    if not img_path.exists():
        _add_card(slide, left, top, max_w, max_h, title=f"[Missing: {img_path.name}]", accent=CRIMSON)
        return
    cap_h = 0.26 if caption else 0.0
    pad = 0.08 if framed else 0.0
    if framed:
        _add_rect(slide, left, top, max_w, max_h, WHITE, line_color=BORDER, line_pt=0.9, rounded=True)
    avail_w = max_w - 2 * pad
    avail_h = max_h - 2 * pad - cap_h
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = min(avail_w / iw, avail_h / ih)
    w = iw * ratio
    h = ih * ratio
    x = left + pad + (avail_w - w) / 2.0
    y = top + pad + (avail_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))
    if caption:
        _add_textbox(
            slide,
            left + 0.08,
            top + max_h - cap_h - 0.02,
            max_w - 0.16,
            cap_h,
            text=caption,
            font_size=8.5,
            italic=True,
            color=MUTED,
            align=PP_ALIGN.CENTER,
        )


def _add_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths: Optional[Sequence[float]] = None,
    font_size: float = 9.5,
    highlight_rows: Optional[Iterable[int]] = None,
):
    hi = set(highlight_rows or [])
    n_rows = len(rows) + 1
    n_cols = len(headers)
    tbl_shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = tbl_shape.table
    if col_widths:
        total_w = sum(col_widths)
        for ci, cw in enumerate(col_widths):
            tbl.columns[ci].width = Inches(width * cw / total_w)

    for ci, htext in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = cell.margin_right = Inches(0.05)
        cell.margin_top = cell.margin_bottom = Inches(0.03)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = htext
        r.font.name = FONT_NAME
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = WHITE

    for ri, row in enumerate(rows):
        is_hi = ri in hi
        bg = ROW_HI if is_hi else (WHITE if ri % 2 == 0 else ROW_ALT)
        for ci, val in enumerate(row):
            cell = tbl.cell(ri + 1, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = cell.margin_right = Inches(0.05)
            cell.margin_top = cell.margin_bottom = Inches(0.025)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
            text = str(val)
            bold_cell = is_hi and ci == 0
            if text.startswith("**") and text.endswith("**"):
                text = text[2:-2]
                bold_cell = True
            r = p.add_run()
            r.text = text
            r.font.name = FONT_NAME
            r.font.size = Pt(font_size)
            r.font.bold = bold_cell
            r.font.color.rgb = TEAL if (is_hi and bold_cell) else INK
    return tbl_shape


def _add_chrome(
    slide,
    slide_num: int,
    section_label: str,
    title: str,
    presenter: str,
    subtitle: Optional[str] = None,
) -> None:
    _set_bg(slide, IVORY)
    # Top slim accent bar
    _add_rect(slide, 0, 0, 13.333, 0.08, NAVY)
    _add_rect(slide, 0, 0, 2.8, 0.08, CRIMSON)

    # Section tag + Presenter pill
    _add_textbox(
        slide, 0.55, 0.18, 8.5, 0.24,
        text=section_label.upper(),
        font_size=9.0, bold=True, color=CRIMSON,
    )
    fg, bg = TRACK_COLORS.get(presenter, (NAVY, BLUE_SOFT))
    pill = _add_rect(slide, 11.35, 0.18, 1.45, 0.30, bg, line_color=fg, line_pt=0.8, rounded=True)
    pill.text_frame.word_wrap = False
    p = pill.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = f"Track: {presenter}"
    r.font.name = FONT_NAME
    r.font.size = Pt(9.5)
    r.font.bold = True
    r.font.color.rgb = fg

    # Title + optional subtitle
    _add_textbox(
        slide, 0.55, 0.42, 10.7, 0.46,
        text=title, font_size=21.5, bold=True, color=NAVY,
    )
    if subtitle:
        _add_textbox(
            slide, 0.55, 0.88, 12.2, 0.28,
            text=subtitle, font_size=10.5, italic=True, color=MUTED,
        )

    # Bottom footer line + slide number
    _add_rect(slide, 0.55, 7.06, 12.23, 0.015, BORDER)
    _add_textbox(
        slide, 0.55, 7.11, 9.8, 0.28,
        text="Talking Pictures for the Blind · Sách Tranh & SGK Lịch Sử Việt Nam · Nhóm Đạt · Bản · Sang · Tài",
        font_size=8.5, color=MUTED,
    )
    _add_textbox(
        slide, 11.55, 7.11, 1.23, 0.28,
        text=f"{slide_num} / 20",
        font_size=9.0, bold=True, color=NAVY, align=PP_ALIGN.RIGHT,
    )


def _add_kpi_pill(
    slide, left: float, top: float, width: float, height: float,
    value: str, label: str, accent: RGBColor = TEAL, dark: bool = False,
):
    bg = NAVY_MID if dark else WHITE
    border_c = accent if dark else BORDER
    _add_rect(slide, left, top, width, height, bg, line_color=border_c, line_pt=1.0, rounded=True)
    _add_rect(slide, left, top + 0.08, 0.07, height - 0.16, accent)
    _add_textbox(
        slide, left + 0.16, top + 0.07, width - 0.22, height * 0.52,
        text=value, font_size=17.5, bold=True, color=GOLD if dark else accent,
    )
    _add_textbox(
        slide, left + 0.16, top + height * 0.52, width - 0.22, height * 0.42,
        text=label, font_size=9.2, color=WHITE if dark else MUTED,
    )


def build_presentation() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1 — Trang Bìa (Tài)
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    _set_bg(s1, NAVY)
    _add_rect(s1, 0, 0, 0.22, 7.5, CRIMSON)
    _add_rect(s1, 0.22, 0, 0.06, 7.5, GOLD)

    _add_textbox(
        s1, 0.85, 0.65, 8.2, 0.35,
        text="ĐỒ ÁN CUỐI KỲ · XỬ LÝ NGÔN NGỮ TỰ NHIÊN / MÔ HÌNH NGÔN NGỮ (NLP / LM)",
        font_size=10.5, bold=True, color=GOLD,
    )
    _add_textbox(
        s1, 0.85, 1.12, 8.3, 1.55,
        text="Talking Pictures for the Blind",
        font_size=38, bold=True, color=WHITE,
    )
    _add_textbox(
        s1, 0.85, 2.02, 8.3, 1.1,
        text="OCR-Aware & Context-Grounded Vietnamese Dense Captioning\n+ Assistive TTS cho Sách Tranh & SGK Lịch Sử Việt Nam",
        font_size=18.5, bold=False, color=RGBColor(219, 234, 254),
    )
    _add_textbox(
        s1, 0.85, 3.15, 8.1, 0.85,
        text=(
            "Chuyển đổi 1.629 hình minh họa lịch sử Việt Nam (tranh vẽ, bản đồ chiến dịch, biểu đồ, dòng thời gian) "
            "thành mô tả tiếng Việt trung thực lịch sử và giọng đọc trợ năng 3 mức độ cho học sinh khiếm thị."
        ),
        font_size=12.0, color=RGBColor(203, 213, 225),
    )

    # 4 KPI pills
    kpis = [
        ("1.629 ảnh", "14 cuốn Lịch sử VN", GOLD),
        ("60 / 60", "Gold Test xác minh mắt", TEAL),
        ("92,12% F1", "Hybrid OCR tiếng Việt", RGBColor(192, 132, 252)),
        ("6 mô hình", "Ablation & Judge 1→5", RGBColor(96, 165, 250)),
    ]
    for idx, (val, lbl, col) in enumerate(kpis):
        _add_kpi_pill(s1, 0.85 + idx * 2.05, 4.25, 1.92, 0.92, val, lbl, accent=col, dark=True)

    # Team bar
    _add_rect(s1, 0.85, 5.55, 8.1, 1.25, NAVY_MID, line_color=RGBColor(51, 78, 115), line_pt=1.0, rounded=True)
    _add_textbox(
        s1, 1.05, 5.66, 7.7, 0.30,
        text="NHÓM THỰC HIỆN (4 THÀNH VIÊN — 25% × 4)",
        font_size=9.5, bold=True, color=GOLD,
    )
    members = [
        ("Đạt · Track A", "EDA, Gold-60, QualityGate, B1/E1"),
        ("Bản · Track B", "Grounded E2/E3, Verifier, Evaluator"),
        ("Sang · Track C", "Hybrid OCR+XY-Cut, Adaptive, TTS"),
        ("Tài · Track D", "B0, Entity/Judge, Web Demo WCAG"),
    ]
    for i, (m_name, m_desc) in enumerate(members):
        col_x = 1.05 + (i % 2) * 3.95
        row_y = 6.02 + (i // 2) * 0.36
        _add_textbox(s1, col_x, row_y, 1.35, 0.30, text=m_name, font_size=10.0, bold=True, color=WHITE)
        _add_textbox(s1, col_x + 1.32, row_y, 2.55, 0.30, text=m_desc, font_size=9.5, color=RGBColor(203, 213, 225))

    # Right visual showcase card (real cover image)
    cover_img = PROJECT_ROOT / "Dataset" / "Hai Ba Trung" / "Hai Ba Trung_Crop" / "figure_page2_0.png"
    _add_picture_fit(
        s1, cover_img, 9.35, 1.15, 3.45, 4.35,
        caption="Ví dụ thật: Bìa Tập 6 — Hai Bà Trưng (Dataset/)", framed=True,
    )
    _add_textbox(
        s1, 9.35, 5.65, 3.45, 1.1,
        text="Khoa CNTT — Trường ĐH Khoa học Tự nhiên, ĐHQG-HCM\nGitHub: 24122050S/NLP-Final-Exam-Talking-pictures-for-the-Blind",
        font_size=9.0, color=RGBColor(148, 163, 184), align=PP_ALIGN.CENTER,
    )

    # =========================================================================
    # SLIDE 2 — Giới Thiệu & Động Lực (Tài)
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    _add_chrome(
        s2, 2, "1. Giới thiệu & Động lực",
        "Khoảng Trống Tiếp Cận Hình Minh Họa Lịch Sử Của Học Sinh Khiếm Thị",
        "Tài",
        "Văn bản thuần đọc được bằng Braille/Screen Reader, nhưng 1.629 hình minh họa SGK Lịch sử vẫn là 'vùng mù'.",
    )
    _add_card(s2, 0.55, 1.32, 5.75, 5.45, title="Bối cảnh thực tế tại Việt Nam", accent=NAVY)
    _add_bullets(
        s2, 0.72, 1.82, 5.40, 4.75,
        [
            ("Mất thông tin thị giác cốt lõi:", "Bản đồ chiến dịch, dòng thời gian, biểu đồ kinh tế và tranh lịch sử trong Lịch sử Việt Nam bằng tranh & SGK Lịch sử – Địa lí 6–9 không thể tiếp cận bằng công cụ đọc màn hình thông thường."),
            ("Hạn chế của Captioning truyền thống:", "Các mô hình như BLIP / VizWiz chỉ sinh câu tiếng Anh ngắn 10–15 từ cho ảnh đời thường, hoàn toàn thất bại với mô tả học thuật tiếng Việt dài ~342 từ."),
            ("Rủi ro kiến thức giáo dục:", "Một câu mô tả bịa mốc năm hoặc nhầm thời kỳ lịch sử có thể làm học sinh khiếm thị tiếp thu sai hoàn toàn kiến thức bài học."),
            ("Mục tiêu kép của đồ án:", "Đạt chuẩn đánh giá học thuật nghiêm ngặt (Ablation 6 mô hình + Gold-60 + Judge) đồng thời tạo sản phẩm Web Demo trợ năng thực tế."),
        ],
        font_size=12.0, space_after=11,
    )

    challenges = [
        ("01 · Ảo Giác Lịch Sử Nghiêm Trọng", CRIMSON, RED_SOFT,
         "Nhãn tổng hợp & VLM zero-shot thường xuyên bịa thời đại: bìa Hai Bà Trưng bị tả 'kháng chiến chống Pháp', lược đồ Việt Bắc 1947 bị bịa thành 'chiến dịch Bình Lộc 1950', ảnh 1945 bị thành 'Pakistan 1947'."),
        ("02 · Bố Cục Nhiều Cột, Dấu Tiếng Việt & Watermark", GOLD, GOLD_SOFT,
         "52,2% hình SGK chứa chữ dày đặc trên sơ đồ, bảng biểu, bản đồ kèm watermark NXB; OCR phổ thông đọc sai dấu và trộn thứ tự cột."),
        ("03 · Quá Tải Nghe TTS & Rác Định Dạng AI", TEAL, TEAL_SOFT,
         "Mô tả gốc dài trung vị 344 từ, có tới 92,5% dính Markdown (**, #), 66,7% chứa lời mở đầu kiểu AI và lặp từ 14,2% dưới greedy decoding."),
    ]
    for i, (ctitle, ccol, cbg, cdesc) in enumerate(challenges):
        top_y = 1.32 + i * 1.88
        _add_rect(s2, 6.55, top_y, 6.23, 1.70, WHITE, line_color=BORDER, line_pt=0.9, rounded=True)
        _add_rect(s2, 6.55, top_y, 0.14, 1.70, ccol)
        _add_textbox(s2, 6.85, top_y + 0.14, 5.75, 0.34, text=ctitle, font_size=13.0, bold=True, color=ccol)
        _add_textbox(s2, 6.85, top_y + 0.52, 5.75, 1.08, text=cdesc, font_size=11.3, color=INK)

    # =========================================================================
    # SLIDE 3 — Mô Tả Bài Toán: Phát Biểu, Phạm Vi & I/O (Tài)
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    _add_chrome(
        s3, 3, "2. Mô tả bài toán",
        "Phát Biểu Bài Toán, Đầu Vào / Đầu Ra & Ví Dụ Minh Họa Thật",
        "Tài",
        "Phạm vi tập trung hoàn toàn vào sách tranh & SGK Lịch sử Việt Nam (loại bỏ bài toán vật cản giao thông).",
    )
    _add_card(s3, 0.55, 1.32, 7.15, 2.15, title="Đầu vào (Input)", accent=BLUE)
    _add_bullets(
        s3, 0.72, 1.78, 6.82, 1.58,
        [
            ("Ảnh hình minh họa:", "Ảnh figure_pageX_Y.png cắt từ sách tranh / SGK hoặc ảnh chụp trang sách (có thể tối, mờ, nghiêng)."),
            ("Ngữ cảnh trang (tùy chọn):", "Metadata cuốn sách (Tên sách, Picture Book / SGK) và trích đoạn văn bản trang text_in_image."),
            ("Tùy chỉnh người khiếm thị:", "3 mức nghe (concise ≤ 38w / medium ≤ 90w / detailed ≤ 220w) & tốc độ đọc 0.8x – 1.5x."),
        ],
        font_size=11.2, space_after=6,
    )
    _add_card(s3, 0.55, 3.65, 7.15, 3.18, title="Đầu ra 4 Tầng (Structured Assistive Output)", accent=TEAL)
    _add_bullets(
        s3, 0.72, 4.10, 6.82, 2.60,
        [
            ("1. Kiểm định chất lượng ảnh:", "Cờ is_usable; nếu mờ/tối/độ phân giải thấp → ngắt mạch và đọc lời nhắc chụp lại."),
            ("2. Văn bản OCR chuẩn đọc:", "ocr_text đúng dấu tiếng Việt, giữ thứ tự cột/dòng thời gian và xóa watermark."),
            ("3. Mô tả lịch sử có neo ngữ cảnh:", "Mô tả tiếng Việt đầy đủ kèm confidence ∈ [0, 1] và cờ cảnh báo is_uncertain."),
            ("4. Thuyết minh & Âm thanh MP3:", "Xóa 100% Markdown, chuẩn hóa TCN / số La Mã và tổng hợp giọng Edge-TTS."),
        ],
        font_size=11.2, space_after=7,
    )

    # Right real example card
    _add_card(s3, 7.95, 1.32, 4.83, 5.51, title="Ví dụ thật: Bìa Tập 6 — Hai Bà Trưng", accent=CRIMSON)
    _add_picture_fit(s3, cover_img, 8.20, 1.78, 4.33, 2.35, framed=False)
    _add_rect(s3, 8.15, 4.25, 4.43, 0.92, RED_SOFT, line_color=CRIMSON, line_pt=0.7, rounded=True)
    _add_textbox(
        s3, 8.27, 4.31, 4.20, 0.80,
        text="✕ Nhãn gốc / VLM không neo:\nBịa thành 'tài liệu về cuộc kháng chiến chống Pháp' & sai dấu tiếng Việt.",
        font_size=10.2, color=CRIMSON,
    )
    _add_rect(s3, 8.15, 5.30, 4.43, 1.35, TEAL_SOFT, line_color=TEAL, line_pt=0.7, rounded=True)
    _add_textbox(
        s3, 8.27, 5.36, 4.20, 1.24,
        text="✓ Pipeline nhóm đề xuất:\nOCR đọc chuẩn 100%: 'LỊCH SỬ VIỆT NAM BẰNG TRANH — TẬP 6: HAI BÀ TRƯNG' → Neo đúng khởi nghĩa năm 40 SCN, đọc rõ ràng bằng Edge-TTS.",
        font_size=10.2, color=TEAL,
    )

    # =========================================================================
    # SLIDE 4 — Các Hướng Tiếp Cận Liên Quan (Bản)
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    _add_chrome(
        s4, 4, "3. Các hướng tiếp cận liên quan",
        "Tổng Quan Nghiên Cứu & Khoảng Trống Với Sách Lịch Sử Việt Nam",
        "Bản",
        "So sánh 3 nhóm phương pháp hiện có trên tiêu chí độ dài mô tả, dấu tiếng Việt và độ trung thực lịch sử.",
    )
    _add_table(
        s4, 0.55, 1.38, 12.23, 3.85,
        headers=["Hướng tiếp cận", "Đại diện tiêu biểu", "Ưu điểm chính", "Hạn chế với SGK Lịch sử Việt Nam"],
        rows=[
            [
                "**1. General / Blind Scene Captioning**",
                "VizWiz-Captions (Gurari et al., 2020), BLIP, ViT-GPT2",
                "Nhẹ, nhanh, chuẩn hóa tốt cho ảnh chụp đời thường bằng tiếng Anh (10–15 từ).",
                "Không sinh nổi mô tả học thuật tiếng Việt ~342 từ; bỏ sót chữ trong bản đồ, biểu đồ & dòng thời gian.",
            ],
            [
                "**2. OCR-Augmented Captioning**",
                "TextCaps (2020), Multi-Modal Captioning for Visually Impaired (2021)",
                "Kết hợp token OCR vào bộ sinh câu giúp đọc biển báo, nhãn sản phẩm chính xác hơn.",
                "Chưa tối ưu dấu thanh tiếng Việt, không khử watermark SGK và bị rối thứ tự đọc trên sơ đồ nhiều cột.",
            ],
            [
                "**3. Multilingual VLMs + QLoRA**",
                "Qwen2.5-VL-3B, Qwen2-VL-2B (2024–2025), LoRA/QLoRA (2022–2023)",
                "Hỗ trợ độ phân giải động, hiểu văn bản dài tiếng Việt và tinh chỉnh được trên GPU 16GB.",
                "Zero-shot dễ ảo giác (84,3% uncertain, bịa ảnh thành bản đồ); greedy decoding gây lặp câu nặng (14,2%).",
            ],
        ],
        col_widths=[2.4, 2.7, 3.3, 3.8],
        font_size=10.8,
        highlight_rows=[2],
    )
    _add_rect(s4, 0.55, 5.48, 12.23, 1.32, NAVY, rounded=True)
    _add_textbox(
        s4, 0.80, 5.60, 11.73, 0.30,
        text="KẾT LUẬN TỪ KHẢO SÁT TÀI LIỆU",
        font_size=10.5, bold=True, color=GOLD,
    )
    _add_textbox(
        s4, 0.80, 5.92, 11.73, 0.78,
        text=(
            "Chưa có hệ thống đầu-cuối nào kết hợp đồng thời (1) kiểm định chất lượng ảnh chụp sách, "
            "(2) OCR lai bảo toàn thứ tự đọc tiếng Việt, (3) tinh chỉnh QLoRA trên dữ liệu sạch/neo ngữ cảnh kèm bộ lọc ảo giác lịch sử, "
            "và (4) chuẩn hóa giọng đọc trợ năng đa mức độ cho học sinh khiếm thị Việt Nam."
        ),
        font_size=11.5, color=WHITE,
    )

    # =========================================================================
    # SLIDE 5 — Đối Chiếu & 4 Đóng Góp Mới (Bản)
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    _add_chrome(
        s5, 5, "3. Đóng góp của nhóm",
        "Kế Thừa Bài Toán Gốc & 4 Đóng Góp Kỹ Thuật Có Cơ Sở",
        "Bản",
        "Kế thừa khung Talking Pictures for the Blind / VizWiz-Captions và mở rộng sâu cho ngữ cảnh giáo dục lịch sử Việt Nam.",
    )
    contribs = [
        ("01", "Dữ Liệu Lịch Sử VN & Book-Level Split", GOLD,
         "Kiểm định toàn bộ 1.629 hình / 14 đầu sách (0 rò rỉ sách giữa Train/Val/Test), phát hiện 4 lỗi nhãn tổng hợp hệ thống và xác minh trực quan 60/60 mẫu Gold Test Subset."),
        ("02", "Hybrid Vietnamese OCR + XY-Cut + Adaptive", PURPLE,
         "Tách định vị (RapidOCR PP-OCRv6) và nhận diện dấu (VietOCR), khử watermark NXB, sắp thứ tự đọc XY-Cut và Adaptive Preproc → 92,12% Token F1, cache sẵn 1.629 ảnh."),
        ("03", "Cleaned & Grounded QLoRA + Factuality Verifier", TEAL,
         "Thực nghiệm đối chứng đầy đủ 6 mô hình (B0→B1→E1→E2→E3): tăng gấp đôi ROUGE-L (28,04), gấp 4 BLEU-4 (16,79), Judge 1,61→2,57/5 và giảm ảo giác từ 51,9%→14,4%."),
        ("04", "Multi-Level Historical TTS + Web Demo WCAG AAA", BLUE,
         "TTSPlugin làm sạch 100% Markdown trên 236 đầu ra E2, chuẩn hóa TCN/số La Mã, kiểm soát 3 mức nghe, LRU cache 1,39 ms, tích hợp Web Demo phím tắt & Screen Reader."),
    ]
    for i, (num, title_c, col, desc) in enumerate(contribs):
        cx = 0.55 + (i % 2) * 6.26
        cy = 1.38 + (i // 2) * 2.75
        _add_rect(s5, cx, cy, 5.97, 2.52, WHITE, line_color=BORDER, line_pt=0.9, rounded=True)
        badge = _add_rect(s5, cx + 0.18, cy + 0.20, 0.58, 0.52, col, rounded=True)
        bp = badge.text_frame.paragraphs[0]
        bp.alignment = PP_ALIGN.CENTER
        br = bp.add_run()
        br.text = num
        br.font.name = FONT_NAME
        br.font.size = Pt(15)
        br.font.bold = True
        br.font.color.rgb = WHITE
        _add_textbox(s5, cx + 0.90, cy + 0.24, 4.90, 0.45, text=title_c, font_size=13.5, bold=True, color=NAVY)
        _add_textbox(s5, cx + 0.22, cy + 0.88, 5.55, 1.50, text=desc, font_size=11.4, color=INK)

    # =========================================================================
    # SLIDE 6 — Kiến Trúc Hệ Thống 4 Plugin Độc Lập (Bản)
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    _add_chrome(
        s6, 6, "5. Kiến trúc hệ thống",
        "Kiến Trúc 4 Plugin Độc Lập & Thang Thực Nghiệm Ablation 6 Mô Hình",
        "Bản",
        "Toàn bộ module giao tiếp qua 4 dataclass đóng băng tại shared/interfaces.py (0% xung đột Git).",
    )
    _add_textbox(s6, 0.55, 1.30, 12.2, 0.30, text="LUỒNG XỬ LÝ END-TO-END (4 PLUGIN + WEB DEMO)", font_size=10.5, bold=True, color=NAVY)

    stages = [
        ("1. QualityGate", "Đạt · Track A", "Kiểm tra mờ/tối/độ phân giải; ngắt mạch đọc hướng dẫn chụp lại (<30ms).", GOLD),
        ("2. OCR + XY-Cut", "Sang · Track C", "Khử watermark, RapidOCR + VietOCR + XY-Cut + Adaptive Preproc.", PURPLE),
        ("3. Grounded VLM", "Bản · Track B", "QLoRA 4-bit (E1/E2/E3) + HistoricalFactualityVerifier chống ảo giác.", TEAL),
        ("4. Historical TTS", "Sang · Track C", "Xóa Markdown, chuẩn hóa TCN/La Mã, 3 mức nghe, Edge-TTS LRU Cache.", PURPLE),
        ("5. Web Demo", "Tài · Track D", "FastAPI + WCAG AAA + phím tắt + aria-live + đo E2E Latency.", BLUE),
    ]
    for idx, (st_title, st_owner, st_desc, st_col) in enumerate(stages):
        sx = 0.55 + idx * 2.50
        _add_card(s6, sx, 1.66, 2.22, 2.25, title=st_title, accent=st_col, title_size=12.0)
        _add_textbox(s6, sx + 0.12, 2.12, 1.98, 0.28, text=st_owner, font_size=9.5, bold=True, color=MUTED)
        _add_textbox(s6, sx + 0.12, 2.42, 1.98, 1.38, text=st_desc, font_size=10.0, color=INK)
        if idx < 4:
            arr = s6.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(sx + 2.26), Inches(2.65), Inches(0.20), Inches(0.24))
            arr.fill.solid()
            arr.fill.fore_color.rgb = NAVY
            arr.line.fill.background()

    _add_textbox(s6, 0.55, 4.18, 12.2, 0.30, text="THANG THỰC NGHIỆM ABLATION KHOA HỌC (CÙNG TẬP TEST N=236 & GOLD-60)", font_size=10.5, bold=True, color=NAVY)
    ab_steps = [
        ("B0", "Zero-Shot VLM", "Qwen2.5-3B & Qwen2-2B (chỉ ảnh)", MUTED),
        ("B1", "Raw QLoRA", "Fine-tune QLoRA 4-bit nhãn thô", GOLD),
        ("E1", "+ Data Cleaning", "Lọc degenerate, bỏ Markdown/AI", TEAL),
        ("E2", "+ OCR & Context", "Ghép ocr_cache + ngữ cảnh trang", BLUE),
        ("E3", "+ 2B & Verifier", "So sánh Qwen2-2B + lọc ảo giác", PURPLE),
        ("E4", "Full Assistive", "QG + OCR + VLM + 3-level TTS", CRIMSON),
    ]
    for i, (code, name, desc, col) in enumerate(ab_steps):
        ax = 0.55 + i * 2.07
        _add_rect(s6, ax, 4.54, 1.92, 2.18, WHITE, line_color=col, line_pt=1.2, rounded=True)
        hdr = _add_rect(s6, ax, 4.54, 1.92, 0.44, col)
        hp = hdr.text_frame.paragraphs[0]
        hp.alignment = PP_ALIGN.CENTER
        hr = hp.add_run()
        hr.text = code
        hr.font.name = FONT_NAME
        hr.font.size = Pt(13)
        hr.font.bold = True
        hr.font.color.rgb = WHITE
        _add_textbox(s6, ax + 0.08, 5.06, 1.76, 0.36, text=name, font_size=11.0, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
        _add_textbox(s6, ax + 0.08, 5.45, 1.76, 1.15, text=desc, font_size=9.8, color=INK, align=PP_ALIGN.CENTER)

    # =========================================================================
    # SLIDE 7 — Bộ Dữ Liệu Thật & Book-Level Split (Đạt)
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    _add_chrome(
        s7, 7, "4. Dữ liệu & Chia tập",
        "Bộ Dữ Liệu Lịch Sử Việt Nam (1.629 Hình) & Chiến Lược Book-Level Split",
        "Đạt",
        "Chia tập tuyệt đối theo đầu sách (seed=42, 0 rò rỉ sách giữa Train / Val / Test) trong data/manifest.jsonl.",
    )
    _add_card(s7, 0.55, 1.32, 5.65, 2.35, title="Thống kê thực tế Dataset/ (14 cuốn)", accent=GOLD)
    _add_bullets(
        s7, 0.70, 1.76, 5.35, 1.82,
        [
            ("10 cuốn Picture Book:", "Lịch sử Việt Nam bằng tranh — 1.131 hình (22,6% có chữ OCR)."),
            ("4 cuốn SGK Lịch sử & Địa lí 6–9:", "Kết nối tri thức — 498 hình (52,2% có chữ OCR)."),
            ("Khớp 100% ảnh crop:", "1.629 / 1.629 ảnh PNG hợp lệ từ 1.417 trang JSONL."),
            ("Caption siêu dài:", "TB 341,9 từ (trung vị 344, max 6.416) → Dense Captioning."),
        ],
        font_size=10.8, space_after=5,
    )
    _add_table(
        s7, 0.55, 3.86, 5.65, 2.95,
        headers=["Tập", "Cuốn", "PB / SGK", "Tổng (%)", "Has OCR"],
        rows=[
            ["Train", "10", "920 / 263", "1.183 (72,6%)", "349"],
            ["Val", "2", "115 / 95", "210 (12,9%)", "73"],
            ["Test", "2", "96 / 140", "236 (14,5%)", "94"],
            ["**Tổng**", "**14**", "**1.131 / 498**", "**1.629 (100%)**", "**516 (31,7%)**"],
        ],
        col_widths=[1.1, 0.8, 1.35, 1.45, 1.1],
        font_size=10.0,
        highlight_rows=[3],
    )
    _add_picture_fit(
        s7, CHARTS_DIR / "dat_dataset_split_and_books.png",
        6.42, 1.32, 6.36, 5.49,
        caption="Phân bố 14 đầu sách theo Train / Val / Test và tỷ lệ ảnh có chữ OCR (reports/charts/dat_dataset_split_and_books.png)",
    )

    # =========================================================================
    # SLIDE 8 — Kiểm Định Chất Lượng Nhãn Gốc & Gold-60 (Đạt)
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    _add_chrome(
        s8, 8, "4. Kiểm định chất lượng dữ liệu",
        "4 Lỗi Hệ Thống Trong Nhãn Gốc & Tập Gold Test 60/60 Xác Minh Mắt",
        "Đạt",
        "Phát hiện định lượng toàn bộ 1.629 mẫu & kiểm định trực quan 100% tập Gold (Đạt 15 + Bản 15 + Sang 15 + Tài 15).",
    )
    _add_picture_fit(
        s8, CHARTS_DIR / "dat_caption_length_and_defects.png",
        0.55, 1.32, 6.25, 5.49,
        caption="Phân bố độ dài caption trước/sau làm sạch & tỷ lệ lỗi nhãn theo loại sách",
    )
    _add_card(s8, 7.02, 1.32, 5.76, 3.65, title="4 lỗi chất lượng phát hiện trong nhãn gốc", accent=CRIMSON)
    _add_bullets(
        s8, 7.18, 1.78, 5.44, 3.08,
        [
            ("Lặp vô tận (Degenerate):", "4 mẫu dài 3.304–6.416 từ (max rep-4g = 0,98) → sau lọc giảm xuống max 0,38, TB 311,6 từ."),
            ("Nhiễu Markdown (**, #, bullet):", "1.507 / 1.629 (92,51%) mẫu chứa ký hiệu rác cho TTS."),
            ("Lời mở đầu AI:", "1.086 / 1.629 (66,67%) bắt đầu bằng 'Dưới đây là...'."),
            ("Ảo giác lịch sử nghiêm trọng:", "22 mẫu bị gắn cờ tự động + hàng loạt ca sai nặng phát hiện khi soi 60 ảnh Gold."),
        ],
        font_size=11.0, space_after=7,
    )
    _add_rect(s8, 7.02, 5.12, 5.76, 1.69, GOLD_SOFT, line_color=GOLD, line_pt=0.9, rounded=True)
    _add_textbox(
        s8, 7.18, 5.20, 5.44, 0.28,
        text="VÍ DỤ LỖI CỰC NẶNG ĐÃ SỬA TRONG GOLD-60 (60/60 VERIFIED)",
        font_size=9.5, bold=True, color=CRIMSON,
    )
    _add_textbox(
        s8, 7.18, 5.50, 5.44, 1.24,
        text=(
            "• Lược đồ Việt Bắc 1947 → bịa thành 'chiến dịch Bình Lộc 1950 của Việt Minh & Liên Xô'\n"
            "• Quốc huy Việt Nam → gọi 2 bông lúa là '2 cây tre' & sai quốc hiệu\n"
            "• Tranh Hai Bà Trưng → dịch ngược chữ Hán thành 'đầu hàng nhà Hán'; tả cầm 'súng ống'\n"
            "• Ảnh Cách mạng tháng Tám 1945 (Hà Nội) → bịa thành 'độc lập Pakistan 1947'"
        ),
        font_size=9.8, color=INK,
    )

    # =========================================================================
    # SLIDE 9 — QualityGatePlugin & B1 vs E1 (Đạt)
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    _add_chrome(
        s9, 9, "5 & 6. QualityGate & Ablation B1 → E1",
        "QualityGatePlugin (Thuần CPU) & Tác Động Của Làm Sạch Dữ Liệu (B1 → E1)",
        "Đạt",
        "Cố định Qwen2.5-VL-3B QLoRA 4-bit (296 steps, image_only) — chỉ đổi nhãn Raw (B1) sang Cleaned (E1).",
    )
    _add_kpi_pill(s9, 0.55, 1.28, 2.90, 0.82, "0,0% FRR", "0/1.629 ảnh sạch bị từ chối", TEAL)
    _add_kpi_pill(s9, 3.66, 1.28, 2.90, 0.82, "100% F1", "600 mẫu lỗi nặng (6 nhóm)", BLUE)
    _add_kpi_pill(s9, 6.77, 1.28, 2.90, 0.82, "28,24 ms", "QualityGate p50 thuần CPU", GOLD)
    _add_kpi_pill(s9, 9.88, 1.28, 2.90, 0.82, "+1,06 R-L", "E1 thắng B1 mọi độ đo Test", CRIMSON)

    _add_picture_fit(
        s9, CHARTS_DIR / "dat_quality_gate_benchmark.png",
        0.55, 2.24, 5.95, 3.55,
        caption="Benchmark QualityGatePlugin trên 1.629 ảnh sạch + 800 ảnh suy biến",
    )
    _add_picture_fit(
        s9, CHARTS_DIR / "dat_b1_e1_loss.png",
        6.72, 2.24, 6.06, 3.55,
        caption="Đường cong Train/Val Loss của B1 (Raw) vs E1 (Cleaned) — 296 steps",
    )
    _add_rect(s9, 0.55, 5.92, 12.23, 0.96, WHITE, line_color=TEAL, line_pt=1.0, rounded=True)
    _add_textbox(
        s9, 0.72, 5.99, 11.90, 0.84,
        text=(
            "Phát hiện khoa học (Loss–Metric Divergence): B1 có val_loss thấp giả tạo (0,8132 vs 0,8742 của E1) do tập Val thô chứa 3 mẫu lặp vô tận & Markdown dễ đoán; "
            "nhưng trên Test thật (N=236), E1 vượt B1 toàn diện: ROUGE-L 26,98→28,04 | BLEU-4 14,99→16,79 | CIDEr 0,823→0,943 | Entity F1 46,24→48,98 | Judge 2,44→2,55/5."
        ),
        font_size=10.5, color=INK,
    )

    # =========================================================================
    # SLIDE 10 — Phương Pháp Cốt Lõi E2 & Decoding Ablation (Bản)
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    _add_chrome(
        s10, 10, "5. Phương pháp cốt lõi (E2)",
        "OCR & Page-Context Grounded VLM (E2) & Decoding Ablation",
        "Bản",
        "Neo ngữ cảnh 3 tầng kết hợp huấn luyện QLoRA 4-bit và giải mã chống lặp cho TTS.",
    )
    _add_card(s10, 0.55, 1.32, 5.85, 5.49, title="Kiến trúc Prompt Grounding & QLoRA 4-bit", accent=TEAL)
    _add_bullets(
        s10, 0.72, 1.82, 5.50, 4.82,
        [
            ("Prompt Grounding 3 tầng:", "Ghép Ảnh hình minh họa + ocr_text chuẩn thứ tự đọc từ outputs/ocr_cache_all.json (Sang) + Metadata sách & trích đoạn text_in_image (≤ 320 ký tự)."),
            ("Ràng buộc chống ảo giác:", "Cấm dùng Markdown, cấm câu mở đầu AI, cấm suy diễn triều đại/sự kiện ngoài hình & ngữ cảnh."),
            ("Cấu hình QLoRA 4-bit (T4 16GB):", "Qwen2.5-VL-3B-Instruct, NF4, r=16, α=32, lr=2e-4, Cosine warmup 6%, grad_accum=8, max_image_side=768."),
            ("Assistant-Only Label Masking:", "Chỉ tính Cross-Entropy Loss trên token câu mô tả tiếng Việt, loại bỏ hoàn toàn phần prompt đầu vào."),
            ("Best-Val Selection:", "Lưu checkpoint có validation loss tốt nhất (train_loss hội tụ ~0,61–0,68) + cơ chế resume.pt chống mất tiến độ."),
        ],
        font_size=11.3, space_after=9,
    )

    _add_card(s10, 6.62, 1.32, 6.16, 2.75, title="Decoding Ablation Công Bằng (E2, N=60 Hai Bà Trưng)", accent=NAVY)
    _add_table(
        s10, 6.78, 1.82, 5.84, 1.98,
        headers=["Chiến lược", "R-L", "BLEU-4", "Ent.F1", "OCR-R", "Rep-4g ↓", "p50(s)"],
        rows=[
            ["Greedy (không phạt)", "32,07", "23,04", "66,68", "70,89", "**14,19%**", "68,0"],
            ["**Balanced (pen=1.15, ng=4)**", "27,85", "17,40", "46,57", "45,09", "**0,42% (-97%)**", "**59,1**"],
        ],
        col_widths=[2.1, 0.65, 0.72, 0.72, 0.72, 1.15, 0.65],
        font_size=9.5,
        highlight_rows=[1],
    )
    _add_rect(s10, 6.62, 4.30, 6.16, 2.51, TEAL_SOFT, line_color=TEAL, line_pt=1.0, rounded=True)
    _add_textbox(
        s10, 6.82, 4.44, 5.76, 0.34,
        text="CẢI TIẾN THUẬT TOÁN: PROMPT-EXEMPT DECODING GUARDRAILS",
        font_size=10.8, bold=True, color=TEAL,
    )
    _add_bullets(
        s10, 6.82, 4.82, 5.76, 1.88,
        [
            ("Chẩn đoán gốc:", "NoRepeatNGram(4) mặc định của HF duyệt cả prompt → vô tình CẤM E2 copy 4-gram từ ocr_text (kéo OCR-R xuống 55,15%)."),
            ("Đã cài & kiểm thử (16/16 PASS):", "Custom GeneratedOnly LogitsProcessor (--decoding-preset prompt_exempt) chỉ chặn lặp trên input_ids[:, prompt_len:], miễn trừ 100% OCR prompt!"),
        ],
        font_size=10.5, lead_color=NAVY, space_after=7,
    )

    # =========================================================================
    # SLIDE 11 — Cải Tiến E3: So Sánh Backbone & Factuality Verifier (Bản)
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    _add_chrome(
        s11, 11, "5 & 6. Cải tiến E3",
        "So Sánh 2 Backbone VLM (3B vs 2B) & Bộ Lọc Ảo Giác Lịch Sử",
        "Bản",
        "Cân bằng chất lượng mô tả chi tiết (Qwen2.5-VL-3B) và tốc độ gọn nhẹ (Qwen2-VL-2B, nhanh gấp 2,05×).",
    )
    _add_picture_fit(
        s11, CHARTS_DIR / "ban_training_loss.png",
        0.55, 1.32, 6.05, 5.49,
        caption="Đường cong hội tụ QLoRA của E3 (Qwen2-VL-2B-Instruct, 296 steps) — reports/charts/ban_training_loss.png",
    )
    _add_card(s11, 6.82, 1.32, 2.86, 2.82, title="E2 · Qwen2.5-VL-3B", accent=BLUE, title_size=12.0)
    _add_bullets(
        s11, 6.94, 1.78, 2.62, 2.25,
        [
            ("METEOR đỉnh:", "37,00 (cao nhất 6 mô hình)."),
            ("Judge đỉnh:", "2,57 / 5 (Visual 2,82 · Fact 2,86)."),
            ("Bám chữ SGK:", "OCR Recall SGK 57,85%."),
            ("Độ trễ p50:", "57,4 giây (T4 4-bit)."),
        ],
        font_size=10.3, space_after=6,
    )
    _add_card(s11, 9.92, 1.32, 2.86, 2.82, title="E3 · Qwen2-VL-2B", accent=PURPLE, title_size=12.0)
    _add_bullets(
        s11, 10.04, 1.78, 2.62, 2.25,
        [
            ("Nhanh gấp 2,05×:", "p50 chỉ 28,0 giây · adapter 72 MB."),
            ("Ít ảo giác nhất:", "Halluc Rate thấp nhất 14,41%."),
            ("Lặp thấp nhất:", "Rep-4g chỉ 0,35%."),
            ("Hội tụ mượt:", "Val loss 1,2238 → 1,0520."),
        ],
        font_size=10.3, space_after=6,
    )
    _add_card(s11, 6.82, 4.34, 5.96, 2.47, title="HistoricalFactualityVerifier (Lọc Ảo Giác Hậu Suy Luận)", accent=CRIMSON)
    _add_bullets(
        s11, 6.98, 4.80, 5.65, 1.92,
        [
            ("Cơ chế đa tín hiệu:", "Kết hợp exp(avg_logprob) + 4-gram repetition guard + khớp thực thể OCR/mốc năm + luật phát hiện sai thời đại."),
            ("Hiệu quả kiểm chứng:", "Giảm cờ không chắc chắn 6,6× từ 84,3% (B0) → 12,7% (E2) và bắt trúng 4/5 ca lỗi nặng nhất của E3 (pha chữ Trung trên bản đồ, áp phích Nga)."),
        ],
        font_size=10.8, space_after=7,
    )

    # =========================================================================
    # SLIDE 12 — Bảng Ablation 6 Mô Hình Hoàn Chỉnh (Bản)
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    _add_chrome(
        s12, 12, "7. Kết quả định lượng & định tính",
        "Bảng Ablation 6 Mô Hình Hoàn Chỉnh (Test N=236 & Gold-60 Xác Minh Mắt)",
        "Bản",
        "Đầy đủ 100% số liệu thật — không còn ô trống nào trên toàn bộ 6 mô hình × 4 Track.",
    )
    _add_table(
        s12, 0.55, 1.28, 12.23, 2.52,
        headers=["Thực nghiệm", "R-L", "BLEU-4", "MET", "CIDEr", "BERT", "Ent.F1", "G60-MET", "G60-OCR", "Judge"],
        rows=[
            ["B0: Zero-Shot Qwen2.5-3B", "14,12", "4,11", "17,43", "0,256", "84,02", "27,66", "19,11", "53,77", "1,61"],
            ["B0: Zero-Shot Qwen2-2B (Tài)", "14,69", "3,27", "16,54", "0,189", "84,72", "38,72", "19,38", "64,77", "1,86"],
            ["B1: Raw QLoRA (Đạt)", "26,98", "14,99", "35,20", "0,823", "88,07", "46,24", "33,95", "**74,16**", "2,44"],
            ["**E1: Cleaned QLoRA (Đạt)**", "**28,04**", "**16,79**", "36,93", "**0,943**", "**88,30**", "**48,98**", "**34,83**", "72,51", "2,55"],
            ["**E2: Grounded 3B (Bản)**", "27,00", "16,57", "**37,00**", "0,895", "88,14", "43,53", "33,59", "64,67", "2,57"],
            ["E3: Grounded 2B (Bản)", "23,23", "9,36", "27,74", "0,384", "87,50", "47,63", "27,71", "53,36", "2,48"],
            ["**E4-Selective: OCR-Gated**", "27,55", "16,12", "36,65", "0,861", "—", "45,57", "33,70", "64,67", "**2,60**"],
        ],
        col_widths=[2.7, 0.72, 0.78, 0.72, 0.78, 0.75, 0.78, 0.92, 0.92, 0.75],
        font_size=8.8,
        highlight_rows=[3, 6],
    )
    _add_picture_fit(
        s12, CHARTS_DIR / "unified_team_ablation.png",
        0.55, 3.98, 7.15, 2.90,
        caption="Biểu đồ đối chứng 6 mô hình trên Test N=236 và Gold-60 (reports/charts/unified_team_ablation.png)",
    )
    _add_card(s12, 7.92, 3.98, 4.86, 2.90, title="E4-Selective & Paired Bootstrap (B=1.000)", accent=NAVY, title_size=11.5)
    _add_bullets(
        s12, 8.06, 4.40, 4.58, 2.38,
        [
            ("E4-Selective (Cổng has_text):", "142 ảnh thuần tranh → E1, 94 ảnh có chữ → E2: đạt đỉnh Judge 2,60/5 & tăng +0,54 R-L vs E2 (p=0,038*)."),
            ("Kiểm định thống kê nghiêm ngặt:", "B0→B1/E2/E4 đạt p<0,001**; Data Cleaning B1→E1 đạt p=0,004** (R-L) và p<0,001** (METEOR)."),
            ("Sửa ảo giác B0:", "Ảnh máy gặt lúa (page99_1) từ bịa 'bản đồ VN' (0,058) → tả đúng cánh đồng lúa (0,294)."),
        ],
        font_size=9.8, space_after=5,
    )

    # =========================================================================
    # SLIDE 13 — Module OCR Chuyên Biệt (Sang)
    # =========================================================================
    s13 = prs.slides.add_slide(blank)
    _add_chrome(
        s13, 13, "5. Module OCR tiếng Việt",
        "Trích Xuất Văn Bản Sách Lịch Sử (RapidOCR + VietOCR + XY-Cut)",
        "Sang",
        "31,7% tổng số hình (516/1.629) và 52,2% hình SGK (260/498) chứa chữ tiếng Việt mang thông tin lịch sử cốt lõi.",
    )
    _add_card(s13, 0.55, 1.32, 5.85, 4.25, title="Kiến trúc 3 tầng OCRSafetyPlugin", accent=PURPLE)
    _add_bullets(
        s13, 0.72, 1.82, 5.50, 3.62,
        [
            ("Tầng 1 · Watermark Suppression + Adaptive Gate (<5ms):", "Khử watermark xám nhạt NXB (luma ≥ 224) và chỉ kích hoạt CLAHE / Deskew (≥ 4,5°) / Sharpen khi ảnh thực sự tối, nghiêng, không mờ rung."),
            ("Tầng 2 · Hybrid OCR (RapidOCR + VietOCR):", "Tách định vị đa giác chữ nhẹ (PP-OCRv6 det-only) + cắt đệm bảo toàn dấu thanh + nhận diện lô bằng VietOCR (vgg_seq2seq)."),
            ("Tầng 3 · Recursive XY-Cut + Soft-Wrap Merge:", "Phân tách đệ quy thẻ dòng thời gian / cột sơ đồ trước khi đọc, bảo vệ cột số trên biểu đồ và ghép dòng tự nhiên tiếng Việt."),
        ],
        font_size=11.0, space_after=9,
    )
    _add_rect(s13, 0.55, 5.72, 5.85, 1.12, PURPLE_SOFT, line_color=PURPLE, line_pt=1.0, rounded=True)
    _add_textbox(
        s13, 0.72, 5.82, 5.50, 0.92,
        text="Kho outputs/ocr_cache_all.json: chạy hoàn tất 1.629 / 1.629 ảnh (0 lỗi) trong 9,42 phút trên T4 GPU · Trung vị p50 = 274,0 ms/ảnh · Cấp trực tiếp cho Track B (E2/E3).",
        font_size=10.6, bold=True, color=PURPLE,
    )
    _add_picture_fit(
        s13, CHARTS_DIR / "xycut_before_after.png",
        6.62, 1.32, 6.16, 5.52,
        caption="Minh họa cải thiện thứ tự đọc trước và sau thuật toán Recursive XY-Cut (reports/charts/xycut_before_after.png)",
    )

    # =========================================================================
    # SLIDE 14 — Thực Nghiệm OCR & Adaptive Preprocessing (Sang)
    # =========================================================================
    s14 = prs.slides.add_slide(blank)
    _add_chrome(
        s14, 14, "6 & 7. Thực nghiệm OCR & Robustness",
        "Ablation 4 Nhánh OCR (55 Hình / 14 Sách) & Adaptive Preprocessing",
        "Sang",
        "Đánh giá trên 55 hình thật đã kiểm định tay đủ 14/14 cuốn sách (Tesla T4 GPU) + 5 điều kiện chụp ảnh người khiếm thị.",
    )
    _add_table(
        s14, 0.55, 1.28, 12.23, 1.92,
        headers=["Cấu hình OCR (N = 55 hình lịch sử thật)", "Token F1 (Dấu VI) ↑", "CER ↓", "Word Acc ↑", "p50 (ms)"],
        rows=[
            ["Exp A: EasyOCR Baseline (conf=0.60, raw)", "67,08%", "0,3412", "53,81%", "**279,7**"],
            ["Exp B: EasyOCR Improved (conf=0.30, Adaptive+tuned)", "73,86%", "0,2408", "60,59%", "671,5"],
            ["Exp C: RapidOCR PP-OCRv6 (conf=0.30, Adaptive)", "49,23%", "0,2404", "39,55%", "571,5"],
            ["**Exp D: RapidOCR + VietOCR (Adaptive + XY-Cut — Ours)**", "**92,12% (+25,0)**", "**0,1493 (-56,2%)**", "**78,96% (+25,2)**", "613,1"],
        ],
        col_widths=[4.8, 2.0, 2.0, 2.0, 1.4],
        font_size=9.8,
        highlight_rows=[3],
    )
    _add_picture_fit(
        s14, CHARTS_DIR / "ocr_ablation_4way.png",
        0.55, 3.36, 5.98, 3.50,
        caption="Ablation 4 cấu hình OCR trên 55 hình lịch sử thật",
    )
    _add_picture_fit(
        s14, CHARTS_DIR / "ocr_robustness_blind.png",
        6.75, 3.36, 6.03, 3.50,
        caption="So sánh Raw vs Fixed vs Adaptive trên 5 điều kiện chụp ảnh mờ/tối/nghiêng (Adaptive thắng Fixed 5/5)",
    )

    # =========================================================================
    # SLIDE 15 — Giọng Đọc Trợ Năng TTS & Phân Tích Lỗi OCR (Sang)
    # =========================================================================
    s15 = prs.slides.add_slide(blank)
    _add_chrome(
        s15, 15, "6 & 7. TTSPlugin & Error Analysis OCR",
        "Giọng Đọc Trợ Năng 3 Mức Độ (236 Đầu Ra E2) & Phân Tích Lỗi OCR",
        "Sang",
        "Đánh giá trực tiếp trên toàn bộ 236 dự đoán thật của E2 (94 ghép OCR) và phân tách OCR theo 6 loại hình.",
    )
    _add_card(s15, 0.55, 1.32, 5.85, 5.49, title="Benchmark TTSPlugin trên 236 Đầu Ra Thật E2", accent=PURPLE)
    _add_kpi_pill(s15, 0.72, 1.80, 2.68, 0.84, "100% (236/236)", "Sạch Markdown & đạt budget từ", TEAL)
    _add_kpi_pill(s15, 3.56, 1.80, 2.68, 0.84, "1,385 ms", "In-memory LRU Cache hit (p50)", PURPLE)
    _add_bullets(
        s15, 0.72, 2.82, 5.50, 3.85,
        [
            ("3 mức nghe chuẩn hóa:", "concise (≤38w, TB 24,1w) · medium (≤90w, TB 61,9w) · detailed (≤220w, TB 174,6w)."),
            ("Chuẩn hóa thuật ngữ Lịch sử:", "Tự mở rộng TCN → 'trước Công nguyên', TK XIX → 'thế kỉ 19', dãy số La Mã, ngày tháng lịch sử."),
            ("An toàn khi không chắc chắn:", "Gắn câu cảnh báo thận trọng cho đúng 30/30 (100%) mẫu E2 có cờ is_uncertain=True."),
            ("Tổng hợp giọng Việt tự nhiên:", "Edge-TTS (vi-VN-HoaiMyNeural) + gTTS fallback; CPU formatting chỉ 2,88 ms (p50)."),
        ],
        font_size=10.8, space_after=8,
    )
    _add_picture_fit(
        s15, CHARTS_DIR / "history_ocr_by_category.png",
        6.62, 1.32, 6.16, 3.92,
        caption="Hiệu năng Exp D theo 6 loại hình lịch sử (N=55)",
    )
    _add_rect(s15, 6.62, 5.38, 6.16, 1.43, RED_SOFT, line_color=CRIMSON, line_pt=0.8, rounded=True)
    _add_textbox(
        s15, 6.78, 5.46, 5.84, 0.28,
        text="ERROR ANALYSIS OCR THEO LOẠI HÌNH",
        font_size=9.8, bold=True, color=CRIMSON,
    )
    _add_textbox(
        s15, 6.78, 5.76, 5.84, 0.98,
        text=(
            "• Rất cao ở hình có cấu trúc: Sơ đồ khái niệm (98,57% F1), Sơ đồ tổ chức (98,33%), Dòng thời gian (96,22%), Bìa sách (91,98%, CER 0,0226).\n"
            "• Điểm nghẽn: Biểu đồ (83,07% — mất dấu phẩy số nhỏ) và Bản đồ lịch sử (80,23% F1, 56,19% WAcc) do tên sông uốn cong/xoay chéo."
        ),
        font_size=10.0, color=INK,
    )

    # =========================================================================
    # SLIDE 16 — Historical Entity F1 & Gemini LLM-as-a-Judge (Tài)
    # =========================================================================
    s16 = prs.slides.add_slide(blank)
    _add_chrome(
        s16, 16, "7. Đánh giá chuyên sâu",
        "Historical Entity F1 (N=236) & Gemini LLM-as-a-Judge (6 Mô Hình, N=50)",
        "Tài",
        "Chấm đồng bộ cả 6 mô hình trên cùng 50 mẫu phân tầng (25 PB + 25 SGK, seed=42) bằng gemini-3.5-flash-lite.",
    )
    _add_table(
        s16, 0.55, 1.28, 12.23, 2.48,
        headers=["Thực nghiệm", "Entity F1 ↑", "Year F1 ↑", "Halluc ↓", "Visual (1–5)", "Fact (1–5)", "Clarity (1–5)", "Judge Avg ↑"],
        rows=[
            ["B0: Qwen2.5-VL-3B", "23,14%", "80,47%", "51,90%", "1,60", "1,76", "1,48", "**1,61**"],
            ["B0: Qwen2-VL-2B (Tài)", "47,78%", "79,70%", "22,42%", "1,58", "1,78", "**2,22**", "**1,86**"],
            ["B1: Raw QLoRA (Đạt)", "49,54%", "**86,74%**", "23,53%", "2,54", "2,76", "2,02", "**2,44**"],
            ["E1: Cleaned QLoRA (Đạt)", "**51,13%**", "86,52%", "19,18%", "2,70", "2,78", "2,16", "**2,55**"],
            ["**E2: Grounded 3B (Bản)**", "48,68%", "83,97%", "21,38%", "2,82", "**2,86**", "2,02", "2,57"],
            ["E3: Grounded 2B (Bản)", "51,07%", "85,17%", "**14,41%**", "2,54", "2,72", "2,18", "2,48"],
            ["**E4-Selective (E1+E2)**", "—", "—", "20,32%*", "**2,84**", "**2,86**", "2,10", "**2,60**"],
        ],
        col_widths=[2.7, 1.25, 1.15, 1.2, 1.2, 1.15, 1.25, 1.3],
        font_size=9.0,
        highlight_rows=[4, 6],
    )
    _add_picture_fit(
        s16, CHARTS_DIR / "tai_judge_entity_comparison.png",
        0.55, 3.96, 6.75, 2.92,
        caption="So sánh Entity F1, Hallucination Rate & Gemini Judge (reports/charts/tai_judge_entity_comparison.png)",
    )
    _add_card(s16, 7.52, 3.96, 5.26, 2.92, title="Tăng đơn điệu 1,61 → 2,60/5 (p < 0,001**)", accent=BLUE, title_size=11.8)
    _add_bullets(
        s16, 7.66, 4.40, 4.98, 2.38,
        [
            ("Cộng hưởng hoàn hảo:", "E1 thắng ảnh không chữ (2,61), E2 thắng ảnh có chữ (2,59) → E4-Selective đạt đỉnh 2,60/5 (+0,99 vs B0, p<0,001**)."),
            ("Giảm ảo giác -37,5 điểm %:", "Halluc Rate giảm mạnh từ 51,90% (B0) xuống 19,18% (E1) và thấp nhất 14,41% (E3)."),
            ("Vai trò TTSPlugin:", "Điểm Clarity VLM thô (2,02–2,18) do đề mục cấu trúc → cần TTSPlugin làm mượt khi đọc."),
        ],
        font_size=10.0, space_after=5,
    )

    # =========================================================================
    # SLIDE 17 — Tích Hợp FastAPI & Web Demo WCAG AAA (Tài)
    # =========================================================================
    s17 = prs.slides.add_slide(blank)
    _add_chrome(
        s17, 17, "5. Tích hợp sản phẩm",
        "FastAPI Orchestrator & Giao Diện Web Demo Trợ Năng WCAG AAA",
        "Tài",
        "Triển khai chạy được cả local CPU (chế độ Gemini/Mock) lẫn 1-click Google Colab T4 GPU (colab_web_demo_gpu.ipynb).",
    )
    _add_card(s17, 0.55, 1.32, 5.85, 5.49, title="Kiến trúc Backend FastAPI (modules/tai/app/)", accent=BLUE)
    _add_bullets(
        s17, 0.72, 1.84, 5.50, 4.82,
        [
            ("PluginRegistry linh hoạt:", "Chuyển đổi không cần sửa code giữa chế độ Mock, Cloud Gemini Vision (round-robin API keys) và 4 Real Plugins (USE_REAL_PLUGINS=true)."),
            ("Cơ chế Short-Circuit QualityGate:", "Nếu ảnh quá mờ, tối hoặc bị che khuất, API dừng ngay trước VLM và phát giọng nhắc người khiếm thị chụp lại."),
            ("Curated Sample API:", "Cung cấp sẵn bộ ảnh SGK & tranh lịch sử tiêu biểu để giảng viên và người dùng thử nghiệm trong 1 cú nhấn."),
            ("Minh bạch độ trễ từng tầng:", "Trả về JSON đầy đủ thời gian QualityGate, OCR, VLM, TTS, độ tin cậy confidence và cờ is_uncertain."),
        ],
        font_size=11.3, space_after=10,
    )
    _add_card(s17, 6.62, 1.32, 6.16, 5.49, title="Thiết Kế Trợ Năng Chuẩn WCAG AAA Cho Người Khiếm Thị", accent=TEAL)
    feats = [
        ("Điều khiển hoàn toàn bằng bàn phím", "Phím tắt 1 chạm: U (tải ảnh), D (mô tả), P (phát/dừng), S (tốc độ), R (làm mới), 1/2/3 (mức nghe), C (tương phản cao), ? (trợ giúp)."),
        ("Tương thích Screen Reader", "Thuộc tính aria-live='polite' / 'assertive' tự động đọc thông báo trạng thái, lỗi ảnh và cảnh báo độ tin cậy."),
        ("Chế độ Tương phản cao (WCAG AAA)", "Tỷ lệ tương phản chữ/nền cao, phông chữ lớn rõ ràng hỗ trợ người thị lực kém (low-vision)."),
        ("Tách biệt Mô tả & Giọng đọc", "Tùy chọn 3 mức chi tiết (Ngắn / Trung bình / Chi tiết) và chỉnh tốc độ nói 0.8x – 1.5x mượt mà."),
    ]
    for idx, (ft, fd) in enumerate(feats):
        fy = 1.82 + idx * 1.18
        _add_rect(s17, 6.80, fy, 5.80, 1.04, IVORY, line_color=BORDER, line_pt=0.8, rounded=True)
        _add_textbox(s17, 6.95, fy + 0.08, 5.50, 0.28, text=f"✓ {ft}", font_size=11.2, bold=True, color=TEAL)
        _add_textbox(s17, 6.95, fy + 0.36, 5.50, 0.62, text=fd, font_size=10.0, color=INK)

    # =========================================================================
    # SLIDE 18 — Hiệu Năng End-to-End & Demo Trực Tiếp (Tài)
    # =========================================================================
    s18 = prs.slides.add_slide(blank)
    _add_chrome(
        s18, 18, "7. Hiệu năng hệ thống & Demo",
        "Đo Lường Độ Trễ End-to-End & Quy Trình Demo Trực Tiếp",
        "Tài",
        "Đo bằng modules/tai/benchmark_e2e.py (3 lần chạy/chế độ sau warm-up, chế độ cloud demo).",
    )
    _add_picture_fit(
        s18, CHARTS_DIR / "tai_e2e_latency.png",
        0.55, 1.32, 6.15, 5.49,
        caption="Phân rã độ trễ End-to-End theo 3 mức độ nghe (reports/charts/tai_e2e_latency.png)",
    )
    _add_table(
        s18, 6.92, 1.32, 5.86, 2.35,
        headers=["Mức nghe", "QG p50", "OCR+VLM", "TTS p50", "Tổng p50", "Tổng p95"],
        rows=[
            ["Ngắn gọn (≤38w)", "5,68 ms", "2.177 ms", "4,39 ms", "**2,19 s**", "5,73 s"],
            ["Trung bình (≤90w)", "5,90 ms", "3.723 ms", "4,73 ms", "**3,73 s**", "3,75 s"],
            ["Chi tiết (≤220w)", "5,81 ms", "1.873 ms", "4,43 ms", "**1,88 s**", "5,83 s"],
        ],
        col_widths=[1.55, 0.82, 1.0, 0.82, 0.85, 0.85],
        font_size=9.5,
        highlight_rows=[0, 2],
    )
    _add_card(s18, 6.92, 3.88, 5.86, 2.93, title="Phân tích điểm nghẽn & Kịch bản Demo", accent=NAVY)
    _add_bullets(
        s18, 7.08, 4.35, 5.54, 2.35,
        [
            ("Tầng tiền/hậu xử lý siêu nhẹ:", "QualityGate (~5,8 ms) + TTS formatting (~4,5 ms) chiếm < 0,5% tổng thời gian."),
            (">99% độ trễ nằm ở VLM:", "Cloud demo phản hồi trong 1,88 – 3,73 giây (đủ mượt khi demo tương tác)."),
            ("Demo trực tiếp 3 ca tiêu biểu:", "(1) Ảnh mờ bị QualityGate nhắc chụp lại · (2) Bìa/Bản đồ SGK đọc chuẩn OCR · (3) Nghe thử 3 mức độ + phím tắt trợ năng."),
        ],
        font_size=10.8, space_after=7,
    )

    # =========================================================================
    # SLIDE 19 — Hướng Phát Triển Có Cơ Sở (Tài + Cả nhóm)
    # =========================================================================
    s19 = prs.slides.add_slide(blank)
    _add_chrome(
        s19, 19, "8. Hướng phát triển",
        "4 Hướng Phát Triển Tiếp Theo Xuất Phát Trực Tiếp Từ Error Analysis",
        "Cả nhóm",
        "Mỗi hướng cải tiến giải quyết một điểm nghẽn định lượng đã đo đạc trong thực nghiệm.",
    )
    future_items = [
        ("01", "Tái Suy Luận GPU Với Prompt-Exempt Decoding", TEAL,
         "Nền tảng đã có: Custom GeneratedOnly LogitsProcessor (--decoding-preset prompt_exempt) đã hoàn thiện và pass unit test 16/16.\nBước tiếp theo: Chạy lại lượt infer E2 trên T4 GPU kèm OCR-only prompting (bỏ đoạn text_in_image nhiễu) để tối đa hóa cả OCR Recall lẫn ROUGE-L."),
        ("02", "Curved-Text OCR Cho Bản Đồ Lịch Sử", PURPLE,
         "Vấn đề đo được: OCR bản đồ mới đạt 56,19% WAcc (thấp hơn nhiều so với 88–92% của sơ đồ) do chữ uốn cong theo sông/biên giới.\nGiải pháp: Tích hợp bộ nắn chữ cong (TPS rectification) và beam search chống lặp seq2seq."),
        ("03", "Tối Ưu Tốc Độ Thời Gian Thực (< 1,5s)", BLUE,
         "Vấn đề đo được: VLM local 4-bit trên T4 mất 28–57 giây/ảnh (>99% tổng độ trễ).\nGiải pháp: Triển khai vLLM / lượng tử hóa AWQ + Streaming TTS phát âm thanh ngay từ câu đầu tiên (< 1,5 giây)."),
        ("04", "Historical RAG, Voice VQA & Thực Địa", GOLD,
         "Vấn đề đo được: Cần kiểm chứng chéo niên đại ngoài trang và hỗ trợ hỏi đáp sâu theo nhu cầu học sinh.\nGiải pháp: Xây RAG trên toàn bộ SGK Lịch sử VN, mở rộng hỏi đáp giọng nói và thử nghiệm thực tế tại trường khiếm thị."),
    ]
    for i, (num, ft, col, fd) in enumerate(future_items):
        fx = 0.55 + (i % 2) * 6.26
        fy = 1.38 + (i // 2) * 2.75
        _add_rect(s19, fx, fy, 5.97, 2.52, WHITE, line_color=BORDER, line_pt=0.9, rounded=True)
        _add_rect(s19, fx, fy, 0.14, 2.52, col)
        _add_textbox(s19, fx + 0.28, fy + 0.16, 5.50, 0.38, text=f"{num} · {ft}", font_size=13.0, bold=True, color=col)
        _add_textbox(s19, fx + 0.28, fy + 0.62, 5.50, 1.76, text=fd, font_size=10.8, color=INK)

    # =========================================================================
    # SLIDE 20 — Tài Liệu Tham Khảo & Cảm Ơn (Tài)
    # =========================================================================
    s20 = prs.slides.add_slide(blank)
    _add_chrome(
        s20, 20, "9. Tài liệu tham khảo",
        "Tài Liệu Tham Khảo & Tái Lập Mã Nguồn",
        "Tài",
        "Toàn bộ số liệu có thể tái lập 1 lệnh bằng: python reproduce_metrics.py (5/5 PASSED).",
    )
    _add_card(s20, 0.55, 1.32, 12.23, 4.25, title="Danh mục tài liệu tham khảo chính", accent=NAVY)
    refs = [
        ("[1]", "Tài liệu tham khảo gốc (cột Notes): [Điền tên & URL paper gốc cột Notes của lớp]."),
        ("[2]", "Gurari, D., Zhao, Y., Zhang, M., & Bhattacharya, N. (2020). Captioning Images Taken by People Who Are Blind (VizWiz-Captions). ECCV 2020."),
        ("[3]", "Sidorov, O., Hu, R., Rohrbach, M., & Singh, A. (2020). TextCaps: A Dataset for Image Captioning with Reading Comprehension. ECCV 2020."),
        ("[4]", "Bai, S., et al. (2025). Qwen2.5-VL Technical Report (arXiv:2502.13923) & Wang, P., et al. (2024). Qwen2-VL."),
        ("[5]", "Hu, E. J., et al. (2022). LoRA: Low-Rank Adaptation (ICLR) & Dettmers, T., et al. (2023). QLoRA (NeurIPS)."),
        ("[6]", "Vedantam, R., Zitnick, C. L., & Parikh, D. (2015). CIDEr (CVPR) & Zhang, T., et al. (2020). BERTScore (ICLR)."),
        ("[7]", "Bộ Giáo dục và Đào tạo (2022–2024). SGK Lịch sử và Địa lí 6–9 (Kết nối tri thức) & NXB Trẻ (Lịch sử Việt Nam bằng tranh)."),
    ]
    _add_bullets(s20, 0.72, 1.78, 11.88, 3.68, refs, font_size=10.6, lead_color=CRIMSON, space_after=6, bullet_char="")

    _add_rect(s20, 0.55, 5.74, 12.23, 1.14, NAVY, rounded=True)
    _add_textbox(
        s20, 0.80, 5.84, 7.6, 0.42,
        text="Cảm Ơn Thầy / Cô & Các Bạn Đã Lắng Nghe! — Hỏi & Đáp (Q&A)",
        font_size=15.5, bold=True, color=GOLD,
    )
    _add_textbox(
        s20, 0.80, 6.30, 11.7, 0.42,
        text="GitHub: https://github.com/24122050S/NLP-Final-Exam-Talking-pictures-for-the-Blind   |   Reproduce: python reproduce_metrics.py",
        font_size=10.2, color=WHITE,
    )

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    return OUT_PPTX


if __name__ == "__main__":
    out = build_presentation()
    print(f"[OK] Saved 20-slide presentation -> {out} ({out.stat().st_size:,} bytes)")
