"""Fetch a lightweight 30-image OCR evaluation dataset into modules/sang/sample_labels/.

Combines 3 complementary sources (10 images each):
1. Real-world scene text & products from Hugging Face `lmms-lab-encoder/textvqa`.
2. Real-world receipts from Hugging Face `mychen76/receipt_cord_ocr_v2`.
3. Vietnamese diacritics medicine/sign samples (clear, tilted, low-light variants)
   to benchmark Vietnamese accent accuracy until replaced by user smartphone photos.

Usage:
    python modules/sang/fetch_sample_data.py
"""

from __future__ import annotations

import ast
import json
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Set

from PIL import Image, ImageDraw, ImageFilter, ImageFont

BASE_DIR = Path(__file__).resolve().parent / "sample_labels"
IMAGES_DIR = BASE_DIR / "images"
GT_PATH = BASE_DIR / "ground_truth.json"

HEADERS = {"User-Agent": "Mozilla/5.0 (NLP_CK_Fetcher)"}


def _http_get_json(url: str) -> Dict[str, Any]:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_image(url: str, dest: Path) -> bool:
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = resp.read()
        if len(data) < 1000:
            return False
        dest.write_bytes(data)
        return True
    except Exception as exc:
        print(f"[WARN] Download failed ({url[:60]}...): {exc}")
        return False


def fetch_textvqa_samples(limit: int = 10) -> List[Dict[str, str]]:
    """Fetch diverse scene-text images from lmms-lab-encoder/textvqa."""
    collected: List[Dict[str, str]] = []
    seen_ids: Set[str] = set()
    offset = 0

    while len(collected) < limit and offset < 250:
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=lmms-lab-encoder%2Ftextvqa&config=default&split=train&offset={offset}&length=40"
        )
        payload = _http_get_json(url)
        rows = payload.get("rows", [])
        if not rows:
            break
        offset += len(rows)

        for item in rows:
            row = item["row"]
            img_id = str(row.get("image_id", ""))
            if not img_id or img_id in seen_ids:
                continue
            tokens = [str(t).strip() for t in (row.get("ocr_tokens") or []) if str(t).strip()]
            # Keep clean short-to-medium scene text samples (avoid cluttered walls of text)
            if not (2 <= len(tokens) <= 8):
                continue
            img_info = row.get("image") or {}
            img_src = img_info.get("src") or row.get("flickr_300k_url")
            if not img_src:
                continue

            fname = f"hf_textvqa_{len(collected) + 1:02d}_{img_id[:8]}.jpg"
            dest = IMAGES_DIR / fname
            if _download_image(img_src, dest):
                seen_ids.add(img_id)
                classes = ", ".join((row.get("image_classes") or [])[:2]) or "scene"
                collected.append(
                    {
                        "id": f"textvqa_{len(collected) + 1:02d}",
                        "image": fname,
                        "source": "lmms-lab-encoder/textvqa",
                        "category": classes,
                        "condition": "real_scene",
                        "lang": "en",
                        "ground_truth": " ".join(tokens),
                    }
                )
            if len(collected) >= limit:
                break

    return collected


def fetch_cord_receipt_samples(limit: int = 10) -> List[Dict[str, str]]:
    """Fetch real receipt images from mychen76/receipt_cord_ocr_v2."""
    collected: List[Dict[str, str]] = []
    offset = 0

    while len(collected) < limit and offset < 120:
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=mychen76%2Freceipt_cord_ocr_v2&config=default&split=train&offset={offset}&length=30"
        )
        payload = _http_get_json(url)
        rows = payload.get("rows", [])
        if not rows:
            break
        offset += len(rows)

        for item in rows:
            row = item["row"]
            raw_str = row.get("raw_data") or "{}"
            try:
                raw_json = json.loads(raw_str)
                words = ast.literal_eval(raw_json.get("ocr_words", "[]"))
            except Exception:
                continue

            clean_words = [str(w).strip() for w in words if str(w).strip()]
            if not (4 <= len(clean_words) <= 22):
                continue

            img_src = (row.get("image") or {}).get("src")
            if not img_src:
                continue

            fname = f"hf_receipt_{len(collected) + 1:02d}.jpg"
            dest = IMAGES_DIR / fname
            if _download_image(img_src, dest):
                collected.append(
                    {
                        "id": f"cord_{len(collected) + 1:02d}",
                        "image": fname,
                        "source": "mychen76/receipt_cord_ocr_v2",
                        "category": "receipt",
                        "condition": "real_receipt",
                        "lang": "en",
                        "ground_truth": " ".join(clean_words),
                    }
                )
            if len(collected) >= limit:
                break

    return collected


def _load_vi_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        # Windows TrueType fonts with full Vietnamese Unicode coverage
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/tahoma.ttf",
        # Ubuntu / Google Colab TrueType fonts with full Vietnamese Unicode coverage
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue

    # Dynamic scan on Linux/macOS for any Sans/Arial/Liberation/DejaVu/Noto TTF font
    for root in (Path("/usr/share/fonts"), Path("/Library/Fonts")):
        if root.exists():
            for ttf in sorted(root.rglob("*.ttf")):
                name_low = ttf.name.lower()
                if any(k in name_low for k in ("liberation", "dejavu", "noto", "freesans", "ubuntu", "roboto", "arial")):
                    try:
                        return ImageFont.truetype(str(ttf), size=size)
                    except OSError:
                        continue

    # Pillow >= 10.1 supports scalable default font via size=
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def generate_vietnamese_label_samples() -> List[Dict[str, str]]:
    """Generate 10 Vietnamese medicine/sign label images with realistic variations."""
    specs = [
        ("vi_med_01.png", "medicine", "clear", (248, 250, 252), (20, 60, 140), 0.0, False,
         ["PARACETAMOL 500mg", "Giảm đau hạ sốt", "Uống 1 viên sau ăn"]),
        ("vi_med_02.png", "medicine", "clear", (255, 252, 240), (150, 40, 20), 0.0, False,
         ["VITAMIN C 1000mg", "Tăng cường đề kháng", "HSD: 08/2028"]),
        ("vi_med_03.png", "medicine", "tilted", (245, 248, 255), (15, 90, 90), 4.0, False,
         ["THUỐC NHỎ MẮT", "Natri Clorid 0.9%", "Dùng trong 15 ngày"]),
        ("vi_med_04.png", "medicine", "low_light", (135, 138, 145), (20, 20, 25), -3.0, True,
         ["SIRO HO BỔ PHẾ", "Ngày uống 2 lần", "Mỗi lần 10ml"]),
        ("vi_med_05.png", "medicine", "clear", (250, 250, 245), (35, 110, 45), 0.0, False,
         ["ORESOL BÙ NƯỚC", "Pha 1 gói với 200ml", "Nước đun sôi để nguội"]),
        ("vi_drink_06.png", "beverage", "tilted", (235, 248, 255), (10, 75, 160), -4.5, False,
         ["NƯỚC KHOÁNG THIÊN NHIÊN", "Thể tích thực: 500ml", "NSX: 10/2026"]),
        ("vi_food_07.png", "food", "clear", (255, 245, 230), (140, 60, 10), 0.0, False,
         ["SỮA TƯƠI TIỆT TRÙNG", "Ít đường 180ml", "HSD: 12/2027"]),
        ("vi_sign_08.png", "sign", "clear", (245, 245, 245), (190, 20, 20), 0.0, False,
         ["LỐI THOÁT HIỂM", "Cấm để vật cản"]),
        ("vi_sign_09.png", "sign", "low_light", (150, 145, 130), (15, 15, 15), 2.5, True,
         ["NHÀ VỆ SINH", "Tầng 2 bên phải"]),
        ("vi_med_10.png", "medicine", "tilted", (250, 246, 255), (80, 30, 120), 3.0, False,
         ["MEN VI SINH TIÊU HÓA", "Uống trước bữa ăn", "Bảo quản nơi khô ráo"]),
    ]

    results: List[Dict[str, str]] = []
    title_font = _load_vi_font(42)
    body_font = _load_vi_font(32)

    for idx, (fname, cat, cond, bg, fg, angle, blur, lines) in enumerate(specs, start=1):
        img = Image.new("RGB", (860, 380), color=bg)
        draw = ImageDraw.Draw(img)
        draw.rectangle([(18, 18), (842, 362)], outline=fg, width=5)

        y = 48
        for li, text in enumerate(lines):
            font = title_font if li == 0 else body_font
            draw.text((46, y), text, fill=fg, font=font)
            y += 90 if li == 0 else 78

        if angle != 0.0:
            img = img.rotate(angle, expand=False, fillcolor=bg)
        if blur:
            img = img.filter(ImageFilter.GaussianBlur(radius=0.8))

        img.save(IMAGES_DIR / fname, format="PNG")
        results.append(
            {
                "id": f"vi_sample_{idx:02d}",
                "image": fname,
                "source": "synthetic_vi_label",
                "category": cat,
                "condition": cond,
                "lang": "vi",
                "ground_truth": " ".join(lines),
            }
        )
    return results


def main() -> int:
    import sys

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    if "--vi-only" in sys.argv:
        print("[VI-ONLY] Regenerating 10 Vietnamese label images with proper TrueType font...")
        vi_rows = generate_vietnamese_label_samples()
        print(f"          -> Regenerated {len(vi_rows)} images in {IMAGES_DIR}")
        return 0

    print("[1/3] Fetching 10 real scene-text images (lmms-lab-encoder/textvqa)...")
    textvqa_rows = fetch_textvqa_samples(limit=10)
    print(f"      -> Downloaded {len(textvqa_rows)} images")

    print("[2/3] Fetching 10 real receipt images (mychen76/receipt_cord_ocr_v2)...")
    cord_rows = fetch_cord_receipt_samples(limit=10)
    print(f"      -> Downloaded {len(cord_rows)} images")

    print("[3/3] Generating 10 Vietnamese medicine/sign label images...")
    vi_rows = generate_vietnamese_label_samples()
    print(f"      -> Created {len(vi_rows)} images")

    all_rows = vi_rows + textvqa_rows + cord_rows
    GT_PATH.write_text(json.dumps(all_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {len(all_rows)} samples -> {GT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
