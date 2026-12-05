"""Extract a lightweight real-world Vietnamese History benchmark pack from the group's ZIP dataset.

Creates `modules/sang/history_eval_samples/` containing:
- 10 real Vietnamese History textbook diagrams, timelines, charts, and historical maps
  with verified Vietnamese OCR ground truth and matching JSONL captions.
- 20 real History `figure_detail` captions (spanning multiple books in the ZIP)
  to evaluate Markdown cleanup, historical term normalization, and Edge-TTS latency.

Usage:
    python modules/sang/prepare_history_eval.py
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent / "history_eval_samples"
IMAGES_DIR = OUT_DIR / "images"
MANIFEST_PATH = OUT_DIR / "history_ground_truth.json"

# 10 verified real Vietnamese History textbook figures from the group's dataset ZIP
CURATED_OCR_FIGURES: List[Dict[str, str]] = [
    {
        "id": "hist_01",
        "out_name": "hist_01_timeline_tcn.png",
        "zip_path": "Dataset/Lich Su va Dia Li 6/Lich Su va Dia Li 6_Crop/figure_page8_0.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 6/lich-su-va-dia-li-6.jsonl",
        "category": "timeline",
        "ground_truth": "Chúa Giê-su ra đời Trước Công nguyên Công nguyên 2000 1000 1 1000 2000",
    },
    {
        "id": "hist_02",
        "out_name": "hist_02_dai_hoi_nhan_dan.png",
        "zip_path": "Dataset/Lich Su va Dia Li 6/Lich Su va Dia Li 6_Crop/figure_page40_0.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 6/lich-su-va-dia-li-6.jsonl",
        "category": "org_chart",
        "ground_truth": "ĐẠI HỘI NHÂN DÂN Bầu ra Hội đồng 500 người Toà án 6 000 thẩm phán Hội đồng 10 tư lệnh",
    },
    {
        "id": "hist_03",
        "out_name": "hist_03_cai_cach_ton_giao.png",
        "zip_path": "Dataset/Lich Su va Dia Li 7/Lich Su va Dia Li 7_Crop/figure_page14_1.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 7/lich-su-va-dia-li-7.jsonl",
        "category": "concept_diagram",
        "ground_truth": (
            "NỘI DUNG CẢI CÁCH TÔN GIÁO Phê phán những hành vi không chuẩn mực của Giáo hoàng "
            "Chỉ trích mạnh mẽ những giáo lí giả dối của Giáo hội "
            "Đòi bãi bỏ những hủ tục lễ nghi phiền toái "
            "Ủng hộ việc làm giàu của giai cấp tư sản"
        ),
    },
    {
        "id": "hist_04",
        "out_name": "hist_04_trung_quoc_an_do.png",
        "zip_path": "Dataset/Lich Su va Dia Li 7/Lich Su va Dia Li 7_Crop/figure_page16_2.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 7/lich-su-va-dia-li-7.jsonl",
        "category": "timeline",
        "ground_truth": (
            "Triều Nguyên 1271 1368 618 907 960 1279 1644 1911 Triều Đường Triều Tống Triều Minh Triều Thanh "
            "Trung Quốc Ấn Độ Vương triều Gúp-ta Thế kỉ VII XII bị chia xẻ và ngoại tộc xâm nhập "
            "Vương triều Đê-li Vương triều Mô-gôn 320 500 606 648 1206 1526 Giữa TK XIX Vương triều Hác-sa"
        ),
    },
    {
        "id": "hist_05",
        "out_name": "hist_05_my_doc_lap.png",
        "zip_path": "Dataset/Lich Su va Dia Li 8/Lich Su va Dia Li 8_Crop/figure_page4_0.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 8/lich-su-va-dia-li-8.jsonl",
        "category": "timeline",
        "ground_truth": (
            "12 1773 7 1776 10 1781 Nhân dân cảng Bô-xtơn tấn công ba tàu chở chè của Anh "
            "Hợp chúng quốc Mỹ được thành lập Chiến thắng I-oóc-tao Chiến tranh kết thúc "
            "Chiến tranh bùng nổ Chiến thắng Xa-ra-tô-ga bước ngoặt của cuộc chiến tranh "
            "Kí Hiệp ước Véc-xai Anh công nhận nền độc lập của 13 thuộc địa 4 1775 10 1777 1783"
        ),
    },
    {
        "id": "hist_06",
        "out_name": "hist_06_ww1_timeline.png",
        "zip_path": "Dataset/Lich Su va Dia Li 8/Lich Su va Dia Li 8_Crop/figure_page47_0.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 8/lich-su-va-dia-li-8.jsonl",
        "category": "timeline",
        "ground_truth": (
            "1914 Giai đoạn thứ nhất 1916 Giai đoạn thứ hai 11 1918 "
            "Đức tuyên chiến với Nga sau đó là Pháp Diễn ra chủ yếu ở châu Âu "
            "Mỹ tham chiến cùng phe Hiệp ước Nga rút khỏi chiến tranh "
            "Đức đầu hàng Chiến tranh kết thúc"
        ),
    },
    {
        "id": "hist_07",
        "out_name": "hist_07_chart_1876_1914_a.png",
        "zip_path": "Dataset/Lich Su va Dia Li 8/Lich Su va Dia Li 8_Crop/figure_page40_1.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 8/lich-su-va-dia-li-8.jsonl",
        "category": "chart",
        "ground_truth": "Triệu km2 Triệu người 15 60 55,5 12 50 10,6 40 9 30 6 20 3 10 0,9 6,0 0 1876 1914 Năm Diện tích Dân số",
    },
    {
        "id": "hist_08",
        "out_name": "hist_08_chart_1876_1914_b.png",
        "zip_path": "Dataset/Lich Su va Dia Li 8/Lich Su va Dia Li 8_Crop/figure_page39_0.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 8/lich-su-va-dia-li-8.jsonl",
        "category": "chart",
        "ground_truth": "Triệu km2 Triệu người 40 400 393,5 33,5 30 300 251,9 22,5 20 200 10 100 0 1876 1914 Năm Diện tích Dân số",
    },
    {
        "id": "hist_09",
        "out_name": "hist_09_chart_gdp.png",
        "zip_path": "Dataset/Lich Su va Dia Li 9/Lich Su va Dia Li 9_Crop/figure_page95_1.png",
        "jsonl_path": "Dataset/Lich Su va Dia Li 9/lich-su-va-dia-li-9.jsonl",
        "category": "chart",
        "ground_truth": "GDP tỉ USD 2 000 1 810 1 500 1 140 1 000 576 500 330 0 1991 2000 2010 2021 Năm",
    },
    {
        "id": "hist_10",
        "out_name": "hist_10_ly_thuong_kiet_map.png",
        "zip_path": "Dataset/Ly Thuong Kiet/Ly Thuong Kiet_Crop/figure_page48_0.png",
        "jsonl_path": "Dataset/Ly Thuong Kiet/LSVNBT_T.18.jsonl",
        "category": "historical_map",
        "ground_truth": (
            "TỐNG HOÀNH SƠN UNG CHÂU QUẢNG NGUYÊN LƯU KỶ THÁI BÌNH MÔN HOÀNG KIM MẢN "
            "TƯ MINH VĨNH BÌNH THIÊN LONG KHÂM CHÂU THÂN CẢNH PHÚC CỔ VẠN LIÊM CHÂU "
            "ĐẠI VIỆT QUAN LANG VI THỦ AN TÔ MẬU VĨNH AN LÝ THƯỜNG KIỆT THIÊN ĐỨC "
            "THĂNG LONG SÔNG HỒNG BIỂN ĐÔNG CHÚ THÍCH Quân Lý Thường Kiệt tấn công "
            "Quân Tôn Đản tấn công Thành quân Tống Trạm quân Tống Tướng Lý Sông Đường biên giới ngày nay"
        ),
    },
]


def _find_default_zip() -> Optional[Path]:
    zips = sorted(PROJECT_ROOT.glob("Dataset-*.zip"))
    return zips[0] if zips else None


def _lookup_caption_for_figure(
    zf: zipfile.ZipFile,
    jsonl_path: str,
    figure_fname: str,
) -> Tuple[str, str, str]:
    """Return (record_id, figure_caption, caption_short) matching a figure filename."""
    for line in zf.read(jsonl_path).decode("utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        for item in obj.get("figure_detail") or []:
            p = str(item.get("path") or "").replace("\\", "/")
            if Path(p).name == figure_fname:
                return (
                    str(obj.get("id", "")),
                    str(item.get("caption") or "").strip(),
                    str(obj.get("caption_short") or "").strip(),
                )
    return "", "", ""


def _collect_extra_captions(zf: zipfile.ZipFile, existing_ids: set, target_total: int = 20) -> List[Dict[str, str]]:
    """Collect diverse real History figure_detail captions across all books for TTS benchmarking."""
    extra: List[Dict[str, str]] = []
    jsonls = sorted(n for n in zf.namelist() if n.endswith(".jsonl"))
    for jf in jsonls:
        book = jf.split("/")[1]
        for line in zf.read(jf).decode("utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            rec_id = str(obj.get("id", ""))
            if rec_id in existing_ids:
                continue
            figs = obj.get("figure_detail") or []
            if not figs:
                continue
            cap = str(figs[0].get("caption") or "").strip()
            if len(cap.split()) >= 60 and ("**" in cap or "\n" in cap):
                extra.append(
                    {
                        "id": f"tts_hist_{len(extra) + 1:02d}",
                        "book": book,
                        "record_id": rec_id,
                        "figure_caption": cap,
                        "caption_short": str(obj.get("caption_short") or "").strip(),
                    }
                )
                existing_ids.add(rec_id)
                break
        if len(extra) >= target_total:
            break
    return extra


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract compact History OCR+TTS benchmark pack")
    parser.add_argument("--zip-path", type=Path, default=None, help="Path to Dataset- History-*.zip")
    args = parser.parse_args()

    zip_path = args.zip_path or _find_default_zip()
    if zip_path is None or not zip_path.exists():
        print("[ERROR] Could not find Dataset-*.zip in workspace root.")
        return 1

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    ocr_samples: List[Dict[str, Any]] = []
    used_record_ids = set()

    with zipfile.ZipFile(zip_path) as zf:
        for spec in CURATED_OCR_FIGURES:
            img_bytes = zf.read(spec["zip_path"])
            out_img = IMAGES_DIR / spec["out_name"]
            out_img.write_bytes(img_bytes)

            fig_fname = Path(spec["zip_path"]).name
            rec_id, fig_cap, short_cap = _lookup_caption_for_figure(zf, spec["jsonl_path"], fig_fname)
            if rec_id:
                used_record_ids.add(rec_id)

            ocr_samples.append(
                {
                    "id": spec["id"],
                    "image": spec["out_name"],
                    "source_zip_path": spec["zip_path"],
                    "book": spec["zip_path"].split("/")[1],
                    "category": spec["category"],
                    "lang": "vi",
                    "ground_truth": spec["ground_truth"],
                    "record_id": rec_id,
                    "figure_caption": fig_cap,
                    "caption_short": short_cap,
                }
            )

        extra_tts = _collect_extra_captions(zf, used_record_ids, target_total=10)

    tts_captions: List[Dict[str, str]] = [
        {
            "id": s["id"],
            "book": s["book"],
            "record_id": s["record_id"],
            "figure_caption": s["figure_caption"],
            "caption_short": s["caption_short"],
        }
        for s in ocr_samples
        if s["figure_caption"]
    ] + extra_tts

    manifest = {
        "source_archive": zip_path.name,
        "num_ocr_samples": len(ocr_samples),
        "num_tts_samples": len(tts_captions),
        "ocr_samples": ocr_samples,
        "tts_samples": tts_captions,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    total_kb = sum(p.stat().st_size for p in IMAGES_DIR.glob("*.png")) / 1024.0
    print(f"[DONE] Extracted {len(ocr_samples)} real History OCR images ({total_kb:.1f} KB total) -> {IMAGES_DIR}")
    print(f"[DONE] Collected {len(tts_captions)} real History captions -> {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
