"""Numbered visual review packs, artifact finalization, and offline HTML review gallery."""

from __future__ import annotations

from collections import defaultdict
import html
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image, ImageDraw

from change_detection.paths import RUNS_ROOT
from change_detection.scenes import prepare_custom_scenes as pcs
from change_detection.scenes import stage25b_loss_eval as s25b
from change_detection.scenes import tinycd_loss_masks as tlm
from change_detection.scenes.labeling.geometry import (
    MASK_PALETTE,
    _extract_pixel_rings,
    _rasterize_feature_rings,
    rasterize_polygons,
)


DEFAULT_REVIEW_ROOT = RUNS_ROOT / "stage25" / "review"


def _draw_polygon_overlay(
    base_rgb: Image.Image,
    geojson: dict,
    include_codes: tuple[int, ...],
    title: str,
) -> Image.Image:
    """Draw semi-transparent fills, crisp outlines, and building_id badges onto an RGB copy."""
    w, h = base_rgb.size
    fc_props = geojson.get("properties") or {}
    rgba = base_rgb.convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)

    fill_alpha = {1: (239, 68, 68, 78), 2: (6, 182, 212, 78), 255: (245, 158, 11, 88)}
    stroke_rgba = {1: (255, 85, 85, 245), 2: (34, 235, 255, 245), 255: (255, 196, 36, 245)}

    badges: list[tuple[int, int, str, tuple[int, int, int]]] = []
    for feat in geojson["features"]:
        code = int(feat["properties"]["class_code"])
        if code not in include_codes:
            continue
        bid = str(feat["properties"]["building_id"])
        rings = _extract_pixel_rings(feat, fc_props)
        fmask = _rasterize_feature_rings(rings, w, h)
        ov_arr = np.asarray(overlay, dtype=np.uint8).copy()
        ov_arr[fmask] = fill_alpha[code]
        overlay = Image.fromarray(ov_arr, mode="RGBA")
        odraw = ImageDraw.Draw(overlay)
        for ring in rings:
            pts = [(float(x), float(y)) for x, y in ring]
            odraw.line(pts, fill=stroke_rgba[code], width=2)
        ys, xs = np.nonzero(fmask)
        if len(xs):
            cx, cy = int(np.mean(xs)), int(np.mean(ys))
            badges.append((cx, cy, bid, MASK_PALETTE[code]))

    composed = Image.alpha_composite(rgba, overlay).convert("RGB")
    draw = ImageDraw.Draw(composed)
    for cx, cy, bid, col in badges:
        bw = max(24, len(bid) * 7 + 6)
        bx = max(2, min(w - bw - 2, cx - bw // 2))
        by = max(22, min(h - 15, cy - 6))
        draw.rectangle((bx, by, bx + bw, by + 13), fill=(12, 15, 20), outline=col, width=1)
        draw.text((bx + 3, by + 1), bid, fill=(248, 250, 252))

    out = Image.new("RGB", (w, h + 24), (18, 22, 28))
    out.paste(composed, (0, 24))
    hdr_draw = ImageDraw.Draw(out)
    hdr_draw.text((8, 6), title, fill=(238, 242, 246))
    return out


def _render_color_mask(mask: np.ndarray, geojson: dict, scene_id: str) -> Image.Image:
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for code, color in MASK_PALETTE.items():
        rgb[mask == code] = color
    summary = s25b.summarize_label_mask(mask)
    counts = defaultdict(int)
    for feat in geojson["features"]:
        counts[int(feat["properties"]["class_code"])] += 1

    header_h = 44
    out = Image.new("RGB", (w, h + header_h), (18, 22, 28))
    out.paste(Image.fromarray(rgb, mode="RGB"), (0, header_h))
    draw = ImageDraw.Draw(out)
    cp = summary["class_pixels"]
    unc_pct = summary["uncertain_ratio"] * 100.0
    line1 = (
        f"{scene_id} | Lost(1): {counts[1]} ({cp['1']:,} px) | "
        f"New(2): {counts[2]} ({cp['2']:,} px) | "
        f"Uncertain(255): {counts[255]} ({cp['255']:,} px, {unc_pct:.2f}%)"
    )
    draw.text((8, 6), line1, fill=(240, 244, 248))
    legend_items = [
        (0, "0: Sabit/Hedef disi"),
        (1, "1: Kaybolan bina"),
        (2, "2: Yeni bina"),
        (255, "255: Belirsiz"),
    ]
    lx = 8
    for code, text in legend_items:
        draw.rectangle((lx, 24, lx + 12, 36), fill=MASK_PALETTE[code], outline=(220, 225, 230))
        draw.text((lx + 16, 24), text, fill=(215, 222, 230))
        lx += 165
    return out


def _render_zoom_crops(
    t1_rgb: Image.Image,
    t2_rgb: Image.Image,
    geojson: dict,
    scene_id: str,
) -> Image.Image:
    """Render 3x zoomed [T1 | T2 | Polygon Overlay] verification strips for every polygon."""
    w, h = t1_rgb.size
    fc_props = geojson.get("properties") or {}
    a_np = np.asarray(t1_rgb, dtype=np.uint8)
    b_np = np.asarray(t2_rgb, dtype=np.uint8)

    t1_ov = np.asarray(_draw_polygon_overlay(t1_rgb, geojson, (1, 255), "").crop((0, 24, w, h + 24)))
    t2_ov = np.asarray(_draw_polygon_overlay(t2_rgb, geojson, (2, 255), "").crop((0, 24, w, h + 24)))

    entries = []
    for feat in geojson["features"]:
        bid = str(feat["properties"]["building_id"])
        code = int(feat["properties"]["class_code"])
        rings = _extract_pixel_rings(feat, fc_props)
        fmask = _rasterize_feature_rings(rings, w, h)
        ys, xs = np.nonzero(fmask)
        if not len(xs):
            continue
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        entries.append((bid, code, int(fmask.sum()), x0, y0, x1, y1))

    if not entries:
        empty = Image.new("RGB", (600, 120), (20, 24, 30))
        ImageDraw.Draw(empty).text((12, 48), f"{scene_id}: no polygons", fill=(230, 235, 240))
        return empty

    tile_sz = 144
    row_w = tile_sz * 3 + 16
    cols = 2 if len(entries) > 6 else 1
    rows_n = int(np.ceil(len(entries) / cols))
    header_h = 30
    cell_h = tile_sz + 22
    canvas = Image.new("RGB", (cols * row_w + (cols + 1) * 10, header_h + rows_n * cell_h + 10), (18, 22, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (10, 8),
        f"{scene_id} | Yakinlastirilmis cati poligon kontrolu ({len(entries)} oge): [T1]  [T2]  [Poligon]",
        fill=(240, 244, 248),
    )

    for idx, (bid, code, area_px, x0, y0, x1, y1) in enumerate(entries):
        col_i = idx % cols
        row_i = idx // cols
        cx = (x0 + x1) // 2
        cy = (y0 + y1) // 2
        span = max(x1 - x0 + 1, y1 - y0 + 1)
        half = max(24, min(110, int(span * 0.72)))
        rx0 = max(0, min(w - half * 2, cx - half))
        ry0 = max(0, min(h - half * 2, cy - half))
        rx1 = min(w, rx0 + half * 2)
        ry1 = min(h, ry0 + half * 2)

        crop_t1 = Image.fromarray(a_np[ry0:ry1, rx0:rx1]).resize((tile_sz, tile_sz), Image.NEAREST)
        crop_t2 = Image.fromarray(b_np[ry0:ry1, rx0:rx1]).resize((tile_sz, tile_sz), Image.NEAREST)
        ov_src = t2_ov if code == 2 else t1_ov
        crop_ov = Image.fromarray(ov_src[ry0:ry1, rx0:rx1]).resize((tile_sz, tile_sz), Image.NEAREST)

        ox = 10 + col_i * (row_w + 10)
        oy = header_h + row_i * cell_h
        tag_color = MASK_PALETTE[code]
        draw.text(
            (ox, oy + 2),
            f"{bid} (sinif {code}, {area_px} px, kutu [{x0},{y0}]-[{x1},{y1}])",
            fill=tag_color,
        )
        canvas.paste(crop_t1, (ox, oy + 16))
        canvas.paste(crop_t2, (ox + tile_sz + 4, oy + 16))
        canvas.paste(crop_ov, (ox + tile_sz * 2 + 8, oy + 16))

    return canvas


def render_scene_review_pack(
    scene_dir: Path,
    review_dir: Path,
    geojson: dict | None = None,
) -> dict[str, Path]:
    """Generate all 6 required numbered inspection visuals under ``review_dir``."""
    scene_dir = Path(scene_dir)
    review_dir = Path(review_dir)
    review_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((scene_dir / "metadata.json").read_text(encoding="utf-8"))
    sid = meta["id"]
    if geojson is None:
        geojson = json.loads((scene_dir / "polygons.geojson").read_text(encoding="utf-8"))

    t1_rgb = Image.open(scene_dir / "t1.png").convert("RGB")
    t2_rgb = Image.open(scene_dir / "t2.png").convert("RGB")
    mask = tlm.read_mask(scene_dir / "label.png", (0, 1, 2, 255))

    p1 = review_dir / "01_t1_rgb.png"
    p2 = review_dir / "02_t2_rgb.png"
    p3 = review_dir / "03_t1_lost_polygons.png"
    p4 = review_dir / "04_t2_new_polygons.png"
    p5 = review_dir / "05_color_reference_mask.png"
    p6 = review_dir / "06_zoom_crops.png"

    t1_rgb.save(p1, format="PNG", compress_level=6)
    t2_rgb.save(p2, format="PNG", compress_level=6)
    _draw_polygon_overlay(
        t1_rgb,
        geojson,
        include_codes=(1, 255),
        title=f"{sid} | 03: T1 ({meta['t1_date']}) uzerinde kaybolan binalar (1) ve belirsiz (255)",
    ).save(p3, format="PNG", compress_level=6)
    _draw_polygon_overlay(
        t2_rgb,
        geojson,
        include_codes=(2, 255),
        title=f"{sid} | 04: T2 ({meta['t2_date']}) uzerinde yeni binalar (2) ve belirsiz (255)",
    ).save(p4, format="PNG", compress_level=6)
    _render_color_mask(mask, geojson, sid).save(p5, format="PNG", compress_level=6)
    _render_zoom_crops(t1_rgb, t2_rgb, geojson, sid).save(p6, format="PNG", compress_level=6)

    return {
        "01_t1_rgb": p1,
        "02_t2_rgb": p2,
        "03_t1_lost_polygons": p3,
        "04_t2_new_polygons": p4,
        "05_color_reference_mask": p5,
        "06_zoom_crops": p6,
    }


def _atomic_write_text(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f"{target.stem}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
        tmp_path.replace(target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _atomic_write_mask_png(mask: np.ndarray, target: Path) -> str:
    if mask.ndim != 2 or mask.dtype != np.uint8:
        raise ValueError("Expected 2D uint8 grayscale mask")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with NamedTemporaryFile(
            dir=target.parent,
            prefix=f"{target.stem}.",
            suffix=".tmp.png",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
        Image.fromarray(mask, mode="L").save(tmp_path, format="PNG", compress_level=6)
        sha = pcs.sha256_file(tmp_path)
        tmp_path.replace(target)
        tmp_path = None
        return sha
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def finalize_scene_label_artifacts(
    scene_dir: Path,
    geojson: dict,
    *,
    labeler: str,
    labeling_method: str,
    review_dir: Path | None = None,
    qa_auditor: str | None = None,
    qa_status: str = "pending_independent_qa",
    qa_notes: str = "",
) -> dict:
    """Validate & atomically write polygons.geojson, label.png, updated metadata.json,
    and 6 numbered review visuals. Always enforces reviewed=False and never creates freeze.json."""
    scene_dir = Path(scene_dir)
    meta_path = scene_dir / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    width = int(meta["width"])
    height = int(meta["height"])

    mask = rasterize_polygons(geojson, width=width, height=height)
    label_summary = s25b.summarize_label_mask(mask)

    geojson_path = scene_dir / "polygons.geojson"
    label_path = scene_dir / "label.png"
    _atomic_write_text(geojson_path, json.dumps(geojson, indent=2, ensure_ascii=False) + "\n")
    label_sha = _atomic_write_mask_png(mask, label_path)

    verified_mask = tlm.read_mask(label_path, (0, 1, 2, 255))
    if verified_mask.shape != (height, width):
        raise ValueError(f"Mask dimension mismatch: {verified_mask.shape} != {(height, width)}")

    t1_sha = pcs.sha256_file(scene_dir / "t1.png")
    t2_sha = pcs.sha256_file(scene_dir / "t2.png")
    geojson_sha = pcs.sha256_file(geojson_path)

    counts = defaultdict(int)
    for feat in geojson["features"]:
        counts[int(feat["properties"]["class_code"])] += 1

    meta["reviewed"] = False
    meta["reviewer"] = "pending_human_review"
    meta["labeling_status"] = "agent_labeled_awaiting_human_review"
    meta["labeling_method"] = labeling_method
    meta["labeler"] = labeler
    meta["qa_auditor"] = qa_auditor or "pending_independent_qa"
    meta["qa_status"] = qa_status
    if qa_notes:
        meta["qa_notes"] = qa_notes
    meta["labeled_counts"] = {
        "lost_buildings": int(counts[1]),
        "new_buildings": int(counts[2]),
        "uncertain_regions": int(counts[255]),
        "total_polygons": int(len(geojson["features"])),
    }
    meta["label_pixel_summary"] = {
        **label_summary,
        "uncertain_percent": round(label_summary["uncertain_ratio"] * 100.0, 4),
    }

    rel_dir = f"runs/stage25/labels/{meta['id']}"
    files = meta.setdefault("files", {})
    files.setdefault("t1", {})["sha256"] = t1_sha
    files.setdefault("t2", {})["sha256"] = t2_sha
    files["label"] = {"path": f"{rel_dir}/label.png", "sha256": label_sha}
    files["polygons"] = {"path": f"{rel_dir}/polygons.geojson", "sha256": geojson_sha}

    _atomic_write_text(meta_path, json.dumps(meta, indent=2, ensure_ascii=False) + "\n")

    if review_dir is not None:
        render_scene_review_pack(scene_dir, review_dir, geojson=geojson)

    return meta


def build_review_gallery(
    manifest_path: Path = s25b.DEFAULT_EVAL_MANIFEST,
    labels_root: Path = s25b.DEFAULT_LABELS_ROOT,
    review_root: Path = DEFAULT_REVIEW_ROOT,
    disagreements_path: Path | None = None,
) -> Path:
    """Build a self-contained offline HTML visual review gallery (zero external URLs)."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    review_root = Path(review_root)
    review_root.mkdir(parents=True, exist_ok=True)

    disagreements: list[dict] = []
    if disagreements_path and Path(disagreements_path).is_file():
        raw_d = json.loads(Path(disagreements_path).read_text(encoding="utf-8"))
        disagreements = raw_d.get("disagreements", []) if isinstance(raw_d, dict) else raw_d

    scene_records = []
    total_pos_px = 0
    for entry in manifest["scenes"]:
        sid = entry["id"]
        meta_path = Path(labels_root) / sid / "metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        px_sum = meta.get("label_pixel_summary") or {}
        cp = px_sum.get("class_pixels") or {"0": 0, "1": 0, "2": 0, "255": 0}
        pos_px = int(cp.get("1", 0)) + int(cp.get("2", 0))
        total_pos_px += pos_px
        scene_records.append((meta, pos_px))

    total_lost = sum((m.get("labeled_counts") or {}).get("lost_buildings", 0) for m, _ in scene_records)
    total_new = sum((m.get("labeled_counts") or {}).get("new_buildings", 0) for m, _ in scene_records)
    total_unc = sum((m.get("labeled_counts") or {}).get("uncertain_regions", 0) for m, _ in scene_records)
    freeze_exists = (Path(labels_root) / "freeze.json").exists()
    all_unreviewed = all(m.get("reviewed") is False for m, _ in scene_records)

    table_rows = []
    scene_cards = []
    for meta, pos_px in scene_records:
        sid = meta["id"]
        lc = meta.get("labeled_counts") or {}
        px_sum = meta.get("label_pixel_summary") or {}
        cp = px_sum.get("class_pixels") or {"0": 0, "1": 0, "2": 0, "255": 0}
        share_pct = (100.0 * pos_px / total_pos_px) if total_pos_px else 0.0
        unc_pct = float(px_sum.get("uncertain_percent", 0.0))
        align_px = (meta.get("alignment") or {}).get("measured_shift_px", {}).get("euclidean_px", 0.0)

        table_rows.append(
            f"<tr>"
            f"<td><a href='#scene-{html.escape(sid)}'>{html.escape(meta.get('display_name_tr', sid))}</a></td>"
            f"<td><code>{html.escape(meta.get('scenario_bucket', ''))}</code></td>"
            f"<td>{html.escape(meta['t1_date'])} &rarr; {html.escape(meta['t2_date'])}</td>"
            f"<td class='num'>{align_px:.3f} px</td>"
            f"<td class='num'>{lc.get('lost_buildings', 0)}</td>"
            f"<td class='num'>{lc.get('new_buildings', 0)}</td>"
            f"<td class='num'>{lc.get('uncertain_regions', 0)} ({unc_pct:.2f}%)</td>"
            f"<td class='num'>{pos_px:,} ({share_pct:.1f}%)</td>"
            f"<td><span class='badge badge-warn'>reviewed=false</span></td>"
            f"</tr>"
        )

        img_specs = [
            ("01_t1_rgb.png", f"1. T1 RGB ({meta['t1_date']})"),
            ("02_t2_rgb.png", f"2. T2 RGB ({meta['t2_date']})"),
            ("03_t1_lost_polygons.png", "3. T1 Kaybolan Poligonlar (1) + Belirsiz (255)"),
            ("04_t2_new_polygons.png", "4. T2 Yeni Poligonlar (2) + Belirsiz (255)"),
            ("05_color_reference_mask.png", "5. Renkli Referans Maskesi"),
            ("06_zoom_crops.png", "6. Yakinlastirilmis Cati Kontrolleri"),
        ]
        imgs_html = []
        for fname, caption in img_specs:
            rel_src = f"{sid}/{fname}"
            imgs_html.append(
                f"<figure class='shot'>"
                f"<img src='{html.escape(rel_src)}' alt='{html.escape(caption)}' loading='lazy' onclick='openLightbox(this.src, this.alt)'/>"
                f"<figcaption>{html.escape(caption)}</figcaption>"
                f"</figure>"
            )

        qa_notes = html.escape(str(meta.get("qa_notes", "Bagimsiz QA notu yok.")))
        label_sha = html.escape(str((meta.get("files") or {}).get("label", {}).get("sha256", ""))[:16])
        scene_cards.append(
            f"<section class='card' id='scene-{html.escape(sid)}'>"
            f"<div class='card-head'>"
            f"<div><h2>{html.escape(meta.get('display_name_tr', sid))}</h2>"
            f"<p class='sub'><code>{html.escape(sid)}</code> &middot; {html.escape(meta.get('scenario_bucket', ''))} "
            f"&middot; {html.escape(meta['t1_date'])} &rarr; {html.escape(meta['t2_date'])} "
            f"&middot; Hizalama: {align_px:.3f} px &middot; label SHA-256: <code>{label_sha}...</code></p></div>"
            f"<div class='badges'>"
            f"<span class='badge badge-red'>Kaybolan: {lc.get('lost_buildings', 0)} ({int(cp.get('1', 0)):,} px)</span>"
            f"<span class='badge badge-cyan'>Yeni: {lc.get('new_buildings', 0)} ({int(cp.get('2', 0)):,} px)</span>"
            f"<span class='badge badge-amber'>Belirsiz: {lc.get('uncertain_regions', 0)} ({unc_pct:.2f}%)</span>"
            f"</div></div>"
            f"<p class='meta-line'><strong>Etiketleyen:</strong> {html.escape(str(meta.get('labeler', '')))} &middot; "
            f"<strong>Bagimsiz QA:</strong> {html.escape(str(meta.get('qa_auditor', '')))} ({html.escape(str(meta.get('qa_status', '')))}) &middot; "
            f"<strong>Insan incelemesi:</strong> reviewed={str(meta.get('reviewed')).lower()}</p>"
            f"<p class='qa-note'><strong>QA Ozeti:</strong> {qa_notes}</p>"
            f"<div class='grid'>{''.join(imgs_html)}</div>"
            f"</section>"
        )

    disagree_rows = []
    for d in disagreements:
        disagree_rows.append(
            f"<tr>"
            f"<td><code>{html.escape(str(d.get('scene_id', '')))}</code></td>"
            f"<td><code>{html.escape(str(d.get('building_id', '-')))}</code></td>"
            f"<td>{html.escape(str(d.get('category', '')))}</td>"
            f"<td>{html.escape(str(d.get('finding', '')))}</td>"
            f"<td>{html.escape(str(d.get('resolution', '')))}</td>"
            f"</tr>"
        )
    disagree_section = (
        "<section class='card'><h2>Bagimsiz QA Anlasmazlik ve Duzeltme Listesi</h2>"
        "<table><thead><tr><th>Sahne</th><th>Bina/Bolge</th><th>Kategori</th><th>QA Bulgusu</th><th>Durum / Karar</th></tr></thead>"
        f"<tbody>{''.join(disagree_rows) if disagree_rows else '<tr><td colspan=5>Kayitli anlasmazlik yok.</td></tr>'}</tbody></table></section>"
    )

    gallery_html = f"""<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Asama 2.5B-2 Insan Inceleme Galerisi</title>
<style>
:root {{
  --bg: #0f1318; --panel: #171d26; --border: #283241; --text: #edf2f7; --muted: #94a3b8;
  --red: #ef4444; --cyan: #06b6d4; --amber: #f59e0b; --green: #22c55e;
}}
body.light {{
  --bg: #f4f6f9; --panel: #ffffff; --border: #d8e0ea; --text: #141b24; --muted: #4b5563;
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
header {{ padding: 20px 28px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }}
header h1 {{ margin: 0; font-size: 20px; }}
.sub {{ color: var(--muted); font-size: 13px; margin: 4px 0 0; }}
button.theme {{ background: var(--panel); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 7px 12px; cursor: pointer; font-size: 13px; }}
main {{ max-width: 1560px; margin: 0 auto; padding: 20px 24px 48px; }}
.banner {{ background: rgba(245, 158, 11, 0.14); border: 1px solid var(--amber); border-radius: 8px; padding: 12px 16px; margin-bottom: 18px; font-size: 14px; }}
.kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 18px; }}
.kpi {{ background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px; }}
.kpi .v {{ font-size: 22px; font-weight: 700; font-variant-numeric: tabular-nums; }}
.kpi .l {{ font-size: 12px; color: var(--muted); }}
.card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px; margin-bottom: 20px; }}
.card-head {{ display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 10px; }}
.card h2 {{ margin: 0; font-size: 17px; }}
.badges {{ display: flex; flex-wrap: wrap; gap: 6px; }}
.badge {{ display: inline-block; padding: 3px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
.badge-red {{ background: rgba(239, 68, 68, 0.18); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.45); }}
.badge-cyan {{ background: rgba(6, 182, 212, 0.18); color: #67e8f9; border: 1px solid rgba(6, 182, 212, 0.45); }}
.badge-amber {{ background: rgba(245, 158, 11, 0.18); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.45); }}
.badge-warn {{ background: rgba(245, 158, 11, 0.20); color: var(--amber); border: 1px solid var(--amber); }}
body.light .badge-red {{ color: #991b1b; }}
body.light .badge-cyan {{ color: #155e75; }}
body.light .badge-amber {{ color: #92400e; }}
.meta-line, .qa-note {{ font-size: 13px; color: var(--muted); margin: 8px 0; }}
.grid {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin-top: 12px; }}
@media (max-width: 1100px) {{ .grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
.shot {{ margin: 0; background: rgba(0,0,0,0.18); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }}
.shot img {{ width: 100%; height: auto; display: block; cursor: zoom-in; }}
.shot figcaption {{ padding: 6px 9px; font-size: 12px; color: var(--muted); border-top: 1px solid var(--border); }}
table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }}
th {{ color: var(--muted); font-weight: 600; }}
td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
a {{ color: #38bdf8; text-decoration: none; }}
a:hover {{ text-decoration: underline; }}
code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }}
#lightbox {{ position: fixed; inset: 0; background: rgba(0,0,0,0.88); display: none; align-items: center; justify-content: center; flex-direction: column; z-index: 1000; padding: 20px; }}
#lightbox.open {{ display: flex; }}
#lightbox img {{ max-width: 96vw; max-height: 88vh; border: 1px solid #475569; border-radius: 6px; }}
#lightbox p {{ color: #e2e8f0; margin-top: 10px; font-size: 14px; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>Asama 2.5B-2: Bagimsiz Bina Kaybi Veri Seti Inceleme Galerisi</h1>
    <p class="sub">Cevrimdisi insan inceleme paketi &middot; Model tahmini icermez &middot; Tum etiketler ajan uretimi + bagimsiz ajan QA denetiminden gecmistir</p>
  </div>
  <button class="theme" onclick="document.body.classList.toggle('light')">Acik / Koyu Tema</button>
</header>
<main>
  <div class="banner">
    <strong>Durum:</strong> Insan incelemesi bekleniyor. Tum sahnelerde <code>reviewed={str(not all_unreviewed).lower()}</code> (hepsi <code>false</code>: {str(all_unreviewed).lower()}), <code>freeze.json</code> mevcut degil ({str(not freeze_exists).lower()}). Gorsellere tiklayarak tam boyutta inceleyebilirsiniz.
  </div>
  <div class="kpis">
    <div class="kpi"><div class="v">{len(scene_records)}</div><div class="l">Bagimsiz Sahne</div></div>
    <div class="kpi"><div class="v">{total_lost}</div><div class="l">Kaybolan Bina (Sinif 1)</div></div>
    <div class="kpi"><div class="v">{total_new}</div><div class="l">Yeni Bina (Sinif 2)</div></div>
    <div class="kpi"><div class="v">{total_unc}</div><div class="l">Belirsiz Bolge (Sinif 255)</div></div>
    <div class="kpi"><div class="v">{total_pos_px:,}</div><div class="l">Toplam Pozitif Piksel (1+2)</div></div>
  </div>
  <section class="card">
    <h2>Sahne Ozeti ve Pozitif Piksel Paylari</h2>
    <table>
      <thead>
        <tr>
          <th>Sahne</th><th>Kategori</th><th>Tarihler</th><th>Hizalama</th>
          <th>Kaybolan</th><th>Yeni</th><th>Belirsiz (255)</th><th>Pozitif Piksel (Pay)</th><th>Onay</th>
        </tr>
      </thead>
      <tbody>{''.join(table_rows)}</tbody>
    </table>
  </section>
  {disagree_section}
  {''.join(scene_cards)}
</main>
<div id="lightbox" onclick="this.classList.remove('open')">
  <img id="lb-img" src="" alt=""/>
  <p id="lb-cap"></p>
</div>
<script>
function openLightbox(src, cap) {{
  document.getElementById('lb-img').src = src;
  document.getElementById('lb-cap').textContent = cap;
  document.getElementById('lightbox').classList.add('open');
}}
document.addEventListener('keydown', function(e) {{
  if (e.key === 'Escape') document.getElementById('lightbox').classList.remove('open');
}});
</script>
</body>
</html>
"""
    out_path = review_root / "gallery.html"
    _atomic_write_text(out_path, gallery_html)
    return out_path
