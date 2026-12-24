"""Excel (.xlsx) & CSV import/export helpers for locked character/entity glossary."""
from __future__ import annotations

import csv
import io
from typing import Any

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill

COLUMNS = ["zh", "th", "entity_type", "policy", "notes", "locked"]
HEADER_ALIASES = {
    "zh": {"zh", "chinese", "source", "source_zh", "จีน", "ชื่อจีน", "คำจีน"},
    "th": {"th", "thai", "transliteration", "target_th", "ไทย", "คำทับศัพท์", "ชื่อไทย"},
    "entity_type": {"entity_type", "type", "category", "ประเภท"},
    "policy": {"policy", "action", "rule", "นโยบาย"},
    "notes": {"notes", "note", "context", "relationship", "หมายเหตุ", "ความสัมพันธ์"},
    "locked": {"locked", "lock", "ล็อก", "ล็อค"},
}
VALID_TYPES = {"character", "organization", "location", "term"}
VALID_POLICIES = {"transliterate", "translate", "keep"}


def _norm_header(value: Any) -> str:
    raw = str(value or "").strip().lower()
    for canonical, aliases in HEADER_ALIASES.items():
        if raw in aliases:
            return canonical
    return raw


def _to_bool_int(value: Any, default: int = 1) -> int:
    if value is None or str(value).strip() == "":
        return default
    text = str(value).strip().lower()
    if text in {"0", "false", "no", "n", "unlock", "ไม่ล็อก", "ไม่ล็อค"}:
        return 0
    return 1


def _clean_rows(raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for row in raw_rows:
        norm = {_norm_header(k): v for k, v in row.items()}
        zh = str(norm.get("zh") or "").strip()
        th = str(norm.get("th") or "").strip()
        if not zh or not th:
            continue
        etype = str(norm.get("entity_type") or "character").strip().lower()
        if etype not in VALID_TYPES:
            if any(w in etype for w in ("org", "company", "องค์กร", "บริษัท")):
                etype = "organization"
            elif any(w in etype for w in ("loc", "place", "สถาน", "เมือง")):
                etype = "location"
            elif any(w in etype for w in ("term", "คำ")):
                etype = "term"
            else:
                etype = "character"
        policy = str(norm.get("policy") or "transliterate").strip().lower()
        if policy not in VALID_POLICIES:
            policy = "translate" if "แปล" in policy else "transliterate"
        notes = str(norm.get("notes") or "").strip()
        locked = _to_bool_int(norm.get("locked"), default=1)
        cleaned.append({
            "zh": zh, "th": th, "entity_type": etype,
            "policy": policy, "notes": notes, "locked": locked,
        })
    return cleaned


def parse_glossary_upload(filename: str, content: bytes) -> list[dict[str, Any]]:
    lower = filename.lower()
    if lower.endswith(".csv"):
        text = content.decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text))
        return _clean_rows(list(reader))
    if lower.endswith(".xlsx") or lower.endswith(".xlsm"):
        wb = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
        ws = wb.active
        rows_iter = ws.iter_rows(values_only=True)
        header = next(rows_iter, None)
        if not header:
            return []
        keys = [str(h or "").strip() for h in header]
        raw = [dict(zip(keys, vals)) for vals in rows_iter]
        wb.close()
        return _clean_rows(raw)
    raise ValueError("รองรับเฉพาะไฟล์ .xlsx หรือ .csv เท่านั้น")


def build_template_xlsx(entries: list[dict[str, Any]] | None = None) -> bytes:
    wb = Workbook()
    ws = wb.active
    ws.title = "Glossary"
    ws.append(COLUMNS)
    header_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True)
    for col_idx in range(1, len(COLUMNS) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
    if entries:
        for e in entries:
            ws.append([e["zh"], e["th"], e["entity_type"], e["policy"], e.get("notes", ""), int(e.get("locked", 1))])
    else:
        ws.append(["顾总", "ประธานกู้", "character", "transliterate", "พระเอก / ท่านประธาน", 1])
        ws.append(["天盛集团", "เทียนเซิ่งกรุ๊ป", "organization", "transliterate", "ชื่อบริษัท", 1])
        ws.append(["江城", "เจียงเฉิง", "location", "transliterate", "ชื่อเมือง", 1])
    widths = [20, 24, 16, 16, 30, 10]
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[chr(64 + i)].width = w
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
