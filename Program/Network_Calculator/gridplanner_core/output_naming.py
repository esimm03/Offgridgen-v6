from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, Optional


def _title_token(token: str) -> str:
    token = str(token or "").strip()
    if not token:
        return ""
    return token[:1].upper() + token[1:]


def project_suffix(value: Any, default: str = "Output") -> str:
    raw = str(value or "").strip()
    tokens = [part for part in re.split(r"[^A-Za-z0-9]+", raw) if part]
    clean = [_title_token(part) for part in tokens if part.lower() != "project"]
    return "_".join(clean) or default


def suffix_from_ctx(ctx: Optional[Dict[str, Any]], default: str = "Output") -> str:
    ctx = ctx or {}
    for key in ("project_name", "output_name", "run_label", "run_id"):
        value = str(ctx.get(key) or "").strip()
        if value:
            return project_suffix(value, default=default)
    return default


def public_stem(stem: str) -> str:
    stem = Path(str(stem or "")).stem
    stem = re.sub(r"[^A-Za-z0-9_]+", "_", stem).strip("_")
    if not stem:
        stem = "Output"
    return stem[:1].upper() + stem[1:]


def suffixed_filename(stem: str, extension: str, ctx: Optional[Dict[str, Any]] = None) -> str:
    ext = str(extension or "")
    if ext and not ext.startswith("."):
        ext = "." + ext
    return f"{public_stem(stem)}_{suffix_from_ctx(ctx)}{ext}"


def suffixed_path(folder: str, stem: str, extension: str, ctx: Optional[Dict[str, Any]] = None) -> str:
    return os.path.join(str(folder), suffixed_filename(stem, extension, ctx))

