"""界面辅助函数。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re


def unique_export_directory(base_dir: str | Path, prefix: str = "测量") -> Path:
    """在 base_dir 下生成带时间戳且不冲突的导出子目录路径（不创建目录）。"""
    base = Path(base_dir)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = base / f"{prefix}_{stamp}"
    suffix = 1
    while candidate.exists():
        candidate = base / f"{prefix}_{stamp}_{suffix}"
        suffix += 1
    return candidate


def safe_filename(name: str, fallback: str = "标准样") -> str:
    """把用户输入转为 Windows 可用的文件名主干。"""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name).strip(" .")
    return cleaned or fallback
