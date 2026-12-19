"""本地图像读取与 sRGB 归一化。

严格性约定：
- 目前只接受 8 位图像；16 位 PNG/TIFF 与浮点模式会明确报错，避免静默降位。
- 有 ICC 配置时用相对色度意图转换到 sRGB；没有 ICC 时明确记录“按 sRGB 解释”。
- EXIF 方向会被应用；透明通道在线性光空间按白色背景合成。
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageCms, ImageOps, UnidentifiedImageError

from ..core.color import linear_to_srgb, srgb_to_linear, validate_rgb
from ..core.models import ImageMetadata
from ..errors import ImageLoadError

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@dataclass(frozen=True)
class LoadedImage:
    """读取后的 sRGB 浮点图像及其元数据。"""

    rgb: np.ndarray
    metadata: ImageMetadata


def _profile_description(profile: ImageCms.ImageCmsProfile) -> str | None:
    try:
        description = ImageCms.getProfileDescription(profile)
    except Exception:
        return None
    if not description:
        return None
    text = re.sub(r"\s+", " ", str(description)).strip()
    return text or None


def _high_bit_depth_reason(image: Image.Image) -> str | None:
    if image.mode in ("I", "F") or image.mode.startswith("I;16"):
        return f"Pillow 模式 {image.mode}"
    if image.format == "TIFF":
        try:
            bits = image.tag_v2.get(258)
        except Exception:
            bits = None
        if bits is not None:
            values = bits if isinstance(bits, (tuple, list)) else (bits,)
            if any(int(value) > 8 for value in values):
                return f"TIFF BitsPerSample={values}"
    return None


def _load_from_pillow(
    opened: Image.Image, image_path: Path, file_sha256: str
) -> LoadedImage:
    bit_depth_reason = _high_bit_depth_reason(opened)
    if bit_depth_reason is not None:
        raise ImageLoadError(
            f"暂不支持高位深图像（{bit_depth_reason}）：{image_path}；首版仅支持 8 位图像"
        )

    original_mode = opened.mode
    icc_bytes = opened.info.get("icc_profile")
    orientation = 1
    try:
        orientation = int(opened.getexif().get(0x0112, 1) or 1)
    except Exception:
        orientation = 1
    try:
        image = ImageOps.exif_transpose(opened)
    except Exception as exc:
        raise ImageLoadError(f"应用 EXIF 方向失败：{image_path}（{exc}）") from exc
    exif_transposed = orientation not in (1, 0)

    warnings_list: list[str] = []
    has_alpha = (
        image.mode in ("RGBA", "LA", "PA", "RGBa", "La")
        or "transparency" in image.info
    )
    alpha: Image.Image | None = None
    if has_alpha:
        rgba = image.convert("RGBA")
        alpha = rgba.getchannel("A")
        base = rgba.convert("RGB")
    else:
        base = image

    icc_description: str | None = None
    icc_converted = False
    if icc_bytes:
        try:
            source_profile = ImageCms.ImageCmsProfile(BytesIO(icc_bytes))
            icc_description = _profile_description(source_profile)
            target_profile = ImageCms.createProfile("sRGB")
            work = base
            if work.mode not in ("RGB", "CMYK", "L"):
                warnings_list.append(
                    f"原图模式 {work.mode} 无法直接应用 ICC 配置，已先转换到 RGB 再应用 ICC"
                )
                work = work.convert("RGB")
            converted = ImageCms.profileToProfile(
                work,
                source_profile,
                target_profile,
                outputMode="RGB",
                renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
            )
            base_rgb = converted.convert("RGB")
            icc_converted = True
        except ImageLoadError:
            raise
        except Exception as exc:
            raise ImageLoadError(
                f"ICC 配置转换失败：{image_path}（{exc}）"
            ) from exc
    else:
        base_rgb = base.convert("RGB")
        warnings_list.append("图像未嵌入 ICC 配置文件，按 sRGB 解释")

    if original_mode in ("L", "LA"):
        warnings_list.append("灰度图已复制为 RGB 三通道，不包含色度信息")
    elif original_mode not in ("RGB", "RGBA"):
        warnings_list.append(f"原图模式 {original_mode} 已转换为 RGB")

    rgb_array = np.asarray(base_rgb, dtype=np.float64) / 255.0
    if alpha is not None:
        alpha_array = np.asarray(alpha, dtype=np.float64) / 255.0
        linear = srgb_to_linear(rgb_array)
        alpha_3 = alpha_array[..., None]
        linear = alpha_3 * linear + (1.0 - alpha_3)
        rgb_array = linear_to_srgb(linear)
        warnings_list.append("透明通道已在线性光空间按白色背景合成")

    rgb_array = validate_rgb(rgb_array)
    height, width = rgb_array.shape[:2]
    metadata = ImageMetadata(
        source_path=str(image_path.resolve()),
        file_sha256=file_sha256,
        width=int(width),
        height=int(height),
        original_mode=original_mode,
        exif_transposed=exif_transposed,
        icc_profile=icc_description,
        icc_converted_to_srgb=icc_converted,
        alpha_composited=alpha is not None,
        warnings=tuple(warnings_list),
    )
    return LoadedImage(rgb=rgb_array, metadata=metadata)


def load_rgb_image(path: str | Path) -> LoadedImage:
    """读取一张 8 位图像并返回 sRGB 浮点 RGB（[0,1]，float64）。"""
    image_path = Path(path)
    try:
        raw = image_path.read_bytes()
    except OSError as exc:
        raise ImageLoadError(f"无法读取图像文件：{image_path}（{exc}）") from exc

    if raw.startswith(_PNG_SIGNATURE) and len(raw) > 24 and raw[24] > 8:
        raise ImageLoadError(
            f"暂不支持 {raw[24]} 位 PNG：{image_path}；首版仅支持 8 位图像"
        )

    file_sha256 = sha256(raw).hexdigest()
    try:
        with Image.open(BytesIO(raw)) as opened:
            return _load_from_pillow(opened, image_path, file_sha256)
    except ImageLoadError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageLoadError(f"无法解码图像：{image_path}（{exc}）") from exc
