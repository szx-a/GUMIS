"""生成合成示例图、测量结果与全部报告文件，用于演示和验收。"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.color import lab2rgb

from glaze_uniformity.config import MeasurementConfig, save_config
from glaze_uniformity.core.pipeline import analyze_image
from glaze_uniformity.report import export_bundle


def build_demo_rgb(height: int = 600, width: int = 800) -> np.ndarray:
    """生成带轻微 L* 渐变和一个微小亮点的釉面合成图。"""
    lab = np.empty((height, width, 3), dtype=np.float64)
    lab[..., 0] = 60.0 + np.linspace(-1.0, 1.0, width)[None, :]
    lab[..., 1] = 2.0
    lab[..., 2] = 2.0
    # 3x3 微小亮点，用于展示孤立小伪影剔除
    lab[100:103, 150:153] = [90.0, 0.0, 0.0]
    rgb = np.asarray(lab2rgb(lab), dtype=np.float64)
    return np.clip(rgb, 0.0, 1.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/demo"))
    parser.add_argument("--height", type=int, default=600)
    parser.add_argument("--width", type=int, default=800)
    args = parser.parse_args()

    output_dir: Path = args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    image_path = output_dir / "样例原图.png"
    rgb = build_demo_rgb(args.height, args.width)
    image_array = np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(image_array, mode="RGB").save(image_path, format="PNG")

    base = MeasurementConfig()
    config = replace(
        base,
        roi=replace(base.roi, mode="manual", rect=(0, 0, args.width, args.height)),
    )
    result = analyze_image(image_path, config)
    bundle = export_bundle(result, output_dir)
    save_config(config, output_dir / "测量配置.json")

    print(f"合成示例图: {image_path}")
    print(f"判定: {result.grade.kind}：{result.grade.label}")
    print(
        "ΔE00 均值/最大值/超限面积占比: "
        f"{result.summary.delta_e00.mean:.4f} / "
        f"{result.summary.delta_e00.maximum:.4f} / "
        f"{result.summary.delta_e00.share_gt_acceptable * 100:.2f}%"
    )
    for name, path in bundle.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
