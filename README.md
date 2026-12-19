# 釉面匀度图像测量系统

Windows 桌面端釉面颜色均匀性测量系统（首版 v0.1.0，软件功能完成；阈值待实物样品标定）。

英文简称：**GUMIS**（Glaze Uniformity Measurement and Inspection System）。

首版验收证据见 [docs/验收记录.md](docs/验收记录.md)。

## 界面预览

| 图像与 ROI | 测量结果与热力图 |
| --- | --- |
| ![图像与 ROI](docs/ui_roi.png) | ![测量结果](docs/ui_result.png) |

截图由首版界面配合 `tools/make_demo.py` 生成的合成样例产生，仅用于展示界面与流程。

## 首版功能

- **输入**：本地 8 位 PNG/JPG/TIFF 图像；应用 EXIF 方向；嵌入 ICC 时转换为 sRGB；透明通道在线性光空间按白色背景合成；16 位/浮点图像明确拒绝，避免静默降位。
- **ROI 与预处理**：手动矩形 ROI、自动 ROI（空白背景图或图像边缘背景统计）、孤立小伪影剔除、在线性光空间做高斯平滑。
- **参考**：整图均值（评价图内均匀性）与标准样（评价对标准样的符合性）两种模式；标准样参考可创建、保存、载入，并强制校验预处理与 HSV 分箱设置一致。
- **核心定量**：固定 N×N（默认 10×10）或自适应分块；CIELAB + CIEDE2000 色差；按有效像素面积加权统计均值、中位数、方差、标准差、极差、P95、最大值及阈值面积占比。
- **辅助筛查**：HSV 直方图皮尔逊相关，色相按参考圆周均值对齐；只作预警，不单独决定等级。
- **分级**：默认优秀/合格/不合格按 ΔE00 面积占比与 95% 容差判定；阈值可配置。
- **重复测量**：多张图片按同一配置测量，输出每项指标的均值与样本标准差（ddof=1）。
- **输出**：热力图 PNG、分区数据 CSV、指标与参数 JSON、Word 报告；重复测量另存 JSON/CSV。
- **界面**：PySide6 桌面端，支持图片载入、ROI 拖拽、参数设置、标准样管理、结果/热力图/逐块数据显示、重复测量与导出。
- **相机**：大恒相机采集接口已预留（[camera.py](glaze_uniformity/io/camera.py)），首版界面中对应操作禁用；后续接入 Galaxy SDK / gxipy 不改变核心算法。

## 目录结构

```text
glaze_uniformity/
  config.py          配置模型与默认值
  formatting.py      展示用数值格式
  serialization.py   结果序列化
  core/              预处理、ROI、分块、颜色、指标、分级、重复性、流程
  io/                本地图像读取、相机接口（预留）
  report/            热力图、CSV、JSON、Word 报告
  ui/                桌面界面（PySide6）
tools/make_demo.py   合成示例与完整报告生成脚本
configs/default.json 默认配置
docs/                界面截图与验收记录
```

## 环境与安装

- Python 3.11（工作区独立虚拟环境 `.venv`，不污染系统 Python）
- 依赖版本见 `requirements.lock.txt`；直接依赖见 `pyproject.toml`

```powershell
# 新建环境并安装（已有 .venv 时无需重复）
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.lock.txt
uv pip install --python .venv\Scripts\python.exe -e . --no-deps

# 启动桌面界面
.\.venv\Scripts\python.exe -m glaze_uniformity

# 生成合成示例与完整报告到 outputs/demo
.\.venv\Scripts\python.exe tools\make_demo.py
```

## 界面使用

1. “文件 → 打开图像”载入图片。
2. 在“图像 / ROI”页左键拖拽框选 ROI；或切换为自动 ROI（可选空白背景图）。滚轮缩放，右键拖动平移，双击适应窗口。
3. 选择参考模式。整图均值用于均匀性；标准样模式需先载入标准样参考，或用“将当前图像设为标准样”创建。
4. 设置网格与阈值，点击“运行测量”。结果显示在“测量结果”页，左侧切换到“热力图”和“分区数据”。
5. 点击“导出全部”输出热力图 PNG、分区 CSV、指标 JSON 与 Word 报告。
6. 点击“重复测量（多图）”选择多张同尺寸、同位置图像，查看/导出重复性统计。
7. 常用参数在界面中设置；完整预处理与 HSV 分箱参数可通过“载入/保存参数配置”编辑 JSON。

## 输出

单次测量导出（`export_bundle`）：

- `热力图.png`：分块 ΔE00 空间热力图；
- `分区数据.csv`：逐块 L*、a*、b*、ΔE00、HSV 相关值、有效面积与超限标记；
- `指标.json`：指标、参考色与参考直方图、配置、图像哈希、提示警示；相机采集参数首版为空；
- `报告.docx`：判定、测量信息、ΔE00 定量结果、HSV 辅助筛查、热力图、最差分块、参数与限制说明。

重复测量分组另存 `重复性统计.json` 与 `重复性统计.csv`，标准差采用样本标准差（ddof=1）。

**索引约定**：分块行列号在输出中从 1 开始；像素坐标 x0、y0、x1、y1 从 0 开始，右下开区间。

## 精度与限制

- CIEDE2000 使用 Sharma、Wu、Dalal 的 34 对标准参考色对进行自动化校验。
- CIELAB 与 ΔE00 全程使用 float64 计算，不使用 8 位 Lab。
- 当前没有实拍图、标准样、色卡和空白背景板；ΔE00 0.8 / 1.5 与 HSV 档位均为可配置的内控默认值，不能视为已完成计量标定的绝对色度阈值。
- 相机接入后必须固定曝光、增益和白平衡并记录采集参数；正式使用前需用实物样品做阈值标定。
- 灰度/无 ICC 图像、透明通道、16 位图像等边界情况会被明确警告或拒绝，避免静默降精度。
- 相机直连、实物标定与 Windows 可执行程序打包不在首版范围内。
