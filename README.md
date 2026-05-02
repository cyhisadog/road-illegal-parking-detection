# 基于深度学习的道路违停检测（YOLOv8 + YOLO11 对比）

面向客户需求的完整实验流程：**车辆检测** + **ROI 多边形规则**区分合法车位 / 禁停区；视频可选 **轨迹 + 静止帧** 区分「驶过」与「违停」。交付物为**训练好的权重**、**验证指标对比 JSON**、**带标注的验收图片/视频**。

## 环境

```bash
pip install -r requirements.txt
python main.py smoke
```

`smoke` 会拉取 `yolov8n.pt`、`yolo11n.pt` 并对官方测试图各跑一次，用于确认环境与网络。

**无本地 GPU**：在 [Google Colab](https://colab.research.google.com) 或阿里云 DWS 选择 GPU 运行时，上传本项目或 Git 克隆后同样执行上述命令；训练命令中可加 `--device 0`，纯 CPU 则 `--device cpu`（较慢）。

## 公开数据集建议（客户无数据）

任选其一或组合，导出为 **YOLO txt 格式**（每图同名 `.txt`）：

| 来源 | 说明 |
|------|------|
| [Roboflow Universe](https://universe.roboflow.com) | 搜索 `parking`、`vehicle`、`traffic`，Export → YOLOv8 |
| [VisDrone](https://github.com/VisDrone/VisDrone-Dataset) | 无人机视角车辆密集，需转 YOLO 标签 |
| [UA-DETRAC](https://detrac-db.rit.albany.edu/) | 道路车辆，需转格式 |

若只有「车」一类框、无违停语义：仍可用本项目的 **`config/roi_example.json`** 在固定机位上定义禁停区/车位区，用几何规则产出违停判定（与预训练 COCO 车类配合即可快速验收）。

## 数据目录准备

将原始 `图片/` 与 `标签/`（YOLO 格式 `.txt`）准备好后：

```bash
python main.py prepare-data --images path/to/images --labels path/to/labels --out datasets/custom --names vehicle
```

会生成 `datasets/custom/images/{train,val}`、`labels/{train,val}` 以及 **`datasets/custom/data.yaml`**。多类时 `--names car,illegal,legal` 等按你的标注 id 顺序列出。

请编辑 `data.yaml` 顶部的 `path:` 为**数据集根目录的绝对路径**（Colab 上多为 `/content/...`）。

## 训练（双模型对比实验）

```bash
python main.py train-both --data datasets/custom/data.yaml --epochs 100 --batch 16 --device 0
```

依次训练 **YOLOv8** 与 **YOLO11**（`yolo11n.pt` 起训）。结果与 `best.pt` 路径写在 `runs/train_compare/train_manifest.json`。

## 验证集指标对比

```bash
python main.py eval-compare --data datasets/custom/data.yaml ^
  --weights-v8 runs/train_compare/yolov8_exp/weights/best.pt ^
  --weights-v11 runs/train_compare/yolo11_exp/weights/best.pt ^
  --out runs/eval_compare/report.json
```

（Linux/macOS 将 `^` 改为 `\`。）`report.json` 含各模型 **mAP、精度、召回、估计推理耗时**，可直接写入实验报告。

## 图片 / 视频推理与验收素材

1. 按你的画面修改 **`config/roi_example.json`** 中多边形坐标（可与 `image_size_hint` 同分辨率标定）。
2. 双模型对比输出（默认绘制 ROI）：

```bash
python main.py infer --source path/to/img_or_video_or_folder --mode compare ^
  --weights-v8 runs/train_compare/yolov8_exp/weights/best.pt ^
  --weights-v11 runs/train_compare/yolo11_exp/weights/best.pt ^
  --roi config/roi_example.json --out-dir runs/acceptance
```

3. **视频**且需区分「路过」与「路边违停」时，增加 **`--video-stationary`**，并可在 JSON 中调节 `stationary` 字段（窗口长度、位移阈值、连续静止帧数）。

4. 仅跑单个模型：

```bash
python main.py infer --source path/to.jpg --mode single --weights yolov8n.pt --out-dir runs/demo
```

输出目录含 **`summary.json`** 及带框图或 `*_yolov8.mp4` / `*_yolo11.mp4`。

## 交付给客户

建议打包：

- `runs/train_compare/yolov8_exp/weights/best.pt`
- `runs/train_compare/yolo11_exp/weights/best.pt`
- `runs/eval_compare/report.json`
- `runs/acceptance/` 下验收用图片与视频
- `config/roi_example.json`（若客户机位固定，改为他们的坐标版本）

## Colab

打开 `notebooks/Colab_违停检测全流程.ipynb`，按单元顺序：安装依赖 → 上传数据 → `prepare-data` → `train-both` → `eval-compare` → `infer`。

## 项目结构

```
├── main.py                 # 统一入口
├── requirements.txt
├── config/roi_example.json # ROI + 静止判定参数
├── datasets/custom/        # prepare-data 输出位置
├── src/
│   ├── pipeline.py         # 检测 + ROI + 可选静止逻辑
│   ├── roi_rules.py
│   ├── stationary.py
│   ├── prepare_dataset.py
│   ├── train_both.py
│   ├── eval_compare.py
│   └── infer_media.py
└── notebooks/
```

## 状态标签说明

| 标签 | 含义 |
|------|------|
| `legal` | 框中心在合法停车多边形内 |
| `illegal` | 在禁停区内；视频静止模式下需连续静止足够帧 |
| `transit` | 在禁停区内但判定为移动（驶过），不记为违停 |
| `unknown` | 未落在上述任一区域（仅几何规则时常见） |
