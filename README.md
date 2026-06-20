# YOLO 神经网络加速 DM 二维码识别定位系统

这是一个面向课程设计和课堂演示的 Python Demo 项目。系统使用 Ultralytics YOLO11n 定位 Data Matrix / DM 码，使用 OpenCV 读取摄像头或本地图片，对检测到的 ROI 区域做图像增强，并使用 `zxing-cpp` 解码内容。

最终演示入口是“拍照后识别”：打开摄像头预览，按 `Space` 或 `C` 拍照，然后一次性完成 YOLO 检测、ROI 裁剪、图像处理和 DM 解码。

## 功能特点

- YOLO11n 检测 DM 码位置。
- OpenCV 支持摄像头、本地图片输入和可视化显示。
- 检测后裁剪 ROI，并做灰度化、CLAHE、滤波、自适应二值化等处理。
- `zxing-cpp` 作为主解码器，`pylibdmtx` 保留为备用依赖和合成数据生成支持。
- 支持生成合成 DM 码数据集。
- 支持用真实手机拍摄图片自动生成 YOLO 标签。
- 支持 CUDA 显卡训练，训练完成模型保存为 `runs/dm/train/weights/best.pt`。
- 仓库内开源了一个已训练模型：`models/best.pt`。

## 目录结构

```text
.
├─ README.md
├─ requirements.txt
├─ scripts/
│  ├─ generate_dm_dataset.py     # 生成合成 DM 数据集
│  ├─ prepare_real_dataset.py    # 用真实图片自动生成 YOLO 标签
│  ├─ train_dm_yolo.py           # YOLO 训练脚本
│  ├─ demo_dm_yolo.py            # 最终拍照识别 Demo
│  ├─ capture_then_decode.py     # 备用拍照识别脚本
│  ├─ create_test_dm_code.py     # 生成测试 DM 码图片
│  └─ verify_demo_pipeline.py    # 图片离线验证脚本
├─ samples/
│  └─ *.png                      # 小体积测试样例
├─ models/
│  └─ best.pt                    # 已训练 YOLO 模型
└─ docs/
   ├─ presenton_prompt_and_attachments.md
   └─ 答辩讲稿提纲.md
```

以下目录和文件默认不上传 GitHub，会由脚本或训练过程生成：

```text
.venv/
datasets/
real_images/
runs/
outputs/
*.pt
```

例外：`models/best.pt` 是已经开源的演示模型，会随仓库提交。

## 安装环境

建议使用 Windows + Python 3.10 或 3.11。

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

如果要使用 NVIDIA GPU 训练，请安装 CUDA 版 PyTorch。示例：

```powershell
.venv\Scripts\python.exe -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

验证 GPU：

```powershell
.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

## 生成合成数据集

```powershell
.venv\Scripts\python.exe scripts\generate_dm_dataset.py --output datasets\dm_synth --train 800 --val 160
```

快速测试可以减少数量：

```powershell
.venv\Scripts\python.exe scripts\generate_dm_dataset.py --output datasets\dm_synth --train 120 --val 30
```

数据集类别只有一个：

```text
0: dm_code
```

## 准备真实图片数据集

把真实手机拍摄的 DM 码图片放到：

```text
real_images/
```

然后运行：

```powershell
.venv\Scripts\python.exe scripts\prepare_real_dataset.py --input real_images --output datasets\dm_real
```

脚本会尝试用 `zxing-cpp` 读取 Data Matrix 四角点，并生成 YOLO 格式标签：

```text
datasets/dm_real/
├─ images/train
├─ images/val
├─ labels/train
├─ labels/val
├─ previews
├─ data.yaml
└─ skipped.txt
```

注意：`skipped.txt` 里的图片只是“无法自动生成训练标签”，不代表最终系统一定无法识别。最终 Demo 会先用 YOLO 定位，再对 ROI 解码。

## 训练 YOLO11n

合成数据训练：

```powershell
.venv\Scripts\python.exe scripts\train_dm_yolo.py --data datasets\dm_synth\data.yaml --model yolo11n.pt --epochs 50 --imgsz 640
```

真实图片微调，使用 GPU：

```powershell
.venv\Scripts\python.exe scripts\train_dm_yolo.py --data datasets\dm_real\data.yaml --model runs\dm\train\weights\best.pt --epochs 50 --imgsz 640 --device 0 --batch 8 --project runs\dm_real --name train --workers 0
```

训练完成后，演示脚本默认读取：

```text
runs/dm/train/weights/best.pt
```

如果你的模型保存在其它目录，请手动复制到该路径，或运行 Demo 时通过 `--model` 指定。仓库已经提供了训练好的模型，也可以直接使用：

```text
models/best.pt
```

## 运行 Demo

摄像头拍照识别：

```powershell
.venv\Scripts\python.exe scripts\demo_dm_yolo.py --source 0 --model runs\dm\train\weights\best.pt
```

如果没有重新训练，也可以直接使用仓库内模型：

```powershell
.venv\Scripts\python.exe scripts\demo_dm_yolo.py --source 0 --model models\best.pt
```

使用方式：

- 点击 OpenCV 预览窗口。
- 按 `Space` 或 `C` 拍照并识别。
- 按 `Q` 或 `Esc` 退出。

每次拍照都会覆盖保存最新结果：

```text
outputs/captures/latest_raw.jpg
outputs/captures/latest_annotated.jpg
outputs/captures/latest_result.txt
```

本地图片验证：

```powershell
.venv\Scripts\python.exe scripts\demo_dm_yolo.py --source samples\dm_demo_2026_001.png --model runs\dm\train\weights\best.pt
```

无窗口离线验证：

```powershell
.venv\Scripts\python.exe scripts\verify_demo_pipeline.py --image samples\dm_demo_2026_001.png --model runs\dm\train\weights\best.pt --output outputs\verification_result.jpg
```

## 系统流程

```text
摄像头 / 图片
  -> OpenCV 读取图像
  -> YOLO11n 检测 DM 码位置
  -> 裁剪检测框 ROI
  -> 灰度化 + CLAHE + 滤波 + 自适应二值化
  -> zxing-cpp 解码 Data Matrix
  -> 输出标注图、置信度和解码文本
```

显示框和解码 ROI 是分开的：

- 显示框：只画 YOLO 原始检测框，尽量贴近 DM 码。
- 解码 ROI：内部可以扩大，提升解码容错率，但不会显示成大框。

## 常见问题

### 摄像头打不开

尝试：

```powershell
.venv\Scripts\python.exe scripts\demo_dm_yolo.py --source 1 --model runs\dm\train\weights\best.pt
```

同时检查：

- 摄像头是否被微信、会议软件或浏览器占用。
- Windows 隐私设置是否允许桌面应用访问摄像头。
- USB 摄像头是否需要重新插拔。

### 找不到 zxingcpp

```powershell
pip install zxing-cpp
```

验证：

```powershell
python -c "import zxingcpp; print('zxing ok')"
```

### 检测到了但解码为空

可以尝试：

- 让 DM 码更清晰，减少反光。
- 让码区完整进入画面，保留白边。
- 提高光照，降低手抖。
- 使用 `--conf 0.15` 降低检测阈值。
- 使用真实拍摄图片继续微调模型。

### 训练太慢

CPU 训练可以降低参数：

```powershell
.venv\Scripts\python.exe scripts\train_dm_yolo.py --data datasets\dm_synth\data.yaml --model yolo11n.pt --epochs 20 --imgsz 416 --batch 8 --device cpu
```

## GitHub 上传说明

仓库默认只上传源码、样例、文档和配置。不要上传以下内容：

- `.venv/`
- `datasets/`
- `real_images/`
- `runs/`
- `outputs/`
- 除 `models/best.pt` 外的其它 `*.pt`

仓库已经包含一个最终演示模型：`models/best.pt`。训练过程中产生的其它权重和运行目录仍不建议提交。

## 答辩材料

`docs/presenton_prompt_and_attachments.md` 里包含 Presenton 生成 PPT 的 prompt 和推荐附件。

`docs/答辩讲稿提纲.md` 是答辩时可参考的讲稿。
