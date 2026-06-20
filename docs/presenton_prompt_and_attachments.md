# Presenton 生成 PPT 用 Prompt 和附件说明

## Write Prompt

请生成一份课程设计答辩 PPT，主题为：

《YOLO神经网络加速DM二维码识别定位系统》

风格要求：

- 中文 PPT。
- 简洁、专业、偏技术，但不要太学术。
- 适合给答辩老师汇报，时长约 6-8 分钟。
- 页面不要太花哨，不要堆大段文字。
- 使用清晰的流程图、模块图、对比表和结果页。
- 主色建议：深蓝、绿色、浅灰，整体像工程项目汇报。
- 每页标题明确，正文用短句。
- 页数控制在 10-12 页。
- 不要生成营销风格封面，不要夸张动画。

项目背景：

本项目是一个 Windows 电脑上可运行的 Python Demo，用于识别和定位 Data Matrix / DM 二维码。系统使用 Ultralytics YOLO11n 做目标检测定位，使用 OpenCV 读取摄像头或本地图片，并对 YOLO 检测框对应的 ROI 区域进行图像处理，最后使用 zxing-cpp 对 Data Matrix 码进行解码。项目最终版本采用“拍照后识别”，即打开摄像头预览后，按 Space 或 C 拍照，然后进行 YOLO 检测、ROI 裁剪、图像增强和解码，结果保存到 outputs/captures。

项目目标：

1. 使用 YOLO 神经网络完成 DM 码定位。
2. 使用 OpenCV 完成摄像头读取、图像处理和可视化。
3. 检测到 DM 码后裁剪 ROI。
4. 对 ROI 做灰度化、滤波、CLAHE 对比度增强、自适应二值化等处理。
5. 使用 zxing-cpp 解码 Data Matrix 内容。
6. 在结果图中显示检测框、置信度和解码内容。
7. 提供合成数据集生成脚本和真实手机图片自动标注脚本。
8. 使用 yolo11n.pt 迁移学习训练，最终模型保存为 runs/dm/train/weights/best.pt。
9. 优先保证课堂演示稳定。

核心技术路线：

输入图像或摄像头画面 -> YOLO11n 检测 DM 码区域 -> 裁剪 ROI -> 图像增强处理 -> zxing-cpp 解码 -> 保存原图、标注图、结果文本。

请在 PPT 中解释为什么要用 YOLO：

- 如果直接对整张手机拍摄图片解码，背景、反光、屏幕边框、倾斜角度会影响解码器。
- YOLO 先解决“DM 码在哪里”的定位问题。
- 解码器只处理裁剪出来的 ROI 小区域，可以减少背景干扰，提高演示稳定性。
- 这体现了“目标检测 + 传统图像处理 + 条码解码”的组合思路。

数据集构建：

- 合成数据集：使用脚本生成 Data Matrix 码，并随机加入缩放、旋转、模糊、噪声、亮度变化、透视扰动，生成 YOLO 标签。
- 真实数据集：用户将真实手机拍摄图片放入 real_images/。
- 使用 prepare_real_dataset.py 脚本，通过 zxing-cpp 获取 Data Matrix 四个角点，并自动生成 YOLO 标注。
- 真实图片共 22 张，其中 21 张可自动生成 YOLO 标签，1 张因为无法直接读取角点，自动标注阶段跳过。
- 需要特别说明：这张跳过图片只是不能自动生成训练标签，不代表最终系统不能识别。最终 Demo 通过 YOLO 定位和 ROI 解码后可以解码成功，结果为 DEMO001。

训练信息：

- 基础模型：yolo11n.pt。
- 训练方式：迁移学习。
- 真实数据微调后模型路径：runs/dm/train/weights/best.pt。
- 训练设备：NVIDIA GeForce RTX 4050 Laptop GPU。
- PyTorch CUDA 可用。
- 训练命令示例：

.venv\Scripts\python.exe scripts\train_dm_yolo.py --data datasets\dm_real\data.yaml --model runs\dm\train\weights\best.pt --epochs 50 --imgsz 640 --device 0 --batch 8

最终 Demo 命令：

.venv\Scripts\python.exe scripts\demo_dm_yolo.py --source 0 --model runs\dm\train\weights\best.pt

Demo 使用方式：

- 运行命令后打开摄像头预览窗口。
- 点击 OpenCV 窗口。
- 按 Space 或 C 拍照并开始识别。
- 系统自动完成 YOLO 检测、ROI 裁剪、图像增强和解码。
- 输出文件固定保存到：
  - outputs/captures/latest_raw.jpg
  - outputs/captures/latest_annotated.jpg
  - outputs/captures/latest_result.txt
- 按 Q 或 Esc 退出。

关键问题与解决：

1. pylibdmtx 在 Windows 上容易出现 DLL 问题，最终改用 zxing-cpp 作为主解码器。
2. 实时识别容易受手抖、对焦和画面抖动影响，最终改为拍照后识别，更适合课堂演示。
3. 检测框曾经偏大，原因是显示框和内部解码 ROI 扩展框混在一起。后来将二者分离：显示框只画 YOLO 原始框，内部 ROI 可以扩大但不显示。
4. 一张真实图自动标注失败，但最终通过 YOLO 定位后可以解码成功，说明 YOLO 定位降低了复杂背景干扰。
5. CPU 训练较慢，已安装 CUDA 版 PyTorch 并使用 RTX 4050 训练。

建议 PPT 结构：

第 1 页：封面
标题：YOLO神经网络加速DM二维码识别定位系统
副标题：课程设计答辩汇报
关键词：YOLO11n / OpenCV / Data Matrix / GPU训练 / 拍照识别

第 2 页：项目背景与需求
说明 DM 码应用场景和手机拍摄识别难点。

第 3 页：系统总体方案
用流程图展示：输入 -> YOLO检测 -> ROI裁剪 -> 图像增强 -> DM解码 -> 结果输出。

第 4 页：为什么使用 YOLO 加速定位
对比直接整图解码和 YOLO 先定位再解码。

第 5 页：数据集构建
展示合成数据和真实手机图片微调；说明 22 张真实图、21 张自动标注、1 张跳过但最终可识别。

第 6 页：模型训练
展示 yolo11n.pt 迁移学习、RTX 4050 GPU、best.pt 输出路径和训练命令。

第 7 页：图像处理与解码流程
展示 ROI 灰度化、CLAHE、滤波、自适应二值化、zxing-cpp 解码。

第 8 页：检测框显示修正
说明显示框和内部解码 ROI 分离，解决框变大的问题。

第 9 页：Demo 运行方式
展示最终命令和按键操作：Space/C 拍照识别，Q/Esc 退出。

第 10 页：实验/演示结果
展示检测数量、置信度、解码结果，例如 decoded: DEMO001 或 DM-DEMO-2026-001。

第 11 页：问题处理与工程优化
总结 DLL、摄像头、训练速度、真实图干扰、框大小等问题。

第 12 页：总结与展望
总结端到端闭环；展望加入更多真实数据、困难样本手工标注、更多光照角度场景。

输出要求：

- 生成可直接答辩使用的 PPT。
- 每页少文字，多结构化表达。
- 不要把代码大段贴进 PPT，只保留关键命令。
- 技术表述准确，不要说“识别率 100%”这种绝对说法。
- 最后一页写“谢谢老师，欢迎提问”。

## Recommended Attachments

请优先上传这些附件给 Presenton：

1. `D:\workspace\yolo加速\docs\答辩讲稿提纲.md`
2. `D:\workspace\yolo加速\README.md`
3. `D:\workspace\yolo加速\requirements.txt`
4. `D:\workspace\yolo加速\datasets\dm_real\data.yaml`
5. `D:\workspace\yolo加速\datasets\dm_real\skipped.txt`
6. `D:\workspace\yolo加速\scripts\demo_dm_yolo.py`
7. `D:\workspace\yolo加速\scripts\prepare_real_dataset.py`
8. `D:\workspace\yolo加速\scripts\train_dm_yolo.py`
9. `D:\workspace\yolo加速\scripts\generate_dm_dataset.py`

如果你已经运行过 Demo，并且存在下面文件，也建议上传作为结果截图：

1. `D:\workspace\yolo加速\outputs\captures\latest_annotated.jpg`
2. `D:\workspace\yolo加速\outputs\captures\latest_result.txt`
3. `D:\workspace\yolo加速\outputs\verification_skipped.jpg`

不要上传这个旧文件：

- `D:\workspace\yolo加速\docs\YOLO_DM码识别定位系统_答辩汇报.pptx`

这个文件是之前本地手工生成的版本，WPS 打不开，不建议作为 Presenton 附件。
