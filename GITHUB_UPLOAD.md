# GitHub 上传前检查清单

## 建议上传的内容

```text
README.md
requirements.txt
.gitignore
.gitattributes
GITHUB_UPLOAD.md
scripts/
samples/
models/best.pt
docs/presenton_prompt_and_attachments.md
docs/答辩讲稿提纲.md
```

## 不建议上传的内容

这些内容体积较大，或包含本地训练输出、真实拍摄图片、环境文件，已经写入 `.gitignore`：

```text
.venv/
datasets/
real_images/
runs/
outputs/
*.pt
*.pth
*.onnx
*.engine
```

例外：`models/best.pt` 是本项目开源的最终演示模型，可以提交到仓库。

## 模型文件怎么处理

训练好的模型原始输出在：

```text
runs/dm/train/weights/best.pt
```

仓库中开源副本放在：

```text
models/best.pt
```

如果后续重新训练模型，请把新的 `best.pt` 复制到 `models/best.pt` 后再提交。训练过程中的其它权重、日志和运行目录不建议提交。

如果模型变得很大，再考虑使用 GitHub Releases、网盘或课程平台附件。

## 真实图片怎么处理

`real_images/` 是真实手机拍摄图片，可能包含环境、桌面、手机屏幕等隐私信息，不建议上传公开仓库。

如果需要展示真实效果，建议只放经过裁剪或打码的少量示例图，或者放在答辩 PPT 中。

## 初始化 Git 仓库

当前目录里如果没有有效 Git 仓库，可以运行：

```powershell
git init
git add README.md requirements.txt .gitignore .gitattributes GITHUB_UPLOAD.md scripts samples models/best.pt docs/presenton_prompt_and_attachments.md docs/答辩讲稿提纲.md
git commit -m "Initial YOLO Data Matrix demo project"
```

然后按 GitHub 新仓库页面提示添加远程地址：

```powershell
git remote add origin https://github.com/<your-name>/<your-repo>.git
git branch -M main
git push -u origin main
```

## 上传前检查

查看将要提交的文件：

```powershell
git status --short
git ls-files
```

确认没有出现：

```text
.venv/
datasets/
real_images/
runs/
outputs/
除 models/best.pt 外的其它 *.pt
```
