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

## 模型文件怎么处理

训练好的模型在：

```text
runs/dm/train/weights/best.pt
```

这个文件不建议直接提交到 GitHub 仓库。如果老师或同学需要复现，有两种方式：

1. 按 README 重新生成数据并训练。
2. 把 `best.pt` 上传到 GitHub Releases、网盘或课程平台附件，在 README 中补充下载链接。

## 真实图片怎么处理

`real_images/` 是真实手机拍摄图片，可能包含环境、桌面、手机屏幕等隐私信息，不建议上传公开仓库。

如果需要展示真实效果，建议只放经过裁剪或打码的少量示例图，或者放在答辩 PPT 中。

## 初始化 Git 仓库

当前目录里如果没有有效 Git 仓库，可以运行：

```powershell
git init
git add README.md requirements.txt .gitignore .gitattributes GITHUB_UPLOAD.md scripts samples docs/presenton_prompt_and_attachments.md docs/答辩讲稿提纲.md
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
*.pt
```
