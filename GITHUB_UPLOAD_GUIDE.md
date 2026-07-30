# GitHub 上传指南 / GitHub Upload Guide

## 1. 仓库信息建议
- **Repository name**: `eeg-fnirs-robust-fusion` （或你喜欢的名字）
- **Visibility**: Public（投稿时通常要求公开代码）
- **License**: 已包含 `LICENSE`（MIT），可在 GitHub 创建仓库时直接选择 MIT

## 2. 创建并上传（推荐命令行方式）

```bash
# 1) 在 GitHub 网页新建空仓库（不要初始化 README、.gitignore 或 license）
#    例如 https://github.com/pangjieyao001-boop/EEG-Fnirs-Robust-fusion

# 2) 进入本地项目目录
cd /Users/pangjieyao/Desktop/Phd\ Research\ 3/research-project

# 3) 初始化 git
git init
git branch -M main

# 4) 添加远程仓库（替换 pangjieyao001-boop）
git remote add origin https://github.com/pangjieyao001-boop/EEG-Fnirs-Robust-fusion.git

# 5) 提交代码
# .gitignore 已经排掉了 data/、experiments/、venv、LaTeX 辅助文件等
git add .
git commit -m "Initial commit: REFED robust EEG-fNIRS fusion code and paper"

# 6) 推送
git push -u origin main
```

## 3. GitHub 仓库 URL 已更新
所有 Markdown / LaTeX 文件中的仓库 URL 占位符已统一替换为：

```
https://github.com/pangjieyao001-boop/EEG-Fnirs-Robust-fusion
```

涉及文件：
- `README.md`
- `paper/main.tex`
- `paper/sections/method.tex`
- `GITHUB_UPLOAD_GUIDE.md`

论文已重新编译：`bash scripts/compile_paper.sh`，PDF 无未定义引用。

## 4. 已准备好的上传包
- 路径：`/Users/pangjieyao/Desktop/Phd Research 3/eeg-fnirs-robust-fusion-for-github.zip`
- 大小：约 9 MB
- 已排除：
  - `data/`（原始与处理后数据，体积大且涉及数据集版权）
  - `experiments/`（训练结果、模型权重）
  - `src/models/experiments/`
  - `.venv*`、`.env`
  - `ARIS-Wiki/`（内部工作笔记）
  - `__pycache__/`、`.pyc`
  - LaTeX 辅助文件（`.aux`, `.log`, `.out` 等）

如果你更喜欢用网页拖拽上传，可直接解压该 zip 后把 `research-project` 内容上传到仓库。

## 5. 上传后检查清单
- [ ] GitHub 仓库已公开
- [ ] README 顶部的 badge / URL 已是真实地址
- [x] 论文与 README 中的 GitHub URL 已替换为 `pangjieyao001-boop/EEG-Fnirs-Robust-fusion`（与已创建的仓库一致）
- [ ] `paper/main.pdf` 已重新编译且无未定义引用
- [ ] `.gitignore` 中已排除 `data/`、`experiments/`、虚拟环境
- [ ] Release / Zenodo DOI（可选，部分期刊要求）：可在 GitHub 发布 release 后挂接 Zenodo

## 6. 数据可用性说明
原始 REFED 数据来自 Ning 等人 2025 的公开数据集。本仓库只提供预处理脚本（`src/data/preprocess_refed.py`、`scripts/download_refed.py`），不直接托管数据。论文中可写：

> "The raw REFED dataset is publicly available at [OpenReview / dataset URL]. Preprocessing scripts and model code are available at https://github.com/pangjieyao001-boop/EEG-Fnirs-Robust-fusion."

---

Good luck with the submission!
