# AI Colab Server

用于在 Google Colab 中快速启动各类模型服务的模块化仓库，目前包含 `llama.cpp` 大语言模型（支持多模态 `mmproj`）API 服务。

## 目录结构

```text
.
├── llamacpp-colab-api.ipynb   # Colab 轻量入口笔记本
├── llm/                       # 语言模型服务端模块
│   ├── configs/
│   │   ├── models.json        # 模型清单与参数配置
│   │   └── runtime.json       # llama.cpp 下载地址与存储/端口配置
│   ├── src/
│   │   ├── runtime.py         # 运行时下载、解压及动态路径探测
│   │   ├── downloader.py      # 模型/分片/mmproj 下载与 Google Drive 缓存
│   │   ├── server.py          # llama-server 命令拼装与健康检查
│   │   ├── tunnel.py          # Cloudflare Tunnel 管理
│   │   ├── secrets_helper.py  # Colab Secrets 读取封装
│   │   └── ui.py              # ipywidgets 动态控制台
│   └── requirements.txt
└── README.md
```

## 快速开始

1. 将本仓库推送到你的 GitHub 仓库。
2. 在 Colab 中打开 `llamacpp-colab-api.ipynb`，将第一个单元格的 `REPO_URL` 改为你的 GitHub 仓库地址。
3. （推荐）在 Colab 左侧 **🔑 Secrets** 中添加：
   - `CF_TUNNEL_TOKEN`：Cloudflare Tunnel Token（不配置则自动使用 `trycloudflare.com` 临时域名）
   - `CF_CUSTOM_DOMAIN`：你的专属域名，如 `https://api.example.com`（可选）
   - `HF_TOKEN`：HuggingFace Token（下载受限模型时可选）
4. 依次运行单元格，在动态菜单中选择模型并点击 **下载并启动服务**。

## 命令行模式（Kaggle / 通用 Linux GPU）

在 Kaggle Notebook 或任意 Linux GPU 服务器上，可直接克隆仓库后通过 `llm/run.py` 启动（自动适配非 Colab 目录为 `./models` 与 `./runtime`）：

```bash
git clone https://github.com/eleven-monkey/colab-ai-server.git
cd colab-ai-server

# 1. 查看所有预设模型及编号
python llm/run.py --list

# 2. 按名称或编号启动（支持 Tailscale / Cloudflare / none）
TS_AUTHKEY="tskey-auth-..." python llm/run.py -m Qwen4-35B-A3B-UD-IQ3_XXS --tunnel tailscale --ts-hostname kaggle-llm

# 2b. 按需覆盖思考预算 / 思考模式 / 防循环惩罚（如预算 2048 token 或直接关闭思考）
python llm/run.py -m Qwen4-35B-A3B-UD-IQ3_XXS --reasoning-budget 2048 --presence-penalty 0.8
python llm/run.py -m Qwen4-35B-A3B-UD-IQ3_XXS-NoThink

# 3. 或者使用自定义模型地址（支持多个 --model-url 传分片）
python llm/run.py --model-url https://huggingface.co/.../model.gguf -c 32768 --tunnel cloudflare
```

## 如何添加新模型

只需编辑 `llm/configs/models.json`，在 `"models"` 下新增一项即可，无需修改 Python 代码或 `.ipynb`：

```json
"My-New-Model": {
  "description": "模型说明",
  "model_url": "https://huggingface.co/.../model.gguf",
  "mmproj_url": "",
  "ctx_size": 32768
}
```

> 支持分片 GGUF：将 `"model_url"` 写成 URL 字符串数组即可。

## 如何升级 llama.cpp 版本

只需修改 `llm/configs/runtime.json` 中的 `llama_url` 和 `cudart_url`。`runtime.py` 会自动重新下载并递归探测 `llama-server` 与 `.so` 动态库目录，不依赖压缩包解压后的文件夹命名。
