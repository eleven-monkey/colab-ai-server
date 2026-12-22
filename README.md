# AI Colab Server

用于在 Google Colab 中快速启动各类模型服务的模块化仓库，目前包含 `llama.cpp` 大语言模型（支持多模态 `mmproj`）API 服务。

## 目录结构

```text
.
├── llamacpp-colab-api.ipynb   # Colab 轻量入口笔记本
├── llm/                       # 语言模型服务端模块
│   ├── configs/
│   │   ├── models.json        # 模型清单与参数配置（支持 extends 继承与 args 字典）
│   │   └── runtime.json       # llama.cpp 下载地址与存储/端口配置
│   ├── src/
│   │   ├── models.py          # 参数声明注册表 (PARAM_SPECS)、配置继承合并与 UI 参数判定
│   │   ├── runtime.py         # 运行时下载、解压及动态路径探测
│   │   ├── downloader.py      # 模型/分片/mmproj 下载与 Google Drive 缓存
│   │   ├── server.py          # llama-server 命令拼装与健康检查
│   │   ├── tunnel.py          # Tailscale / Cloudflare Tunnel 管理
│   │   ├── secrets_helper.py  # Colab Secrets 读取封装
│   │   └── ui.py              # ipywidgets 动态控制台（按模型自动展示相关参数）
│   └── requirements.txt
└── README.md
```

## 快速开始

1. 将本仓库推送到你的 GitHub 仓库。
2. 在 Colab 中打开 `llamacpp-colab-api.ipynb`，将第一个单元格的 `REPO_URL` 改为你的 GitHub 仓库地址。
3. （推荐）在 Colab 左侧 **🔑 Secrets** 中添加：
   - `TS_AUTHKEY`：Tailscale Auth Key（直连组网，无 8 分钟超时）
   - `CF_TUNNEL_TOKEN`：Cloudflare Tunnel Token（不配置则自动使用 `trycloudflare.com` 临时域名）
   - `CF_CUSTOM_DOMAIN`：你的专属域名，如 `https://api.example.com`（可选）
   - `HF_TOKEN`：HuggingFace Token（下载受限模型时可选）
4. 依次运行单元格，在动态菜单中选择模型并启动服务。

## 命令行模式（Kaggle / 通用 Linux GPU）

在 Kaggle Notebook 或任意 Linux GPU 服务器上，可直接克隆仓库后通过 `llm/run.py` 启动（自动适配非 Colab 目录为 `./models` 与 `./runtime`）：

```bash
git clone https://github.com/eleven-monkey/colab-ai-server.git
cd colab-ai-server

# 1. 查看所有预设模型及编号
python llm/run.py --list

# 2. 按名称或编号启动（支持 Tailscale / Cloudflare / none）
TS_AUTHKEY="tskey-auth-..." python llm/run.py -m Qwen4-35B-A3B-UD-IQ3_XXS --tunnel tailscale --ts-hostname kaggle-llm

# 2b. 按需覆盖思考预算 / 思考模式 / 防循环惩罚（同一模型不再重复列出 NoThink 预设）
python llm/run.py -m Qwen4-35B-A3B-UD-IQ3_XXS --reasoning-budget 2048 --presence-penalty 0.8
python llm/run.py -m Qwen4-35B-A3B-UD-IQ3_XXS --reasoning off --temp 0.7 --top-p 0.8 --presence-penalty 1.5

# 2c. 通用覆盖任意 models.json 字段或附加原始 llama-server 参数
python llm/run.py -m Qwen4-35B-A3B-UD-IQ3_XXS --set temp=0.8 --extra-arg --verbose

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
  "ctx_size": 32768,
  "ui_params": ["reasoning_effort", "reasoning_budget"],
  "args": {
    "-t": 4,
    "--load-mode": "mmap",
    "--custom-flag": true
  },
  "extra_args": ["--jinja", "--timeout", "3600"]
}
```

- **继承已有预设**：使用 `"extends": "<基础模型名>"`，仅覆盖差异字段即可；在 `"args"` 中将某个 flag 设为 `null` 或 `false` 即可取消继承来的参数。
- **动态 UI 控件**：可选配置 `"ui_params"` 指定下拉菜单下展示哪些可调参数（不填则根据模型配置自动推断）。
- **分片 GGUF**：将 `"model_url"` 写成 URL 字符串数组即可。
- **新增通用参数**：若希望某个新的 `llama-server` 参数同时出现在 `server.py`、`run.py`（CLI）与 `ui.py` 中，只需在 `llm/src/models.py` 的 `PARAM_SPECS` 中追加一条声明即可。

## 如何升级 llama.cpp 版本

只需修改 `llm/configs/runtime.json` 中的 `llama_url` 和 `cudart_url`。`runtime.py` 会自动重新下载并递归探测 `llama-server` 与 `.so` 动态库目录，不依赖压缩包解压后的文件夹命名。
