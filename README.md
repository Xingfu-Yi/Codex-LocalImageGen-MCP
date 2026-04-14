# Local ImageGen MCP Server

一个基于 Python 的通用图像生成 MCP server，提供：

- 文生图
- 基于参考图的图像编辑
- 按当前机器剩余显存自动选卡
- 根据显存余量自动决定是否启用 CPU offload
- 在推理前把用户需求整理为英文 prompt

默认模型参考 `examples/inference.py`，使用 `black-forest-labs/FLUX.2-klein-9b-kv`。

## 环境要求

- Anaconda `base` 环境
- Python 3.11+
- 可用 CUDA GPU

本仓库直接复用 `base` 环境，不额外创建虚拟环境。

## 安装

先激活 `base` 环境：

```bash
conda activate base
```

然后在仓库根目录安装为可编辑包：

```bash
python -m pip install -e .
```

## 构建

```bash
conda activate base
python -m build
```

## 启动 server

```bash
conda activate base
python -m local_imagegen_mcp
```

server 使用 `stdio` transport，适合给 Codex 或其他 MCP 客户端直接拉起。

## MCP tools

- `generate_image`: 根据文本请求生成图片
- `edit_image`: 基于输入图片做编辑

两者都会返回：

- 一段文本摘要，包含最终英文 prompt、输出路径、seed、设备信息
- 一张图片结果

## 运行行为

首次收到生图请求时才会懒加载模型。每次请求前都会：

1. 检查每张 GPU 的剩余显存
2. 选择空闲显存最多的一张卡
3. 根据阈值决定直接上 GPU 还是启用 offload
4. 将用户需求整理成更适合图像模型的英文 prompt

## 环境变量

可通过环境变量调整运行行为：

- `LOCAL_IMAGEGEN_MODEL`: 模型名，默认 `black-forest-labs/FLUX.2-klein-9b-kv`
- `LOCAL_IMAGEGEN_OUTPUT_DIR`: 输出目录，默认 `<repo>/outputs`
- `LOCAL_IMAGEGEN_OFFLOAD_THRESHOLD_GB`: 当选中 GPU 剩余显存低于该值时启用 `enable_model_cpu_offload`，默认 `20`
- `LOCAL_IMAGEGEN_SEQUENTIAL_OFFLOAD_THRESHOLD_GB`: 当选中 GPU 剩余显存低于该值时启用 `enable_sequential_cpu_offload`，默认 `12`
- `LOCAL_IMAGEGEN_FORCE_DEVICE`: 可选，强制使用 `cuda:0`、`cuda:1` 或 `cpu`
- `LOCAL_IMAGEGEN_FORCE_OFFLOAD`: 可选，强制开启 offload，支持 `model` 或 `sequential`

## 配置 Codex MCP

可以用 CLI 添加，也可以直接编辑 `~/.codex/config.toml` 或项目内 `.codex/config.toml`。

### 方式一：CLI

```bash
codex mcp add local_imagegen \
  --cwd /absolute/path/to/LocalImageGen \
  --env LOCAL_IMAGEGEN_MODEL=black-forest-labs/FLUX.2-klein-9b-kv \
  --env LOCAL_IMAGEGEN_OUTPUT_DIR=/absolute/path/to/LocalImageGen/outputs \
  --env LOCAL_IMAGEGEN_OFFLOAD_THRESHOLD_GB=20 \
  --env LOCAL_IMAGEGEN_SEQUENTIAL_OFFLOAD_THRESHOLD_GB=12 \
  -- conda run --no-capture-output -n base python -m local_imagegen_mcp
```

### 方式二：`config.toml`

```toml
[mcp_servers.local_imagegen]
command = "conda"
args = ["run", "--no-capture-output", "-n", "base", "python", "-m", "local_imagegen_mcp"]
cwd = "/absolute/path/to/LocalImageGen"
startup_timeout_sec = 120
tool_timeout_sec = 1800

[mcp_servers.local_imagegen.env]
LOCAL_IMAGEGEN_MODEL = "black-forest-labs/FLUX.2-klein-9b-kv"
LOCAL_IMAGEGEN_OUTPUT_DIR = "/absolute/path/to/LocalImageGen/outputs"
LOCAL_IMAGEGEN_OFFLOAD_THRESHOLD_GB = "20"
LOCAL_IMAGEGEN_SEQUENTIAL_OFFLOAD_THRESHOLD_GB = "12"
```

配置完成后，可以在 Codex CLI 或 IDE 扩展中通过 `/mcp` 查看 server 和 tools。

## 开发检查

安装后可以做本地验证：

```bash
conda activate base
python -m unittest discover -s tests
python tests/verify_mcp_discovery.py
python -m build
```

## 备注

- 首次加载模型可能较慢，并可能触发模型下载
- 中文请求可以直接传入，server 会整理成英文风格的图像 prompt 再做推理
- 图片输出默认保存为 PNG
