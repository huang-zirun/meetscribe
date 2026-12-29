# meetscribe — macOS 自动录屏录音、说话人分离与会议纪要工具

专为 **Apple Silicon macOS（15+）** 设计的全本地、零订阅费会议记录流水线。针对 **腾讯会议（`com.tencent.meeting`）** 自动检测入会与散会，利用苹果原生 **ScreenCaptureKit** 同时抓取屏幕录像与双轨音频（系统音 + 麦克风），会后默认采用高精度两阶段本地流水线（**FunASR `FSMN-VAD + CAM++`** 分人切段 → **`Qwen3-ASR-1.7B` MLX** 逐段精转），并支持随时切换 `Paraformer-zh` / `SenseVoiceSmall`，最后生成结构化的 Markdown 会议纪要。

## 为什么采用双轨 + 声纹分离

- **零虚拟声卡、零会议机器人**：无需安装 BlackHole，也不受腾讯会议“主持人禁止本地录制”的限制，无侵入本地录制。
- **天然区分“我”和“其他人”**：
  - `mic.wav`（麦克风独立音轨）→ 直接标记为“我”（可在配置中改为自定义称呼），即使多人抢话也不会混淆。
  - `remote.wav`（腾讯会议系统音轨）→ 经过 `FSMN-VAD` + `CAM++` 声纹聚类，自动区分 `说话人 1`、`说话人 2`…
- **同时保留录像与纪要**：`meeting.mp4` 采用硬件加速 H.264（默认 10 fps，共享 PPT/公式清晰且体积小），并附带系统音轨方便 QuickTime 回放。
- **不绑定付费 API**：转写与说话人分离 100% 离线免费；纪要生成默认自动复用本机已登录的 **`agy` CLI**（`gemini-helium-medium`，免额外 API Key），同时也支持本地 **Ollama** 或任意 **OpenAI 兼容接口**；若均不可用也会自动生成说话时长统计、`minutes.md` 初稿与 `minutes_prompt.md`。

## 目录结构

```text
meetscribe/
├── macos/MeetScribeRecorder/   # 原生 Swift ScreenCaptureKit 录屏/双轨录音器
├── src/meetscribe/             # Python CLI：监听、录制调度、FunASR 转写分离、纪要生成
├── scripts/                    # 编译 .app Bundle 与安装 launchd 自启脚本
├── tests/                      # 单元测试与模拟转写端到端测试
├── config.example.toml         # 配置模板（复制为 config.toml）
└── .env.example                # 可选 LLM 环境变量模板（切勿提交密钥）
```

## 快速开始

### 1. 编译原生录屏组件（`MeetScribe.app`）

需要 macOS 15+ 与 Xcode Command Line Tools（`xcode-select --install`）。

```bash
cd ~/Projects/meetscribe
make build
```

编译产物位于 `build/MeetScribe.app`（已包含 `Info.plist` 权限说明并完成 ad-hoc 签名）。

### 2. 授予系统权限（只需一次）

运行权限检查与窗口探测：

```bash
make probe
```

请在 **系统设置 → 隐私与安全性** 中为 `MeetScribe.app`（以及运行它的终端）开启：
- **屏幕与系统音频录制**
- **麦克风**

### 3. 安装 Python 环境与离线语音模型

```bash
# 仅安装基础 CLI（探测 / 录屏 / 监听 / 测试）
uv sync

# 安装本地 FunASR 离线转写与 CAM++ 说话人分离依赖
uv sync --extra asr
```

首次运行 `transcribe` / `process` 时会自动下载 FunASR 权重（`FSMN-VAD` + `CAM++` + `Paraformer-zh`）到本地缓存。在国内网络环境下，建议通过 **ModelScope（魔搭）** 高速下载 `Qwen/Qwen3-ASR-1.7B` 并用自带脚本一键转换为 MLX 单文件格式（完全免访问 Hugging Face）：

```bash
uv run --no-sync python -c "from modelscope import snapshot_download; print(snapshot_download('Qwen/Qwen3-ASR-1.7B'))"
uv run --no-sync python scripts/convert_qwen3_ms_to_mlx.py \
  ~/.cache/modelscope/models/Qwen--Qwen3-ASR-1.7B/snapshots/master \
  ~/.cache/meetscribe/models/Qwen3-ASR-1.7B-mlx
```

如想追求极速轻量，可在 `config.toml` 中将 `engine` 改为 `"paraformer"` 或 `"sensevoice"`。

### 4. 配置

```bash
cp config.example.toml config.toml
cp .env.example .env   # 可选：填写 Ollama 或兼容 OpenAI 格式的 LLM 接口
```

## 常用命令

```bash
# 探测当前腾讯会议窗口与显示设备
uv run meetscribe probe

# 手动录屏 + 双轨录音（按 Ctrl+C 优雅结束并保存 MP4/WAV）
uv run meetscribe record --duration 0

# 自动监听腾讯会议窗口：检测到入会自动录屏，散会后自动转写并生成纪要
uv run meetscribe watch

# 对已录制的会议目录离线转写 + 说话人分离 + 生成 Markdown 纪要
uv run meetscribe process recordings/2026-12-28_21-00-00

# 仅重命名说话人并秒级重新生成 transcript.md 与 minutes.md
uv run meetscribe rename-speakers recordings/2026-12-28_21-00-00 \
  --map SPEAKER_1=导师 --map SPEAKER_2=师兄

# 注册 macOS 开机自启后台监听（可选）
make install-launchagent
```

## 每次会议的输出产物

```text
recordings/2026-12-28_21-00-00/
├── meeting.mp4          # 屏幕录像（含系统音 AAC）
├── remote.wav           # 腾讯会议远端音轨（16kHz 单声道 PCM）
├── mic.wav              # 本机麦克风音轨（16kHz 单声道 PCM）
├── meta.json            # 会议元数据（时间、窗口标题、时长、录制模式）
├── speakers.json        # 说话人编号与姓名映射表（可手动编辑）
├── transcript.json      # 带毫秒时间戳与说话人标签的结构化逐字稿
├── transcript.md        # 按时间顺序合并的可读对话逐字稿
├── minutes.md           # 结构化 Markdown 会议纪要
└── minutes_prompt.md    # （未配 LLM 或需二次精修时生成）可直接投喂给大模型的提示词包
```

## 已知边界与排查

- **窗口探测误触发/漏触发**：打开腾讯会议只看日程时不会强行开录，默认采用“进程运行 + 窗口尺寸与非登录/设置页 + 连续 5 秒防抖”判断，散会需连续 15 秒无活跃会议窗口才停录；可在 `config.toml` 的 `[detector]` 调整阈值，或用 `uv run meetscribe probe` 核对当前窗口标题。
- **macOS 最小化窗口**：检测逻辑使用 `excludeDesktopElements`（不限制仅屏幕上可见窗口），因此把会议窗口最小化或切到全屏 PPT 时不会误判散会。
- **未安装 `ffmpeg` 也可用**：录屏与 16 kHz 单声道 `.wav` 全部由 Swift 原生输出，零 `ffmpeg` 依赖。
- **隐私安全**：`recordings/`、`.env`、`config.toml`、`build/` 均已在 `.gitignore` 中忽略，请勿将真实会议音视频或 API Key 提交到 Git。

## 测试

```bash
make test
```

## 开源协议

[MIT License](./LICENSE)
