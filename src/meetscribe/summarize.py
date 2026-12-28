"""Structured Markdown meeting minutes generator (OpenAI-compatible LLM or zero-key draft)."""

from __future__ import annotations

import json
from typing import Any
import urllib.error
import urllib.request

from .config import LLMConfig
from .markdown import TranscriptSegment, compute_speaker_stats, format_timestamp

SYSTEM_PROMPT = """你是一名专业、严谨的中文会议纪要助手。请严格依据用户提供的逐字稿（包含时间戳与说话人），生成风格清晰、高度可读、忠于原文的 Markdown 会议纪要（结构参考高效能会议笔记标准）。

写作要求：
1. **忠于原文、绝不编造**：所有观点、数字、决议、负责人和时间节点必须源自逐字稿；原文未明确时标注“（待确认）”。
2. **去口水词、修正明显的语音同音错字**：过滤寒暄、语气词和重复表达；对结合上下文能确定的专业/学术名词同音误识别做谨慎修正（不确定的保留原样并加注）。
3. **短标题先行**：正文每条尽量采用“**短标题**：一句完整清晰的书面陈述”，方便快速扫读。

请严格按以下四部分输出（不要输出多余开场白）：

# <根据内容拟定的简洁会议主题>

**会议主题**：<一句话主题>
**发言人**：<按出现顺序列出说话人，顿号分隔>
**会议摘要**：<用 1～2 句完整的话概括本次会议围绕什么展开、明确了什么方向及后续安排>

---

## 一、<核心议题一>
### 1. <子议题标题>
- **<短标题>**：<完整清晰的陈述，含关键数据或依据>
- **<短标题>**：<完整清晰的陈述>

## 二、<核心议题二>
（按实际讨论议题数量顺延“二、三、……”）

## <下一顺位中文数字>、待办事项
- [ ] **<动词+对象短标题>**：<具体任务、标准及时间节点> — <负责人，未明确写“待确认”>

---

## 分时段过程复盘
按会议实际推进顺序，每约 3～5 分钟合并为一段（使用该段起始时间戳 `[MM:SS]` 或 `[HH:MM:SS]`）：

- **`[00:00]`**：交代本段由谁发起或共享什么内容、提出了什么核心问题或分歧、为什么做出相应判断/取舍、最终对齐了什么结论。
- **`[04:30]`**：……"""


def build_user_prompt(transcript_md: str, meta: dict[str, Any], max_chars: int = 60000) -> str:
    body = transcript_md.strip()
    truncated_note = ""
    if len(body) > max_chars:
        body = body[:max_chars]
        truncated_note = f"\n\n（注意：逐字稿过长，仅截取前 {max_chars} 字符用于总结。）"

    title = meta.get("window_title") or meta.get("meeting_id") or meta.get("started_at") or "未命名会议"
    return (
        f"会议标题：{title}\n"
        f"开始时间：{meta.get('started_at', '未知')}\n"
        f"时长：{meta.get('duration_text', '未知')}\n"
        f"请根据以下逐字稿整理会议纪要：\n\n"
        f"{body}{truncated_note}"
    )


def render_prompt_bundle(transcript_md: str, meta: dict[str, Any], max_chars: int = 60000) -> str:
    user_prompt = build_user_prompt(transcript_md, meta, max_chars=max_chars)
    return f"# 可直接投喂给大模型的会议纪要提示词\n\n## System Prompt\n\n{SYSTEM_PROMPT}\n\n## User Prompt\n\n{user_prompt}\n"


def render_offline_draft(
    segments: list[TranscriptSegment],
    meta: dict[str, Any],
    speaker_map: dict[str, str],
    reason: str = "未配置 LLM 接口",
) -> str:
    title = meta.get("window_title") or meta.get("meeting_id") or meta.get("started_at") or "未命名会议"
    stats = compute_speaker_stats(segments)

    lines: list[str] = [
        f"# 会议纪要（初稿）：{title}",
        "",
        f"> 说明：{reason}。已自动生成基础统计与逐字稿预览；如需完整 AI 总结，可配置本地 Ollama 或 OpenAI 兼容接口后重跑 `meetscribe summarize <目录>`，或直接将同目录的 `minutes_prompt.md` 交给大模型。",
        "",
        "## 基本信息",
        f"- **开始时间**：{meta.get('started_at', '未知')}",
        f"- **会议时长**：{meta.get('duration_text', '未知')}",
        f"- **说话人**：{'、'.join(speaker_map.values()) if speaker_map else '无'}",
        "- **本地文件**：`meeting.mp4`、`remote.wav`、`mic.wav`、`transcript.md`、`speakers.json`",
        "",
        "## 发言统计",
    ]
    if stats:
        lines.extend(
            [
                "| 说话人 | 发言段数 | 累计时长 | 字符数 |",
                "| :--- | :---: | :---: | :---: |",
            ]
        )
        for row in stats:
            lines.append(
                f"| {row['speaker_label']} | {row['turns']} | {format_timestamp(row['duration_ms'])} | {row['chars']} |"
            )
    else:
        lines.append("_暂无有效发言记录。_")

    lines.extend(["", "## 议题与核心讨论（待总结）", ""])
    if segments:
        preview = segments[:8]
        for seg in preview:
            lines.append(
                f"- **[{format_timestamp(seg.start_ms)}] {speaker_map.get(seg.speaker_id, seg.speaker_label)}**：{seg.text}"
            )
        if len(segments) > len(preview):
            lines.append(f"- ……（其余 {len(segments) - len(preview)} 段详见 `transcript.md`）")
    else:
        lines.append("_无逐字稿内容。_")

    lines.extend(
        [
            "",
            "## 关键结论与决议",
            "- 待补充",
            "",
            "## 待办事项（Action Items）",
            "- [ ] 待补充",
            "",
        ]
    )
    return "\n".join(lines)


def call_openai_compatible(cfg: LLMConfig, transcript_md: str, meta: dict[str, Any]) -> str:
    endpoint = cfg.base_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint = f"{endpoint}/chat/completions"

    payload = {
        "model": cfg.model,
        "temperature": cfg.temperature,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": build_user_prompt(transcript_md, meta, max_chars=cfg.max_transcript_chars),
            },
        ],
    }
    headers = {"Content-Type": "application/json"}
    if cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=cfg.timeout_s) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")[:400]
        raise RuntimeError(f"LLM 请求失败 HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"LLM 网络请求失败: {exc.reason}") from exc

    parsed = json.loads(raw)
    choices = parsed.get("choices") or []
    if not choices:
        raise RuntimeError("LLM 响应缺少 choices 字段")
    content = str(choices[0].get("message", {}).get("content") or "").strip()
    if not content:
        raise RuntimeError("LLM 返回内容为空")
    return content + "\n"
