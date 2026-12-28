"""Structured Markdown meeting minutes generator (OpenAI-compatible LLM or zero-key draft)."""

from __future__ import annotations

import json
from typing import Any
import urllib.error
import urllib.request

from .config import LLMConfig
from .markdown import TranscriptSegment, compute_speaker_stats, format_timestamp

SYSTEM_PROMPT = """你是一名专业、严谨的中文会议纪要助手。请严格依据用户提供的逐字稿（包含时间戳与说话人），生成结构清晰、信息准确、绝不编造的 Markdown 会议纪要。

输出结构如下：
# 会议纪要：<会议标题>

## 基本信息
- 开始时间：...
- 会议时长：...
- 说话人：...

## 一句话总结
用 1～2 句话概括本次会议的核心目的和最终结论。

## 议题与核心讨论
按讨论推进顺序分小节（附起始时间 `[HH:MM:SS]`），写清关键观点、数据、方案分歧与对应说话人。

## 关键结论与决议
用无序列表写出已经拍板或达成一致的事项。

## 待办事项（Action Items）
用 Markdown 勾选列表：`- [ ] 具体任务 — 负责人（截止时间/备注）`；未明确负责人或时间时标“待确认”。

## 遗留问题与后续关注
列出未解决的问题、风险点或下次会议需要跟进的内容。"""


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
