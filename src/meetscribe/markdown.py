"""Transcript data structures, chronological merging, coalescing, and Markdown rendering."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any


@dataclass
class TranscriptSegment:
    start_ms: int
    end_ms: int
    speaker_id: str
    speaker_label: str
    text: str
    source: str  # "mic" | "remote"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def format_timestamp(ms: int) -> str:
    total_s = max(0, int(ms // 1000))
    hours, rem = divmod(total_s, 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def build_default_speaker_map(
    segments: list[TranscriptSegment],
    self_name: str = "我",
    speaker_prefix: str = "说话人 ",
) -> dict[str, str]:
    mapping: dict[str, str] = {}
    remote_ids = sorted(
        {seg.speaker_id for seg in segments if seg.speaker_id != "SELF"},
        key=lambda x: (len(x), x),
    )
    if any(seg.speaker_id == "SELF" for seg in segments):
        mapping["SELF"] = self_name
    for idx, spk_id in enumerate(remote_ids, start=1):
        mapping[spk_id] = f"{speaker_prefix}{idx}"
    return mapping


def apply_speaker_map(
    segments: list[TranscriptSegment],
    speaker_map: dict[str, str],
) -> list[TranscriptSegment]:
    return [
        TranscriptSegment(
            start_ms=seg.start_ms,
            end_ms=seg.end_ms,
            speaker_id=seg.speaker_id,
            speaker_label=speaker_map.get(seg.speaker_id, seg.speaker_label),
            text=seg.text,
            source=seg.source,
        )
        for seg in segments
    ]


def merge_and_coalesce(
    segments: list[TranscriptSegment],
    merge_gap_ms: int = 2500,
) -> list[TranscriptSegment]:
    ordered = sorted(
        (seg for seg in segments if seg.text.strip()),
        key=lambda s: (s.start_ms, s.end_ms, s.speaker_id),
    )
    if not ordered:
        return []

    merged: list[TranscriptSegment] = []
    for seg in ordered:
        text = seg.text.strip()
        if (
            merged
            and merged[-1].speaker_id == seg.speaker_id
            and seg.start_ms - merged[-1].end_ms <= merge_gap_ms
        ):
            prev = merged[-1]
            sep = "" if _is_cjk_join(prev.text, text) else " "
            merged[-1] = TranscriptSegment(
                start_ms=prev.start_ms,
                end_ms=max(prev.end_ms, seg.end_ms),
                speaker_id=prev.speaker_id,
                speaker_label=prev.speaker_label,
                text=f"{prev.text}{sep}{text}",
                source=prev.source,
            )
        else:
            merged.append(
                TranscriptSegment(
                    start_ms=seg.start_ms,
                    end_ms=max(seg.start_ms, seg.end_ms),
                    speaker_id=seg.speaker_id,
                    speaker_label=seg.speaker_label,
                    text=text,
                    source=seg.source,
                )
            )
    return merged


def _is_cjk_join(left: str, right: str) -> bool:
    if not left or not right:
        return True
    last_ch = left[-1]
    first_ch = right[0]
    if last_ch in "，。！？；：、）】》”’" or first_ch in "，。！？；：、,.!?;:":
        return True
    return ord(last_ch) > 127 and ord(first_ch) > 127


def compute_speaker_stats(segments: list[TranscriptSegment]) -> list[dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}
    for seg in segments:
        entry = stats.setdefault(
            seg.speaker_id,
            {
                "speaker_id": seg.speaker_id,
                "speaker_label": seg.speaker_label,
                "turns": 0,
                "duration_ms": 0,
                "chars": 0,
            },
        )
        entry["speaker_label"] = seg.speaker_label
        entry["turns"] += 1
        entry["duration_ms"] += max(0, seg.end_ms - seg.start_ms)
        entry["chars"] += len(seg.text)
    return sorted(stats.values(), key=lambda x: x["duration_ms"], reverse=True)


def render_transcript_markdown(
    segments: list[TranscriptSegment],
    meta: dict[str, Any],
    speaker_map: dict[str, str],
) -> str:
    title = meta.get("window_title") or meta.get("meeting_id") or meta.get("started_at") or "会议逐字稿"
    lines: list[str] = [
        f"# 逐字稿：{title}",
        "",
        f"- **开始时间**：{meta.get('started_at', '未知')}",
        f"- **时长**：{meta.get('duration_text', '未知')}",
        f"- **说话人**：{'、'.join(speaker_map.values()) if speaker_map else '无'}",
        "",
        "---",
        "",
    ]
    if not segments:
        lines.append("_未检测到有效语音内容。_")
        lines.append("")
        return "\n".join(lines)

    for seg in segments:
        ts = format_timestamp(seg.start_ms)
        label = speaker_map.get(seg.speaker_id, seg.speaker_label)
        lines.append(f"**[{ts}] {label}**：{seg.text}")
        lines.append("")
    return "\n".join(lines)


def save_transcript_bundle(
    meeting_dir: Path,
    segments: list[TranscriptSegment],
    meta: dict[str, Any],
    speaker_map: dict[str, str],
) -> None:
    meeting_dir.mkdir(parents=True, exist_ok=True)
    (meeting_dir / "speakers.json").write_text(
        json.dumps(speaker_map, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (meeting_dir / "transcript.json").write_text(
        json.dumps(
            {
                "meta": meta,
                "speakers": speaker_map,
                "segments": [seg.to_dict() for seg in segments],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (meeting_dir / "transcript.md").write_text(
        render_transcript_markdown(segments, meta, speaker_map),
        encoding="utf-8",
    )


def load_transcript_bundle(meeting_dir: Path) -> tuple[list[TranscriptSegment], dict[str, Any], dict[str, str]]:
    data = json.loads((meeting_dir / "transcript.json").read_text(encoding="utf-8"))
    meta = dict(data.get("meta") or {})
    speakers_file = meeting_dir / "speakers.json"
    if speakers_file.is_file():
        speaker_map = json.loads(speakers_file.read_text(encoding="utf-8"))
    else:
        speaker_map = dict(data.get("speakers") or {})
    segments = [
        TranscriptSegment(
            start_ms=int(item["start_ms"]),
            end_ms=int(item["end_ms"]),
            speaker_id=str(item["speaker_id"]),
            speaker_label=str(item["speaker_label"]),
            text=str(item["text"]),
            source=str(item.get("source", "remote")),
        )
        for item in (data.get("segments") or [])
    ]
    return segments, meta, speaker_map
