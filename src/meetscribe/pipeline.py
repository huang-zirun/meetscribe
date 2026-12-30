"""End-to-end post-processing pipeline: dual-track ASR -> speaker map -> Markdown minutes."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any

from .config import AppConfig
from .markdown import (
    apply_speaker_map,
    build_default_speaker_map,
    format_timestamp,
    load_transcript_bundle,
    merge_and_coalesce,
    render_transcript_markdown,
    save_transcript_bundle,
)
from .summarize import generate_minutes_markdown, render_offline_draft, render_prompt_bundle
from .transcribe import FunASRBackend, TranscriberBackend, wav_duration_seconds
from .voiceprint import auto_identify_speakers


def _load_or_build_meta(meeting_dir: Path) -> dict[str, Any]:
    meta_file = meeting_dir / "meta.json"
    if meta_file.is_file():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
    else:
        meta = {"started_at": meeting_dir.name}

    remote_s = wav_duration_seconds(meeting_dir / "remote.wav")
    mic_s = wav_duration_seconds(meeting_dir / "mic.wav")
    dur_s = max(float(meta.get("duration_s", 0.0)), remote_s, mic_s)
    meta["duration_s"] = round(dur_s, 1)
    if dur_s > 0:
        meta["duration_text"] = format_timestamp(int(dur_s * 1000))
    else:
        meta.setdefault("duration_text", "未知")
    return meta


def transcribe_meeting(
    meeting_dir: Path,
    cfg: AppConfig,
    backend: TranscriberBackend | None = None,
) -> Path:
    asr_backend = backend or FunASRBackend(cfg.asr)
    meta = _load_or_build_meta(meeting_dir)

    raw_segments = []
    remote_wav = meeting_dir / "remote.wav"
    mic_wav = meeting_dir / "mic.wav"

    if remote_wav.is_file():
        raw_segments.extend(
            asr_backend.transcribe_track(
                wav_path=remote_wav,
                source="remote",
                diarize=True,
                self_name=cfg.general.self_name,
            )
        )
    if mic_wav.is_file():
        raw_segments.extend(
            asr_backend.transcribe_track(
                wav_path=mic_wav,
                source="mic",
                diarize=False,
                self_name=cfg.general.self_name,
            )
        )

    merged = merge_and_coalesce(raw_segments, merge_gap_ms=cfg.asr.merge_gap_ms)
    speakers_file = meeting_dir / "speakers.json"
    if speakers_file.is_file():
        existing_map = json.loads(speakers_file.read_text(encoding="utf-8"))
        default_map = build_default_speaker_map(
            merged,
            self_name=cfg.general.self_name,
            speaker_prefix=cfg.asr.speaker_prefix,
        )
        speaker_map = {**default_map, **existing_map}
    else:
        speaker_map = build_default_speaker_map(
            merged,
            self_name=cfg.general.self_name,
            speaker_prefix=cfg.asr.speaker_prefix,
        )
        try:
            vp_matches, _vp_diag = auto_identify_speakers(meeting_dir, merged, cfg.asr)
            if vp_matches:
                speaker_map.update(vp_matches)
        except Exception as exc:
            print(f"[voiceprint] 自动匹配跳过: {exc}", flush=True)

    labeled = apply_speaker_map(merged, speaker_map)
    save_transcript_bundle(meeting_dir, labeled, meta, speaker_map)
    return meeting_dir / "transcript.md"


def summarize_meeting(meeting_dir: Path, cfg: AppConfig) -> Path:
    segments, meta, speaker_map = load_transcript_bundle(meeting_dir)
    transcript_md = render_transcript_markdown(segments, meta, speaker_map)
    (meeting_dir / "minutes_prompt.md").write_text(
        render_prompt_bundle(transcript_md, meta, max_chars=cfg.llm.max_transcript_chars),
        encoding="utf-8",
    )

    minutes_path = meeting_dir / "minutes.md"
    if cfg.llm.enabled and segments:
        try:
            content = generate_minutes_markdown(cfg.llm, transcript_md, meta)
            minutes_path.write_text(content, encoding="utf-8")
            return minutes_path
        except Exception as exc:
            draft = render_offline_draft(
                segments, meta, speaker_map, reason=f"LLM 调用失败（{exc}）"
            )
            minutes_path.write_text(draft, encoding="utf-8")
            return minutes_path

    reason = "未检测到有效语音内容" if not segments else "未配置 LLM 接口"
    draft = render_offline_draft(segments, meta, speaker_map, reason=reason)
    minutes_path.write_text(draft, encoding="utf-8")
    return minutes_path


def rename_speakers(
    meeting_dir: Path,
    cfg: AppConfig,
    mapping_updates: dict[str, str],
    resummarize: bool = True,
) -> Path:
    segments, meta, speaker_map = load_transcript_bundle(meeting_dir)
    speaker_map.update(mapping_updates)
    labeled = apply_speaker_map(segments, speaker_map)
    save_transcript_bundle(meeting_dir, labeled, meta, speaker_map)
    if resummarize:
        return summarize_meeting(meeting_dir, cfg)
    return meeting_dir / "transcript.md"


def _copy_to_archive(meeting_dir: Path, cfg: AppConfig) -> None:
    archive_raw = cfg.general.archive_dir.strip()
    if not archive_raw:
        return
    archive_root = cfg.resolve_path(Path(archive_raw))
    target_dir = archive_root / meeting_dir.name
    target_dir.mkdir(parents=True, exist_ok=True)
    for name in ("meta.json", "speakers.json", "transcript.md", "minutes.md"):
        src = meeting_dir / name
        if src.is_file():
            shutil.copy2(src, target_dir / name)


def process_meeting(
    meeting_dir: Path,
    cfg: AppConfig,
    backend: TranscriberBackend | None = None,
) -> dict[str, Path]:
    transcript_path = transcribe_meeting(meeting_dir, cfg, backend=backend)
    minutes_path = summarize_meeting(meeting_dir, cfg)
    _copy_to_archive(meeting_dir, cfg)
    return {
        "transcript": transcript_path,
        "minutes": minutes_path,
    }
