"""Offline ASR + CAM++ speaker diarization built on FunASR (lazy import)."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol
import wave

from .config import ASRConfig
from .markdown import TranscriptSegment


class TranscriberBackend(Protocol):
    def transcribe_track(
        self,
        wav_path: Path,
        source: str,
        diarize: bool,
        self_name: str,
    ) -> list[TranscriptSegment]: ...


def wav_duration_seconds(wav_path: Path) -> float:
    if not wav_path.is_file() or wav_path.stat().st_size <= 44:
        return 0.0
    try:
        with wave.open(str(wav_path), "rb") as wf:
            rate = wf.getframerate()
            frames = wf.getnframes()
            return frames / float(rate) if rate > 0 else 0.0
    except wave.Error:
        return 0.0


def _extract_segments_from_funasr(
    result: list[dict],
    source: str,
    diarize: bool,
    self_name: str,
    use_rich_postprocess: bool = False,
) -> list[TranscriptSegment]:
    if not result:
        return []

    rich_postprocess = None
    if use_rich_postprocess:
        try:
            from funasr.utils.postprocess_utils import rich_transcription_postprocess

            rich_postprocess = rich_transcription_postprocess
        except Exception:
            rich_postprocess = None

    item = result[0]
    sentence_info = item.get("sentence_info") or []
    segments: list[TranscriptSegment] = []

    if sentence_info:
        for sent in sentence_info:
            raw_text = str(sent.get("text") or sent.get("sentence") or "").strip()
            if rich_postprocess is not None and raw_text:
                raw_text = str(rich_postprocess(raw_text)).strip()
            if not raw_text:
                continue
            start_ms = int(sent.get("start", 0))
            end_ms = int(sent.get("end", start_ms))
            if not diarize:
                spk_id = "SELF"
                spk_label = self_name
            else:
                raw_spk = sent.get("spk", 0)
                spk_id = f"SPEAKER_{raw_spk}"
                spk_label = spk_id
            segments.append(
                TranscriptSegment(
                    start_ms=start_ms,
                    end_ms=end_ms,
                    speaker_id=spk_id,
                    speaker_label=spk_label,
                    text=raw_text,
                    source=source,
                )
            )
        return segments

    # Fallback when sentence_info is absent (short clips)
    raw_text = str(item.get("text") or "").strip()
    if rich_postprocess is not None and raw_text:
        raw_text = str(rich_postprocess(raw_text)).strip()
    if raw_text:
        spk_id = "SELF" if not diarize else "SPEAKER_0"
        spk_label = self_name if not diarize else spk_id
        segments.append(
            TranscriptSegment(
                start_ms=0,
                end_ms=0,
                speaker_id=spk_id,
                speaker_label=spk_label,
                text=raw_text,
                source=source,
            )
        )
    return segments


class FunASRBackend:
    """Lazy-loading FunASR pipeline supporting Paraformer-zh and SenseVoiceSmall + CAM++."""

    def __init__(self, cfg: ASRConfig) -> None:
        self.cfg = cfg
        self._models: dict[bool, object] = {}

    def _get_model(self, diarize: bool) -> object:
        if diarize in self._models:
            return self._models[diarize]

        try:
            from funasr import AutoModel
        except ImportError as exc:
            raise RuntimeError(
                "未安装 FunASR 离线语音识别依赖。请先运行 `uv sync --extra asr`。"
            ) from exc

        engine = self.cfg.engine.lower()
        kwargs: dict = {
            "vad_model": "fsmn-vad",
            "vad_kwargs": {"max_single_segment_time": 30000},
            "device": self.cfg.device,
            "disable_update": True,
        }
        if engine == "sensevoice":
            kwargs["model"] = "iic/SenseVoiceSmall"
        else:
            kwargs["model"] = "paraformer-zh"
            kwargs["punc_model"] = "ct-punc"

        if diarize:
            kwargs["spk_model"] = "cam++"

        model = AutoModel(**kwargs)
        self._models[diarize] = model
        return model

    def transcribe_track(
        self,
        wav_path: Path,
        source: str,
        diarize: bool,
        self_name: str,
    ) -> list[TranscriptSegment]:
        dur = wav_duration_seconds(wav_path)
        if dur < self.cfg.min_audio_seconds:
            return []

        model = self._get_model(diarize=diarize)
        engine = self.cfg.engine.lower()
        gen_kwargs: dict = {
            "input": str(wav_path),
            "batch_size_s": 300,
        }
        if engine == "sensevoice":
            gen_kwargs["language"] = "auto"
            gen_kwargs["use_itn"] = True
            gen_kwargs["merge_vad"] = True
            gen_kwargs["merge_length_s"] = 15
        elif self.cfg.hotwords.strip():
            gen_kwargs["hotword"] = self.cfg.hotwords.strip()

        result = model.generate(**gen_kwargs)  # type: ignore[attr-defined]
        return _extract_segments_from_funasr(
            result=result,
            source=source,
            diarize=diarize,
            self_name=self_name,
            use_rich_postprocess=(engine == "sensevoice"),
        )
