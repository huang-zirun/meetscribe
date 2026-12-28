"""Offline ASR + CAM++ speaker diarization (Qwen3-ASR-1.7B MLX hybrid + FunASR)."""

from __future__ import annotations

from pathlib import Path
import tempfile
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


def slice_wav_segment(
    src_wav: Path,
    dst_wav: Path,
    start_ms: int,
    end_ms: int,
    pad_ms: int = 150,
) -> float:
    """Slices a PCM WAV file between [start_ms, end_ms] with padding, zero external deps."""
    with wave.open(str(src_wav), "rb") as src:
        params = src.getparams()
        rate = params.framerate
        total_frames = params.nframes
        if rate <= 0 or total_frames <= 0:
            return 0.0
        start_f = max(0, int((start_ms - pad_ms) * rate / 1000.0))
        end_f = min(total_frames, int((end_ms + pad_ms) * rate / 1000.0))
        if end_f <= start_f:
            return 0.0
        src.setpos(start_f)
        frames = src.readframes(end_f - start_f)

    with wave.open(str(dst_wav), "wb") as dst:
        dst.setparams(params)
        dst.writeframes(frames)
    return (end_f - start_f) / float(rate)


def build_qwen3_context(hotwords: str) -> str | None:
    cleaned = hotwords.strip()
    if not cleaned:
        return None
    return f"Vocabulary and key terms: {cleaned}."


def group_speaker_turns(
    segments: list[TranscriptSegment],
    merge_gap_ms: int = 2500,
    max_chunk_ms: int = 25000,
) -> list[TranscriptSegment]:
    """Merges adjacent same-speaker turns without exceeding max_chunk_ms for Qwen3-ASR."""
    ordered = sorted(
        (seg for seg in segments if seg.end_ms > seg.start_ms),
        key=lambda s: (s.start_ms, s.end_ms, s.speaker_id),
    )
    if not ordered:
        return []

    grouped: list[TranscriptSegment] = []
    for seg in ordered:
        if (
            grouped
            and grouped[-1].speaker_id == seg.speaker_id
            and seg.start_ms - grouped[-1].end_ms <= merge_gap_ms
            and seg.end_ms - grouped[-1].start_ms <= max_chunk_ms
        ):
            prev = grouped[-1]
            grouped[-1] = TranscriptSegment(
                start_ms=prev.start_ms,
                end_ms=max(prev.end_ms, seg.end_ms),
                speaker_id=prev.speaker_id,
                speaker_label=prev.speaker_label,
                text=f"{prev.text} {seg.text}".strip(),
                source=prev.source,
            )
        else:
            grouped.append(seg)
    return grouped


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
    """Lazy-loading hybrid pipeline:
    - engine='qwen3-campp' (default): FSMN-VAD + CAM++ diarization -> Qwen3-ASR-1.7B MLX transcription
    - engine='paraformer': FunASR Paraformer-zh + FSMN-VAD + CT-Punc + CAM++
    - engine='sensevoice': SenseVoiceSmall + FSMN-VAD + CAM++
    """

    def __init__(self, cfg: ASRConfig) -> None:
        self.cfg = cfg
        self._funasr_models: dict[str, object] = {}
        self._qwen3_model: object | None = None

    def _get_funasr_model(self, kind: str) -> object:
        if kind in self._funasr_models:
            return self._funasr_models[kind]

        try:
            import platform
            import torch
            if platform.system() == "Darwin" and hasattr(torch.backends, "mkldnn"):
                # PyTorch 2.16 ARM64 mkldnn LSTM throws `RuntimeError: could not create a primitive`.
                torch.backends.mkldnn.enabled = False
        except Exception:
            pass

        try:
            from funasr import AutoModel
        except ImportError as exc:
            raise RuntimeError(
                "未安装 FunASR 离线语音识别依赖。请先运行 `uv sync --extra asr`。"
            ) from exc

        if kind == "vad_only":
            model = AutoModel(
                model="fsmn-vad",
                max_single_segment_time=self.cfg.max_chunk_ms,
                device=self.cfg.device,
                disable_update=True,
            )
        elif kind == "sensevoice_diarize":
            model = AutoModel(
                model="iic/SenseVoiceSmall",
                vad_model="fsmn-vad",
                vad_kwargs={"max_single_segment_time": 30000},
                spk_model="cam++",
                device=self.cfg.device,
                disable_update=True,
            )
        elif kind == "sensevoice":
            model = AutoModel(
                model="iic/SenseVoiceSmall",
                vad_model="fsmn-vad",
                vad_kwargs={"max_single_segment_time": 30000},
                device=self.cfg.device,
                disable_update=True,
            )
        elif kind == "paraformer_diarize":
            model = AutoModel(
                model="paraformer-zh",
                vad_model="fsmn-vad",
                vad_kwargs={"max_single_segment_time": 30000},
                punc_model="ct-punc",
                spk_model="cam++",
                device=self.cfg.device,
                disable_update=True,
            )
        else:
            model = AutoModel(
                model="paraformer-zh",
                vad_model="fsmn-vad",
                vad_kwargs={"max_single_segment_time": 30000},
                punc_model="ct-punc",
                device=self.cfg.device,
                disable_update=True,
            )

        self._funasr_models[kind] = model
        return model

    def _get_qwen3_model(self) -> object:
        if self._qwen3_model is not None:
            return self._qwen3_model
        try:
            from qwen3_asr_mlx import Qwen3ASR
        except ImportError as exc:
            raise RuntimeError(
                "未安装 qwen3-asr-mlx。请先运行 `uv sync --extra asr`。"
            ) from exc
        model_ref = self.cfg.qwen3_model
        expanded = Path(model_ref).expanduser()
        if expanded.is_dir():
            model_ref = str(expanded)
        model = Qwen3ASR.from_pretrained(model_ref)
        self._qwen3_model = model
        return model

    def _segment_with_vad(self, wav_path: Path, self_name: str) -> list[TranscriptSegment]:
        vad = self._get_funasr_model("vad_only")
        res = vad.generate(input=str(wav_path))  # type: ignore[attr-defined]
        if not res:
            return []
        spans = res[0].get("value") or []
        segments: list[TranscriptSegment] = []
        for span in spans:
            if not isinstance(span, (list, tuple)) or len(span) < 2:
                continue
            start_ms, end_ms = int(span[0]), int(span[1])
            if end_ms - start_ms >= int(self.cfg.min_audio_seconds * 1000):
                segments.append(
                    TranscriptSegment(
                        start_ms=start_ms,
                        end_ms=end_ms,
                        speaker_id="SELF",
                        speaker_label=self_name,
                        text="",
                        source="mic",
                    )
                )
        return segments

    def _refine_with_qwen3(
        self,
        wav_path: Path,
        turn_segments: list[TranscriptSegment],
    ) -> list[TranscriptSegment]:
        if not turn_segments:
            return []
        qwen = self._get_qwen3_model()
        context = build_qwen3_context(self.cfg.hotwords)
        grouped = group_speaker_turns(
            turn_segments,
            merge_gap_ms=self.cfg.merge_gap_ms,
            max_chunk_ms=self.cfg.max_chunk_ms,
        )
        refined: list[TranscriptSegment] = []
        with tempfile.TemporaryDirectory(prefix="meetscribe_chunks_") as tmp:
            tmp_dir = Path(tmp)
            for idx, seg in enumerate(grouped):
                chunk_path = tmp_dir / f"chunk_{idx:05d}.wav"
                dur = slice_wav_segment(
                    src_wav=wav_path,
                    dst_wav=chunk_path,
                    start_ms=seg.start_ms,
                    end_ms=seg.end_ms,
                    pad_ms=self.cfg.chunk_pad_ms,
                )
                if dur < 0.25:
                    continue
                if context:
                    result = qwen.transcribe(str(chunk_path), context=context)  # type: ignore[attr-defined]
                else:
                    result = qwen.transcribe(str(chunk_path))  # type: ignore[attr-defined]
                text = str(getattr(result, "text", "") or "").strip()
                if not text:
                    continue
                refined.append(
                    TranscriptSegment(
                        start_ms=seg.start_ms,
                        end_ms=seg.end_ms,
                        speaker_id=seg.speaker_id,
                        speaker_label=seg.speaker_label,
                        text=text,
                        source=seg.source,
                    )
                )
        return refined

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

        engine = self.cfg.engine.lower()
        if engine in ("qwen3-campp", "qwen3"):
            if diarize:
                # Use Paraformer + FSMN-VAD + CAM++ to get speaker-attributed timestamps,
                # then re-transcribe each merged speaker turn with Qwen3-ASR-1.7B MLX.
                diar_model = self._get_funasr_model("paraformer_diarize")
                diar_res = diar_model.generate(input=str(wav_path), batch_size_s=300)  # type: ignore[attr-defined]
                turns = _extract_segments_from_funasr(
                    result=diar_res,
                    source=source,
                    diarize=True,
                    self_name=self_name,
                )
            else:
                turns = self._segment_with_vad(wav_path, self_name=self_name)
            return self._refine_with_qwen3(wav_path, turns)

        if engine == "sensevoice":
            kind = "sensevoice_diarize" if diarize else "sensevoice"
            model = self._get_funasr_model(kind)
            result = model.generate(  # type: ignore[attr-defined]
                input=str(wav_path),
                batch_size_s=300,
                language="auto",
                use_itn=True,
                merge_vad=True,
                merge_length_s=15,
            )
            return _extract_segments_from_funasr(
                result=result,
                source=source,
                diarize=diarize,
                self_name=self_name,
                use_rich_postprocess=True,
            )

        kind = "paraformer_diarize" if diarize else "paraformer"
        model = self._get_funasr_model(kind)
        gen_kwargs: dict = {
            "input": str(wav_path),
            "batch_size_s": 300,
        }
        if self.cfg.hotwords.strip():
            gen_kwargs["hotword"] = self.cfg.hotwords.strip()
        result = model.generate(**gen_kwargs)  # type: ignore[attr-defined]
        return _extract_segments_from_funasr(
            result=result,
            source=source,
            diarize=diarize,
            self_name=self_name,
        )
