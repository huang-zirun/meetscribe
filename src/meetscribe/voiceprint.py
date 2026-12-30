"""Local CAM++ voiceprint enrollment and automatic speaker matching.

Voiceprints are stored strictly outside Git (default: `~/.cache/meetscribe/voiceprints/`).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
from typing import Any, Callable

from .config import ASRConfig
from .markdown import TranscriptSegment, load_transcript_bundle
from .transcribe import slice_wav_segment

DEFAULT_MODEL_NAME = "iic/speech_campplus_sv_zh-cn_16k-common"
DEFAULT_DIM = 192
EmbeddingExtractor = Callable[[Path], list[float]]


def l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm <= 1e-12:
        return [0.0 for _ in vec]
    return [x / norm for x in vec]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    na = l2_normalize(a)
    nb = l2_normalize(b)
    if len(na) != len(nb) or not na:
        return 0.0
    return sum(x * y for x, y in zip(na, nb))


def compute_robust_centroid(
    vectors: list[list[float]],
    min_sim_to_median: float = 0.35,
) -> tuple[list[float], int]:
    """Computes an L2-normalized centroid while rejecting outlier clips via median cosine filter."""
    normed = [l2_normalize(v) for v in vectors if v]
    if not normed:
        raise ValueError("没有可用于计算声纹的向量")
    if len(normed) == 1:
        return normed[0], 1

    dim = len(normed[0])
    if len(normed) >= 3:
        median_vec: list[float] = []
        for idx in range(dim):
            col = sorted(v[idx] for v in normed)
            mid = len(col) // 2
            median_vec.append(col[mid] if len(col) % 2 == 1 else (col[mid - 1] + col[mid]) / 2.0)
        median_vec = l2_normalize(median_vec)
        kept = [v for v in normed if cosine_similarity(v, median_vec) >= min_sim_to_median]
        if len(kept) >= 2:
            normed = kept

    mean_vec = [sum(v[idx] for v in normed) / float(len(normed)) for idx in range(dim)]
    return l2_normalize(mean_vec), len(normed)


def _slugify_name(name: str) -> str:
    ascii_part = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    if ascii_part and ascii_part.isascii():
        return ascii_part[:40]
    digest = hashlib.sha1(name.strip().encode("utf-8")).hexdigest()[:10]
    return f"spk_{digest}"


def select_clean_segments(
    segments: list[TranscriptSegment],
    speaker_id: str,
    source: str = "remote",
    min_ms: int = 2500,
    max_clip_ms: int = 10000,
    max_clips: int = 8,
    pad_ms: int = 200,
) -> list[tuple[int, int]]:
    """Selects non-overlapping same-track spans for `speaker_id`, centered to `max_clip_ms`."""
    same_track = [s for s in segments if s.source == source and s.end_ms > s.start_ms]
    candidates: list[tuple[int, int]] = []
    for seg in same_track:
        if seg.speaker_id != speaker_id:
            continue
        dur = seg.end_ms - seg.start_ms
        if dur < min_ms:
            continue
        win_a = seg.start_ms - pad_ms
        win_b = seg.end_ms + pad_ms
        overlaps = any(
            other is not seg
            and other.speaker_id != speaker_id
            and max(win_a, other.start_ms) < min(win_b, other.end_ms)
            for other in same_track
        )
        if overlaps:
            continue
        st, en = seg.start_ms, seg.end_ms
        if en - st > max_clip_ms:
            mid = (st + en) // 2
            st = mid - max_clip_ms // 2
            en = st + max_clip_ms
        candidates.append((st, en))

    if len(candidates) <= max_clips:
        return candidates

    # Spread picks evenly across the meeting instead of clustering at the start.
    step = (len(candidates) - 1) / float(max_clips - 1)
    return [candidates[round(i * step)] for i in range(max_clips)]


def match_speaker_embeddings(
    cluster_embs: dict[str, list[float]],
    known_embs: dict[str, tuple[str, list[float]]],
    threshold: float = 0.55,
    margin: float = 0.08,
) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    """Greedy 1-to-1 cosine matching with threshold and runner-up margin guards."""
    scores_by_cluster: dict[str, list[tuple[float, str, str]]] = {}
    for spk_id, emb in cluster_embs.items():
        ranked = [
            (cosine_similarity(emb, known_vec), slug, name)
            for slug, (name, known_vec) in known_embs.items()
        ]
        ranked.sort(key=lambda item: item[0], reverse=True)
        scores_by_cluster[spk_id] = ranked

    pairs: list[tuple[float, str, str, str]] = []
    for spk_id, ranked in scores_by_cluster.items():
        for score, slug, name in ranked:
            pairs.append((score, spk_id, slug, name))
    pairs.sort(key=lambda item: item[0], reverse=True)

    matched: dict[str, str] = {}
    used_slugs: set[str] = set()
    diagnostics: dict[str, dict[str, Any]] = {}

    for score, spk_id, slug, name in pairs:
        if spk_id in matched or slug in used_slugs:
            continue
        if score < threshold:
            break
        remaining = [
            item[0]
            for item in scores_by_cluster[spk_id]
            if item[1] != slug and item[1] not in used_slugs
        ]
        runner_up = remaining[0] if remaining else -1.0
        if runner_up >= 0 and (score - runner_up) < margin:
            diagnostics[spk_id] = {
                "status": "ambiguous",
                "candidate": name,
                "score": round(score, 3),
                "runner_up": round(runner_up, 3),
            }
            continue
        matched[spk_id] = name
        used_slugs.add(slug)
        diagnostics[spk_id] = {
            "status": "matched",
            "name": name,
            "score": round(score, 3),
            "runner_up": round(runner_up, 3) if runner_up >= 0 else None,
        }

    for spk_id, ranked in scores_by_cluster.items():
        if spk_id not in diagnostics:
            top = ranked[0] if ranked else None
            diagnostics[spk_id] = {
                "status": "unmatched",
                "top_candidate": top[2] if top else None,
                "score": round(top[0], 3) if top else None,
            }

    return matched, diagnostics


class VoiceprintStore:
    def __init__(self, directory: Path) -> None:
        self.directory = directory.expanduser()
        self.index_path = self.directory / "index.json"

    def _load_index(self) -> dict[str, Any]:
        if not self.index_path.is_file():
            return {"model": DEFAULT_MODEL_NAME, "dim": DEFAULT_DIM, "speakers": {}}
        return json.loads(self.index_path.read_text(encoding="utf-8"))

    def _save_index(self, data: dict[str, Any]) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        self.index_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def _find_slug_by_name(self, index: dict[str, Any], name: str) -> str | None:
        for slug, info in (index.get("speakers") or {}).items():
            if str(info.get("name") or "") == name:
                return slug
        return None

    def list_speakers(self) -> list[dict[str, Any]]:
        index = self._load_index()
        rows: list[dict[str, Any]] = []
        for slug, info in sorted((index.get("speakers") or {}).items()):
            npy_path = self.directory / f"{slug}.npy"
            rows.append(
                {
                    "slug": slug,
                    "name": info.get("name", slug),
                    "clips": info.get("clips", 0),
                    "source_session": info.get("source_session", ""),
                    "exists": npy_path.is_file(),
                }
            )
        return rows

    def load_all(self) -> dict[str, tuple[str, list[float]]]:
        index = self._load_index()
        speakers = index.get("speakers") or {}
        if not speakers:
            return {}
        try:
            import numpy as np
        except ImportError:
            return {}
        loaded: dict[str, tuple[str, list[float]]] = {}
        for slug, info in speakers.items():
            npy_path = self.directory / f"{slug}.npy"
            if not npy_path.is_file():
                continue
            arr = np.load(npy_path).reshape(-1).tolist()
            loaded[slug] = (str(info.get("name") or slug), l2_normalize([float(x) for x in arr]))
        return loaded

    def save_speaker(
        self,
        name: str,
        embedding: list[float],
        clips: int,
        source_session: str,
        update: bool = False,
    ) -> Path:
        try:
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("保存声纹需要 numpy，请在 ASR 环境中运行（uv sync --extra asr）。") from exc

        cleaned_name = name.strip()
        if not cleaned_name:
            raise ValueError("说话人姓名不能为空")

        index = self._load_index()
        speakers = index.setdefault("speakers", {})
        slug = self._find_slug_by_name(index, cleaned_name) or _slugify_name(cleaned_name)
        npy_path = self.directory / f"{slug}.npy"

        new_vec = l2_normalize(embedding)
        total_clips = int(clips)
        if update and npy_path.is_file():
            old_info = speakers.get(slug) or {}
            old_clips = max(1, int(old_info.get("clips", 1)))
            old_vec = l2_normalize([float(x) for x in np.load(npy_path).reshape(-1).tolist()])
            if len(old_vec) == len(new_vec):
                merged = [
                    (old_vec[i] * old_clips + new_vec[i] * total_clips) / float(old_clips + total_clips)
                    for i in range(len(new_vec))
                ]
                new_vec = l2_normalize(merged)
                total_clips = old_clips + total_clips

        self.directory.mkdir(parents=True, exist_ok=True)
        np.save(npy_path, np.asarray(new_vec, dtype=np.float32))
        index["model"] = DEFAULT_MODEL_NAME
        index["dim"] = len(new_vec)
        speakers[slug] = {
            "name": cleaned_name,
            "clips": total_clips,
            "source_session": source_session,
        }
        self._save_index(index)
        return npy_path


def build_campplus_extractor(device: str = "cpu") -> EmbeddingExtractor:
    """Lazy-builds a FunASR CAM++ 192-dim speaker embedding extractor."""
    import platform
    import torch

    if platform.system() == "Darwin" and hasattr(torch.backends, "mkldnn"):
        torch.backends.mkldnn.enabled = False
    from funasr import AutoModel

    model = AutoModel(model="cam++", device=device, disable_update=True)

    def _extract(wav_path: Path) -> list[float]:
        res = model.generate(input=str(wav_path))
        emb = res[0]["spk_embedding"].detach().cpu().numpy().reshape(-1).tolist()
        return [float(x) for x in emb]

    return _extract


def extract_embedding_for_spans(
    wav_path: Path,
    spans: list[tuple[int, int]],
    extractor: EmbeddingExtractor,
) -> tuple[list[float], int]:
    vectors: list[list[float]] = []
    with tempfile.TemporaryDirectory(prefix="meetscribe_vp_") as tmp:
        tmp_dir = Path(tmp)
        for idx, (st_ms, en_ms) in enumerate(spans):
            chunk_path = tmp_dir / f"vp_{idx:03d}.wav"
            dur = slice_wav_segment(wav_path, chunk_path, start_ms=st_ms, end_ms=en_ms, pad_ms=0)
            if dur < 1.0:
                continue
            vectors.append(extractor(chunk_path))
    return compute_robust_centroid(vectors)


def enroll_from_meeting(
    meeting_dir: Path,
    cfg: ASRConfig,
    speaker_mappings: dict[str, str],
    update: bool = False,
    extractor: EmbeddingExtractor | None = None,
) -> list[dict[str, Any]]:
    """Enrolls speaker voiceprints from a transcribed meeting directory."""
    if not cfg.voiceprint_dir.strip():
        raise ValueError("config.toml 中 asr.voiceprint_dir 为空，无法保存声纹。")
    segments, _meta, _speaker_map = load_transcript_bundle(meeting_dir)
    remote_wav = meeting_dir / "remote.wav"
    if not remote_wav.is_file():
        raise FileNotFoundError(f"未找到远端音轨: {remote_wav}")

    store = VoiceprintStore(Path(cfg.voiceprint_dir))
    ext = extractor or build_campplus_extractor(device=cfg.device)
    results: list[dict[str, Any]] = []

    for spk_id, display_name in speaker_mappings.items():
        spans = select_clean_segments(segments, speaker_id=spk_id, source="remote")
        if not spans:
            raise RuntimeError(f"说话人 {spk_id} 没有足够长的无重叠远端语音片段用于提取声纹。")
        centroid, kept_count = extract_embedding_for_spans(remote_wav, spans, ext)
        path = store.save_speaker(
            name=display_name,
            embedding=centroid,
            clips=kept_count,
            source_session=meeting_dir.name,
            update=update,
        )
        results.append(
            {
                "speaker_id": spk_id,
                "name": display_name,
                "selected_clips": len(spans),
                "kept_clips": kept_count,
                "path": str(path),
            }
        )
    return results


def auto_identify_speakers(
    meeting_dir: Path,
    segments: list[TranscriptSegment],
    cfg: ASRConfig,
    extractor: EmbeddingExtractor | None = None,
) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    """Matches remote SPEAKER_* clusters against local voiceprints if configured and populated."""
    if not cfg.voiceprint_dir.strip():
        return {}, {}
    remote_wav = meeting_dir / "remote.wav"
    if not remote_wav.is_file():
        return {}, {}

    store = VoiceprintStore(Path(cfg.voiceprint_dir))
    known = store.load_all()
    if not known:
        return {}, {}

    remote_ids = sorted({s.speaker_id for s in segments if s.source == "remote" and s.speaker_id != "SELF"})
    if not remote_ids:
        return {}, {}

    ext = extractor or build_campplus_extractor(device=cfg.device)
    cluster_embs: dict[str, list[float]] = {}
    for spk_id in remote_ids:
        spans = select_clean_segments(segments, speaker_id=spk_id, source="remote")
        if not spans:
            continue
        centroid, _kept = extract_embedding_for_spans(remote_wav, spans, ext)
        cluster_embs[spk_id] = centroid

    if not cluster_embs:
        return {}, {}

    return match_speaker_embeddings(
        cluster_embs=cluster_embs,
        known_embs=known,
        threshold=cfg.voiceprint_threshold,
        margin=cfg.voiceprint_margin,
    )
