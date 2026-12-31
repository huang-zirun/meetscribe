"""Configuration loader using Python stdlib tomllib + optional .env."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import tomllib


def default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_dotenv(env_path: Path) -> None:
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass
class GeneralConfig:
    output_dir: Path = Path("recordings")
    self_name: str = "我"
    notify: bool = True
    auto_process: bool = True
    archive_dir: str = ""


@dataclass
class RecorderConfig:
    binary: Path = Path("build/MeetScribe.app/Contents/MacOS/MeetScribeRecorder")
    target_bundle_id: str = "com.tencent.meeting"
    mode: str = "display"
    fps: int = 10
    max_width: int = 1920
    bitrate: int = 2_500_000
    record_mic: bool = True
    prefer_builtin_mic_over_bluetooth: bool = True
    record_video: bool = True
    target_app_audio_only: bool = False


@dataclass
class DetectorConfig:
    poll_interval_s: float = 2.0
    trigger_mode: str = "window"
    require_audio_active: bool = True
    start_debounce_s: float = 5.0
    stop_grace_s: float = 15.0
    min_window_width: float = 640.0
    min_window_height: float = 420.0
    ignore_title_keywords: list[str] = field(
        default_factory=lambda: [
            "登录",
            "Sign in",
            "Login",
            "设置",
            "Settings",
            "Preferences",
            "日程",
            "Schedule",
            "预定会议",
            "预约会议",
            "Schedule Meeting",
            "会议号：",
            "会议号:",
            "Meeting ID",
            "会议详情",
            "Meeting Details",
            "邀请",
            "Invite",
            "加入会议",
            "Join Meeting",
            "快速会议",
            "历史会议",
            "History",
            "升级",
            "Update",
        ]
    )
    meeting_title_keywords: list[str] = field(
        default_factory=lambda: [
            "会议中",
            "腾讯会议 - ",
            "Tencent Meeting - ",
            "VooV Meeting",
            "共享屏幕",
            "Screen Share",
        ]
    )


@dataclass
class ASRConfig:
    engine: str = "qwen3-campp"
    qwen3_model: str = "~/.cache/meetscribe/models/Qwen3-ASR-1.7B-mlx"
    device: str = "cpu"
    speaker_prefix: str = "说话人 "
    merge_gap_ms: int = 2500
    max_chunk_ms: int = 25000
    chunk_pad_ms: int = 150
    hotwords: str = ""
    min_audio_seconds: float = 0.5
    voiceprint_dir: str = "~/.cache/meetscribe/voiceprints"
    voiceprint_threshold: float = 0.55
    voiceprint_margin: float = 0.08


@dataclass
class LLMConfig:
    backend: str = "auto"  # auto | agy | openai | none
    agy_binary: str = "~/.local/bin/agy"
    agy_model: str = "gemini-helium-medium"
    base_url: str = ""
    model: str = ""
    api_key_env: str = "MEETSCRIBE_LLM_API_KEY"
    timeout_s: int = 180
    temperature: float = 0.2
    max_transcript_chars: int = 60000

    @property
    def api_key(self) -> str:
        return os.environ.get(self.api_key_env, "").strip()

    @property
    def openai_enabled(self) -> bool:
        return bool(self.base_url.strip() and self.model.strip())

    @property
    def enabled(self) -> bool:
        mode = self.backend.lower()
        if mode == "none":
            return False
        if mode == "openai":
            return self.openai_enabled
        if mode == "agy":
            return True
        return self.openai_enabled or bool(self.agy_binary.strip())


@dataclass
class AppConfig:
    root_dir: Path
    general: GeneralConfig = field(default_factory=GeneralConfig)
    recorder: RecorderConfig = field(default_factory=RecorderConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    asr: ASRConfig = field(default_factory=ASRConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)

    def resolve_path(self, path: Path) -> Path:
        expanded = path.expanduser()
        if expanded.is_absolute():
            return expanded
        return (self.root_dir / expanded).resolve()


def load_config(config_path: Path | None = None, root_dir: Path | None = None) -> AppConfig:
    root = (root_dir or default_project_root()).resolve()
    _load_dotenv(root / ".env")

    cfg_file = config_path
    if cfg_file is None:
        candidate = root / "config.toml"
        cfg_file = candidate if candidate.is_file() else None

    raw: dict = {}
    if cfg_file is not None and cfg_file.is_file():
        with cfg_file.open("rb") as fh:
            raw = tomllib.load(fh)

    gen_raw = raw.get("general", {})
    rec_raw = raw.get("recorder", {})
    det_raw = raw.get("detector", {})
    asr_raw = raw.get("asr", {})
    llm_raw = raw.get("llm", {})

    general = GeneralConfig(
        output_dir=Path(gen_raw.get("output_dir", "recordings")),
        self_name=str(gen_raw.get("self_name", "我")),
        notify=bool(gen_raw.get("notify", True)),
        auto_process=bool(gen_raw.get("auto_process", True)),
        archive_dir=str(gen_raw.get("archive_dir", "")),
    )

    recorder = RecorderConfig(
        binary=Path(rec_raw.get("binary", "build/MeetScribe.app/Contents/MacOS/MeetScribeRecorder")),
        target_bundle_id=str(rec_raw.get("target_bundle_id", "com.tencent.meeting")),
        mode=str(rec_raw.get("mode", "display")),
        fps=int(rec_raw.get("fps", 10)),
        max_width=int(rec_raw.get("max_width", 1920)),
        bitrate=int(rec_raw.get("bitrate", 2_500_000)),
        record_mic=bool(rec_raw.get("record_mic", True)),
        prefer_builtin_mic_over_bluetooth=bool(
            rec_raw.get("prefer_builtin_mic_over_bluetooth", True)
        ),
        record_video=bool(rec_raw.get("record_video", True)),
        target_app_audio_only=bool(rec_raw.get("target_app_audio_only", False)),
    )

    default_det = DetectorConfig()
    detector = DetectorConfig(
        poll_interval_s=float(det_raw.get("poll_interval_s", default_det.poll_interval_s)),
        trigger_mode=str(det_raw.get("trigger_mode", default_det.trigger_mode)),
        require_audio_active=bool(
            det_raw.get("require_audio_active", default_det.require_audio_active)
        ),
        start_debounce_s=float(det_raw.get("start_debounce_s", default_det.start_debounce_s)),
        stop_grace_s=float(det_raw.get("stop_grace_s", default_det.stop_grace_s)),
        min_window_width=float(det_raw.get("min_window_width", default_det.min_window_width)),
        min_window_height=float(det_raw.get("min_window_height", default_det.min_window_height)),
        ignore_title_keywords=list(det_raw.get("ignore_title_keywords", default_det.ignore_title_keywords)),
        meeting_title_keywords=list(det_raw.get("meeting_title_keywords", default_det.meeting_title_keywords)),
    )

    asr = ASRConfig(
        engine=str(asr_raw.get("engine", "qwen3-campp")),
        qwen3_model=str(asr_raw.get("qwen3_model", "~/.cache/meetscribe/models/Qwen3-ASR-1.7B-mlx")),
        device=str(asr_raw.get("device", "cpu")),
        speaker_prefix=str(asr_raw.get("speaker_prefix", "说话人 ")),
        merge_gap_ms=int(asr_raw.get("merge_gap_ms", 2500)),
        max_chunk_ms=int(asr_raw.get("max_chunk_ms", 25000)),
        chunk_pad_ms=int(asr_raw.get("chunk_pad_ms", 150)),
        hotwords=str(asr_raw.get("hotwords", "")),
        min_audio_seconds=float(asr_raw.get("min_audio_seconds", 0.5)),
        voiceprint_dir=str(asr_raw.get("voiceprint_dir", "~/.cache/meetscribe/voiceprints")),
        voiceprint_threshold=float(asr_raw.get("voiceprint_threshold", 0.55)),
        voiceprint_margin=float(asr_raw.get("voiceprint_margin", 0.08)),
    )

    llm = LLMConfig(
        backend=str(llm_raw.get("backend", "auto")).strip(),
        agy_binary=str(llm_raw.get("agy_binary", "~/.local/bin/agy")).strip(),
        agy_model=str(llm_raw.get("agy_model", "gemini-helium-medium")).strip(),
        base_url=os.environ.get("MEETSCRIBE_LLM_BASE_URL", str(llm_raw.get("base_url", ""))).strip(),
        model=os.environ.get("MEETSCRIBE_LLM_MODEL", str(llm_raw.get("model", ""))).strip(),
        api_key_env=str(llm_raw.get("api_key_env", "MEETSCRIBE_LLM_API_KEY")),
        timeout_s=int(llm_raw.get("timeout_s", 180)),
        temperature=float(llm_raw.get("temperature", 0.2)),
        max_transcript_chars=int(llm_raw.get("max_transcript_chars", 60000)),
    )

    return AppConfig(
        root_dir=root,
        general=general,
        recorder=recorder,
        detector=detector,
        asr=asr,
        llm=llm,
    )
