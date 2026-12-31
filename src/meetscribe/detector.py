"""Smart Tencent Meeting detection and start/stop debounce state machine."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from .config import DetectorConfig

MEETING_ID_RE = re.compile(r"\b\d{3}[- ]?\d{3}[- ]?\d{3,4}\b")


@dataclass
class DetectionResult:
    active: bool
    confidence: str  # "high" | "medium" | "none"
    reason: str
    window_title: str = ""
    meeting_id: str = ""


def extract_meeting_id(title: str) -> str:
    match = MEETING_ID_RE.search(title or "")
    if not match:
        return ""
    return re.sub(r"[- ]", "", match.group(0))


def evaluate_probe(probe_data: dict[str, Any], cfg: DetectorConfig) -> DetectionResult:
    apps = probe_data.get("apps") or []
    windows = probe_data.get("windows") or []

    if not apps:
        return DetectionResult(active=False, confidence="none", reason="app_not_running")

    if cfg.trigger_mode == "app":
        best_title = ""
        for win in windows:
            t = str(win.get("title") or "").strip()
            if t:
                best_title = t
                break
        return DetectionResult(
            active=True,
            confidence="high",
            reason="app_running",
            window_title=best_title,
            meeting_id=extract_meeting_id(best_title),
        )

    audio_info = probe_data.get("audio")
    audio_supported = isinstance(audio_info, dict) and bool(audio_info.get("supported"))
    if cfg.require_audio_active and audio_supported and not bool(audio_info.get("running")):
        return DetectionResult(
            active=False,
            confidence="none",
            reason="audio_inactive",
        )

    ignore_kws = [kw.lower() for kw in cfg.ignore_title_keywords if kw.strip()]
    strong_kws = [kw.lower() for kw in cfg.meeting_title_keywords if kw.strip()]
    generic_idle_titles = {"", "腾讯会议", "tencentmeeting", "tencent meeting", "voov meeting"}

    best_medium: DetectionResult | None = None
    for win in windows:
        layer = int(win.get("layer", 0))
        if layer != 0:
            continue
        width = float(win.get("width", 0))
        height = float(win.get("height", 0))
        if width < cfg.min_window_width or height < cfg.min_window_height:
            continue

        title = str(win.get("title") or "").strip()
        title_lower = title.lower()
        is_on_screen = bool(win.get("isOnScreen", True))

        if title and any(kw in title_lower for kw in ignore_kws):
            continue

        meeting_id = extract_meeting_id(title)
        if title and any(kw in title_lower for kw in strong_kws):
            return DetectionResult(
                active=True,
                confidence="high",
                reason="meeting_window_matched",
                window_title=title,
                meeting_id=meeting_id,
            )

        # Avoid false triggers from Tencent Meeting's hidden background/launcher windows.
        # In TencentMeeting 3.50+, the active meeting window can have an empty title (e.g. 1399x674 / 1020x674),
        # while the idle untitled window is smaller (e.g. 840x547, off-screen).
        if (
            best_medium is None
            and title == ""
            and (width >= 960 and height >= 560)
        ):
            best_medium = DetectionResult(
                active=True,
                confidence="medium",
                reason="large_untitled_meeting_window",
                window_title=title,
            )

        if (
            best_medium is None
            and is_on_screen
            and title_lower not in generic_idle_titles
            and (width >= 760 and height >= 500)
        ):
            best_medium = DetectionResult(
                active=True,
                confidence="medium",
                reason="large_window_fallback",
                window_title=title,
            )

    if best_medium is not None:
        return best_medium

    return DetectionResult(active=False, confidence="none", reason="no_meeting_window")


class MeetingStateMachine:
    """Debounces meeting start/stop transitions to prevent false splits or triggers."""

    def __init__(self, start_debounce_s: float = 5.0, stop_grace_s: float = 15.0) -> None:
        self.start_debounce_s = max(0.0, start_debounce_s)
        self.stop_grace_s = max(0.0, stop_grace_s)
        self.recording = False
        self._active_since: float | None = None
        self._inactive_since: float | None = None

    def update(self, detection: DetectionResult, now: float) -> str:
        """Returns one of: 'none', 'start', 'stop'."""
        if not self.recording:
            self._inactive_since = None
            if detection.active:
                if self._active_since is None:
                    self._active_since = now
                if now - self._active_since >= self.start_debounce_s:
                    self.recording = True
                    self._active_since = None
                    return "start"
            else:
                self._active_since = None
            return "none"

        # Currently recording
        self._active_since = None
        if not detection.active:
            if self._inactive_since is None:
                self._inactive_since = now
            if now - self._inactive_since >= self.stop_grace_s:
                self.recording = False
                self._inactive_since = None
                return "stop"
        else:
            self._inactive_since = None
        return "none"
