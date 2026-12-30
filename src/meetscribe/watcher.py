"""Auto-watch loop: detect Tencent Meeting start/end -> record -> transcribe -> summarize."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import signal
import sys
import threading
import time

from .config import AppConfig
from .detector import MeetingStateMachine, evaluate_probe
from .notify import notify
from .pipeline import process_meeting
from .recorder import RecorderSession, run_probe


def _create_session_dir(cfg: AppConfig, meeting_id: str) -> Path:
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    suffix = f"_{meeting_id}" if meeting_id else ""
    out_dir = cfg.resolve_path(cfg.general.output_dir) / f"{stamp}{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _write_meta(session_dir: Path, data: dict) -> None:
    (session_dir / "meta.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _process_in_background(session_dir: Path, cfg: AppConfig) -> None:
    try:
        print(f"[process] 开始转写与生成纪要: {session_dir}", flush=True)
        outputs = process_meeting(session_dir, cfg)
        print(f"[process] 已完成 -> {outputs['minutes']}", flush=True)
        notify("MeetScribe 纪要已就绪", f"已生成 {session_dir.name}/minutes.md", enabled=cfg.general.notify)
    except Exception as exc:
        print(f"[process] 失败 ({session_dir.name}): {exc}", file=sys.stderr, flush=True)
        notify("MeetScribe 处理失败", str(exc)[:120], enabled=cfg.general.notify)


def run_watcher(cfg: AppConfig) -> int:
    stop_flag = False

    def _handle_signal(_signum, _frame) -> None:
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    sm = MeetingStateMachine(
        start_debounce_s=cfg.detector.start_debounce_s,
        stop_grace_s=cfg.detector.stop_grace_s,
    )
    active_session: RecorderSession | None = None
    active_meta: dict = {}
    bg_threads: list[threading.Thread] = []

    print(
        f"[watch] 正在监听 {cfg.recorder.target_bundle_id} "
        f"(mode={cfg.detector.trigger_mode}, poll={cfg.detector.poll_interval_s}s, "
        f"start={cfg.detector.start_debounce_s}s, stop={cfg.detector.stop_grace_s}s)",
        flush=True,
    )

    try:
        startup_probe = run_probe(cfg)
        screen_ok = bool(startup_probe.get("screenRecordingGranted"))
        mic_status = str(startup_probe.get("microphoneStatus") or "unknown")
        if not screen_ok or mic_status != "authorized":
            msg = (
                f"权限未就绪 (screen_recording={screen_ok}, microphone={mic_status})，"
                "请在系统设置 → 隐私与安全性中为 MeetScribe.app 开启录屏与麦克风权限。"
            )
            print(f"[watch] 警告: {msg}", file=sys.stderr, flush=True)
            notify("MeetScribe 权限未就绪", msg[:120], enabled=cfg.general.notify)
    except Exception as exc:
        print(f"[watch] 启动自检失败: {exc}", file=sys.stderr, flush=True)

    try:
        while not stop_flag:
            now = time.monotonic()
            try:
                probe_data = run_probe(cfg)
            except Exception as exc:
                print(f"[watch] probe 失败: {exc}", file=sys.stderr, flush=True)
                time.sleep(cfg.detector.poll_interval_s)
                continue

            detection = evaluate_probe(probe_data, cfg.detector)

            # Recover state if the recorder process exited unexpectedly
            if active_session is not None and not active_session.is_running:
                stopped_info = active_session.stop()
                detail = str(stopped_info.get("warnings") or stopped_info.get("error") or "").strip()
                if detail:
                    print(f"[watch] 录屏进程异常退出: {detail}", file=sys.stderr, flush=True)
                    notify("MeetScribe 录制异常退出", detail[:120], enabled=cfg.general.notify)
                else:
                    print("[watch] 录屏进程已自行退出，复位状态。", file=sys.stderr, flush=True)
                active_session = None
                sm.recording = False

            action = sm.update(detection, now)
            if action == "start":
                session_dir = _create_session_dir(cfg, detection.meeting_id)
                active_meta = {
                    "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "bundle_id": cfg.recorder.target_bundle_id,
                    "window_title": detection.window_title,
                    "meeting_id": detection.meeting_id,
                    "detection_reason": detection.reason,
                    "detection_confidence": detection.confidence,
                    "mode": cfg.recorder.mode,
                }
                _write_meta(session_dir, active_meta)
                try:
                    session = RecorderSession(cfg, output_dir=session_dir, duration_s=0)
                    session.start()
                    active_session = session
                    print(
                        f"[watch] 检测到会议，开始录制 -> {session_dir} "
                        f"(reason={detection.reason}, title={detection.window_title!r})",
                        flush=True,
                    )
                    notify(
                        "MeetScribe 开始录制",
                        detection.window_title or "已检测到腾讯会议，正在本地录屏录音",
                        enabled=cfg.general.notify,
                    )
                except Exception as exc:
                    print(f"[watch] 启动录制失败: {exc}", file=sys.stderr, flush=True)
                    notify("MeetScribe 启动失败", str(exc)[:120], enabled=cfg.general.notify)
                    active_session = None
                    sm.recording = False

            elif action == "stop" and active_session is not None:
                session_dir = active_session.output_dir
                stopped_info = active_session.stop()
                active_meta["ended_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                active_meta["duration_s"] = stopped_info.get("elapsed_s", 0.0)
                active_meta["video_frames"] = stopped_info.get("video_frames", 0)
                active_meta["remote_audio_s"] = stopped_info.get("remote_audio_s", 0.0)
                active_meta["mic_audio_s"] = stopped_info.get("mic_audio_s", 0.0)
                _write_meta(session_dir, active_meta)
                print(
                    f"[watch] 会议结束，已保存录制 -> {session_dir} "
                    f"(elapsed={active_meta['duration_s']}s)",
                    flush=True,
                )
                active_session = None
                if cfg.general.auto_process:
                    notify(
                        "MeetScribe 录制完成",
                        "正在后台离线转写并区分说话人…",
                        enabled=cfg.general.notify,
                    )
                    t = threading.Thread(
                        target=_process_in_background,
                        args=(session_dir, cfg),
                        daemon=False,
                    )
                    t.start()
                    bg_threads.append(t)

            time.sleep(cfg.detector.poll_interval_s)
    finally:
        if active_session is not None:
            session_dir = active_session.output_dir
            print(f"[watch] 正在优雅停止当前录制 -> {session_dir}", flush=True)
            stopped_info = active_session.stop()
            active_meta["ended_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            active_meta["duration_s"] = stopped_info.get("elapsed_s", 0.0)
            _write_meta(session_dir, active_meta)
        for t in bg_threads:
            if t.is_alive():
                t.join(timeout=300)

    return 0
