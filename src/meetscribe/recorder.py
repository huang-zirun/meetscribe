"""Subprocess controller for the native Swift MeetScribeRecorder binary."""

from __future__ import annotations

import json
from pathlib import Path
import signal
import subprocess
from typing import Any

from .config import AppConfig


def run_probe(cfg: AppConfig) -> dict[str, Any]:
    binary = cfg.resolve_path(cfg.recorder.binary)
    if not binary.is_file():
        raise FileNotFoundError(
            f"未找到原生录屏程序: {binary}。请先运行 `make build` 编译。"
        )
    proc = subprocess.run(
        [str(binary), "probe", "--bundle-id", cfg.recorder.target_bundle_id],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    return json.loads(proc.stdout)


class RecorderSession:
    def __init__(self, cfg: AppConfig, output_dir: Path, duration_s: float = 0.0) -> None:
        self.cfg = cfg
        self.output_dir = output_dir
        self.duration_s = duration_s
        self.process: subprocess.Popen[str] | None = None
        self.started_event: dict[str, Any] | None = None

    def build_command(self) -> list[str]:
        binary = self.cfg.resolve_path(self.cfg.recorder.binary)
        cmd = [
            str(binary),
            "record",
            "--output-dir",
            str(self.output_dir),
            "--target-bundle-id",
            self.cfg.recorder.target_bundle_id,
            "--mode",
            self.cfg.recorder.mode,
            "--fps",
            str(self.cfg.recorder.fps),
            "--max-width",
            str(self.cfg.recorder.max_width),
            "--bitrate",
            str(self.cfg.recorder.bitrate),
            "--duration",
            str(self.duration_s),
        ]
        if not self.cfg.recorder.record_mic:
            cmd.append("--no-mic")
        if not self.cfg.recorder.record_video:
            cmd.append("--no-video")
        if self.cfg.recorder.target_app_audio_only:
            cmd.append("--target-app-audio-only")
        return cmd

    def start(self) -> None:
        binary = self.cfg.resolve_path(self.cfg.recorder.binary)
        if not binary.is_file():
            raise FileNotFoundError(
                f"未找到原生录屏程序: {binary}。请先运行 `make build` 编译。"
            )
        self.output_dir.mkdir(parents=True, exist_ok=True)
        cmd = self.build_command()
        self.process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def wait_until_stopped(self) -> dict[str, Any]:
        if self.process is None:
            return {}
        stdout, stderr = self.process.communicate()
        events: list[dict[str, Any]] = []
        for line in (stdout or "").splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        if self.process.returncode not in (0, None):
            err_msg = (stderr or "").strip() or f"exit code {self.process.returncode}"
            raise RuntimeError(f"录屏进程异常退出: {err_msg}")
        stopped_event = next((e for e in reversed(events) if e.get("event") == "stopped"), {})
        if stderr and stderr.strip():
            stopped_event["warnings"] = stderr.strip()
        return stopped_event

    def stop(self, timeout_s: float = 20.0) -> dict[str, Any]:
        if self.process is None:
            return {}
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGINT)
            try:
                stdout, stderr = self.process.communicate(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                stdout, stderr = self.process.communicate(timeout=5)
        else:
            stdout, stderr = self.process.communicate()

        events: list[dict[str, Any]] = []
        for line in (stdout or "").splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        stopped_event = next((e for e in reversed(events) if e.get("event") == "stopped"), {})
        if stderr and stderr.strip():
            stopped_event["warnings"] = stderr.strip()
        return stopped_event

    @property
    def is_running(self) -> bool:
        return self.process is not None and self.process.poll() is None
