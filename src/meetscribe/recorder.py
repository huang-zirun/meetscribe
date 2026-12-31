"""Subprocess controller for the native Swift MeetScribeRecorder binary."""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any

from .config import AppConfig

OPEN_BIN = Path("/usr/bin/open")
PS_BIN = Path("/bin/ps")
_COREAUDIO_LIB: ctypes.CDLL | None = None
_COREAUDIO_LOAD_FAILED = False


class _AudioObjectPropertyAddress(ctypes.Structure):
    _fields_ = [
        ("mSelector", ctypes.c_uint32),
        ("mScope", ctypes.c_uint32),
        ("mElement", ctypes.c_uint32),
    ]


_AUDIO_SYSTEM_OBJECT = 1
_AUDIO_SCOPE_GLOBAL = int.from_bytes(b"glob", "big")
_AUDIO_SCOPE_INPUT = int.from_bytes(b"inpt", "big")
_TRANSPORT_BUILTIN = int.from_bytes(b"bltn", "big")
_BLUETOOTH_TRANSPORTS = frozenset(
    (
        int.from_bytes(b"blue", "big"),  # kAudioDeviceTransportTypeBluetooth
        int.from_bytes(b"blea", "big"),  # kAudioDeviceTransportTypeBluetoothLE
    )
)


def _audio_addr(selector: str, scope: int = _AUDIO_SCOPE_GLOBAL) -> _AudioObjectPropertyAddress:
    return _AudioObjectPropertyAddress(
        int.from_bytes(selector.encode("ascii"), "big"),
        scope,
        0,  # kAudioObjectPropertyElementMain
    )


_AUDIO_ADDR_PROCESS_LIST = _audio_addr("prs#")
_AUDIO_ADDR_PID = _audio_addr("ppid")
_AUDIO_ADDR_IS_RUNNING = _audio_addr("pir?")
_AUDIO_ADDR_IS_RUNNING_INPUT = _audio_addr("piri")
_AUDIO_ADDR_IS_RUNNING_OUTPUT = _audio_addr("piro")
_AUDIO_ADDR_DEFAULT_INPUT = _audio_addr("dIn ")
_AUDIO_ADDR_DEVICES = _audio_addr("dev#")
_AUDIO_ADDR_TRANSPORT = _audio_addr("tran")
_AUDIO_ADDR_STREAM_CFG_INPUT = _audio_addr("slay", _AUDIO_SCOPE_INPUT)


def _get_coreaudio_lib() -> ctypes.CDLL | None:
    global _COREAUDIO_LIB, _COREAUDIO_LOAD_FAILED
    if _COREAUDIO_LIB is not None:
        return _COREAUDIO_LIB
    if _COREAUDIO_LOAD_FAILED or sys.platform != "darwin":
        return None
    try:
        lib = ctypes.CDLL("/System/Library/Frameworks/CoreAudio.framework/CoreAudio")
        addr_ptr = ctypes.POINTER(_AudioObjectPropertyAddress)
        u32_ptr = ctypes.POINTER(ctypes.c_uint32)
        lib.AudioObjectGetPropertyDataSize.argtypes = [
            ctypes.c_uint32,
            addr_ptr,
            ctypes.c_uint32,
            ctypes.c_void_p,
            u32_ptr,
        ]
        lib.AudioObjectGetPropertyDataSize.restype = ctypes.c_int32
        lib.AudioObjectGetPropertyData.argtypes = [
            ctypes.c_uint32,
            addr_ptr,
            ctypes.c_uint32,
            ctypes.c_void_p,
            u32_ptr,
            ctypes.c_void_p,
        ]
        lib.AudioObjectGetPropertyData.restype = ctypes.c_int32
        lib.AudioObjectSetPropertyData.argtypes = [
            ctypes.c_uint32,
            addr_ptr,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
        ]
        lib.AudioObjectSetPropertyData.restype = ctypes.c_int32
        _COREAUDIO_LIB = lib
        return lib
    except OSError:
        _COREAUDIO_LOAD_FAILED = True
        return None


def _read_audio_scalar(
    lib: ctypes.CDLL,
    obj_id: int,
    addr: _AudioObjectPropertyAddress,
    ctype: type[ctypes.c_int32] | type[ctypes.c_uint32] = ctypes.c_uint32,
) -> int | None:
    val = ctype(0)
    size = ctypes.c_uint32(ctypes.sizeof(val))
    status = lib.AudioObjectGetPropertyData(
        obj_id, ctypes.byref(addr), 0, None, ctypes.byref(size), ctypes.byref(val)
    )
    return int(val.value) if status == 0 else None


def _audio_probe_result(
    *,
    supported: bool,
    running: bool = False,
    running_in: bool = False,
    running_out: bool = False,
) -> dict[str, bool]:
    return {
        "supported": supported,
        "running": running,
        "runningInput": running_in,
        "runningOutput": running_out,
    }


def probe_process_audio(pids: list[int]) -> dict[str, bool]:
    """Queries macOS CoreAudio process objects to check whether target PIDs have active audio I/O."""
    lib = _get_coreaudio_lib()
    if lib is None:
        return _audio_probe_result(supported=False)

    target_pids = {int(pid) for pid in pids if int(pid) > 0}
    size = ctypes.c_uint32(0)
    if (
        lib.AudioObjectGetPropertyDataSize(
            _AUDIO_SYSTEM_OBJECT,
            ctypes.byref(_AUDIO_ADDR_PROCESS_LIST),
            0,
            None,
            ctypes.byref(size),
        )
        != 0
    ):
        return _audio_probe_result(supported=False)

    if not target_pids or size.value == 0:
        return _audio_probe_result(supported=True)

    count = size.value // ctypes.sizeof(ctypes.c_uint32)
    obj_ids = (ctypes.c_uint32 * count)()
    if (
        lib.AudioObjectGetPropertyData(
            _AUDIO_SYSTEM_OBJECT,
            ctypes.byref(_AUDIO_ADDR_PROCESS_LIST),
            0,
            None,
            ctypes.byref(size),
            obj_ids,
        )
        != 0
    ):
        return _audio_probe_result(supported=False)

    running = running_in = running_out = False
    for obj_id in obj_ids:
        pid = _read_audio_scalar(lib, obj_id, _AUDIO_ADDR_PID, ctypes.c_int32)
        if pid is None or pid not in target_pids:
            continue
        running |= bool(_read_audio_scalar(lib, obj_id, _AUDIO_ADDR_IS_RUNNING))
        running_in |= bool(_read_audio_scalar(lib, obj_id, _AUDIO_ADDR_IS_RUNNING_INPUT))
        running_out |= bool(_read_audio_scalar(lib, obj_id, _AUDIO_ADDR_IS_RUNNING_OUTPUT))

    return _audio_probe_result(
        supported=True,
        running=running or running_in or running_out,
        running_in=running_in,
        running_out=running_out,
    )


def _has_input_channels(lib: ctypes.CDLL, device_id: int) -> bool:
    size = ctypes.c_uint32(0)
    if (
        lib.AudioObjectGetPropertyDataSize(
            device_id,
            ctypes.byref(_AUDIO_ADDR_STREAM_CFG_INPUT),
            0,
            None,
            ctypes.byref(size),
        )
        != 0
        or size.value < 4
    ):
        return False
    buf = (ctypes.c_ubyte * size.value)()
    if (
        lib.AudioObjectGetPropertyData(
            device_id,
            ctypes.byref(_AUDIO_ADDR_STREAM_CFG_INPUT),
            0,
            None,
            ctypes.byref(size),
            buf,
        )
        != 0
    ):
        return False
    raw = bytes(buf)
    num_buffers = int.from_bytes(raw[:4], "little")
    if num_buffers == 0:
        return False
    # AudioBufferList on 64-bit macOS: uint32 mNumberBuffers + 4-byte pad + AudioBuffer[n]
    # where each AudioBuffer starts with uint32 mNumberChannels (16 bytes per entry).
    if len(raw) >= 12:
        for i in range(num_buffers):
            off = 8 + i * 16
            if off + 4 <= len(raw) and int.from_bytes(raw[off : off + 4], "little") > 0:
                return True
        return False
    return True


def _select_builtin_input_override(
    default_input_id: int | None,
    devices: list[tuple[int, int | None, bool]],
) -> int | None:
    """Returns built-in input device ID only when the current default input is Bluetooth."""
    if not default_input_id:
        return None
    transport_by_id = {dev_id: transport for dev_id, transport, _ in devices}
    if transport_by_id.get(default_input_id) not in _BLUETOOTH_TRANSPORTS:
        return None
    for dev_id, transport, has_input in devices:
        if dev_id != default_input_id and transport == _TRANSPORT_BUILTIN and has_input:
            return dev_id
    return None


def ensure_non_bluetooth_input_device() -> dict[str, Any]:
    """Switches macOS default input from Bluetooth to built-in mic to avoid HFP downgrade."""
    lib = _get_coreaudio_lib()
    if lib is None:
        return {"switched": False}

    default_in = _read_audio_scalar(lib, _AUDIO_SYSTEM_OBJECT, _AUDIO_ADDR_DEFAULT_INPUT)
    if not default_in:
        return {"switched": False}

    size = ctypes.c_uint32(0)
    if (
        lib.AudioObjectGetPropertyDataSize(
            _AUDIO_SYSTEM_OBJECT,
            ctypes.byref(_AUDIO_ADDR_DEVICES),
            0,
            None,
            ctypes.byref(size),
        )
        != 0
        or size.value == 0
    ):
        return {"switched": False}

    count = size.value // ctypes.sizeof(ctypes.c_uint32)
    dev_ids = (ctypes.c_uint32 * count)()
    if (
        lib.AudioObjectGetPropertyData(
            _AUDIO_SYSTEM_OBJECT,
            ctypes.byref(_AUDIO_ADDR_DEVICES),
            0,
            None,
            ctypes.byref(size),
            dev_ids,
        )
        != 0
    ):
        return {"switched": False}

    devices = [
        (
            int(dev_id),
            _read_audio_scalar(lib, dev_id, _AUDIO_ADDR_TRANSPORT),
            _has_input_channels(lib, dev_id),
        )
        for dev_id in dev_ids
    ]
    target_id = _select_builtin_input_override(default_in, devices)
    if target_id is None:
        return {"switched": False}

    new_dev = ctypes.c_uint32(target_id)
    status = lib.AudioObjectSetPropertyData(
        _AUDIO_SYSTEM_OBJECT,
        ctypes.byref(_AUDIO_ADDR_DEFAULT_INPUT),
        0,
        None,
        ctypes.sizeof(new_dev),
        ctypes.byref(new_dev),
    )
    if status != 0:
        return {"switched": False, "error": f"CoreAudio status {status}"}
    return {
        "switched": True,
        "from_device_id": default_in,
        "to_device_id": target_id,
    }


def _attach_audio_probe(probe_data: dict[str, Any]) -> dict[str, Any]:
    apps = probe_data.get("apps") or []
    pids = [int(app["pid"]) for app in apps if isinstance(app, dict) and app.get("pid")]
    probe_data["audio"] = probe_process_audio(pids)
    return probe_data


def _resolve_app_bundle(binary: Path) -> Path | None:
    """Returns `<Name>.app` when `binary` resides at `<Name>.app/Contents/MacOS/<exe>`."""
    resolved = binary.resolve()
    parts = resolved.parts
    if len(parts) >= 4 and parts[-2] == "MacOS" and parts[-3] == "Contents" and parts[-4].endswith(".app"):
        return resolved.parents[2]
    return None


def _should_launch_via_open(binary: Path) -> Path | None:
    """Launch `.app` via LaunchServices (`open`) so macOS TCC attributes permissions to the app bundle."""
    if sys.platform != "darwin" or not OPEN_BIN.is_file():
        return None
    return _resolve_app_bundle(binary)


def _parse_stopped_event(stdout: str, stderr: str) -> dict[str, Any]:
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


def _extract_matching_pids(ps_output: str, binary: Path, output_dir: Path) -> list[int]:
    """Finds exact MeetScribeRecorder PIDs for `output_dir`, excluding `/usr/bin/open` wrappers."""
    bin_str = str(binary.resolve())
    marker = f"--output-dir {output_dir}"
    pids: list[int] = []
    for raw_line in ps_output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        pid_str, cmdline = parts
        if not pid_str.isdigit():
            continue
        if not (cmdline == bin_str or cmdline.startswith(bin_str + " ")):
            continue
        idx = cmdline.find(marker)
        if idx == -1:
            continue
        after_idx = idx + len(marker)
        if after_idx == len(cmdline) or cmdline[after_idx].isspace():
            pids.append(int(pid_str))
    return pids


def _find_recorder_pids(binary: Path, output_dir: Path) -> list[int]:
    if not PS_BIN.is_file():
        return []
    proc = subprocess.run(
        [str(PS_BIN), "-ax", "-o", "pid=,command="],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    if proc.returncode != 0:
        return []
    return _extract_matching_pids(proc.stdout, binary=binary, output_dir=output_dir)


def _signal_pids(pids: list[int], sig: int) -> None:
    for pid in pids:
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            pass


def _is_open_kevent_race(open_stderr: str, app_stderr: str) -> bool:
    """`open -W` can fail with ESRCH when a fast `.app` exits before kevent attaches."""
    return "kevent() failed: No such process" in (open_stderr or "") and not (app_stderr or "").strip()


def _read_probe_json_with_retry(out_path: Path, timeout_s: float = 0.5) -> dict[str, Any] | None:
    deadline = time.monotonic() + timeout_s
    while True:
        if out_path.is_file():
            raw = out_path.read_text(encoding="utf-8", errors="ignore").strip()
            if raw:
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict):
                        return parsed
                except json.JSONDecodeError:
                    pass
        if time.monotonic() >= deadline:
            return None
        time.sleep(0.05)


def run_probe(cfg: AppConfig) -> dict[str, Any]:
    binary = cfg.resolve_path(cfg.recorder.binary)
    if not binary.is_file():
        raise FileNotFoundError(
            f"未找到原生录屏程序: {binary}。请先运行 `make build` 编译。"
        )
    app_bundle = _should_launch_via_open(binary)
    if app_bundle is not None:
        with tempfile.TemporaryDirectory(prefix="meetscribe_probe_") as tmp:
            out_path = Path(tmp) / "probe.out.json"
            err_path = Path(tmp) / "probe.err.log"
            proc = subprocess.run(
                [
                    str(OPEN_BIN),
                    "-W",
                    "-n",
                    "-g",
                    "-a",
                    str(app_bundle),
                    "--stdout",
                    str(out_path),
                    "--stderr",
                    str(err_path),
                    "--args",
                    "probe",
                    "--bundle-id",
                    cfg.recorder.target_bundle_id,
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            stdout = out_path.read_text(encoding="utf-8", errors="ignore") if out_path.is_file() else ""
            stderr = err_path.read_text(encoding="utf-8", errors="ignore") if err_path.is_file() else ""
            if proc.returncode != 0:
                if _is_open_kevent_race(proc.stderr or "", stderr):
                    recovered = _read_probe_json_with_retry(out_path)
                    if recovered is not None:
                        return _attach_audio_probe(recovered)
                detail = (stderr or proc.stderr or "").strip() or f"exit code {proc.returncode}"
                raise RuntimeError(f"probe 启动失败: {detail}")
            if not stdout.strip():
                detail = (stderr or proc.stderr or "").strip() or "stdout 为空"
                raise RuntimeError(f"probe 输出为空: {detail}")
            return _attach_audio_probe(json.loads(stdout))

    proc = subprocess.run(
        [str(binary), "probe", "--bundle-id", cfg.recorder.target_bundle_id],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    return _attach_audio_probe(json.loads(proc.stdout))


class RecorderSession:
    def __init__(self, cfg: AppConfig, output_dir: Path, duration_s: float = 0.0) -> None:
        self.cfg = cfg
        self.output_dir = output_dir.resolve()
        self.duration_s = duration_s
        self.process: subprocess.Popen[str] | None = None
        self.started_event: dict[str, Any] | None = None
        self._via_open = False
        self.stdout_log = self.output_dir / "recorder.out.log"
        self.stderr_log = self.output_dir / "recorder.err.log"

    def build_recorder_args(self) -> list[str]:
        args = [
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
            args.append("--no-mic")
        if not self.cfg.recorder.record_video:
            args.append("--no-video")
        if self.cfg.recorder.target_app_audio_only:
            args.append("--target-app-audio-only")
        return args

    def build_command(self) -> list[str]:
        binary = self.cfg.resolve_path(self.cfg.recorder.binary)
        args = self.build_recorder_args()
        app_bundle = _should_launch_via_open(binary)
        if app_bundle is not None:
            return [
                str(OPEN_BIN),
                "-W",
                "-n",
                "-g",
                "-a",
                str(app_bundle),
                "--stdout",
                str(self.stdout_log),
                "--stderr",
                str(self.stderr_log),
                "--args",
                *args,
            ]
        return [str(binary), *args]

    def start(self) -> None:
        binary = self.cfg.resolve_path(self.cfg.recorder.binary)
        if not binary.is_file():
            raise FileNotFoundError(
                f"未找到原生录屏程序: {binary}。请先运行 `make build` 编译。"
            )
        if self.cfg.recorder.record_mic and self.cfg.recorder.prefer_builtin_mic_over_bluetooth:
            switch_info = ensure_non_bluetooth_input_device()
            if switch_info.get("switched"):
                print(
                    "[recorder] 检测到系统默认麦克风为蓝牙设备，已自动切回内置麦克风 "
                    f"(device {switch_info['from_device_id']} -> {switch_info['to_device_id']})",
                    flush=True,
                )
        self.output_dir.mkdir(parents=True, exist_ok=True)
        app_bundle = _should_launch_via_open(binary)
        self._via_open = app_bundle is not None
        if self._via_open:
            self.stdout_log.unlink(missing_ok=True)
            self.stderr_log.unlink(missing_ok=True)
        cmd = self.build_command()
        self.process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def _read_outputs(self, pipe_stdout: str, pipe_stderr: str) -> tuple[str, str]:
        if not self._via_open:
            return pipe_stdout or "", pipe_stderr or ""
        out_text = self.stdout_log.read_text(encoding="utf-8", errors="ignore") if self.stdout_log.is_file() else ""
        err_text = self.stderr_log.read_text(encoding="utf-8", errors="ignore") if self.stderr_log.is_file() else ""
        combined_err = "\n".join(part.strip() for part in (err_text, pipe_stderr) if part and part.strip())
        return out_text, combined_err

    def wait_until_stopped(self) -> dict[str, Any]:
        if self.process is None:
            return {}
        pipe_stdout, pipe_stderr = self.process.communicate()
        stdout, stderr = self._read_outputs(pipe_stdout, pipe_stderr)
        if self.process.returncode not in (0, None):
            err_msg = stderr.strip() or f"exit code {self.process.returncode}"
            raise RuntimeError(f"录屏进程异常退出: {err_msg}")
        return _parse_stopped_event(stdout, stderr)

    def stop(self, timeout_s: float = 20.0) -> dict[str, Any]:
        if self.process is None:
            return {}
        binary = self.cfg.resolve_path(self.cfg.recorder.binary)
        if self.process.poll() is None:
            if self._via_open:
                pids = _find_recorder_pids(binary, self.output_dir)
                if pids:
                    _signal_pids(pids, signal.SIGINT)
                else:
                    self.process.send_signal(signal.SIGINT)
                try:
                    pipe_stdout, pipe_stderr = self.process.communicate(timeout=timeout_s)
                except subprocess.TimeoutExpired:
                    pids = _find_recorder_pids(binary, self.output_dir)
                    _signal_pids(pids, signal.SIGTERM)
                    self.process.terminate()
                    pipe_stdout, pipe_stderr = self.process.communicate(timeout=5)
            else:
                self.process.send_signal(signal.SIGINT)
                try:
                    pipe_stdout, pipe_stderr = self.process.communicate(timeout=timeout_s)
                except subprocess.TimeoutExpired:
                    self.process.terminate()
                    pipe_stdout, pipe_stderr = self.process.communicate(timeout=5)
        else:
            pipe_stdout, pipe_stderr = self.process.communicate()

        stdout, stderr = self._read_outputs(pipe_stdout, pipe_stderr)
        return _parse_stopped_event(stdout, stderr)

    @property
    def is_running(self) -> bool:
        return self.process is not None and self.process.poll() is None
