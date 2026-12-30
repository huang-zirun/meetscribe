"""Command-line entry point for meetscribe."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

from .config import load_config
from .detector import evaluate_probe
from .pipeline import process_meeting, rename_speakers, summarize_meeting, transcribe_meeting
from .recorder import RecorderSession, run_probe
from .voiceprint import VoiceprintStore, enroll_from_meeting
from .watcher import run_watcher


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="meetscribe",
        description="macOS 本地会议自动录屏录音、说话人分离与 Markdown 纪要工具",
    )
    parser.add_argument("--config", type=Path, default=None, help="自定义 config.toml 路径")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("probe", help="探测腾讯会议进程、窗口与系统权限状态")

    p_rec = sub.add_parser("record", help="手动开始一次录屏 + 双轨录音（Ctrl+C 结束）")
    p_rec.add_argument("--output-dir", type=Path, default=None, help="指定输出目录")
    p_rec.add_argument("--duration", type=float, default=0.0, help="定时录制秒数（0 为手动结束）")
    p_rec.add_argument("--no-video", action="store_true", help="仅录制双轨音频")
    p_rec.add_argument("--no-mic", action="store_true", help="不录制麦克风")
    p_rec.add_argument("--process", action="store_true", help="录完后立即转写并生成纪要")

    sub.add_parser("watch", help="自动监听腾讯会议，入会开录、散会转写并出纪要")

    p_proc = sub.add_parser("process", help="对已录制目录执行转写 + 说话人分离 + 纪要生成")
    p_proc.add_argument("meeting_dir", type=Path, help="会议录制目录路径")

    p_tr = sub.add_parser("transcribe", help="仅执行离线转写与说话人分离")
    p_tr.add_argument("meeting_dir", type=Path, help="会议录制目录路径")

    p_sum = sub.add_parser("summarize", help="仅根据现有逐字稿重新生成会议纪要")
    p_sum.add_argument("meeting_dir", type=Path, help="会议录制目录路径")

    p_ren = sub.add_parser("rename-speakers", help="更新说话人姓名并重新生成逐字稿/纪要")
    p_ren.add_argument("meeting_dir", type=Path, help="会议录制目录路径")
    p_ren.add_argument(
        "--map",
        action="append",
        required=True,
        dest="mappings",
        help="格式 SPEAKER_1=导师（可重复指定）",
    )
    p_ren.add_argument("--no-resummarize", action="store_true", help="不重跑纪要总结")

    p_vp = sub.add_parser("enroll-voiceprint", help="从已转写会议中提取并保存本机声纹原型")
    p_vp.add_argument("meeting_dir", type=Path, help="已转写的会议录制目录路径")
    p_vp.add_argument(
        "--map",
        action="append",
        required=True,
        dest="mappings",
        help="格式 SPEAKER_0=姓名（可重复指定）",
    )
    p_vp.add_argument("--update", action="store_true", help="与已有同名声纹按样本数加权融合")

    sub.add_parser("list-voiceprints", help="查看当前本机声纹库")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(config_path=args.config)

    if args.command == "probe":
        probe_data = run_probe(cfg)
        detection = evaluate_probe(probe_data, cfg.detector)
        print(
            json.dumps(
                {
                    "detection": {
                        "active": detection.active,
                        "confidence": detection.confidence,
                        "reason": detection.reason,
                        "window_title": detection.window_title,
                        "meeting_id": detection.meeting_id,
                    },
                    "probe": probe_data,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.command == "record":
        if args.no_video:
            cfg.recorder.record_video = False
        if args.no_mic:
            cfg.recorder.record_mic = False
        out_dir = args.output_dir or (
            cfg.resolve_path(cfg.general.output_dir)
            / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        )
        out_dir = out_dir.resolve()
        meta = {
            "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "bundle_id": cfg.recorder.target_bundle_id,
            "mode": cfg.recorder.mode,
            "window_title": "",
        }
        session = RecorderSession(cfg, output_dir=out_dir, duration_s=args.duration)
        print(f"[record] 开始录制 -> {out_dir}（按 Ctrl+C 停止）", flush=True)
        session.start()
        try:
            if args.duration > 0:
                info = session.wait_until_stopped()
            else:
                info = session.wait_until_stopped()
        except KeyboardInterrupt:
            info = session.stop()
        meta["ended_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        meta["duration_s"] = info.get("elapsed_s", 0.0)
        (out_dir / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(info, ensure_ascii=False, indent=2))
        if args.process:
            outputs = process_meeting(out_dir, cfg)
            print(f"[process] 已生成: {outputs['minutes']}")
        return 0

    if args.command == "watch":
        return run_watcher(cfg)

    if args.command == "process":
        outputs = process_meeting(args.meeting_dir.resolve(), cfg)
        print(f"逐字稿: {outputs['transcript']}")
        print(f"会议纪要: {outputs['minutes']}")
        return 0

    if args.command == "transcribe":
        path = transcribe_meeting(args.meeting_dir.resolve(), cfg)
        print(f"逐字稿: {path}")
        return 0

    if args.command == "summarize":
        path = summarize_meeting(args.meeting_dir.resolve(), cfg)
        print(f"会议纪要: {path}")
        return 0

    if args.command == "rename-speakers":
        updates: dict[str, str] = {}
        for item in args.mappings:
            if "=" not in item:
                print(f"ERROR: 无效映射参数 {item!r}，应为 ID=姓名", file=sys.stderr)
                return 2
            key, val = item.split("=", 1)
            updates[key.strip()] = val.strip()
        out = rename_speakers(
            args.meeting_dir.resolve(),
            cfg,
            updates,
            resummarize=not args.no_resummarize,
        )
        print(f"已更新 -> {out}")
        return 0

    if args.command == "enroll-voiceprint":
        mappings: dict[str, str] = {}
        for item in args.mappings:
            if "=" not in item:
                print(f"ERROR: 无效映射参数 {item!r}，应为 ID=姓名", file=sys.stderr)
                return 2
            key, val = item.split("=", 1)
            mappings[key.strip()] = val.strip()
        results = enroll_from_meeting(
            args.meeting_dir.resolve(),
            cfg.asr,
            mappings,
            update=args.update,
        )
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0

    if args.command == "list-voiceprints":
        if not cfg.asr.voiceprint_dir.strip():
            print("[]")
            return 0
        store = VoiceprintStore(Path(cfg.asr.voiceprint_dir))
        print(json.dumps(store.list_speakers(), ensure_ascii=False, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
