from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meetscribe.config import AppConfig
from meetscribe.recorder import (
    RecorderSession,
    _extract_matching_pids,
    _parse_stopped_event,
    _resolve_app_bundle,
)


class RecorderHelperTests(unittest.TestCase):
    def test_resolve_app_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = Path(tmp) / "MeetScribe.app"
            exe = app / "Contents" / "MacOS" / "MeetScribeRecorder"
            exe.parent.mkdir(parents=True)
            exe.write_text("", encoding="utf-8")
            self.assertEqual(_resolve_app_bundle(exe), app.resolve())

            plain = Path(tmp) / "MeetScribeRecorder"
            plain.write_text("", encoding="utf-8")
            self.assertIsNone(_resolve_app_bundle(plain))

    def test_extract_matching_pids_excludes_open_and_prefix_match(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "MeetScribe.app" / "Contents" / "MacOS" / "MeetScribeRecorder"
            exe.parent.mkdir(parents=True)
            exe.write_text("", encoding="utf-8")
            target_dir = (Path(tmp) / "rec_1").resolve()
            other_dir = (Path(tmp) / "rec_10").resolve()
            ps_out = "\n".join(
                [
                    f"100 /usr/bin/open -W -n -g -a {exe.parents[2]} --args record --output-dir {target_dir}",
                    f"101 {exe.resolve()} record --output-dir {other_dir} --fps 10",
                    f"102 {exe.resolve()} record --output-dir {target_dir} --fps 10",
                    f"103 {exe.resolve()} record --output-dir {target_dir}",
                ]
            )
            self.assertEqual(_extract_matching_pids(ps_out, exe, target_dir), [102, 103])

    def test_parse_stopped_event_and_warnings(self) -> None:
        stdout = "\n".join(
            [
                '{"event":"started","fps":10}',
                '{"event":"stopped","elapsed_s":4.2,"video_frames":40}',
            ]
        )
        info = _parse_stopped_event(stdout, "WARN: sample warning\n")
        self.assertEqual(info["event"], "stopped")
        self.assertEqual(info["elapsed_s"], 4.2)
        self.assertEqual(info["warnings"], "WARN: sample warning")

    def test_build_command_uses_open_for_app_bundle_on_darwin(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / "build" / "MeetScribe.app" / "Contents" / "MacOS" / "MeetScribeRecorder"
            exe.parent.mkdir(parents=True)
            exe.write_text("", encoding="utf-8")
            cfg = AppConfig(root_dir=root)
            session = RecorderSession(cfg, output_dir=root / "recordings" / "s1", duration_s=3)
            cmd = session.build_command()
            if sys.platform == "darwin" and Path("/usr/bin/open").is_file():
                self.assertEqual(cmd[0], "/usr/bin/open")
                self.assertIn("--args", cmd)
                self.assertIn("--stdout", cmd)
                self.assertIn("--stderr", cmd)
            else:
                self.assertEqual(Path(cmd[0]), exe)


if __name__ == "__main__":
    unittest.main()
