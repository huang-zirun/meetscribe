from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from meetscribe.config import load_config
from meetscribe.markdown import TranscriptSegment
from meetscribe.pipeline import process_meeting, rename_speakers
from meetscribe.summarize import render_offline_draft


class FakeBackend:
    def transcribe_track(
        self,
        wav_path: Path,
        source: str,
        diarize: bool,
        self_name: str,
    ) -> list[TranscriptSegment]:
        if source == "remote":
            return [
                TranscriptSegment(1000, 5000, "SPEAKER_0", "SPEAKER_0", "今天主要看开题报告的实验设计。", "remote"),
                TranscriptSegment(12000, 16000, "SPEAKER_1", "SPEAKER_1", "建议把基线对比再补两组。", "remote"),
            ]
        return [
            TranscriptSegment(6000, 11000, "SELF", self_name, "收到，这周我先跑完消融实验。", "mic"),
        ]


class PipelineAndConfigTests(unittest.TestCase):
    def test_load_example_config(self) -> None:
        root = Path(__file__).resolve().parents[1]
        cfg = load_config(config_path=root / "config.example.toml", root_dir=root)
        self.assertEqual(cfg.recorder.target_bundle_id, "com.tencent.meeting")
        self.assertEqual(cfg.asr.engine, "paraformer")
        self.assertFalse(cfg.llm.enabled)

    def test_end_to_end_pipeline_and_rename(self) -> None:
        root = Path(__file__).resolve().parents[1]
        cfg = load_config(config_path=root / "config.example.toml", root_dir=root)
        cfg.general.self_name = "场爷"

        with tempfile.TemporaryDirectory() as tmp:
            meeting_dir = Path(tmp) / "2026-12-28_21-00-00"
            meeting_dir.mkdir(parents=True)
            (meeting_dir / "remote.wav").write_bytes(b"\x00" * 100)
            (meeting_dir / "mic.wav").write_bytes(b"\x00" * 100)
            (meeting_dir / "meta.json").write_text(
                json.dumps({"started_at": "2026-12-28 21:00:00", "window_title": "开题组会"}, ensure_ascii=False),
                encoding="utf-8",
            )

            outputs = process_meeting(meeting_dir, cfg, backend=FakeBackend())
            self.assertTrue(outputs["transcript"].is_file())
            self.assertTrue(outputs["minutes"].is_file())
            self.assertTrue((meeting_dir / "speakers.json").is_file())
            self.assertTrue((meeting_dir / "minutes_prompt.md").is_file())

            tr_text = outputs["transcript"].read_text(encoding="utf-8")
            self.assertIn("说话人 1", tr_text)
            self.assertIn("说话人 2", tr_text)
            self.assertIn("场爷", tr_text)

            rename_speakers(
                meeting_dir,
                cfg,
                {"SPEAKER_0": "导师", "SPEAKER_1": "师兄"},
                resummarize=True,
            )
            tr_after = (meeting_dir / "transcript.md").read_text(encoding="utf-8")
            min_after = (meeting_dir / "minutes.md").read_text(encoding="utf-8")
            self.assertIn("导师", tr_after)
            self.assertIn("师兄", tr_after)
            self.assertIn("导师", min_after)

    def test_offline_draft_renders_stats(self) -> None:
        segs = [
            TranscriptSegment(0, 3000, "SELF", "我", "测试内容", "mic"),
        ]
        draft = render_offline_draft(segs, {"started_at": "2026-12-28"}, {"SELF": "我"})
        self.assertIn("| 我 | 1 | 00:00:03 | 4 |", draft)


if __name__ == "__main__":
    unittest.main()
