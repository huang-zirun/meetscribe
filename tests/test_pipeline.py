from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from meetscribe.config import LLMConfig, load_config
from meetscribe.markdown import TranscriptSegment
from meetscribe.pipeline import process_meeting, rename_speakers
from meetscribe.summarize import call_agy_cli, render_offline_draft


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
        self.assertEqual(cfg.asr.engine, "qwen3-campp")
        self.assertEqual(cfg.asr.qwen3_model, "~/.cache/meetscribe/models/Qwen3-ASR-1.7B-mlx")
        self.assertEqual(cfg.llm.backend, "auto")
        self.assertEqual(cfg.llm.agy_model, "gemini-helium-medium")
        self.assertTrue(cfg.llm.enabled)

    def test_call_agy_cli_parses_json_response(self) -> None:
        from unittest.mock import MagicMock, patch

        cfg = LLMConfig(backend="agy", agy_binary="/usr/bin/true", agy_model="gemini-helium-medium")
        fake_proc = MagicMock(
            returncode=0,
            stdout=json.dumps({"status": "SUCCESS", "response": "# 测试纪要\n\n完成\n"}, ensure_ascii=False),
            stderr="",
        )
        with patch("meetscribe.summarize.resolve_agy_binary", return_value=Path("/usr/bin/true")), \
             patch("meetscribe.summarize.subprocess.run", return_value=fake_proc) as run_mock:
            out = call_agy_cli(cfg, "**[00:00:00] 我**：测试", {"started_at": "2026-12-28"})

        self.assertIn("# 测试纪要", out)
        called_cmd = run_mock.call_args.args[0]
        self.assertIn("--model", called_cmd)
        self.assertIn("gemini-helium-medium", called_cmd)
        self.assertIn("--disable-slash-commands", called_cmd)
        self.assertIn("--output-format", called_cmd)
        self.assertIn("json", called_cmd)

    def test_qwen3_helpers_slice_and_group(self) -> None:
        import wave
        from meetscribe.transcribe import build_qwen3_context, group_speaker_turns, slice_wav_segment

        self.assertEqual(
            build_qwen3_context("贝叶斯归因 Berniker"),
            "Vocabulary and key terms: 贝叶斯归因 Berniker.",
        )
        self.assertIsNone(build_qwen3_context("   "))

        turns = [
            TranscriptSegment(0, 10000, "SPEAKER_0", "SPEAKER_0", "a", "remote"),
            TranscriptSegment(11000, 22000, "SPEAKER_0", "SPEAKER_0", "b", "remote"),
            TranscriptSegment(23000, 35000, "SPEAKER_0", "SPEAKER_0", "c", "remote"),
        ]
        grouped = group_speaker_turns(turns, merge_gap_ms=2500, max_chunk_ms=25000)
        self.assertEqual(len(grouped), 2)
        self.assertEqual((grouped[0].start_ms, grouped[0].end_ms), (0, 22000))
        self.assertEqual((grouped[1].start_ms, grouped[1].end_ms), (23000, 35000))

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src.wav"
            dst = Path(tmp) / "dst.wav"
            with wave.open(str(src), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"\x00\x00" * 32000)  # 2.0s
            dur = slice_wav_segment(src, dst, start_ms=500, end_ms=1000, pad_ms=100)
            self.assertAlmostEqual(dur, 0.7, places=2)

    def test_end_to_end_pipeline_and_rename(self) -> None:
        root = Path(__file__).resolve().parents[1]
        cfg = load_config(config_path=root / "config.example.toml", root_dir=root)
        cfg.general.self_name = "场爷"
        cfg.llm.backend = "none"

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
            prompt_text = (meeting_dir / "minutes_prompt.md").read_text(encoding="utf-8")
            self.assertIn("**会议摘要**", prompt_text)
            self.assertIn("待办事项", prompt_text)
            self.assertIn("分时段过程复盘", prompt_text)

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
