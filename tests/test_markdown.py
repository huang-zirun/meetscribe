from __future__ import annotations

import unittest

from meetscribe.markdown import (
    TranscriptSegment,
    apply_speaker_map,
    build_default_speaker_map,
    compute_speaker_stats,
    format_timestamp,
    merge_and_coalesce,
    render_transcript_markdown,
)


class MarkdownTests(unittest.TestCase):
    def test_format_timestamp(self) -> None:
        self.assertEqual(format_timestamp(0), "00:00:00")
        self.assertEqual(format_timestamp(83_500), "00:01:23")
        self.assertEqual(format_timestamp(3_725_000), "01:02:05")

    def test_merge_coalesce_and_speaker_map(self) -> None:
        raw = [
            TranscriptSegment(0, 2000, "SPEAKER_0", "SPEAKER_0", "大家好，", "remote"),
            TranscriptSegment(2800, 5000, "SPEAKER_0", "SPEAKER_0", "开始组会。", "remote"),
            TranscriptSegment(6000, 9000, "SELF", "我", "老师好，我先汇报进度。", "mic"),
            TranscriptSegment(10000, 14000, "SPEAKER_1", "SPEAKER_1", "好的，你共享屏幕。", "remote"),
        ]
        merged = merge_and_coalesce(raw, merge_gap_ms=2500)
        self.assertEqual(len(merged), 3)
        self.assertEqual(merged[0].text, "大家好，开始组会。")
        self.assertEqual(merged[0].end_ms, 5000)

        spk_map = build_default_speaker_map(merged, self_name="场爷", speaker_prefix="说话人 ")
        self.assertEqual(spk_map["SELF"], "场爷")
        self.assertEqual(spk_map["SPEAKER_0"], "说话人 1")
        self.assertEqual(spk_map["SPEAKER_1"], "说话人 2")

        labeled = apply_speaker_map(merged, spk_map)
        stats = compute_speaker_stats(labeled)
        self.assertEqual(stats[0]["speaker_id"], "SPEAKER_0")
        md = render_transcript_markdown(labeled, {"started_at": "2026-12-28 21:00:00"}, spk_map)
        self.assertIn("**[00:00:00] 说话人 1**：大家好，开始组会。", md)
        self.assertIn("**[00:00:06] 场爷**：老师好，我先汇报进度。", md)


if __name__ == "__main__":
    unittest.main()
