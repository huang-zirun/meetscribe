from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meetscribe.markdown import TranscriptSegment
from meetscribe.voiceprint import (
    compute_robust_centroid,
    cosine_similarity,
    match_speaker_embeddings,
    select_clean_segments,
)


class VoiceprintTests(unittest.TestCase):
    def test_compute_robust_centroid_rejects_outlier(self) -> None:
        clean = [
            [1.0, 0.02, 0.0, 0.0],
            [0.99, -0.01, 0.0, 0.0],
            [1.0, 0.0, 0.01, 0.0],
        ]
        outlier = [0.0, 1.0, 0.0, 0.0]
        centroid, kept = compute_robust_centroid(clean + [outlier], min_sim_to_median=0.5)
        self.assertEqual(kept, 3)
        self.assertGreater(cosine_similarity(centroid, [1.0, 0.0, 0.0, 0.0]), 0.99)

    def test_match_speaker_embeddings_one_to_one_and_margin(self) -> None:
        known = {
            "alice": ("小明", [1.0, 0.0, 0.0]),
            "bob": ("小红", [0.0, 1.0, 0.0]),
        }
        clusters = {
            "SPEAKER_0": [0.95, 0.05, 0.0],
            "SPEAKER_1": [0.08, 0.92, 0.0],
            "SPEAKER_2": [0.0, 0.0, 1.0],
        }
        matched, diag = match_speaker_embeddings(clusters, known, threshold=0.55, margin=0.08)
        self.assertEqual(matched, {"SPEAKER_0": "小明", "SPEAKER_1": "小红"})
        self.assertEqual(diag["SPEAKER_2"]["status"], "unmatched")

        ambiguous_known = {
            "a": ("甲", [1.0, 0.0]),
            "b": ("乙", [0.98, 0.2]),
        }
        amb_matched, amb_diag = match_speaker_embeddings(
            {"SPEAKER_0": [0.99, 0.1]},
            ambiguous_known,
            threshold=0.55,
            margin=0.08,
        )
        self.assertEqual(amb_matched, {})
        self.assertEqual(amb_diag["SPEAKER_0"]["status"], "ambiguous")

    def test_select_clean_segments_ignores_other_track_overlap(self) -> None:
        segs = [
            TranscriptSegment(0, 6000, "SELF", "我", "外放串音", "mic"),
            TranscriptSegment(1000, 5000, "SPEAKER_0", "甲", "干净远程片段", "remote"),
            TranscriptSegment(4900, 9000, "SPEAKER_1", "乙", "和甲重叠", "remote"),
            TranscriptSegment(12000, 28000, "SPEAKER_0", "甲", "很长的干净片段", "remote"),
        ]
        spans = select_clean_segments(segs, speaker_id="SPEAKER_0", source="remote", max_clip_ms=10000)
        self.assertEqual(spans, [(15000, 25000)])


if __name__ == "__main__":
    unittest.main()
