from __future__ import annotations

import unittest

from meetscribe.config import DetectorConfig
from meetscribe.detector import MeetingStateMachine, evaluate_probe, extract_meeting_id


class DetectorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = DetectorConfig()

    def test_extract_meeting_id(self) -> None:
        self.assertEqual(extract_meeting_id("腾讯会议 - 337-938-212"), "337938212")
        self.assertEqual(extract_meeting_id("组会 123 456 7890"), "1234567890")
        self.assertEqual(extract_meeting_id("设置"), "")

    def test_app_not_running(self) -> None:
        res = evaluate_probe({"apps": [], "windows": []}, self.cfg)
        self.assertFalse(res.active)
        self.assertEqual(res.reason, "app_not_running")

    def test_ignores_schedule_and_settings_windows(self) -> None:
        probe = {
            "apps": [{"bundleId": "com.tencent.meeting", "pid": 123}],
            "windows": [
                {"layer": 0, "width": 900, "height": 640, "title": "日程"},
                {"layer": 0, "width": 800, "height": 600, "title": "设置"},
                {"layer": 0, "width": 260, "height": 80, "title": "会议中"},
            ],
        }
        res = evaluate_probe(probe, self.cfg)
        self.assertFalse(res.active)

    def test_matches_meeting_window_with_id(self) -> None:
        probe = {
            "apps": [{"bundleId": "com.tencent.meeting", "pid": 123}],
            "windows": [
                {"layer": 0, "width": 1280, "height": 800, "title": "腾讯会议 - 337-938-212"}
            ],
        }
        res = evaluate_probe(probe, self.cfg)
        self.assertTrue(res.active)
        self.assertEqual(res.confidence, "high")
        self.assertEqual(res.meeting_id, "337938212")

    def test_ignores_hidden_idle_tencent_meeting_windows(self) -> None:
        # Real window snapshot from TencentMeeting 3.50.0 when idle in background
        probe = {
            "apps": [{"bundleId": "com.tencent.meeting", "pid": 9509}],
            "windows": [
                {"layer": 0, "width": 840, "height": 547, "title": "", "isOnScreen": False},
                {"layer": 0, "width": 1280, "height": 720, "title": "TencentMeeting", "isOnScreen": False},
                {"layer": 0, "width": 720, "height": 480, "title": "腾讯会议", "isOnScreen": False},
                {"layer": 0, "width": 1280, "height": 720, "title": "TencentMeeting", "isOnScreen": True},
            ],
        }
        res = evaluate_probe(probe, self.cfg)
        self.assertFalse(res.active)

    def test_matches_untitled_active_meeting_window_from_tencent_meeting_350(self) -> None:
        # Real window snapshot from TencentMeeting 3.50.0 while inside an active meeting
        probe = {
            "apps": [{"bundleId": "com.tencent.meeting", "pid": 68671}],
            "windows": [
                {"layer": 0, "width": 1020, "height": 674, "title": "", "isOnScreen": False},
                {"layer": 0, "width": 1399, "height": 674, "title": "", "isOnScreen": True},
                {"layer": 0, "width": 1280, "height": 720, "title": "TencentMeeting", "isOnScreen": False},
                {"layer": 0, "width": 720, "height": 480, "title": "腾讯会议", "isOnScreen": True},
            ],
        }
        res = evaluate_probe(probe, self.cfg)
        self.assertTrue(res.active)
        self.assertEqual(res.confidence, "medium")
        self.assertEqual(res.reason, "large_untitled_meeting_window")

    def test_ignores_scheduled_meeting_invite_popup(self) -> None:
        # Real false-trigger pattern: scheduling a meeting opens an invite/details card
        # titled "会议号：123 456 789" while no meeting room audio is active.
        probe_without_audio = {
            "apps": [{"bundleId": "com.tencent.meeting", "pid": 56492}],
            "windows": [
                {"layer": 0, "width": 660, "height": 500, "title": "会议号：123 456 789", "isOnScreen": True},
                {"layer": 0, "width": 720, "height": 480, "title": "腾讯会议", "isOnScreen": True},
            ],
        }
        res = evaluate_probe(probe_without_audio, self.cfg)
        self.assertFalse(res.active)

        # Even if ignore keywords were customized to omit "会议号：", a bare meeting ID
        # in the window title must not promote an invite popup to a high-confidence match.
        cfg_no_ignore = DetectorConfig(ignore_title_keywords=[], require_audio_active=False)
        res2 = evaluate_probe(
            {
                "apps": [{"bundleId": "com.tencent.meeting", "pid": 56492}],
                "windows": [
                    {"layer": 0, "width": 660, "height": 500, "title": "会议号：123 456 789", "isOnScreen": True},
                ],
            },
            cfg_no_ignore,
        )
        self.assertFalse(res2.active)

    def test_requires_audio_active_when_supported(self) -> None:
        base_windows = [
            {"layer": 0, "width": 1399, "height": 674, "title": "", "isOnScreen": True},
            {"layer": 0, "width": 720, "height": 480, "title": "腾讯会议", "isOnScreen": True},
        ]
        probe_idle_audio = {
            "apps": [{"bundleId": "com.tencent.meeting", "pid": 56492}],
            "windows": base_windows,
            "audio": {
                "supported": True,
                "running": False,
                "runningInput": False,
                "runningOutput": False,
            },
        }
        res_idle = evaluate_probe(probe_idle_audio, self.cfg)
        self.assertFalse(res_idle.active)
        self.assertEqual(res_idle.reason, "audio_inactive")

        probe_active_audio = {
            **probe_idle_audio,
            "audio": {
                "supported": True,
                "running": True,
                "runningInput": True,
                "runningOutput": True,
            },
        }
        res_active = evaluate_probe(probe_active_audio, self.cfg)
        self.assertTrue(res_active.active)
        self.assertEqual(res_active.reason, "large_untitled_meeting_window")

        # Explicit opt-out or unsupported platform falls back to window-only detection
        cfg_opt_out = DetectorConfig(require_audio_active=False)
        self.assertTrue(evaluate_probe(probe_idle_audio, cfg_opt_out).active)

        probe_unsupported = {
            **probe_idle_audio,
            "audio": {
                "supported": False,
                "running": False,
                "runningInput": False,
                "runningOutput": False,
            },
        }
        self.assertTrue(evaluate_probe(probe_unsupported, self.cfg).active)

    def test_app_trigger_mode(self) -> None:
        cfg = DetectorConfig(trigger_mode="app")
        probe = {
            "apps": [{"bundleId": "com.tencent.meeting", "pid": 123}],
            "windows": [{"layer": 0, "width": 400, "height": 300, "title": "腾讯会议"}],
        }
        res = evaluate_probe(probe, cfg)
        self.assertTrue(res.active)
        self.assertEqual(res.reason, "app_running")

    def test_state_machine_debounce_and_grace(self) -> None:
        sm = MeetingStateMachine(start_debounce_s=5.0, stop_grace_s=15.0)
        active = evaluate_probe(
            {
                "apps": [{"bundleId": "com.tencent.meeting", "pid": 1}],
                "windows": [{"layer": 0, "width": 1000, "height": 700, "title": "会议中"}],
            },
            self.cfg,
        )
        inactive = evaluate_probe({"apps": [], "windows": []}, self.cfg)

        self.assertEqual(sm.update(active, 0.0), "none")
        self.assertEqual(sm.update(active, 4.9), "none")
        self.assertEqual(sm.update(active, 5.0), "start")
        # Brief drop should NOT stop
        self.assertEqual(sm.update(inactive, 10.0), "none")
        self.assertEqual(sm.update(inactive, 20.0), "none")
        # Re-appearing resets grace timer
        self.assertEqual(sm.update(active, 21.0), "none")
        self.assertEqual(sm.update(inactive, 25.0), "none")
        self.assertEqual(sm.update(inactive, 39.9), "none")
        self.assertEqual(sm.update(inactive, 40.0), "stop")


if __name__ == "__main__":
    unittest.main()
