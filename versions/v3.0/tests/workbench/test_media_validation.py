"""Publication requires readable pictures and sound on a common clock."""
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tools.train_next_v2.v3_workbench.studio import media_check, pipeline
from tools.train_next_v2.v3_workbench.studio.paths import DATA_ROOT


SETTINGS = {"width": 320, "height": 180, "fps": 30}
REPORT = """#software: Lavf
#tb 0: 1/30
#media_type 0: video
#dimensions 0: 320x180
#tb 1: 1/44100
#media_type 1: audio
#sample_rate 1: 44100
0, 0, 0, 1, 400, 0x00000000
1, 0, 0, 1024, 2048, 0x00000000
1, 1024, 1024, 1024, 2048, 0x00000000
0, 1, 1, 1, 400, 0x00000000
1, 2048, 2048, 1024, 2048, 0x00000000
"""


class MediaValidationTests(unittest.TestCase):
    def test_decode_counts_samples_not_packets_and_accepts_tail_padding(self):
        result = media_check.decode_summary(REPORT.splitlines(), SETTINGS, 2)
        self.assertEqual(result['frames'], 2)
        self.assertEqual(result['audio_samples'], 3072)
        self.assertEqual(result['sample_rate'], 44100)

    def test_missing_samples_wrong_dimensions_and_discontinuous_timestamps_fail(self):
        for issue in [
                "", "garbage", REPORT.replace("320x180", "640x360"),
                REPORT.replace("1/30", "1/25"), REPORT.replace("1/44100", "1/48000"),
                REPORT.replace("0, 1, 1,", "0, 1, 0,"),
                REPORT.replace("1, 2048, 2048,", "1, 2048, 3072,"),
                REPORT.replace("1, 1, 1, 400", "1, 1, 1, 0"),
                REPORT.rsplit("1, 2048", 1)[0],
                REPORT + "1, 3072, 3072, 1024, 2048, 0x00000000\n",
                REPORT + "0, 2, 2, 1, 400, 0x00000000\n"]:
            with self.subTest(report=issue), self.assertRaises(ValueError):
                media_check.decode_summary(issue.splitlines(), SETTINGS, 2)

    def test_cancel_during_decode_terminates_and_reaps_process(self):
        with patch.object(subprocess, 'Popen') as launch:
            proc = launch.return_value.__enter__.return_value
            proc.wait.side_effect = [subprocess.TimeoutExpired("ffmpeg", .5), 1]
            proc.poll.return_value = None

            def stop():
                raise pipeline.Cancelled("test")

            with self.assertRaises(pipeline.Cancelled):
                media_check.wait_for_media(["ffmpeg"], None, None, stop)
            proc.terminate.assert_called_once()
            self.assertEqual(proc.wait.call_count, 2)
            launch.return_value.__exit__.assert_called_once()

    @unittest.skipUnless(pipeline.ffmpeg_path(), "real local FFmpeg required")
    def test_full_decode_rejects_corrupt_muted_truncated_and_wrong_length_media(self):
        base = DATA_ROOT / 'test-workbench'
        base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as temp:
            path = Path(temp) / 'test.pending.mp4'
            ff = pipeline.ffmpeg_path()

            def build(audio_duration):
                cmd = [ff, '-nostdin', '-v', 'error', '-y', '-f', 'lavfi',
                       '-i', 'color=black:s=320x180:r=30:d=0.5']
                if audio_duration:
                    cmd += ['-f', 'lavfi', '-i', f'anullsrc=r=44100:cl=mono:d={audio_duration}', '-c:a', 'aac']
                subprocess.run([*cmd, '-c:v', 'libx264', str(path)], timeout=20, check=True)

            def verify(n=15):
                return media_check.verify_mp4(ff, path, SETTINGS, n, lambda *_: None)

            build(.5)
            self.assertEqual(verify()["frames"], 15)
            with self.assertRaisesRegex(ValueError, "帧数"):
                verify(16)
            path.write_bytes(path.read_bytes()[:100])
            with self.assertRaisesRegex(RuntimeError, "解码失败"):
                verify()
            build(None)
            with self.assertRaisesRegex(RuntimeError, "解码失败"):
                verify()
            build(.1)
            with self.assertRaisesRegex(ValueError, "音轨与视频"):
                verify()
