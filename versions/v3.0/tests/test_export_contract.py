"""Export validation contracts; real media encoding is a separate root-run check."""
import unittest
from unittest.mock import patch

from tools.train_next_v2.v3_studio import render, store
from support_v3 import StudioFixture


class ExportContractTests(unittest.TestCase):
    def setUp(self):
        f = self.fixture = StudioFixture()
        self.addCleanup(f.close)
        # The research preview looks for an encoder relative to ROOT. Keep
        # this check independent of the developer's installed V2 runtime.
        f.stack.enter_context(patch.object(store, 'ROOT', f.root))
        f.result['audio']['path'] = f.audio.relative_to(f.root).as_posix()
        f.project['audio']['path'] = f.result['audio']['path']
        store.atomic(f.project_dir / 'project.json', f.project)
        f.write_result()
        self.encoder = f.root / 'versions/v2.0/.runtime/bin/ffmpeg.exe'

    def mark_encoder_present(self):
        self.encoder.parent.mkdir(parents=True)
        self.encoder.touch()

    def test_missing_encoder_rejected_before_process_start(self):
        f = self.fixture
        with patch.object(render.subprocess, 'Popen') as spawn:
            with self.assertRaisesRegex(FileNotFoundError, 'FFmpeg is unavailable'):
                render.export(f.project_id, 0., 0., 1.)
            spawn.assert_not_called()
        self.assertFalse((f.project_dir / 'exports/latest.json').exists())

    def test_invalid_export_range_rejected_before_any_encoder_process(self):
        f = self.fixture
        original = store.digest(f.project_dir / 'analysis/result.json')
        for start, end in ((-1., 1.), (0., 3.), (1., 1.), (True, 1.), (0., float('nan'))):
            with self.subTest(start=start, end=end), patch.object(render.subprocess, 'Popen') as spawn:
                with self.assertRaises(ValueError):
                    render.export(f.project_id, 0., start, end)
                spawn.assert_not_called()
        self.assertEqual(store.digest(f.project_dir / 'analysis/result.json'), original)
        self.assertFalse((f.project_dir / 'exports/latest.json').exists())

    def test_changed_source_audio_cannot_be_exported_against_stale_predictions(self):
        f = self.fixture
        self.mark_encoder_present()
        f.audio.write_bytes(b'same path, different audio')
        with patch.object(render.subprocess, 'Popen') as spawn:
            with self.assertRaisesRegex(ValueError, 'Audio identity changed'):
                render.export(f.project_id, 0., 0., 1.)
            spawn.assert_not_called()
        self.assertFalse((f.project_dir / 'exports/latest.json').exists())

    def test_failed_encoder_never_publishes_a_completed_export(self):
        f = self.fixture
        self.mark_encoder_present()
        original = store.digest(f.project_dir / 'analysis/result.json')
        failure = OSError('synthetic encoder launch failure')
        with patch.object(render.subprocess, 'Popen', side_effect=failure) as spawn:
            with self.assertRaisesRegex(OSError, 'synthetic encoder launch failure'):
                render.export(f.project_id, 0., 0., 1.)
            spawn.assert_called_once()
            self.assertEqual(spawn.call_args.args[0][0], str(self.encoder))
        self.assertFalse((f.project_dir / 'exports/latest.json').exists())
        self.assertEqual(list((f.project_dir / 'exports').glob('e-*/export.json')), [])
        self.assertEqual(store.digest(f.project_dir / 'analysis/result.json'), original)


if __name__ == '__main__':
    unittest.main()
