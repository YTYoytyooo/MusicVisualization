"""Audit real, short, local outputs and deliberately inconsistent copies."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np

from tools.train_next_v2.v3_workbench.studio import pipeline, store
from tools.train_next_v2.v3_workbench.studio.paths import DATA_ROOT
from verify_render_tables import verify


@unittest.skipUnless(pipeline.ffmpeg_path(), 'local FFmpeg required')
class TableVerificationTests(unittest.TestCase):
    def setUp(self):
        parent = DATA_ROOT/'test-workbench'
        parent.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=parent)
        self.addCleanup(tmp.cleanup)
        tmp = Path(tmp.name)
        audio = tmp/'test.wav'
        samples = (np.sin(np.arange(8800)*2*np.pi*220/8000)*3200).astype('<i2')
        with wave.open(str(audio), 'wb') as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(8000)
            stream.writeframes(samples.tobytes())
        loader = patch('tools.train_next_v2.v3_workbench.feature_extraction.load_audio',
                       return_value=(samples.astype(float)/32768, 8000))
        loader.start()
        self.addCleanup(loader.stop)
        self.project = store.create_project(tmp/'works', 'table audit', audio, None, None,
            {'duration':1.1, 'tempo':120., 'beat_times':[0., .5, 1.]},
            systems={'b01':dict(values=[[.2,.3],[.1,.4],[.5,.6]], times_us=[0,500000,1000000],
                                mask=[[1,1],[0,1],[1,1]], model_sha256='fixture'),
                     'v2':dict(values=np.zeros((11,2)), step_us=100000, model_sha256='old')},
            source_system='b01', provenance={'kind':'synthetic'})
        self.options = {'width':320,'height':180,'fps':10,'start':.3,'end':.9}
        self.edits = [dict(id='manual', layer='emotion', field='valence', operation='interval_set',
                           start_us=500000, end_us=1000000, transition_in_us=0, transition_out_us=0, value=.25)]

    def test_saved_clip_is_audited_on_its_source_even_after_driver_switch(self):
        p = self.project
        rev = store.save_revision(p, 'r000000', self.edits)
        render = pipeline.render(p, rev['id'], self.options, iterations=4)
        folder = p/'renders'/render['id']
        store.save_revision(p, rev['id'], [], source_system='v2')
        inputs = {f:store.digest(f) for f in p.rglob('*') if f.is_file()}
        self.assertEqual(verify(folder), dict(render=render['id'], source='b01', revision=rev['id'],
            native_points=3, plan_rows=11, first_frame=3, frames=6, motion='legacy', smoothing=False))
        self.assertEqual(inputs, {f:store.digest(f) for f in p.rglob('*') if f.is_file()})
        with self.assertRaisesRegex(ValueError, 'renders'):
            verify(p)
        video = folder/'output.mp4'
        real_digest = store.digest

        def replace_after_hashing(file):
            result = real_digest(file)
            if file == video:
                video.write_bytes(video.read_bytes() + b'changed during verification')
            return result

        with patch.object(store, 'digest', side_effect=replace_after_hashing):
            with self.assertRaisesRegex(ValueError, 'changed during verification'):
                verify(folder)
        video.write_bytes(video.read_bytes() + b'changed')
        with self.assertRaisesRegex(ValueError, 'output.mp4'):
            verify(folder)

    def test_frozen_snapshot_masks_plans_and_revision_are_independently_checked(self):
        p = self.project
        snapshot = pipeline.create_preview_snapshot(p, 'r000000', self.edits, options=self.options,
            smoothing={'enabled':True, 'window_seconds':1.5}, motion={'engine':'flow-v1'})
        render = pipeline.render_preview(p, snapshot['id'])
        folder = p/'renders'/render['id']
        report = verify(folder)
        self.assertEqual(report['revision'],snapshot['id'])
        self.assertTrue(report['smoothing'])
        self.assertEqual(report['motion'], 'flow-v1')
        ledger = folder/'frame_values.csv'
        with ledger.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual((rows[2]['valence_raw'],rows[2]['arousal_raw_valid']), ('','True'))
        for key, value in [('revision','r000000'), ('frame_index','0'), ('time_us','0'),
                           ('valence_raw_valid','True'), ('valence_effective','0'),
                           ('visual_saturation','-1'), ('motion_mode','unknown'), ('audio_onset','-10')]:
            with self.subTest(key=key):
                with ledger.open('w',encoding='utf-8-sig',newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows([*rows[:2], dict(rows[2], **{key:value}), *rows[3:]])
                # Even a matching file digest cannot excuse inconsistent values.
                store.atomic_json(folder/'render.json', dict(render, csv_sha256=store.digest(ledger)))
                with self.assertRaisesRegex(ValueError,'frame 5'):
                    verify(folder)

    def test_plans_must_cover_entire_recording_and_match_the_frozen_edit(self):
        p = self.project
        rev = store.save_revision(p, 'r000000', self.edits)
        render = pipeline.render(p, rev['id'], self.options, iterations=4)
        folder = p/'renders'/render['id']
        table = folder/'predictions_effective.csv'
        lines = table.read_bytes().splitlines(keepends=True)
        for variant in (lines[:-1], lines+lines[-1:], [lines[0], b'0,0,0\n', *lines[2:]]):
            table.write_bytes(b''.join(variant))
            with self.assertRaises(ValueError):
                verify(folder)
        table.write_bytes(b''.join(lines))
        store.atomic_json(folder/'revision_snapshot.json', dict(rev, edits=[]))
        with self.assertRaisesRegex(ValueError,'Frozen revision'):
            verify(folder)
