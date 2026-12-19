"""Optional browser regression against a disposable loopback workbench."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
from unittest.mock import patch
import wave

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from tools.train_next_v2.v3_workbench.studio import server, store


def fixture(root, name='Browser regression', seconds=12):
    audio = root / f'source-{seconds}.wav'
    count = seconds * 2
    with wave.open(str(audio), 'wb') as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(8000)
        stream.writeframes(np.zeros(8000 * seconds, dtype='<i2').tobytes())
    mask = np.ones((count, 2), dtype=bool)
    mask[3, 0] = False
    project = store.create_project(
        root / 'works', name, audio, None, None,
        {'duration': float(seconds), 'tempo': 120., 'beat_times': (np.arange(count) * .5).tolist()},
        systems={'b01': dict(values=np.tile([.1, .2], (count, 1)), mask=mask,
                             times_us=np.arange(count) * 500000, step_us=500000,
                             model_sha256='fixture')},
        source_system='b01', provenance={'kind': 'synthetic'})
    if name == 'Browser regression':
        # Only the first disposable project has read-only reference tracks.
        reference = project / 'analysis/legacy.npz'
        np.savez_compressed(reference, values=np.tile([0.,0.,.35,-.15,.6], (count,1)))
        acoustic = project / 'analysis/acoustic.json'
        store.atomic_json(acoustic, {'acoustic': {
            'times_us': (np.arange(count) * 500000).tolist(), 'rms_dbfs': [-12.] * count,
            'spectral_centroid_hz': [800.] * count, 'rms_amplitude': [.25] * count}})
        metadata = store.read_json(project/'project.json')
        metadata['provenance'].update(
            legacy_reference_file='analysis/legacy.npz', legacy_reference_sha256=store.digest(reference),
            legacy_reference_step_us=500000, frozen_result_file='analysis/acoustic.json',
            source_result_sha256=store.digest(acoustic))
        store.atomic_json(project/'project.json',metadata)
    return project


def check_revisions(project):
    # Inspect saved revisions through the store, independently of browser state.
    if store.load_revision(project)['id'] != 'r000002':
        raise AssertionError('Expected two successful writes')
    for index, expected in [(1, .34), (2, -.23)]:
        revision = store.load_revision(project, f'r{index:06d}')
        if revision['parent'] != f'r{index-1:06d}' or len(revision['edits']) != 1:
            raise AssertionError('Incorrect revision history')
        edit = revision['edits'][0]
        if (edit['field'], edit['time_us'], edit['value']) != ('valence', 4250000, expected):
            raise AssertionError(edit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--chrome', type=Path, help='Existing Chrome or Chromium executable')
    parser.add_argument('--screenshots', action='store_true', help='Keep screenshots in a new local test directory')
    args = parser.parse_args()
    node = shutil.which('node')
    if not node:
        parser.error('Node.js and the Playwright package are required')
    if args.chrome and not args.chrome.is_file():
        parser.error('--chrome must point to an existing executable')
    base = ROOT / 'data/v3.0/test-workbench'
    base.mkdir(parents=True, exist_ok=True)
    shots = tempfile.mkdtemp(dir=base, prefix='screenshots-') if args.screenshots else ''
    if shots:
        print(f'Screenshots: {shots}', flush=True)
    with tempfile.TemporaryDirectory(dir=base) as tmp, patch.object(
            server, 'source_catalog', return_value={'analyses': [], 'library': [], 'v2_projects': []}):
        project = fixture(Path(tmp))
        other = fixture(Path(tmp), 'Independent project using the same audio')
        short = fixture(Path(tmp), 'Short project', seconds=3)
        originals = [project / 'audio.wav', project / 'analysis/b01_raw.npz',
                     project / 'analysis/legacy.npz', project / 'analysis/acoustic.json',
                     project / 'revisions/r000000/revision.json', short / 'audio.wav',
                     short / 'analysis/b01_raw.npz']
        hashes = [store.digest(path) for path in originals]
        with server.make_server(project.parent, 0, start_queue=False) as http:
            thread = threading.Thread(target=http.serve_forever, daemon=True)
            thread.start()
            try:
                subprocess.run(
                    [node, HERE / 'browser_smoke.cjs', str(http.server_port),
                     str(args.chrome.resolve()) if args.chrome else '', shots, project.name, other.name, short.name],
                    cwd=ROOT, check=True, timeout=120,
                    env=dict(os.environ, TEMP=tmp, TMP=tmp, TMPDIR=tmp))
            finally:
                http.shutdown()
                thread.join()
        check_revisions(project)
        if any(store.load_revision(p)['id'] != 'r000000' for p in (other,short)):
            raise AssertionError('Unrelated project changed')
        if hashes != [store.digest(path) for path in originals]:
            raise AssertionError('Original audio, raw arrays or first revision changed')
        print('PASS: actual saved values, parent links and unchanged source hashes')


if __name__ == '__main__':
    main()
