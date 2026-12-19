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


def fixture(root, name='Browser regression'):
    audio = root / 'source.wav'
    with wave.open(str(audio), 'wb') as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(8000)
        stream.writeframes(np.zeros(8000 * 12, dtype='<i2').tobytes())
    mask = np.ones((24, 2), dtype=bool)
    mask[3, 0] = False
    return store.create_project(
        root / 'works', name, audio, None, None,
        {'duration': 12., 'tempo': 120., 'beat_times': (np.arange(24) * .5).tolist()},
        systems={'b01': dict(values=np.tile([.1, .2], (24, 1)), mask=mask,
                             times_us=np.arange(24) * 500000, step_us=500000,
                             model_sha256='fixture')},
        source_system='b01', provenance={'kind': 'synthetic'})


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
        originals = [project / 'audio.wav', project / 'analysis/b01_raw.npz',
                     project / 'revisions/r000000/revision.json']
        hashes = [store.digest(path) for path in originals]
        with server.make_server(project.parent, 0, start_queue=False) as http:
            thread = threading.Thread(target=http.serve_forever, daemon=True)
            thread.start()
            try:
                subprocess.run(
                    [node, HERE / 'browser_smoke.cjs', str(http.server_port),
                     str(args.chrome.resolve()) if args.chrome else '', shots, project.name, other.name],
                    cwd=ROOT, check=True, timeout=120,
                    env=dict(os.environ, TEMP=tmp, TMP=tmp, TMPDIR=tmp))
            finally:
                http.shutdown()
                thread.join()
        check_revisions(project)
        if store.load_revision(other)['id'] != 'r000000':
            raise AssertionError('Unrelated project changed')
        if hashes != [store.digest(path) for path in originals]:
            raise AssertionError('Original audio, raw arrays or first revision changed')
        print('PASS: actual saved values, parent links and unchanged source hashes')


if __name__ == '__main__':
    main()
