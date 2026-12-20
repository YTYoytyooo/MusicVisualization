"""Run offline V3 workbench contracts from a checkout, without trained weights."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
WEB = ROOT / 'versions/v3.0/workbench-web'
DATA = ROOT / 'data/v3.0'
HISTORICAL = {
    'check_acoustic_draw_cache.cjs': ('014/app.before.js', '014/acoustic-fixture.json'),
    'check_axis_extents.cjs': ('003/app.js.before',),
    'check_visual_draw_cache.cjs': ('013/app.before.js', '010/parity-fixture.json'),
}


def check_evidence():
    rounds = DATA / 'optimization/20261024/rounds'
    files = [rounds / path for group in HISTORICAL.values() for path in group]
    files.extend(DATA / 'works' / project / 'project.json'
                 for project in ('p-51315e7a7fa2', 'p-25a57aae23c0'))
    missing = [str(path.relative_to(ROOT)) for path in files if not path.is_file()]
    if missing:
        raise SystemExit('Missing local evidence for --with-local-evidence:\n  ' + '\n  '.join(missing))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--with-local-evidence', action='store_true',
                        help='Require the original local projects and frozen drawing references.')
    args = parser.parse_args()
    node = shutil.which('node')
    if not node:
        parser.error('Node.js is required on PATH')
    scripts = sorted(WEB.glob('*.js'))
    checks = sorted(HERE.glob('check_*.cjs'))
    if (not scripts or not list(HERE.glob('test_*.py')) or
            not (set(HISTORICAL) | {'check_motion_parity.cjs'}) <= {p.name for p in checks}):
        parser.error('Incomplete workbench source or test tree')
    if args.with_local_evidence:
        check_evidence()
        print('Running local verification including cached motion and drawing references.')
    else:
        print('Standalone motion and visual fixtures only. Local-only drawing checks excluded:',
              ', '.join(sorted(HISTORICAL)))
        checks = [p for p in checks if p.name not in HISTORICAL]

    base = DATA / 'test-workbench'
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1',
                   TMP=tmp, TEMP=tmp, TMPDIR=tmp, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                   MPLCONFIGDIR=tmp, NUMBA_CACHE_DIR=tmp, HF_HOME=tmp, TORCH_HOME=tmp)
        env.pop('PYTHONOPTIMIZE', None)  # parity checks rely on assertions

        def run(*argv):
            print('+', *argv, flush=True)
            subprocess.run(argv, cwd=ROOT, env=env, check=True)

        run(sys.executable, '-c', 'import sys; from tools.train_next_v2.v3_workbench.studio.pipeline '
            'import ffmpeg_path; ffmpeg_path() or sys.exit("Set STUDIO_FFMPEG to a local FFmpeg '
            'with libx264 and AAC. Media tests cannot be skipped.")')
        for script in scripts:
            run(node, '--check', script)
        options = [] if args.with_local_evidence else ['--engineering-only']
        run(sys.executable, HERE / 'verify_motion_parity.py', '--out', tmp, *options)
        for script in checks:
            inputs = [Path(tmp) / 'parity-fixture.json'] if script.name == 'check_motion_parity.cjs' else []
            run(node, script, *inputs)
        run(sys.executable, '-m', 'unittest', 'discover', '-s', HERE, '-p', 'test_*.py', '-v')
        print(f'PASS: {len(scripts)} syntax checks, motion reference, {len(checks)} Node.js '
              'contracts and Python test discovery.')


if __name__ == '__main__':
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from None
