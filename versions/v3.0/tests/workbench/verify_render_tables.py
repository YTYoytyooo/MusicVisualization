"""Read-only audit of one finished workbench output, without training or rendering."""
import argparse
from bisect import bisect_left
from contextlib import ExitStack
import csv
import json
import math
from pathlib import Path
import re
import sys
from zipfile import BadZipFile

import numpy as np

if __name__ == '__main__':
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from tools.train_next_v2.v3_workbench.motion_schema import PARAM_BOUNDS, validate_config
from tools.train_next_v2.v3_workbench.studio import motion, pipeline, smoothing, store, timeline


def require(condition, message):
    # Keep all checks active under python -O.
    if not condition:
        raise ValueError(message)


def frozen_inputs(folder, record):
    project = folder.parent.parent
    saved = store.load_revision(project, record['revision'])
    if record['kind'] == 'preview':
        token = record['snapshot_id']
        require(re.fullmatch(r's-[0-9a-f]{12}', token), 'Invalid snapshot ID')
        snapshot = store.read_json(project/'previews'/token/'snapshot.json')
        require(snapshot['id'] == token and snapshot['base_revision'] == saved['id'], 'Wrong preview source')
        require(snapshot['sha256'] == store.object_digest({k: v for k, v in snapshot.items() if k != 'sha256'}),
                'Invalid snapshot digest')
        if snapshot.get('options_locked'):
            require(snapshot['options'] == record['settings'], 'Frozen options changed')
        saved = dict(snapshot, snapshot_id=token)
    else:
        require(record['kind'] == 'render' and 'snapshot_id' not in record, 'Invalid output kind')
    require(saved == store.read_json(folder/'revision_snapshot.json') and
            saved['sha256'] == record['revision_sha256'], 'Frozen revision mismatch')
    info = store.load_project(project, system=saved['source_system'])
    for key in ('source_system', 'audio_sha256', 'raw_sha256', 'model_sha256'):
        require(record[key] == info[key], f'Source mismatch: {key}')
    audio = (project / info['audio_file']).resolve()
    require(audio.is_relative_to(project) and store.digest(audio) == info['audio_sha256'], 'Audio mismatch')
    require(record['source_alignment'] == info['alignment'] and saved['analysis_sha256'] == info['raw_sha256']
            and saved['model_sha256'] == info['model_sha256'], 'Frozen source mismatch')
    if record['kind'] == 'preview':
        require(saved['audio_sha256'] == info['audio_sha256'], 'Preview audio mismatch')
    require(record['smoothing'] == smoothing.validate_smoothing(saved.get('smoothing')), 'Smoothing mismatch')
    config = validate_config(saved.get('motion'), info['duration_us'])
    require(record['motion'] == config and record['motion_engine'] == config['engine'], 'Motion config mismatch')
    return info, saved, store.load_raw(project, system=info['source_system'])


def rows(stack, folder, file, columns):
    handle = stack.enter_context((folder/file).open(encoding='utf-8-sig', newline=''))
    reader = csv.DictReader(handle, strict=True)
    require(reader.fieldnames == columns, f'Incorrect columns in {file}')
    reader.filename = file
    return reader


def next_row(reader, index, time_us):
    row = next(reader, None)
    require(row and None not in row and None not in row.values() and int(row['time_us']) == time_us,
            f'Invalid or missing row at frame {index} in {reader.filename}')
    return row


def verify_motion(plan, row, time_us):
    control = motion.frame_summary(motion.sample_frame(plan, time_us))
    for key in ('mode', 'source', 'reason'):
        require(control[key] == row['motion_' + key], f'Motion {key} mismatch at {time_us} us')
    parts = json.loads(row['motion_components_json'])
    require(parts == control['components'] and all(0 <= p['weight'] <= 1 for p in parts)
            and abs(sum(p['weight'] for p in parts) - 1) < 1e-6, f'Invalid motion mix at {time_us} us')
    for key, value in control['params'].items():
        require(float(row['motion_' + key]) == value, f'Incorrect motion {key} at {time_us} us')


def signature(file):
    stat = file.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def verify(folder):
    folder = Path(folder).resolve(strict=True)
    require(folder.parent.name == 'renders' and re.fullmatch(r'v-[0-9a-f]{12}', folder.name),
            'Select a workbench renders/v-* directory')
    record = store.read_json(folder/'render.json')
    require(record['id'] == folder.name and record['status'] == 'succeeded', 'Expected a completed output')
    before = {f: signature(f) for f in folder.iterdir()
              if f.is_file() and f.suffix in ('.mp4', '.csv', '.npz', '.json')}
    for prefix, name in (('video', 'output.mp4'), ('csv', 'frame_values.csv')):
        file = folder/name
        require(record[prefix+'_file'] == name and file.is_file() and file.stat().st_size > 0 and
                file.resolve() == file and store.digest(file) == record[prefix+'_sha256'], f'Invalid {name} digest')
    info, saved, raw = frozen_inputs(folder, record)
    settings = pipeline.validate_render_options(info, record['settings'])
    fps = settings['fps']
    first, stop = pipeline.frame_span(settings, info['duration_us'])
    require(record['frames'] == stop-first and record['actual_start'] == first/fps
            and record['actual_end'] == stop/fps, 'Incorrect exported range')
    times = timeline.frame_times(info['duration_us'], fps)
    original = timeline.raw_at(raw, times[first:stop], info['step_us'])
    baseline = smoothing.baseline_at(raw, times, info['step_us'], record['smoothing'])
    emotion = timeline.apply_edits(baseline, times, saved['edits'], 'emotion', timeline.EMOTIONS)
    require(np.isfinite(emotion).all(), 'Missing effective emotion values')
    with np.load(folder/'predictions_effective.npz', allow_pickle=False) as archive:
        require(np.array_equal(archive['times_us'], times) and np.array_equal(archive['values'], emotion),
                'Effective NPZ differs from the frozen revision')
    flow = record['motion_engine'] == 'flow-v1'
    fields = list(timeline.EMOTIONS)
    visuals = list(pipeline.VISUAL_FIELDS)
    columns = ['frame_index', 'time_us', *[k + suffix for suffix in ('_raw', '_raw_valid', '_effective')
                                        for k in fields], *['visual_' + k for k in visuals], 'revision']
    if flow:
        plan = store.read_json(folder/'motion_plan.json')
        require(plan['config'] == record['motion'] and plan['feature_key'] == record['motion_feature_key']
                and plan['source_system'] == info['source_system'] and plan['raw_sha256'] == info['raw_sha256'],
                'Wrong motion plan')
        movement = ['motion_mode', 'motion_source', 'motion_reason', 'motion_components_json',
                    *['motion_' + k for k in PARAM_BOUNDS]]
        features = plan['audio_features']
        beats = sorted(info['beat_times'])
        audio = {key: np.interp(times[first:stop], features['times_us'], features[field])
                 for key, field in (('audio_rms', 'rms'), ('audio_onset', 'onset'),
                                    ('audio_activity', 'activity'), ('audio_pulse', 'pulse_strength'))}
        columns += movement + [*audio, 'beat_impulse']
    with ExitStack() as stack:
        frames = rows(stack, folder, 'frame_values.csv', columns)
        tables = {'emotion': rows(stack, folder, 'predictions_effective.csv', ['time_us', *fields]),
                  'visual': rows(stack, folder, 'visual_plan.csv', ['time_us', *visuals])}
        if record['smoothing']['enabled']:
            tables['baseline'] = rows(stack, folder, 'predictions_baseline.csv', ['time_us', *fields])
        if flow:
            tables['motion'] = rows(stack, folder, 'motion_plan.csv', ['time_us', *movement])
        for i, t in enumerate(times):
            # Plans cover the song. Only the frame ledger covers the selected range.
            data = {k: next_row(reader, i, t) for k, reader in tables.items()}
            for j, key in enumerate(fields):
                require(float(data['emotion'][key]) == emotion[i, j], f'Incorrect {key} at frame {i}')
                if 'baseline' in data:
                    value = float(data['baseline'][key])
                    expected = baseline[i, j]
                    require(value == expected or (math.isnan(value) and math.isnan(expected)),
                            f'Incorrect {key} baseline at frame {i}')
            for key, (low, high) in timeline.VISUAL_BOUNDS.items():
                v = float(data['visual'][key])
                require(low <= v <= high and (key not in timeline.INTEGER_FIELDS or v.is_integer()),
                        f'Invalid {key} at frame {i}')
            if flow:
                verify_motion(plan, data['motion'], int(t))
            if not first <= i < stop:
                continue
            row = next_row(frames, i, t)
            require(int(row['frame_index']) == i and row['revision'] == saved['id'], f'Wrong frame {i} or revision')
            for j, key in enumerate(fields):
                value = original[i-first, j]
                valid = math.isfinite(value)
                cell = row[key+'_raw']
                require(row[key+'_raw_valid'] == str(valid) and (float(cell) == value if valid else cell == ''),
                        f'Raw {key} or validity mismatch at frame {i}')
                require(float(row[key+'_effective']) == emotion[i, j], f'Wrong effective {key} at frame {i}')
            for key in visuals:
                require(float(row['visual_'+key]) == float(data['visual'][key]), f'Visual {key} mismatch at frame {i}')
            if flow:
                require(all(row[k] == data['motion'][k] for k in movement), f'Motion mismatch at frame {i}')
                for key, values in audio.items():
                    require(float(row[key]) == values[i-first], f'Incorrect {key} at frame {i}')
                # Look at the two closest beats rather than scanning the full
                # recording for every frame of a long output.
                right = bisect_left(beats, i/fps)
                beat = any(abs(i/fps - b) < 1/fps for b in beats[max(0, right-1):right+1])
                require(float(row['beat_impulse']) == max(float(beat), audio['audio_pulse'][i-first]),
                        f'Incorrect beat impulse at frame {i}')
        for name, reader in dict(tables, frames=frames).items():
            require(next(reader, None) is None, f'Extra rows in {name}')
    require(record == store.read_json(folder/'render.json') and
            all(signature(f) == state for f, state in before.items()), 'Output changed during verification')
    return dict(render=record['id'], source=info['source_system'], revision=saved['id'],
                native_points=len(raw), plan_rows=len(times), first_frame=first, frames=stop-first,
                motion=record['motion_engine'], smoothing=record['smoothing']['enabled'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, help='Complete workbench renders/v-* folder within its project')
    try:
        print(json.dumps(verify(parser.parse_args().folder), ensure_ascii=False))
    except (OSError, ValueError, TypeError, KeyError, IndexError, csv.Error, OverflowError,
            EOFError, BadZipFile) as exc:
        parser.exit(1, f'Verification failed: {exc}\n')
