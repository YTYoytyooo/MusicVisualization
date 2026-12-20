"""Analysis, deterministic planning and revision-locked rendering."""
from dataclasses import asdict
import csv
import json
import importlib.metadata
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import uuid
import zipfile
import numpy as np
from .store import (ROOT, atomic_json, digest, load_project,
                    load_raw, load_revision, now, object_digest, read_json, project_lock)
from .paths import WORKSPACE
from .timeline import (EMOTIONS, VISUAL_BOUNDS, INTEGER_FIELDS, apply_edits,
                       emotion_at, event_times, frame_times, raw_at,
                       validation_times, validate_edits, number, integer)

VISUAL_FIELDS = tuple(VISUAL_BOUNDS)
from .smoothing import validate_smoothing, emotion_values, baseline_at, check_times


class Cancelled(Exception):
    pass


class MissingObservations(ValueError):
    """Planning cannot infer a control from absent psychological observations."""


def engine_hash():
    files = ['feature_extraction.py', 'mcts.py', 'renderer.py', 'motion_renderer.py',
             'motion_schema.py', 'prediction_overlay.py', 'studio/timeline.py',
             'studio/smoothing.py', 'studio/motion.py', 'studio/motion_features.py',
             'studio/checkpoints.py', 'studio/media_check.py', 'studio/pipeline.py']
    return object_digest({f: digest(ROOT / f) for f in files})


def packages():
    result = {}
    for name in ('numpy', 'torch', 'opencv-python', 'librosa', 'transformers', 'soundfile'):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def ffmpeg_path():
    configured = os.environ.get('STUDIO_FFMPEG')
    candidates = [configured, str(WORKSPACE / 'versions/v2.0/.runtime/bin/ffmpeg.exe'),
                  shutil.which('ffmpeg'), str(ROOT / '.runtime/bin/ffmpeg.exe'),
                  r'C:\ffmpeg\bin\ffmpeg.exe', r'C:\Program Files\ffmpeg\bin\ffmpeg.exe']
    candidates += [str(p) for p in (ROOT / '.runtime/imageio_ffmpeg/binaries').glob('ffmpeg*.exe')]
    # WinGet installs may be visible to the user's terminal but not a desktop
    # worker's inherited PATH. Discover this known per-user location directly.
    local = os.environ.get('LOCALAPPDATA')
    if local:
        packages_dir = Path(local) / 'Microsoft/WinGet/Packages'
        candidates += [str(p) for p in sorted(
            packages_dir.glob('Gyan.FFmpeg_*/ffmpeg*/bin/ffmpeg.exe'), reverse=True)]
    for candidate in candidates:
        try:
            if candidate and Path(candidate).is_file():
                return str(Path(candidate).resolve())
        except OSError:
            continue  # An inaccessible system install must not hide a usable local one.
    return None


def doctor():
    import sys
    ff = ffmpeg_path()
    encoders = subprocess.run([ff, '-hide_banner', '-encoders'], capture_output=True,
                              text=True, timeout=10).stdout if ff else ''
    return {'studio': str(ROOT), 'python': sys.executable, 'version': sys.version,
            'packages': packages(), 'ffmpeg': ff, 'h264': 'libx264' in encoders,
            'aac': ' aac ' in encoders,
            'note': '正式 MP4 需要 H.264/AAC；不会自动安装依赖或训练模型'}


def analyze(audio_path, model_path, root, name=None, seed=42, progress=None, cancel=None):
    """Compatibility entry: frozen inference bridge only, never legacy training."""
    from .bridge import analyze_existing
    return analyze_existing(audio_path, root=root, name=name,
                            progress=progress, cancel=cancel)


def _json_values(values):
    """Missing observations remain JSON null, never fabricated zeros."""
    values = np.asarray(values, dtype=float)
    return np.where(np.isfinite(values), values, None).tolist()


def _require_observations(values, times_us, purpose):
    """Artistic planning requires both dimensions; charting retains gaps."""
    missing = np.argwhere(~np.isfinite(values))
    if len(missing):
        index, dimension = map(int, missing[0])
        field = EMOTIONS[dimension] if dimension < len(EMOTIONS) else str(dimension)
        raise MissingObservations(f'{purpose}需要完整 V/A；{int(times_us[index]) / 1e6:.6f} 秒的 {field} 缺失。'
                         '请选用完整预测；不会插补缺失标签或跨空缺生成情绪。')


def legacy_reference(path, project=None):
    """Read verified historical V2 extras for inspection, never production controls."""
    root = Path(path).resolve()
    p = project or load_project(path)
    provenance = p.get('provenance', {})
    expected = None
    step = None
    def within(relative):
        candidate = (root / relative).resolve()
        if not candidate.is_relative_to(root):
            raise ValueError('历史参考路径越界')
        return candidate
    if provenance.get('legacy_archive'):
        archive = within(provenance['legacy_archive'])
        migration = read_json(within(provenance.get('migration_report', 'migration.json')))
        hashes = migration.get('archive_sha256', {})
        original_meta = archive / 'project.json'
        if digest(original_meta) != hashes.get('project.json'):
            raise ValueError('历史 V2 项目归档校验失败')
        original = read_json(original_meta)
        source = archive / 'analysis/predictions_raw.npz'
        expected = hashes.get('analysis/predictions_raw.npz')
        if expected != original.get('raw_sha256'):
            raise ValueError('历史 V2 五维参考与原项目身份不一致')
        step = original['step_us']
    elif provenance.get('legacy_reference_file'):
        source = within(provenance['legacy_reference_file'])
        expected = provenance.get('legacy_reference_sha256')
        step = provenance.get('legacy_reference_step_us')
    elif p.get('schema_version') == 1:
        source = root / 'analysis/predictions_raw.npz'
        expected = p['raw_sha256']
        step = p['step_us']
    else:
        return None
    if not source.is_file() or not expected or digest(source) != expected:
        raise ValueError('历史 V2 五维参考校验失败；拒绝显示修改后的参考')
    integer(step, '历史 V2 原生步长', 1)
    max_rows = (p['duration_us'] + step - 1) // step + 1
    # Bound the array before allocating: archived estimates are data, not code.
    with zipfile.ZipFile(source) as archive:
        entry = archive.getinfo('values.npy')
        with archive.open(entry) as stream:
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, order, dtype = np.lib.format.read_array_header_1_0(stream)
            elif version == (2, 0):
                shape, order, dtype = np.lib.format.read_array_header_2_0(stream)
            else:
                raise ValueError('历史 V2 五维参考数组版本无效')
            if (len(shape) != 2 or shape[1] != 5 or not 1 <= shape[0] <= max_rows
                    or dtype.hasobject or dtype.kind not in 'fiu'
                    or entry.file_size != stream.tell() + math.prod(shape) * dtype.itemsize):
                raise ValueError('历史 V2 五维参考形状或类型无效')
    with np.load(source, allow_pickle=False) as data:
        values = data['values'][:, 2:5].astype(float)
    if not np.isfinite(values).all() or np.any(np.abs(values) > 1):
        raise ValueError('历史 V2 五维参考数值非法')
    return {'times_us':(np.arange(len(values), dtype=np.int64) * step).tolist(),
            'fields':['energy','tension','brightness'], 'values':values.tolist(),
            'source_note':'V2 历史模型估计，只读参考；不代表实测声学属性或已验证的心理情绪。'
                          '紧张度未获独立验证，不参与 V3 驱动、训练或标注。',
            'raw_sha256':expected, 'step_us':step, 'read_only':True}


def timeline_payload(path, edits=None, revision=None, smoothing=None, motion=None, source_system=None):
    from .timeline import preview_times
    from .store import systems_metadata
    saved = load_revision(path, revision)
    source_system = source_system or saved.get('source_system')
    p = load_project(path, system=source_system)
    raw = load_raw(path, system=source_system)
    if edits is None:
        edits = saved['edits']
        smoothing = saved.get('smoothing') if smoothing is None else smoothing
        motion = saved.get('motion') if motion is None else motion
    elif motion is None:
        motion = saved.get('motion')
    smoothing = validate_smoothing(smoothing)
    edits = validate_edits(edits, p['duration_us'])
    # Validate on the complete source clock, independently of display sampling.
    emotion_values(raw, check_times(raw, p['duration_us'], edits, p['step_us'], smoothing), edits, p['step_us'], smoothing)
    # Keep native sample clocks; the extra event nodes only describe edits.
    native_times = getattr(raw, 'times_us', np.arange(len(raw), dtype=np.int64) * p['step_us'])
    ts = np.array(sorted(set(preview_times(len(raw), p['duration_us'], edits, p['step_us']).tolist())
        | set(native_times.tolist()) | {max(0, int(t) - 1) for t in native_times}), dtype=np.int64)
    effective = emotion_values(raw, ts, edits, p['step_us'], smoothing)
    # Charts may decimate on the client. Server returns exact sample/event values.
    waveform = Path(path) / 'analysis/waveform.json'
    from .motion import build_motion_plan
    try:
        motion_plan = build_motion_plan(path, raw, edits, smoothing, motion, source_system=source_system)
    except MissingObservations as exc:
        # A gap must remain inspectable/editable even when no automatic motion
        # can be made. Do not turn absent evidence into a neutral control.
        from tools.train_next_v2.v3_workbench.motion_schema import validate_config, catalog
        motion_plan = {'config':validate_config(motion, p['duration_us']), 'times_us':[],
                      'auto':[], 'effective':[], 'segments':[], 'modes':catalog(),
                      'status':'unavailable', 'reason':str(exc)}
    acoustic = None
    frozen = p.get('provenance', {}).get('frozen_result_file')
    if frozen:
        frozen_path = (Path(path) / frozen).resolve()
        if not frozen_path.is_relative_to(Path(path).resolve()):
            raise ValueError('声学参考记录路径越界')
        if not frozen_path.is_file():
            raise ValueError('已归档的声学参考记录缺失，请保留作品并检查导入副本')
        if digest(frozen_path) != p.get('provenance', {}).get('source_result_sha256'):
            raise ValueError('已归档的声学参考记录校验失败；拒绝显示已修改的声学结果')
        acoustic = read_json(frozen_path).get('acoustic')
    return {'times': [int(t) / 1e6 for t in ts], 'times_us': [int(t) for t in ts],
            'source_raw': _json_values(raw), 'step_us': p['step_us'], 'smoothing':smoothing,
            'source_times_us': getattr(raw, 'times_us', np.arange(len(raw)) * p['step_us']).tolist(),
            'source_mask': getattr(raw, 'mask', np.isfinite(raw)).tolist(),
            'source_hold_last_to_end': bool(getattr(raw, 'hold_last_to_end', False)),
            'hold_last_to_end': bool(getattr(raw, 'hold_last_to_end', False)),
            'source_system': p.get('source_system'), 'raw_sha256': p['raw_sha256'],
            # The project payload already carries status; comparison arrays
            # only need values, so avoid re-reading the frozen evidence chain.
            'comparison_systems': systems_metadata(path, include_values=True, include_status=False), 'acoustic': acoustic,
            'legacy_reference': legacy_reference(path, p),
            'baseline': _json_values(baseline_at(raw, ts, p['step_us'], smoothing)),
            'raw': _json_values(raw_at(raw, ts, p['step_us'])),
            'effective': _json_values(effective), 'waveform': read_json(waveform) if waveform.exists() else None,
            'motion': motion_plan}


def planning_key(path, edits, iterations=200, smoothing=None, source_system=None):
    from .fingerprints import stage_fingerprint
    p = load_project(path, system=source_system)
    edits = validate_edits(edits, p['duration_us'])
    # Ignore note/identity-only changes, disabled operations and visual edits.
    keys = ('layer', 'field', 'operation', 'time_us', 'start_us', 'end_us', 'value',
            'transition_in_us', 'transition_out_us', 'interpolation')
    active = [{k: e[k] for k in keys if k in e} for e in edits
              if e['layer'] == 'emotion' and e.get('enabled', True)]
    active.sort(key=lambda e: (e['field'], e.get('time_us', e.get('start_us', 0))))
    return object_digest({'raw': p['raw_sha256'], 'system': p.get('source_system'),
                          'model': p.get('model_sha256'), 'edits': active,
                          'seed': p['seed'], 'stage': stage_fingerprint('planning'), 'iterations': iterations,
                          'smoothing':validate_smoothing(smoothing)})


def cached_visual_plan(path, edits, iterations=200, smoothing=None, source_system=None):
    p = load_project(path, system=source_system)
    edits = validate_edits(edits, p['duration_us'])
    key = planning_key(path, edits, iterations, smoothing, source_system)
    cache = Path(path) / 'plans' / key / 'plan.json'
    if not cache.is_file():
        return None
    data = read_json(cache)
    if data.get('key') != key or data.get('sha256') != object_digest({k: v for k, v in data.items() if k != 'sha256'}):
        raise ValueError('视觉规划缓存校验失败')
    return {'key': key, 'emotion_key': key, 'times_us': data['times_us'],
            'states': data['states'], 'fields': list(VISUAL_FIELDS)}


def prepare_visual_plan(path, base_revision, edits, progress=None, cancel=None, smoothing=None, source_system=None):
    saved = load_revision(path, base_revision)
    source_system = source_system or saved.get('source_system')
    p = load_project(path, system=source_system)
    edits = validate_edits(edits, p['duration_us'])
    raw = load_raw(path, system=source_system)
    emotion_values(raw, check_times(raw, p['duration_us'], edits, p['step_us'], smoothing), edits, p['step_us'], smoothing)
    _, _, key = plan(path, {'edits': edits, 'smoothing':smoothing, 'source_system':source_system}, progress=progress, cancel=cancel)
    return {'project_id': Path(path).name, 'emotion_key': key, 'plan_key': key}


def validate_preview(path, edits, smoothing=None, motion=None, source_system=None, *, view='full'):
    """Validate the same source, draft and visual probes for every response view."""
    if view not in ('full', 'validate', 'motion'):
        raise ValueError('未知的草稿预览响应类型')
    p = load_project(path, system=source_system)
    edits = validate_edits(edits, p['duration_us'])
    payload = timeline_payload(path, edits=edits, smoothing=smoothing, motion=motion, source_system=source_system)
    if any(e['layer'] == 'visual' and e['enabled'] for e in edits):
        cached = cached_visual_plan(path, edits, smoothing=smoothing, source_system=source_system)
        if cached is None:
            raise ValueError('视觉规划尚未准备好，请等待真实规划完成后再确认修改')
        from tools.train_next_v2.v3_workbench.mcts import VisualState
        from .timeline import visual_validation_times
        states = [VisualState(**s) for s in cached['states']]
        ts = sorted(set(validation_times(len(payload['source_raw']), p['duration_us'], edits, p['step_us']).tolist())
                    | set(frame_times(p['duration_us'], 60).tolist()) | set(cached['times_us'])
                    | set(visual_validation_times(cached, p['duration_us'], edits).tolist()))
        visual_at(states, np.array(cached['times_us']), ts, edits)
    if view == 'full':
        return payload
    # These file-backed display records pass through unchanged in the full
    # response. Reject non-finite JSON there even when the client has a copy.
    json.dumps([payload[k] for k in ('waveform', 'acoustic', 'comparison_systems', 'legacy_reference')],
               allow_nan=False, ensure_ascii=False)
    result = {'source_system': payload['source_system'], 'raw_sha256': payload['raw_sha256'],
              'source_count': len(payload['source_raw'])}
    if view == 'motion':
        result['motion'] = payload['motion']
    return result


def plan(path, revision, iterations=200, progress=None, cancel=None):
    from tools.train_next_v2.v3_workbench.mcts import MCTS, VisualState
    source_system = revision.get('source_system')
    p = load_project(path, system=source_system)
    raw = load_raw(path, system=source_system)
    edits = validate_edits(revision['edits'], p['duration_us'])
    # Visual-only revisions share this cache; random source is isolated from particles.
    smoothing = validate_smoothing(revision.get('smoothing'))
    native_checks = check_times(raw, p['duration_us'], edits, p['step_us'], smoothing)
    _require_observations(emotion_values(raw, native_checks, edits, p['step_us'], smoothing),
                          native_checks, '视觉规划')
    key = planning_key(path, edits, iterations, smoothing, source_system)
    directory = Path(path) / 'plans' / key
    directory.mkdir(parents=True, exist_ok=True)
    cache = directory / 'plan.json'
    if cache.exists():
        data = read_json(cache)
        if data.get('key') != key or data.get('sha256') != object_digest({k: v for k, v in data.items() if k != 'sha256'}):
            raise ValueError('视觉规划缓存校验失败')
        return np.array(data['times_us'], dtype=np.int64), [VisualState(**v) for v in data['states']], key
    sampling = set(range(0, p['duration_us'], 500000)) | event_times(edits, 'emotion') | {p['duration_us']}
    # Short ramps must affect actual planning, not only the overlay. Use the
    # same interior nodes for every interpolation mode so comparisons are fair.
    for e in edits:
        if not e['enabled'] or e['layer'] != 'emotion':
            continue
        start = e.get('time_us', e.get('start_us'))
        end = e.get('time_us', e.get('end_us'))
        for a, b in ((start - e['transition_in_us'], start), (end, end + e['transition_out_us'])):
            sampling.update(a + (b - a) * i // 8 for i in range(1, 8))
    ts = sorted(sampling)
    values = emotion_values(raw, ts, edits, p['step_us'], smoothing)
    _require_observations(values, ts, '视觉规划')
    mcts = MCTS(n_iter=iterations, branching=5, rng_seed=p['seed'])
    states, previous = [], None
    for index, row in enumerate(values):
        if cancel and cancel():
            raise Cancelled('用户取消视觉规划')
        if progress and index % 10 == 0:
            if getattr(progress, 'accepts_details', False) is True:
                progress('planning', index / max(1,len(values)),{'done':index,'total':len(values),'unit':'节点'})
            else:
                progress('planning', index / max(1, len(values)))
        previous = mcts.search(float(row[0]), float(row[1]), init_state=previous)
        states.append(previous)
    data = {'times_us': ts, 'states': [asdict(s) for s in states], 'key': key,
            'source_system': p.get('source_system'), 'raw_sha256': p['raw_sha256'],
            'model_sha256': p.get('model_sha256')}
    data['sha256'] = object_digest(data)
    atomic_json(cache, data)
    return np.array(ts, dtype=np.int64), states, key


def visual_at(states, state_times, times_us, edits):
    """Batch the legacy keyframe interpolation without dropping validation probes."""
    if not len(states) or len(states) != len(state_times):
        raise ValueError('视觉规划时间与状态数量不匹配')
    keys = np.array([[getattr(s, k) for k in VISUAL_FIELDS] for s in states], dtype=np.float64)
    if len(states) == 1:
        base = np.broadcast_to(keys[0], (len(times_us), len(VISUAL_FIELDS)))
    else:
        # Keep the original seconds arithmetic, including its order of
        # operations at half-integer particle counts and trail lengths.
        knots = np.asarray(state_times, dtype=np.float64) / 1e6
        spans = np.diff(knots)
        delta = np.diff(keys, axis=0)
        hue = VISUAL_FIELDS.index('hue_base')
        delta[:, hue] = (delta[:, hue] + 180.) % 360. - 180.
        base = np.empty((len(times_us), len(VISUAL_FIELDS)), dtype=np.float64)
        # Integer rounding boundaries can add many more probes than frames.
        # Bound the size of temporary gathers even on a long recording.
        for start in range(0, len(times_us), 16384):
            block = slice(start, start + 16384)
            t = np.asarray(times_us[block], dtype=np.float64) / 1e6
            i = (np.searchsorted(knots, t, side='right') - 1).clip(0, len(keys) - 2)
            dt = spans[i]
            a = np.divide(t - knots[i], dt, out=np.zeros_like(t), where=dt > 0)
            base[block] = keys[i] + a.clip(0., 1.)[:, None] * delta[i]
        base[:, hue] %= 360.
        for k in INTEGER_FIELDS:
            base[:, VISUAL_FIELDS.index(k)] = np.rint(base[:, VISUAL_FIELDS.index(k)])
    values = apply_edits(base, times_us, edits, 'visual', VISUAL_FIELDS)
    for k in INTEGER_FIELDS:
        values[:, VISUAL_FIELDS.index(k)] = np.rint(values[:, VISUAL_FIELDS.index(k)])
    return values


def frame_span(settings, duration_us):
    """Half-open frame interval covering the requested [start, end) seconds.

    Compare in seconds on the same clock that we expose as actual_start/end.
    Direct floor/ceil of seconds * fps can include two extra frames, e.g.
    8.2 * 30 < 246 and 8.3 * 30 > 249. No tolerance erases sub-frame edits.
    """
    fps = settings['fps']
    start, end = settings['start'], settings['end']
    first, stop = round(start * fps), round(end * fps)
    if first / fps > start:
        first -= 1
    if stop / fps < end:
        stop += 1
    stop = min(stop, (duration_us * fps + 999999) // 1000000)
    if first >= stop:
        raise ValueError('选定区间没有可导出的画面，请把起点移到歌曲结束前')
    return first, stop


RENDER_FIELDS = frozenset({'mode', 'fps', 'width', 'height', 'start', 'end'})


def validate_render_options(p, options):
    if not isinstance(options, dict) or set(options) - RENDER_FIELDS:
        raise ValueError('导出参数无效。请直接填写 mode、fps、width、height、start、end，不要嵌套 options。')
    result = {'mode': options.get('mode', 'analysis'), 'fps': options.get('fps', 30),
              'width': options.get('width', 1280), 'height': options.get('height', 720),
              'start': options.get('start', 0), 'end': options.get('end')}
    if result['mode'] not in ('analysis', 'presentation'):
        raise ValueError('未知导出模式')
    for k, lower, upper in (('fps', 1, 60), ('width', 320, 1920), ('height', 180, 1080)):
        integer(result[k], k, lower)
        if result[k] > upper:
            raise ValueError(f'{k} 超过限制 {upper}')
    if result['width'] % 2 or result['height'] % 2:
        raise ValueError('视频宽高必须为偶数')
    result['start'] = number(result['start'], 'start')
    result['end'] = p['duration'] if result['end'] is None else number(result['end'], 'end')
    if not 0 <= result['start'] < result['end'] <= p['duration'] + 1e-6 or result['start'] >= p['duration']:
        raise ValueError('预览范围必须位于歌曲内且结束晚于开始')
    frame_span(result, p.get('duration_us', round(p['duration'] * 1e6)))
    return result


def create_preview_snapshot(path, base_revision, edits, smoothing=None, edit_id=None,
                            motion=None, motion_edit_id=None, source_system=None, options=None):
    """Freeze a validated draft independently of the formal revision pointer."""
    path = Path(path)
    previous = load_revision(path, base_revision)
    source_system = source_system or previous.get('source_system')
    p = load_project(path, system=source_system)
    smoothing = validate_smoothing(smoothing)
    from tools.train_next_v2.v3_workbench.motion_schema import validate_config
    motion = validate_config(previous.get('motion') if motion is None else motion, p['duration_us'])
    edits = validate_edits(edits, p['duration_us'])
    if any(e['layer'] == 'visual' and e['enabled'] for e in edits) and cached_visual_plan(path,edits,smoothing=smoothing,source_system=source_system) is None:
        raise ValueError('请先等待当前修改的真实规划校验完成，再创建预览')
    if edit_id is not None and motion_edit_id is not None:
        raise ValueError('预览只能选择一个修改或运动覆盖')
    selected = next((e for e in edits if e['id'] == edit_id), None)
    if edit_id is not None and selected is None:
        raise ValueError('预览选择的修改不存在')
    selected_motion = next((e for e in motion['overrides'] if e['id']==motion_edit_id), None)
    if motion_edit_id is not None and selected_motion is None:
        raise ValueError('预览选择的运动覆盖不存在')
    if selected_motion:
        left = selected_motion['start_us']-selected_motion['transition_in_us']
        right = selected_motion['end_us']+selected_motion['transition_out_us']
    elif selected:
        from .timeline import support
        left, right = support(selected)
    if selected_motion or selected:
        # Add context on the edit's integer clock before converting to seconds.
        start = max(0, left - 2000000) / 1e6
        end = min(p['duration'], (right + 2000000) / 1e6)
    else:
        start, end = 0., min(p['duration'],10.)
    requested = {'start':start, 'end':end, 'width':640, 'height':360, 'fps':30, 'mode':'analysis'}
    if options is not None:
        requested.update(options)
    settings = validate_render_options(p, requested)
    validate_preview(path, edits, smoothing, motion, source_system)
    data = {'id':'s-' + uuid.uuid4().hex[:12], 'base_revision':base_revision,
             'analysis_sha256':p['raw_sha256'], 'created_at':now(), 'edits':edits,'smoothing':smoothing,
             'motion':motion, 'source_system':p.get('source_system'),
             'audio_sha256':p['audio_sha256'], 'model_sha256':p.get('model_sha256'),
            'options':settings}
    if options is not None:
        # HTTP jobs supply even an empty set of overrides, so defaults are
        # frozen too. Older snapshots may have separate queue overrides.
        data['options_locked'] = True
    data['sha256'] = object_digest(data)
    atomic_json(path / 'previews' / data['id'] / 'snapshot.json', data)
    return data


def render_preview(path, snapshot_id, options=None, progress=None, cancel=None):
    import re
    if not isinstance(snapshot_id,str) or not re.fullmatch(r's-[a-f0-9]{12}',snapshot_id):
        raise ValueError('非法预览快照')
    path = Path(path)
    saved = read_json(path / 'previews' / snapshot_id / 'snapshot.json')
    if saved['id'] != snapshot_id or object_digest({k:v for k,v in saved.items() if k != 'sha256'}) != saved['sha256']:
        raise ValueError('预览快照校验失败')
    pinned = load_project(path, system=saved.get('source_system'))
    if saved['analysis_sha256'] != pinned['raw_sha256']:
        raise ValueError('预览快照与原始分析不匹配')
    if saved.get('audio_sha256', pinned['audio_sha256']) != pinned['audio_sha256']:
        raise ValueError('预览快照与原始音频不匹配')
    if saved.get('model_sha256') != pinned.get('model_sha256'):
        raise ValueError('预览快照与驱动模型身份不匹配')
    settings = validate_render_options(pinned, {**saved['options'], **(options or {})})
    if saved.get('options_locked') and settings != saved['options']:
        raise ValueError('预览任务参数与冻结快照不一致，请重新创建预览')
    revision = {**saved, 'id':snapshot_id,'snapshot_id':snapshot_id}
    return render(path, options=settings,progress=progress,cancel=cancel,_snapshot=revision)


def render(path, revision_id=None, options=None, progress=None, cancel=None,
           allow_silent=False, iterations=200, _snapshot=None):
    from .fingerprints import stage_fingerprint
    from .media_check import verify_mp4, wait_for_media
    path = Path(path)
    revision = load_revision(path, revision_id) if _snapshot is None else _snapshot
    source_system = revision.get('source_system')
    p = load_project(path, system=source_system)
    smoothing = validate_smoothing(revision.get('smoothing'))
    from tools.train_next_v2.v3_workbench.motion_schema import validate_config, PARAM_BOUNDS
    from .motion import build_motion_plan, sample_frame, frame_summary
    from .motion_features import MotionFeatureCancelled
    motion = validate_config(revision.get('motion'), p['duration_us'])
    settings = validate_render_options(p, options or {})
    # Conservative working-space estimate for intermediate MJPEG + MP4.
    estimated_bytes = int(settings['width'] * settings['height'] * 3 * settings['fps'] *
                          (settings['end'] - settings['start']) * .2 + 64 * 1024**2)
    if shutil.disk_usage(path).free < estimated_bytes:
        raise ValueError('输出磁盘可用空间不足：请预留约 %.1f MB 后重试' % (estimated_bytes / 1024**2))
    with tempfile.TemporaryFile(dir=path / 'renders'):
        pass  # Fail before expensive planning if the destination is not writable.
    audio = path / p['audio_file']
    if digest(audio) != p['audio_sha256']:
        raise ValueError('音频内容已变化，请重新分析建立新项目')
    ff = ffmpeg_path()
    if not allow_silent:
        environment = doctor()
        if not environment['h264'] or not environment['aac']:
            raise ValueError('缺少 FFmpeg H.264/AAC 编码器。运行 doctor；设置 STUDIO_FFMPEG 后重试。')
    render_id = 'v-' + uuid.uuid4().hex[:12]
    folder = path / 'renders' / render_id
    folder.mkdir()
    metadata = {'id': render_id, 'revision': revision['id'], 'revision_sha256': revision['sha256'],
                'source_system':p.get('source_system'), 'raw_sha256':p['raw_sha256'],
                'model_sha256':p.get('model_sha256'), 'model_path':p.get('model_path'),
                'audio_sha256':p['audio_sha256'], 'source_alignment':p.get('alignment'),
                'status': 'planning', 'settings': settings, 'created_at': now(),
                'engine_hash': engine_hash(), 'packages': packages(), 'seed': p['seed'],
                'kind':'preview' if _snapshot else 'render', 'smoothing':smoothing,
                'motion':motion, 'motion_engine':motion['engine'],
                'stage_fingerprints': {k:stage_fingerprint(k) for k in ('planning','render')},
                'approximate': settings['fps'] != 30 or settings['width'] != 1280 or settings['height'] != 720}
    if _snapshot:
        metadata.update(snapshot_id=revision['snapshot_id'], revision=revision['base_revision'])
    atomic_json(folder / 'render.json', metadata)
    atomic_json(folder / 'revision_snapshot.json', revision)
    def report(stage, ratio, details=None):
        if cancel and cancel():
            raise Cancelled('用户取消生成')
        if progress:
            if getattr(progress, 'accepts_details', False) is True:
                progress(stage, ratio, details)
            else:
                progress(stage, ratio)
    writer = None
    try:
        report('planning', 0.)
        raw = load_raw(path, system=source_system)
        times, states, plan_key = plan(path, revision, iterations=iterations,
                                      progress=progress, cancel=cancel)
        ts = frame_times(p['duration_us'], settings['fps'])
        # Do not lose an edit that lies between coarse planning nodes.
        check = sorted(set(validation_times(len(raw), p['duration_us'], revision['edits'], p['step_us']).tolist())
                       | set(times.tolist()) | set(ts.tolist()))
        from .timeline import visual_validation_times
        check = sorted(set(check) | set(visual_validation_times(
            {'times_us': times.tolist(), 'states': [asdict(s) for s in states]},
            p['duration_us'], revision['edits']).tolist()))
        visual_at(states, times, check, revision['edits'])
        emotion_values(raw, check_times(raw,p['duration_us'],revision['edits'],p['step_us'],smoothing),
                       revision['edits'],p['step_us'],smoothing)
        effective = emotion_values(raw, ts, revision['edits'], p['step_us'], smoothing)
        _require_observations(effective, ts, '视频生成')
        visual = visual_at(states, times, ts, revision['edits'])
        try:
            motion_plan = build_motion_plan(path,raw,revision['edits'],smoothing,motion,progress,cancel,
                                            source_system=source_system)
        except MotionFeatureCancelled as exc:
            raise Cancelled(str(exc)) from exc
        motion_enabled = motion['engine']=='flow-v1'
        motion_fields = ['motion_mode','motion_source','motion_reason','motion_components_json',
                         *['motion_'+key for key in PARAM_BOUNDS],
                         'audio_rms','audio_onset','audio_activity','audio_pulse','beat_impulse']
        feature_samples = motion_plan.get('audio_features',{})
        audio_controls = {key:np.interp(ts,feature_samples['times_us'],feature_samples[key])
                          for key in ('rms','onset','activity','pulse_strength')} if motion_enabled else {}
        metadata['motion_feature_key'] = motion_plan.get('feature_key')
        metadata['motion_note'] = '艺术规则匹配，不是模型置信度；motion_*标量描述主成分，完整混合见motion_components_json'
        if motion_enabled:
            atomic_json(folder / 'motion_plan.json', motion_plan)
            with open(folder / 'motion_plan.csv','w',encoding='utf-8-sig',newline='') as motion_csv:
                motion_writer=csv.writer(motion_csv)
                motion_writer.writerow(['time_us',*motion_fields[:-5]])
                for time_us in ts:
                    record=frame_summary(sample_frame(motion_plan,int(time_us)))
                    motion_writer.writerow([int(time_us),record['mode'],record['source'],record['reason'],
                        json.dumps(record['components'],ensure_ascii=False,separators=(',',':')),
                        *[record['params'][key] for key in PARAM_BOUNDS]])
        # Publish the complete numerical plan BEFORE video encoding begins.
        np.savez_compressed(folder / 'predictions_effective.npz', times_us=ts, values=effective)
        with open(folder / 'predictions_effective.csv', 'w', encoding='utf-8-sig', newline='') as f:
            w = csv.writer(f)
            w.writerow(['time_us', *EMOTIONS])
            w.writerows([int(t), *v] for t, v in zip(ts, effective))
        if smoothing['enabled']:
            with open(folder / 'predictions_baseline.csv', 'w', encoding='utf-8-sig', newline='') as f:
                w = csv.writer(f)
                w.writerow(['time_us', *EMOTIONS])
                w.writerows([int(t), *v] for t, v in zip(ts, baseline_at(raw,ts,p['step_us'],smoothing)))
        with open(folder / 'visual_plan.csv', 'w', encoding='utf-8-sig', newline='') as f:
            w = csv.writer(f)
            w.writerow(['time_us', *VISUAL_FIELDS])
            w.writerows([int(t), *v] for t, v in zip(ts, visual))
        from tools.train_next_v2.v3_workbench.feature_extraction import load_audio
        from tools.train_next_v2.v3_workbench.mcts import VisualState
        from tools.train_next_v2.v3_workbench.renderer import VideoRenderer
        from tools.train_next_v2.v3_workbench.prediction_overlay import PredictionOverlay
        y, sr = load_audio(str(audio))
        # One native-clock lookup for both CSV and HUD, keeping the V/A masks.
        baseline = raw_at(raw, ts, p['step_us'])
        hud = None
        if settings['mode'] == 'analysis':
            effective_states = [dict(zip(EMOTIONS, row)) for row in effective]
            original_states = [dict(zip(EMOTIONS, row)) for row in baseline]
            label = ('MANUAL REVISION' if any(e['enabled'] for e in revision['edits']) else 'MODEL PREDICTION')
            if smoothing['enabled']:
                label += ' / SMOOTHED BASELINE'
            if (p.get('provenance', {}).get('kind') in ('synthetic', 'demo', 'test')
                    or p.get('provenance', {}).get('is_synthetic')):
                label = 'SYNTHETIC TEST / ' + label
            # The overlay is a compact ASCII diagnostic header, not provenance.
            # Full system identity is kept in render.json without truncation.
            label += ' / ' + str(p.get('source_system', 'legacy')).encode('ascii', 'replace').decode()[:16].upper()
            hud = PredictionOverlay(p['name'], p['duration'], effective_states,
                                    frame_duration=1 / settings['fps'], times=np.arange(len(ts)) / settings['fps'],
                                    raw_emotion_states=original_states,
                                    source_label=f"{label} / {revision['id']}"[:90])
        start_frame, end_frame = frame_span(settings, p['duration_us'])
        metadata.update({'actual_start': start_frame / settings['fps'], 'actual_end': end_frame / settings['fps'],
                         'plan_key': plan_key, 'status': 'rendering'})
        atomic_json(folder / 'render.json', metadata)
        silent = folder / 'video_silent.avi'
        writer = VideoRenderer(str(silent), fps=settings['fps'], width=settings['width'],
                               height=settings['height'], prediction_overlay=hud,
                               rng_seed=p['seed'] + 1)
        from .checkpoints import save_checkpoint, load_checkpoint, find_checkpoint
        checkpoint_key = object_digest({'revision':revision['sha256'], 'plan':plan_key,
            'source_system':p.get('source_system'), 'raw':p['raw_sha256'], 'model':p.get('model_sha256'),
            'audio':p['audio_sha256'], 'render':metadata['stage_fingerprints']['render'],
            'packages':metadata['packages'], 'fps':settings['fps'], 'width':settings['width'],
            'height':settings['height'],'mode':settings['mode'],'seed':p['seed'],
            'motion_engine':motion['engine'],'motion_features':motion_plan.get('feature_key')})
        checkpoint_dir = path / 'checkpoints' / checkpoint_key
        resume_frame = 0
        checkpoint = find_checkpoint(checkpoint_dir, checkpoint_key, start_frame)
        if checkpoint:
            try:
                resume_frame = load_checkpoint(checkpoint, checkpoint_key, writer)
            except (ValueError, OSError, KeyError) as exc:
                # Keep corrupt checkpoint for diagnosis; full replay is safe.
                metadata['checkpoint_warning'] = str(exc)
        metadata['resumed_from_frame'] = resume_frame
        metadata['checkpoint_key'] = checkpoint_key
        columns = ['frame_index', 'time_us', *[k + '_raw' for k in EMOTIONS],
                   *[k + '_raw_valid' for k in EMOTIONS],
                   *[k + '_effective' for k in EMOTIONS], *['visual_' + k for k in VISUAL_FIELDS], 'revision']
        if motion_enabled:columns += motion_fields
        period = 60 / max(1., p['tempo'])
        length = max(1, round(sr / settings['fps']))
        with open(folder / 'frame_values.csv', 'w', encoding='utf-8-sig', newline='') as f:
            csv_writer = csv.writer(f)
            csv_writer.writerow(columns)
            for i in range(resume_frame, end_frame):
                if i % 30 == 0:
                    report('rendering', i / max(1, end_frame),{'done':i,'total':end_frame,'unit':'帧'})
                t = i / settings['fps']
                vs = VisualState(**{k: int(v) if k in INTEGER_FIELDS else float(v)
                                    for k, v in zip(VISUAL_FIELDS, visual[i])})
                beat = float(any(abs(t - b) < 1 / settings['fps'] for b in p['beat_times']))
                motion_frame = sample_frame(motion_plan,int(ts[i])) if motion_enabled else None
                if motion_enabled:
                    beat=max(beat,float(audio_controls['pulse_strength'][i]))
                if i < start_frame:
                    writer.advance_frame(vs, beat, t * .05, (t % period) / period, motion=motion_frame)
                else:
                    offset = round(t * sr)
                    chunk = y[offset:offset + length]
                    if len(chunk) < length:
                        chunk = np.pad(chunk, (0, length - len(chunk)))
                    frame = writer.render_frame(vs, chunk, beat, t * .05, (t % period) / period,
                                                motion=motion_frame)
                if (i + 1) % (settings['fps'] * 10) == 0:
                    save_checkpoint(checkpoint_dir, checkpoint_key, writer)
                if i >= start_frame:
                    writer.write_frame(frame)
                    observed = baseline[i]
                    row=[i, ts[i], *[float(v) if np.isfinite(v) else '' for v in observed],
                         *np.isfinite(observed).tolist(),
                         *effective[i], *[getattr(vs, k) for k in VISUAL_FIELDS], revision['id']]
                    if motion_enabled:
                        record=frame_summary(motion_frame)
                        row += [record['mode'],record['source'],record['reason'],
                                json.dumps(record['components'],ensure_ascii=False,separators=(',',':')),
                                *[record['params'][key] for key in PARAM_BOUNDS],
                                *[audio_controls[key][i] for key in ('rms','onset','activity','pulse_strength')],beat]
                    csv_writer.writerow(row)
                if i == start_frame:
                    import cv2
                    ok, png = cv2.imencode('.png', frame)
                    if not ok:
                        raise RuntimeError('预览截图编码失败')
                    (folder / 'preview.png').write_bytes(png.tobytes())
        writer.release()
        writer = None
        frames = end_frame - start_frame
        metadata.update(frames=frames, csv_file='frame_values.csv',
                        csv_sha256=digest(folder / 'frame_values.csv'))
        if allow_silent:
            report('diagnostic_only', 1.)
            metadata.update(status='diagnostic_only', video_file='video_silent.avi',
                            note='无音轨测试文件，不是最终 MP4')
        else:
            report('encoding', 0.)
            output = folder / 'output.pending.mp4'
            encoding_progress = folder / 'encoding-progress.txt'
            argv = [ff, '-nostdin', '-hide_banner', '-y', '-progress', str(encoding_progress), '-i', str(silent),
                    '-ss', str(metadata['actual_start']), '-i', str(audio),
                    '-t', str((end_frame - start_frame) / settings['fps']),
                    '-map', '0:v:0', '-map', '1:a:0', '-c:v', 'libx264', '-preset', 'fast',
                    '-crf', '20', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-af', 'apad',
                    '-movflags', '+faststart', str(output)]
            def encoding_tick():
                ratio = 0.
                try:
                    for line in reversed(encoding_progress.read_text().splitlines()):
                        if line.startswith('out_time_us='):
                            ratio = float(line.split('=', 1)[1]) * settings['fps'] / (1e6 * frames)
                            break
                except (OSError, ValueError):
                    pass
                report('encoding', max(0., min(1., ratio)))

            with open(folder / 'encoder.log', 'w', encoding='utf-8') as log:
                code = wait_for_media(argv, log, log, encoding_tick)
            if code != 0 or not output.is_file() or output.stat().st_size == 0:
                raise RuntimeError(f'视频合并失败，请查看 {folder / "encoder.log"}')
            metadata['media_check'] = verify_mp4(ff, output, settings, frames, report)
            video_sha256 = digest(output)
            # Last cancellation point. After atomic publication the render
            # stays complete, even if a late cancel reaches the worker.
            report('verifying', 1.)
            output.rename(folder / 'output.mp4')
            metadata.update(status='succeeded', video_file='output.mp4', video_sha256=video_sha256)
        metadata['completed_at'] = now()
        atomic_json(folder / 'render.json', metadata)
        return metadata
    except BaseException as exc:
        metadata.update(status='cancelled' if isinstance(exc, Cancelled) else 'failed',
                        error=str(exc), completed_at=now())
        atomic_json(folder / 'render.json', metadata)
        raise
    finally:
        if writer is not None:
            writer.release()
