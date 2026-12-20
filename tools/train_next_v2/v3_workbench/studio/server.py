"""Loopback-only standard-library HTTP adapter; no framework install required."""
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import json
import mimetypes
from pathlib import Path
import secrets
from threading import Lock
from urllib.parse import urlparse, parse_qs, unquote
from .store import (ROOT, SAFE_ID, DEFAULT_PROJECTS, digest, list_projects, load_project, load_revision,
                    read_json, resolve_project, save_revision, project_lock, RevisionConflict)
from .pipeline import (RENDER_FIELDS, timeline_payload, validate_render_options, validate_preview,
                       cached_visual_plan, planning_key)
from .jobs import JobManager, JobRecordsUnavailable, validate_consumer, validate_consumer_seq
from .paths import WORKSPACE, WEB_ROOT


def source_catalog():
    """Discovery is read-only; import is an explicit queued operation."""
    from tools.train_next_v2.v3_studio import store as analysis_store
    analyses = []
    for item in analysis_store.projects():
        if item.get('has_result'):
            try:
                loaded = analysis_store.load_project(item['id'])
                analyses.append({'id': item['id'], 'name': item['name'],
                                 'systems': list(loaded['result']['systems'])})
            except (OSError,ValueError,KeyError):
                continue  # A source changed between discovery and validation.
    legacy = []
    for file in (WORKSPACE / 'data/v2.0/projects').glob('p-*/project.json'):
        try:
            p = read_json(file)
            legacy.append({'id': p['id'], 'name': p['name'], 'path': str(file.parent)})
        except (OSError, ValueError, KeyError):
            continue
    return {'analyses': analyses, 'v2_projects': legacy, 'library': analysis_store.library()}


VIDEO_FILES = ('output.mp4', 'video_silent.avi')
OUTPUT_FILES = {
    'frame_values.csv': 'csv_url', 'preview.png': 'preview_url',
    'predictions_effective.csv': 'effective_csv_url', 'predictions_baseline.csv': 'baseline_csv_url',
    'visual_plan.csv': 'visual_csv_url', 'render.json': 'manifest_url',
    'motion_plan.csv': 'motion_csv_url', 'motion_plan.json': 'motion_json_url',
}


def output_path(project, render_id, filename):
    if not (SAFE_ID.fullmatch(render_id) and render_id.startswith('v-') and
            (filename in OUTPUT_FILES or filename in VIDEO_FILES)):
        raise ValueError('非法媒体路径')
    path = project.resolve() / 'renders' / render_id / filename
    if path.resolve() != path:
        raise ValueError('输出文件路径与记录不匹配')
    return path


def check_output_source(path, render_id, system):
    """Bind an archive download to its source, even if the editor switched drivers."""
    if not system or not SAFE_ID.fullmatch(system):
        raise ValueError('缺少有效的输出驱动编号')
    record = read_json(output_path(path, render_id, 'render.json'))
    project = load_project(path, system=system)
    if (not isinstance(record, dict) or record.get('id') != render_id or
            record.get('source_system') != system or
            not project.get('alignment') or record.get('source_alignment') != project['alignment']):
        raise ValueError('视频与原始预测的来源或时间基准不一致')
    for name in ('audio_sha256', 'model_sha256', 'raw_sha256'):
        expected = project.get(name)
        if (not isinstance(expected, str) or len(expected) != 64 or
                any(c not in '0123456789abcdefABCDEF' for c in expected) or record.get(name) != expected):
            raise ValueError('无法核对视频与原始预测的来源，请检查输出记录')
    audio = (path / project['audio_file']).resolve()
    if not audio.is_relative_to(path.resolve()) or digest(audio) != project['audio_sha256']:
        raise ValueError('音频与生成视频时的记录不一致')


def verify_output(project, request):
    """Compare two published files with the manifest the editor last saw."""
    render_id = request.get('render_id')
    if not isinstance(render_id, str):
        raise ValueError('请选择需要核对的视频')
    manifest = output_path(project, render_id, 'render.json')
    record = read_json(manifest)
    if (not isinstance(record, dict) or record.get('id') != render_id or
            record.get('video_file') != 'output.mp4' or
            str(record.get('status')).lower() not in ('succeeded', 'success', 'completed', 'complete', 'done') or
            any(record.get(k) != request.get(k) for k in ('video_sha256', 'csv_sha256'))):
        raise ValueError('输出记录已变更或不完整，请刷新输出列表后重新核对')

    def signature(path):
        stat = path.stat()
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns

    result = {'project_id': project.name, 'render_id': render_id}
    checked = {}
    for key, filename in (('video', 'output.mp4'), ('csv', 'frame_values.csv')):
        expected = record.get(key + '_sha256')
        if record.get(key + '_file') != filename:
            result[key] = 'unrecorded'
            continue
        try:
            file = output_path(project, render_id, filename)
            before = signature(file)
            if not file.is_file() or not before[2]:
                result[key] = 'unavailable'
            elif not (isinstance(expected, str) and len(expected) == 64 and
                      all(c in '0123456789abcdefABCDEF' for c in expected)):
                result[key] = 'unrecorded'
            else:
                checked[key] = file, before
                result[key] = 'match' if digest(file) == expected.lower() else 'mismatch'
        except (OSError, ValueError, RuntimeError):
            result[key] = 'unavailable'
    # A long video can be replaced while the second file is being checked.
    for key, (file, before) in checked.items():
        try:
            if signature(file) != before:
                result[key] = 'changed'
        except OSError:
            result[key] = 'unavailable'
    if read_json(manifest) != record:
        raise ValueError('核对期间输出记录发生变化，请刷新输出列表后重试')
    return result


def _check_output_fields(item, duration):
    """Reject malformed display fields before they can break the entire editor.

    Legacy exports can omit the requested range, actual range and decoder log.
    The last complete frame may legitimately extend a little beyond the audio.
    """
    from .timeline import integer, number
    settings = item.get('settings', {})
    check = item.get('media_check') or {}
    if not isinstance(check, dict):
        raise ValueError('无效的解码记录')
    for fields in (item, settings, check):
        for key in ('source_system', 'revision', 'status', 'snapshot_id', 'error', 'warning', 'created_utc'):
            if fields.get(key) is not None and not isinstance(fields[key], str):
                raise ValueError('无效的输出字段 ' + key)
        for key in ('width', 'height', 'fps', 'frames', 'audio_samples'):
            if fields.get(key) is not None:
                integer(fields[key], key, 1)
    fps = settings.get('fps') or item.get('fps')
    last_frame_end = ((round(duration * 1e6) * fps + 999999) // 1000000) / fps if fps else duration
    for fields, prefix in ((settings, ''), (item, ''), (item, 'actual_')):
        start, end = fields.get(prefix + 'start'), fields.get(prefix + 'end')
        if start is not None and not 0 <= number(start, 'start') < duration:
            raise ValueError('输出起点超出歌曲范围')
        limit = last_frame_end if prefix else duration
        if end is not None and not (start or 0) < number(end, 'end') <= limit + 1e-6:
            raise ValueError('无效的输出终点')


def _output_record(project, project_id, render_id, duration):
    item = read_json(output_path(project, render_id, 'render.json'))
    if (not isinstance(item, dict) or item.get('id') != render_id or
            not isinstance(item.get('settings', {}), dict) or
            not isinstance(item.get('created_at', ''), str)):
        raise ValueError('输出记录标识或格式错误')
    # One non-finite value or invalid Unicode would break the full project response.
    json.dumps(item, ensure_ascii=False, allow_nan=False).encode('utf-8')
    _check_output_fields(item, duration)
    item = {k: v for k, v in item.items() if not k.endswith('_url')}
    prefix = f"/media/{project_id}/renders/{render_id}/"
    missing = []
    video = item.get('video_file')
    files = dict(OUTPUT_FILES)
    if video in VIDEO_FILES:
        files[video] = 'video_url'
    if item.get('csv_file') != 'frame_values.csv':
        del files['frame_values.csv']
    smooth = item.get('smoothing') or {}
    motion = item.get('motion') or {}
    if not isinstance(smooth, dict) or not isinstance(motion, dict):
        raise ValueError('输出配置格式错误')
    if not smooth.get('enabled'):
        del files['predictions_baseline.csv']
    if (item.get('motion_engine') or motion.get('engine')) != 'flow-v1':
        del files['motion_plan.csv'], files['motion_plan.json']
    for filename, key in files.items():
        try:
            source = output_path(project, render_id, filename)
            if source.is_file() and source.stat().st_size:
                item[key] = prefix + filename
        except (OSError, ValueError, RuntimeError):
            # Missing or inaccessible media should not hide other valid downloads.
            continue
    if video or item.get('status') == 'succeeded':
        if 'video_url' not in item:
            missing.append('视频')
    if item.get('csv_file') and 'csv_url' not in item:
        missing.append('逐帧数值')
    if item.get('status') == 'succeeded':
        if item.get('plan_key'):
            for key, label in (('effective_csv_url', '生效情绪'), ('visual_csv_url', '视觉计划')):
                if key not in item:
                    missing.append(label)
        for filename, label in (('predictions_baseline.csv', '制作平滑基线'),
                                ('motion_plan.csv', '运动计划 CSV'), ('motion_plan.json', '运动计划 JSON')):
            if filename in files and files[filename] not in item:
                missing.append(label)
    if missing:
        item['warning'] = '、'.join(missing) + '缺失、为空或无法访问。恢复文件后可刷新输出列表。'
    item.update({key: value for key, value in item.get('settings', {}).items()
                 if key in ('width','height','fps')})
    return item


def render_history(path, project_id, duration=None):
    """Report archive availability separately from live task state."""
    if duration is None:
        duration = load_project(path)['duration']
    renders = []
    for folder in sorted((path / 'renders').glob('v-*'), reverse=True):
        if not folder.is_dir():
            continue
        try:
            item = _output_record(path, project_id, folder.name, duration)
        except (OSError, ValueError, TypeError, RuntimeError, OverflowError):
            item = {'id':folder.name, 'status':'unavailable',
                    'error':'无法读取这份输出记录。请检查所在目录的 render.json，恢复后刷新输出列表。'}
        renders.append(item)
    # Consumers choose the last matching item as the newest. UUID order is random.
    renders.sort(key=lambda item: (item.get('created_at', ''), item['id']))
    return renders


def project_payload(path, revision_id=None, source_system=None):
    r = load_revision(path, revision_id)
    driver = source_system or r.get('source_system')
    p = load_project(path, system=driver)
    from .store import systems_metadata
    revisions = [load_revision(path, f.parent.name) for f in sorted((path / 'revisions').glob('r[0-9]*/revision.json'))]
    renders = render_history(path, p['id'], p['duration'])
    systems = systems_metadata(path)
    for item in systems:
        item['raw_csv_url'] = f"/api/projects/{p['id']}/raw?source_system={item['id']}"
    return {'project': p, 'revision': r, 'revisions': revisions, 'renders': renders,
            'systems': systems,
            'timeline': timeline_payload(path, revision=r['id'], source_system=driver)}


def make_server(projects=DEFAULT_PROJECTS, port=8768, start_queue=True):
    root = Path(projects).resolve()
    root.mkdir(parents=True, exist_ok=True)
    token = secrets.token_urlsafe(32)
    manager = JobManager(root) if start_queue else None
    verification = Lock()
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(10)

        def log_message(self, format, *args):
            pass

        def allowed_host(self):
            return self.headers.get('Host') in (f'127.0.0.1:{self.server.server_port}',
                                               f'localhost:{self.server.server_port}')

        def json_response(self, value, status=200):
            body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            if self.command != 'HEAD':
                self.wfile.write(body)

        def send_file(self, path):
            size = path.stat().st_size
            start, end, status = 0, size - 1, 200
            requested = self.headers.get('Range')
            if requested:
                import re
                match = re.fullmatch(r'bytes=(\d+)-(\d*)', requested)
                if not match:
                    self.json_response({'error': 'Unsupported range'}, 416)
                    return
                start = int(match[1])
                end = min(size - 1, int(match[2]) if match[2] else size - 1)
                if not 0 <= start <= end:
                    self.json_response({'error': 'Range outside file'}, 416)
                    return
                status = 206
            self.send_response(status)
            self.send_header('Content-Type', mimetypes.guess_type(path.name)[0] or 'application/octet-stream')
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Length', str(max(0, end - start + 1)))
            if status == 206:
                self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            if path.suffix == '.html':
                self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self'; media-src 'self' blob:; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            if self.command == 'HEAD':
                return
            with open(path, 'rb') as f:
                f.seek(start)
                remaining = end - start + 1
                while remaining > 0:
                    chunk = f.read(min(65536, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

        def do_GET(self):
            try:
                if not self.allowed_host():
                    self.json_response({'error': '只允许本机访问'}, 403)
                    return
                url = urlparse(self.path)
                parts = unquote(url.path).strip('/').split('/')
                if url.path == '/api/bootstrap':
                    self.json_response({'projects': list_projects(root), 'token': token,
                                        'version': 'V3 workbench', 'training_enabled': False})
                elif url.path == '/api/sources':
                    self.json_response(source_catalog())
                elif parts == ['api', 'jobs']:
                    # Keep the existing full-record interface for diagnostics.
                    summary = parse_qs(url.query).get('view') == ['summary']
                    self.json_response({'jobs': manager.list(view='summary' if summary else 'full') if manager else []})
                elif len(parts) == 4 and parts[:2] == ['api', 'jobs'] and parts[3] == 'log':
                    if manager is None:
                        self.json_response({'error': '当前服务未启动任务队列'}, 503)
                        return
                    limit = int(parse_qs(url.query).get('limit', ['16384'])[0])
                    self.json_response(manager.log(parts[2], limit))
                elif len(parts) == 3 and parts[:2] == ['api', 'projects']:
                    project = resolve_project(root, parts[2])
                    query = parse_qs(url.query)
                    revision = query.get('revision', [None])[0]
                    self.json_response(project_payload(project, revision, query.get('source_system', [None])[0]))
                elif len(parts) == 4 and parts[:2] == ['api', 'projects'] and parts[3] == 'renders':
                    project = resolve_project(root, parts[2])
                    info = load_project(project)
                    self.json_response({'project_id': info['id'],
                                        'renders': render_history(project, info['id'], info['duration'])})
                elif len(parts) == 4 and parts[:2] == ['api', 'projects'] and parts[3] == 'raw':
                    import csv
                    import io
                    from .store import load_raw
                    path = resolve_project(root, parts[2])
                    query = parse_qs(url.query, keep_blank_values=True)
                    system = query.get('source_system',[None])[0]
                    filename = 'original_predictions.csv'
                    if 'render_id' in query:
                        if len(query['render_id']) != 1 or len(query.get('source_system', [])) != 1:
                            raise ValueError('请指定唯一的输出和驱动模型')
                        render_id = query['render_id'][0]
                        check_output_source(path, render_id, system)
                        filename = f'{render_id}_{system}_original_predictions.csv'
                    raw = load_raw(path,system=system)
                    stream = io.StringIO(newline='')
                    writer = csv.writer(stream)
                    writer.writerow(['time_seconds','valence','arousal','valence_valid','arousal_valid'])
                    for t, values, mask in zip(raw.times_us,raw,raw.mask):
                        writer.writerow([int(t)/1e6,*[float(v) if valid else '' for v,valid in zip(values,mask)],*map(bool,mask)])
                    data = stream.getvalue().encode('utf-8-sig')
                    self.send_response(200)
                    self.send_header('Content-Type','text/csv; charset=utf-8')
                    self.send_header('Content-Disposition',f'attachment; filename="{filename}"')
                    self.send_header('Content-Length',str(len(data)))
                    self.send_header('Cache-Control','no-store')
                    self.end_headers()
                    if self.command != 'HEAD':self.wfile.write(data)
                elif len(parts) >= 3 and parts[0] == 'media':
                    project = resolve_project(root, parts[1])
                    if parts[2:] == ['audio']:
                        path = project / load_project(project)['audio_file']
                    else:
                        if len(parts) != 5 or parts[2] != 'renders':
                            raise ValueError('非法媒体路径')
                        path = output_path(project, parts[3], parts[4])
                    if not path.resolve().is_relative_to(project.resolve()):
                        raise ValueError('媒体路径越界')
                    self.send_file(path)
                elif url.path in ('/', '/index.html', '/app.js', '/timeline-math.js', '/motion-math.js', '/workbench-state.js', '/style.css'):
                    self.send_file(WEB_ROOT / ('index.html' if url.path == '/' else url.path[1:]))
                else:
                    self.json_response({'error': 'Not found'}, 404)
            except JobRecordsUnavailable as exc:
                self.json_response({'error': str(exc)}, 503)
            except (ValueError, KeyError) as exc:
                self.json_response({'error': str(exc)}, 400)
            except FileNotFoundError as exc:
                self.json_response({'error': str(exc)}, 404)
            except (ConnectionError, BrokenPipeError):
                pass
            except Exception as exc:
                self.json_response({'error': str(exc)}, 500)

        def do_HEAD(self):
            self.do_GET()

        def do_POST(self):
            try:
                # Drain a bounded body before rejecting auth (Windows avoids a
                # reset that would hide the HTTP rejection from the browser).
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 1024 * 1024:
                    raise ValueError('请求体大小非法')
                encoded = self.rfile.read(length)
                if len(encoded) != length:
                    raise ValueError('请求体不完整')
                origin = self.headers.get('Origin')
                allowed = (None, f'http://127.0.0.1:{self.server.server_port}', f'http://localhost:{self.server.server_port}')
                if not self.allowed_host() or origin not in allowed or not secrets.compare_digest(self.headers.get('X-Studio-Token', ''), token):
                    self.json_response({'error': '请求未授权；请刷新本机编辑器'}, 403)
                    return
                if self.headers.get_content_type() != 'application/json':
                    raise ValueError('需要 application/json')
                body = json.loads(encoded)
                if not isinstance(body, dict):
                    raise ValueError('请求体必须为对象')
                parts = urlparse(self.path).path.strip('/').split('/')
                if parts == ['api', 'plan-release']:
                    if manager is None:
                        self.json_response({'error': '当前服务未启动规划队列'}, 503)
                        return
                    self.json_response(manager.release_plan(body.get('consumer_id'), body.get('consumer_seq')))
                elif parts in (['api', 'import-analysis'], ['api', 'import-v2']):
                    if manager is None:
                        self.json_response({'error': '当前服务未启动任务队列'}, 503)
                        return
                    if parts[-1] == 'import-analysis':
                        from tools.train_next_v2.v3_studio.store import project_path
                        source = project_path(body['analysis_id'])
                        args = {'analysis_dir': str(source), 'name': body.get('name'),
                                'source_system': body.get('source_system', 'b01'), 'seed':body.get('seed',42)}
                        kind = 'import_analysis'
                    else:
                        source = Path(body['path']).resolve()
                        if not source.is_relative_to(WORKSPACE / 'data/v2.0/projects'):
                            raise ValueError('只允许导入现有 V2 项目目录')
                        args = {'source_dir': str(source), 'name': body.get('name')}
                        kind = 'import_v2'
                    self.json_response(manager.submit(kind, args), 202)
                elif parts == ['api', 'projects']:
                    if manager is None:
                        self.json_response({'error': '当前服务未启动任务队列'}, 503)
                        return
                    from .timeline import integer
                    integer(body.get('seed', 42), 'seed')
                    if not isinstance(body.get('audio_path'), str):
                        raise ValueError('audio_path 文件不存在')
                    audio = Path(body['audio_path']).resolve()
                    if not audio.is_relative_to(WORKSPACE) or not audio.is_file():
                        raise ValueError('请选择 Vm 内已有音频文件')
                    if body.get('device', 'cpu') not in ('cpu', 'cuda') or type(body.get('include_v2', False)) is not bool:
                        raise ValueError('计算设备或旧版对照选项非法')
                    payload = {key:body[key] for key in ('name','device','include_v2','seed') if key in body}
                    payload['audio_path'] = str(audio)
                    self.json_response(manager.submit('analyze', payload), 202)
                elif len(parts) == 4 and parts[:2] == ['api', 'projects']:
                    path = resolve_project(root, parts[2])
                    if parts[3] == 'verify-output':
                        # This is an explicit disk scan. Keep ordinary lookups and
                        # downloads independent, even when multiple tabs are open.
                        if not verification.acquire(blocking=False):
                            self.json_response({'error': '另一个文件正在核对中，请稍后重试'}, 409)
                            return
                        try:
                            result = verify_output(path, body)
                        finally:
                            verification.release()
                        self.json_response(result)
                    elif parts[3] == 'revisions':
                        base = load_revision(path, body['base_revision'])
                        source_system = body.get('source_system', base.get('source_system'))
                        smoothing = body.get('smoothing')
                        motion_args = {'motion':base.get('motion') if body['motion'] is None else body['motion']} if 'motion' in body else (
                            {'motion':base['motion']} if base.get('motion',{}).get('engine')=='flow-v1' else {})
                        validate_preview(path, body['edits'], smoothing=smoothing, source_system=source_system, **motion_args)
                        self.json_response(save_revision(path, body['base_revision'], body['edits'],
                                                         smoothing=smoothing, source_system=source_system, **motion_args), 201)
                    elif parts[3] == 'preview':
                        base = load_revision(path, body['base_revision'])
                        motion_args = {'motion':base.get('motion') if body['motion'] is None else body['motion']} if 'motion' in body else (
                            {'motion':base['motion']} if base.get('motion',{}).get('engine')=='flow-v1' else {})
                        self.json_response(validate_preview(path, body['edits'], smoothing=body.get('smoothing'),
                            source_system=body.get('source_system',base.get('source_system')),
                            view=self.headers.get('X-Studio-Preview', 'full'), **motion_args))
                    elif parts[3] == 'motion-plan':
                        base = load_revision(path, body['base_revision'])
                        from .store import load_raw
                        from .timeline import validate_edits
                        from .smoothing import validate_smoothing, emotion_values, check_times
                        from .motion import build_motion_plan
                        system = body.get('source_system',base.get('source_system'))
                        p = load_project(path, system=system)
                        raw = load_raw(path, system=system)
                        edits = validate_edits(body['edits'],p['duration_us'])
                        smoothing = validate_smoothing(body.get('smoothing',base.get('smoothing')))
                        emotion_values(raw,check_times(raw,p['duration_us'],edits,p['step_us'],smoothing),edits,p['step_us'],smoothing)
                        chosen_motion = base.get('motion') if body.get('motion') is None else body['motion']
                        self.json_response(build_motion_plan(path,raw,edits,smoothing,chosen_motion,source_system=system))
                    elif parts[3] == 'visual-plan':
                        from .timeline import validate_edits
                        base = load_revision(path, body['base_revision'])
                        system = body.get('source_system',base.get('source_system'))
                        p = load_project(path, system=system)
                        purpose = body.get('purpose', 'confirmed')
                        consumer_id = body.get('consumer_id')
                        validate_consumer(consumer_id, purpose)
                        consumer_seq = body.get('consumer_seq')
                        validate_consumer_seq(consumer_id, consumer_seq)
                        smoothing = body.get('smoothing')
                        edits = validate_edits(body['edits'], p['duration_us'])
                        timeline_payload(path, edits=edits, smoothing=smoothing, motion={'engine':'legacy'},source_system=system)
                        cached = cached_visual_plan(path, edits, smoothing=smoothing,source_system=system)
                        if cached is not None:
                            if manager is not None:
                                accepted = manager.accept_cached_plan(p['id'] + ':' + cached['key'],
                                                                      consumer_id, purpose, consumer_seq)
                                if accepted['status'] == 'superseded':
                                    self.json_response(accepted)
                                    return
                            self.json_response({'status': 'ready', 'plan': cached})
                        elif manager is None:
                            self.json_response({'error': '当前服务未启动规划队列'}, 503)
                        else:
                            key = planning_key(path, edits, smoothing=smoothing,source_system=system)
                            job = manager.request_plan({'project_id': p['id'],
                                'base_revision': body['base_revision'], 'edits': edits,
                                'smoothing': smoothing, 'source_system':system}, p['id'] + ':' + key,
                                consumer_id=consumer_id, purpose=purpose, consumer_seq=consumer_seq)
                            if job['status'] == 'superseded':
                                self.json_response(job)
                                return
                            self.json_response({'status': 'queued', 'job_id': job['id'], 'emotion_key': key}, 202)
                    elif parts[3] == 'previews':
                        if manager is None:
                            self.json_response({'error': '当前服务未启动任务队列'}, 503)
                            return
                        from .pipeline import create_preview_snapshot
                        if set(body) - (RENDER_FIELDS | {'base_revision', 'edits', 'smoothing', 'edit_id', 'motion', 'motion_edit_id','source_system'}):
                            raise ValueError('局部预览含未知参数。请直接填写起止时间、尺寸和帧率，不要嵌套 options。')
                        if not body.get('base_revision'):
                            raise ValueError('请选择已保存的基础修订')
                        snapshot = create_preview_snapshot(path, body['base_revision'], body['edits'],
                                                           smoothing=body.get('smoothing'), edit_id=body.get('edit_id'),
                                                           source_system=body.get('source_system'),
                                                           options={k:body[k] for k in RENDER_FIELDS if k in body},
                                                           **{k:body[k] for k in ('motion','motion_edit_id') if k in body})
                        job = manager.submit('preview', {'project_id': parts[2],
                                             'snapshot_id': snapshot['id'], 'options': snapshot['options']})
                        self.json_response(job, 202)
                    elif parts[3] == 'renders':
                        if manager is None:
                            self.json_response({'error': '当前服务未启动任务队列'}, 503)
                            return
                        p = load_project(path)
                        if 'revision' in body and not body['revision']:
                            raise ValueError('请指定有效的修订编号，或省略 revision 使用当前修订')
                        revision = load_revision(path, body.get('revision'))
                        options = validate_render_options(p, {k:v for k,v in body.items() if k != 'revision'})
                        self.json_response(manager.submit('render', {'project_id': parts[2], 'revision': revision['id'], 'options': options}), 202)
                    else:
                        self.json_response({'error': 'Not found'}, 404)
                elif len(parts) == 4 and parts[:2] == ['api', 'jobs'] and parts[3] == 'cancel':
                    if manager is None:
                        self.json_response({'error': '当前服务未启动任务队列'}, 503)
                        return
                    self.json_response(manager.cancel(parts[2]))
                elif len(parts) == 4 and parts[:2] == ['api', 'jobs'] and parts[3] == 'retry':
                    if manager is None:
                        self.json_response({'error': '当前服务未启动任务队列'}, 503)
                        return
                    self.json_response(manager.retry(parts[2]), 202)
                else:
                    self.json_response({'error': 'Not found'}, 404)
            except JobRecordsUnavailable as exc:
                self.json_response({'error': str(exc)}, 503)
            except RevisionConflict as exc:
                self.json_response({'error': str(exc), 'code': 'revision_conflict'}, 400)
            except (ValueError, KeyError, TypeError) as exc:
                self.json_response({'error': str(exc)}, 400)
            except FileNotFoundError as exc:
                self.json_response({'error': str(exc)}, 404)
            except Exception as exc:
                self.json_response({'error': str(exc)}, 500)
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    server.manager = manager
    return server


def serve(projects=DEFAULT_PROJECTS, port=8768):
    # Prevent two queue schedulers for the same project collection.
    root = Path(projects).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with project_lock(root):
        server = make_server(root, port)
        print(f'MusicVisualization Studio V3: http://127.0.0.1:{server.server_port}', flush=True)
        print('仅本机访问；关闭网页不会停止生成。Ctrl+C 关闭服务。', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.manager.close()
            server.server_close()
