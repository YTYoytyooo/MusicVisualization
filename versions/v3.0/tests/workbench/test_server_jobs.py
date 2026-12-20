"""Real loopback API and durable queue registration contracts."""
import http.client
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch
import wave
import numpy as np
from tools.train_next_v2.v3_studio import store as studio_store
from tools.train_next_v2.v3_workbench.studio import store, jobs, server
from tools.train_next_v2.v3_workbench.studio.paths import WORKSPACE, PYTHON


class ServerJobTests(unittest.TestCase):
    def setUp(self):
        base = WORKSPACE / 'data/v3.0/test-workbench'
        base.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        # Exercise the real launch digest against an isolated fixture. No
        # production model, manifest, or inference is needed by this server.
        self.manifest = self.root / 'manifest.json'
        store.atomic_json(self.manifest, {'kind': 'synthetic', 'revision': 1})
        manifest_patch = patch.object(studio_store, 'MANIFEST', self.manifest)
        manifest_patch.start()
        self.addCleanup(manifest_patch.stop)
        audio = self.root / 'tone.wav'
        with wave.open(str(audio), 'wb') as f:
            f.setnchannels(1); f.setsampwidth(2); f.setframerate(8000)
            f.writeframes(np.zeros(8000, dtype='<i2').tobytes())
        self.project = store.create_project(self.root/'works', 'contract', audio, None, None,
            {'duration':1., 'tempo':120., 'beat_times':[0., .5]}, systems={
                'b01': {'values':[[.2,.3],[.4,.5]], 'times_us':[0,500000], 'step_us':500000,
                        'model_sha256':'1'*64},
                'v2': {'values':np.zeros((10,2)), 'times_us':np.arange(10)*100000,
                       'step_us':100000, 'model_sha256':'2'*64}}, source_system='b01',
            provenance={'kind':'synthetic'})
        self.http = server.make_server(self.root/'works', 0, start_queue=False)
        self.thread = threading.Thread(target=self.http.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.close_http)
        self.token = self.request('/api/bootstrap')[1]['token']

    def close_http(self):
        self.http.shutdown(); self.http.server_close(); self.thread.join()

    def request(self, route, body=None, method=None, headers=None):
        c = http.client.HTTPConnection('127.0.0.1', self.http.server_port, timeout=10)
        try:
            h = dict(headers or {})
            if body is not None:
                h.setdefault('Content-Type','application/json')
                h.setdefault('X-Studio-Token',getattr(self,'token',''))
            c.request(method or ('POST' if body is not None else 'GET'), route,
                      json.dumps(body) if body is not None else None, h)
            r = c.getresponse(); data = r.read()
            return r.status, json.loads(data) if data and 'application/json' in r.getheader('Content-Type','') else data, dict(r.getheaders())
        finally:
            c.close()

    def test_driver_fetch_does_not_change_current_revision(self):
        current = store.load_revision(self.project)
        code, body, _ = self.request('/api/projects/'+self.project.name+'?source_system=v2')
        self.assertEqual(code,200)
        self.assertEqual(body['timeline']['source_system'],'v2')
        self.assertEqual(body['timeline']['step_us'],100000)
        self.assertEqual(len(body['timeline']['source_raw']),10)
        self.assertEqual(body['revision']['source_system'],'b01')
        self.assertEqual(store.load_revision(self.project),current)

    def test_render_history_matches_project_without_loading_raw_curves(self):
        root = self.project/'renders'
        for render_id, created in [('v-zzz','2026-02'), ('v-aaa','2026-03'), ('v-bbb','2026-03')]:
            folder = root/render_id
            store.atomic_json(folder/'render.json', {
                'id':render_id, 'created_at':created, 'revision':'r000000',
                'settings':{'width':640,'height':360,'fps':30},
                'status':'succeeded','video_file':'output.mp4','csv_file':'frame_values.csv'})
            for filename in ('preview.png', 'output.mp4', 'frame_values.csv'):
                (folder / filename).write_bytes(b'present')
        route = '/api/projects/' + self.project.name
        code, full, _ = self.request(route)
        self.assertEqual(code, 200)
        with patch.object(server,'timeline_payload',side_effect=AssertionError('unexpected timeline')):
            code, short, _ = self.request(route+'/renders')
        self.assertEqual(code, 200)
        self.assertEqual(short, {'project_id':self.project.name, 'renders':full['renders']})
        self.assertEqual([r['id'] for r in short['renders']], ['v-zzz','v-aaa','v-bbb'])
        last = short['renders'][-1]
        self.assertEqual((last['width'], last['height'], last['fps']), (640,360,30))
        self.assertTrue(last['preview_url'].endswith('/v-bbb/preview.png'))
        self.assertTrue(last['video_url'].endswith('/v-bbb/output.mp4'))
        self.assertTrue(last['csv_url'].endswith('/v-bbb/frame_values.csv'))
        self.assertLess(len(json.dumps(short)), len(json.dumps(full)))
        self.assertEqual(self.request('/api/projects/../renders')[0], 400)

    def test_file_verification_is_explicit_and_checks_both_downloads(self):
        folder = self.project/'renders/v-check'
        folder.mkdir(parents=True)
        video, csv = folder/'output.mp4', folder/'frame_values.csv'
        video.write_bytes(b'video')
        csv.write_bytes(b'frame')
        record = dict(id=folder.name, status='succeeded', video_file=video.name, csv_file=csv.name,
                      video_sha256=store.digest(video), csv_sha256=store.digest(csv))
        store.atomic_json(folder/'render.json', record)
        path = '/api/projects/' + self.project.name
        route = path + '/verify-output'
        body = dict(render_id=folder.name, video_sha256=record['video_sha256'], csv_sha256=record['csv_sha256'])
        with patch.object(server, 'digest', side_effect=AssertionError('unexpected file scan')):
            self.assertEqual(self.request(path+'/renders')[0], 200)
            self.assertEqual(self.request(route, body, headers={'X-Studio-Token':'bad'})[0], 403)
            self.assertEqual(self.request(route, dict(body, render_id='../outside'))[0], 400)
            self.assertEqual(self.request(route, dict(body, csv_sha256='0'*64))[0], 400)
        def check(a, b):
            code, response, _ = self.request(route, body)
            self.assertEqual(code, 200, response)
            self.assertEqual(response, dict(project_id=self.project.name, render_id=folder.name, video=a, csv=b))
        check('match', 'match')
        csv.write_bytes(b'Frame')
        check('match', 'mismatch')
        video.write_bytes(b'Video')
        csv.write_bytes(b'')
        check('mismatch', 'unavailable')
        self.assertEqual(store.read_json(folder/'render.json'), record)
        record.pop('csv_sha256')
        body.pop('csv_sha256')
        store.atomic_json(folder/'render.json', record)
        csv.write_bytes(b'frame')
        check('mismatch', 'unrecorded')
        with patch.object(server, 'digest', side_effect=PermissionError):
            check('unavailable', 'unrecorded')

    def test_verification_detects_replacement_and_serializes_scans(self):
        folder = self.project/'renders/v-replace'
        folder.mkdir(parents=True)
        video, csv = folder/'output.mp4', folder/'frame_values.csv'
        video.write_bytes(b'video')
        csv.write_bytes(b'frame')
        record = dict(id=folder.name, status='succeeded', video_file=video.name, csv_file=csv.name,
                      video_sha256=store.digest(video), csv_sha256=store.digest(csv))
        store.atomic_json(folder/'render.json', record)
        route = '/api/projects/' + self.project.name + '/verify-output'
        body = dict(render_id=folder.name, video_sha256=record['video_sha256'], csv_sha256=record['csv_sha256'])
        def replace_while_reading(file):
            if file == csv:
                self.assertEqual(self.request(route, body)[0], 409)
                video.write_bytes(b'other video')
            return store.digest(file)
        with patch.object(server, 'digest', side_effect=replace_while_reading):
            code, response, _ = self.request(route, body)
            self.assertEqual(code, 200, response)
            self.assertEqual(response['video'], 'changed')
            self.assertEqual(response['csv'], 'match')
        def replace_manifest(file):
            store.atomic_json(folder/'render.json', dict(record, status='failed'))
            return store.digest(file)
        with patch.object(server, 'digest', side_effect=replace_manifest):
            self.assertEqual(self.request(route, body)[0], 400)
        self.assertEqual(self.request(route, body)[0], 400)

    def test_render_history_isolates_unreadable_records_and_absent_media(self):
        root = self.project/'renders'
        folder = root / 'v-partial'
        record = {'id':folder.name, 'status':'succeeded', 'video_file':'output.mp4',
                  'csv_file':'frame_values.csv', 'motion_engine':'flow-v1',
                  'smoothing':{'enabled':True}, 'video_url':'/stale', 'motion_json_url':'/stale'}
        store.atomic_json(folder/'render.json', record)
        for name in ('output.mp4', 'frame_values.csv'):
            (folder/name).touch()
        for name in ('motion_plan.csv', 'predictions_baseline.csv'):
            (folder/name).write_bytes(b'present')
        for rid, data in [('v-bad','{'), ('v-list','[]'), ('v-other',json.dumps(record)),
                          ('v-nan','{"id":"v-nan","fps":NaN}'), ('v-wrong','{"id":"v-wrong","settings":1}')]:
            (root/rid).mkdir()
            (root/rid/'render.json').write_text(data, encoding='utf-8')
        (root/'v-empty').mkdir()
        route = '/api/projects/' + self.project.name
        code, body, _ = self.request(route)
        self.assertEqual(code, 200)
        self.assertEqual(body['renders'], self.request(route+'/renders')[1]['renders'])
        rows = {r['id']:r for r in body['renders']}
        self.assertEqual(len(rows),7)
        partial = rows.pop(folder.name)
        for item in rows.values():
            self.assertEqual(item['status'],'unavailable')
            self.assertTrue(item['error'])
        self.assertEqual(partial['status'],'succeeded')
        self.assertIn('视频',partial['warning'])
        for key in ('video_url','csv_url','motion_json_url'):
            self.assertNotIn(key, partial)
        for key in ('motion_csv_url','baseline_csv_url'):
            self.assertEqual(self.request(partial[key])[1],b'present')
        for name in ('output.mp4','frame_values.csv','motion_plan.json'):
            (folder/name).write_bytes(b'{}')
        fresh = next(r for r in self.request(route+'/renders')[1]['renders'] if r['id']==folder.name)
        self.assertNotIn('warning',fresh)
        for key in ('video_url','csv_url','motion_json_url'):
            self.assertIn('/renders/v-partial/',fresh[key])
            self.assertEqual(self.request(fresh[key])[0],200)
        self.assertEqual(store.read_json(folder/'render.json'), record)

    def test_archive_field_errors_do_not_hide_other_outputs(self):
        root = self.project/'renders'
        invalid = [
            {'settings':{'width':{'toString':'bad'}}}, {'status':{'toString':123}},
            {'actual_start':-1}, {'actual_start':1.0}, {'actual_start':.5, 'actual_end':.4},
            {'settings':{'start':.8, 'end':.6}}, {'actual_end':1.01, 'settings':{'fps':30}},
            {'settings':{'fps':True}}, {'media_check':{'audio_samples':[1]}},
            {'source_system':[]}, {'created_utc':{}}, {'actual_start':10**500},
        ]
        for i, fields in enumerate(invalid):
            rid = 'v-invalid-' + str(i)
            store.atomic_json(root/rid/'render.json', dict(fields, id=rid))
        store.atomic_json(root/'v-old/render.json', {'id':'v-old', 'status':'done'})
        current = root/'v-current'
        store.atomic_json(current/'render.json', {'id':current.name, 'status':'succeeded',
            'video_file':'output.mp4', 'plan_key':'saved', 'actual_start':.8, 'actual_end':1.,
            'settings':{'fps':30}})
        (current/'output.mp4').write_bytes(b'video')
        route = '/api/projects/' + self.project.name
        code, full, _ = self.request(route)
        self.assertEqual(code, 200)
        self.assertEqual(full['renders'], self.request(route+'/renders')[1]['renders'])
        rows = {row['id']:row for row in full['renders']}
        self.assertEqual(rows.pop('v-old')['status'], 'done')
        row = rows.pop('v-current')
        self.assertIn('生效情绪',row['warning'])
        self.assertIn('视觉计划',row['warning'])
        self.assertEqual(self.request(row['video_url'])[0],200)
        self.assertEqual(len(rows),len(invalid))
        self.assertTrue(all(r['status']=='unavailable' for r in rows.values()))
        # A recording ending between frame edges can include its last frame.
        for name in ('predictions_effective.csv','visual_plan.csv'):
            (current/name).write_bytes(b'values')
        fixed = server.render_history(self.project,self.project.name,duration=.99)
        row = next(item for item in fixed if item['id']==current.name)
        self.assertNotIn('warning',row)
        self.assertEqual(row['status'],'succeeded')

    def test_render_downloads_only_use_expected_names(self):
        folder = self.project / 'renders' / 'v-archive'
        store.atomic_json(folder/'render.json', {'id':folder.name,'status':'succeeded',
            'video_file':'../output.mp4','csv_file':'render.json','baseline_csv_url':'/stale'})
        for name in ('predictions_baseline.csv','motion_plan.csv','output.mp4'):
            (folder/name).write_bytes(b'present')
        row, = server.render_history(self.project,self.project.name)
        self.assertEqual([k for k in row if k.endswith('_url')],['manifest_url'])
        self.assertIn('逐帧数值',row['warning'])
        for name in ('../v-archive','..','v-archive/../v-archive'):
            with self.assertRaises(ValueError):
                server.output_path(self.project,name,'output.mp4')

    def test_preview_views_share_validation_and_default_is_full(self):
        route = '/api/projects/' + self.project.name + '/preview'
        base = store.load_revision(self.project)
        body = {'base_revision':base['id'], 'edits':[], 'source_system':'v2'}
        def get(view, **changes):
            return self.request(route, {**body, **changes}, headers={'X-Studio-Preview':view})[:2]
        code, full, _ = self.request(route, body)
        self.assertEqual(code, 200)
        self.assertEqual(get('full'), (200, full))
        self.assertEqual(len(full['source_raw']), 10)
        identity = {'raw_sha256':full['raw_sha256'], 'source_system':'v2', 'source_count':10}
        self.assertEqual(get('validate'), (200, identity))
        self.assertEqual(get('motion'), (200, {**identity, 'motion':full['motion']}))
        self.assertEqual(get('unknown')[0], 400)
        bad = dict(id='offset', layer='emotion', field='valence', operation='interval_offset',
                   start_us=0, end_us=900000, value=.9, transition_in_us=0, transition_out_us=0)
        for changes in ({'edits':[bad], 'source_system':'b01'},
                        {'motion':{'engine':'unknown'}},
                        {'edits':[{**bad, 'layer':'visual', 'field':'brightness'}]}):
            error = get('full', **changes)
            self.assertEqual(error[0],400)
            for view in ('validate', 'motion'):
                self.assertEqual(get(view, **changes), error)
        self.assertEqual(store.load_revision(self.project), base)
        # A broken comparison must still prevent validation of an intact driver.
        (self.project/'analysis/b01_raw.npz').write_bytes(b'damaged')
        for view in ('full', 'validate', 'motion'):
            code, error = get(view)
            self.assertEqual(code, 400)
            self.assertIn('原始预测校验失败', error['error'])

    def test_driver_save_is_new_revision_and_stale_write_rejected(self):
        route='/api/projects/'+self.project.name+'/revisions'
        base=store.load_revision(self.project)['id']
        code, result, _=self.request(route,{'base_revision':base,'edits':[],'source_system':'v2'})
        self.assertEqual(code,201,result)
        self.assertEqual(store.load_revision(self.project)['source_system'],'v2')
        code, conflict, _ = self.request(route,{'base_revision':base,'edits':[]})
        self.assertEqual(code, 400)
        self.assertEqual(conflict['code'], 'revision_conflict')
        self.assertEqual(store.load_revision(self.project)['id'],result['id'])
        self.assertEqual(store.load_revision(self.project,base)['source_system'],'b01')

    def test_head_range_and_request_authority(self):
        route='/media/'+self.project.name+'/audio'
        code, body, headers=self.request(route,method='HEAD',headers={'Range':'bytes=0-15'})
        self.assertEqual((code,body,headers['Content-Length']),(206,b'', '16'))
        self.assertEqual(len(self.request(route,headers={'Range':'bytes=0-15'})[1]),16)
        self.assertEqual(self.request('/api/bootstrap',headers={'Host':'outside.invalid'})[0],403)
        self.assertEqual(self.request('/api/projects/'+self.project.name+'/preview',
            {'edits':[]},headers={'Origin':'https://outside.invalid'})[0],403)
        self.assertEqual(self.request('/api/projects/..')[0],400)

    def test_reset_driver_does_not_apply_incompatible_old_offsets(self):
        route='/api/projects/'+self.project.name
        base=store.load_revision(self.project)['id']
        edits=[dict(id='offset',layer='emotion',field='valence',operation='interval_offset',
                    start_us=0,end_us=900000,value=.9,transition_in_us=0,transition_out_us=0)]
        code,saved,_=self.request(route+'/revisions',{'base_revision':base,'source_system':'v2','edits':edits})
        self.assertEqual(code,201,saved)
        body={'base_revision':saved['id'],'source_system':'b01','edits':edits}
        self.assertEqual(self.request(route+'/preview',body)[0],400)
        body['edits']=[]
        self.assertEqual(self.request(route+'/preview',body)[0],200)
        self.assertEqual(self.request(route+'/revisions',body)[0],201)
        self.assertEqual(store.load_revision(self.project)['source_system'],'b01')

    def test_state_boundary_module_is_served_with_ui(self):
        code,body,headers=self.request('/workbench-state.js')
        self.assertEqual(code,200)
        self.assertIn(b'prepareSwitch',body)
        self.assertIn('javascript',headers['Content-Type'])

    def test_audio_geometry_counts_pcm_eof_instead_of_container_estimate(self):
        import soundfile as sf
        original = sf.SoundFile
        class EstimatedHeader:
            frames=9_999_999
            def __init__(self,*args,**kwargs):self.stream=original(*args,**kwargs);self.samplerate=self.stream.samplerate
            def __enter__(self):return self
            def __exit__(self,*args):self.stream.close()
            def read(self,*args,**kwargs):return self.stream.read(*args,**kwargs)
        audio=self.project/store.load_project(self.project)['audio_file']
        with patch.object(sf,'SoundFile',EstimatedHeader):
            p=store.create_project(self.root/'works','estimated header',audio,None,np.zeros((10,2)),
                                   {'duration':1.},provenance={'kind':'synthetic'})
        self.assertEqual(store.load_project(p)['duration_us'],1_000_000)

    def test_original_csv_uses_requested_native_clock_without_revision_mutation(self):
        code,body,_=self.request('/api/projects/'+self.project.name+'/raw?source_system=v2')
        self.assertEqual(code,200)
        rows=body.decode('utf-8-sig').splitlines()
        self.assertEqual(len(rows),11)
        self.assertTrue(rows[2].startswith('0.1,'))
        self.assertEqual(store.load_revision(self.project)['source_system'],'b01')

    def test_historical_source_download_requires_matching_identity(self):
        p = store.load_project(self.project,system='v2')
        url = '/api/projects/'+self.project.name+'/raw?source_system=v2'
        manifest = self.project/'renders/v-old/render.json'
        record = {k:p[k] for k in ('source_system','audio_sha256','raw_sha256','model_sha256')}
        record.update(id='v-old',source_alignment=p['alignment'])
        store.atomic_json(manifest,record)
        archived = url+'&render_id=v-old'
        status, data, headers = self.request(archived)
        self.assertEqual(status,200)
        self.assertEqual(data,self.request(url)[1])
        self.assertIn('v-old_v2_original_predictions.csv',headers['Content-Disposition'])
        for wrong in (archived+'&render_id=v-two', archived+'&source_system=b01',
                      url+'&render_id=', archived.replace('=v2','=b01')):
            self.assertEqual(self.request(wrong)[0],400)
        for key in record:
            store.atomic_json(manifest,{**record,key:'f'*64})
            self.assertEqual(self.request(archived)[0],400,key)
        store.atomic_json(manifest,record)
        audio = self.project/p['audio_file']
        audio.write_bytes(audio.read_bytes()+b'changed')
        self.assertEqual(self.request(archived)[0],400)
        audio.write_bytes(audio.read_bytes()[:-7])
        self.assertEqual(self.request(archived)[0],200)
        raw = self.project/p['systems']['v2']['file']
        raw.write_bytes(raw.read_bytes()+b'changed')
        self.assertEqual(self.request(archived)[0],400)
        self.assertEqual(store.load_project(self.project)['source_system'],'b01')

    def manager(self):
        with patch.object(jobs.threading,'Thread'):
            m=jobs.JobManager(self.root/'works')
        self.addCleanup(m.close)
        return m

    def test_history_is_compact_and_active_status_is_always_reread(self):
        m = self.manager()
        item = {'id':'j-source', 'kind':'import_analysis', 'status':'succeeded', 'created_at':'a',
                'launch':{'original_argv':['private']}, 'payload':{'analysis_dir':'private'},
                'result':{'project_id':self.project.name}, 'details':{'done':1, 'total':1, 'extra':'private'}}
        path = m.path(item['id'])
        store.atomic_json(path, item)
        summary, = m.list(view='summary')
        self.assertEqual(summary['project_id'], self.project.name)
        self.assertNotIn('private', json.dumps(summary))
        summary['details']['done'] = 900
        with patch.object(jobs, 'read_json', wraps=jobs.read_json) as read:
            self.assertEqual(m.list(view='active'), [])
            self.assertEqual(m.list(view='summary')[0]['details']['done'], 1)
            read.assert_not_called()
            self.assertEqual(m.list(), [item])
            read.assert_called_once()
        item.update(status='running', progress=.2)
        store.atomic_json(path, item)
        with patch.object(jobs, 'read_json', wraps=jobs.read_json) as read:
            self.assertEqual(m.list(view='active'), [item])
            self.assertEqual(m.list(view='summary')[0]['progress'], .2)
            self.assertEqual(read.call_count, 2)
        item['progress'] = .4
        store.atomic_json(path, item)
        m.cancel_path(item['id']).touch()
        self.assertEqual(m.list(view='active'), [{**item, 'status':'cancelling'}])
        self.assertEqual(m.list(view='summary')[0]['status'], 'cancelling')
        item.update(status='failed', error='Authorization: Bearer private')
        store.atomic_json(path, item)
        self.assertNotIn('private', json.dumps(m.list(view='summary')))
        self.assertEqual(m.list(), [item])
        path.unlink()
        self.assertEqual(m.list(view='summary'), [])
        self.assertFalse(m._finished)

    def queued_http(self, m):
        with patch.object(server, 'JobManager', return_value=m):
            http = server.make_server(self.root/'works', 0, start_queue=True)
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(http.server_close)
        self.addCleanup(http.shutdown)
        return patch.object(self, 'http', http)

    def test_invalid_render_arguments_do_not_enqueue_a_default_full_song(self):
        m = self.manager()
        route = '/api/projects/' + self.project.name
        clip = {'start':.25, 'end':.75, 'fps':24, 'width':640, 'height':360, 'mode':'presentation'}
        base = {'base_revision':'r000000', 'edits':[]}
        with self.queued_http(m):
            self.token = self.request('/api/bootstrap')[1]['token']
            for invalid in [{'options':clip}, {'strat':.2}, {'width':321}, {'start':.5,'end':.1}]:
                self.assertEqual(self.request(route+'/renders',invalid)[0],400)
                self.assertEqual(self.request(route+'/previews',{**base, **invalid})[0],400)
            self.assertEqual(self.request(route+'/renders', {'revision':''})[0],400)
            self.assertEqual(self.request(route+'/previews', {**base,'base_revision':None})[0],400)
            self.assertEqual(m.list(), [])
            self.assertFalse(list(self.project.glob('previews/*/snapshot.json')))
            code, job, _ = self.request(route+'/renders', clip)
            self.assertEqual(code, 202)
            self.assertEqual(job['payload']['options'], clip)
            self.assertEqual(job['payload']['revision'], 'r000000')
            code, preview, _ = self.request(route+'/previews', {**base, **clip})
            self.assertEqual(code, 202, preview)
            snapshot = store.read_json(self.project/'previews'/preview['payload']['snapshot_id']/'snapshot.json')
            self.assertTrue(snapshot['options_locked'])
            self.assertEqual(snapshot['options'], clip)
            self.assertEqual(preview['payload']['options'], clip)
            jobs.verify_launch(preview)

    def test_polling_view_and_full_records_are_separate(self):
        m = self.manager()
        item = m.submit('render', {'project_id':self.project.name, 'revision':'r000000', 'options':{}})
        m.cancel(item['id'])
        with self.queued_http(m):
            status, full, _ = self.request('/api/jobs')
            self.assertEqual(status, 200)
            self.assertEqual(full['jobs'], m.list())
            status, compact, _ = self.request('/api/jobs?view=summary')
            self.assertEqual(status, 200)
            job, = compact['jobs']
            self.assertEqual((job['id'], job['status'], job['project_id']),
                             (item['id'], 'cancelled', self.project.name))
            self.assertNotIn('launch', job)
            self.assertNotIn('payload', job)

    def test_atomic_reader_only_retries_transient_permission_errors(self):
        path = self.root/'record.json'
        store.atomic_json(path, {'result':'complete'})
        actual_open = open
        attempts = []
        def briefly_locked(*args, **kwargs):
            attempts.append(args[0])
            if len(attempts) <= 2:
                raise PermissionError('locked')
            return actual_open(*args, **kwargs)
        with patch.object(store, 'open', briefly_locked, create=True), patch.object(store.time, 'sleep') as pause:
            self.assertEqual(store.read_json(path), {'result':'complete'})
            self.assertEqual(pause.call_count, 2)
        with patch.object(store, 'open', side_effect=PermissionError, create=True), patch.object(store.time, 'sleep') as pause:
            with self.assertRaises(PermissionError):
                store.read_json(path)
            self.assertEqual(pause.call_count, 4)
            self.assertLess(sum(call.args[0] for call in pause.call_args_list), .1)
        path.write_text('broken', encoding='utf-8')
        with patch.object(store.time, 'sleep') as pause:
            with self.assertRaises(json.JSONDecodeError):
                store.read_json(path)
            with self.assertRaises(FileNotFoundError):
                store.read_json(self.root/'absent.json')
            pause.assert_not_called()

    def test_incomplete_queue_scan_cannot_launch_or_duplicate_work(self):
        m = self.manager()
        item = m.request_plan({'project_id':self.project.name,
                               'base_revision':store.load_revision(self.project)['id'],
                               'edits':[], 'source_system':'b01'}, 'same')
        path = m.path(item['id'])
        original = path.read_bytes()
        with self.queued_http(m):
            with patch.object(jobs, 'read_json', side_effect=PermissionError('locked')):
                for view in ('full', 'summary', 'active'):
                    with self.assertRaisesRegex(jobs.JobRecordsUnavailable, item['id']):
                        m.list(view=view)
                with self.assertRaises(jobs.JobRecordsUnavailable):
                    m.request_plan(item['payload'], 'same')
                code, data, _ = self.request('/api/jobs?view=summary')
                self.assertEqual(code, 503)
                self.assertIn(item['id'], data['error'])
                self.assertNotIn(str(self.root), data['error'])
                with patch.object(m.stopping, 'wait', side_effect=[False, True]), patch.object(jobs.subprocess, 'Popen') as spawn:
                    m._loop()
                    spawn.assert_not_called()
            with patch.object(Path, 'iterdir', side_effect=PermissionError):
                with self.assertRaises(jobs.JobRecordsUnavailable):
                    m.list(view='active')
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(self.request('/api/jobs?view=summary')[1]['jobs'][0]['id'], item['id'])
            self.assertEqual(m.request_plan(item['payload'], 'same')['id'], item['id'])
            self.assertEqual(m.list(), [item])
            for corrupt in ('{', '[]', '{"id":"another"}', '{"status":"running"}'):
                path.write_text(corrupt, encoding='utf-8')
                with self.assertRaisesRegex(jobs.JobRecordsUnavailable, '记录异常'):
                    m.list(view='active')
                self.assertEqual(path.read_text(encoding='utf-8'), corrupt)

    def test_polling_only_reaps_exited_launchers(self):
        m = self.manager()
        live = Mock()
        live.poll.return_value = None
        m.processes = {'done':Mock(), 'failed':Mock(), 'live':live}
        m.processes['done'].poll.return_value = 0
        m.processes['failed'].poll.return_value = 1
        m._reap()
        self.assertEqual(m.processes, {'live':live})
        live.poll.return_value = 0
        m._reap()
        self.assertFalse(m.processes)
        live.terminate.assert_not_called()

    def test_registered_command_inputs_cancel_retry_and_changed_input_rejected(self):
        m=self.manager()
        payload={'project_id':self.project.name,'revision':store.load_revision(self.project)['id'],'options':{}}
        item=m.submit('render',payload)
        launch=item['launch']
        self.assertEqual(launch['original_argv'][0],str(PYTHON))
        self.assertEqual(launch['cwd'],str(WORKSPACE))
        self.assertTrue(launch['input_hashes']); self.assertTrue(launch['code_hashes'])
        jobs.verify_launch(item)
        self.assertEqual(m.cancel(item['id'])['status'],'cancelled')
        retried=m.retry(item['id'])
        self.assertEqual(retried['payload'],payload)
        self.assertEqual(retried['parent_job_id'],item['id'])
        m.cancel(retried['id'])
        audio=self.project/store.load_project(self.project)['audio_file']
        with audio.open('ab') as f: f.write(b'changed')
        with self.assertRaisesRegex(ValueError,'文件已变化'):
            m.retry(retried['id'])

    def test_retry_rejects_manifest_changed_after_cancellation(self):
        manager = self.manager()
        item = manager.submit('render', {'project_id': self.project.name,
                                         'revision': store.load_revision(self.project)['id']})
        self.assertEqual(item['launch']['manifest_sha256'], store.digest(self.manifest))
        jobs.verify_launch(item)
        manager.cancel(item['id'])
        store.atomic_json(self.manifest, {'kind': 'synthetic', 'revision': 2})
        with self.assertRaisesRegex(ValueError, '模型清单已变化'):
            manager.retry(item['id'])

    def test_shared_plans_respect_consumer_order(self):
        m=self.manager()
        payload={'project_id':self.project.name,'base_revision':store.load_revision(self.project)['id'],
                 'edits':[],'source_system':'b01'}
        first=m.request_plan(payload,'same','page-a','temporary',2)
        same=m.request_plan(payload,'same','page-b','temporary',1)
        self.assertEqual(first['id'],same['id'])
        stale=m.request_plan(payload,'old','page-a','temporary',1)
        self.assertEqual(stale['status'],'superseded')
        m.release_plan('page-a',3)
        self.assertEqual(store.read_json(m.path(first['id']))['status'],'queued')
        m.release_plan('page-b',2)
        self.assertEqual(store.read_json(m.path(first['id']))['status'],'cancelled')

    def test_pinned_job_allows_later_revision_but_rejects_configuration_or_metadata_changes(self):
        m=self.manager()
        original=store.load_revision(self.project)
        item=m.submit('render',{'project_id':self.project.name,'revision':original['id'],'options':{}})
        store.save_revision(self.project,original['id'],[],source_system='v2')
        jobs.verify_launch(item)
        item['payload']['options']['fps']=60
        with self.assertRaisesRegex(ValueError,'配置已变化'):
            jobs.verify_launch(item)
        item['payload']['options'].pop('fps')
        metadata=store.read_json(self.project/'project.json')
        metadata['seed']+=1
        store.atomic_json(self.project/'project.json',metadata)
        with self.assertRaisesRegex(ValueError,'元数据已变化'):
            jobs.verify_launch(item)

    def test_pid_identity_recovery_does_not_overwrite_final_success(self):
        m=self.manager()
        item=m.submit('render',{'project_id':self.project.name,'revision':store.load_revision(self.project)['id']})
        stale={**item,'status':'running','pid':99999999,'process_identity':'wrong'}
        store.atomic_json(m.path(item['id']),{**item,'status':'succeeded','result':{'kept':True}})
        recovered=jobs.recover_interrupted(stale,m.path(item['id']))
        self.assertEqual(recovered['status'],'succeeded')
        self.assertTrue(recovered['result']['kept'])


if __name__ == '__main__':
    unittest.main()
