"""Check the actual, still-private MP4 with the same FFmpeg that encoded it."""
from fractions import Fraction
import os
import subprocess
import tempfile


def wait_for_media(argv, stdout, stderr, tick):
    """Never leave a decoder or encoder running after a cancelled render."""
    with subprocess.Popen(argv, stdout=stdout, stderr=stderr,
                          creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0) as proc:
        try:
            while True:
                try:
                    return proc.wait(timeout=.5)
                except subprocess.TimeoutExpired:
                    tick()
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
            raise


def decode_summary(lines, settings, frames):
    """Check decoded timestamps, not the container's declared frame count.

    The framecrc muxer writes time bases and one row per decoded frame.
    The checksum itself is irrelevant (video frames use wrapped_avframe).
    """
    headers = {}
    position = [0, 0]
    for line in lines:
        if line.startswith('#'):
            key, _, value = line[1:].partition(':')
            headers[key.strip()] = value.strip()
            continue
        if not line.strip():
            continue
        parts = line.split(',')
        if len(parts) < 6:
            raise ValueError('音视频校验记录不完整')
        stream = int(parts[0])
        pts, duration, size = map(int, parts[2:5])
        if stream not in (0, 1) or pts != position[stream] or duration <= 0 or size <= 0:
            raise ValueError('音视频时间戳不连续或数据为空')
        if stream == 0 and duration != 1:
            raise ValueError('视频帧间隔不符合导出设置')
        position[stream] += duration

    fps = settings['fps']
    dimensions = f"{settings['width']}x{settings['height']}"
    if (headers.get('media_type 0') != 'video' or headers.get('dimensions 0') != dimensions
            or headers.get('tb 0') != f'1/{fps}' or position[0] != frames or frames < 1):
        raise ValueError(f'视频尺寸、帧率或帧数不符，预期 {frames} 帧，解码得到 {position[0]} 帧')
    rate = int(headers.get('sample_rate 1', '0'))
    if (headers.get('media_type 1') != 'audio' or rate <= 0 or not position[1]
            or headers.get('tb 1') != f'1/{rate}'):
        raise ValueError('未得到有效的解码音轨')
    # An AAC packet contains 1024 samples. Decoders may keep padding in the
    # final packet, but a substantially shorter audio track is never valid.
    extra = position[1] - Fraction(frames * rate, fps)
    if extra < -1 or extra > 1024:
        raise ValueError('音轨与视频时长不符，请检查合并日志')
    return {'schema': 1, 'method': 'ffmpeg-full-decode', 'frames': position[0],
            'fps': fps, 'width': settings['width'], 'height': settings['height'],
            'audio_samples': position[1], 'sample_rate': rate}


def verify_mp4(ffmpeg, path, settings, frames, report):
    """Decode both required streams. Use a disk-backed report, not a pipe
    that can fill up while the worker is waiting for the process to finish.
    """
    report('verifying', 0.)
    argv = [ffmpeg, '-nostdin', '-v', 'error', '-xerror', '-threads', '4', '-i', str(path),
            '-map', '0:v:0', '-map', '0:a:0', '-fps_mode', 'passthrough',
            '-c:v', 'wrapped_avframe', '-c:a', 'pcm_s16le', '-ac', '1', '-f', 'framecrc', '-']
    with tempfile.TemporaryFile(mode='w+', encoding='utf-8', dir=path.parent) as rows, \
            (path.parent / 'verification.log').open('wb') as log:
        code = wait_for_media(argv, rows, log, lambda: report('verifying', 0.))
        if code != 0:
            raise RuntimeError('成片音视频解码失败，请查看 verification.log')
        rows.seek(0)
        result = decode_summary(rows, settings, frames)
    return result
