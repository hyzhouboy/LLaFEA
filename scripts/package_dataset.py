"""Package synchronized RGB video and camera events into a single dataset."""

import argparse
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import av
import h5py
import hdf5plugin  # noqa: F401  Registers the source HDF5 filters.
import numpy as np

from llafea.data import H5EventFrames, ImageSequence


MICROSECONDS = 1_000_000
TIME_BASE = Fraction(1, MICROSECONDS)
EVENT_CHUNK_SIZE = 262_144


def write_video(row, path, start_us, duration_us):
    source = ImageSequence(Path(row['video']), timestamps=row['video_timestamps'])
    original_times = np.rint(source.times * MICROSECONDS).astype(np.int64)
    first = bisect_left(original_times, start_us)
    stop = bisect_left(original_times, start_us + duration_us)
    if stop <= first:
        raise ValueError(f"No RGB frames inside {row['clip_id']}")
    times = (original_times[first:stop] - start_us).tolist()
    indices = list(range(first, stop))
    if times[0] > 0:
        indices.insert(0, first)
        times.insert(0, 0)
    durations = dict(zip(times, np.diff([*times, duration_us]).tolist(), strict=True))
    if source.size != tuple(row['event_size']):
        raise ValueError(f"RGB and event resolution differ for {row['clip_id']}")
    with av.open(str(path), 'w', options={'movflags': '+faststart'}) as output:
        stream = output.add_stream('libx264', rate=10)
        stream.width, stream.height = source.size
        stream.pix_fmt = 'yuv420p'
        stream.time_base = TIME_BASE
        stream.codec_context.time_base = TIME_BASE
        stream.codec_context.thread_count = 2
        stream.codec_context.max_b_frames = 0
        stream.options = {'crf': '16', 'preset': 'veryfast', 'tune': 'zerolatency'}
        for index, timestamp in zip(indices, times, strict=True):
            frame = av.VideoFrame.from_image(source._image(index))
            frame.pts, frame.time_base = timestamp, TIME_BASE
            for packet in stream.encode(frame):
                packet.duration = durations[packet.pts]
                output.mux(packet)
        for packet in stream.encode():
            packet.duration = durations[packet.pts]
            output.mux(packet)
    with av.open(str(path)) as output:
        stream = output.streams.video[0]
        if stream.start_time != 0 or stream.duration * stream.time_base != duration_us * TIME_BASE:
            raise ValueError(f"Unexpected MP4 timing for {row['clip_id']}")


def write_events(row, path, start_us, duration_us):
    with h5py.File(row['events']) as source, h5py.File(path, 'w') as output:
        events = source.get('events', source)
        time = events['t']
        origin = int(time[0]) + start_us
        table = source['ms_to_idx'][:] if 'ms_to_idx' in source else None
        first = H5EventFrames._index(time, table, origin)
        stop = H5EventFrames._index(time, table, origin + duration_us)
        if first >= stop:
            raise ValueError(f"No events inside {row['clip_id']}")
        output.attrs['duration_us'] = duration_us
        output.attrs['width'], output.attrs['height'] = row['event_size']
        clip = output.create_group('events')
        fields = {'t': np.uint32, 'x': np.uint16, 'y': np.uint16, 'p': events['p'].dtype}
        for key, dtype in fields.items():
            clip.create_dataset(
                key, shape=(stop - first,), dtype=dtype,
                chunks=(min(EVENT_CHUNK_SIZE, stop - first),), compression='gzip',
                compression_opts=1, shuffle=True,
            )
        thresholds = np.arange(0, duration_us // 1000 + 2, dtype=np.int64) * 1000
        indices = np.full(len(thresholds), stop - first, dtype=np.int64)
        threshold_start = 0
        for lower in range(first, stop, EVENT_CHUNK_SIZE):
            upper = min(lower + EVENT_CHUNK_SIZE, stop)
            timestamps = time[lower:upper] - origin
            if timestamps[0] < 0 or timestamps[-1] >= duration_us:
                raise ValueError(f"Unexpected event window for {row['clip_id']}")
            threshold_end = np.searchsorted(thresholds, timestamps[-1], side='right')
            indices[threshold_start:threshold_end] = lower - first + np.searchsorted(
                timestamps, thresholds[threshold_start:threshold_end],
            )
            threshold_start = threshold_end
            clip['t'][lower - first:upper - first] = timestamps
            for key in ('x', 'y', 'p'):
                clip[key][lower - first:upper - first] = events[key][lower:upper]
        output.create_dataset('ms_to_idx', data=indices)


def read_manifest(path):
    with path.open(encoding='utf-8') as source:
        for line in source:
            if line.strip():
                row = json.loads(line)
                for field in ('video', 'video_timestamps', 'events'):
                    row[field] = path.parent / row[field]
                yield row


def clip_times(row):
    start = round(row['start'] * MICROSECONDS)
    return start, round(row['end'] * MICROSECONDS) - start


def package_clip(row, media):
    stem = row['clip_id']
    start, duration = clip_times(row)
    with TemporaryDirectory(dir=media) as folder:
        video = Path(folder) / f'{stem}.mp4'
        events = Path(folder) / f'{stem}.h5'
        write_video(row, video, start, duration)
        write_events(row, events, start, duration)
        video.replace(media / video.name)
        events.replace(media / events.name)
    return stem


def release_row(row):
    start, duration = clip_times(row)
    fields = ('sample_id', 'clip_id', 'sequence', 'camera', 'task', 'event_size',
              'event_window_ms', 'question', 'answer')
    return {
        **{field: row[field] for field in fields},
        'lighting': row['sequence'].split('/')[1],
        'video': f"media/{row['clip_id']}.mp4",
        'events': f"media/{row['clip_id']}.h5",
        'start': 0.0,
        'end': duration / MICROSECONDS,
        'source_start': start / MICROSECONDS,
        'source_end': (start + duration) / MICROSECONDS,
        'time_reference': 'clip',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, action='append', required=True,
                        help='Source JSONL manifest. Repeat to combine multiple manifests.')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    rows = sorted((row for path in args.manifest for row in read_manifest(path)),
                  key=lambda row: row['sample_id'])
    if not rows:
        parser.error('The source manifests must contain samples.')

    clips = {}
    sample_ids = set()
    for row in rows:
        clip, sample = row['clip_id'], row['sample_id']
        if not re.fullmatch(r'[A-Za-z0-9_-]+', clip) or sample in sample_ids:
            parser.error(f'Invalid clip ID or duplicate sample ID: {clip}, {sample}')
        sample_ids.add(sample)
        if row['time_reference'] != 'clip' or 'event_offset' in row:
            parser.error(f'Expected a synchronized clip with relative annotations for {sample}.')
        if clip in clips:
            media_fields = ('video', 'video_timestamps', 'events', 'start', 'end', 'event_size')
            if any(clips[clip][field] != row[field] for field in media_fields):
                parser.error(f'Conflicting files or timestamps for clip {clip}.')
        clips[clip] = row

    media = args.output_dir / 'media'
    media.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        jobs = [executor.submit(package_clip, row, media) for row in clips.values()]
        for index, job in enumerate(as_completed(jobs), 1):
            print(f'{index}/{len(clips)} {job.result()}', flush=True)

    with (args.output_dir / 'data.jsonl').open('w', encoding='utf-8') as manifest:
        for row in rows:
            manifest.write(json.dumps(release_row(row), ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
