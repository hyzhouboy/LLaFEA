import bisect
import hashlib
import json
import math
import re
import tempfile
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
NUMBER = r"[+-]?\d+(?:\.\d+)?"
SECONDS = r"\d+(?:\.\d+)?"
POSITION_PATTERN = re.compile(
    rf"(?:<|\[)\s*({NUMBER}\s*,\s*{NUMBER}(?:\s*,\s*{NUMBER}\s*,\s*{NUMBER})?)\s*(?:>|\])"
)
DURATION_PATTERN = re.compile(
    rf"(?<![0-9A-Za-z.])({SECONDS})\s*s?\s*[-–—~]\s*"
    rf"({SECONDS})\s*s(?![A-Za-z])"
    rf"|(?<![0-9A-Za-z.])({SECONDS})\s*s(?![A-Za-z])", re.IGNORECASE,
)


def _natural_key(path):
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


class ImageSequence:
    def __init__(self, path, fps=None, timestamps=None):
        if path.is_dir():
            self.images = sorted(
                (image for image in path.iterdir() if image.suffix.lower() in IMAGE_SUFFIXES),
                key=_natural_key,
            )
        else:
            self.images = np.load(path, mmap_mode="r", allow_pickle=False)
            if (self.images.ndim not in (3, 4) or self.images.dtype != np.uint8
                    or (self.images.ndim == 4 and self.images.shape[-1] not in (1, 3, 4))):
                raise ValueError(f"{path} must be a uint8 array [T,H,W] or [T,H,W,C] with C=1,3,4.")
        count = len(self.images)
        if not count:
            raise ValueError(f"No frames in {path}.")
        self.size = self._image(0).size
        if fps is not None and (not math.isfinite(fps) or fps <= 0):
            raise ValueError(f"FPS must be positive for {path}.")
        if timestamps is None:
            if fps is None:
                raise ValueError(f"Supply FPS or a timestamp file for {path}.")
            self.times = np.arange(count, dtype=np.float64) / fps
        else:
            self.times = np.loadtxt(timestamps, dtype=np.float64, ndmin=1)
            if (self.times.shape != (count,) or not np.isfinite(self.times).all()
                    or self.times[0] < 0 or (np.diff(self.times) <= 0).any()):
                raise ValueError(f"{timestamps} needs one increasing nonnegative time in seconds per frame.")
        if fps is not None:
            interval = 1 / fps
        elif count > 1:
            interval = float(self.times[-1] - self.times[-2])
        else:
            raise ValueError(f"Supply FPS for the single frame in {path}.")
        self.start = float(self.times[0])
        self.end = float(self.times[-1] + interval)

    def _image(self, index):
        if isinstance(self.images, list):
            with Image.open(self.images[index]) as image:
                return image.convert("RGB")
        frame = self.images[index]
        if frame.ndim == 3 and frame.shape[-1] == 1:
            frame = frame[..., 0]
        return Image.fromarray(frame).convert("RGB")

    def sample(self, edges):
        centers = (edges[:-1] + edges[1:]) / 2
        right = np.searchsorted(self.times, centers).clip(0, len(self.times) - 1)
        left = (right - 1).clip(0)
        indices = np.where(centers - self.times[left] <= self.times[right] - centers, left, right)
        return [self._image(int(index)) for index in indices], self.times[indices]


class Video:
    def __init__(self, path):
        self.path = path
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise ValueError(f"No video track in {path}.")
            stream = container.streams.video[0]
            self.size = stream.width, stream.height
            if stream.duration is not None and stream.time_base is not None:
                self.end = float(stream.duration * stream.time_base)
            elif container.duration is not None:
                self.end = container.duration / av.time_base
            elif stream.frames and stream.average_rate:
                self.end = stream.frames / float(stream.average_rate)
            else:
                raise ValueError(f"Could not determine video duration for {path}.")
        self.start = 0.0

    def sample(self, edges):
        centers = (edges[:-1] + edges[1:]) / 2
        selected = []
        times = []
        previous = None
        with av.open(str(self.path)) as container:
            stream = container.streams.video[0]
            origin = float((stream.start_time or 0) * stream.time_base)
            if edges[0] > 0:
                try:
                    container.seek(int((edges[0] + origin) / stream.time_base), stream=stream)
                except av.FFmpegError:
                    pass
            for frame in container.decode(stream):
                if frame.time is None:
                    continue
                current = (frame.time - origin, frame)
                while len(selected) < len(centers) and centers[len(selected)] <= current[0]:
                    target = centers[len(selected)]
                    best = previous if previous and target - previous[0] <= current[0] - target else current
                    times.append(best[0])
                    selected.append(best[1])
                previous = current
                if len(selected) == len(centers):
                    break
            if previous is None:
                raise ValueError(f"No timestamped video frames decoded from {self.path}.")
            while len(selected) < len(centers):
                selected.append(previous[1])
                times.append(previous[0])
        return [frame.to_image().convert("RGB") for frame in selected], np.array(times)


class H5EventFrames:
    def __init__(self, path, size, window_ms):
        import h5py
        import hdf5plugin  # noqa: F401  Registers the filters used by event datasets.

        if size is None or len(size) != 2 or min(size) < 1:
            raise ValueError(f"Supply positive event width and height for {path}.")
        if not math.isfinite(window_ms) or window_ms <= 0:
            raise ValueError("event_window_ms must be positive.")
        self.path = path
        self.size = tuple(size)
        self.window = window_ms / 1000
        self.h5py = h5py
        with h5py.File(path, "r") as handle:
            stream = handle.get("events", handle)
            for key in ("x", "y", "t", "p"):
                if key not in stream:
                    raise ValueError(f"{path} is missing the {key} event array.")
            time = stream["t"]
            if any(stream[key].shape != time.shape for key in ("x", "y", "p")):
                raise ValueError(f"Event arrays in {path} must have matching shapes.")
            if "duration_us" in handle.attrs:
                # Clip timestamps are relative to the clip start, including an event-free prefix.
                duration_us = int(handle.attrs["duration_us"])
                self.origin_us = 0
                if duration_us <= 0 or (len(time) and not 0 <= time[0] <= time[-1] < duration_us):
                    raise ValueError(f"Event timestamps in {path} fall outside the clip duration.")
                self.end = duration_us / 1e6
            elif len(time):
                self.origin_us = int(time[0])
                self.end = (int(time[-1]) - self.origin_us + 1) / 1e6
            else:
                raise ValueError(f"Empty event stream in {path}; supply its duration_us attribute.")
        self.start = 0.0

    @staticmethod
    def _index(time, table, timestamp):
        millisecond = timestamp // 1000
        if table is not None and 0 <= millisecond < len(table) - 1:
            lower, upper = map(int, table[millisecond:millisecond + 2])
            if 0 <= lower <= upper <= len(time):
                return lower + int(np.searchsorted(time[lower:upper], timestamp))
        return bisect.bisect_left(time, timestamp)

    def sample(self, edges):
        centers = (edges[:-1] + edges[1:]) / 2
        half_window = min(self.window, edges[1] - edges[0]) / 2
        width, height = self.size
        frames = []
        with self.h5py.File(self.path, "r") as handle:
            stream = handle.get("events", handle)
            time = stream["t"]
            index = handle.get("ms_to_idx")
            table = index[:] if index is not None else None
            for center in centers:
                start = self.origin_us + round((center - half_window) * 1e6)
                end = self.origin_us + round((center + half_window) * 1e6)
                lower = self._index(time, table, start)
                upper = self._index(time, table, end)
                x = stream["x"][lower:upper].astype(np.int64)
                y = stream["y"][lower:upper].astype(np.int64)
                positive = stream["p"][lower:upper] > 0
                if ((x < 0) | (x >= width) | (y < 0) | (y >= height)).any():
                    raise ValueError(f"An event in {self.path} falls outside {width}×{height}.")
                flat = y * width + x
                image = np.zeros((height, width, 3), dtype=np.uint8)
                for channel, mask in ((0, positive), (2, ~positive)):
                    counts = np.bincount(flat[mask], minlength=width * height)
                    intensity = np.minimum(np.log1p(counts) / np.log(9), 1)
                    image[..., channel] = (intensity.reshape(height, width) * 255).astype(np.uint8)
                frames.append(Image.fromarray(image))
        return frames, centers


def _source(path, fps=None, timestamps=None, *, event_size=None, event_window_ms=50):
    if path is None:
        return None
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_dir() or path.suffix.lower() == ".npy":
        return ImageSequence(path, fps=fps, timestamps=timestamps)
    if path.suffix.lower() in {".h5", ".hdf5"}:
        return H5EventFrames(path, size=event_size, window_ms=event_window_ms)
    return Video(path)


def resolve_media_paths(sample, directory):
    for key in ("video", "events", "video_timestamps", "event_timestamps"):
        if sample.get(key) is not None:
            sample[key] = directory / sample[key]
    return sample


def _coordinates(question, position, duration, size, start, end, *, time_reference="sequence"):
    if position is None:
        positions = [list(map(float, match.replace(" ", "").split(",")))
                     for match in POSITION_PATTERN.findall(question)]
    else:
        positions = [position]
    if duration is None:
        durations = [
            [float(first), float(last)] if first else [float(single)]
            for first, last, single in DURATION_PATTERN.findall(question)
        ]
    else:
        durations = [duration if isinstance(duration, (list, tuple)) else [duration]]

    width, height = size
    normalized_positions = []
    for item in positions:
        if len(item) not in (2, 4) or not all(math.isfinite(value) for value in item):
            raise ValueError("Position must be a finite [x, y] or [x1, y1, x2, y2].")
        point_or_box = list(item) if len(item) == 4 else list(item) * 2
        normalized_positions.append(np.array(point_or_box) / [width, height, width, height])

    if time_reference not in ("sequence", "clip"):
        raise ValueError("time_reference must be 'sequence' or 'clip'.")
    time_origin = start if time_reference == "sequence" else 0.0
    normalized_durations = []
    for item in durations:
        if (len(item) not in (1, 2) or not all(math.isfinite(value) for value in item)
                or (len(item) == 2 and item[0] > item[1])):
            raise ValueError("Time must be a finite [timestamp] or [start, end] in seconds.")
        interval = list(item) if len(item) == 2 else list(item) * 2
        normalized_durations.append((np.array(interval) - time_origin) / (end - start))

    if normalized_positions:
        position = torch.tensor(np.mean(normalized_positions, axis=0), dtype=torch.float32)
    else:
        position = torch.zeros(4)
    if normalized_durations:
        duration = torch.tensor(np.mean(normalized_durations, axis=0), dtype=torch.float32)
    else:
        duration = torch.zeros(2)
    return position, duration


class InputProcessor:
    def __init__(self, tokenizer, image_processor, config, max_text_length=1024):
        if max_text_length < 2:
            raise ValueError("max_text_length must be at least 2.")
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.config = config
        self.max_text_length = max_text_length

    def _encode_media(self, source, start, end, count, offset=0.0):
        if source is None:
            return None, torch.zeros(count)
        frames, timestamps = source.sample(np.linspace(start - offset, end - offset, count + 1))
        size = self.config.vision_config.image_size
        images = [image.resize((size, size), resample=Image.Resampling.BICUBIC) for image in frames]
        pixels = self.image_processor(
            images, do_resize=False, do_center_crop=False, return_tensors="pt",
        ).pixel_values
        times = torch.tensor((timestamps + offset - start) / (end - start), dtype=torch.float32)
        return pixels, times

    def __call__(self, sample):
        question = sample["question"]
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a nonempty string.")
        video = _source(sample.get("video"), sample.get("video_fps"), sample.get("video_timestamps"))
        event = _source(
            sample.get("events"), sample.get("event_fps"), sample.get("event_timestamps"),
            event_size=sample.get("event_size"), event_window_ms=sample.get("event_window_ms", 50),
        )
        event_offset = sample.get("event_offset", 0.0)
        if not math.isfinite(event_offset):
            raise ValueError("event_offset must be a finite number of seconds.")
        sources = [(source, offset) for source, offset in ((video, 0.0), (event, event_offset))
                   if source is not None]
        if not sources:
            raise ValueError("Supply a video, event frames, or both.")
        available_start = max(source.start + offset for source, offset in sources)
        available_end = min(source.end + offset for source, offset in sources)
        start = sample.get("start", available_start)
        end = sample.get("end", available_end)
        # Container durations are quantized to their stream timebase.
        if math.isclose(end, available_end, abs_tol=1e-6):
            end = available_end
        if not (available_start <= start < end <= available_end):
            raise ValueError(
                f"Clip [{start}, {end}] must be inside "
                f"the shared interval [{available_start:.6f}, {available_end:.6f}]."
            )
        resolution = (video or event).size
        position, duration = _coordinates(
            question, sample.get("position"), sample.get("duration"), resolution, start, end,
            time_reference=sample.get("time_reference", "sequence"),
        )

        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False,
        )
        if len(prompt) >= self.max_text_length:
            raise ValueError(f"Question uses {len(prompt)} tokens with a limit of {self.max_text_length}.")
        labels = None
        if "answer" in sample:
            answer = sample["answer"]
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("answer must be a nonempty string.")
            budget = self.max_text_length - len(prompt) - 1
            if budget < 1:
                raise ValueError("Leave room for the answer and EOS in max_text_length.")
            answer_ids = self.tokenizer.encode(answer, add_special_tokens=False)[:budget]
            answer_ids.append(self.tokenizer.eos_token_id)
            labels = torch.tensor([-100] * len(prompt) + answer_ids, dtype=torch.long)
            prompt += answer_ids

        video_pixels, video_times = self._encode_media(video, start, end, self.config.video_frames)
        event_pixels, event_times = self._encode_media(
            event, start, end, self.config.event_frames, offset=event_offset,
        )
        return {
            "input_ids": torch.tensor(prompt, dtype=torch.long),
            "labels": labels,
            "video_pixels": video_pixels,
            "event_pixels": event_pixels,
            "video_times": video_times,
            "event_times": event_times,
            "position": position,
            "duration": duration,
        }


class BatchCollator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, examples):
        text = [item["input_ids"] for item in examples]
        labels = [item["labels"] for item in examples]
        train = labels[0] is not None
        batch = {
            "input_ids": pad_sequence(
                text, batch_first=True, padding_value=self.pad_token_id,
                padding_side="right" if train else "left",
            ),
            "attention_mask": pad_sequence(
                [torch.ones_like(ids) for ids in text],
                batch_first=True, padding_side="right" if train else "left",
            ),
        }
        if train:
            batch["labels"] = pad_sequence(labels, batch_first=True, padding_value=-100)
        for prefix in ("video", "event"):
            key = f"{prefix}_pixels"
            pixels = [item[key] for item in examples]
            first = next((value for value in pixels if value is not None), None)
            batch[key] = (
                None if first is None else torch.stack([
                    torch.zeros_like(first) if value is None else value for value in pixels
                ])
            )
            batch[f"{prefix}_present"] = torch.tensor(
                [value is not None for value in pixels], dtype=torch.bool,
            )
        for key in ("video_times", "event_times", "position", "duration"):
            batch[key] = torch.stack([item[key] for item in examples])
        return batch


class ManifestDataset(Dataset):
    def __init__(self, manifest, processor, cache_dir=None):
        self.path = Path(manifest).resolve()
        with self.path.open(encoding="utf-8") as handle:
            self.lines = [(number, line) for number, line in enumerate(handle, 1) if line.strip()]
        self.processor = processor
        if not self.lines:
            raise ValueError(f"No samples in {self.path}.")
        self.cache_dir = None
        if cache_dir is not None:
            signature = hashlib.sha256(self.path.read_bytes())
            signature.update(str(self.path).encode())
            signature.update(json.dumps(
                {
                    "text_length": processor.max_text_length,
                    "video_frames": processor.config.video_frames,
                    "event_frames": processor.config.event_frames,
                    "image_size": processor.config.vision_config.image_size,
                    "pixel_processor": processor.image_processor.to_dict(),
                    "tokenizer": processor.tokenizer.backend_tokenizer.to_str(),
                    "chat_template": processor.tokenizer.chat_template,
                    "eos_token_id": processor.tokenizer.eos_token_id,
                },
                sort_keys=True,
            ).encode())
            self.cache_dir = Path(cache_dir) / signature.hexdigest()
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self):
        return len(self.lines)

    def __getitem__(self, index):
        if self.cache_dir is None:
            return self._read(index)
        destination = self.cache_dir / f"{index:08d}.pt"
        if destination.is_file():
            return torch.load(destination, weights_only=True, mmap=True)
        sample = self._read(index)
        # Distributed samplers may pad a partial batch with a duplicate row.
        # A worker publishes the cache entry only after the complete write.
        with tempfile.NamedTemporaryFile(dir=self.cache_dir, delete=False) as temporary:
            staging = Path(temporary.name)
            try:
                torch.save(sample, temporary)
                temporary.flush()
                staging.replace(destination)
            finally:
                staging.unlink(missing_ok=True)
        return sample

    def _read(self, index):
        line_number, line = self.lines[index]
        try:
            sample = json.loads(line)
            if not isinstance(sample, dict) or "answer" not in sample:
                raise ValueError("Each training row must be a JSON object with an answer.")
            return self.processor(resolve_media_paths(sample, self.path.parent))
        except (KeyError, TypeError, ValueError, OSError, av.FFmpegError) as error:
            raise ValueError(f"{self.path}:{line_number}: {error}") from error
