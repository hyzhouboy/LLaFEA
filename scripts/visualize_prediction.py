"""Render synchronized demo inputs and a grounding prediction as MP4 and GIF."""

import argparse
import json
from pathlib import Path
import re

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from llafea.data import H5EventFrames, Video, resolve_media_paths


FPS = 15
WIDTH = 1280
PANEL_WIDTH, PANEL_HEIGHT = 598, 311
MARGIN, PANEL_TOP = 34, 200
OUTPUT_TOP = PANEL_TOP + PANEL_HEIGHT + 18
CARD_TOP = OUTPUT_TOP + 36
TIMELINE_Y = PANEL_TOP + PANEL_HEIGHT + 136
HEIGHT = TIMELINE_Y + 31
FOREGROUND = '#eef4fa'
MUTED = '#a7bbcd'
ACCENT = '#7ef0bd'
INTERVAL = re.compile(r'<(\d+(?:\.\d+)?)s\s*-\s*(\d+(?:\.\d+)?)s>')
BOX = re.compile(r'(\d+(?:\.\d+)?)s\s+at\s+<(\d+),\s*(\d+),\s*(\d+),\s*(\d+)>')


def load_prediction(path):
    answer = path.read_text(encoding='utf-8').strip()
    interval = INTERVAL.search(answer)
    boxes = [(float(time), tuple(map(int, coords))) for time, *coords in BOX.findall(answer)]
    if interval is None or len(boxes) != 3:
        raise ValueError('Expected a visibility interval and three time-stamped xyxy boxes.')
    return tuple(map(float, interval.groups())), boxes


def wrap(text, font, width):
    lines = ['']
    for word in text.split():
        candidate = f'{lines[-1]} {word}'.strip()
        if lines[-1] and font.getlength(candidate) > width:
            lines.append(word)
        else:
            lines[-1] = candidate
    return '\n'.join(lines)


def place_frame(canvas, image, panel_left):
    fitted = ImageOps.contain(image, (PANEL_WIDTH, PANEL_HEIGHT), Image.Resampling.LANCZOS)
    left = panel_left + (PANEL_WIDTH - fitted.width) // 2
    top = PANEL_TOP + (PANEL_HEIGHT - fitted.height) // 2
    canvas.paste(fitted, (left, top))
    return left, top, fitted.width, fitted.height


def draw_prediction(box, draw, source_size, panel):
    width, height = source_size
    left, top, panel_width, panel_height = panel
    x1, y1, x2, y2 = box
    bounds = (left + round(x1 * panel_width / width), top + round(y1 * panel_height / height),
              left + round(x2 * panel_width / width), top + round(y2 * panel_height / height))
    draw.rectangle(bounds, outline='#0d1822', width=7)
    draw.rectangle(bounds, outline=ACCENT, width=4)


def make_layout(example, interval, boxes):
    title = ImageFont.truetype('DejaVuSans-Bold.ttf', 29)
    label = ImageFont.truetype('DejaVuSans-Bold.ttf', 17)
    question = ImageFont.truetype('DejaVuSans.ttf', 21)
    mono = ImageFont.truetype('DejaVuSansMono.ttf', 20)
    base = Image.new('RGB', (WIDTH, HEIGHT), '#0d1822')
    draw = ImageDraw.Draw(base)
    dataset = example.get('dataset')
    lighting = ' '.join(filter(None, (dataset, example['lighting'])))
    draw.text((MARGIN, 22), f'{lighting} | Spatiotemporal grounding', font=title, fill=FOREGROUND)
    draw.text((MARGIN, 70), 'INPUT QUESTION', font=label, fill=MUTED)
    lines = wrap(example['question'], question, WIDTH - 2 * MARGIN)
    draw.multiline_text((MARGIN, 96), lines, font=question, fill=FOREGROUND, spacing=4)
    panel_label_y = PANEL_TOP - 28
    draw.text((MARGIN, panel_label_y), 'RGB INPUT', font=label, fill=MUTED)
    events_x = WIDTH - MARGIN - PANEL_WIDTH
    draw.text((events_x, panel_label_y), f"EVENT INPUT  /  {example['event_window_ms']} ms", font=label, fill=MUTED)
    draw.text((WIDTH - MARGIN - 132, panel_label_y), '+', font=label, fill='#ff796f')
    draw.text((WIDTH - MARGIN - 108, panel_label_y), 'Polarity', font=label, fill=MUTED)
    draw.text((WIDTH - MARGIN - 18, panel_label_y), '−', font=label, fill='#809dff')
    draw.text((MARGIN, OUTPUT_TOP + 1), 'MODEL OUTPUT', font=label, fill=ACCENT)
    draw.text((MARGIN + 184, OUTPUT_TOP - 3), f'Visibility  {interval[0]:.3f}–{interval[1]:.3f} s', font=mono, fill=FOREGROUND)
    card_width = (WIDTH - 2 * MARGIN - 28) // 3
    for index, (time, coords) in enumerate(boxes):
        x = MARGIN + index * (card_width + 14)
        draw.rounded_rectangle((x, CARD_TOP, x + card_width, CARD_TOP + 54), radius=7, fill='#1b2d3e')
        draw.text((x + 14, CARD_TOP + 14), f'{time:.3f} s  <{",".join(map(str, coords))}>', font=mono, fill=FOREGROUND)
    return base, mono, card_width


def draw_frame(layout, rgb, events, time, duration, interval, boxes, active):
    base, mono, card_width = layout
    canvas = base.copy()
    rgb_panel = place_frame(canvas, rgb, MARGIN)
    event_panel = place_frame(canvas, events, WIDTH - MARGIN - PANEL_WIDTH)
    draw = ImageDraw.Draw(canvas)
    draw.text((WIDTH - MARGIN, 29), f'{time:.3f} / {duration:.3f} s', anchor='ra', font=mono, fill=FOREGROUND)
    if active is not None:
        box = boxes[active][1]
        draw_prediction(box, draw, rgb.size, rgb_panel)
        draw_prediction(box, draw, events.size, event_panel)
        x = MARGIN + active * (card_width + 14)
        draw.rounded_rectangle((x, CARD_TOP, x + card_width, CARD_TOP + 54), radius=7, outline=ACCENT, width=3)

    def timeline_x(value):
        return MARGIN + round((WIDTH - 2 * MARGIN) * value / duration)

    draw.line((MARGIN, TIMELINE_Y, WIDTH - MARGIN, TIMELINE_Y), fill='#344c60', width=5)
    draw.line((timeline_x(interval[0]), TIMELINE_Y, timeline_x(interval[1]), TIMELINE_Y), fill='#3e806e', width=5)
    for index, (stamp, _) in enumerate(boxes):
        x = timeline_x(stamp)
        draw.line((x, TIMELINE_Y - 7, x, TIMELINE_Y + 7), fill=ACCENT if index == active else '#a7bbcd', width=3)
    x = timeline_x(time)
    draw.ellipse((x - 5, TIMELINE_Y - 5, x + 5, TIMELINE_Y + 5), fill=FOREGROUND)
    return canvas


def render(example, interval, boxes, output):
    video = Video(example['video'])
    event = H5EventFrames(example['events'], example['event_size'], example['event_window_ms'])
    if video.size != event.size:
        raise ValueError('The paired RGB and event inputs must share the source coordinate grid.')
    start, end = example['start'], example['end']
    duration = end - start
    if not 0 <= interval[0] <= boxes[0][0] < boxes[1][0] < boxes[2][0] <= interval[1] <= duration:
        raise ValueError('The predicted interval and box timestamps must be ordered and inside the clip.')
    layout = make_layout(example, interval, boxes)
    edges = np.linspace(start, end, round(duration * FPS) + 1)
    rgb, _ = video.sample(edges)
    events, _ = event.sample(edges)
    frames = [(time, image, event_image, None) for time, image, event_image in
              zip((edges[1:] + edges[:-1]) / 2 - start, rgb, events, strict=True)]
    for index, (time, _) in enumerate(boxes):
        half_window = example['event_window_ms'] / 2000
        window = np.array([start + time - half_window, start + time + half_window])
        image, _ = video.sample(window)
        event_image, _ = event.sample(window)
        frames.append((time, image[0], event_image[0], index))
    frames.sort(key=lambda frame: frame[0])

    preview = []
    frame_count = 0
    with av.open(str(output), 'w', options={'movflags': '+faststart'}) as container:
        stream = container.add_stream('libx264', rate=FPS)
        stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, 'yuv420p'
        stream.options = {'crf': '17', 'preset': 'medium'}
        for time, image, event_image, active in frames:
            canvas = draw_frame(layout, image, event_image, time, duration, interval, boxes, active)
            repeats = round(FPS * 0.8) if active is not None else 1
            for _ in range(repeats):
                if frame_count % 2 == 0:
                    preview.append(canvas.resize((900, round(HEIGHT * 900 / WIDTH)),
                                                 Image.Resampling.LANCZOS).quantize(colors=128))
                for packet in stream.encode(av.VideoFrame.from_image(canvas)):
                    container.mux(packet)
                frame_count += 1
        for packet in stream.encode():
            container.mux(packet)
    preview[0].save(output.with_suffix('.gif'), save_all=True, append_images=preview[1:],
                    duration=round(2000 / FPS), loop=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--example', type=Path, required=True)
    parser.add_argument('--prediction', type=Path, required=True, help='Text printed by llafea.infer.')
    parser.add_argument('--output', type=Path, required=True, help='Output MP4 path. A GIF preview is saved beside it.')
    args = parser.parse_args()
    example = resolve_media_paths(json.loads(args.example.read_text(encoding='utf-8')), args.example.parent)
    render(example, *load_prediction(args.prediction), args.output)


if __name__ == '__main__':
    main()
