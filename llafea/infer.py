import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer, CLIPImageProcessor, GenerationConfig

from .data import BatchCollator, InputProcessor, resolve_media_paths
from .model import DEFAULT_LANGUAGE_MODEL, DEFAULT_VISION_MODEL, LLaFEAForConditionalGeneration


def main():
    parser = argparse.ArgumentParser(description="Generate an answer for video and/or event frames.")
    parser.add_argument("--checkpoint", help="LLaFEA checkpoint produced by llafea.train.")
    parser.add_argument("--language-model", default=DEFAULT_LANGUAGE_MODEL)
    parser.add_argument("--vision-model", default=DEFAULT_VISION_MODEL)
    parser.add_argument("--example", type=Path, help="Read clip inputs and a question from a JSON file.")
    parser.add_argument("--video")
    parser.add_argument("--events")
    parser.add_argument("--video-fps", type=float)
    parser.add_argument("--event-fps", type=float)
    parser.add_argument("--video-timestamps")
    parser.add_argument("--event-timestamps")
    parser.add_argument("--event-size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--event-window-ms", type=float)
    parser.add_argument("--event-offset", type=float)
    parser.add_argument("--start", type=float)
    parser.add_argument("--end", type=float)
    parser.add_argument("--position", nargs="+", type=float)
    parser.add_argument("--duration", nargs="+", type=float)
    parser.add_argument("--time-reference", choices=("sequence", "clip"),
                        help="Interpret question times relative to the sequence or to --start.")
    parser.add_argument("--question")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    keys = (
        "question", "video", "events", "video_fps", "event_fps", "video_timestamps",
        "event_timestamps", "event_size", "event_window_ms", "event_offset",
        "start", "end", "position", "duration", "time_reference",
    )
    sample = {}
    if args.example is not None:
        try:
            example = json.loads(args.example.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            parser.error(f"could not read {args.example}: {error}")
        if not isinstance(example, dict):
            parser.error("the example must be a JSON object")
        sample = resolve_media_paths({key: example[key] for key in keys if key in example}, args.example.parent)
    sample.update({key: getattr(args, key) for key in keys if getattr(args, key) is not None})
    if not sample.get("question"):
        parser.error("supply a question through --question or --example")
    if not (sample.get("video") or sample.get("events")):
        parser.error("provide --video, --events, or both")
    for key in ("video", "events", "video_timestamps", "event_timestamps"):
        path = sample.get(key)
        if path is not None and not Path(path).exists():
            parser.error(f"input not found: {path}")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")

    device = torch.device(args.device)
    if device.type == "cuda":
        with torch.cuda.device(device):
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32
    if args.checkpoint:
        model = LLaFEAForConditionalGeneration.from_pretrained(args.checkpoint, dtype=dtype)
    else:
        print(
            "Using pretrained backbones with newly initialized fusion modules."
            " Visual grounding requires a fine-tuned LLaFEA checkpoint.",
            file=sys.stderr,
        )
        model = LLaFEAForConditionalGeneration.from_backbones(
            args.language_model, args.vision_model, dtype=dtype,
        )
    tokenizer = AutoTokenizer.from_pretrained(
        args.checkpoint or args.language_model, fix_mistral_regex=False,
    )
    image_processor = CLIPImageProcessor.from_pretrained(args.checkpoint or args.vision_model)
    processor = InputProcessor(tokenizer, image_processor, model.config)
    batch = BatchCollator(tokenizer.pad_token_id)([processor(sample)])
    model.to(device).eval()
    batch = {key: value.to(device) if value is not None else None for key, value in batch.items()}
    generation = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        do_sample=False,
        eos_token_id=model.language_model.generation_config.eos_token_id or tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    output = model.generate_answer(**batch, generation_config=generation, use_model_defaults=False)
    answer = tokenizer.decode(output[0], skip_special_tokens=True).strip()
    while answer.startswith("</think>"):
        answer = answer.removeprefix("</think>").lstrip()
    print(answer)


if __name__ == "__main__":
    main()
