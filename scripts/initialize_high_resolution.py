"""Create an LLaFEA initialization for 392-pixel spatiotemporal grounding."""

import argparse
from copy import deepcopy
from pathlib import Path

import torch
from torch.nn.functional import interpolate
from transformers import AutoTokenizer, CLIPImageProcessor, set_seed

from llafea.model import DEFAULT_LANGUAGE_MODEL, DEFAULT_VISION_MODEL, LLaFEAForConditionalGeneration


def resize_grid(weights, old_grid, new_grid):
    channels = weights.shape[-1]
    planes = weights.transpose(0, 1).reshape(1, channels, old_grid, old_grid)
    resized = interpolate(planes, size=(new_grid, new_grid), mode='bicubic', align_corners=False)
    return resized.flatten(2).squeeze(0).transpose(0, 1).contiguous()


def resize_model(source):
    saved = source.state_dict()
    config = deepcopy(source.config)
    old_native = config.vision_config.image_size // config.vision_config.patch_size
    config.vision_config.image_size = 392
    native = config.vision_config.image_size // config.vision_config.patch_size
    for encoder in ('vision_model', 'event_vision_model'):
        key = f'{encoder}.vision_model.embeddings.position_embedding.weight'
        weights = saved[key]
        saved[key] = torch.cat([weights[:1], resize_grid(weights[1:], old_native, native)])

    old_grid, config.patch_grid = config.patch_grid, 8
    new_grid = config.patch_grid
    key = 'mapper.patch_position.weight'
    saved[key] = resize_grid(saved[key], old_grid, new_grid)
    key = 'mapper.spatial.weight'
    saved[key] = resize_grid(saved[key].T, old_grid, new_grid).T.contiguous() * (old_grid / new_grid) ** 2
    for modality, count in [('video', 10), ('event', 20)]:
        setattr(config, f'{modality}_frames', count)
        key = f'mapper.{modality}_temporal.weight'
        old_count = saved[key].shape[1]
        saved[key] = interpolate(saved[key][None], size=count, mode='linear', align_corners=False)[0] * old_count / count
    target = LLaFEAForConditionalGeneration(config)
    target.load_state_dict(saved, strict=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--checkpoint', help='Resize an existing LLaFEA initialization.')
    parser.add_argument('--language-model', default=DEFAULT_LANGUAGE_MODEL)
    parser.add_argument('--vision-model', default=DEFAULT_VISION_MODEL)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    set_seed(args.seed)
    if args.checkpoint:
        source = LLaFEAForConditionalGeneration.from_pretrained(args.checkpoint, dtype=torch.float32)
        target = resize_model(source)
    else:
        target = LLaFEAForConditionalGeneration.from_backbones(
            args.language_model, args.vision_model,
            vision_image_size=392, video_frames=10, event_frames=20, patch_grid=8,
        )
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint or args.language_model, fix_mistral_regex=False)
    images = CLIPImageProcessor.from_pretrained(args.checkpoint or args.vision_model)
    target.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    images.save_pretrained(args.output)


if __name__ == '__main__':
    main()
