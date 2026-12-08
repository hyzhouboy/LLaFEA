import argparse
from pathlib import Path

import torch
from transformers import (
    AutoTokenizer, CLIPImageProcessor, Trainer, TrainerCallback, TrainingArguments, set_seed,
)

from .data import BatchCollator, InputProcessor, ManifestDataset
from .model import DEFAULT_LANGUAGE_MODEL, DEFAULT_VISION_MODEL, LLaFEAForConditionalGeneration


class SaveImageProcessor(TrainerCallback):
    def __init__(self, image_processor):
        self.image_processor = image_processor

    def on_save(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            directory = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            self.image_processor.save_pretrained(directory)


def main():
    parser = argparse.ArgumentParser(description="Full supervised fine-tuning of LLaFEA.")
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--eval-manifest")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--language-model", default=DEFAULT_LANGUAGE_MODEL)
    parser.add_argument("--vision-model", default=DEFAULT_VISION_MODEL)
    parser.add_argument("--vision-image-size", type=int,
                        help="Input size for a new model. Resize the pretrained CLIP position embeddings.")
    parser.add_argument("--checkpoint", help="Initialize from an existing full LLaFEA checkpoint.")
    parser.add_argument("--resume-from-checkpoint", help="Resume model, optimizer and trainer state.")
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--learning-rate", type=float, default=1.5e-5)
    parser.add_argument("--batch-size", type=int, default=1, help="Per-device batch size.")
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--preprocess-cache", type=Path, help="Reuse deterministic processed training samples.")
    parser.add_argument("--max-text-length", type=int, default=1024)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--video-frames", type=int, default=8)
    parser.add_argument("--event-frames", type=int, default=16)
    parser.add_argument("--patch-grid", type=int, default=6)
    parser.add_argument("--fusion-width", type=int, default=512)
    parser.add_argument("--fusion-heads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fsdp", action="store_true", help="Fully shard the model with torchrun.")
    args = parser.parse_args()
    if not Path(args.train_manifest).is_file():
        parser.error(f"training manifest not found: {args.train_manifest}")
    if args.eval_manifest and not Path(args.eval_manifest).is_file():
        parser.error(f"evaluation manifest not found: {args.eval_manifest}")

    bf16 = args.bf16
    if bf16 is None:
        bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    fsdp_config = None
    if args.fsdp:
        fsdp_config = {
            "transformer_layer_cls_to_wrap": ["Qwen3DecoderLayer", "CLIPEncoderLayer"],
            "activation_checkpointing": args.gradient_checkpointing,
            "limit_all_gathers": True,
            "use_orig_params": True,
        }
    training = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=0.03,
        weight_decay=0.01,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        gradient_checkpointing=args.gradient_checkpointing and not args.fsdp,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=bf16,
        dataloader_num_workers=args.workers,
        dataloader_persistent_workers=bool(args.preprocess_cache) and args.workers > 0,
        eval_strategy="steps" if args.eval_manifest else "no",
        eval_steps=args.save_steps,
        prediction_loss_only=True,
        save_steps=args.save_steps,
        save_total_limit=2,
        logging_steps=10,
        report_to=[],
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        fsdp="full_shard auto_wrap" if args.fsdp else "",
        fsdp_config=fsdp_config,
        seed=args.seed,
    )
    set_seed(args.seed)
    with training.main_process_first(desc="load model and processors"):
        if args.checkpoint:
            model = LLaFEAForConditionalGeneration.from_pretrained(args.checkpoint, dtype=torch.float32)
        else:
            model = LLaFEAForConditionalGeneration.from_backbones(
                args.language_model,
                args.vision_model,
                vision_image_size=args.vision_image_size,
                video_frames=args.video_frames,
                event_frames=args.event_frames,
                patch_grid=args.patch_grid,
                fusion_width=args.fusion_width,
                fusion_heads=args.fusion_heads,
            )
        tokenizer = AutoTokenizer.from_pretrained(
            args.checkpoint or args.language_model, fix_mistral_regex=False,
        )
        images = CLIPImageProcessor.from_pretrained(args.checkpoint or args.vision_model)

    processor = InputProcessor(tokenizer, images, model.config, args.max_text_length)
    evaluation = ManifestDataset(args.eval_manifest, processor) if args.eval_manifest else None
    trainer = Trainer(
        model=model,
        args=training,
        train_dataset=ManifestDataset(args.train_manifest, processor, cache_dir=args.preprocess_cache),
        eval_dataset=evaluation,
        data_collator=BatchCollator(tokenizer.pad_token_id),
        processing_class=tokenizer,
        callbacks=[SaveImageProcessor(images)],
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    if trainer.is_fsdp_enabled:
        trainer.accelerator.state.fsdp_plugin.set_state_dict_type("FULL_STATE_DICT")
    trainer.save_model()
    if trainer.is_world_process_zero():
        images.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
