import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers import (
    AutoModelForCausalLM,
    CLIPVisionConfig,
    CLIPVisionModel,
    PretrainedConfig,
    PreTrainedModel,
    Qwen3Config,
)


DEFAULT_LANGUAGE_MODEL = "Qwen/Qwen3-4B"
DEFAULT_VISION_MODEL = "openai/clip-vit-large-patch14-336"


class LLaFEAConfig(PretrainedConfig):
    model_type = "llafea"
    sub_configs = {"language_config": Qwen3Config, "vision_config": CLIPVisionConfig}

    def __init__(
        self,
        language_config=None,
        vision_config=None,
        video_frames=8,
        event_frames=16,
        patch_grid=6,
        fusion_width=512,
        fusion_heads=8,
        **kwargs,
    ):
        kwargs["tie_word_embeddings"] = False
        super().__init__(**kwargs)
        self.language_config = (
            language_config if isinstance(language_config, Qwen3Config)
            else Qwen3Config(**(language_config or {}))
        )
        self.vision_config = (
            vision_config if isinstance(vision_config, CLIPVisionConfig)
            else CLIPVisionConfig(**(vision_config or {}))
        )
        self.video_frames = video_frames
        self.event_frames = event_frames
        self.patch_grid = patch_grid
        self.fusion_width = fusion_width
        self.fusion_heads = fusion_heads
        if min(video_frames, event_frames, patch_grid, fusion_width, fusion_heads) < 1:
            raise ValueError("Frame counts, patch grid, fusion width and head count must be positive.")
        if patch_grid > self.vision_config.image_size // self.vision_config.patch_size:
            raise ValueError("patch_grid exceeds the vision encoder's patch grid.")
        if fusion_width % fusion_heads:
            raise ValueError("fusion_width must be divisible by fusion_heads.")


class SpatiotemporalMapper(nn.Module):
    def __init__(self, config):
        super().__init__()
        patches = config.patch_grid ** 2
        width = config.fusion_width
        self.appearance = nn.Linear(config.vision_config.hidden_size, width)
        self.spatial = nn.Linear(patches, width)
        self.video_temporal = nn.Linear(config.video_frames, width)
        self.event_temporal = nn.Linear(config.event_frames, width)
        self.patch_position = nn.Embedding(patches, width)
        self.stream_type = nn.Embedding(2, width)
        self.time_position = nn.Linear(1, width)
        self.spatial_norm = nn.LayerNorm(width)
        self.temporal_norm = nn.LayerNorm(width)

    def forward(self, patches, times, is_event):
        # Patches are [batch, time, space, channels]. The two Gram matrices
        # compare patches in one frame and compare times at one patch, respectively.
        scale = math.sqrt(patches.shape[-1])
        spatial = torch.matmul(patches, patches.transpose(-2, -1)) / scale
        by_patch = patches.transpose(1, 2)
        temporal = torch.matmul(by_patch, by_patch.transpose(-2, -1)) / scale
        temporal_projection = self.event_temporal if is_event else self.video_temporal
        position = self.patch_position.weight[None, None]
        time = self.time_position(times[..., None])[:, :, None]
        modality = self.stream_type.weight[int(is_event)]
        appearance = self.appearance(patches) + position + time + modality
        spatial = self.spatial_norm(appearance + self.spatial(spatial))
        temporal = self.temporal_norm(appearance + temporal_projection(temporal).transpose(1, 2))
        return spatial, temporal


class AttentionFusion(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            config.fusion_width, config.fusion_heads, batch_first=True,
        )
        self.norm = nn.LayerNorm(config.fusion_width)

    def forward(self, query, source, source_present=None):
        update, _ = self.attention(query, source, source, need_weights=False)
        if source_present is not None:
            update = update * source_present[:, None, None]
        return self.norm(query + update)


class LLaFEAForConditionalGeneration(PreTrainedModel):
    config_class = LLaFEAConfig
    main_input_name = "input_ids"
    supports_gradient_checkpointing = True
    accepts_loss_kwargs = False
    _tied_weights_keys = ["language_model.lm_head.weight"]

    def __init__(self, config, language_model=None, vision_model=None):
        super().__init__(config)
        self.language_model = (
            language_model if language_model is not None
            else AutoModelForCausalLM.from_config(config.language_config)
        )
        if config.language_config.tie_word_embeddings:
            self._keys_to_ignore_on_save = ["language_model.lm_head.weight"]
        self.vision_model = (
            vision_model if vision_model is not None else CLIPVisionModel(config.vision_config)
        )
        self.mapper = SpatiotemporalMapper(config)
        self.spatial_fusion = AttentionFusion(config)
        self.temporal_fusion = AttentionFusion(config)
        self.matching = AttentionFusion(config)
        hidden = config.language_config.hidden_size
        self.projector = nn.Sequential(
            nn.Linear(config.fusion_width, hidden), nn.GELU(), nn.Linear(hidden, hidden),
        )
        self.position_projection = nn.Linear(4, hidden, bias=False)
        self.duration_projection = nn.Linear(2, hidden, bias=False)
        self.coordinate_weight = nn.Parameter(torch.ones(1))
        self.post_init()

    @classmethod
    def from_backbones(
        cls, language_path=DEFAULT_LANGUAGE_MODEL, vision_path=DEFAULT_VISION_MODEL,
        *, dtype=torch.float32, **config_kwargs,
    ):
        language = AutoModelForCausalLM.from_pretrained(language_path, dtype=dtype)
        if not isinstance(language.config, Qwen3Config):
            raise ValueError(f"{language_path} must be a text-only Qwen3 checkpoint.")
        vision = CLIPVisionModel.from_pretrained(vision_path, dtype=dtype)
        config = LLaFEAConfig(
            language_config=language.config, vision_config=vision.config, **config_kwargs,
        )
        model = cls(config, language_model=language, vision_model=vision)
        return model.to(dtype=dtype)

    def _visual_patches(self, video_pixels, event_pixels, video_present, event_present):
        weight = self.vision_model.vision_model.embeddings.patch_embedding.weight
        grid = self.config.patch_grid
        width = self.config.vision_config.hidden_size
        streams = (
            (video_pixels, video_present, self.config.video_frames),
            (event_pixels, event_present, self.config.event_frames),
        )
        selections = []
        frames = []
        for pixels, present, count in streams:
            indices = present.nonzero(as_tuple=True)[0]
            selections.append((indices, present.shape[0], count))
            if pixels is not None and indices.numel():
                frames.append(pixels.index_select(0, indices).flatten(0, 1))
        if not frames:
            raise ValueError("The batch must contain at least one visual stream.")
        # A single shared encoder call also keeps FSDP's collective order
        # consistent when workers receive different combinations of streams.
        pixels = (frames[0] if len(frames) == 1 else torch.cat(frames)).to(dtype=weight.dtype)
        hidden = self.vision_model(pixel_values=pixels).last_hidden_state[:, 1:]
        native_grid = self.config.vision_config.image_size // self.config.vision_config.patch_size
        hidden = hidden.transpose(1, 2).reshape(-1, width, native_grid, native_grid)
        hidden = F.adaptive_avg_pool2d(hidden, (grid, grid)).flatten(2).transpose(1, 2)
        hidden = self.vision_model.vision_model.post_layernorm(hidden)
        patches = []
        offset = 0
        for indices, batch_size, count in selections:
            size = indices.numel() * count
            encoded = hidden[offset:offset + size].reshape(indices.numel(), count, grid ** 2, width)
            destination = hidden.new_zeros((batch_size, count, grid ** 2, width))
            patches.append(destination.index_copy(0, indices, encoded))
            offset += size
        return patches

    @staticmethod
    def _resize_time(features, count):
        if features.shape[1] == count:
            return features
        batch, frames, patches, width = features.shape
        channels = features.reshape(batch, frames, patches * width).transpose(1, 2)
        resized = F.interpolate(channels, size=count, mode="linear", align_corners=False)
        return resized.transpose(1, 2).reshape(batch, count, patches, width)

    def _fuse_visual(
        self, video_pixels, event_pixels, video_times, event_times, video_present, event_present,
    ):
        video, event = self._visual_patches(video_pixels, event_pixels, video_present, event_present)
        mapper_dtype = self.mapper.appearance.weight.dtype
        video_spatial, video_temporal = self.mapper(
            video.to(mapper_dtype), video_times.to(mapper_dtype), is_event=False,
        )
        event_spatial, event_temporal = self.mapper(
            event.to(mapper_dtype), event_times.to(mapper_dtype), is_event=True,
        )
        spatial = self.spatial_fusion(
            video_spatial.flatten(1, 2), event_spatial.flatten(1, 2), event_present,
        )
        temporal = self.temporal_fusion(
            event_temporal.flatten(1, 2), video_temporal.flatten(1, 2), video_present,
        )
        # Keep the token counts fixed for batching when just one stream is available.
        spatial_fallback = self._resize_time(event_spatial, self.config.video_frames).flatten(1, 2)
        temporal_fallback = self._resize_time(video_temporal, self.config.event_frames).flatten(1, 2)
        spatial = torch.where(video_present[:, None, None], spatial, spatial_fallback)
        temporal = torch.where(event_present[:, None, None], temporal, temporal_fallback)
        fused = torch.cat((spatial, temporal), dim=1)
        return self.projector(self.matching(fused, fused))

    def _language_inputs(
        self, input_ids, attention_mask, video_pixels, event_pixels, video_times, event_times,
        video_present, event_present, position, duration,
    ):
        text = self.language_model.get_input_embeddings()(input_ids)
        attention_mask = torch.ones_like(input_ids) if attention_mask is None else attention_mask
        if video_pixels is None and event_pixels is None:
            return text, attention_mask, 0

        visual = self._fuse_visual(
            video_pixels, event_pixels, video_times, event_times, video_present, event_present,
        )
        coordinates = self.position_projection(position.to(visual.dtype))
        coordinates = coordinates + self.duration_projection(duration.to(visual.dtype))
        visual = visual + self.coordinate_weight * coordinates[:, None]
        visual_mask = attention_mask.new_ones(visual.shape[:2])
        return (
            torch.cat((visual.to(text.dtype), text), dim=1),
            torch.cat((visual_mask, attention_mask), dim=1),
            visual.shape[1],
        )

    def forward(
        self, input_ids, attention_mask=None, labels=None, video_pixels=None, event_pixels=None,
        video_times=None, event_times=None, video_present=None, event_present=None,
        position=None, duration=None,
    ):
        embeddings, mask, visual_length = self._language_inputs(
            input_ids, attention_mask, video_pixels, event_pixels, video_times, event_times,
            video_present, event_present, position, duration,
        )
        if labels is not None and visual_length:
            labels = F.pad(labels, (visual_length, 0), value=-100)
        return self.language_model(
            inputs_embeds=embeddings, attention_mask=mask, labels=labels, use_cache=False,
        )

    @torch.inference_mode()
    def generate_answer(
        self, input_ids, attention_mask=None, video_pixels=None, event_pixels=None,
        video_times=None, event_times=None, video_present=None, event_present=None,
        position=None, duration=None, **generation_kwargs,
    ):
        embeddings, mask, _ = self._language_inputs(
            input_ids, attention_mask, video_pixels, event_pixels, video_times, event_times,
            video_present, event_present, position, duration,
        )
        return self.language_model.generate(
            inputs_embeds=embeddings, attention_mask=mask, **generation_kwargs,
        )
