# LLaFEA: Frame-Event Complementary Fusion for Fine-Grained Spatiotemporal Understanding in LMMs

## ICCV 2025

### [arXiv Paper](https://arxiv.org/pdf/2503.06934)

[Hanyu Zhou](https://hyzhouboy.github.io/) $^{1*}$, [Gim Hee Lee](https://www.comp.nus.edu.sg/~leegh/) $^{1✉}$

$^1$ National University of Singapore

$^✉$ Corresponding Author.

![block](Alert/llafea.png)


## News

2026.12.08: Our LLaFEA model is released.

2025.06.26: Our paper is accepted by ICCV 2025. 

## Setup

Use Python 3.10 or newer. Install a CUDA-enabled PyTorch build for GPU training and inference. After cloning, fetch the demo media with Git LFS.

```bash
git lfs pull
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the commands below from the repository root. Copy the `ckpt` folder from the [weights collection](https://huggingface.co/HYzhou123/LLaFEA) to `checkpoints/llafea-high-resolution`. For training, place the [full dataset package](https://huggingface.co/datasets/HYzhou123/RealEvent-ST) in `dataset/`, including both media subdirectories. 

## Demo

These two training clips show the synchronized RGB and event inputs alongside the high-resolution checkpoint's predicted visibility interval and three boxes. Each video pauses at the predicted timestamps and shows the corresponding box on both panels. Select a preview to open the MP4.

**Day 1**

[![Day 1 with synchronized RGB, event input, and model prediction](demos/day-1/prediction.gif)](demos/day-1/prediction.mp4)

**Day 2**

[![Day 2 with synchronized RGB, event input, and model prediction](demos/day-2/prediction.gif)](demos/day-2/prediction.mp4)

[Data attribution and license terms](DATA_ATTRIBUTION.md)

## Inference

The inference command reads the question and media paths from `example.json`.

```bash
python -m llafea.infer --checkpoint checkpoints/llafea-high-resolution \
  --example demos/day-1/example.json

python -m llafea.infer --checkpoint checkpoints/llafea-high-resolution \
  --example demos/day-2/example.json
```

For your own inputs, use `--video`, `--events`, and `--question`. For raw HDF5 events, pass `--event-size WIDTH HEIGHT`. Use `--start` and `--end` to choose a synchronized window and `--time-reference clip` for question times measured from that window's start. Pixel coordinates use the original video resolution. The model also accepts a single visual stream.

## Training

### Initial training

Create a high-resolution initialization from the pretrained backbones. To use local backbone copies, pass `--language-model` and `--vision-model` with their paths.

```bash
python -m scripts.initialize_high_resolution checkpoints/llafea-init
```

Run full fine-tuning with eight GPUs and FSDP. The published `data.jsonl` contains all 184 question–answer pairs. Media paths resolve from the manifest directory. Pass `--eval-manifest` if you have a separate evaluation set.

```bash
FSDP_STATE_DICT_TYPE=SHARDED_STATE_DICT \
torchrun --standalone --nproc_per_node=8 -m llafea.train \
  --fsdp --bf16 --epochs 16 --batch-size 1 --gradient-accumulation 3 \
  --learning-rate 1.5e-5 --save-steps 56 --seed 42 \
  --checkpoint checkpoints/llafea-init \
  --train-manifest dataset/data.jsonl \
  --output-dir outputs/llafea-high-resolution
```

### Continue training on the mixed set

Place the archived cleaned-label high-resolution checkpoint in `checkpoints/llafea-cleaned-initial`. The `dataset/train.jsonl` manifest contains the 341 STG annotations used for the 50-epoch run.

```bash
FSDP_STATE_DICT_TYPE=SHARDED_STATE_DICT \
torchrun --standalone --nproc_per_node=8 -m llafea.train \
  --fsdp --bf16 --epochs 50 --batch-size 1 --gradient-accumulation 3 \
  --learning-rate 5e-6 --save-steps 150 --seed 42 \
  --checkpoint checkpoints/llafea-cleaned-initial \
  --train-manifest dataset/train.jsonl \
  --output-dir outputs/llafea-mixed-50ep
```

The final output directory loads directly with `llafea.infer`. Resume a distributed run with `--resume-from-checkpoint` and the corresponding `checkpoint-*` directory. For a single GPU, launch `python -m llafea.train`, omit `--fsdp`, and adjust batch size and accumulation for available memory.

## Citation

If you find this repository/work helpful in your research, welcome to cite this paper and give a ⭐.

```
@InProceedings{Zhou_2025_ICCV,
    author    = {Zhou, Hanyu and Lee, Gim Hee},
    title     = {LLaFEA: Frame-Event Complementary Fusion for Fine-Grained Spatiotemporal Understanding in LMMs},
    booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
    month     = {October},
    year      = {2025},
    pages     = {22294-22304}
}
```