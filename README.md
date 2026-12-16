# DECODE

<p align="center">
  <b>DECODE: Decoupling Unpredictable Content from Drift in Self-Distillation for Long Autoregressive Video Generation</b>
</p>

<p align="center">
  Xiaoxi Liang<sup>1</sup> ·
  Yishan Huang<sup>2</sup> ·
  Jiasheng Zhang<sup>1</sup> ·
  Renlong Chen<sup>1</sup>
</p>

<p align="center">
  <sup>1</sup>Philo AI &nbsp;&nbsp;
  <sup>2</sup>University of Hong Kong
</p>

<p align="center">
  <a href="https://shawksliang.github.io/DECODE/">Project page</a> |
  <a href="https://arxiv.org/abs/2612.18615">Paper</a> |
  <a href="https://huggingface.co/shawks19/DECODE">Checkpoints</a> |
  <a href="#citation">Citation</a>
</p>

DECODE is a self-distillation framework for post-training few-step autoregressive (AR) video generators against
drift. On-policy self-distillation (OPSD) lets a copy of the model with a clean history supervise the student
that reads its own drifted history. On video, the drift co-occurs with natural content change, and regressing
onto content the student cannot predict blurs the output. DECODE decouples the unpredictable content from the
drift on both the data side and the training side.

<p align="center">
  <img src="assets/method.png" alt="Overview of DECODE" width="92%">
</p>

DECODE trains a LoRA on top of an existing generator and does not change its 4-step sampler. This repository
covers two generators built on Wan2.1-T2V-1.3B: Self Forcing and LongLive.

## Video comparisons

The first minute (top) and the last minute (bottom) of 240 s videos. Click an image to play the video.

<table>
  <tr>
    <th width="25%">LongLive</th>
    <th width="25%">+ OPSD-V</th>
    <th width="25%">+ Clean Forcing<sup>†</sup></th>
    <th width="25%">+ DECODE (ours)</th>
  </tr>
  <tr>
    <td colspan="4"><a href="https://shawksliang.github.io/DECODE/static/video/coffee-first-last-minute.mp4"><img src="assets/coffee-first-last-minute.jpg" alt="First and last minute on LongLive"></a></td>
  </tr>
</table>

<table>
  <tr>
    <th width="25%">Self Forcing</th>
    <th width="25%">+ OPSD-V</th>
    <th width="25%">+ Clean Forcing<sup>†</sup></th>
    <th width="25%">+ DECODE (ours)</th>
  </tr>
  <tr>
    <td colspan="4"><a href="https://shawksliang.github.io/DECODE/static/video/rabbit-first-last-minute.mp4"><img src="assets/rabbit-first-last-minute.jpg" alt="First and last minute on Self Forcing"></a></td>
  </tr>
</table>

<sup>†</sup> The 4-step versions, released for Self Forcing and re-trained on LongLive following its paper.

## Repository layout

```text
configs/            inference YAML files
pipeline/           autoregressive inference with the KV cache
wan/modules/        Wan2.1 modules and the causal attention
utils/attention.py  attention backend
example/            prompt file
inference.py        inference entry point
```

## Release

- [x] Inference code
- [x] [DECODE adapters](https://huggingface.co/shawks19/DECODE) for Self Forcing and LongLive
- [ ] Data processing and training code

## Installation

Python 3.10 and a CUDA GPU. Install PyTorch (2.5 or newer) for your CUDA version first, then

```bash
git clone https://github.com/shawksliang/DECODE.git
cd DECODE
pip install -r requirements.txt
```

## Checkpoints

Download Wan2.1-T2V-1.3B, the two base generators (each from its official release) and the DECODE adapters into
`checkpoints/`:

```bash
hf download Wan-AI/Wan2.1-T2V-1.3B --local-dir checkpoints/Wan2.1-T2V-1.3B

# Self Forcing
hf download gdhe17/Self-Forcing checkpoints/self_forcing_dmd.pt --local-dir .

# LongLive
hf download Efficient-Large-Model/LongLive-1.3B models/longlive_base.pt --local-dir checkpoints/LongLive-1.3B

# DECODE adapters
hf download shawks19/DECODE decode_self_forcing_lora.pt decode_longlive_lora.pt --local-dir checkpoints
```

| File | Used for | Content |
| --- | --- | --- |
| `checkpoints/self_forcing_dmd.pt` | Self Forcing | the released 4-step Self Forcing generator (EMA weights) |
| `checkpoints/LongLive-1.3B/models/longlive_base.pt` | LongLive | the LongLive base generator |
| `checkpoints/decode_self_forcing_lora.pt` | Self Forcing | the DECODE adapter for Self Forcing |
| `checkpoints/decode_longlive_lora.pt` | LongLive | the DECODE adapter for LongLive (LongLive's LoRA, trained further) |

The Wan folder can also be given with `export WAN_MODEL_ROOT=/path/to/Wan2.1-T2V-1.3B`.

## Inference

Generate from a text file with one prompt per line. `--seconds` is the length of each video, e.g. 60 or 240.

```bash
python inference.py \
  --config_path configs/inference_self_forcing.yaml \
  --data_path example/MovieGenVideoBench_extended.txt \
  --output_folder outputs/decode_self_forcing \
  --seconds 240 \
  --use_lmdb_pipeline \
  --lmdb_cache_update_source generated \
  --lmdb_use_relative_sink
```

Use `configs/inference_longlive.yaml` for LongLive.

## Citation

```bibtex
@misc{liang2026decode,
    author        = {Liang, Xiaoxi and Huang, Yishan and Zhang, Jiasheng and Chen, Renlong},
    title         = {DECODE: Decoupling Unpredictable Content from Drift in Self-Distillation for Long Autoregressive Video Generation},
    year          = {2026},
    eprint        = {2612.18615},
    archivePrefix = {arXiv},
    primaryClass  = {cs.CV},
    url           = {https://arxiv.org/abs/2612.18615}
}
```

## Acknowledgements

This codebase builds on [OPSD-V](https://github.com/MeiGen-AI/OPSD-V),
[Self-Forcing](https://github.com/guandeh17/Self-Forcing), [LongLive](https://github.com/NVlabs/LongLive) and
[Wan2.1](https://github.com/Wan-Video/Wan2.1). We thank their authors for releasing models and code.

## License

The code written for DECODE is released under the Apache License 2.0, see [LICENSE](LICENSE). The DECODE
adapters are released under CC BY-NC-SA 4.0. Please also follow the licenses of the base models.
