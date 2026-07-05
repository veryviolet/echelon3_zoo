# echelon3_zoo

Architecture zoo for the [echelon3](https://pypi.org/project/echelon3/) training framework.

This repository is **not** a pip package. It is a plain git repository containing a Python
package (`echelon3_zoo/`) that echelon3 configs reference directly. The echelon3 CLI adds the
current working directory to `sys.path`, so you just clone the repo and run from its root.

## Usage

```bash
pip install echelon3        # the training framework (installed separately)
git clone <this-repo-url>
cd echelon3_zoo             # always work from the repo root
```

Reference an architecture in your echelon3 config:

```yaml
net:
  module: echelon3_zoo.nets.monolithic.u2net
  type: U2NETP
  config:
    in_ch: 3
    out_ch: 1
```

or, for the real-time segmentation collection:

```yaml
net:
  module: echelon3_zoo.nets.monolithic.rtseg
  type: DDRNet
  config:
    num_class: 2
```

Modules under `echelon3_zoo.nets.timm_addons` and `echelon3_zoo.nets.custom` register their
models with [timm](https://github.com/huggingface/timm) (`timm.create_model('gc_vit_tiny', ...)`,
`timm.create_model('crossvit_9_dagger_224', ...)`) once imported.

## Contents

### `echelon3_zoo.nets.monolithic` — end-to-end segmentation networks

- **rtseg/** — a large collection of real-time semantic segmentation networks
  (ADSCNet, AGLNet, BiSeNetv1/v2, CANet, CFPNet, CGNet, ContextNet, DABNet, DDRNet, DFANet,
  EDANet, ENet, ERFNet, ESNet, ESPNet, ESPNetv2, FANet, FarSeeNet, FastSCNN, FDDWNet, FPENet,
  FSSNet, ICNet, LEDNet, LinkNet, LiteHRNet, LiteSeg, MiniNet, MiniNetv2, PPLiteSeg, RegSeg,
  SegNet, ShelfNet, SQNet, STDC, SwiftNet). Port of
  [zh320/realtime-semantic-segmentation-pytorch](https://github.com/zh320/realtime-semantic-segmentation-pytorch)
  (file headers: "Create by: zh320"; each file cites the original paper).
  `rtseg`'s optional [segmentation-models-pytorch](https://github.com/qubvel-org/segmentation_models.pytorch)
  decoder hub is available after `pip install segmentation-models-pytorch`.
- **PIDNet/** — [PIDNet](https://arxiv.org/abs/2206.02066), port of
  [XuJiacong/PIDNet](https://github.com/XuJiacong/PIDNet) (written by Jiacong Xu), including the
  `others/` comparison models (BiSeNet/DDRNet variants with ADB-Bag) and the `speed/` benchmark
  variant.
- **u2net.py** — [U^2-Net](https://arxiv.org/abs/2005.09007) (`U2NET`, `U2NETP`), based on
  [xuebinqin/U-2-Net](https://github.com/xuebinqin/U-2-Net) (channel-reduced full variant).
- **dfanet/** — [DFANet](https://arxiv.org/abs/1904.02216) with a modified Xception-A backbone
  (backbone header cites the [Xception](https://arxiv.org/abs/1610.02357) paper). Pretrained
  backbone weights are not shipped; construct with `pretrained_backbone=False`.
- **liteseg.py / backbone.py / modules.py** — [LiteSeg](https://arxiv.org/abs/1912.06683) with
  torchvision ResNet/MobileNetV2 backbones (zh320 port, same origin as rtseg).
- **patternet.py** — PatternNet family: compact texture/pattern classification networks built on
  central difference convolutions (CDC, from the echelon3 core `echelon3.nets.layers.cdc`).

### `echelon3_zoo.nets.backbones` — classification/feature backbones

- **common.py, darknet.py, enet.py, lednet.py, vovnet.py, model_store.py** — PyTorch ports in the
  style of [osmr/imgclsmob (pytorchcv)](https://github.com/osmr/imgclsmob) (MIT license);
  `model_store.py` downloads pretrained weights from the imgclsmob GitHub releases
  (requires `requests`). Includes DarkNet, ENet, LEDNet and VoVNet encoders.
- **mobile_v3.py** — MobileNetV3 (large/small).
- **efficientnet_lite.py** — EfficientNet-Lite 0-4.
- **trivia.py** — identity pass-through network, useful for debugging pipelines.

### `echelon3_zoo.nets.timm_addons`

- **gc_vit.py** — [GC-ViT](https://arxiv.org/abs/2206.09959), port of
  [NVlabs/GCVit](https://github.com/NVlabs/GCVit). The file retains NVIDIA CORPORATION's original
  copyright/license header (all rights reserved; use governed by the original NVIDIA license) —
  review it before commercial use. Registers `gc_vit_{xxtiny,xtiny,tiny,small,base}` with timm.

### `echelon3_zoo.nets.custom`

- **crossvit.py** — [CrossViT](https://arxiv.org/abs/2103.14899), port of
  [IBM/CrossViT](https://github.com/IBM/CrossViT) (Copyright IBM, SPDX
  `Apache-2.0`). Registers the `crossvit_*` model family with timm; pretrained weights are pulled
  from the IBM GitHub releases.

## Dependencies

Required: `torch`, `torchvision`, `timm` (>= 1.0), and `echelon3` (a few modules import
`echelon3.nets.layers` / `echelon3.nets.segmentation` from the installed framework core).

Optional:

- `segmentation-models-pytorch` — enables `rtseg`'s SMP decoder hub.
- `requests` — only needed to download imgclsmob pretrained backbone weights.

## Attribution

All architectures are ports of the referenced original works; original paper and repository
references are kept in the file headers. Original licenses apply to the respective files
(Apache-2.0 for CrossViT, NVIDIA license for GC-ViT, MIT for imgclsmob-derived backbones).
