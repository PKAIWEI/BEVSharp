# BEVSharp

BEVSharp uses geometry-guided height refinement and bilinear BEV aggregation for roadside monocular 3D detection.

## Getting Started

- [Installation](docs/install.md)
- [Prepare Dataset](docs/prepare_dataset.md)

Train on 4 GPUs with 16 images per GPU. Set `EPOCHS` to your chosen training length:

```bash
python -m bevsharp train --config configs/dair_r50.yaml --gpus 4 -b 16 --max-epochs "$EPOCHS" \
  --data-root /path/to/DAIR-V2X-I --info-dir /path/to/dair-prepared
```

Evaluate on 1 GPU:

```bash
python -m bevsharp eval --config configs/dair_r50.yaml --gpus 1 -b 1 \
  --data-root /path/to/DAIR-V2X-I --info-dir /path/to/dair-prepared \
  --gt-label-dir /path/to/dair-prepared/kitti/training/label_2 \
  --checkpoint outputs/dair_r50/checkpoints/last.ckpt
```

Presets in [`configs/`](configs/) also cover DAIR-V2X-I with ResNet-101 (0.8 m or 0.4 m) and Rope3D Hom with ResNet-50 (0.8 m). `bevsharp/model/` contains the model, `bevsharp/data/` handles data, and `bevsharp/evaluation/` contains the metrics. Runs write to `outputs/` by default.

## Acknowledgment

This code builds on [BEVHeight](https://github.com/ADLab-AutoDrive/BEVHeight) and [BEVDepth](https://github.com/Megvii-BaseDetection/BEVDepth). We thank the [DAIR-V2X](https://github.com/AIR-THU/DAIR-V2X) and [Rope3D](https://github.com/liyingying0113/rope3d-dataset-tools) teams for their datasets and tools. See [LICENSE](LICENSE) and the [third-party notices](licenses/).
