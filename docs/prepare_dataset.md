# Prepare the datasets

Download [DAIR-V2X-I](https://github.com/AIR-THU/DAIR-V2X) or [Rope3D](https://thudair.baai.ac.cn/index) from the official source. The preparation commands write metadata and validation labels to a separate directory. They read the images in place.

## DAIR-V2X-I

Use the infrastructure-side root containing `image/`, `calib/`, and `label/camera/`. Download the [infrastructure split JSON](https://github.com/ADLab-AutoDrive/BEVHeight/blob/main/data/single-infrastructure-split-data.json) used by BEVHeight. The reference split has 5,042 training and 2,016 validation frames.

```bash
python -m bevsharp.data.preparation dair \
  --data-root /path/to/dair-v2x-i --output-dir /path/to/prepared-dair \
  --split-file /path/to/single-infrastructure-split-data.json
```

## Rope3D

Use the flat release containing `image_2/`, `label_2/`, `calib/`, `denorm/`, and `ImageSets/`. The reference run uses the supplied `ImageSets/train.txt` and `ImageSets/val.txt` in order (31,506 training and 13,503 validation frames). To keep the split files elsewhere, pass their directory with `--split-dir`.

```bash
python -m bevsharp.data.preparation rope3d \
  --data-root /path/to/rope3d --output-dir /path/to/prepared-rope3d
```

For training and evaluation, pass the raw directory as `--data-root` and the prepared directory as `--info-dir`. For evaluation set `--gt-label-dir` to `PREPARED/kitti/training/label_2`. Rope3D uses `PREPARED/map_token2id.json`; use `--token-map` if you keep this file elsewhere. If you already have the reference infos, keep `--data-root` pointed to the directory relative to which their image filenames were stored.
