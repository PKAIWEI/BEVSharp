# Source licenses and attribution

The root [LICENSE](../LICENSE) retains the original BEVHeight MIT notice. The files below preserve the terms for other source carried into this release, including through BEVHeight. The notices apply to the relevant portions of the listed modules.

| Upstream project | Source retained or adapted | License |
| --- | --- | --- |
| [BEVDepth](https://github.com/Megvii-BaseDetection/BEVDepth) | Camera and height network code in `bevsharp/model/`, through BEVHeight | [MIT](BEVDepth.txt) |
| [Lift, Splat, Shoot](https://github.com/nv-tlabs/lift-splat-shoot) (Jonah Philion and Sanja Fidler; Copyright (C) 2020 NVIDIA Corporation) | Frustum and grid construction in `bevsharp/model/view_transform.py` and image augmentation in `bevsharp/data/dataset.py`, through BEVHeight | [NVIDIA Source Code License for Lift, Splat, Shoot](Lift-Splat-Shoot.txt) |
| [DAIR-V2X](https://github.com/AIR-THU/DAIR-V2X) | DAIR to KITTI label conversion in `bevsharp/data/preparation/dair.py` | [Apache 2.0](DAIR-V2X.txt) |
| [MMDetection3D](https://github.com/open-mmlab/mmdetection3d) | CenterPoint head adaptations in `bevsharp/model/head.py` | [Apache 2.0](MMDetection3D.txt) |
| [nuScenes devkit](https://github.com/nutonomy/nuscenes-devkit) | Result formatting in `bevsharp/evaluation/roadside.py`, through BEVHeight | [Apache 2.0 notice](nuScenes-devkit.txt); the full Apache 2.0 text is included in this directory |
| [RRPN-revise](https://github.com/hongzhenwang/RRPN-revise) | Rotated overlap code in `bevsharp/evaluation/kitti/rotate_iou.py`, through BEVHeight | [Upstream MIT text and RRPN research notice](RRPN-revise.txt) |

Section 3.3 of the Lift, Splat, Shoot license limits its source and derivatives to research or evaluation use. The RRPN license file includes the original authors' research use notice. Dependencies installed separately from the source tree, including PyTorch and OpenMMLab packages, retain their own terms. DAIR-V2X-I and Rope3D data are acquired separately under their dataset terms.
