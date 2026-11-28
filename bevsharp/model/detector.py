"""BEVSharp detector and the CenterPoint detection interface."""
from torch import nn

from .head import CenterPointHead
from .view_transform import HeightViewTransform


class BEVSharp(nn.Module):
    def __init__(self, backbone_conf, head_conf):
        super().__init__()
        self.backbone = HeightViewTransform(**backbone_conf)
        self.head = CenterPointHead(**head_conf)

    def forward(self, images, matrices, *, return_aux=False):
        result = self.backbone(images, matrices, return_aux=return_aux)
        if return_aux:
            bev, aux = result
            return self.head(bev), aux
        return self.head(result)

    def get_targets(self, gt_boxes, gt_labels):
        return self.head.get_targets(gt_boxes, gt_labels)

    def loss(self, targets, predictions):
        return self.head.loss(targets, predictions)

    def get_bboxes(self, predictions, img_metas):
        return self.head.get_bboxes(predictions, img_metas)
