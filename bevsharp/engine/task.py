"""Training loss, data loading and single device evaluation for A3."""
from dataclasses import asdict

import pytorch_lightning as pl
from torch.optim import AdamW
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.data import DataLoader

from ..config import CLASS_NAMES, IMAGE_AUGMENTATION, IMAGE_NORMALIZATION
from ..data.dataset import RoadsideDataset, collate_fn
from ..model.detector import BEVSharp
from .activation_checkpoint import enable_activation_checkpointing


class DetectionTask(pl.LightningModule):
    def __init__(self, config, *, data_root, info_dir, output_dir, gpus,
                 batch_size, workers, pretrained, training, gt_label_dir=None,
                 token_map=None):
        super().__init__()
        self.config = config
        self.data_root = data_root
        self.info_dir = info_dir
        self.output_dir = output_dir
        self.gt_label_dir = gt_label_dir
        self.token_map = token_map
        self.batch_size = batch_size
        self.workers = workers
        self.global_batch = gpus * batch_size
        self.save_hyperparameters(dict(
            config=asdict(config), gpus=gpus, batch_size_per_device=batch_size,
        ))
        backbone, head = config.model_settings(pretrained=pretrained)
        # `model.backbone` and `model.head` preserve the A3 checkpoint keys.
        self.model = BEVSharp(backbone, head)
        if training and config.activation_checkpointing:
            enable_activation_checkpointing(self.model)
        self._test_dataset = None

    def forward(self, images, matrices, *, return_aux=False):
        return self.model(images, matrices, return_aux=return_aux)

    def training_step(self, batch, batch_idx):
        images, matrices, _, _, gt_boxes, gt_labels = batch
        predictions, aux = self(images, matrices, return_aux=True)
        targets = self.model.get_targets(gt_boxes, gt_labels)
        detection = self.model.loss(targets, predictions)
        loss = detection + self.config.offset_loss_weight * aux['offset_loss']
        self.log_dict({'detection_loss': detection, 'total_loss': loss, **aux})
        return loss

    def configure_optimizers(self):
        optimizer = AdamW(self.model.parameters(),
                          lr=self.config.learning_rate(self.global_batch),
                          weight_decay=self.config.weight_decay)
        scheduler = MultiStepLR(optimizer, self.config.lr_milestones,
                                gamma=self.config.lr_decay)
        return [optimizer], [scheduler]

    def _dataset(self, split):
        return RoadsideDataset(
            ida_aug_conf=IMAGE_AUGMENTATION,
            classes=CLASS_NAMES,
            data_root=str(self.data_root),
            info_path=str(self.config.info_path(self.info_dir, split)),
            is_train=split == 'train',
            use_cbgs=False,
            img_conf=IMAGE_NORMALIZATION,
            num_sweeps=1,
            sweep_idxes=[],
            key_idxes=[],
            return_depth=False,
        )

    def _loader(self, dataset, *, drop_last):
        return DataLoader(dataset, batch_size=self.batch_size,
                          num_workers=self.workers, drop_last=drop_last,
                          shuffle=False, collate_fn=collate_fn)

    def train_dataloader(self):
        return self._loader(self._dataset('train'), drop_last=True)

    def test_dataloader(self):
        if self._test_dataset is None:
            self._test_dataset = self._dataset('val')
        return self._loader(self._test_dataset, drop_last=False)

    def test_step(self, batch, batch_idx):
        images, matrices, _, img_metas, _, _ = batch
        detections = self.model.get_bboxes(self(images, matrices), img_metas)
        return [(boxes.tensor.detach().cpu().numpy(), scores.detach().cpu().numpy(),
                 labels.detach().cpu().numpy(), meta)
                for (boxes, scores, labels), meta in zip(detections, img_metas)]

    def test_epoch_end(self, batches):
        from ..evaluation import RoadsideEvaluator

        results, img_metas = [], []
        for batch in batches:
            for boxes, scores, labels, meta in batch:
                results.append((boxes, scores, labels))
                img_metas.append(meta)
        evaluator = RoadsideEvaluator(
            CLASS_NAMES, dataset=self.config.dataset, data_root=self.data_root,
            gt_label_dir=self.gt_label_dir, token_map=self.token_map,
        )
        evaluator.evaluate(results, img_metas, self.output_dir,
                           expected_tokens=[info['sample_token'] for info in self._test_dataset.infos])
