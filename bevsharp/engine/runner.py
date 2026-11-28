"""Lightning entry points for the archived A3 training protocol."""
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint

from .task import DetectionTask


def run(args, config):
    seed_everything(args.seed, workers=True)
    training = args.command == 'train'
    output_dir = args.output_dir if training else (
        args.output_dir / 'evaluation' / args.checkpoint.stem)
    output_dir.mkdir(parents=True, exist_ok=True)
    task = DetectionTask(
        config, data_root=args.data_root, info_dir=args.info_dir,
        output_dir=output_dir, gpus=args.gpus, batch_size=args.batch_size,
        workers=args.workers, training=training,
        pretrained=training and not args.no_pretrained,
        gt_label_dir=getattr(args, 'gt_label_dir', None),
        token_map=getattr(args, 'token_map', None),
    )
    trainer_settings = dict(
        accelerator='gpu', devices=args.gpus, precision=32,
        default_root_dir=str(output_dir), deterministic=False,
    )
    if training:
        print(f'Global batch size: {task.global_batch}; '
              f'initial learning rate: {config.learning_rate(task.global_batch):g}')
        checkpoint = ModelCheckpoint(
            dirpath=str(output_dir / 'checkpoints'), filename='{epoch}',
            every_n_epochs=config.checkpoint_interval, save_top_k=-1, save_last=True,
        )
        trainer = Trainer(
            **trainer_settings, strategy='ddp' if args.gpus > 1 else 'auto',
            max_epochs=args.max_epochs, accumulate_grad_batches=1,
            gradient_clip_val=config.gradient_clip_norm,
            num_sanity_val_steps=0, limit_val_batches=0, callbacks=[checkpoint],
        )
        trainer.fit(task)
    else:
        trainer = Trainer(**trainer_settings, logger=False, enable_checkpointing=False)
        trainer.test(task, ckpt_path=str(args.checkpoint))
