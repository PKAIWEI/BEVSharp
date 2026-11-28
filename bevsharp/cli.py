"""Command line interface. Show help without importing the model stack."""
import argparse
import os
from pathlib import Path

from .config import load_config


def _parser():
    parser = argparse.ArgumentParser(prog='python -m bevsharp', description='Train or evaluate BEVSharp (A3).')
    subcommands = parser.add_subparsers(dest='command', required=True)
    train = subcommands.add_parser('train', help='train from ImageNet initialization')
    evaluate = subcommands.add_parser('eval', help='evaluate a checkpoint on the validation set')
    for command in (train, evaluate):
        command.add_argument('--config', type=Path, required=True, help='experiment preset YAML')
        command.add_argument('--data-root', type=Path, required=True, help='dataset root for image paths')
        command.add_argument('--info-dir', type=Path, help='directory containing dataset info files; defaults to data root')
        command.add_argument('--output-dir', type=Path, help='defaults to outputs/<preset>')
        command.add_argument('--workers', type=int, default=4, help='data loader workers per GPU (default: 4)')
        command.add_argument('--seed', type=int, default=0)
    train.add_argument('--gpus', type=int, default=4)
    train.add_argument('-b', '--batch-size', type=int, default=16, help='batch size per GPU (default: 16)')
    train.add_argument('--max-epochs', type=int, required=True, help='number of training epochs')
    train.add_argument('--no-pretrained', action='store_true', help='skip ImageNet initialization')
    evaluate.add_argument('--gpus', type=int, default=1, choices=[1])
    evaluate.add_argument('-b', '--batch-size', type=int, default=1, help='batch size (default: 1)')
    evaluate.add_argument('--checkpoint', type=Path, required=True, help='Lightning checkpoint file')
    evaluate.add_argument('--gt-label-dir', type=Path, required=True, help='converted KITTI label_2 directory')
    evaluate.add_argument('--token-map', type=Path, help='Rope3D token map; defaults to info-dir/map_token2id.json')
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
    except (OSError, TypeError, ValueError) as error:
        parser.error(f'Invalid preset {args.config}: {error}')

    training = args.command == 'train'
    args.data_root = args.data_root.expanduser().resolve()
    args.info_dir = (args.info_dir or args.data_root).expanduser().resolve()
    args.output_dir = (args.output_dir or Path('outputs') / args.config.stem).expanduser().resolve()
    if not args.data_root.is_dir():
        parser.error(f'Dataset directory does not exist: {args.data_root}')
    info_file = config.info_path(args.info_dir, 'train' if training else 'val')
    if not info_file.is_file():
        parser.error(f'Dataset info file does not exist: {info_file}. See docs/prepare_dataset.md.')
    if args.gpus < 1 or args.workers < 0 or args.batch_size < (2 if training else 1):
        parser.error('Use at least one GPU, a nonnegative worker count, and batch size >= 2 for training or >= 1 for evaluation')
    if training:
        if args.max_epochs < 1:
            parser.error('--max-epochs must be positive')
        if config.activation_checkpointing:
            os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    else:
        args.checkpoint = args.checkpoint.expanduser().absolute()
        args.gt_label_dir = args.gt_label_dir.expanduser().resolve()
        if not args.checkpoint.is_file() or not args.gt_label_dir.is_dir():
            parser.error('Evaluation requires an existing checkpoint file and --gt-label-dir directory')
        if config.dataset == 'rope3d':
            args.token_map = (args.token_map or args.info_dir / 'map_token2id.json').expanduser().resolve()
            if not args.token_map.is_file():
                parser.error(f'Rope3D token map does not exist: {args.token_map}')
        elif args.token_map is not None:
            parser.error('--token-map is only used by the Rope3D preset')

    from .engine.runner import run

    run(args, config)
