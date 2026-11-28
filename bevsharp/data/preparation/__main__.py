"""Command line entry for the dataset preparation scripts."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    datasets = parser.add_subparsers(dest="dataset", required=True)
    dair = datasets.add_parser("dair", help="DAIR-V2X-I infrastructure-side data")
    rope = datasets.add_parser("rope3d", help="Rope3D flat data with ImageSets")
    for subparser in (dair, rope):
        subparser.add_argument("--data-root", type=Path, required=True, help="Raw dataset directory")
        subparser.add_argument("--output-dir", type=Path, required=True, help="Generated metadata directory")
    dair.add_argument("--split-file", type=Path, required=True, help="Official infrastructure split JSON")
    rope.add_argument("--split-dir", type=Path, help="Directory with train.txt and val.txt (default: DATA_ROOT/ImageSets)")
    args = parser.parse_args()
    if args.dataset == "dair":
        from .dair import prepare

        train, val = prepare(args.data_root, args.output_dir, args.split_file)
    else:
        from .rope3d import prepare

        train, val = prepare(args.data_root, args.output_dir, args.split_dir)
    print(f"Prepared {train} training and {val} validation samples in {args.output_dir}")


if __name__ == "__main__":
    main()
