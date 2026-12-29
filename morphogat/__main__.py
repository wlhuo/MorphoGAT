import argparse
from pathlib import Path

import numpy as np
import torch

from .config import Config
from .datasets import prepare_data
from .experiment import GROUPS, SEEDS, predict, train_model


def main():
    parser = argparse.ArgumentParser(prog="morphogat")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser(
        "prepare", help="Verify and preprocess the four public 10x sections"
    )
    train = commands.add_parser("train", help="Train and score held-out tissue groups")
    infer = commands.add_parser(
        "predict", help="Predict one section using the saved full model"
    )
    for cmd in (prepare, train):
        cmd.add_argument("--data", type=Path, default=Path("data"))
    for cmd in (train, infer):
        cmd.add_argument(
            "--device", default="cuda" if torch.cuda.is_available() else "cpu"
        )
        cmd.add_argument("--output", type=Path, required=True)
    train.add_argument("--groups", choices=GROUPS, nargs="+", default=list(GROUPS))
    train.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    train.add_argument("--epochs", type=int, default=60)
    train.add_argument("--ablations", action="store_true")
    infer.add_argument("--run", type=Path, required=True)
    infer.add_argument("--group", choices=GROUPS, required=True)
    infer.add_argument("--seed", type=int, required=True)
    infer.add_argument("--section", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.command == "prepare":
        prepare_data(args.data)
    elif args.command == "train":
        cfg = Config()
        cfg.training.epochs = args.epochs
        train_model(
            args.data,
            args.output,
            args.groups,
            args.seeds,
            args.device,
            args.ablations,
            cfg,
        )
    else:
        result = predict(args.run, args.group, args.seed, args.section, args.device)
        with args.output.open("xb") as f:
            np.savez_compressed(f, **result)


if __name__ == "__main__":
    main()
