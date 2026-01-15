from __future__ import annotations

import argparse
from pathlib import Path

import torch


def _cmd_train(argv: list[str]) -> None:
    from nsp_test.train import build_argparser, train

    p = build_argparser()
    args = p.parse_args(argv)
    ckpt = train(args)
    print(f"saved checkpoint: {ckpt}")


def _cmd_infer(argv: list[str]) -> None:
    from nsp_test.infer import load_model, predict_next

    p = argparse.ArgumentParser(description="Infer next state")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--context", required=True, help="comma-separated ints, e.g. 1,2,3")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    device = torch.device(args.device)
    context = [int(s.strip()) for s in args.context.split(",") if s.strip()]
    model = load_model(Path(args.ckpt), device)
    result = predict_next(model, context, device)
    print(result)


def main() -> None:
    parser = argparse.ArgumentParser(description="NSP demo")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("train")
    sub.add_parser("infer")

    ns, rest = parser.parse_known_args()
    if ns.cmd == "train":
        _cmd_train(rest)
    elif ns.cmd == "infer":
        _cmd_infer(rest)
    else:
        raise SystemExit(f"unknown command: {ns.cmd}")


if __name__ == "__main__":
    main()
