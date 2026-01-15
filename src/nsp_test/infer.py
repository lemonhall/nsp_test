from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import torch

from .model import TransformerNSP, TransformerNSPConfig


@dataclass(frozen=True)
class InferenceResult:
    context: list[int]
    predicted_next: int


def load_model(ckpt_path: Path, device: torch.device) -> TransformerNSP:
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = TransformerNSPConfig(**ckpt["model_cfg"])
    model = TransformerNSP(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def predict_next(model: TransformerNSP, context: list[int], device: torch.device) -> InferenceResult:
    x = torch.tensor([context], dtype=torch.long, device=device)
    y = model.predict_next(x)
    return InferenceResult(context=context, predicted_next=int(y.item()))


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="NSP inference: predict next state from context")
    p.add_argument("--ckpt", required=True, help="path to artifacts/.../model.pt")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--context",
        required=True,
        help="comma-separated int tokens, e.g. 1,2,3,4",
    )
    return p


def main() -> None:
    args = build_argparser().parse_args()
    device = torch.device(args.device)

    context = [int(s.strip()) for s in args.context.split(",") if s.strip()]
    model = load_model(Path(args.ckpt), device)

    result = predict_next(model, context, device)
    print(json.dumps(result.__dict__, ensure_ascii=False))


if __name__ == "__main__":
    main()
