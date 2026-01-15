from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import NextStateDataset, SyntheticConfig, generate_synthetic_sequences
from .model import TransformerNSP, TransformerNSPConfig


def _split_indices(n: int, val_ratio: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    n_val = int(round(n * val_ratio))
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]
    return train_idx, val_idx


@torch.no_grad()
def evaluate(model: TransformerNSP, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    total_correct = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        total_loss += float(loss.item())
        total_tokens += int(y.numel())
        pred = torch.argmax(logits, dim=-1)
        total_correct += int((pred == y).sum().item())

    avg_loss = total_loss / max(1, total_tokens)
    ppl = float(np.exp(avg_loss))
    acc = total_correct / max(1, total_tokens)
    return {"loss": avg_loss, "ppl": ppl, "acc": acc}


def train(args: argparse.Namespace) -> Path:
    device = torch.device(args.device)

    synth_cfg = SyntheticConfig(
        vocab_size=args.vocab_size,
        seq_len=args.seq_len,
        num_sequences=args.num_sequences,
        num_clusters=args.num_clusters,
        p_stay_cluster=args.p_stay_cluster,
        p_repeat_state=args.p_repeat_state,
        noise=args.noise,
        seed=args.seed,
    )

    sequences = generate_synthetic_sequences(synth_cfg)
    dataset = NextStateDataset(sequences)

    train_idx, val_idx = _split_indices(len(dataset), args.val_ratio, args.seed)
    train_ds = torch.utils.data.Subset(dataset, train_idx.tolist())
    val_ds = torch.utils.data.Subset(dataset, val_idx.tolist())

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model_cfg = TransformerNSPConfig(
        vocab_size=args.vocab_size,
        max_seq_len=args.seq_len - 1,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
    )

    model = TransformerNSP(model_cfg).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir = out_dir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Save config
    (run_dir / "config.json").write_text(
        json.dumps({"train": vars(args), "synthetic": asdict(synth_cfg), "model": asdict(model_cfg)}, indent=2),
        encoding="utf-8",
    )

    best_val = float("inf")
    ckpt_path = run_dir / "model.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}")
        running = 0.0
        tokens = 0

        for x, y in pbar:
            x = x.to(device)
            y = y.to(device)

            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()

            running += float(loss.item()) * int(y.numel())
            tokens += int(y.numel())
            pbar.set_postfix(loss=running / max(1, tokens))

        val_metrics = evaluate(model, val_loader, device)
        (run_dir / "metrics.jsonl").open("a", encoding="utf-8").write(json.dumps({"epoch": epoch, **val_metrics}) + "\n")

        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_cfg": asdict(model_cfg),
                },
                ckpt_path,
            )

    return ckpt_path


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Transformer NSP training (synthetic behavior sequences)")

    p.add_argument("--out-dir", default="artifacts", help="output directory")
    p.add_argument("--run-name", default="demo", help="subfolder under out-dir")

    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    # Data
    p.add_argument("--vocab-size", type=int, default=128)
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--num-sequences", type=int, default=50_000)
    p.add_argument("--val-ratio", type=float, default=0.1)

    p.add_argument("--num-clusters", type=int, default=8)
    p.add_argument("--p-stay-cluster", type=float, default=0.90)
    p.add_argument("--p-repeat-state", type=float, default=0.05)
    p.add_argument("--noise", type=float, default=0.02)

    # Model
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--nhead", type=int, default=8)
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--dim-feedforward", type=int, default=1024)
    p.add_argument("--dropout", type=float, default=0.1)

    # Train
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)

    p.add_argument("--seed", type=int, default=1337)
    return p


def main() -> None:
    args = build_argparser().parse_args()
    ckpt = train(args)
    print(f"saved checkpoint: {ckpt}")


if __name__ == "__main__":
    main()
