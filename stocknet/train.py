"""
Train / evaluate StockNet on the stocknet-dataset.

Usage:
    python -m stocknet.train --data_root /path/to/stocknet-dataset --variant hedge

Implements the recurrent variational lower bound (Eq 11) turned into the
per-sample hybrid training objective (Eqs 27-29):

    f_t = log p(y_t | x_<=t, z_<=t)  -  lambda * KL[q(z_t|...) || p(z_t|...)]   for t=1..T
    v   = [alpha * v*, 1]                                                       (Eq 28)
    F   = mean_batch( sum_t v_t * f_t )                                         (Eq 29)

We minimize -F. lambda is linearly annealed 0->1 over `kl_anneal_steps`
optimizer steps (Bowman et al. 2016), and alpha is `cfg.aux_alpha` (Eq 28).
"""
import argparse
import math
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import StockNetConfig
from .data_utils import (
    Vocab,
    StockNetDataset,
    build_sample_index,
    build_vocab_from_samples,
    collate_fn,
    default_tickers,
)
from .model import StockNet


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_loss(outputs, batch, alpha, kl_lambda):
    """Returns scalar loss (to minimize) and a dict of stats for logging."""
    labels = batch["labels"]            # [B,T]
    label_mask = batch["label_mask"].float()  # [B,T]
    B, T = labels.shape

    main_labels = labels[:, -1]
    main_mask = label_mask[:, -1]
    log_p_main = -F.cross_entropy(
        outputs["y_main_logits"], main_labels, reduction="none"
    )  # [B]

    kl = outputs["kl"]  # [B,T]
    f_main = log_p_main - kl_lambda * kl[:, -1]
    f_main = f_main * main_mask

    if T > 1 and outputs["y_aux_logits"].shape[1] > 0:
        aux_labels = labels[:, :-1]
        aux_mask = label_mask[:, :-1]
        aux_logits = outputs["y_aux_logits"]
        log_p_aux = -F.cross_entropy(
            aux_logits.reshape(-1, 2), aux_labels.reshape(-1), reduction="none"
        ).view(B, T - 1)
        f_aux = (log_p_aux - kl_lambda * kl[:, :-1]) * aux_mask  # [B,T-1]
        attn = outputs["attn_weights"]  # [B,T-1], already softmax-normalized
        # Eq 28: v = [alpha * v*, 1] ; combine weighted aux terms with main term
        weighted_aux = (alpha * attn * f_aux).sum(dim=-1)  # [B]
    else:
        weighted_aux = torch.zeros(B, device=labels.device)

    F_obj = weighted_aux + f_main  # Eq 29 (per-sample), averaged below
    valid = main_mask.clamp(min=1e-8)
    loss = -(F_obj).sum() / valid.sum().clamp(min=1.0)

    with torch.no_grad():
        pred = outputs["y_main_logits"].argmax(-1)
        correct = ((pred == main_labels).float() * main_mask).sum()
        n_valid = main_mask.sum().clamp(min=1.0)
        acc = (correct / n_valid).item()
    return loss, {"acc": acc, "n_valid": n_valid.item()}


def mcc_from_confusion(tp, tn, fp, fn):
    num = tp * tn - fp * fn
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return num / den if den > 0 else 0.0


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    tp = tn = fp = fn = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(batch)
        labels = batch["labels"][:, -1]
        mask = batch["label_mask"][:, -1].bool()
        pred = outputs["y_main_logits"].argmax(-1)
        labels, pred = labels[mask], pred[mask]
        tp += int(((pred == 1) & (labels == 1)).sum())
        tn += int(((pred == 0) & (labels == 0)).sum())
        fp += int(((pred == 1) & (labels == 0)).sum())
        fn += int(((pred == 0) & (labels == 1)).sum())
    total = tp + tn + fp + fn
    acc = (tp + tn) / total if total else 0.0
    mcc = mcc_from_confusion(tp, tn, fp, fn)
    return acc, mcc


def build_datasets(args, cfg):
    tickers = default_tickers(args.data_root)
    if args.max_tickers:
        tickers = tickers[: args.max_tickers]

    train_samples = build_sample_index(
        args.data_root, tickers, cfg.lag, cfg.train_start, cfg.train_end
    )
    dev_samples = build_sample_index(
        args.data_root, tickers, cfg.lag, cfg.train_end, cfg.dev_end
    )
    test_samples = build_sample_index(
        args.data_root, tickers, cfg.lag, cfg.dev_end, cfg.test_end
    )
    print(f"tickers={len(tickers)} train={len(train_samples)} "
          f"dev={len(dev_samples)} test={len(test_samples)}")

    if args.vocab_path and os.path.exists(args.vocab_path):
        vocab = Vocab.load(args.vocab_path)
    else:
        vocab = build_vocab_from_samples(args.data_root, train_samples, cfg)
        if args.vocab_path:
            vocab.save(args.vocab_path)
    print(f"vocab size={len(vocab)}")

    train_ds = StockNetDataset(args.data_root, train_samples, vocab, cfg)
    dev_ds = StockNetDataset(args.data_root, dev_samples, vocab, cfg)
    test_ds = StockNetDataset(args.data_root, test_samples, vocab, cfg)
    return train_ds, dev_ds, test_ds, vocab


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True, help="path to stocknet-dataset repo")
    parser.add_argument("--variant", default="hedge", choices=sorted(StockNet.VARIANTS))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--max_tickers", type=int, default=None,
                         help="limit #tickers for quick smoke tests")
    parser.add_argument("--vocab_path", default="vocab.json")
    parser.add_argument("--ckpt_path", default="stocknet_best.pt")
    parser.add_argument("--num_workers", type=int, default=2)
    args = parser.parse_args()

    cfg = StockNetConfig()
    cfg.variant = args.variant
    if args.epochs:
        cfg.epochs = args.epochs
    if args.batch_size:
        cfg.batch_size = args.batch_size
    if args.lr:
        cfg.learning_rate = args.lr
    if args.alpha is not None:
        cfg.aux_alpha = args.alpha

    set_seed(cfg.seed)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"device={device} variant={cfg.variant}")

    train_ds, dev_ds, test_ds, vocab = build_datasets(args, cfg)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                               collate_fn=collate_fn, num_workers=args.num_workers, drop_last=True)
    dev_loader = DataLoader(dev_ds, batch_size=cfg.batch_size, shuffle=False,
                             collate_fn=collate_fn, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False,
                              collate_fn=collate_fn, num_workers=args.num_workers)

    model = StockNet(cfg, vocab_size=len(vocab)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)

    step = 0
    best_dev_mcc = -1.0
    for epoch in range(cfg.epochs):
        model.train()
        running_loss, running_acc, nb = 0.0, 0.0, 0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            kl_lambda = min(1.0, step / max(1, cfg.kl_anneal_steps))
            outputs = model(batch)
            loss, stats = compute_loss(outputs, batch, cfg.aux_alpha, kl_lambda)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

            running_loss += loss.item()
            running_acc += stats["acc"]
            nb += 1
            step += 1

        dev_acc, dev_mcc = evaluate(model, dev_loader, device)
        print(f"epoch {epoch+1}/{cfg.epochs} "
              f"train_loss={running_loss/max(nb,1):.4f} train_acc={running_acc/max(nb,1):.4f} "
              f"dev_acc={dev_acc:.4f} dev_mcc={dev_mcc:.4f} kl_lambda={kl_lambda:.3f}")

        if dev_mcc > best_dev_mcc:
            best_dev_mcc = dev_mcc
            torch.save({"model": model.state_dict(), "cfg": cfg}, args.ckpt_path)

    ckpt = torch.load(args.ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    test_acc, test_mcc = evaluate(model, test_loader, device)
    print(f"[TEST] acc={test_acc:.4f} mcc={test_mcc:.4f}")


if __name__ == "__main__":
    main()
