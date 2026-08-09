"""
Data pipeline for https://github.com/yumoxu/stocknet-dataset

Expected layout (as released by the authors):
  <root>/price/preprocessed/<TICKER>.txt
      tab-separated, one row per trading day, most-recent-first:
      date  movement_pct  norm_open  norm_high  norm_low  norm_close  volume
  <root>/tweet/preprocessed/<TICKER>/<YYYY-MM-DD>
      one JSON object per line: {"text": [tok, tok, ...], "created_at": ..., "user_id_str": ...}
      (one file per *calendar* date; missing file == no tweets that day)

This module implements "trading-day alignment" (paper Section 4): for a
target trading day d_T we take the `lag` most recent trading days
d_1 < d_2 < ... < d_T (=d) that have price data, and, for each of them,
gather the message corpus M_t published on that calendar date together
with the (already-normalized) price vector, forming one sample of length T.

Simplifications relative to a research-grade re-implementation:
  * We approximate the message-level ticker-symbol position by locating the
    (lower-cased) ticker string as a token in the message; if not found we
    fall back to standard Bi-GRU pooling (see model.py).
  * Neutral-zone days (movement inside [lower_thresh, upper_thresh]) get a
    `label_mask = 0` and do not contribute to the loss, rather than being
    globally pre-filtered from the raw price series (functionally
    equivalent, simpler to implement on top of the raw per-ticker files).
"""
import json
import os
import random
from collections import Counter
from datetime import datetime

import torch
from torch.utils.data import Dataset

PAD, UNK = "<pad>", "<unk>"


# --------------------------------------------------------------------------- #
# Vocabulary
# --------------------------------------------------------------------------- #
class Vocab:
    def __init__(self, tokens_iter, max_size=50000, min_freq=1):
        counter = Counter()
        for toks in tokens_iter:
            counter.update(toks)
        self.itos = [PAD, UNK] + [
            w for w, c in counter.most_common(max_size - 2) if c >= min_freq
        ]
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def encode(self, token):
        return self.stoi.get(token, self.stoi[UNK])

    def __len__(self):
        return len(self.itos)

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.itos, f)

    @classmethod
    def load(cls, path):
        v = cls.__new__(cls)
        with open(path) as f:
            v.itos = json.load(f)
        v.stoi = {w: i for i, w in enumerate(v.itos)}
        return v


# --------------------------------------------------------------------------- #
# Raw file readers
# --------------------------------------------------------------------------- #
def read_price_file(path):
    """Returns dict: date_str -> (movement_pct, open, high, low, close, volume),
    and the sorted (ascending) list of date strings."""
    rows = {}
    with open(path) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) != 7:
                continue
            date, mov, o, h, l, c, v = parts
            rows[date] = tuple(float(x) for x in (mov, o, h, l, c, v))
    dates = sorted(rows.keys())
    return rows, dates


def read_tweet_file(path, max_tweets, max_tokens):
    """Returns list of token-id-ready token lists (raw tokens, capped)."""
    if not os.path.exists(path):
        return []
    msgs = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            toks = obj.get("text", [])[:max_tokens]
            if toks:
                msgs.append(toks)
            if len(msgs) >= max_tweets:
                break
    return msgs


# --------------------------------------------------------------------------- #
# Sample index construction (trading-day alignment, paper Section 4)
# --------------------------------------------------------------------------- #
def build_sample_index(root, tickers, lag, date_lo, date_hi, require_tweets=True):
    """Returns a list of samples; each sample is a dict:
       {"ticker": str, "dates": [d_1,...,d_T]}   (T == lag)
    restricted to target day d_T in [date_lo, date_hi)."""
    price_dir = os.path.join(root, "price", "preprocessed")
    tweet_dir = os.path.join(root, "tweet", "preprocessed")
    samples = []
    for ticker in tickers:
        price_path = os.path.join(price_dir, f"{ticker}.txt")
        if not os.path.exists(price_path):
            continue
        rows, dates = read_price_file(price_path)
        for i in range(lag - 1, len(dates)):
            target_date = dates[i]
            if not (date_lo <= target_date < date_hi):
                continue
            window = dates[i - lag + 1: i + 1]
            if require_tweets:
                ok = all(
                    os.path.exists(os.path.join(tweet_dir, ticker, d)) for d in window
                )
                if not ok:
                    continue
            samples.append({"ticker": ticker, "dates": window})
    return samples


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class StockNetDataset(Dataset):
    def __init__(self, root, samples, vocab: Vocab, cfg, price_cache=None):
        self.root = root
        self.samples = samples
        self.vocab = vocab
        self.cfg = cfg
        self.tweet_dir = os.path.join(root, "tweet", "preprocessed")
        self.price_dir = os.path.join(root, "price", "preprocessed")
        self._price_cache = price_cache if price_cache is not None else {}

    def _get_price_rows(self, ticker):
        if ticker not in self._price_cache:
            rows, _ = read_price_file(os.path.join(self.price_dir, f"{ticker}.txt"))
            self._price_cache[ticker] = rows
        return self._price_cache[ticker]

    def _label(self, movement_pct):
        cfg = self.cfg
        if movement_pct > cfg.label_upper_thresh:
            return 1, 1  # (label, mask=valid)
        elif movement_pct <= cfg.label_lower_thresh:
            return 0, 1
        else:
            return 0, 0  # neutral zone -> masked out of loss

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        ticker, dates = sample["ticker"], sample["dates"]
        rows = self._get_price_rows(ticker)
        cfg = self.cfg
        T, K, L = len(dates), cfg.max_tweets_per_day, cfg.max_tokens_per_tweet

        tokens = torch.zeros(T, K, L, dtype=torch.long)
        lengths = torch.ones(T, K, dtype=torch.long)  # avoid 0-length packing issues
        symbol_pos = torch.full((T, K), -1, dtype=torch.long)
        msg_mask = torch.zeros(T, K, dtype=torch.long)
        price_feats = torch.zeros(T, cfg.price_feat_size, dtype=torch.float)
        labels = torch.zeros(T, dtype=torch.long)
        label_mask = torch.zeros(T, dtype=torch.long)

        ticker_lower = ticker.lower()
        for t, date in enumerate(dates):
            mov, o, h, l, c, v = rows[date]
            price_feats[t] = torch.tensor([h, l, c], dtype=torch.float)  # Eq 3 price part
            lab, mask = self._label(mov)
            labels[t], label_mask[t] = lab, mask

            msgs = read_tweet_file(
                os.path.join(self.tweet_dir, ticker, date), K, L
            )
            for k, toks in enumerate(msgs[:K]):
                ids = [self.vocab.encode(w) for w in toks]
                n = len(ids)
                tokens[t, k, :n] = torch.tensor(ids, dtype=torch.long)
                lengths[t, k] = max(n, 1)
                msg_mask[t, k] = 1
                pos = -1
                for j, w in enumerate(toks):
                    if ticker_lower in w.lower():
                        pos = j
                        break
                symbol_pos[t, k] = pos

        return {
            "tokens": tokens,
            "lengths": lengths,
            "symbol_pos": symbol_pos,
            "msg_mask": msg_mask,
            "price_feats": price_feats,
            "labels": labels,
            "label_mask": label_mask,
        }


def collate_fn(batch):
    out = {}
    for key in batch[0]:
        out[key] = torch.stack([b[key] for b in batch], dim=0)
    return out


def build_vocab_from_samples(root, samples, cfg, max_scan=20000):
    tweet_dir = os.path.join(root, "tweet", "preprocessed")

    def token_iter():
        random.shuffle(samples)
        n = 0
        for s in samples:
            for date in s["dates"]:
                path = os.path.join(tweet_dir, s["ticker"], date)
                if not os.path.exists(path):
                    continue
                for msgs in [read_tweet_file(path, cfg.max_tweets_per_day, cfg.max_tokens_per_tweet)]:
                    for toks in msgs:
                        yield toks
                n += 1
                if n >= max_scan:
                    return

    return Vocab(token_iter(), max_size=cfg.vocab_size)


def default_tickers(root):
    """All tickers with both price and tweet data available."""
    price_dir = os.path.join(root, "price", "preprocessed")
    tweet_dir = os.path.join(root, "tweet", "preprocessed")
    price_tickers = {f[:-4] for f in os.listdir(price_dir) if f.endswith(".txt")}
    tweet_tickers = set(os.listdir(tweet_dir))
    return sorted(price_tickers & tweet_tickers)
