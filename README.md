# StockNet (PyTorch re-implementation)

A from-scratch PyTorch implementation of:

> Yumo Xu and Shay B. Cohen. 2018. **Stock Movement Prediction from Tweets and
> Historical Prices.** ACL 2018. https://aclanthology.org/P18-1183.pdf

trained on the authors' dataset: https://github.com/yumoxu/stocknet-dataset

The original paper's own code (TensorFlow 1.x, `stocknet-code`) is not used;
this is a clean re-implementation of the three components described in the
paper, verified to run end-to-end on the real released data.

## What's implemented

| Paper component | File | Paper section |
|---|---|---|
| Market Information Encoder (MIE) | `stocknet/model.py::MarketInformationEncoder` | 5.1, Eqs 3–8 |
| Variational Movement Decoder (VMD) | `stocknet/model.py::VariationalMovementDecoder` | 5.2, Eqs 9–22 |
| Attentive Temporal Auxiliary (ATA) | `stocknet/model.py::AttentiveTemporalAuxiliary` | 5.3, Eqs 23–26 |
| Recurrent variational lower bound + KL annealing + hybrid objective | `stocknet/train.py::compute_loss` | Eqs 11, 27–29 |
| Trading-day alignment / dataset construction | `stocknet/data_utils.py` | Section 4 |
| All 5 model variants from Table 1 | `--variant` flag | Section 6.3 |

Model variants (`--variant`):
- `hedge` — full model (**HedgeFundAnalyst**): tweets + prices, generative, temporal auxiliary
- `technical` — **TechnicalAnalyst**: prices only
- `fundamental` — **FundamentalAnalyst**: tweets only
- `independent` — **IndependentAnalyst**: no temporal auxiliary / ATA attention
- `discriminative` — **DiscriminativeAnalyst**: z = posterior mean, no KL term (ablates the VAE)

## Setup

```bash
pip install -r requirements.txt
git clone https://github.com/yumoxu/stocknet-dataset.git
```

## Train

```bash
python -m stocknet.train \
    --data_root /path/to/stocknet-dataset \
    --variant hedge \
    --epochs 50 --batch_size 32 --alpha 0.5
```

Useful flags: `--max_tickers N` for a fast smoke test on a subset of stocks,
`--vocab_path vocab.json` to cache/reuse a vocabulary, `--alpha` for the
temporal-auxiliary weight (Eq 28; paper's best value is 0.5 for `hedge`,
0.7 for `discriminative` — see `config.py` and Figure 4 of the paper).

Metrics reported: **accuracy** and **MCC** (Matthews Correlation
Coefficient), matching the paper's evaluation (Section 6.2).

## Known simplifications vs. the paper

These are documented in code comments (`data_utils.py`, `model.py`) and are
the natural places to tighten the implementation if you need paper-exact
numbers:

1. **Ticker-symbol position** in the Bi-GRU message encoder is approximated
   by string-matching the ticker in the tokenized tweet; the paper's own
   pipeline tracks this exactly during preprocessing.
2. **Neutral-zone labels** (movement inside `[-0.5%, 0.55%]`) are masked out
   of the loss per-day rather than pre-filtered from the raw time series
   before windows are built — functionally equivalent, simpler to implement.
3. Word embeddings are randomly initialized by default; pass
   `--pretrained_embed_path` (wired up in `config.py`) to load GloVe vectors
   as the paper does.

## Suggestions to make this a novel contribution (not just a re-implementation)

The original paper is from 2018 — pre-Transformer, pre-LLM, and price-only
technical features. There's a lot of room to extend it into something
publishable/portfolio-worthy. Roughly in order of "bang for the buck":

1. **Swap the text encoder for a pretrained LM.** Replace the Bi-GRU message
   encoder with a frozen or LoRA-tuned FinBERT/DistilBERT sentence embedding.
   This alone typically gives the biggest accuracy jump and is a clean,
   defensible ablation (`FUNDAMENTALANALYST` with BERT vs. with Bi-GRU).
2. **Cross-stock / graph structure.** StockNet treats each stock
   independently. Add a GNN layer (e.g., stocks connected by sector, or by a
   learned correlation graph) so that `z_t` for one stock can be informed by
   related stocks' latent states — a well-known gap the follow-up literature
   (e.g., HATS, TGC) addresses.
3. **Richer uncertainty use.** StockNet's latent `z_t` is Gaussian but only
   used for point prediction. Report calibration (Brier score, reliability
   diagrams) and use the posterior variance to build a **confidence-gated
   trading strategy** — only act on predictions where the model is
   confident — then backtest risk-adjusted returns (Sharpe ratio), not just
   accuracy/MCC. This directly engages the paper's "market is stochastic"
   motivation in a way the original paper never operationalizes.
4. **Replace the discrete up/down label with magnitude or volatility
   prediction** (regression head alongside the classification head) —
   multi-task learning in the spirit of ATA, but predicting *how much*, not
   just direction.
5. **Attention interpretability.** The paper's temporal/message attention
   weights (`v*`, `alpha`) are never visualized or validated. Adding
   attention visualizations tied to real news events (earnings calls,
   scandals) would make a compelling qualitative analysis section.
6. **Extend to more recent / different data.** The dataset stops at 2016.
   Re-collecting a 2020–2026 tweet+price dataset (or substituting Reddit/
   StockTwits, which are easier to access post-2023 Twitter API changes)
   and testing whether StockNet-style generative modeling still beats
   modern Transformer baselines would itself be a solid empirical
   contribution given how much market microstructure and social media
   composition has changed.
7. **Modern generative backbone.** Swap the VAE for a diffusion or
   normalizing-flow latent model for `z_t`, keeping MIE/ATA fixed — a clean
   "does the specific generative model matter" ablation.
8. **Rolling/online retraining + walk-forward evaluation** instead of one
   static train/dev/test split, which is more realistic for a live trading
   setting and would strengthen any claims about profitability.

Combining (1) + (3) — a pretrained financial LM for text, plus a
confidence-gated backtested trading strategy — is probably the most
efficient path to a genuinely novel, defensible extension without having to
rebuild the whole architecture.
