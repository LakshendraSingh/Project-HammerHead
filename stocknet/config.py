"""
Configuration for StockNet (Xu & Cohen, ACL 2018)
"Stock Movement Prediction from Tweets and Historical Prices"
https://aclanthology.org/P18-1183.pdf

All defaults below mirror the hyperparameters reported in Section 6.1
of the paper. Feel free to override any of these from the command line
when running train.py (see train.py --help).
"""
from dataclasses import dataclass


@dataclass
class StockNetConfig:
    # ---------------- Data / alignment ----------------
    lag: int = 5                 # trading-day lag window (Delta d), paper uses 5
    max_tweets_per_day: int = 40      # K: max messages per trading day
    max_tokens_per_tweet: int = 30    # L: max tokens per message
    train_start: str = "2014-01-01"
    train_end: str = "2015-08-01"
    dev_end: str = "2015-10-01"
    test_end: str = "2016-01-01"

    # class-balance thresholds used by the paper to build binary labels
    label_lower_thresh: float = -0.005   # -0.5%
    label_upper_thresh: float = 0.0055   # +0.55%

    # ---------------- Embedding ----------------
    word_embed_size: int = 50     # kept small to control memory (paper 6.1)
    vocab_size: int = 50000
    pretrained_embed_path: str = ""   # path to GloVe file, optional

    # ---------------- Market Information Encoder (MIE) ----------------
    mie_hidden_size: int = 100    # message embedding layer (Bi-GRU) hidden size
    price_feat_size: int = 3      # normalized close/high/low

    # ---------------- Variational Movement Decoder (VMD) ----------------
    vmd_hidden_size: int = 150    # h_s_t GRU hidden size and latent z size
    latent_size: int = 150

    # ---------------- Attentive Temporal Auxiliary (ATA) ----------------
    g_size: int = 150             # size of g_t (final representation)

    # ---------------- Training ----------------
    batch_size: int = 32
    epochs: int = 50
    learning_rate: float = 1e-3
    dropout: float = 0.3
    grad_clip: float = 5.0

    # KL annealing (Bowman et al. 2016): weight ramps from 0 -> 1 over
    # `kl_anneal_steps` optimisation steps.
    kl_anneal_steps: int = 2000

    # auxiliary weight alpha in Eq. (28); paper's best value for the full
    # model (HedgeFundAnalyst) is 0.5, for the discriminative variant 0.7
    aux_alpha: float = 0.5

    # variant of the model to train: "hedge" (full, generative + aux),
    # "technical" (price-only), "fundamental" (tweet-only),
    # "independent" (no temporal auxiliary), "discriminative" (no KL / z=mu)
    variant: str = "hedge"

    device: str = "cuda"          # falls back to cpu automatically if unavailable
    seed: int = 42
