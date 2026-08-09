"""
StockNet model implementation, following:

Yumo Xu and Shay B. Cohen. 2018.
"Stock Movement Prediction from Tweets and Historical Prices."
ACL 2018. https://aclanthology.org/P18-1183.pdf

Three components (paper Section 5), wired together in StockNet:
  1. MIE  - Market Information Encoder      (Section 5.1, Eqs 3-8)
  2. VMD  - Variational Movement Decoder    (Section 5.2, Eqs 9-22)
  3. ATA  - Attentive Temporal Auxiliary    (Section 5.3, Eqs 23-29)

Shapes use B = batch size, T = lag (#trading days per sample),
K = max #messages/day, L = max #tokens/message.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

NEG_INF = -1e9


# --------------------------------------------------------------------------- #
# 1. Market Information Encoder (MIE)
# --------------------------------------------------------------------------- #
class MessageEmbeddingLayer(nn.Module):
    """Encodes a single message into a vector using a Bi-GRU and averaging
    the forward/backward hidden states at the stock-symbol position
    (paper Eqs 4-6). If the symbol token cannot be located in the message
    (tokenization noise, symbol absent, etc.) we gracefully fall back to
    standard last-forward / first-backward pooling, which is the usual
    Bi-GRU sentence-encoder pooling."""

    def __init__(self, embed_size: int, hidden_size: int, dropout: float = 0.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.gru_fwd = nn.GRU(embed_size, hidden_size, batch_first=True)
        self.gru_bwd = nn.GRU(embed_size, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, embedded, lengths, symbol_pos):
        """
        embedded:   [N, L, E]  (N = B*T*K messages flattened)
        lengths:    [N]        true token length of each message (>=1)
        symbol_pos: [N]        index of ticker-symbol token, or -1 if absent
        returns:    [N, H]     message embedding m
        """
        N, L, E = embedded.shape
        device = embedded.device
        embedded = self.dropout(embedded)

        # forward pass (respect variable lengths via pack_padded_sequence)
        lengths_clamped = lengths.clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths_clamped, batch_first=True, enforce_sorted=False
        )
        fwd_out, _ = self.gru_fwd(packed)
        fwd_out, _ = nn.utils.rnn.pad_packed_sequence(
            fwd_out, batch_first=True, total_length=L
        )  # [N, L, H]

        # backward pass: reverse each sequence (respecting true length), run GRU,
        # then reverse the outputs back so bwd_out[:, i] corresponds to token i.
        idx = torch.arange(L, device=device).unsqueeze(0).expand(N, L)
        rev_idx = (lengths.unsqueeze(1) - 1 - idx).clamp(min=0)
        flipped = torch.gather(
            embedded, 1, rev_idx.unsqueeze(-1).expand(-1, -1, E)
        )
        packed_b = nn.utils.rnn.pack_padded_sequence(
            flipped, lengths_clamped, batch_first=True, enforce_sorted=False
        )
        bwd_out, _ = self.gru_bwd(packed_b)
        bwd_out, _ = nn.utils.rnn.pad_packed_sequence(
            bwd_out, batch_first=True, total_length=L
        )
        bwd_out = torch.gather(
            bwd_out, 1, rev_idx.unsqueeze(-1).expand(-1, -1, self.hidden_size)
        )  # un-reverse -> bwd_out[:, i] = backward hidden state ending at token i

        last_valid = (lengths_clamped.to(device) - 1).clamp(min=0)
        has_symbol = symbol_pos >= 0
        pos = torch.where(has_symbol, symbol_pos, last_valid)  # fallback -> last token
        pos_fwd = pos.clamp(max=L - 1)
        pos_bwd = torch.where(has_symbol, symbol_pos, torch.zeros_like(symbol_pos)).clamp(max=L - 1)

        h_fwd = torch.gather(fwd_out, 1, pos_fwd.view(N, 1, 1).expand(-1, 1, self.hidden_size)).squeeze(1)
        h_bwd = torch.gather(bwd_out, 1, pos_bwd.view(N, 1, 1).expand(-1, 1, self.hidden_size)).squeeze(1)
        m = 0.5 * (h_fwd + h_bwd)
        return m


class MarketInformationEncoder(nn.Module):
    """MIE: turns raw tweets + prices for each trading day into x_t (Eq 3)."""

    def __init__(self, vocab_size, embed_size, mie_hidden, price_feat_size,
                 dropout=0.0, pretrained_embeddings=None, use_text=True, use_price=True):
        super().__init__()
        self.use_text = use_text
        self.use_price = use_price
        self.mie_hidden = mie_hidden

        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=0)
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(pretrained_embeddings)

        self.msg_encoder = MessageEmbeddingLayer(embed_size, mie_hidden, dropout)

        # news-level attention (Eq 7-8)
        self.W_m_u = nn.Linear(mie_hidden, mie_hidden, bias=False)
        self.w_u = nn.Linear(mie_hidden, 1, bias=False)

        self.dropout = nn.Dropout(dropout)

    def encode_corpus(self, tokens, lengths, symbol_pos, msg_mask):
        """
        tokens:     [B, T, K, L] token ids
        lengths:    [B, T, K]
        symbol_pos: [B, T, K]
        msg_mask:   [B, T, K]  1 if message k on day t is real (not padding)
        returns c:  [B, T, H]  corpus embedding per trading day
        """
        B, T, K, L = tokens.shape
        flat_tokens = tokens.view(B * T * K, L)
        flat_len = lengths.view(B * T * K)
        flat_pos = symbol_pos.view(B * T * K)

        embedded = self.embedding(flat_tokens)  # [N, L, E]
        m = self.msg_encoder(embedded, flat_len, flat_pos)  # [N, H]
        m = m.view(B, T, K, self.mie_hidden)

        mask = msg_mask.unsqueeze(-1)  # [B,T,K,1]
        m = m * mask  # zero out padding messages

        # Eq 7: attention over K messages within each trading day
        u = self.w_u(torch.tanh(self.W_m_u(m))).squeeze(-1)  # [B,T,K]
        u = u.masked_fill(msg_mask == 0, NEG_INF)
        # days with zero messages: avoid softmax(-inf,...,-inf) -> nan
        no_msg_day = (msg_mask.sum(-1) == 0)
        u = torch.where(no_msg_day.unsqueeze(-1), torch.zeros_like(u), u)
        alpha = F.softmax(u, dim=-1)  # [B,T,K]
        alpha = alpha * msg_mask
        c = torch.einsum("btk,btkh->bth", alpha, m)  # Eq 8
        return c

    def forward(self, tokens, lengths, symbol_pos, msg_mask, price_feats):
        """
        price_feats: [B, T, price_feat_size], already normalized as
                     p_t = p_tilde_t / p_tilde^c_{t-1} - 1  (paper Section 5.1)
        returns x:   [B, T, H + price_feat_size]
        """
        B, T = price_feats.shape[:2]
        if self.use_text:
            c = self.encode_corpus(tokens, lengths, symbol_pos, msg_mask)
        else:
            c = torch.zeros(B, T, self.mie_hidden, device=price_feats.device)

        if not self.use_price:
            price_feats = torch.zeros_like(price_feats)

        x = torch.cat([c, price_feats], dim=-1)
        return self.dropout(x)


# --------------------------------------------------------------------------- #
# 2. Variational Movement Decoder (VMD)
# --------------------------------------------------------------------------- #
class VariationalMovementDecoder(nn.Module):
    """VMD: recurrent latent-variable decoder (Eqs 9-22)."""

    def __init__(self, x_size, hidden_size, latent_size, dropout=0.0,
                 stochastic=True):
        super().__init__()
        self.hidden_size = hidden_size
        self.latent_size = latent_size
        self.stochastic = stochastic  # False => "discriminative" variant (z = mu, no KL)

        self.gru_cell = nn.GRUCell(x_size, hidden_size)

        post_in = latent_size + x_size + hidden_size + 2  # [z_{t-1}, x_t, h_s_t, y_t (one-hot)]
        self.W_phi_z = nn.Linear(post_in, hidden_size)
        self.W_phi_mu = nn.Linear(hidden_size, latent_size)
        self.W_phi_logvar = nn.Linear(hidden_size, latent_size)

        prior_in = latent_size + x_size + hidden_size  # [z_{t-1}, x_t, h_s_t]
        self.W_theta_z = nn.Linear(prior_in, hidden_size)
        self.W_theta_mu = nn.Linear(hidden_size, latent_size)
        self.W_theta_logvar = nn.Linear(hidden_size, latent_size)

        g_in = x_size + hidden_size + latent_size
        self.W_g = nn.Linear(g_in, hidden_size)
        self.W_y = nn.Linear(hidden_size, 2)  # auxiliary prediction head (t < T)

        self.dropout = nn.Dropout(dropout)

    def step(self, x_t, y_t_onehot, h_s_prev, z_prev, use_posterior: bool):
        """One recurrent step. If use_posterior, sample z_t ~ q(z_t | ...) using
        the true label y_t (only valid for t < T, where y_t is *observed*
        history, not the quantity we are trying to predict).
        If not use_posterior (t == T), z_t = prior mean (deterministic), as
        per Zhang et al. 2016 / paper Section 5.2 'Decoding'."""
        h_s_t = self.gru_cell(x_t, h_s_prev)

        # prior branch (always computed - needed for KL and for zT)
        prior_in = torch.cat([z_prev, x_t, h_s_t], dim=-1)
        h_z_prior = torch.tanh(self.W_theta_z(prior_in))
        mu0 = self.W_theta_mu(h_z_prior)
        logvar0 = self.W_theta_logvar(h_z_prior)

        kl = None
        if use_posterior and self.stochastic:
            post_in = torch.cat([z_prev, x_t, h_s_t, y_t_onehot], dim=-1)
            h_z_post = torch.tanh(self.W_phi_z(post_in))
            mu = self.W_phi_mu(h_z_post)
            logvar = self.W_phi_logvar(h_z_post)
            eps = torch.randn_like(mu)
            z_t = mu + torch.exp(0.5 * logvar) * eps  # Eq 17 reparameterization
            # closed-form Gaussian KL[q(mu,logvar) || p(mu0,logvar0)]
            kl = 0.5 * torch.sum(
                logvar0 - logvar
                + (logvar.exp() + (mu - mu0).pow(2)) / logvar0.exp()
                - 1,
                dim=-1,
            )
        elif use_posterior and not self.stochastic:
            # discriminative variant: skip sampling, z_t = posterior mean, no KL
            post_in = torch.cat([z_prev, x_t, h_s_t, y_t_onehot], dim=-1)
            h_z_post = torch.tanh(self.W_phi_z(post_in))
            z_t = self.W_phi_mu(h_z_post)
            kl = torch.zeros(x_t.size(0), device=x_t.device)
        else:
            # t == T: use the prior mean only (no ground-truth peeking)
            z_t = mu0
            kl = torch.zeros(x_t.size(0), device=x_t.device)

        g_t = torch.tanh(self.W_g(torch.cat([x_t, h_s_t, z_t], dim=-1)))  # Eq 21
        g_t = self.dropout(g_t)
        return h_s_t, z_t, g_t, kl

    def forward(self, x, y_onehot):
        """
        x:        [B, T, x_size]
        y_onehot: [B, T, 2]  one-hot ground-truth labels (y_T's true label is
                  included for loss computation only, never fed into the net)
        returns:
          g_all:  [B, T, hidden_size]   (g_1 .. g_T)
          y_aux_logits: [B, T-1, 2]     (auxiliary prediction logits, t=1..T-1)
          kl_all: [B, T]                (per-step KL, 0 at t=T)
        """
        B, T, _ = x.shape
        device = x.device
        h_s = torch.zeros(B, self.hidden_size, device=device)
        z = torch.zeros(B, self.latent_size, device=device)

        g_list, kl_list, aux_logits_list = [], [], []
        for t in range(T):
            is_last = (t == T - 1)
            h_s, z, g_t, kl_t = self.step(
                x[:, t], y_onehot[:, t], h_s, z, use_posterior=not is_last
            )
            g_list.append(g_t)
            kl_list.append(kl_t)
            if not is_last:
                aux_logits_list.append(self.W_y(g_t))

        g_all = torch.stack(g_list, dim=1)              # [B,T,H]
        kl_all = torch.stack(kl_list, dim=1)             # [B,T]
        y_aux_logits = torch.stack(aux_logits_list, dim=1) if aux_logits_list \
            else torch.zeros(B, 0, 2, device=device)     # [B,T-1,2]
        return g_all, y_aux_logits, kl_all


# --------------------------------------------------------------------------- #
# 3. Attentive Temporal Auxiliary (ATA)
# --------------------------------------------------------------------------- #
class AttentiveTemporalAuxiliary(nn.Module):
    """ATA: combines auxiliary predictions into the main prediction via a
    temporal attention mechanism (Eqs 23-26), and builds the final training
    weight vector v (Eqs 28)."""

    def __init__(self, g_size, dropout=0.0, use_attention=True):
        super().__init__()
        self.use_attention = use_attention
        self.W_g_i = nn.Linear(g_size, g_size, bias=False)
        self.w_i = nn.Linear(g_size, 1, bias=False)
        self.W_g_d = nn.Linear(g_size, g_size, bias=False)
        self.W_T = nn.Linear(2 + g_size, 2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, g_all, y_aux_logits):
        """
        g_all:        [B, T, H]   g_1..g_T
        y_aux_logits: [B, T-1, 2] auxiliary logits for t=1..T-1
        returns:
          y_main_logits: [B, 2]
          attn_weights:  [B, T-1]  (v*, softmax over history; empty if T==1
                                    or use_attention=False)
        """
        B, T, H = g_all.shape
        g_T = g_all[:, -1]              # [B,H]

        if T == 1 or not self.use_attention:
            main_in = torch.cat([torch.zeros(B, 2, device=g_all.device), g_T], dim=-1)
            y_main_logits = self.W_T(main_in)
            return y_main_logits, torch.zeros(B, max(T - 1, 0), device=g_all.device)

        G_star = g_all[:, :-1]          # [B, T-1, H]

        v_i = self.w_i(torch.tanh(self.W_g_i(G_star))).squeeze(-1)          # Eq 23: [B,T-1]
        v_d = torch.einsum("bth,bh->bt", torch.tanh(self.W_g_d(G_star)), g_T)  # Eq 24: [B,T-1]
        v_star = F.softmax(v_i * v_d, dim=-1)                                # Eq 25: [B,T-1]

        y_aux_probs = F.softmax(y_aux_logits, dim=-1)                        # [B,T-1,2]
        weighted_aux = torch.einsum("bt,btc->bc", v_star, y_aux_probs)       # Eq 26 (Y*~ v*^T)

        main_in = torch.cat([weighted_aux, g_T], dim=-1)
        y_main_logits = self.W_T(self.dropout(main_in))
        return y_main_logits, v_star


# --------------------------------------------------------------------------- #
# Full StockNet
# --------------------------------------------------------------------------- #
class StockNet(nn.Module):
    VARIANTS = {"hedge", "technical", "fundamental", "independent", "discriminative"}

    def __init__(self, cfg, vocab_size, pretrained_embeddings=None):
        super().__init__()
        variant = cfg.variant
        assert variant in self.VARIANTS, f"unknown variant {variant}"
        self.variant = variant

        use_text = variant != "technical"
        use_price = variant != "fundamental"
        stochastic = variant != "discriminative"
        use_attention = variant != "independent"

        self.mie = MarketInformationEncoder(
            vocab_size=vocab_size,
            embed_size=cfg.word_embed_size,
            mie_hidden=cfg.mie_hidden_size,
            price_feat_size=cfg.price_feat_size,
            dropout=cfg.dropout,
            pretrained_embeddings=pretrained_embeddings,
            use_text=use_text,
            use_price=use_price,
        )
        x_size = cfg.mie_hidden_size + cfg.price_feat_size
        self.vmd = VariationalMovementDecoder(
            x_size=x_size,
            hidden_size=cfg.vmd_hidden_size,
            latent_size=cfg.latent_size,
            dropout=cfg.dropout,
            stochastic=stochastic,
        )
        self.ata = AttentiveTemporalAuxiliary(
            g_size=cfg.vmd_hidden_size, dropout=cfg.dropout, use_attention=use_attention
        )

    def forward(self, batch):
        """
        batch keys (see data_utils.collate_fn):
          tokens [B,T,K,L], lengths [B,T,K], symbol_pos [B,T,K], msg_mask [B,T,K]
          price_feats [B,T,3], labels [B,T] (long, 0/1), label_mask [B,T]
        """
        x = self.mie(
            batch["tokens"], batch["lengths"], batch["symbol_pos"],
            batch["msg_mask"], batch["price_feats"],
        )
        y_onehot = F.one_hot(batch["labels"].clamp(min=0), num_classes=2).float()
        g_all, y_aux_logits, kl_all = self.vmd(x, y_onehot)
        y_main_logits, attn_weights = self.ata(g_all, y_aux_logits)
        return {
            "y_main_logits": y_main_logits,
            "y_aux_logits": y_aux_logits,
            "kl": kl_all,
            "attn_weights": attn_weights,
        }
