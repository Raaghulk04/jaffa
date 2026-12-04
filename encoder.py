"""Ball-by-ball self-attention encoder and cross-attention chase decoder."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import (
    NUM_CHASE_STATE_FEATURES,
    NUM_CONTINUOUS_FEATURES,
    NUM_EXTRA_CLASSES,
    NUM_NEXT_CONTINUOUS_FEATURES,
    NUM_OUTCOME_CLASSES,
    NUM_WICKET_KINDS,
)


@dataclass
class ModelConfig:
    """Hyperparameters for the regularized 1st-innings encoder and 2nd-innings decoder."""

    num_players: int
    num_teams: int
    num_venues: int
    d_model: int = 64
    num_heads: int = 4
    num_encoder_layers: int = 2
    num_decoder_layers: int = 2
    d_ff: int = 128
    dropout: float = 0.25
    max_seq_len: int = 256
    d_player: int = 16
    d_team: int = 8
    d_venue: int = 8
    d_meta: int = 4

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        return cls(**data)


class DeliveryEmbedding(nn.Module):
    """Project categorical IDs, continuous match state, and position into d_model."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.player_emb = nn.Embedding(cfg.num_players, cfg.d_player, padding_idx=0)
        self.team_emb = nn.Embedding(cfg.num_teams, cfg.d_team, padding_idx=0)
        self.venue_emb = nn.Embedding(cfg.num_venues, cfg.d_venue, padding_idx=0)
        self.innings_emb = nn.Embedding(4, cfg.d_meta)
        self.extra_emb = nn.Embedding(NUM_EXTRA_CLASSES, cfg.d_meta)
        self.wicket_emb = nn.Embedding(NUM_WICKET_KINDS, cfg.d_meta)

        self.cont_proj = nn.Sequential(
            nn.Linear(NUM_CONTINUOUS_FEATURES, cfg.d_player),
            nn.GELU(),
        )

        concat_dim = (
            3 * cfg.d_player  # batter, non_striker, bowler
            + 2 * cfg.d_team  # batting_team, bowling_team
            + cfg.d_venue
            + 3 * cfg.d_meta  # innings, extra_type, wicket_kind
            + cfg.d_player    # continuous state + rolling player form projection
        )
        self.fusion = nn.Sequential(
            nn.Linear(concat_dim, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        seq_len = batch["batter_ids"].shape[1]
        if seq_len > self.pos_emb.num_embeddings:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len {self.pos_emb.num_embeddings}"
            )

        features = torch.cat(
            [
                self.player_emb(batch["batter_ids"]),
                self.player_emb(batch["non_striker_ids"]),
                self.player_emb(batch["bowler_ids"]),
                self.team_emb(batch["batting_team_ids"]),
                self.team_emb(batch["bowling_team_ids"]),
                self.venue_emb(batch["venue_ids"]),
                self.innings_emb(batch["innings_ids"]),
                self.extra_emb(batch["extra_type_ids"]),
                self.wicket_emb(batch["wicket_kind_ids"]),
                self.cont_proj(batch["cont_features"]),
            ],
            dim=-1,
        )

        positions = torch.arange(seq_len, device=features.device).unsqueeze(0)
        return self.dropout(self.fusion(features) + self.pos_emb(positions))


class SelfAttentionBlock(nn.Module):
    """Pre-LN Transformer self-attention block."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        return_attentions: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        normed = self.norm1(x)
        attn_out, attn_weights = self.attn(
            normed,
            normed,
            normed,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=return_attentions,
            average_attn_weights=False,
        )
        x = x + self.drop1(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x, attn_weights


class CrossAttentionDecoderBlock(nn.Module):
    """Pre-LN Transformer decoder block with causal self-attention and encoder cross-attention."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop2 = nn.Dropout(dropout)

        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        causal_mask: torch.Tensor,
        tgt_key_padding_mask: torch.Tensor | None = None,
        memory_key_padding_mask: torch.Tensor | None = None,
        return_attentions: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        q1 = self.norm1(x)
        self_out, self_w = self.self_attn(
            q1,
            q1,
            q1,
            attn_mask=causal_mask,
            key_padding_mask=tgt_key_padding_mask,
            need_weights=return_attentions,
            average_attn_weights=False,
        )
        x = x + self.drop1(self_out)

        q2 = self.norm2(x)
        cross_out, cross_w = self.cross_attn(
            q2,
            memory,
            memory,
            key_padding_mask=memory_key_padding_mask,
            need_weights=return_attentions,
            average_attn_weights=False,
        )
        x = x + self.drop2(cross_out)

        x = x + self.ffn(self.norm3(x))
        return x, self_w, cross_w


class BallByBallSelfAttentionEncoder(nn.Module):
    """Causal or bidirectional self-attention encoder over a delivery sequence."""

    def __init__(
        self,
        cfg: ModelConfig,
        embedding: DeliveryEmbedding | None = None,
        causal: bool = True,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.causal = causal
        self.embedding = embedding if embedding is not None else DeliveryEmbedding(cfg)
        self.layers = nn.ModuleList(
            [
                SelfAttentionBlock(
                    d_model=cfg.d_model,
                    num_heads=cfg.num_heads,
                    d_ff=cfg.d_ff,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.num_encoder_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(cfg.d_model)

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        return_attentions: bool = False,
    ) -> dict[str, Any]:
        x = self.embedding(batch)
        attention_mask = batch["attention_mask"]
        seq_len = x.shape[1]

        causal_mask: torch.Tensor | None = None
        if self.causal:
            causal_mask = torch.triu(
                torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device),
                diagonal=1,
            )

        key_padding_mask = ~attention_mask
        attentions: list[torch.Tensor] = []

        for layer in self.layers:
            x, attn_w = layer(
                x,
                attn_mask=causal_mask,
                key_padding_mask=key_padding_mask,
                return_attentions=return_attentions,
            )
            if return_attentions and attn_w is not None:
                attentions.append(attn_w)

        sequence_output = self.final_norm(x)
        mask_float = attention_mask.unsqueeze(-1).to(sequence_output.dtype)
        denom = mask_float.sum(dim=1).clamp(min=1.0)
        pooled_embedding = (sequence_output * mask_float).sum(dim=1) / denom

        result: dict[str, Any] = {
            "sequence_output": sequence_output,
            "pooled_embedding": pooled_embedding,
        }
        if return_attentions:
            result["attentions"] = attentions
        return result


class ChaseCrossAttentionDecoder(nn.Module):
    """Causal self-attention + cross-attention decoder over the 2nd-innings chase."""

    def __init__(
        self,
        cfg: ModelConfig,
        embedding: DeliveryEmbedding | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.embedding = embedding if embedding is not None else DeliveryEmbedding(cfg)
        self.layers = nn.ModuleList(
            [
                CrossAttentionDecoderBlock(
                    d_model=cfg.d_model,
                    num_heads=cfg.num_heads,
                    d_ff=cfg.d_ff,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.num_decoder_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(cfg.d_model)

    def forward(
        self,
        dec_batch: dict[str, torch.Tensor],
        memory: torch.Tensor,
        enc_attention_mask: torch.Tensor,
        return_attentions: bool = False,
    ) -> dict[str, Any]:
        x = self.embedding(dec_batch)
        dec_attention_mask = dec_batch["attention_mask"]
        seq_len = x.shape[1]

        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device),
            diagonal=1,
        )
        tgt_key_padding_mask = ~dec_attention_mask
        memory_key_padding_mask = ~enc_attention_mask

        self_attentions: list[torch.Tensor] = []
        cross_attentions: list[torch.Tensor] = []

        for layer in self.layers:
            x, self_w, cross_w = layer(
                x,
                memory=memory,
                causal_mask=causal_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
                return_attentions=return_attentions,
            )
            if return_attentions:
                if self_w is not None:
                    self_attentions.append(self_w)
                if cross_w is not None:
                    cross_attentions.append(cross_w)

        result: dict[str, Any] = {"sequence_output": self.final_norm(x)}
        if return_attentions:
            result["self_attentions"] = self_attentions
            result["cross_attentions"] = cross_attentions
        return result


class InningsEncoderDecoder(nn.Module):
    """Full-match encoder-decoder with 1st-innings projection, next-ball outcomes, and win prob."""

    def __init__(
        self,
        cfg: ModelConfig,
        win_loss_weight: float = 2.0,
        enc_loss_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.win_loss_weight = win_loss_weight
        self.enc_loss_weight = enc_loss_weight
        self.shared_embedding = DeliveryEmbedding(cfg)

        # Causal encoder allows leak-free live 1st-innings projection & win prob at every ball.
        self.encoder = BallByBallSelfAttentionEncoder(
            cfg, embedding=self.shared_embedding, causal=True
        )
        self.decoder = ChaseCrossAttentionDecoder(
            cfg, embedding=self.shared_embedding
        )

        # 1st-innings heads
        # total_head: [enc_seq, cum_score, balls_rem, wkts_in_hand, cur_rr, venue_par, post_impact]
        enc_total_in = cfg.d_model + 6
        self.enc_total_head = nn.Sequential(
            nn.Linear(enc_total_in, cfg.d_model // 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model // 2, 1),
        )
        # win_head: [enc_seq, cum_score, proj_total, venue_par, proj_minus_par, balls_rem, wkts, cur_rr, post_impact, toss]
        enc_win_in = cfg.d_model + 9
        self.enc_win_head = nn.Sequential(
            nn.Linear(enc_win_in, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, cfg.d_model // 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model // 2, 1),
        )

        # Pre-delivery query encoder shared across 1st and 2nd innings next-ball heads
        next_query_in_dim = 3 * cfg.d_player + NUM_NEXT_CONTINUOUS_FEATURES
        self.next_query_proj = nn.Sequential(
            nn.Linear(next_query_in_dim, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.enc_outcome_head = nn.Sequential(
            nn.Linear(2 * cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, NUM_OUTCOME_CLASSES),
        )
        self.outcome_head = nn.Sequential(
            nn.Linear(2 * cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, NUM_OUTCOME_CLASSES),
        )
        self.win_head = nn.Sequential(
            nn.Linear(cfg.d_model + NUM_CHASE_STATE_FEATURES, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, cfg.d_model // 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model // 2, 1),
        )

    def _encode_next_query(self, next_query: dict[str, torch.Tensor]) -> torch.Tensor:
        p_emb = self.shared_embedding.player_emb
        nq_raw = torch.cat(
            [
                p_emb(next_query["batter_ids"]),
                p_emb(next_query["non_striker_ids"]),
                p_emb(next_query["bowler_ids"]),
                next_query["cont_features"],
            ],
            dim=-1,
        )
        return self.next_query_proj(nq_raw)

    def forward(
        self,
        batch: dict[str, Any],
        return_attentions: bool = False,
    ) -> dict[str, Any]:
        enc_batch = batch["enc"]
        dec_batch = batch["dec"]

        enc_out = self.encoder(enc_batch, return_attentions=return_attentions)
        enc_seq = enc_out["sequence_output"]

        # 1st-innings live projected final total & par-aware win probability
        enc_cont = enc_batch["cont_features"]
        enc_cum_score = enc_cont[:, :, 7:8]
        enc_toss_bat = enc_cont[:, :, 13:14]
        enc_post_impact = enc_cont[:, :, 14:15]
        enc_par_norm = enc_cont[:, :, 19:20]
        enc_state_tail = enc_batch["chase_state"][:, :, 1:4]  # balls_rem, wkts_in_hand, cur_rr

        enc_total_in = torch.cat(
            [enc_seq, enc_cum_score, enc_state_tail, enc_par_norm, enc_post_impact], dim=-1
        )
        raw_rem_runs = F.softplus(self.enc_total_head(enc_total_in))
        enc_active = (
            (enc_state_tail[:, :, 0:1] > 0.0) & (enc_state_tail[:, :, 1:2] > 0.0)
        )
        enc_rem_runs = torch.where(enc_active, raw_rem_runs, torch.zeros_like(raw_rem_runs))
        enc_proj_total_col = enc_cum_score + enc_rem_runs
        enc_proj_total = enc_proj_total_col.squeeze(-1)

        proj_minus_par = enc_proj_total_col - enc_par_norm
        enc_win_in = torch.cat(
            [
                enc_seq,
                enc_cum_score,
                enc_proj_total_col,
                enc_par_norm,
                proj_minus_par,
                enc_state_tail,
                enc_post_impact,
                enc_toss_bat,
            ],
            dim=-1,
        )
        enc_win_prob = torch.sigmoid(self.enc_win_head(enc_win_in)).squeeze(-1)

        enc_outcome_logits = None
        if "enc_next_query" in batch:
            enc_next_ctx = self._encode_next_query(batch["enc_next_query"])
            enc_outcome_logits = self.enc_outcome_head(
                torch.cat([enc_seq, enc_next_ctx], dim=-1)
            )

        # 2nd-innings cross-attention decoder
        dec_out = self.decoder(
            dec_batch,
            memory=enc_seq,
            enc_attention_mask=enc_batch["attention_mask"],
            return_attentions=return_attentions,
        )

        dec_seq = dec_out["sequence_output"]
        next_ctx = self._encode_next_query(batch["next_query"])
        outcome_logits = self.outcome_head(torch.cat([dec_seq, next_ctx], dim=-1))

        chase_state = dec_batch["chase_state"]
        raw_win_prob = torch.sigmoid(
            self.win_head(torch.cat([dec_seq, chase_state], dim=-1))
        ).squeeze(-1)
        target_reached = chase_state[:, :, 6] > 0.5
        chase_failed = chase_state[:, :, 7] > 0.5
        win_prob = torch.where(
            target_reached,
            torch.ones_like(raw_win_prob),
            torch.where(chase_failed, torch.zeros_like(raw_win_prob), raw_win_prob),
        )

        out: dict[str, Any] = {
            "outcome_logits": outcome_logits,
            "win_prob": win_prob,
            "enc_proj_total": enc_proj_total,
            "enc_win_prob": enc_win_prob,
            "enc_outcome_logits": enc_outcome_logits,
            "encoder_memory": enc_seq,
            "first_innings_embedding": enc_out["pooled_embedding"],
            "decoder_sequence_output": dec_seq,
        }
        if return_attentions:
            out["encoder_attentions"] = enc_out["attentions"]
            out["decoder_self_attentions"] = dec_out["self_attentions"]
            out["decoder_cross_attentions"] = dec_out["cross_attentions"]
        return out

    def compute_loss(
        self,
        outputs: dict[str, Any],
        batch: dict[str, Any],
    ) -> dict[str, torch.Tensor]:
        """Compute multi-task loss across 2nd-innings next-ball/win and 1st-innings total/win."""
        outcome_loss = F.cross_entropy(
            outputs["outcome_logits"].view(-1, NUM_OUTCOME_CLASSES),
            batch["target_outcome"].view(-1),
            ignore_index=-100,
        )

        target_win = batch["target_win"].view(-1)
        valid_win = target_win >= 0
        if valid_win.any():
            win_mse = F.mse_loss(
                outputs["win_prob"].view(-1)[valid_win],
                target_win[valid_win],
            )
        else:
            win_mse = outputs["win_prob"].sum() * 0.0

        enc_mask = batch["enc"]["attention_mask"].view(-1)
        enc_total_target = batch["target_enc_total"].view(-1)
        valid_enc_total = enc_mask & (enc_total_target >= 0)
        if valid_enc_total.any():
            enc_total_mse = F.mse_loss(
                outputs["enc_proj_total"].view(-1)[valid_enc_total],
                enc_total_target[valid_enc_total],
            )
        else:
            enc_total_mse = outputs["enc_proj_total"].sum() * 0.0

        enc_win_target = batch["target_enc_win"].view(-1)
        valid_enc_win = enc_mask & (enc_win_target >= 0)
        if valid_enc_win.any():
            enc_win_mse = F.mse_loss(
                outputs["enc_win_prob"].view(-1)[valid_enc_win],
                enc_win_target[valid_enc_win],
            )
        else:
            enc_win_mse = outputs["enc_win_prob"].sum() * 0.0

        if outputs.get("enc_outcome_logits") is not None and "target_enc_outcome" in batch:
            enc_outcome_loss = F.cross_entropy(
                outputs["enc_outcome_logits"].view(-1, NUM_OUTCOME_CLASSES),
                batch["target_enc_outcome"].view(-1),
                ignore_index=-100,
            )
        else:
            enc_outcome_loss = outputs["enc_proj_total"].sum() * 0.0

        total_loss = (
            outcome_loss
            + self.win_loss_weight * win_mse
            + self.enc_loss_weight * (0.5 * enc_outcome_loss + 4.0 * enc_total_mse + enc_win_mse)
        )
        return {
            "loss": total_loss,
            "outcome_loss": outcome_loss,
            "win_mse": win_mse,
            "enc_outcome_loss": enc_outcome_loss,
            "enc_total_mse": enc_total_mse,
            "enc_win_mse": enc_win_mse,
        }
