"""Token observation view for slot-transformer and DeepSets neural models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np
import torch

from icecream import EMPTY, InfoSet, NONE_CARD, NUM_RANKS, UNKNOWN
from icecream_rl.obs.registry import register_obs_view


@dataclass
class TokensBatch:
    """Structured tensor batch for slot-transformer and set reasoning."""

    slot_rank: torch.Tensor  # int64 [B, P, S]
    owner_idx: torch.Tensor  # int64 [B, P, S]
    slot_idx: torch.Tensor  # int64 [B, P, S]
    slot_flags: torch.Tensor  # float32 [B, P, S, F]
    phase: torch.Tensor  # int64 [B]
    drawn: torch.Tensor  # int64 [B]
    discard_top: torch.Tensor  # int64 [B]
    glob: torch.Tensor  # float32 [B, G]
    pad_mask: torch.Tensor  # bool [B, 1 + P*S]
    privileged: Optional[torch.Tensor] = None  # float32 [B, priv_dim]

    def to(self, device: torch.device | str) -> TokensBatch:
        return TokensBatch(
            slot_rank=self.slot_rank.to(device),
            owner_idx=self.owner_idx.to(device),
            slot_idx=self.slot_idx.to(device),
            slot_flags=self.slot_flags.to(device),
            phase=self.phase.to(device),
            drawn=self.drawn.to(device),
            discard_top=self.discard_top.to(device),
            glob=self.glob.to(device),
            pad_mask=self.pad_mask.to(device),
            privileged=self.privileged.to(device)
            if self.privileged is not None
            else None,
        )

    def index_select(self, idx: torch.Tensor) -> TokensBatch:
        """The rows ``idx`` (a 1-D index tensor) of every field, as a new batch."""
        idx = idx.to(self.phase.device)
        return TokensBatch(
            slot_rank=self.slot_rank[idx],
            owner_idx=self.owner_idx[idx],
            slot_idx=self.slot_idx[idx],
            slot_flags=self.slot_flags[idx],
            phase=self.phase[idx],
            drawn=self.drawn[idx],
            discard_top=self.discard_top[idx],
            glob=self.glob[idx],
            pad_mask=self.pad_mask[idx],
            privileged=self.privileged[idx] if self.privileged is not None else None,
        )


def _encode_single_tokens(info: InfoSet, device: str = "cpu") -> TokensBatch:
    p = info.num_players
    s = info.max_slots

    # slot_rank [P, S]: 0..12 rank, 13 UNKNOWN, 14 EMPTY
    rank_arr = np.zeros((p, s), dtype=np.int64)
    for r_p in range(p):
        for slot in range(s):
            c = info.known[r_p, slot]
            if c == UNKNOWN:
                rank_arr[r_p, slot] = 13
            elif c == EMPTY:
                rank_arr[r_p, slot] = 14
            elif 0 <= c < NUM_RANKS:
                rank_arr[r_p, slot] = c
            else:
                rank_arr[r_p, slot] = 13

    # owner_idx [P, S] and slot_idx [P, S]
    owner_arr = np.tile(np.arange(p, dtype=np.int64)[:, None], (1, s))
    slot_arr = np.tile(np.arange(s, dtype=np.int64)[None, :], (p, 1))

    # slot_flags [P, S, 4]:
    # 0: seen_by_any_opponent
    # 1: seen_by_me
    # 2: pending_q
    # 3: is_empty
    flags_arr = np.zeros((p, s, 4), dtype=np.float32)
    for r_p in range(p):
        for slot in range(s):
            # Seen by any opponent
            seen_opp = any(info.peeked_by[r_p, slot, o] for o in range(1, p))
            flags_arr[r_p, slot, 0] = 1.0 if seen_opp else 0.0
            flags_arr[r_p, slot, 1] = 1.0 if info.peeked_by[r_p, slot, 0] else 0.0
            if info.pending is not None:
                own_s, rel_opp, opp_s = info.pending
                if (r_p == 0 and slot == own_s) or (
                    r_p == rel_opp + 1 and slot == opp_s
                ):
                    flags_arr[r_p, slot, 2] = 1.0
            if info.known[r_p, slot] == EMPTY:
                flags_arr[r_p, slot, 3] = 1.0

    # Global token features
    # Phase, drawn, discard_top
    drawn_idx = info.drawn if 0 <= info.drawn < NUM_RANKS else 13
    discard_idx = info.discard_top if 0 <= info.discard_top < NUM_RANKS else 13

    # Global vector [18]
    # unseen counts (13) + pile (1) + turn (1) + stop (1) + exp_me (1) + exp_opp (1)
    glob_vec = np.zeros(18, dtype=np.float32)
    glob_vec[0:13] = info.unseen_counts().astype(np.float32) / 4.0
    glob_vec[13] = float(info.draw_pile_size) / 52.0
    glob_vec[14] = float(info.turn) / 100.0
    glob_vec[15] = 1.0 if info.stop_caller is not None else 0.0
    glob_vec[16] = info.expected_score(0) / 20.0
    glob_vec[17] = (
        min(info.expected_score(o) for o in range(1, p)) / 20.0 if p > 1 else 0.0
    )

    pad_mask = np.zeros(1 + p * s, dtype=bool)

    return TokensBatch(
        slot_rank=torch.from_numpy(rank_arr).unsqueeze(0),
        owner_idx=torch.from_numpy(owner_arr).unsqueeze(0),
        slot_idx=torch.from_numpy(slot_arr).unsqueeze(0),
        slot_flags=torch.from_numpy(flags_arr).unsqueeze(0),
        phase=torch.tensor([info.phase], dtype=torch.int64),
        drawn=torch.tensor([drawn_idx], dtype=torch.int64),
        discard_top=torch.tensor([discard_idx], dtype=torch.int64),
        glob=torch.from_numpy(glob_vec).unsqueeze(0),
        pad_mask=torch.from_numpy(pad_mask).unsqueeze(0),
    )


@register_obs_view("tokens")
def view_tokens(data: InfoSet | list[InfoSet]) -> TokensBatch:
    """Encode InfoSets into batched token tensors."""
    if isinstance(data, list):
        batches = [_encode_single_tokens(info) for info in data]
        return TokensBatch(
            slot_rank=torch.cat([b.slot_rank for b in batches], dim=0),
            owner_idx=torch.cat([b.owner_idx for b in batches], dim=0),
            slot_idx=torch.cat([b.slot_idx for b in batches], dim=0),
            slot_flags=torch.cat([b.slot_flags for b in batches], dim=0),
            phase=torch.cat([b.phase for b in batches], dim=0),
            drawn=torch.cat([b.drawn for b in batches], dim=0),
            discard_top=torch.cat([b.discard_top for b in batches], dim=0),
            glob=torch.cat([b.glob for b in batches], dim=0),
            pad_mask=torch.cat([b.pad_mask for b in batches], dim=0),
        )
    return _encode_single_tokens(data)
