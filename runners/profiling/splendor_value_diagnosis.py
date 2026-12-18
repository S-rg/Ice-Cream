"""Why does the AlphaZero value head barely learn 4-player Splendor? (run 1's value loss sat at ~0.287, against
0.333 for always predicting a draw.)

1. Data: a frozen network (run 1's final one) plays self-play with the training settings (32 Gumbel simulations,
   the first 15 moves sampled, hidden cards redrawn for the search). Every position keeps its observation, the
   final results, the final points, the network's value and the search's root value, all relative to the mover.
2. Tests on that fixed data, scored on held-out games by the training metric (MSE of the 4-seat value vector):
     net      the frozen network's own value             (what run 1 reached)
     search   the root value of its 32-simulation search  (what the targets could be)
     mlp      a fresh 3x512 MLP, raw input, trained to convergence      -> was run 1 under-trained?
     finetune run 1's network trained further on this data
     big      4x1024 MLP, raw input                                     -> too small?
     feats    3x512 MLP, raw input plus affordability features          -> input encoding?
     points   feats, plus a head for the final points                   -> sparse target?
     blend    feats, trained on (z + search value) / 2, scored on z     -> noisy target?
   Each is also scored by game phase, and by how often its top seat is the winner.

Run on Kaggle:  python runners/profiling/splendor_value_diagnosis.py --export CKPT weights.bin
                tabletop-rl kaggle script runners/profiling/splendor_value_diagnosis.py --data weights.bin \
                    --name splendor-value-diag --hours 1.5
--export keeps only the network from a checkpoint; on Kaggle the script reads it from $TABLETOP_RL_DATA.
Locally:        python runners/profiling/splendor_value_diagnosis.py --ckpt CKPT --smoke
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PLAYERS = 4
OBS = 460
# Observation layout (4 players): bank 6 | players 4 x 14 | reserved 4 x 3 x 15 | board 12 x 15 | decks 3 |
# nobles 5 x 6 | phase 3 | final round, turn.  A card: present, tier x3, bonus x5, points/5, cost/7 x5.
P0, RES0, BOARD0, NOB0 = 6, 62, 242, 425


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- network

def load_policy(args):
    if args.ckpt:
        return torch.load(args.ckpt, map_location="cpu", weights_only=False)["policies"][0]
    path = os.path.join(os.environ.get("TABLETOP_RL_DATA", "."), "weights.bin")
    return torch.load(path, map_location="cpu", weights_only=False)


def build(entry):
    from tabletop_rl.algos import base
    model = base.build_model(dict(entry["model_cfg"]), base.ModelSpec.from_dict(entry["model_spec"]))
    model.load_state_dict({k: v.float() for k, v in entry["state_dict"].items()})
    return model.eval()


def export(ckpt: str, out: str) -> None:
    entry = torch.load(ckpt, map_location="cpu", weights_only=False)["policies"][0]
    torch.save({k: entry[k] for k in ("model_cfg", "model_spec", "state_dict")}, out)
    print(f"wrote {out} ({os.path.getsize(out) / 1e6:.1f} MB)")


# ----------------------------------------------------------------------------- data

def generate(entry, games: int, positions: int, device: torch.device, seed: int):
    from tabletop_games.splendor import Splendor
    from tabletop_rl.algos.tensor_selfplay import _Shard, selection_config
    from tabletop_rl.core.tensor_game import where
    from tabletop_rl.nn import inference

    tg = Splendor(PLAYERS).tensor_game()
    model = build(entry).to(device)
    half = device.type == "cuda"
    net = inference.inference_copy(model, device, half=half)
    shard = _Shard(tg, net, half, games, 32, selection_config("gumbel", 1.25), (0.3, 0.25), device, seed,
                   False, 0, fast=True)
    cols = {k: [] for k in ("obs", "z", "pts", "net", "root", "move", "game", "trunc", "len")}
    traj = [[] for _ in range(games)]
    next_id, gid = games, list(range(games))
    kept, t0 = 0, time.time()
    g = tg
    while kept < positions:
        root = g.determinize(shard.state, generator=shard.gen)
        out = shard.search.run(root, generator=shard.gen)
        st = shard.state
        obs, mask, player = g.observation(st), g.legal_mask(st), g.current_player(st)
        with torch.no_grad():
            v = shard._net(obs, mask)[1]  # [B, P] relative to the mover
        sampled = torch.multinomial(out.visit_counts.masked_fill(~mask, 0.0), 1, generator=shard.gen).squeeze(-1)
        action = torch.where(shard.moves < 15, sampled, out.action)
        new, _, done = g.step(st, action)
        if bool(done.any()):
            shard.fresh = shard._init()
        shard.state = where(done, shard.fresh, new)
        mv = shard.moves.cpu().numpy()
        shard.moves = torch.where(done, torch.zeros_like(shard.moves), shard.moves + 1)
        o = obs.half().cpu().numpy()
        vv = v.float().cpu().numpy()
        p, d = player.cpu().numpy(), done.cpu().numpy()
        rv = out.values.float().cpu().numpy()  # [B, P] in seat order: turn it to the mover's view
        rv = np.take_along_axis(rv, (p[:, None] + np.arange(PLAYERS)[None, :]) % PLAYERS, 1)
        if d.any():
            rets, pts, tr = g.returns(new).cpu().numpy(), new["points"].cpu().numpy(), new["truncated"].cpu().numpy()
        for i in range(games):
            traj[i].append((o[i], vv[i], rv[i], int(p[i]), int(mv[i])))
            if d[i]:
                n = len(traj[i])
                for ob, nv, ro, who, m in traj[i]:
                    k = who % PLAYERS
                    cols["obs"].append(ob)
                    cols["z"].append(np.roll(rets[i], -k))
                    cols["pts"].append(np.roll(pts[i], -k))
                    cols["net"].append(nv)
                    cols["root"].append(ro)
                    cols["move"].append(m)
                    cols["game"].append(gid[i])
                    cols["trunc"].append(bool(tr[i]))
                    cols["len"].append(n)
                kept += n
                traj[i] = []
                gid[i], next_id = next_id, next_id + 1
    log(f"generated {kept:,} positions from {len(set(cols['game'])):,} games in {time.time() - t0:.0f}s")
    data = {k: np.asarray(v) for k, v in cols.items()}
    data["obs"] = data["obs"].astype(np.float16)
    for k in ("z", "pts", "net", "root"):
        data[k] = data[k].astype(np.float32)
    return data


# ----------------------------------------------------------------------------- features

def features(obs: torch.Tensor) -> torch.Tensor:
    """What a player needs, from the observation alone: for each player and each card it could buy (the 12 on the
    board and its own 3 reserved), the gems still missing after its bonuses and tokens, net of gold; the gems
    missing after bonuses alone; whether it can buy it now. And each player's gap to each noble. [B, 200]."""
    b = obs.shape[0]
    pl = obs[:, P0:RES0].view(b, PLAYERS, 14)
    tok, gold, bon = pl[..., 0:5], pl[..., 5], pl[..., 6:11]  # /7
    board = obs[:, BOARD0:BOARD0 + 180].view(b, 1, 12, 15).expand(b, PLAYERS, 12, 15)
    res = obs[:, RES0:BOARD0].view(b, PLAYERS, 3, 15)
    cards = torch.cat([board, res], 2)  # [B, P, 15, 15]
    known = (cards[..., 4:9].sum(-1) > 0).float()
    cost = cards[..., 10:15]
    short_tok = (cost - bon[:, :, None] - tok[:, :, None]).clamp(min=0).sum(-1)
    eff = (short_tok - gold[:, :, None]).clamp(min=0)
    short_bon = (cost - bon[:, :, None]).clamp(min=0).sum(-1)
    can = (eff <= 1e-4).float()
    per_card = torch.stack([eff * known, short_bon * known, can * known], -1).flatten(1)  # [B, 180]
    nob = obs[:, NOB0:NOB0 + 30].view(b, 5, 6)
    need = nob[..., 1:] * 4.0  # gems
    have = bon * 7.0
    gap = (need[:, None] - have[:, :, None]).clamp(min=0).sum(-1) / 12.0 * nob[:, None, :, 0]  # [B, P, 5]
    return torch.cat([per_card, gap.flatten(1)], 1)


class ValueMLP(nn.Module):
    def __init__(self, hidden, feats=False, points_head=False):
        super().__init__()
        self.feats = feats
        layers, d = [], OBS + (200 if feats else 0)
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.torso = nn.Sequential(*layers)
        self.value = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, PLAYERS))
        self.points = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, PLAYERS)) if points_head else None

    def forward(self, x):
        if self.feats:
            x = torch.cat([x, features(x)], 1)
        h = self.torso(x)
        return self.value(h), (self.points(h) if self.points is not None else None)


class FromCkpt(nn.Module):
    def __init__(self, entry):
        super().__init__()
        self.m = build(entry).train()

    def forward(self, x):
        return self.m(x, None, torch.ones(len(x), 72, dtype=torch.bool, device=x.device)).values, None


# ----------------------------------------------------------------------------- tests

def scores(pred: np.ndarray, data, idx) -> dict:
    z = data["z"][idx]
    err = ((pred - z) ** 2).mean(1)
    move, n = data["move"][idx], data["len"][idx]
    frac = move / np.maximum(n, 1)
    out = {"mse": float(err.mean())}
    for lo, hi in ((0, .25), (.25, .5), (.5, .75), (.75, 1.01)):
        sel = (frac >= lo) & (frac < hi)
        out[f"mse_{int(lo * 100)}-{int(min(hi, 1) * 100)}%"] = float(err[sel].mean())
    decided = z.max(1) > 0.5
    out["top_is_winner"] = float((pred[decided].argmax(1) == z[decided].argmax(1)).mean())
    return out


def predict(model, x: torch.Tensor, device) -> np.ndarray:
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(x), 65536):
            outs.append(model(x[i:i + 65536].to(device).float())[0].float().cpu())
    return torch.cat(outs).numpy()


def fit(name, model, data, tr, va, device, epochs, lr=1e-3, target="z", points_w=0.0, batch=4096):
    model = model.to(device)
    batch = min(batch, max(1, len(tr) // 4))
    x = torch.from_numpy(data["obs"])
    z = torch.from_numpy(data["z"])
    tgt = z if target == "z" else (z + torch.from_numpy(data["root"])) / 2
    pts = torch.from_numpy(data["pts"]) / 15.0
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    steps = epochs * (len(tr) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    tri = torch.from_numpy(tr)
    curve, t0, step = [], time.time(), 0
    for ep in range(epochs):
        model.train()
        perm = tri[torch.randperm(len(tri))]
        run = 0.0
        for j in range(len(tr) // batch):
            b = perm[j * batch:(j + 1) * batch]
            xb = x[b].to(device, non_blocking=True).float()
            v, p = model(xb)
            loss = F.mse_loss(v, tgt[b].to(device))
            if p is not None and points_w:
                loss = loss + points_w * F.mse_loss(p, pts[b].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run += loss.item()
            step += 1
        s = scores(predict(model, x[va], device), data, va)
        curve.append(round(s["mse"], 4))
        log(f"  {name} epoch {ep + 1}/{epochs}: train {run / max(1, len(tr) // batch):.4f}  val {s['mse']:.4f}"
            f"  ({time.time() - t0:.0f}s)")
    trs = scores(predict(model, x[tr[:200_000]], device), data, tr[:200_000])
    s["train_mse"] = trs["mse"]
    s["curve"] = curve
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", nargs=2, metavar=("CKPT", "OUT"))
    ap.add_argument("--ckpt")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--games", type=int, default=8192)
    ap.add_argument("--positions", type=int, default=3_000_000)
    ap.add_argument("--epochs", type=int, default=6)
    a = ap.parse_args()
    if a.export:
        return export(*a.export)
    if a.smoke:
        a.games, a.positions, a.epochs = 64, 3_000, 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("device", device, torch.cuda.device_count() if device.type == "cuda" else "")
    entry = load_policy(a)
    data = generate(entry, a.games, a.positions, device, seed=12345)

    games = np.unique(data["game"])
    rng = np.random.default_rng(0)
    val_games = set(rng.choice(games, max(1, len(games) // 10), replace=False).tolist())
    is_val = np.array([g in val_games for g in data["game"]])
    va, tr = np.flatnonzero(is_val), np.flatnonzero(~is_val)
    z = data["z"]
    summary = {
        "positions": int(len(z)), "games": int(len(games)), "val_positions": int(len(va)),
        "mean_game_len": float(np.mean([data["len"][data["game"] == g][0] for g in games[:2000]])),
        "truncated_share": float(data["trunc"].mean()),
        "draw_baseline": float((z[va] ** 2).mean()),
        "tied_share": float((z.max(1) < 0.99).mean()),
    }
    log(json.dumps(summary))
    res = {"summary": summary}
    res["net"] = scores(data["net"][va], data, va)
    res["search"] = scores(data["root"][va], data, va)
    # Only the seat-mean is known without a model: predicting each seat's mean result by mover position.
    res["seat_mean"] = scores(np.broadcast_to(z[tr].mean(0), z[va].shape).copy(), data, va)
    for k in ("net", "search", "seat_mean"):
        log(k, json.dumps(res[k]))

    tests = [
        ("mlp", lambda: ValueMLP([512, 512, 512]), {}),
        ("finetune", lambda: FromCkpt(entry), {"lr": 3e-4}),
        ("big", lambda: ValueMLP([1024] * 4), {}),
        ("feats", lambda: ValueMLP([512, 512, 512], feats=True), {}),
        ("points", lambda: ValueMLP([512, 512, 512], feats=True, points_head=True), {"points_w": 1.0}),
        ("blend", lambda: ValueMLP([512, 512, 512], feats=True), {"target": "blend"}),
    ]
    for name, make, kw in tests:
        torch.manual_seed(0)
        res[name] = fit(name, make(), data, tr, va, device, a.epochs, **kw)
        log(name, json.dumps(res[name]))
        json.dump(res, open("value_diagnosis.json", "w"), indent=1)

    log("\n" + "\n".join(f"{k:10s} " + "  ".join(f"{m}={v:.4f}" for m, v in r.items() if isinstance(v, float))
                         for k, r in res.items() if k != "summary"))


if __name__ == "__main__":
    main()
