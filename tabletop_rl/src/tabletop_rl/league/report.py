"""``league-report``: a self-contained HTML page about a population-league run.

    python -m icecream_rl.experiments.run league-report runs/league_4p

reads the run directory (``state.json``, ``ratings.csv``, ``games.csv``,
``config_used.yaml``, ``replays/``) and writes ``report.html`` next to them.
The page needs no server or internet connection and has:

- **Ratings over time:** every learner's rating (``mu - 3 sigma``) per round,
  with the anchors as reference lines (the heuristic is fixed at 25).
- **Reward over games:** each learner's rolling mean training reward.
- **Win matrix:** for every pair of learners and anchors, how often the row
  member finished ahead of the column member when they shared a table (ties
  count half), over all games or only the recent ones. It shows the
  rock-paper-scissors structure a single rating hides.
- **Against its past selves:** how often each learner beats its own frozen
  snapshots; above 50% means it is still improving.
- **Leaderboard, budgets and replays:** the current table, each learner's
  budget used, and the saved replays with the command that opens them.

The league also rewrites the report every ``report_every`` rounds.
"""

from __future__ import annotations

import csv
import html
import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np
import yaml

from icecream_rl.rollout.rewards import compute_final_reward

MAX_POINTS = 400  # per line; longer series are thinned evenly


def _thin(points: list[list[float]], n: int = MAX_POINTS) -> list[list[float]]:
    if len(points) <= n:
        return points
    idx = np.unique(np.linspace(0, len(points) - 1, n).round().astype(int))
    return [points[i] for i in idx]


def _read_csv(path: str) -> list[dict[str, str]]:
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _float(x: Any) -> Optional[float]:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def build_report_data(run_dir: str, recent_games: int = 2000) -> dict[str, Any]:
    """Everything the page shows, as plain JSON-able data."""
    with open(os.path.join(run_dir, "state.json"), encoding="utf-8") as f:
        state = json.load(f)
    cfg: dict[str, Any] = {}
    cfg_path = os.path.join(run_dir, "config_used.yaml")
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    league = cfg.get("league") or {}
    anchors = list(league.get("anchors", ["heuristic", "random"]))
    fixed = league.get("fixed_anchor", "heuristic")
    budget = int(league.get("budget_per_learner", 1_000_000))
    learners = list(state.get("learners", {}))
    algos = {k: v.get("algo", "") for k, v in state.get("learners", {}).items()}

    # Ratings over time (learners and anchors; snapshots only in the table).
    rating_rows = _read_csv(os.path.join(run_dir, "ratings.csv"))
    curves: dict[str, list[list[float]]] = defaultdict(list)
    last_round: dict[str, dict[str, str]] = {}
    for r in rating_rows:
        m = r["member"]
        if m in learners or m in anchors:
            curves[m].append([int(r["round"]), float(r["rating"])])
        last_round[m] = r
    final_round = max((int(r["round"]) for r in rating_rows), default=0)

    # Games: rewards, the win matrix, and results against past selves.
    game_rows = _read_csv(os.path.join(run_dir, "games.csv"))
    seats = sorted({int(k[4:]) for k in (game_rows[0] if game_rows else {}) if k.startswith("seat")})
    members = learners + [a for a in anchors if a not in learners]
    index = {m: i for i, m in enumerate(members)}
    n = len(members)
    wins = {"all": np.zeros((n, n)), "recent": np.zeros((n, n))}
    meets = {"all": np.zeros((n, n)), "recent": np.zeros((n, n))}
    rewards: dict[str, list[list[float]]] = defaultdict(list)
    past = defaultdict(lambda: [0.0, 0])  # learner -> [wins, games] against its own snapshots
    recent_from = max(0, len(game_rows) - recent_games)
    for g_idx, row in enumerate(game_rows):
        ids = [row[f"seat{s}"] for s in seats]
        scores = np.array([float(row[f"score{s}"]) for s in seats])
        game_no = int(row["game"])
        for s, m in enumerate(ids):
            if m in algos:
                rewards[m].append([game_no, compute_final_reward(scores, seat=s)])
        keys = ("all", "recent") if g_idx >= recent_from else ("all",)
        for a in range(len(ids)):
            for b in range(len(ids)):
                if a == b:
                    continue
                win = 1.0 if scores[a] < scores[b] else 0.5 if scores[a] == scores[b] else 0.0
                ia, ib = index.get(ids[a]), index.get(ids[b])
                if ia is not None and ib is not None:
                    for k in keys:
                        wins[k][ia, ib] += win
                        meets[k][ia, ib] += 1
                if ids[a] in algos and ids[b].split("@r")[0] == ids[a] and "@r" in ids[b]:
                    past[ids[a]][0] += win
                    past[ids[a]][1] += 1

    reward_curves = {}
    for m, pts in rewards.items():
        vals = np.array([p[1] for p in pts])
        window = int(max(25, min(500, len(vals) // 20)))
        csum = np.cumsum(np.insert(vals, 0, 0.0))
        lo = np.maximum(0, np.arange(1, len(vals) + 1) - window)
        mean = (csum[1:] - csum[lo]) / (np.arange(1, len(vals) + 1) - lo)
        start = min(window // 2, len(pts) - 1)  # skip the first, very noisy games
        reward_curves[m] = _thin([[pts[i][0], round(float(mean[i]), 4)] for i in range(start, len(pts))])

    def matrix(k: str) -> list[list[Optional[list[float]]]]:
        return [[None if i == j or meets[k][i, j] == 0 else
                 [round(float(wins[k][i, j] / meets[k][i, j]), 4), int(meets[k][i, j]), float(wins[k][i, j])]
                 for j in range(n)] for i in range(n)]

    board = []
    for m, r in sorted(last_round.items(), key=lambda kv: -float(kv[1]["rating"])):
        if int(r["round"]) != final_round and r["kind"] != "anchor":
            continue  # evicted snapshots
        info = state.get("learners", {}).get(m, {})
        board.append({
            "member": m, "kind": r["kind"], "algo": algos.get(m, ""),
            "rating": float(r["rating"]), "mu": float(r["mu"]), "sigma": float(r["sigma"]),
            "games": int(r["member_games"]),
            "budget": round(info["decisions"] / budget, 4) if "decisions" in info else None,
        })

    replays = []
    folder = os.path.join(run_dir, "replays")
    if os.path.isdir(folder):
        for name in sorted(os.listdir(folder), reverse=True):
            if not name.endswith(".json"):
                continue
            try:
                with open(os.path.join(folder, name), encoding="utf-8") as f:
                    d = json.load(f)
            except (OSError, ValueError):
                continue
            md = d.get("metadata", {})
            replays.append({"file": name, "round": md.get("round"), "game": md.get("game"),
                            "players": d.get("player_names", []), "scores": md.get("scores", []),
                            "winner": md.get("winner_name")})

    return {
        "name": cfg.get("name") or os.path.basename(os.path.abspath(run_dir)),
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "round": state.get("round", 0), "games": state.get("games", 0),
        "rules_hash": state.get("rules_hash", ""), "num_players": len(seats),
        "budget": budget, "learners": learners, "algos": algos, "anchors": anchors, "fixed": fixed,
        "ratings": {m: _thin(curves[m]) for m in members if m in curves},
        "rewards": reward_curves,
        "members": members,
        "matrix": {"all": matrix("all"), "recent": matrix("recent")},
        "recent_games": min(recent_games, len(game_rows)), "total_games": len(game_rows),
        "past": {m: {"winrate": round(w / g, 4), "games": g} for m, (w, g) in past.items() if g},
        "board": board,
        "replays": replays,
        "run_dir": os.path.abspath(run_dir),
    }


def write_report(run_dir: str, out: Optional[str] = None, recent_games: int = 2000) -> str:
    """Write the report page; return its path."""
    data = build_report_data(run_dir, recent_games)
    path = out or os.path.join(run_dir, "report.html")
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    page = (_TEMPLATE.replace("__TITLE__", html.escape(f"{data['name']} league"))
            .replace("__DATA__", payload))
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(page)
    os.replace(tmp, path)
    return path


_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root {
  color-scheme: light;
  --page: #f9f9f7; --surface: #fcfcfb; --ink: #0b0b0b; --ink-2: #52514e; --muted: #898781;
  --grid: #e1e0d9; --axis: #c3c2b7; --border: rgba(11,11,11,0.10); --mid: #f0efec;
  --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a; --s4: #eda100; --s5: #e87ba4; --s6: #008300; --s7: #6250d6; --s8: #e34948;
  --pos: #2a78d6; --neg: #e34948;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) {
    color-scheme: dark;
    --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink-2: #c3c2b7; --muted: #898781;
    --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10); --mid: #383835;
    --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500; --s5: #d55181; --s6: #008300; --s7: #9085e9; --s8: #e66767;
    --pos: #3987e5; --neg: #e66767;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink-2: #c3c2b7; --muted: #898781;
  --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10); --mid: #383835;
  --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500; --s5: #d55181; --s6: #008300; --s7: #9085e9; --s8: #e66767;
  --pos: #3987e5; --neg: #e66767;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink);
  font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1100px; margin: 0 auto; padding: 24px 16px 48px; }
h1 { font-size: 22px; margin: 0 0 4px; }
h2 { font-size: 16px; margin: 0 0 4px; }
.sub { color: var(--ink-2); margin: 0 0 20px; }
.note { color: var(--ink-2); margin: 0 0 12px; font-size: 13px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin-bottom: 20px; }
.tile, .card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; }
.tile { padding: 12px 14px; }
.tile .k { color: var(--ink-2); font-size: 12px; }
.tile .v { font-size: 22px; font-weight: 600; margin-top: 2px; overflow-wrap: anywhere; }
.card { padding: 16px; margin-bottom: 20px; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 14px; margin: 8px 0; }
.legend button { all: unset; cursor: pointer; display: inline-flex; align-items: center; gap: 6px; color: var(--ink-2); font-size: 13px; }
.legend button[aria-pressed="false"] { opacity: .4; }
.legend button:focus-visible { outline: 2px solid var(--s1); outline-offset: 2px; border-radius: 3px; }
.sw { width: 16px; height: 0; border-top: 2px solid; display: inline-block; }
.chart { position: relative; width: 100%; }
.chart svg { display: block; max-width: 100%; height: auto; }
.tip { position: absolute; pointer-events: none; background: var(--surface); color: var(--ink); border: 1px solid var(--border);
  border-radius: 8px; padding: 8px 10px; font-size: 12px; box-shadow: 0 4px 16px rgba(0,0,0,.12); display: none; z-index: 5;
  min-width: 140px; max-width: 280px; }
.tip .h { color: var(--ink-2); margin-bottom: 4px; }
.tip .r { display: flex; align-items: center; gap: 6px; justify-content: space-between; }
.tip .r span:first-child { display: inline-flex; align-items: center; gap: 6px; }
.tip .dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
.seg { display: inline-flex; border: 1px solid var(--border); border-radius: 8px; overflow: hidden; margin: 4px 0 10px; }
.seg button { all: unset; cursor: pointer; padding: 4px 10px; font-size: 13px; color: var(--ink-2); }
.seg button[aria-pressed="true"] { background: var(--mid); color: var(--ink); }
.seg button:focus-visible { outline: 2px solid var(--s1); outline-offset: -2px; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--grid); white-space: nowrap; }
th { color: var(--ink-2); font-weight: 500; }
td.n, th.n { text-align: right; font-variant-numeric: tabular-nums; }
.matrix { display: grid; gap: 2px; font-size: 12px; min-width: max-content; }
.matrix .lab { color: var(--ink-2); padding: 0 6px; display: flex; align-items: center; white-space: nowrap; }
.matrix .col { justify-content: center; writing-mode: vertical-rl; transform: rotate(180deg); padding: 6px 0; }
.matrix .cell { min-width: 52px; height: 34px; border-radius: 4px; display: flex; align-items: center; justify-content: center;
  font-variant-numeric: tabular-nums; cursor: default; }
.matrix .cell.none { background: transparent; color: var(--muted); }
.bar { height: 8px; border-radius: 4px; background: var(--grid); overflow: hidden; min-width: 80px; }
.bar > div { height: 100%; background: var(--s1); border-radius: 4px; }
code { font: 12px ui-monospace, SFMono-Regular, Menlo, monospace; background: var(--mid); padding: 1px 5px; border-radius: 4px; overflow-wrap: anywhere; }
.empty { color: var(--muted); padding: 8px 0; }
</style>
</head>
<body>
<main>
  <h1 id="title"></h1>
  <p class="sub" id="subtitle"></p>
  <div class="tiles" id="tiles"></div>

  <section class="card">
    <h2>Ratings over time</h2>
    <p class="note">Rating is mu &minus; 3&middot;sigma after each round. The heuristic anchor is fixed at 25, so above the dashed line means stronger than the heuristic.</p>
    <div class="legend" id="rating-legend"></div>
    <div class="chart" id="rating-chart"></div>
  </section>

  <section class="card">
    <h2>Training reward over games</h2>
    <p class="note">Rolling mean of each learner's reward, (mean opponent score &minus; own score) / 10, by game number. Above 0 means it scores lower (better) than its tablemates.</p>
    <div class="legend" id="reward-legend"></div>
    <div class="chart" id="reward-chart"></div>
  </section>

  <section class="card">
    <h2>Win matrix</h2>
    <p class="note">How often the row member finished ahead of the column member when they shared a table (ties count half). Blue: the row wins more; red: it loses more.</p>
    <div class="seg" id="matrix-range"></div>
    <div class="scroll"><div class="matrix" id="matrix"></div></div>
  </section>

  <section class="card">
    <h2>Leaderboard</h2>
    <div class="scroll"><table id="board"></table></div>
    <details id="snap-wrap"><summary class="note" style="cursor:pointer;margin-top:10px">Snapshots</summary>
      <div class="scroll"><table id="snaps"></table></div></details>
  </section>

  <section class="card">
    <h2>Against its past selves</h2>
    <p class="note">How often each learner finishes ahead of its own frozen snapshots. Above 50% means it has improved since them.</p>
    <div class="scroll"><table id="past"></table></div>
  </section>

  <section class="card">
    <h2>Replays</h2>
    <p class="note" id="replay-note"></p>
    <div class="scroll"><table id="replays"></table></div>
  </section>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
(function () {
  const D = JSON.parse(document.getElementById('data').textContent);
  const NS = 'http://www.w3.org/2000/svg';
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const fmt = (x, d = 2) => (x == null ? '–' : Number(x).toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d }));
  const int = x => Number(x).toLocaleString();
  const pct = x => (x * 100).toFixed(0) + '%';
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

  // Fixed colour per learner (config order); learners beyond eight are grey.
  const colourOf = {};
  D.learners.forEach((m, i) => { colourOf[m] = i < 8 ? `var(--s${i + 1})` : 'var(--muted)'; });
  D.anchors.forEach(a => { colourOf[a] = 'var(--muted)'; });

  document.getElementById('title').textContent = `${D.name} league`;
  document.getElementById('subtitle').textContent =
    `Round ${int(D.round)} · ${int(D.games)} games · ${D.num_players}-player tables · rules ${D.rules_hash} · generated ${D.generated}`;
  const lead = D.board.find(r => r.kind === 'learner');
  const tiles = [
    ['Rounds', int(D.round)], ['Games', int(D.games)], ['Learners', D.learners.length],
    ['Top learner', lead ? `${lead.member} (${fmt(lead.rating)})` : '–'],
  ];
  document.getElementById('tiles').innerHTML =
    tiles.map(([k, v]) => `<div class="tile"><div class="k">${k}</div><div class="v">${esc(v)}</div></div>`).join('');

  // ------------------------------------------------------------ line chart
  function niceTicks(lo, hi, n) {
    if (lo === hi) { lo -= 1; hi += 1; }
    const span = hi - lo, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const step = [1, 2, 2.5, 5, 10].map(s => s * mag).find(s => span / s <= n) || 10 * mag;
    const out = [];  // from a tick at or below lo to one at or above hi
    for (let v = Math.floor(lo / step) * step; v < hi + step - 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }

  function lineChart(root, legendEl, series, opts) {
    const hidden = new Set();
    const tip = document.createElement('div'); tip.className = 'tip'; root.appendChild(tip);
    function legend() {
      legendEl.innerHTML = '';
      series.forEach(s => {
        const b = document.createElement('button');
        b.setAttribute('aria-pressed', String(!hidden.has(s.name)));
        b.innerHTML = `<span class="sw" style="border-color:${s.color};${s.dash ? 'border-top-style:dashed' : ''}"></span>${esc(s.name)}`;
        b.onclick = () => { hidden.has(s.name) ? hidden.delete(s.name) : hidden.add(s.name); legend(); draw(); };
        legendEl.appendChild(b);
      });
    }
    function draw() {
      root.querySelectorAll('svg').forEach(n => n.remove());
      const shown = series.filter(s => !hidden.has(s.name) && s.points.length);
      const W = Math.max(280, Math.floor(root.clientWidth || 700)), H = W < 600 ? 240 : 300;
      const m = { l: 44, r: shown.length <= 4 ? 96 : 16, t: 10, b: 34 };
      const svg = document.createElementNS(NS, 'svg');
      svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.setAttribute('width', W); svg.setAttribute('height', H);
      svg.setAttribute('role', 'img');
      svg.setAttribute('aria-label', opts.label);
      root.insertBefore(svg, tip);
      if (!shown.length) { const t = document.createElementNS(NS, 'text'); t.setAttribute('x', 8); t.setAttribute('y', 24);
        t.setAttribute('fill', css('--muted')); t.textContent = 'No data yet.'; svg.appendChild(t); return; }
      const xs = shown.flatMap(s => s.points.map(p => p[0])), ys = shown.flatMap(s => s.points.map(p => p[1]));
      if (opts.refY != null) ys.push(opts.refY);
      const x0 = Math.min(...xs), x1 = Math.max(...xs);
      const yt = niceTicks(Math.min(...ys), Math.max(...ys), 5), y0 = yt[0], y1 = yt[yt.length - 1];
      const X = x => m.l + (x1 === x0 ? 0.5 : (x - x0) / (x1 - x0)) * (W - m.l - m.r);
      const Y = y => m.t + (1 - (y - y0) / (y1 - y0 || 1)) * (H - m.t - m.b);
      const add = (tag, a, parent = svg) => { const e = document.createElementNS(NS, tag); for (const k in a) e.setAttribute(k, a[k]); parent.appendChild(e); return e; };
      yt.forEach(v => {
        add('line', { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), stroke: css('--grid'), 'stroke-width': 1 });
        const t = add('text', { x: m.l - 6, y: Y(v) + 4, 'text-anchor': 'end', 'font-size': 11, fill: css('--muted') });
        t.textContent = opts.yFmt(v);
      });
      niceTicks(x0, x1, W < 600 ? 4 : 7).filter(v => v >= x0 && v <= x1).forEach(v => {
        const t = add('text', { x: X(v), y: H - 12, 'text-anchor': 'middle', 'font-size': 11, fill: css('--muted') });
        t.textContent = int(v);
      });
      add('line', { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, stroke: css('--axis'), 'stroke-width': 1 });
      const xl = add('text', { x: W - m.r, y: H - 0, 'text-anchor': 'end', 'font-size': 11, fill: css('--muted') });
      xl.textContent = opts.xLabel;
      shown.forEach(s => {
        const d = s.points.map((p, i) => `${i ? 'L' : 'M'}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join('');
        add('path', { d, fill: 'none', stroke: s.color, 'stroke-width': 2, 'stroke-linejoin': 'round',
          'stroke-linecap': 'round', 'stroke-dasharray': s.dash ? '5 4' : 'none' });
      });
      if (shown.length <= 4) {  // direct labels at the line ends, nudged apart
        const ends = shown.map(s => ({ s, y: Y(s.points[s.points.length - 1][1]) })).sort((a, b) => a.y - b.y);
        for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 13);
        ends.forEach(e => { const t = add('text', { x: W - m.r + 6, y: e.y + 4, 'font-size': 11, fill: css('--ink-2') }); t.textContent = e.s.name; });
      }
      // Hover: crosshair, a ringed dot per series, tooltip.
      const cross = add('line', { y1: m.t, y2: H - m.b, stroke: css('--axis'), 'stroke-width': 1, visibility: 'hidden' });
      const dots = shown.map(s => add('circle', { r: 4, fill: s.color, stroke: css('--surface'), 'stroke-width': 2, visibility: 'hidden' }));
      const hit = add('rect', { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: 'transparent' });
      const nearest = (pts, x) => { let lo = 0, hi = pts.length - 1; while (lo < hi) { const mid = (lo + hi) >> 1; pts[mid][0] < x ? lo = mid + 1 : hi = mid; }
        return lo > 0 && Math.abs(pts[lo - 1][0] - x) < Math.abs(pts[lo][0] - x) ? pts[lo - 1] : pts[lo]; };
      function move(ev) {
        const r = svg.getBoundingClientRect(), px = (ev.clientX - r.left) * W / r.width;
        const x = x0 + (px - m.l) / (W - m.l - m.r) * (x1 - x0);
        const rows = shown.map((s, i) => { const p = nearest(s.points, x); dots[i].setAttribute('cx', X(p[0])); dots[i].setAttribute('cy', Y(p[1]));
          dots[i].setAttribute('visibility', 'visible'); return { s, p }; }).sort((a, b) => b.p[1] - a.p[1]);
        cross.setAttribute('x1', X(rows[0].p[0])); cross.setAttribute('x2', X(rows[0].p[0])); cross.setAttribute('visibility', 'visible');
        tip.innerHTML = `<div class="h">${opts.xLabel} ${int(rows[0].p[0])}</div>` + rows.map(({ s, p }) =>
          `<div class="r"><span><i class="dot" style="background:${s.color}"></i>${esc(s.name)}</span><b>${opts.yFmt(p[1])}</b></div>`).join('');
        tip.style.display = 'block';
        const left = (ev.clientX - root.getBoundingClientRect().left);
        tip.style.left = Math.min(left + 14, root.clientWidth - tip.offsetWidth) + 'px';
        tip.style.top = '8px';
      }
      hit.addEventListener('pointermove', move);
      hit.addEventListener('pointerleave', () => { tip.style.display = 'none'; cross.setAttribute('visibility', 'hidden'); dots.forEach(d => d.setAttribute('visibility', 'hidden')); });
    }
    legend();
    let lastW = -1;  // draw at the real width, and again whenever it changes
    new ResizeObserver(() => { if (root.clientWidth !== lastW) { lastW = root.clientWidth; draw(); } }).observe(root);
    matchMedia('(prefers-color-scheme: dark)').addEventListener('change', draw);
  }

  const ratingSeries = D.learners.filter(m => D.ratings[m]).map(m => ({ name: m, color: colourOf[m], points: D.ratings[m] }))
    .concat(D.anchors.filter(a => D.ratings[a]).map(a => ({ name: a, color: colourOf[a], dash: true, points: D.ratings[a] })));
  lineChart(document.getElementById('rating-chart'), document.getElementById('rating-legend'), ratingSeries,
    { label: 'Ratings by round', xLabel: 'round', yFmt: v => fmt(v, 1), refY: 25 });
  const rewardSeries = D.learners.filter(m => D.rewards[m]).map(m => ({ name: m, color: colourOf[m], points: D.rewards[m] }));
  lineChart(document.getElementById('reward-chart'), document.getElementById('reward-legend'), rewardSeries,
    { label: 'Rolling mean reward by game', xLabel: 'game', yFmt: v => fmt(v, 2) });

  // ------------------------------------------------------------ win matrix
  function mix(a, b, t) {
    const p = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
    const A = p(a), B = p(b), c = A.map((v, i) => Math.round(v + (B[i] - v) * t));
    return { css: `rgb(${c})`, lum: (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) / 255 };
  }
  let range = 'all';
  const matrixEl = document.getElementById('matrix');
  const mtip = document.createElement('div'); mtip.className = 'tip'; document.body.appendChild(mtip); mtip.style.position = 'fixed';
  function drawMatrix() {
    const M = D.matrix[range], names = D.members, n = names.length;
    matrixEl.style.gridTemplateColumns = `auto repeat(${n}, minmax(52px, 1fr))`;
    let h = '<div></div>' + names.map(c => `<div class="lab col">${esc(c)}</div>`).join('');
    const mid = css('--mid'), pos = css('--pos'), neg = css('--neg');
    names.forEach((r, i) => {
      h += `<div class="lab">${esc(r)}</div>`;
      names.forEach((c, j) => {
        const v = M[i][j];
        if (!v) { h += `<div class="cell none">${i === j ? '' : '·'}</div>`; return; }
        const t = Math.min(1, Math.abs(v[0] - 0.5) * 2.2), col = mix(mid, v[0] >= 0.5 ? pos : neg, t);
        h += `<div class="cell" tabindex="0" data-i="${i}" data-j="${j}" style="background:${col.css};color:${col.lum < 0.55 ? '#ffffff' : '#0b0b0b'}">${pct(v[0])}</div>`;
      });
    });
    matrixEl.innerHTML = h;
  }
  function showCell(e) {
    const c = e.target.closest('.cell[data-i]'); if (!c) { mtip.style.display = 'none'; return; }
    const i = +c.dataset.i, j = +c.dataset.j, v = D.matrix[range][i][j];
    mtip.innerHTML = `<div class="h">${esc(D.members[i])} vs ${esc(D.members[j])}</div>` +
      `<div class="r"><span>ahead</span><b>${pct(v[0])}</b></div><div class="r"><span>shared tables</span><b>${int(v[1])}</b></div>`;
    mtip.style.display = 'block';
    const r = c.getBoundingClientRect();
    mtip.style.left = Math.min(r.right + 8, innerWidth - mtip.offsetWidth - 8) + 'px'; mtip.style.top = r.top + 'px';
  }
  matrixEl.addEventListener('pointerover', showCell); matrixEl.addEventListener('focusin', showCell);
  matrixEl.addEventListener('pointerleave', () => { mtip.style.display = 'none'; });
  matrixEl.addEventListener('focusout', () => { mtip.style.display = 'none'; });
  const seg = document.getElementById('matrix-range');
  [['all', `All ${int(D.total_games)} games`], ['recent', `Last ${int(D.recent_games)} games`]].forEach(([k, label]) => {
    const b = document.createElement('button'); b.textContent = label; b.setAttribute('aria-pressed', String(k === range));
    b.onclick = () => { range = k; seg.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b))); drawMatrix(); };
    seg.appendChild(b);
  });
  drawMatrix();
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', drawMatrix);

  // ------------------------------------------------------------ tables
  const head = '<thead><tr><th class="n">#</th><th>member</th><th>kind</th><th>algorithm</th><th class="n">rating</th><th class="n">mu</th><th class="n">sigma</th><th class="n">games</th><th>budget used</th></tr></thead><tbody>';
  const rank = Object.fromEntries(D.board.map((r, k) => [r.member, k + 1]));
  const rows = list => list.map(r => `<tr><td class="n">${rank[r.member]}</td><td>${esc(r.member)}</td><td>${r.kind}</td><td>${esc(r.algo)}</td>` +
      `<td class="n">${fmt(r.rating)}</td><td class="n">${fmt(r.mu)}</td><td class="n">${fmt(r.sigma)}</td><td class="n">${int(r.games)}</td>` +
      `<td>${r.budget == null ? '' : `<div style="display:flex;gap:8px;align-items:center"><div class="bar"><div style="width:${Math.min(100, r.budget * 100)}%"></div></div><span>${pct(r.budget)}</span></div>`}</td></tr>`).join('') + '</tbody>';
  document.getElementById('board').innerHTML = head + rows(D.board.filter(r => r.kind !== 'snapshot'));
  const snaps = D.board.filter(r => r.kind === 'snapshot');
  document.getElementById('snaps').innerHTML = head + rows(snaps);
  document.querySelector('#snap-wrap summary').textContent = `${snaps.length} snapshots (ranks are among everyone)`;
  if (!snaps.length) document.getElementById('snap-wrap').hidden = true;
  const past = D.learners.filter(m => D.past[m]);
  document.getElementById('past').innerHTML = past.length
    ? '<thead><tr><th>learner</th><th class="n">ahead of its snapshots</th><th class="n">shared tables</th></tr></thead><tbody>' +
      past.map(m => `<tr><td>${esc(m)}</td><td class="n">${pct(D.past[m].winrate)}</td><td class="n">${int(D.past[m].games)}</td></tr>`).join('') + '</tbody>'
    : '<tr><td class="empty">No games against snapshots yet.</td></tr>';
  document.getElementById('replay-note').innerHTML = D.replays.length
    ? `Open them in the visualizer: <code>python run_visualizer.py --saved-dir ${esc(D.run_dir)}/replays</code>`
    : 'No replays saved (league.replay_every is 0, or no game has reached it yet).';
  document.getElementById('replays').innerHTML = D.replays.length
    ? '<thead><tr><th>file</th><th class="n">round</th><th class="n">game</th><th>players (score)</th><th>winner</th></tr></thead><tbody>' +
      D.replays.map(r => `<tr><td><code>${esc(r.file)}</code></td><td class="n">${int(r.round)}</td><td class="n">${int(r.game)}</td>` +
        `<td>${r.players.map((p, i) => `${esc(p)} (${r.scores[i]})`).join(', ')}</td><td>${esc(r.winner)}</td></tr>`).join('') + '</tbody>'
    : '';
})();
</script>
</body>
</html>
"""
