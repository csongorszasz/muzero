"""Figures for the README (docs/img/), all made from a trained MinAtar Breakout agent.

    record    plays greedy episodes with the final network and keeps, per step, the search's principal variation
              (cached in diagnostics/runs/readme_cache.pkl)
    hero      docs/img/hero.gif           the best recorded episode
    planning  docs/img/planning.gif       the game next to the plan the search found in the learned model
    tree      docs/img/mcts_tree.gif      the search tree of one position, growing one simulation at a time
    model     docs/img/model_learning.png how accurately the learned model imagines rewards, over training
              (needs the intermediate checkpoints, i.e. the original run directory, via --ckpt-run)
    scaling   docs/img/planning_scaling.png  the same network with more or fewer simulations
    results   docs/img/results.png        random, human and MuZero (32 simulations) scores
    curves    docs/img/learning_curve.png greedy evaluation and training return over frames
    all       everything above

usage:
    JAX_PLATFORMS=cpu python -m diagnostics.readme_figures all --run pretrained/minatar_breakout \\
        --ckpt-run diagnostics/runs/phaseF/L-minatar-long-<timestamp>
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import jax

from diagnostics.agent import ROOT, load_agent, checkpoints
from diagnostics.model_accuracy import imagine, reward_rows
from src.mcts.mcts import Mcts

OUT = ROOT / "docs" / "img"
CACHE = ROOT / "diagnostics" / "runs" / "readme_cache.pkl"
HUMAN = ROOT / "diagnostics" / "plots" / "demo" / "human_baseline.json"
SCALING = ROOT / "diagnostics" / "plots" / "demo" / "minatar_long_scaling.json"
HUMAN_LAST = 30  # human reference: mean of the most recent games in diagnostics/plots/demo/human_baseline.json
RANDOM_RETURN = 0.316  # MinAtar Breakout, uniform random policy (meta.json of the run)

# One palette for every figure: mid-tone colours that read on GitHub's light and dark backgrounds.
INK = "#848d97"
BLUE, ORANGE, GREEN, RED, PURPLE = "#4493f8", "#f0883e", "#3fb950", "#f85149", "#a371f7"
SCREEN, PANEL, TEXT, DIM = "#0d1117", "#161b22", "#e6edf3", "#7d8590"
# MinAtar colours exactly as in diagnostics/episode_gif.py (MINATAR_COLORS): paddle, ball, trail, brick
CELL_COLORS = {c: tuple(int(round(255 * v)) for v in rgb)
               for c, rgb in enumerate([(0.20, 0.60, 1.00), (1.00, 1.00, 1.00), (0.55, 0.55, 0.55), (1.00, 0.55, 0.20)])}
ACTION_NAMES = ["noop", "left", "right"]
ACTION_GLYPHS = ["○", "←", "→"]


# ---------------------------------------------------------------------------------------------- recording

def principal_variation(tree):
    """Follow the most visited edge from the root: [(action, visits, predicted reward, Q)] down the tree."""
    out, node = [], tree.root
    while node is not None and not node.leaf:
        visits = [tree.visit_count[(node.id, a)] for a in range(tree.action_space_size)]
        a = int(np.argmax(visits))
        if visits[a] == 0:
            break
        e = (node.id, a)
        out.append((a, visits[a], tree.reward[e], tree.q_value[e]))
        node = tree.state_transition[e]
    return out


def record(run, episodes, sims, seed, max_steps):
    """Greedy episodes exactly as RlManager.evaluate plays them, plus the root prior and principal variation."""
    rl, cfg, meta = load_agent(run, checkpoints(run)["final"])
    A = rl.asm.action_space_size
    worlds = rl._eval_worlds(episodes)
    trees = [Mcts(A) for _ in range(episodes)]
    hist, steps = [], [0] * episodes
    trajs = [dict(observations=[], actions=[], rewards=[], values=[], policies=[], priors=[], pv=[]) for _ in range(episodes)]
    for w in worlds:
        w.generate_initial_state()
        hist.append(rl._new_history(w))
    active, k, key = list(range(episodes)), 0, jax.random.key(seed)
    while active:
        res = rl.search_batch([trees[i] for i in active], [hist[i] for i in active], sims, cfg.max_search_depth,
                              cfg.discount, jax.random.fold_in(key, k), add_noise=False)
        k += 1
        still = []
        for i, (policy, value, _) in zip(active, res):
            t, tree = trajs[i], trees[i]
            action = int(np.argmax(policy))
            obs = worlds[i].cur_state
            nxt, r = worlds[i].step(action)
            rl._push_history(*hist[i], nxt, action)
            steps[i] += 1
            t["observations"].append(np.asarray(obs, dtype=np.uint8)); t["actions"].append(action)
            t["rewards"].append(float(r)); t["values"].append(value); t["policies"].append(np.asarray(policy))
            t["priors"].append(np.array([tree.proba[(tree.root.id, a)] for a in range(A)]))
            t["pv"].append(principal_variation(tree))
            if not worlds[i].is_final() and steps[i] < max_steps:
                still.append(i)
        active = still
        if k % 100 == 0:
            print(f"  step {k}: {len(active)} episodes still running")
    returns = [sum(t["rewards"]) for t in trajs]
    print(f"recorded {episodes} episodes with {sims} simulations: returns {returns} (mean {np.mean(returns):.1f})")
    return dict(trajs=trajs, returns=returns, sims=sims, discount=cfg.discount, roll_ahead=cfg.roll_ahead)


def load_cache(args):
    if CACHE.exists() and not args.rerecord:
        return pickle.loads(CACHE.read_bytes())
    data = record(args.run, args.episodes, args.sims, args.seed, args.max_steps)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_bytes(pickle.dumps(data))
    return data


def human_baseline():
    """Per playing mode (real-time at a given speed, or turn-based), the most recent HUMAN_LAST games;
    the reference is the mode with the best mean."""
    if not HUMAN.exists():
        return None
    eps = json.loads(HUMAN.read_text())["episodes"]
    by = {}
    for e in eps:
        mode = "turn-based" if e["mode"] == "turn-based" else f"real-time, {e['fps']:g} steps/s"
        by.setdefault(mode, []).append(e["score"])
    modes = {m: dict(mean=float(np.mean(v[-HUMAN_LAST:])), best=float(max(v[-HUMAN_LAST:])), n=len(v[-HUMAN_LAST:]),
                     scores=v[-HUMAN_LAST:]) for m, v in by.items()}
    best = max(modes, key=lambda m: modes[m]["mean"])
    return dict(**modes[best], mode=best, modes=modes)


# ---------------------------------------------------------------------------------------------- pixel drawing (PIL)

def font(size, bold=False):
    import matplotlib
    from PIL import ImageFont
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name), size)


def hexrgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def draw_board(d, obs, x0, y0, cell, ghosts=()):
    """MinAtar frame as the original renders it: one solid square per cell on black, no smoothing.
    ghosts = [(x, label)]: outlined paddle positions drawn on top."""
    d.rectangle([x0, y0, x0 + 10 * cell - 1, y0 + 10 * cell - 1], fill=(0, 0, 0))
    for c in (2, 3, 0, 1):  # later channels drawn on top, as in episode_gif.to_rgb
        for y, x in zip(*np.nonzero(obs[..., c])):
            d.rectangle([x0 + x * cell, y0 + y * cell, x0 + (x + 1) * cell - 1, y0 + (y + 1) * cell - 1], fill=CELL_COLORS[c])
    for gx, label in ghosts:
        bx, by = x0 + gx * cell, y0 + 9 * cell
        if obs[9, gx, 0]:  # the plan keeps the paddle where it is: number the paddle itself
            d.text((bx + cell / 2, by + cell / 2), label, font=font(int(cell * 0.38), True), fill=(0, 0, 0), anchor="mm")
        else:
            d.rectangle([bx + 1, by + 1, bx + cell - 2, by + cell - 2], outline=CELL_COLORS[0], width=2)
            d.text((bx + cell / 2, by + cell / 2), label, font=font(int(cell * 0.38), True), fill=CELL_COLORS[0], anchor="mm")


def save_gif(frames, path, ms, hold_last_ms=1500):
    from PIL import Image
    # palette from a mosaic of frames spread over the whole clip, so colours that appear later are kept
    sample = frames[:: max(1, len(frames) // 24)]
    mosaic = Image.new("RGB", (frames[0].width, frames[0].height * len(sample)))
    for i, f in enumerate(sample):
        mosaic.paste(f, (0, i * frames[0].height))
    pal = mosaic.convert("P", palette=Image.ADAPTIVE, colors=96)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    durations = [ms] * (len(q) - 1) + [hold_last_ms]
    q[0].save(path, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=True, disposal=1)
    print(f"wrote {path} ({len(q)} frames, {path.stat().st_size / 1e6:.2f} MB)")


def best_episode(data):
    return int(np.argmax(data["returns"]))


def sparkline(d, xs, ys, box, color, n_total, y_range, fill=False):
    """Polyline of ys (one point per step) in box = (x0, y0, w, h); the x axis spans n_total steps."""
    x0, y0, w, h = box
    d.rectangle([x0, y0, x0 + w, y0 + h], fill=(33, 38, 45))
    lo, hi = y_range
    pts = [(x0 + w * i / max(1, n_total - 1), y0 + h - h * (min(hi, max(lo, v)) - lo) / max(1e-9, hi - lo)) for i, v in zip(xs, ys)]
    if fill and len(pts) > 1:
        d.polygon(pts + [(pts[-1][0], y0 + h), (pts[0][0], y0 + h)], fill=tuple(int(c * 0.35) + 14 for c in hexrgb(color)))
    if len(pts) > 1:
        d.line(pts, fill=hexrgb(color), width=2)
    if pts:
        d.ellipse([pts[-1][0] - 3, pts[-1][1] - 3, pts[-1][0] + 3, pts[-1][1] + 3], fill=hexrgb(color))


def hero(data, max_frames):
    """The best recorded episode, with telemetry from the search at every step."""
    from PIL import Image, ImageDraw
    t = data["trajs"][best_episode(data)]
    n = min(len(t["actions"]), max_frames)
    cell, pad, head, gap, pw = 40, 22, 58, 26, 262
    W, H = pad + 10 * cell + gap + pw + pad, head + 10 * cell + pad
    score = np.cumsum([0.0] + t["rewards"])
    values = np.array(t["values"][:n])
    q_lo, q_hi = np.percentile(values, [2, 98])
    v_range = (q_lo - 0.1 * (q_hi - q_lo), q_hi + 0.1 * (q_hi - q_lo))  # robust range; outliers are clipped
    s_range = (0.0, float(score[n]) * 1.05)
    win = 150  # steps shown in the search-value trace
    X = pad + 10 * cell + gap
    frames = []
    for k in range(n):
        im = Image.new("RGB", (W, H), hexrgb(PANEL))
        d = ImageDraw.Draw(im)
        d.text((pad, 22), "MuZero", font=font(20, True), fill=hexrgb(TEXT), anchor="lm")
        d.text((pad + 88, 23), "MinAtar Breakout", font=font(15), fill=hexrgb(DIM), anchor="lm")
        d.text((pad, 44), f"greedy, {data['sims']} MCTS simulations per move", font=font(12), fill=hexrgb(DIM), anchor="lm")
        d.text((W - pad, 22), f"{score[k]:.0f}", font=font(26, True), fill=hexrgb(ORANGE), anchor="rm")
        d.text((W - pad - 46, 23), "score", font=font(13), fill=hexrgb(DIM), anchor="rm")
        d.text((W - pad, 44), f"step {k}", font=font(12), fill=hexrgb(DIM), anchor="rm")
        draw_board(d, t["observations"][k], pad, head, cell)

        # 1. action: network prior vs MCTS visit share
        y = head + 6
        d.text((X, y), "action", font=font(13, True), fill=hexrgb(TEXT), anchor="lm")
        d.text((X + pw, y), "MCTS visit share", font=font(11), fill=hexrgb(DIM), anchor="rm")
        pol, prior, act = t["policies"][k], t["priors"][k], t["actions"][k]
        bx, bw = X + 66, pw - 66 - 48
        for a in range(3):
            yy = y + 24 + a * 30
            chosen = a == act
            d.text((X, yy + 3), f"{ACTION_GLYPHS[a]} {ACTION_NAMES[a]}", font=font(13, chosen), fill=hexrgb(TEXT if chosen else DIM), anchor="lm")
            d.rectangle([bx, yy - 5, bx + bw, yy + 11], fill=(33, 38, 45))
            if prior[a] > 0.005:
                d.rectangle([bx, yy - 5, bx + int(bw * prior[a]), yy - 1], fill=hexrgb(INK))
            if pol[a] > 0:
                d.rectangle([bx, yy + 1, bx + int(bw * pol[a]), yy + 11], fill=hexrgb(ORANGE if chosen else BLUE))
            d.text((X + pw, yy + 3), f"{100 * pol[a]:.0f}%", font=font(12, chosen), fill=hexrgb(TEXT if chosen else DIM), anchor="rm")
        d.text((X + pw, y + 106), "grey: network prior (before search)", font=font(10), fill=hexrgb(DIM), anchor="rm")

        # 2. search value
        y = head + 136
        d.text((X, y), "search value", font=font(13, True), fill=hexrgb(TEXT), anchor="lm")
        d.text((X + pw, y), f"{t['values'][k]:.2f}", font=font(13, True), fill=hexrgb(PURPLE), anchor="rm")
        lo = max(0, k - win + 1)
        sparkline(d, range(win - (k - lo + 1), win), values[lo:k + 1], (X, y + 14, pw, 52), PURPLE, win, v_range)
        d.text((X, y + 74), f"last {win} steps", font=font(10), fill=hexrgb(DIM), anchor="lm")

        # 3. predicted vs real reward for the chosen move
        y = head + 232
        d.text((X, y), "reward for this move", font=font(13, True), fill=hexrgb(TEXT), anchor="lm")
        pv = t["pv"][k]
        r_hat = float(pv[0][2]) if pv and pv[0][0] == act and pv[0][2] is not None else 0.0
        r_hat = 0.0 if abs(r_hat) < 0.005 else r_hat
        r = t["rewards"][k]
        for i, (label, val, col) in enumerate([("predicted", r_hat, PURPLE), ("real", r, GREEN)]):
            yy = y + 24 + i * 24
            d.text((X, yy), label, font=font(12), fill=hexrgb(DIM), anchor="lm")
            d.rectangle([bx, yy - 6, bx + bw, yy + 6], fill=(33, 38, 45))
            w = int(bw * min(1.0, max(0.0, val)))
            if w > 0:
                d.rectangle([bx, yy - 6, bx + w, yy + 6], fill=hexrgb(col))
            d.text((X + pw, yy), f"{val:.2f}", font=font(12), fill=hexrgb(TEXT if val > 0.5 else DIM), anchor="rm")

        # 4. score so far
        y = head + 308
        d.text((X, y), "score over the episode", font=font(13, True), fill=hexrgb(TEXT), anchor="lm")
        sparkline(d, range(k + 1), score[1:k + 2] if k + 2 <= len(score) else score[1:], (X, y + 14, pw, 62), ORANGE, n, s_range, fill=True)
        frames.append(im)
    save_gif(frames, OUT / "hero.gif", 55)


def paddle_x(obs):
    xs = np.nonzero(obs[9, :, 0])[0]
    return int(xs[0]) if len(xs) else None


def planning(data, start, n):
    """Left: the real game, with the paddle positions the plan leads to. Right: the root visit distribution and
    the principal variation in the learned model (imagined rewards) above the rewards that really came next."""
    from PIL import Image, ImageDraw
    t = data["trajs"][best_episode(data)]
    T = len(t["actions"])
    if start is None:  # pick the window with the most imagined reward events on the plan
        hits = np.array([sum(1 for (_, _, r, _) in pv if r is not None and r > 0.5) for pv in t["pv"]])
        win = np.convolve(hits, np.ones(n), mode="valid")
        start = int(np.argmax(win[: max(1, T - n)]))
    cell, pad = 34, 20
    board = 10 * cell
    W, H = 2 * pad + board + 28 + 410, 2 * pad + board + 56
    D = 8  # plan steps shown
    score = np.cumsum([0.0] + t["rewards"])
    frames = []
    for k in range(start, min(T, start + n)):
        im = Image.new("RGB", (W, H), hexrgb(PANEL))
        d = ImageDraw.Draw(im)
        pv = t["pv"][k][:D]
        # planned paddle positions (the paddle moves one cell per left/right; sticky actions are ignored here)
        ghosts, x = [], paddle_x(t["observations"][k])
        if x is not None:
            for j, (a, *_rest) in enumerate(pv[:4]):
                x = min(9, max(0, x + (-1 if a == 1 else 1 if a == 2 else 0)))
                ghosts.append((x, str(j + 1)))
            seen, uniq = set(), []
            for g in reversed(ghosts):  # several plan steps on one cell: show the latest
                if g[0] not in seen:
                    seen.add(g[0]); uniq.append(g)
            ghosts = uniq
        d.text((pad, 22), "environment", font=font(15, True), fill=hexrgb(TEXT), anchor="lm")
        d.text((pad + board, 22), f"score {score[k]:.0f}", font=font(15, True), fill=hexrgb(ORANGE), anchor="rm")
        draw_board(d, t["observations"][k], pad, pad + 32, cell, ghosts)
        d.text((pad, H - 32), "outline k: paddle position after k planned moves", font=font(11), fill=hexrgb(DIM), anchor="lm")
        d.text((pad, H - 14), "k = steps ahead, as in the panel on the right", font=font(11), fill=hexrgb(DIM), anchor="lm")

        X = 2 * pad + board + 28
        d.text((X, 22), "search in the learned model", font=font(15, True), fill=hexrgb(TEXT), anchor="lm")
        d.text((X, 46), f"{data['sims']} simulations, no environment access", font=font(11), fill=hexrgb(DIM), anchor="lm")
        # root visits
        y = 74
        d.text((X, y), "root visit share", font=font(12, True), fill=hexrgb(DIM), anchor="lm")
        pol, act = t["policies"][k], t["actions"][k]
        for a in range(3):
            yy = y + 20 + a * 22
            d.text((X, yy), f"{ACTION_GLYPHS[a]} {ACTION_NAMES[a]}", font=font(13), fill=hexrgb(TEXT), anchor="lm")
            d.rounded_rectangle([X + 80, yy - 7, X + 80 + 260, yy + 7], radius=4, fill=(33, 38, 45))
            w = int(260 * pol[a])
            if w > 0:
                d.rounded_rectangle([X + 80, yy - 7, X + 80 + w, yy + 7], radius=4, fill=hexrgb(ORANGE if a == act else BLUE))
            d.text((X + 385, yy), f"{100 * pol[a]:.0f}%", font=font(12), fill=hexrgb(TEXT), anchor="rm")
        # principal variation
        y = 172
        d.text((X, y), "most-visited path", font=font(12, True), fill=hexrgb(DIM), anchor="lm")
        col0, colw, base, hmax = X + 92, 34, y + 112, 64
        d.text((X, y + 28), "move", font=font(12), fill=hexrgb(DIM), anchor="lm")
        d.text((X, base - hmax / 2), "predicted", font=font(12), fill=hexrgb(PURPLE), anchor="lm")
        d.text((X, base - hmax / 2 + 15), "reward", font=font(12), fill=hexrgb(PURPLE), anchor="lm")
        d.text((X, base + 26), "real reward", font=font(12), fill=hexrgb(GREEN), anchor="lm")
        d.text((X, base + 52), "steps ahead", font=font(11), fill=hexrgb(DIM), anchor="lm")
        d.line([col0 - 6, base, col0 + D * colw - 6, base], fill=(48, 54, 61), width=1)
        for j in range(D):
            cx = col0 + j * colw + colw // 2 - 6
            d.text((cx, base + 52), str(j + 1), font=font(11), fill=hexrgb(DIM), anchor="mm")
            if k + j < T and t["rewards"][k + j] > 0:
                d.ellipse([cx - 7, base + 19, cx + 7, base + 33], fill=hexrgb(GREEN))
            elif k + j < T:
                d.ellipse([cx - 2, base + 24, cx + 2, base + 28], fill=(48, 54, 61))
            if j < len(pv):
                a, visits, r_hat, _ = pv[j]
                shade = max(0.35, min(1.0, visits / max(1, pv[0][1])))
                c = tuple(int(v * shade + 22 * (1 - shade)) for v in hexrgb(TEXT))
                d.text((cx, y + 28), ACTION_GLYPHS[a], font=font(18 if a else 14, True), fill=c, anchor="mm")
                r_hat = 0.0 if r_hat is None else float(r_hat)
                h = int(hmax * min(1.0, max(0.0, r_hat)))
                if h > 1:
                    d.rounded_rectangle([cx - 9, base - h, cx + 9, base], radius=3, fill=hexrgb(PURPLE))
        d.text((X, H - 34), f"search value {t['values'][k]:+.2f}   ·   path depth {len(t['pv'][k])}", font=font(11), fill=hexrgb(DIM), anchor="lm")
        d.text((X, H - 14), "real rewards follow the actions actually taken",
               font=font(11), fill=hexrgb(DIM), anchor="lm")
        frames.append(im)
    save_gif(frames, OUT / "planning.gif", 330, hold_last_ms=1500)


def tree_snapshot(tree, A):
    """{action path from the root: dict(n=visits, r=predicted reward of the edge, q=Q)} for every expanded node."""
    out = {(): dict(n=sum(tree.visit_count[(tree.root.id, a)] for a in range(A)), r=None, q=None)}
    stack = [((), tree.root)]
    while stack:
        path, node = stack.pop()
        if node.leaf:
            continue
        for a in range(A):
            e = (node.id, a)
            if tree.visit_count[e] > 0:
                out[path + (a,)] = dict(n=tree.visit_count[e], r=tree.reward[e], q=tree.q_value[e])
                stack.append((path + (a,), tree.state_transition[e]))
    return out


def tree_gif(run, data, step, sims):
    """MCTS on one real position, shown after every simulation. Without root noise the search is deterministic, so
    the tree after m simulations of a fresh search is the state after the m-th simulation of a longer search."""
    from PIL import Image, ImageDraw
    rl, cfg, _ = load_agent(run, checkpoints(run)["final"])
    A = rl.asm.action_space_size
    t = data["trajs"][best_episode(data)]
    hist = ([t["observations"][step]], [t["actions"][step - 1] if step > 0 else None])
    snaps = []
    for m in range(sims + 1):
        tree = Mcts(A)
        rl.search_batch([tree], [hist], m, cfg.max_search_depth, cfg.discount, jax.random.key(0), add_noise=False)
        snaps.append(tree_snapshot(tree, A))
    final = snaps[-1]

    # layout of the final tree: depth to the right, leaves top to bottom in action order
    children = {}
    for p in final:
        if p:
            children.setdefault(p[:-1], []).append(p)
    pos_y, counter = {}, [0]

    def place(p):
        kids = sorted(children.get(p, []))
        if not kids:
            pos_y[p] = counter[0]
            counter[0] += 1
        else:
            for c in kids:
                place(c)
            pos_y[p] = sum(pos_y[c] for c in kids) / len(kids)
    place(())
    depth = max(len(p) for p in final)
    W, H = 900, 470
    tx0, tx1, ty0, ty1 = 250, W - 40, 70, H - 40
    dx = (tx1 - tx0) / max(1, depth)
    dy = (ty1 - ty0) / max(1, counter[0] - 1)
    xy = {p: (tx0 + len(p) * dx, ty0 + pos_y[p] * dy) for p in final}
    radius = lambda n: 4 + 2.0 * np.sqrt(n)

    frames = []
    for m, snap in enumerate(snaps):
        new = set(snap) - set(snaps[m - 1]) if m else set()
        path = set()
        for p in new:  # the selection path of this simulation: the new node and its ancestors
            path |= {p[:i] for i in range(len(p) + 1)}
        im = Image.new("RGB", (W, H), hexrgb(PANEL))
        d = ImageDraw.Draw(im)
        d.text((20, 24), "MCTS in the learned model, one simulation at a time", font=font(15, True), fill=hexrgb(TEXT), anchor="lm")
        d.text((W - 20, 24), f"simulation {m} / {sims}", font=font(15, True), fill=hexrgb(ORANGE), anchor="rm")
        draw_board(d, t["observations"][step], 20, 52, 16)
        # root statistics
        y = 236
        d.text((20, y), "root: visits per action", font=font(12, True), fill=hexrgb(DIM), anchor="lm")
        tot = max(1, snap[()]["n"])
        for a in range(A):
            yy = y + 22 + a * 22
            n = snap.get((a,), {}).get("n", 0)
            best = n > 0 and n == max(snap.get((b,), {}).get("n", 0) for b in range(A))
            d.text((20, yy), f"{ACTION_GLYPHS[a]} {ACTION_NAMES[a]}", font=font(12, best), fill=hexrgb(TEXT if best else DIM), anchor="lm")
            d.rectangle([92, yy - 6, 92 + 100, yy + 6], fill=(33, 38, 45))
            if n:
                d.rectangle([92, yy - 6, 92 + int(100 * n / tot), yy + 6], fill=hexrgb(BLUE) if best else (52, 92, 150))
            d.text((222, yy), str(n), font=font(12, best), fill=hexrgb(TEXT if best else DIM), anchor="rm")
        if m == sims:
            a_best = max(range(A), key=lambda b: snap.get((b,), {}).get("n", 0))
            d.text((20, y + 90), f"move played: {ACTION_GLYPHS[a_best]} {ACTION_NAMES[a_best]} (most visited)", font=font(12, True), fill=hexrgb(TEXT), anchor="lm")
        # legend
        y = 350
        leg = [("circle size: visit count", INK), ("orange: this simulation's path", ORANGE),
               ("purple edge: predicted reward > 0.5", PURPLE)]
        for i, (txt, col) in enumerate(leg):
            d.text((20, y + i * 18), txt, font=font(11), fill=hexrgb(col), anchor="lm")
        d.text((20, y + 66), "each simulation: select by pUCT,", font=font(11), fill=hexrgb(DIM), anchor="lm")
        d.text((20, y + 82), "expand with g and f, back up the value", font=font(11), fill=hexrgb(DIM), anchor="lm")
        # depth axis
        for k in range(depth + 1):
            d.text((tx0 + k * dx, H - 16), f"{k}", font=font(10), fill=hexrgb(DIM), anchor="mm")
        d.text((tx0 - 22, H - 16), "depth", font=font(10), fill=hexrgb(DIM), anchor="rm")
        # edges, then nodes
        for p in sorted(snap, key=len):
            if not p:
                continue
            (x0, y0), (x1, y1) = xy[p[:-1]], xy[p]
            on_path = p in path
            r_hat = snap[p]["r"]
            col = ORANGE if on_path else (PURPLE if r_hat is not None and r_hat > 0.5 else None)
            d.line([x0, y0, x1, y1], fill=hexrgb(col) if col else (72, 80, 90), width=3 if col else 2)
            d.text(((x0 + x1) / 2, (y0 + y1) / 2 - 8), ACTION_GLYPHS[p[-1]], font=font(11, True),
                   fill=hexrgb(col) if col else hexrgb(DIM), anchor="mm")
        for p in snap:
            x, y = xy[p]
            r = radius(snap[p]["n"])
            fill = hexrgb(BLUE) if not p else (hexrgb(ORANGE) if p in new else (139, 148, 158))
            d.ellipse([x - r, y - r, x + r, y + r], fill=fill)
        frames.append(im)
    save_gif(frames, OUT / "mcts_tree.gif", 450, hold_last_ms=3000)


# ---------------------------------------------------------------------------------------------- charts (matplotlib)

def mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 11, "font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlesize": 12,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": INK, "grid.alpha": 0.18,
        "legend.frameon": False, "savefig.transparent": True, "figure.dpi": 100, "savefig.dpi": 150,
        "axes.facecolor": "none", "figure.facecolor": "none",
    })
    return plt


def ref_lines(ax, human, xmax_label=True):
    ax.axhline(RANDOM_RETURN, color=RED, lw=1.2, ls=":", label=f"random play ({RANDOM_RETURN:.2f})")
    if human:
        ax.axhline(human["mean"], color=GREEN, lw=1.5, ls="--", label=f"human ({human['mode']}), last {human['n']} games: {human['mean']:.1f}")


def model_figure(data, ckpt_run, eval_log, K):
    """Model accuracy of every checkpoint on the same recorded states (from the final agent's games)."""
    plt = mpl()
    ck = checkpoints(ckpt_run)
    keys = sorted(k for k in ck if k != "final") + ["final"]
    frames_of = {}
    for l in Path(eval_log).read_text().splitlines():
        e = json.loads(l)
        frames_of[e["update"]] = e["frames"]
    trajs = data["trajs"]
    results = {}
    for key in keys:
        rl, cfg, _ = load_agent(ckpt_run, ck[key])
        pred, _ = imagine(rl, trajs, K, data["discount"])
        rows = reward_rows(pred, K)
        results[key] = rows
        print(f"  checkpoint {key}: recall k=1..5 {[round(r['recall'], 2) for r in rows[:5]]}")
    last = max(k for k in keys if k != "final")
    fr = lambda key: frames_of.get(key, frames_of[last] + 8 * (key - last) if key != "final" else None)

    fig, (a0, a1) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw=dict(width_ratios=[1, 1.15]))
    show = [10000, 30000, 60000, 120000, "final"]
    cmap = plt.get_cmap("plasma")
    for i, key in enumerate(show):
        rows = results[key]
        label = "final (1.54M frames)" if key == "final" else f"{fr(key) / 1e3:.0f}k frames"
        f1 = [2 * r["precision"] * r["recall"] / max(1e-9, r["precision"] + r["recall"]) for r in rows]
        a0.plot([r["k"] for r in rows], f1, "-o", ms=4, lw=2, color=cmap(0.1 + 0.75 * i / (len(show) - 1)), label=label)
    a0.axvspan(0.5, data["roll_ahead"] - 0.5, color=INK, alpha=0.08, lw=0)
    a0.text(data["roll_ahead"] - 0.6, 0.97, "training\nunroll length", ha="right", va="top", fontsize=9)
    a0.set(xlabel="steps ahead, k (g applied k times)", ylabel="F1 for predicting a brick hit", ylim=(0, 1), xlim=(0.5, K + 0.5),
           title="Brick-hit prediction vs steps ahead")
    a0.legend(fontsize=9, loc="upper right")

    xs = [fr(k) if k != "final" else 1.54e6 for k in keys]
    f1_short = [np.mean([2 * r["precision"] * r["recall"] / max(1e-9, r["precision"] + r["recall"]) for r in results[k][:5]]) for k in keys]
    a1.plot(np.array(xs) / 1e6, f1_short, "-o", ms=4, lw=2, color=PURPLE, label="brick-hit F1, k = 1-5")
    a1.set(xlabel="environment frames (millions)", ylabel="F1 (k = 1-5)", ylim=(0, 1), title="Prediction F1 and score over training")
    b = a1.twinx()
    b.spines["right"].set_visible(True)
    ev = [json.loads(l) for l in Path(eval_log).read_text().splitlines()]
    b.plot([e["frames"] / 1e6 for e in ev], [e["mean"] for e in ev], "-s", ms=4, lw=2, color=ORANGE, label="greedy score")
    b.set_ylabel("greedy score (30 episodes)")
    b.grid(False)
    h0, l0 = a1.get_legend_handles_labels()
    h1, l1 = b.get_legend_handles_labels()
    a1.legend(h0 + h1, l0 + l1, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "model_learning.png")
    (OUT / "model_learning.json").write_text(json.dumps({str(k): v for k, v in results.items()}, indent=1))
    print(f"wrote {OUT / 'model_learning.png'}")


def results_figure():
    """Horizontal bars: random, human, and the final network with 32 simulations per move (mean ± standard error)."""
    plt = mpl()
    s = json.loads(SCALING.read_text())
    human = human_baseline()
    rows = [("random actions", np.array([RANDOM_RETURN]), RED)]
    if human:
        rows.append(("human", np.array(human["scores"]), GREEN))
    rows.append(("MuZero, 32 simulations/move", np.array(s["results"]["final"]["32"][0]["returns"]), BLUE))
    fig, ax = plt.subplots(figsize=(8, 0.62 * len(rows) + 1.1))
    y = np.arange(len(rows))[::-1]
    for yi, (label, r, c) in zip(y, rows):
        m = r.mean()
        sem = r.std(ddof=1) / np.sqrt(len(r)) if len(r) > 1 else 0.0
        ax.barh(yi, m, height=0.62, color=c)
        if sem > 0:
            ax.errorbar(m, yi, xerr=sem, color=INK, lw=1, capsize=3)
        ax.text(m + sem + 0.6, yi, f"{m:.1f}" if m >= 1 else f"{m:.2f}", va="center", fontsize=11, fontweight="bold", color=INK)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlabel("mean score per game (error bars: standard error)")
    ax.set_xlim(0, max(r[1].mean() for r in rows) * 1.15)
    ax.grid(axis="y", visible=False)
    ax.set_title("MinAtar Breakout", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "results.png")
    print(f"wrote {OUT / 'results.png'}")


def scaling_figure():
    plt = mpl()
    s = json.loads(SCALING.read_text())
    human = human_baseline()
    sims = s["sims"]
    rets = [np.array(s["results"]["final"][str(n)][0]["returns"]) for n in sims]
    means = [r.mean() for r in rets]
    sems = [r.std(ddof=1) / np.sqrt(len(r)) for r in rets]
    fig, ax = plt.subplots(figsize=(7.2, 4))
    colors = [INK] + [BLUE] * (len(sims) - 1)
    labels = ["0\n(policy only)"] + [str(n) for n in sims[1:]]
    bars = ax.bar(range(len(sims)), means, yerr=sems, color=colors, width=0.62, capsize=3, error_kw=dict(ecolor=INK, lw=1))
    for b_, m in zip(bars, means):
        ax.text(b_.get_x() + b_.get_width() / 2, m - 1.2, f"{m:.1f}", ha="center", va="top", fontsize=11, fontweight="bold", color="white")
    ref_lines(ax, human)
    ax.set_xticks(range(len(sims)), labels)
    ax.set(xlabel="MCTS simulations per move",
           ylabel=f"greedy score ({len(rets[0])} episodes)", title="Score vs simulations per move (final network)")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "planning_scaling.png")
    print(f"wrote {OUT / 'planning_scaling.png'}")


def curves_figure(ckpt_run):
    plt = mpl()
    run = Path(ckpt_run)
    ev = [json.loads(l) for l in (run / "eval.jsonl").read_text().splitlines()]
    eps = [m for m in map(json.loads, (run / "metrics.jsonl").read_text().splitlines()) if m["type"] == "episode"]
    human = human_baseline()
    fig, ax = plt.subplots(figsize=(9, 4.4))
    f = np.array([e["frames"] for e in eps]) / 1e6
    r = np.array([e["return"] for e in eps])
    edges = np.linspace(0, f.max(), 41)
    idx = np.digitize(f, edges) - 1
    mid = (edges[:-1] + edges[1:]) / 2
    tr = np.array([r[idx == i].mean() if np.any(idx == i) else np.nan for i in range(len(edges) - 1)])
    ax.plot(mid, tr, lw=1.8, color=BLUE, alpha=0.75, label="training episodes (with exploration)")
    x = np.array([e["frames"] for e in ev]) / 1e6
    q1 = np.array([np.percentile(e["returns"], 25) for e in ev])
    q3 = np.array([np.percentile(e["returns"], 75) for e in ev])
    ax.fill_between(x, q1, q3, color=ORANGE, alpha=0.18, lw=0, label="greedy, interquartile range")
    ax.plot(x, [e["mean"] for e in ev], "-o", ms=4.5, lw=2.2, color=ORANGE, label="greedy evaluation, mean of 30")
    ref_lines(ax, human)
    ax.annotate("exploration temperature 1 → 0.5", xy=(1.1, 15), xytext=(0.62, 4.0), fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="->", color=INK, lw=1))
    ax.set(xlabel="environment frames (millions)", ylabel="score per episode", xlim=(0, f.max() * 1.01), ylim=(0, None),
           title="MinAtar Breakout, one run (seed 1)")
    ax.legend(fontsize=9, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "learning_curve.png")
    print(f"wrote {OUT / 'learning_curve.png'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["record", "hero", "planning", "tree", "model", "scaling", "results", "curves", "all"])
    ap.add_argument("--run", default="pretrained/minatar_breakout")
    ap.add_argument("--ckpt-run", default=None, help="run directory with checkpoints/, eval.jsonl and metrics.jsonl")
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--sims", type=int, default=32)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=5000)
    ap.add_argument("--rerecord", action="store_true")
    ap.add_argument("--hero-frames", type=int, default=700)
    ap.add_argument("--plan-start", type=int, default=None)
    ap.add_argument("--plan-frames", type=int, default=90)
    ap.add_argument("--K", type=int, default=10)
    ap.add_argument("--tree-step", type=int, default=96, help="position of the best recorded game used for the tree GIF")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    w = args.what
    needs_data = w in ("record", "hero", "planning", "tree", "model", "all")
    data = load_cache(args) if needs_data else None
    if w in ("hero", "all"):
        hero(data, args.hero_frames)
    if w in ("planning", "all"):
        planning(data, args.plan_start, args.plan_frames)
    if w in ("tree", "all"):
        tree_gif(args.run, data, args.tree_step, args.sims)
    if w in ("scaling", "all"):
        scaling_figure()
    if w in ("results", "all"):
        results_figure()
    if w in ("model", "curves", "all"):
        if not args.ckpt_run:
            raise SystemExit("--ckpt-run is required for 'model' and 'curves' (checkpoints and logs are not in pretrained/)")
        if w in ("curves", "all"):
            curves_figure(args.ckpt_run)
        if w in ("model", "all"):
            model_figure(data, args.ckpt_run, Path(args.ckpt_run) / "eval.jsonl", args.K)


if __name__ == "__main__":
    main()
