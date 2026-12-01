"""Multi-task GRU: from the strokes so far, predict the next stroke's
  (1) intent  attack / defence / transition   (main task)
  (2) 10 merged shot types                   (comparison with the earlier table)
  (3) landing zone 1-6 (six-point footwork)  (zone accuracy; front/mid/rear derived from it)
  (4) landing point (x, y)                    (drawn in the demo; landing error)
The zone is predicted directly by its own head: deriving zones from a regressed point
pulls predictions towards mid-court (the average), which hurt front/rear accuracy.

Inputs per stroke (--features):
  type             raw shot type (18) + hit height
  type+loc         + landing coordinates
  type+loc+player  + who hits each stroke, and who hits next
No intent labels or flight times are used as inputs (the intent of the last observed stroke
can depend on a flight time that is only known once the next stroke is played).

Training: every position of every training rally; validation: last 10% of training rallies
per match (early stopping); test: strokes 1-5 -> stroke 6 (intent_eval.py).

Usage:
  python -m badminton_coach.multitask --features type+loc+player --seeds 42 43 44
"""
import argparse
import copy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from badminton_coach import intent_eval as ie
from badminton_coach.evaluate import side_sign
from badminton_coach.gru_model import split_validation

FIG_DIR = Path("results/figures")
MODEL_DIR = Path("model")
NAMES = {"type": "GRU-MT (type)", "type+loc": "GRU-MT (+loc)", "type+loc+player": "GRU-MT (+loc+player)"}
N_RAW = len(ie.RAW_TYPES) + 1
N_TYPE10 = 11


def rally_tensors(df: pd.DataFrame, split: str) -> dict:
    rallies = [r for _, r in df[df["split"] == split].groupby("rally_id", sort=False) if len(r) >= 2]
    L, N = max(len(r) for r in rallies) - 1, len(rallies)
    a = {k: np.zeros((N, L), dtype=np.int64) for k in ["raw", "player", "next_player", "tgt_type"]}
    a["tgt_intent"] = np.full((N, L), -100, dtype=np.int64)               # -100 = ignored
    a["tgt_zone"] = np.full((N, L), -100, dtype=np.int64)
    a.update({k: np.zeros((N, L), dtype=np.float32) for k in ["high", "x", "y", "tgt_cx", "tgt_cy", "xy_mask"]})
    for i, r in enumerate(rallies):
        n = len(r) - 1
        raw, p, h = r["raw_id"].to_numpy(), r["player_id"].to_numpy(), r["hit_high"].to_numpy()
        x, y = r["landing_x"].to_numpy(), r["landing_y"].to_numpy()
        it, tt = r["intent_id"].to_numpy(), r["type_id"].to_numpy()
        zz = r["land_zone6"].to_numpy().astype(np.int64) - 1                # zones 1-6 -> 0-5
        a["raw"][i, :n], a["player"][i, :n], a["high"][i, :n] = raw[:-1], p[:-1], h[:-1]
        a["x"][i, :n], a["y"][i, :n] = x[:-1], y[:-1]
        a["next_player"][i, :n], a["tgt_type"][i, :n] = p[1:], tt[1:]
        a["tgt_intent"][i, :n] = np.where(it[1:] >= 0, it[1:], -100)
        a["tgt_zone"][i, :n] = zz[1:]
        for j in range(1, n):                                            # canonical landing, strokes >= 3
            s = side_sign([y[j - 1]])[0]
            a["tgt_cx"][i, j], a["tgt_cy"][i, j], a["xy_mask"][i, j] = x[j + 1] * s, y[j + 1] * s, 1.0
    return {k: torch.from_numpy(v) for k, v in a.items()}


def test_tensors(t: pd.DataFrame) -> dict:
    d = {"raw": np.stack(t["ctx_raw"]), "player": np.stack(t["ctx_player"]),
         "high": np.stack(t["ctx_high"]).astype(np.float32),
         "x": np.stack(t["ctx_x"]).astype(np.float32), "y": np.stack(t["ctx_y"]).astype(np.float32)}
    nxt = np.zeros_like(d["player"])
    nxt[:, :-1], nxt[:, -1] = d["player"][:, 1:], t["target_player"].to_numpy()
    d["next_player"] = nxt
    return {k: torch.from_numpy(v) for k, v in d.items()}


class MultiTaskGRU(nn.Module):
    def __init__(self, n_players: int, use_loc: bool, use_player: bool,
                 emb: int = 32, hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        self.use_loc, self.use_player = use_loc, use_player
        self.raw_emb = nn.Embedding(N_RAW, emb, padding_idx=0)
        in_dim = emb + 1                                                  # + hit height
        if use_loc:
            self.loc = nn.Linear(2, 16)
            in_dim += 16
        if use_player:
            self.player_emb = nn.Embedding(n_players, 16, padding_idx=0)
            in_dim += 16
        self.gru = nn.GRU(in_dim, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        head = hidden + (16 if use_player else 0)
        self.intent_head = nn.Linear(head, 3)
        self.type_head = nn.Linear(head, N_TYPE10)
        self.zone_head = nn.Linear(head, 6)
        self.xy_head = nn.Linear(head, 2)

    def forward(self, b):
        parts = [self.raw_emb(b["raw"]), b["high"].unsqueeze(-1)]
        if self.use_loc:
            parts.append(torch.relu(self.loc(torch.stack([b["x"], b["y"]], -1))))
        if self.use_player:
            parts.append(self.player_emb(b["player"]))
        h, _ = self.gru(self.drop(torch.cat(parts, -1)))
        h = self.drop(h)
        if self.use_player:
            h = torch.cat([h, self.player_emb(b["next_player"])], -1)
        return self.intent_head(h), self.type_head(h), self.zone_head(h), self.xy_head(h)


def loss_fn(model, b):
    li, lt, lz, xy = model(b)
    ce_i = nn.functional.cross_entropy(li.reshape(-1, 3), b["tgt_intent"].reshape(-1), ignore_index=-100)
    ce_z = nn.functional.cross_entropy(lz.reshape(-1, 6), b["tgt_zone"].reshape(-1), ignore_index=-100)
    m = b["tgt_type"] > 0
    ce_t = nn.functional.cross_entropy(lt[m], b["tgt_type"][m])
    w = b["xy_mask"]
    se = ((xy[..., 0] - b["tgt_cx"]) ** 2 + (xy[..., 1] - b["tgt_cy"]) ** 2) * w
    return ce_i + ce_t + ce_z + se.sum() / w.sum().clamp(min=1)


def train_one(features, seed, train, val, n_players, epochs=200, patience=15, lr=1e-3, bs=64):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = MultiTaskGRU(n_players, "loc" in features, "player" in features)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist, best, best_state, wait = {"train": [], "val": []}, float("inf"), None, 0
    n = len(train["raw"])
    for _ in range(epochs):
        model.train()
        tot, nb = 0.0, 0
        for idx in torch.randperm(n, generator=gen).split(bs):
            b = {k: v[idx] for k, v in train.items()}
            opt.zero_grad()
            loss = loss_fn(model, b)
            loss.backward()
            opt.step()
            tot, nb = tot + loss.item(), nb + 1
        model.eval()
        with torch.no_grad():
            v = loss_fn(model, val).item()
        hist["train"].append(tot / nb)
        hist["val"].append(v)
        if v < best - 1e-4:
            best, best_state, wait = v, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, hist


def predict(model, table: pd.DataFrame):
    model.eval()
    with torch.no_grad():
        li, lt, lz, xy = model(test_tensors(table))
    s = side_sign([y[-2] for y in table["ctx_y"]])
    return (torch.softmax(li[:, -1], -1).numpy(), torch.softmax(lt[:, -1], -1).numpy(),
            torch.softmax(lz[:, -1], -1).numpy(), xy[:, -1].numpy() * s[:, None])


def plot(hist, title, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    best = int(np.argmin(hist["val"]))
    plt.figure(figsize=(7, 4))
    plt.plot(hist["train"], label="train")
    plt.plot(hist["val"], label="validation")
    plt.axvline(best, ls="--", c="grey", label=f"best epoch {best + 1}")
    plt.xlabel("epoch"), plt.ylabel("loss (intent + type + zone CE, landing MSE)"), plt.title(title)
    plt.legend(), plt.tight_layout(), plt.savefig(path, dpi=150), plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", choices=list(NAMES), default="type+loc+player")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = ap.parse_args()

    df = split_validation(ie.load())
    n_players = int(df["player_id"].max()) + 1
    train, val = rally_tensors(df, "train"), rally_tensors(df, "val")
    test = ie.next_table(df, "test")
    print(f"Rallies  train: {len(train['raw'])}  val: {len(val['raw'])}  test samples: {len(test)}")

    name = NAMES[args.features]
    for seed in args.seeds:
        model, hist = train_one(args.features, seed, train, val, n_players)
        tag = f"gru_mt_{args.features.replace('+', '_')}_seed{seed}"
        plot(hist, f"{name}, seed {seed}", FIG_DIR / f"{tag}.png")
        MODEL_DIR.mkdir(exist_ok=True)
        torch.save(model.state_dict(), MODEL_DIR / f"{tag}.pt")
        pi, pt, pz, xy = predict(model, test)
        best = int(np.argmin(hist["val"])) + 1
        ie.save(ie.score(name, pi, xy, test, seed=seed, type_probs=pt, zone_probs=pz, note=f"best epoch {best}"))
        print(f"  seed {seed}: stopped after {len(hist['val'])} epochs, best {best}")
    print()
    ie.print_results()


if __name__ == "__main__":
    main()
