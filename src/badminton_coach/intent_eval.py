"""Evaluation for the main task: next-stroke INTENT and landing ZONE.

Task (same rallies and split as before): given strokes 1-5 of a test rally, predict stroke 6:
  intent  attack / defence / transition        -> accuracy, macro-F1
  landing (x, y)                               -> error in metres,
                                                  zone accuracy: front/mid/rear and six-point (1-6)
Also scored when available: the 10 merged shot types (comparison with the earlier table).

Includes two baselines and a sanity check of the intent rules:
  python -m badminton_coach.intent_eval --check       # does attack lead to defence?
  python -m badminton_coach.intent_eval --baselines   # most-frequent and Markov
  python -m badminton_coach.intent_eval               # print the results table
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from badminton_coach.court import NET_Y, UNITS_PER_M
from badminton_coach.evaluate import side_sign
from badminton_coach.raw_features import RAW_TYPE_EN, depth_zone, zone6

DATA = Path("data/processed/strokes_intent.parquet")
RESULTS = Path("results/metrics_intent.csv")
ENCODE_LENGTH = 5
INTENTS = ["attack", "defence", "transition"]
INTENT_ID = {k: i for i, k in enumerate(INTENTS)}
RAW_TYPES = list(RAW_TYPE_EN)                       # 18 raw types; id = index + 1, 0 = padding
RAW_ID = {t: i + 1 for i, t in enumerate(RAW_TYPES)}
COORD_MEAN = {"x": 175.0, "y": 467.0}
COORD_STD = {"x": 82.0, "y": 192.0}


def load() -> pd.DataFrame:
    df = pd.read_parquet(DATA)
    df["raw_id"] = df["raw_type"].map(RAW_ID)
    df["intent_id"] = df["intent"].map(INTENT_ID).fillna(-1).astype(int)   # services -> -1
    df["hit_high"] = (df["hit_height"] == 1).astype(np.float32)
    return df.sort_values(["match_id", "rally_id", "ball_round"], kind="stable").reset_index(drop=True)


def to_court(x, y):
    return (np.asarray(x) * COORD_STD["x"] + COORD_MEAN["x"],
            np.asarray(y) * COORD_STD["y"] + COORD_MEAN["y"])


def zones_from_xy(x_std, y_std):
    cx, cy = to_court(x_std, y_std)
    z3 = depth_zone(pd.Series(np.abs(cy - NET_Y) / UNITS_PER_M))
    return z3.to_numpy(), zone6(cx, cy, z3)


def next_table(df: pd.DataFrame, split: str, k: int = ENCODE_LENGTH) -> pd.DataFrame:
    """One row per rally with more than k strokes; context lists of length k, target = stroke k+1."""
    rows = []
    for rid, r in df[df["split"] == split].groupby("rally_id", sort=False):
        if len(r) <= k:
            continue
        c, t = r.iloc[:k], r.iloc[k]
        rows.append({
            "rally_id": rid, "match_id": r["match_id"].iloc[0],
            "ctx_raw": c["raw_id"].tolist(), "ctx_type": c["type_id"].tolist(),
            "ctx_player": c["player_id"].tolist(), "ctx_high": c["hit_high"].tolist(),
            "ctx_x": c["landing_x"].tolist(), "ctx_y": c["landing_y"].tolist(),
            "ctx_intent": c["intent"].tolist(),
            "target_player": int(t["player_id"]), "target_intent": int(t["intent_id"]),
            "target_type": int(t["type_id"]), "target_raw": int(t["raw_id"]),
            "target_x": float(t["landing_x"]), "target_y": float(t["landing_y"]),
            "target_zone3": t["land_zone3"], "target_zone6": int(t["land_zone6"]),
        })
    return pd.DataFrame(rows)


ZONE3_OF_6 = {1: "front", 2: "front", 5: "mid", 6: "mid", 3: "rear", 4: "rear"}


def zones_from_probs(zone_probs):
    """zone_probs: (n, 6) over zones 1-6. Depth = most likely of front/mid/rear (summed)."""
    p = np.asarray(zone_probs)
    z6 = p.argmax(1) + 1
    depth = np.stack([p[:, 0] + p[:, 1], p[:, 4] + p[:, 5], p[:, 2] + p[:, 3]], 1)
    z3 = np.array(["front", "mid", "rear"])[depth.argmax(1)]
    return z3, z6


def score(model: str, intent_probs, xy, table: pd.DataFrame, seed=None,
          type_probs=None, zone_probs=None, note: str = "") -> dict:
    """Zones come from zone_probs when given (zone head), otherwise from the predicted point."""
    y = table["target_intent"].to_numpy()
    pred = np.asarray(intent_probs).argmax(1)
    z3, z6 = zones_from_probs(zone_probs) if zone_probs is not None else zones_from_xy(xy[:, 0], xy[:, 1])
    dx = (xy[:, 0] - table["target_x"].to_numpy()) * COORD_STD["x"]
    dy = (xy[:, 1] - table["target_y"].to_numpy()) * COORD_STD["y"]
    res = {
        "model": model, "seed": seed, "n": len(table),
        "intent_acc": accuracy_score(y, pred),
        "intent_macro_f1": f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0),
        "zone3_acc": float(np.mean(z3 == table["target_zone3"].to_numpy())),
        "zone6_acc": float(np.mean(z6 == table["target_zone6"].to_numpy())),
        "landing_error_m": float(np.mean(np.hypot(dx, dy)) / UNITS_PER_M),
        "type10_acc": np.nan, "note": note,
    }
    if type_probs is not None:
        tp = np.asarray(type_probs, dtype=float).copy()
        tp[:, 0] = -np.inf
        res["type10_acc"] = float(np.mean(tp.argmax(1) == table["target_type"].to_numpy()))
    return res


def save(res: dict) -> None:
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame([res])
    if RESULTS.exists():
        old = pd.read_csv(RESULTS)
        same = (old["model"] == res["model"]) & (old["seed"].fillna(-1) == (res["seed"] if res["seed"] is not None else -1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            new = pd.concat([old[~same], new], ignore_index=True)
    new.to_csv(RESULTS, index=False)


def print_results() -> None:
    df = pd.read_csv(RESULTS)
    cols = ["intent_acc", "intent_macro_f1", "zone3_acc", "zone6_acc", "landing_error_m", "type10_acc"]
    print(df.groupby("model", sort=False)[cols].agg(["mean", "std"]).round(3).to_string(na_rep="-"))


# ---------------------------------------------------------------- baselines
def train_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """(previous raw type, next intent, next canonical landing) for strokes t >= 3 in train."""
    tr = df[df["split"] == "train"].copy()
    g = tr.groupby("rally_id", sort=False)
    tr["prev_raw"] = g["raw_id"].shift(1)
    tr["y2"] = g["landing_y"].shift(2)
    tr = tr.dropna(subset=["prev_raw", "y2"])
    tr = tr[tr["intent_id"] >= 0]
    s = side_sign(tr["y2"].to_numpy())
    return pd.DataFrame({"prev_raw": tr["prev_raw"].astype(int).to_numpy(), "intent": tr["intent_id"].to_numpy(),
                         "cx": tr["landing_x"].to_numpy() * s, "cy": tr["landing_y"].to_numpy() * s})


def fit_markov(df: pd.DataFrame):
    """P(next intent | previous raw shot) with add-one smoothing, plus mean canonical landing."""
    pairs = train_pairs(df)
    trans = np.ones((len(RAW_TYPES) + 1, 3))
    np.add.at(trans, (pairs["prev_raw"], pairs["intent"]), 1)
    trans /= trans.sum(1, keepdims=True)
    mean_xy = pairs.groupby("prev_raw")[["cx", "cy"]].mean()
    return trans, mean_xy, pairs[["cx", "cy"]].mean().to_numpy()


def markov_predict(markov, table: pd.DataFrame):
    trans, mean_xy, overall = markov
    s = side_sign([y[-2] for y in table["ctx_y"]])
    prev = np.array([c[-1] for c in table["ctx_raw"]])
    xy = np.array([mean_xy.loc[p].to_numpy() if p in mean_xy.index else overall for p in prev]) * s[:, None]
    return trans[prev], xy


def baselines(df: pd.DataFrame) -> None:
    pairs = train_pairs(df)
    test = next_table(df, "test")
    s = side_sign([y[-2] for y in test["ctx_y"]])

    freq = np.bincount(pairs["intent"], minlength=3) / len(pairs)
    xy = np.outer(s, pairs[["cx", "cy"]].mean().to_numpy())
    save(score("Most-frequent", np.tile(freq, (len(test), 1)), xy, test))

    probs, xy = markov_predict(fit_markov(df), test)
    save(score("Markov (last raw shot)", probs, xy, test))
    print(f"Train pairs: {len(pairs)}  Test samples: {len(test)}\n")
    print_results()


# ---------------------------------------------------------------- sanity check of the rules
def check(df: pd.DataFrame) -> None:
    """If the rules capture initiative, an attack should push the opponent into defence."""
    d = df.copy()
    d["next_intent"] = d.groupby("rally_id", sort=False)["intent"].shift(-1)
    d = d[(d["intent"] != "service") & d["next_intent"].notna()]
    t = pd.crosstab(d["intent"], d["next_intent"], normalize="index").round(3)
    print("Opponent's next intent (rows = this stroke's intent):")
    print(t.to_string())

    last = df.groupby("rally_id").tail(1)
    won = last[last["intent"] != "service"]
    if "getpoint_player" in won.columns:
        print("\nRally-ending strokes by intent:", won["intent"].value_counts().to_dict())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--baselines", action="store_true")
    args = ap.parse_args()
    if args.check:
        check(load())
    elif args.baselines:
        baselines(load())
    else:
        print_results()


if __name__ == "__main__":
    main()
