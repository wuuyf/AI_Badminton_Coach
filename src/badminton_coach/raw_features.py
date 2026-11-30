"""Attach raw ShuttleSet annotations to the cleaned strokes, and add court zones.

Why: the cleaned dataset (official ShuttleNet preprocessing) merges 18 shot types into 10
and drops columns we need to label attack / defence / transition. Rally filtering and the
train/test split stay EXACTLY the same; we only add columns.

Added per stroke:
  raw_type            original 18-type label (Chinese) and raw_type_en
  hit_height          1 / 2 (inferred from the data: 1 = hit above net height, 2 = below; undocumented)
  aroundhead, backhand
  time                video timestamp of the stroke (hh:mm:ss), used to find it in the match video
  flight_frames       frames until the next stroke (about 30 fps); NaN for the last stroke or outliers
  hit_cx, hit_cy      hit point in court units (same frame as landing)
  hit_depth_m         distance of the hit point from the net (m), hit_zone3 front/mid/rear
  land_depth_m        distance of the landing point from the net (m)
  land_zone3          front / mid / rear   (front < 2.5 m, mid < 4.6 m, rear beyond)
  land_zone6          1-6 as in six-point footwork, seen by the player defending that half:
                      1/2 front right/left, 5/6 mid right/left, 3/4 rear right/left

Court geometry is estimated from the data (court.py): net at y = 467, about 57.5 units per metre.
"Right" assumes the camera-side player (larger y) faces the net with +x on the right.

Output: data/processed/strokes_raw.parquet
        results/analysis/intent_rule_table.csv  (counts to help define the intent rules)
Usage : python -m badminton_coach.raw_features
"""
import ast
from pathlib import Path

import numpy as np
import pandas as pd

from badminton_coach.court import NET_Y, UNITS_PER_M, WIDTH, X0
from badminton_coach.evaluate import load_processed

RAW_DIR = Path("data/raw")
OUT = Path("data/processed/strokes_raw.parquet")
TABLE = Path("results/analysis/intent_rule_table.csv")
FRONT_M, MID_M = 2.5, 4.6
MAX_FLIGHT = 120                      # frames; longer gaps are annotation errors

RAW_TYPE_EN = {
    "發短球": "short service", "發長球": "long service", "放小球": "net shot", "勾球": "cross-court net shot",
    "擋小球": "return net (block)", "推球": "push", "撲球": "rush", "挑球": "lob",
    "防守回挑": "defensive lob", "長球": "clear", "殺球": "smash", "點扣": "wrist smash",
    "切球": "drop", "過度切球": "passive drop", "平球": "drive", "小平球": "driven flight",
    "後場抽平球": "back-court drive", "防守回抽": "defensive drive",
}
RAW_COLS = ["rally", "ball_round", "time", "type", "hit_height", "aroundhead", "backhand", "frame_num", "hit_x", "hit_y"]


def project(H: np.ndarray, x, y):
    p = np.c_[x, y, np.ones(len(x))] @ H.T
    return p[:, 0] / p[:, 2], p[:, 1] / p[:, 2]


def load_raw() -> pd.DataFrame:
    matches = pd.read_csv(RAW_DIR / "match.csv")
    homo = pd.read_csv(RAW_DIR / "homography.csv",
                       converters={"homography_matrix": lambda s: np.array(ast.literal_eval(s))})
    parts = []
    for _, m in matches.iterrows():
        H = homo.loc[homo["id"] == m["id"], "homography_matrix"].to_numpy()[0]
        for f in sorted((RAW_DIR / m["video"]).glob("set*.csv")):
            d = pd.read_csv(f)[RAW_COLS].copy()
            d["set"] = int(f.stem.replace("set", ""))
            d["match_id"] = m["id"]
            d = d.sort_values(["rally", "ball_round"])
            gap = d.groupby("rally")["frame_num"].shift(-1) - d["frame_num"]
            d["flight_frames"] = gap.where((gap > 0) & (gap <= MAX_FLIGHT))
            d["hit_cx"], d["hit_cy"] = project(H, d["hit_x"].to_numpy(), d["hit_y"].to_numpy())
            parts.append(d.drop(columns=["frame_num", "hit_x", "hit_y"]))
    raw = pd.concat(parts, ignore_index=True).rename(columns={"type": "raw_type"})
    raw["ball_round"] = raw["ball_round"].astype(int)
    # 2 strokes are annotated twice in the raw files (both in rallies the cleaner removes)
    return raw.drop_duplicates(["match_id", "set", "rally", "ball_round"])


def depth_zone(depth_m: pd.Series) -> pd.Series:
    return pd.cut(depth_m, [-np.inf, FRONT_M, MID_M, np.inf], labels=["front", "mid", "rear"]).astype(str)


def zone6(x: np.ndarray, y: np.ndarray, zone3: pd.Series) -> np.ndarray:
    centre = X0 + WIDTH / 2
    # defender of the far half (y < net) faces the camera, so their right is -x
    right = np.where(y > NET_Y, x > centre, x < centre)
    base = {"front": (1, 2), "mid": (5, 6), "rear": (3, 4)}
    return np.array([base[z][0] if r else base[z][1] for z, r in zip(zone3, right)])


def build() -> pd.DataFrame:
    df, meta = load_processed()
    df = df.assign(ball_round=df["ball_round"].astype(int), set=df["set"].astype(int))
    keys = ["match_id", "set", "rally", "ball_round"]
    raw = load_raw()
    # the cleaned file may already carry some raw columns (e.g. hit_height): keep the raw version
    df = df.drop(columns=[c for c in raw.columns if c in df.columns and c not in keys])
    out = df.merge(raw, on=keys, how="left", validate="1:1")
    missing = out["raw_type"].isna().sum()
    if missing:
        raise ValueError(f"{missing} strokes could not be matched to the raw annotations")

    out["raw_type_en"] = out["raw_type"].map(RAW_TYPE_EN)
    lx = out["landing_x"] * meta["coord_std"]["x"] + meta["coord_mean"]["x"]
    ly = out["landing_y"] * meta["coord_std"]["y"] + meta["coord_mean"]["y"]
    out["land_depth_m"] = (ly - NET_Y).abs() / UNITS_PER_M
    out["land_zone3"] = depth_zone(out["land_depth_m"])
    out["land_zone6"] = zone6(lx.to_numpy(), ly.to_numpy(), out["land_zone3"])
    out["hit_depth_m"] = (out["hit_cy"] - NET_Y).abs() / UNITS_PER_M
    out["hit_zone3"] = depth_zone(out["hit_depth_m"])
    return out


def rule_table(df: pd.DataFrame) -> pd.DataFrame:
    """Counts and median flight time for every raw type x hit height x hit zone (services excluded)."""
    d = df[~df["raw_type"].isin(["發短球", "發長球"])]
    t = (d.groupby(["raw_type", "raw_type_en", "hit_height", "hit_zone3"], observed=True)
           .agg(n=("rally_id", "size"), median_flight_frames=("flight_frames", "median"),
                share_landing_rear=("land_zone3", lambda z: (z == "rear").mean()))
           .reset_index())
    t["share_of_type"] = t["n"] / t.groupby("raw_type")["n"].transform("sum")
    return t.round(3).sort_values(["raw_type", "n"], ascending=[True, False])


def main() -> None:
    df = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(f"Saved {OUT}: {len(df)} strokes, all matched to raw annotations")
    print("\nLanding zones (3):", df["land_zone3"].value_counts().to_dict())
    print("Landing zones (6):", df["land_zone6"].value_counts().sort_index().to_dict())

    t = rule_table(df)
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(TABLE, index=False, encoding="utf-8-sig")       # utf-8-sig: opens correctly in Excel
    print(f"\nSaved {TABLE} ({len(t)} rows). Per raw type:")
    print(df.groupby("raw_type_en")["flight_frames"].median().sort_values().round(0).to_string())


if __name__ == "__main__":
    main()
