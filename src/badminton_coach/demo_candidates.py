"""Help pick rallies for the demo: how often GRU-MT is right in each test rally of a match.

For every test rally of the match and every point k >= 2 (strokes 1..k seen, predict k+1),
the model's intent and six-point-zone predictions are compared with what really happened.

Usage:
  python -m badminton_coach.demo_candidates --match 1
Output: printed table + results/analysis/demo_candidates_match<id>.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from badminton_coach import intent_eval as ie
from badminton_coach.multitask import MultiTaskGRU, predict as mt_predict

MODEL_PATH = Path("model/gru_mt_type_loc_player_seed42.pt")
OUT_DIR = Path("results/analysis")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", type=int, required=True)
    args = ap.parse_args()

    df = ie.load()
    model = MultiTaskGRU(int(df["player_id"].max()) + 1, use_loc=True, use_player=True)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()

    test = df[(df["match_id"] == args.match) & (df["split"] == "test")]
    rows = []
    for rid, r in test.groupby("rally_id", sort=False):
        n = len(r)
        if n < 3:
            continue
        ok_int, ok_zone, misses = [], [], []
        for k in range(2, n):
            t = ie.next_table(r, "test", k=k)
            if t["target_intent"].iloc[0] < 0:
                continue
            pi, _, pz, _ = mt_predict(model, t)
            good_i = int(pi[0].argmax()) == int(t["target_intent"].iloc[0])
            good_z = int(pz[0].argmax()) + 1 == int(t["target_zone6"].iloc[0])
            ok_int.append(good_i)
            ok_zone.append(good_z)
            if not good_i:
                misses.append(k + 1)
        rows.append({"rally_id": rid, "set": int(r["set"].iloc[0]), "rally": int(r["rally"].iloc[0]),
                     "strokes": n, "predictions": len(ok_int),
                     "intent_correct": f"{np.mean(ok_int):.0%}", "zone_correct": f"{np.mean(ok_zone):.0%}",
                     "intent_misses_at_stroke": " ".join(map(str, misses[:8])),
                     "_i": np.mean(ok_int)})
    out = pd.DataFrame(rows).sort_values(["_i", "strokes"], ascending=[False, False])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"demo_candidates_match{args.match}.csv"
    out.drop(columns="_i").to_csv(path, index=False)

    show = out.drop(columns=["_i", "rally_id"])
    print(f"Test rallies in match {args.match}: {len(out)}  (sorted by intent accuracy)\n")
    print(show.to_string(index=False))
    long = out[out["strokes"] >= 15]
    print("\nSuggestions:")
    print("  mostly right :", *out[out["predictions"] >= 6].head(3)[["set", "rally"]].astype(str).agg("-".join, axis=1))
    print("  mostly wrong :", *out[out["predictions"] >= 6].tail(3)[["set", "rally"]].astype(str).agg("-".join, axis=1))
    if len(long):
        print("  long rallies :", *long.sort_values("strokes", ascending=False).head(3)[["set", "rally"]]
              .astype(str).agg("-".join, axis=1))
    print("  (set-rally, e.g. 3-19 = set 3, rally 19)")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
