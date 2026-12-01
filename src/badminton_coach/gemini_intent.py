"""LLM baseline for the main task: Gemini predicts stroke 6's intent and landing zone.

Two settings (same 336 test rallies, same metrics as intent_eval.py):
  zero-shot       Gemini sees strokes 1-5 only
  --with-stats    + habit statistics of the next hitter, computed from TRAINING rallies only

Strokes are described in words a coach would use (shot name, contact above/below the net,
landing zone), since Gemini handled raw coordinates poorly in the 10-class experiment.
Gemini answers a zone (1-6); it is scored at that zone's average landing point.
Answers are cached (results/advice_cache.json): re-running costs no requests.

Usage:
  python -m badminton_coach.gemini_intent --dry-run
  python -m badminton_coach.gemini_intent                 # about 12 requests
  python -m badminton_coach.gemini_intent --with-stats    # about 12 requests
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

from badminton_coach import intent_eval as ie
from badminton_coach import llm_client
from badminton_coach.evaluate import side_sign

MODEL = "gemini-3.6-flash"
BATCH_SIZE = 30
SECONDS_BETWEEN_CALLS = 13
ZONE_NAME = {1: "front right", 2: "front left", 5: "mid right", 6: "mid left", 3: "rear right", 4: "rear left"}

INSTRUCTIONS = """You are a badminton singles analyst. For each rally below you see the first {k} strokes.
Predict stroke {k1}: its tactical intent and where it will land.

Intent of a stroke:
- attack: takes the initiative (smash, rush, push, drive, active drop, tight net shot taken above the tape, flat attacking clear)
- defence: under pressure (blocking or lifting a smash, defensive drive, lob from the net)
- transition: neutral rally shot (high clear, passive drop, net shot from below the tape)

Landing zones, from the view of the player who must return the shot (six-point footwork):
1 front right, 2 front left, 5 mid right, 6 mid left, 3 rear right, 4 rear left.
{stats_note}
For each rally return JSON: {{"id": ..., "intent": {{"attack": p, "defence": p, "transition": p}}, "zone": 1-6}}
Probabilities sum to 1. Answer with a JSON list only, one object per rally, same ids.

Rallies:
{rallies}"""


def player_intent_stats(df: pd.DataFrame) -> dict:
    """Per player (training rallies): own intent mix, and reply intent after each opponent intent."""
    tr = df[df["split"] == "train"].copy()
    tr["prev_intent"] = tr.groupby("rally_id", sort=False)["intent"].shift(1)
    tr = tr[tr["intent"] != "service"]
    out = {}
    for p, g in tr.groupby("player"):
        mix = g["intent"].value_counts(normalize=True).round(2).to_dict()
        after = {}
        for prev, h in g.dropna(subset=["prev_intent"]).groupby("prev_intent"):
            if prev != "service" and len(h) >= 10:
                after[prev] = h["intent"].value_counts(normalize=True).round(2).to_dict()
        zones = g["land_zone6"].value_counts(normalize=True).round(2).sort_index().to_dict()
        out[p] = {"n_strokes": len(g), "intent_mix": mix, "after_opponent": after, "landing_zones": zones}
    return out


def describe(row, id2player, raw_en, zone6_of) -> dict:
    strokes = [{"stroke": i + 1, "hitter": id2player[p], "shot": raw_en[r],
                "contact": "above net height" if h == 1 else "below net height",
                "landed": ZONE_NAME[z]}
               for i, (r, p, h, z) in enumerate(zip(row["ctx_raw"], row["ctx_player"], row["ctx_high"], zone6_of))]
    return {"id": int(row["rally_id"]), "strokes": strokes, "next_hitter": id2player[row["target_player"]]}


def build_prompt(batch, df, stats, k) -> str:
    id2player = dict(zip(df["player_id"], df["player"]))
    raw_en = {ie.RAW_ID[t]: en for t, en in ie.RAW_TYPE_EN.items()}
    rallies = []
    for _, r in batch.iterrows():
        _, z6 = ie.zones_from_xy(np.array(r["ctx_x"]), np.array(r["ctx_y"]))
        item = describe(r, id2player, raw_en, z6)
        if stats is not None:
            item["next_hitter_habits"] = stats[item["next_hitter"]]
        rallies.append(item)
    note = ("\n'next_hitter_habits' summarises the next hitter's past rallies (intent mix, "
            "intent after each opponent intent, landing zones). Use it.\n") if stats is not None else ""
    return INSTRUCTIONS.format(k=k, k1=k + 1, stats_note=note, rallies=json.dumps(rallies, ensure_ascii=False))


def zone_centres(df: pd.DataFrame) -> dict:
    """Average standardised landing point per (zone6, half) in training data."""
    tr = df[(df["split"] == "train") & (df["intent"] != "service")].copy()
    tr["half"] = np.sign(tr["landing_y"]).replace(0, 1)
    return {(int(z), int(h)): g[["landing_x", "landing_y"]].mean().to_numpy()
            for (z, h), g in tr.groupby(["land_zone6", "half"])}


def parse(text, batch, index, probs, zones):
    answered = 0
    for item in json.loads(text):
        i = index.get(int(item.get("id", -1)))
        if i is None:
            continue
        p = item.get("intent", {})
        v = np.array([float(p.get(c, 0) or 0) for c in ie.INTENTS])
        if v.sum() > 0:
            probs[i] = v / v.sum()
            answered += 1
        z = item.get("zone")
        if z in ZONE_NAME:
            zones[i] = int(z)
    return len(batch) - answered


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-stats", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--model", default=MODEL)
    args = ap.parse_args()

    df = ie.load()
    test = ie.next_table(df, "test").reset_index(drop=True)
    stats = player_intent_stats(df) if args.with_stats else None
    batches = [test.iloc[i:i + BATCH_SIZE] for i in range(0, len(test), BATCH_SIZE)]
    if args.dry_run:
        print(build_prompt(batches[0].head(2), df, stats, ie.ENCODE_LENGTH))
        print(f"\n{len(test)} rallies -> {len(batches)} requests")
        return

    probs = np.full((len(test), 3), 1 / 3)
    zones = np.full(len(test), 5)                       # unanswered -> mid court
    index = {int(r): i for i, r in enumerate(test["rally_id"])}
    missing = 0
    for b, batch in enumerate(batches, 1):
        before = len(llm_client._load_cache())
        text = llm_client.generate(build_prompt(batch, df, stats, ie.ENCODE_LENGTH), model=args.model, json_mode=True)
        missing += parse(text, batch, index, probs, zones)
        print(f"batch {b}/{len(batches)} done")
        if len(llm_client._load_cache()) > before and b < len(batches):
            time.sleep(SECONDS_BETWEEN_CALLS)

    centres = zone_centres(df)
    half = side_sign([y[-2] for y in test["ctx_y"]]).astype(int)
    xy = np.array([centres[(z, h)] for z, h in zip(zones, half)])
    label = "+ player stats" if args.with_stats else "zero-shot"
    print(f"Unanswered rallies: {missing}")
    ie.save(ie.score(f"Gemini ({args.model}, {label})", probs, xy, test, note=f"unanswered={missing}"))
    ie.print_results()


if __name__ == "__main__":
    main()
