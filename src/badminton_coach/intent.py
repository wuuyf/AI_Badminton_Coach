"""Label every stroke as attack / defence / transition, and validate the rules by hand.

Rules (defined by the author, a former competitive singles player):
  attack     : smash, wrist smash, rush, push, drive, driven flight, drop (active),
               net shot / cross-court net shot hit ABOVE net height (hit_height = 1),
               clear with flight time <= CLEAR_FAST_FRAMES (flat, attacking clear)
  defence    : return net (block), defensive lob, defensive drive, lob
  transition : passive drop, back-court drive,
               net shot / cross-court net shot hit BELOW net height,
               clear with a longer flight time (high clear)
  service    : short / long service (never a prediction target after stroke 1)

Shot names, hit height and timestamps come from the raw ShuttleSet annotations (raw_features.py).
hit_height 1 / 2 is undocumented; from the data, 1 = contact above net height, 2 = below.

The rules are checked against the data with: python -m badminton_coach.intent_eval --check

Usage:
  python -m badminton_coach.intent        # add labels, print the class balance
"""
from pathlib import Path

import pandas as pd

IN = Path("data/processed/strokes_raw.parquet")
OUT = Path("data/processed/strokes_intent.parquet")

CLEAR_FAST_FRAMES = 25                           # about 0.8 s at 30 fps: fastest ~10% of clears
INTENTS = ["attack", "defence", "transition"]

ATTACK = {"殺球", "點扣", "撲球", "推球", "平球", "小平球", "切球"}
DEFENCE = {"擋小球", "防守回挑", "防守回抽", "挑球"}
TRANSITION = {"過度切球", "後場抽平球"}
NET = {"放小球", "勾球"}                         # depends on hit height
SERVICE = {"發短球", "發長球"}


def label(row) -> str:
    t = row["raw_type"]
    if t in SERVICE:
        return "service"
    if t in ATTACK:
        return "attack"
    if t in DEFENCE:
        return "defence"
    if t in TRANSITION:
        return "transition"
    if t in NET:
        return "attack" if row["hit_height"] == 1 else "transition"
    if t == "長球":
        fast = pd.notna(row["flight_frames"]) and row["flight_frames"] <= CLEAR_FAST_FRAMES
        return "attack" if fast else "transition"
    raise ValueError(f"No rule for shot type {t}")


def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(intent=df.apply(label, axis=1))


def summarize(df: pd.DataFrame) -> None:
    play = df[df["intent"] != "service"]
    print("Class balance (services excluded):")
    print(play["intent"].value_counts(normalize=True).round(3).to_string())
    print("\nIntent by raw shot type:")
    print(pd.crosstab(play["raw_type_en"], play["intent"]).to_string())
    tgt = df[(df["split"] == "test") & (df["ball_round"] == 6)]
    print("\nTest targets (stroke 6):", tgt["intent"].value_counts().to_dict())


def main() -> None:
    df = add_labels(pd.read_parquet(IN))
    df.to_parquet(OUT, index=False)
    print(f"Saved {OUT}\n")
    summarize(df)


if __name__ == "__main__":
    main()
