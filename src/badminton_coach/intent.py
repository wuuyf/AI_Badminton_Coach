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

Usage:
  python -m badminton_coach.intent                     # add labels, print the class balance
  python -m badminton_coach.intent --make-sample 10    # blind sample (4 groups x 10) to check in the videos
  python -m badminton_coach.intent --score             # agreement between your labels and the rules
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

IN = Path("data/processed/strokes_raw.parquet")
OUT = Path("data/processed/strokes_intent.parquet")
MATCH_CSV = Path("data/raw/match.csv")
VAL_DIR = Path("results/validation")
SAMPLE = VAL_DIR / "intent_label_sample.csv"     # you fill in this one
KEY = VAL_DIR / "intent_label_key.csv"           # rule labels: do NOT open before labelling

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


def video_link(url: str, hhmmss: str, lead_s: int = 2) -> str:
    h, m, sec = (int(x) for x in str(hhmmss).split(":"))
    t = max(0, h * 3600 + m * 60 + sec - lead_s)
    return f"{url}{'&' if '?' in url else '?'}t={t}s"


# Only the rules that rely on a threshold or on the undocumented hit_height need checking;
# all other rules follow the annotators' own shot names.
GROUPS = {
    "clear_fast": ("長球 clear", "Flat / attacking clear (attack) or high clear (transition)?"),
    "clear_slow": ("長球 clear", "Flat / attacking clear (attack) or high clear (transition)?"),
    "net_high": ("放小球/勾球 net shot", "Taken early above the net tape, e.g. tight spin net / net kill attempt "
                 "(attack), or played from below the tape (transition)?"),
    "net_low": ("放小球/勾球 net shot", "Taken early above the net tape, e.g. tight spin net / net kill attempt "
                "(attack), or played from below the tape (transition)?"),
}


def group_of(row) -> str | None:
    if row["raw_type"] == "長球":
        return "clear_fast" if row["intent"] == "attack" else "clear_slow"
    if row["raw_type"] in NET:
        return "net_high" if row["hit_height"] == 1 else "net_low"
    return None


def make_sample(df: pd.DataFrame, per_group: int = 10, seed: int = 0) -> None:
    """Blind sample of the threshold-based rules only: 4 groups x per_group strokes."""
    if SAMPLE.exists():
        raise FileExistsError(f"{SAMPLE} already exists; delete it first if you really want a new sample")
    urls = pd.read_csv(MATCH_CSV).set_index("id")["url"]
    ok = df["match_id"].isin(urls.dropna().index) & df["time"].notna()   # one match has no video link
    d = df[ok].copy()
    d["group"] = d.apply(group_of, axis=1)
    d = d.dropna(subset=["group"])
    s = (d.groupby("group").sample(n=per_group, random_state=seed)
           .sample(frac=1, random_state=seed).reset_index(drop=True))
    s["sample_id"] = np.arange(1, len(s) + 1)

    # the hitter stands on the half opposite to where the shot lands;
    # larger court y = the half nearer the camera = bottom of the screen
    land_y = s["landing_y"] * 192.0 + 467.0
    s["hitter_position"] = np.where(land_y < 467.0, "bottom of screen", "top of screen")
    s["shot"] = s["group"].map(lambda g: GROUPS[g][0])
    s["question"] = s["group"].map(lambda g: GROUPS[g][1])
    s["video_link"] = [video_link(urls[m], t) for m, t in zip(s["match_id"], s["time"])]

    VAL_DIR.mkdir(parents=True, exist_ok=True)
    s[["sample_id", "video_link", "time", "shot", "hitter_position", "question"]].assign(
        your_label="", note="").to_csv(SAMPLE, index=False, encoding="utf-8-sig")
    s[["sample_id", "group", "raw_type", "raw_type_en", "hit_height", "flight_frames", "intent"]].to_csv(
        KEY, index=False, encoding="utf-8-sig")
    print(f"Saved {SAMPLE} ({len(s)} strokes). Fill 'your_label' with attack or transition.")
    print(f"Saved {KEY} (rule labels; keep it closed until you finish).")


def score() -> None:
    mine = pd.read_csv(SAMPLE)
    key = pd.read_csv(KEY)
    d = mine.merge(key, on="sample_id")
    d["your_label"] = d["your_label"].astype(str).str.strip().str.lower().replace({"defense": "defence"})
    d = d[d["your_label"].isin(INTENTS)]
    if d.empty:
        print("No labels yet.")
        return
    agree = (d["your_label"] == d["intent"]).mean()
    po = agree
    pe = sum((d["your_label"] == c).mean() * (d["intent"] == c).mean() for c in INTENTS)
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    print(f"Labelled: {len(d)}  Agreement: {agree:.1%}  Cohen's kappa: {kappa:.2f}\n")
    print("Rows = rule, columns = your label")
    print(pd.crosstab(d["intent"], d["your_label"]).to_string())
    print("\nAgreement by rule group:")
    print(d.groupby("group").apply(lambda g: f"{(g['your_label'] == g['intent']).mean():.0%} of {len(g)}",
                                   include_groups=False).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-sample", type=int, metavar="PER_GROUP",
                    help="strokes per rule group (4 groups), e.g. 10")
    ap.add_argument("--score", action="store_true")
    args = ap.parse_args()

    if args.score:
        score()
        return
    df = add_labels(pd.read_parquet(IN))
    df.to_parquet(OUT, index=False)
    print(f"Saved {OUT}\n")
    summarize(df)
    if args.make_sample:
        print()
        make_sample(df, args.make_sample)


if __name__ == "__main__":
    main()
