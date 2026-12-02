"""Interval report: tactical advice a coach could give late in a match.

Scenario: the TRAINING part of a match (its first 80% of rallies) has been played;
the coach speaks at the interval before the rest (the TEST rallies shown in the demo).
For one player ("you") against the opponent, Gemini writes a short report grounded in:
  1. the opponent's habits in all training rallies (all matches)
  2. this match so far (training rallies of this match only)
  3. the multi-task GRU's predictions for the opponent's next shot after each kind of shot you play
Only numbers computed here are given to Gemini, and it is told to use nothing else.

One request per player per match; reports are cached and saved as Markdown.

Usage:
  python -m badminton_coach.interval_report --list                 # match ids
  python -m badminton_coach.interval_report --match 12 --dry-run   # print the prompt, no API call
  python -m badminton_coach.interval_report --match 12             # 2 requests (both players)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from badminton_coach import intent_eval as ie
from badminton_coach import llm_client
from badminton_coach.gemini_intent import player_intent_stats
from badminton_coach.multitask import MultiTaskGRU, predict as mt_predict
from badminton_coach.player_stats import add_point_winner

MODEL_PATH = Path("model/gru_mt_type_loc_player_seed42.pt")
STATS_PATH = Path("results/player_stats.json")
MATCH_CSV = Path("data/raw/match.csv")
OUT_DIR = Path("results/reports")
MODEL = "gemini-3.6-flash"
ZONE_NAME = {1: "front right", 2: "front left", 5: "mid right", 6: "mid left", 3: "rear right", 4: "rear left"}

PROMPT = """You are an experienced badminton singles coach. It is the interval late in a match.
Write a short interval report for {you} (playing against {opp}).

Use ONLY the facts below. Do not invent numbers, players' styles or history that are not given.
The statistics come only from the rallies in this dataset: never call them career statistics.
"rallies_won_so_far" counts rallies won over all sets played so far; it is NOT the current game score.
Zones are six-point footwork positions seen by the player who has to return the shot:
1 front right, 2 front left, 5 mid right, 6 mid left, 3 rear right, 4 rear left.

Facts (JSON):
{facts}

Write in {language}, in Markdown, at most 200 words, with exactly these sections:
{sections}
Each section: 2-3 bullet points. Quote the supporting number in each bullet (e.g. "45%").
Be concrete and practical, as a coach talking to a player."""


def pct(d: dict) -> dict:
    return {k: f"{v:.0%}" for k, v in d.items()}


def match_so_far(df: pd.DataFrame, match_id: int, you: str, opp: str) -> dict:
    """Training rallies of this match only (the part already played)."""
    m = add_point_winner(df[(df["match_id"] == match_id) & (df["split"] == "train")].copy())
    m["next_intent"] = m.groupby("rally_id", sort=False)["intent"].shift(-1)
    play = m[m["intent"] != "service"]
    o = play[play["player"] == opp]
    last = m.groupby("rally_id").tail(1)

    def ending(hitter, winner):
        e = last[(last["player"] == hitter) & (last["point_winner"] == winner)]
        return e["raw_type_en"].value_counts().head(3).to_dict()

    return {
        "note": "shot names in this block are the original annotated types (e.g. rush, return net (block))",
        "rallies_played": int(m["rally_id"].nunique()),
        "rallies_won_so_far": {you: int((last["point_winner"] == you).sum()), opp: int((last["point_winner"] == opp).sum())},
        "opponent_intent_mix": pct(o["intent"].value_counts(normalize=True).to_dict()),
        "zones_where_opponent_sends_the_shuttle": {ZONE_NAME[int(z)]: f"{v:.0%}" for z, v in
                                   o["land_zone6"].value_counts(normalize=True).items()},
        "opponent_reply_after_your_intent": {
            k: pct(g["next_intent"].value_counts(normalize=True).to_dict())
            for k, g in play[play["player"] == you].dropna(subset=["next_intent"]).groupby("intent")
            if len(g) >= 10},
        "your_winning_shots": ending(you, you),
        "your_errors": ending(you, opp),
        "opponent_winning_shots": ending(opp, opp),
        "opponent_errors": ending(opp, you),
    }


def model_expectations(df: pd.DataFrame, model, match_id: int, you: str, opp: str) -> dict:
    """Average GRU-MT prediction of the opponent's next shot, grouped by the intent of your last shot.
    Uses the training rallies of this match (already played), every position where you just hit."""
    m = df[(df["match_id"] == match_id) & (df["split"] == "train")]
    rows = []                                          # (your intent, context length, one-row table)
    for rid, r in m.groupby("rally_id", sort=False):
        for k in range(2, len(r)):
            if r["player"].iloc[k - 1] == you and r["player"].iloc[k] == opp:
                t = ie.next_table(r.assign(split="x"), "x", k=k)
                if len(t):
                    rows.append((r["intent"].iloc[k - 1], k, t))
    if not rows:
        return {}
    # contexts have different lengths, so predict one context length at a time
    p_int = np.zeros((len(rows), 3))
    p_zone = np.zeros((len(rows), 6))
    lengths = np.array([k for _, k, _ in rows])
    for k in np.unique(lengths):
        idx = np.where(lengths == k)[0]
        table = pd.concat([rows[i][2] for i in idx], ignore_index=True)
        pi, _, pz, _ = mt_predict(model, table)
        p_int[idx], p_zone[idx] = pi, pz
    out = {}
    keys = pd.Series([i for i, _, _ in rows])  # your intent
    for intent in ["attack", "transition", "defence"]:
        idx = np.where(keys == intent)[0]
        if len(idx) < 10:
            continue
        pi, pz = p_int[idx].mean(0), p_zone[idx].mean(0)
        top_z = np.argsort(-pz)[:2] + 1
        out[f"after your {intent} (n={len(idx)})"] = {
            "opponent_intent": {ie.INTENTS[j]: f"{pi[j]:.0%}" for j in range(3)},
            "most_likely_zones": {ZONE_NAME[int(z)]: f"{pz[z - 1]:.0%}" for z in top_z}}
    return out


def build_facts(df, stats, habits, model, match_id, you, opp) -> dict:
    s = stats[opp]
    return {
        "opponent_in_dataset_training_rallies": {
            "training_rallies": s["n_rallies"],
            "intent_mix": pct(habits[opp]["intent_mix"]),
            "reply_after_opponents_intent": {k: pct(v) for k, v in habits[opp]["after_opponent"].items()},
            "note": "shot names in this block use the 10 merged groups (e.g. push/rush, defensive return)",
            "wins_rallies_most_with": s["winners"],
            "own_errors_most_on": {k: v["n"] for k, v in sorted(s["errors"].items(), key=lambda kv: -kv[1]["n"])[:3]},
            "loses_rallies_most_to": s["conceded"]},
        "this_match_so_far": match_so_far(df, match_id, you, opp),
        "model_expectations_for_opponents_next_shot": model_expectations(df, model, match_id, you, opp),
    }


def report_path(match_id: int, you: str, lang: str) -> Path:
    return OUT_DIR / f"interval_{match_id}_{you.replace(' ', '_')}_{lang}.md"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--match", type=int)
    ap.add_argument("--lang", default="en", choices=["en", "zh"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--model", default=MODEL)
    args = ap.parse_args()

    matches = pd.read_csv(MATCH_CSV).set_index("id")
    if args.list or args.match is None:
        print(matches[["winner", "loser", "tournament", "year", "round"]].to_string())
        return

    df = ie.load()
    stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    habits = player_intent_stats(df)
    model = MultiTaskGRU(int(df["player_id"].max()) + 1, use_loc=True, use_player=True)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()

    a, b = matches.loc[args.match, "winner"], matches.loc[args.match, "loser"]
    language = "English" if args.lang == "en" else "Traditional Chinese (Taiwan), keeping shot names in English"
    sections = ("### Opponent's patterns\n### What the model expects next\n### Game plan for the rest of the match"
                if args.lang == "en" else "### 對手的習慣\n### 模型預期的下一拍\n### 接下來的打法")
    for you, opp in [(a, b), (b, a)]:
        facts = build_facts(df, stats, habits, model, args.match, you, opp)
        prompt = PROMPT.format(you=you, opp=opp, language=language, sections=sections,
                               facts=json.dumps(facts, ensure_ascii=False, indent=1))
        if args.dry_run:
            print(prompt, "\n" + "=" * 80)
            continue
        text = llm_client.generate(prompt, model=args.model)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        path = report_path(args.match, you, args.lang)
        path.write_text(f"# Interval report for {you} vs {opp}\n\n{text}\n", encoding="utf-8")
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
