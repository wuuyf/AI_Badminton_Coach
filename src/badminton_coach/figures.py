"""Figures for the report and slides (saved to results/figures/report_*.png).

  report_main_comparison.png  main task: intent / front-mid-rear / six-point accuracy per model
  report_ablation.png         GRU-MT inputs: type -> + location -> + player
  report_intent_confusion.png where GRU-MT and Markov go wrong (rows = true intent)
  report_rule_check.png       sanity check of the intent rules (opponent's reply)
  report_type10.png           supplementary: 10 shot types incl. ShuttleNet

Usage: python -m badminton_coach.figures
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from badminton_coach import intent_eval as ie
from badminton_coach.multitask import MultiTaskGRU, predict as mt_predict

OUT = Path("results/figures")
BLUE, GREY, INK, MUTED = "#257de0", "#b4b4b4", "#1f2937", "#6b7280"
RAMP = ["#84b9f3", "#2370cd", "#0e3d7e"]                     # ordinal blue ramp (light -> dark)
SEQ = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#84b9f3", "#2370cd", "#0e3d7e"])
MAIN = "GRU-MT (+loc+player)"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.titlecolor": INK, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False})


def summary(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    numeric = df.drop(columns=["model"]).select_dtypes("number").columns   # skips text columns like "note"
    return df.groupby("model", sort=False)[list(numeric)].agg(["mean", "std"])


def short(name: str) -> str:
    return (name.replace("Markov (last raw shot)", "Markov")
                .replace("Gemini (gemini-3.6-flash, zero-shot)", "Gemini\nzero-shot")
                .replace("Gemini (gemini-3.6-flash, + player stats)", "Gemini\n+ player stats")
                .replace("GRU-MT (+loc+player)", "GRU-MT")
                .replace("Most-frequent", "Most-\nfrequent"))


def bar_panel(ax, labels, means, stds, colors, title, chance=None):
    x = np.arange(len(labels))
    ax.bar(x, means, width=0.62, color=colors, yerr=np.nan_to_num(stds), capsize=3,
           error_kw={"elinewidth": 1, "ecolor": MUTED}, edgecolor="white", linewidth=2)
    for xi, m, sd in zip(x, means, np.nan_to_num(stds)):
        ax.text(xi, m + sd + 0.015, f"{m:.2f}", ha="center", va="bottom", fontsize=9, color=INK)
    if chance is not None:
        ax.axhline(chance, ls="--", lw=1, color=MUTED)
        ax.text(0.02, 0.97, "- - -  uniform guess", transform=ax.transAxes, ha="left", va="top",
                fontsize=8, color=MUTED)
    ax.set_xticks(x, labels, fontsize=8.5)
    ax.set_ylim(0, 0.8)
    ax.set_title(title, fontsize=11)
    ax.grid(axis="y", color="#e5e7eb", lw=0.8)
    ax.set_axisbelow(True)


def main_comparison(s: pd.DataFrame) -> None:
    order = [m for m in ["Most-frequent", "Markov (last raw shot)", "Gemini (gemini-3.6-flash, zero-shot)",
                         "Gemini (gemini-3.6-flash, + player stats)", MAIN] if m in s.index]
    colors = [BLUE if m == MAIN else GREY for m in order]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, (col, title, chance) in zip(axes, [("intent_acc", "Intent (attack / defence / transition)", 1 / 3),
                                               ("zone3_acc", "Depth zone (front / mid / rear)", 1 / 3),
                                               ("zone6_acc", "Six-point zone (1-6)", 1 / 6)]):
        bar_panel(ax, [short(m) for m in order], s.loc[order, (col, "mean")].to_numpy(),
                  s.loc[order, (col, "std")].to_numpy(), colors, title, chance)
    axes[0].set_ylabel("accuracy on 336 test rallies")
    fig.suptitle("Predicting stroke 6 from strokes 1-5", fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "report_main_comparison.png", dpi=200)
    plt.close(fig)


def ablation(s: pd.DataFrame) -> None:
    order = ["GRU-MT (type)", "GRU-MT (+loc)", MAIN]
    labels = ["shot type", "+ location", "+ player"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
    for ax, (col, title) in zip(axes, [("intent_acc", "Intent"), ("zone3_acc", "Depth zone"),
                                       ("zone6_acc", "Six-point zone")]):
        bar_panel(ax, labels, s.loc[order, (col, "mean")].to_numpy(), s.loc[order, (col, "std")].to_numpy(),
                  RAMP, title)
    axes[0].set_ylabel("accuracy (mean ± SD, 3 seeds)")
    fig.suptitle("GRU-MT ablation: which inputs help?", fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "report_ablation.png", dpi=200)
    plt.close(fig)


def heat(ax, m, title, xlabel, ylabel):
    ax.imshow(m, cmap=SEQ, vmin=0, vmax=1)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m[i, j]:.0%}", ha="center", va="center", fontsize=10,
                    color="white" if m[i, j] > 0.55 else INK)
    ax.set_xticks(range(3), ie.INTENTS)
    ax.set_yticks(range(3), ie.INTENTS)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    for sp in ax.spines.values():
        sp.set_visible(False)


def confusion(y, pred):
    m = np.zeros((3, 3))
    np.add.at(m, (y, pred), 1)
    return m / m.sum(1, keepdims=True)


def intent_confusion(df: pd.DataFrame) -> None:
    test = ie.next_table(df, "test")
    y = test["target_intent"].to_numpy()
    preds = []
    for seed in (42, 43, 44):
        path = Path(f"model/gru_mt_type_loc_player_seed{seed}.pt")
        model = MultiTaskGRU(int(df["player_id"].max()) + 1, use_loc=True, use_player=True)
        model.load_state_dict(torch.load(path, map_location="cpu"))
        preds.append(mt_predict(model, test)[0].argmax(1))
    gru = confusion(np.tile(y, 3), np.concatenate(preds))
    mk = confusion(y, ie.markov_predict(ie.fit_markov(df), test)[0].argmax(1))
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    heat(axes[0], gru, "GRU-MT (3 seeds pooled)", "predicted", "true intent")
    heat(axes[1], mk, "Markov (last shot only)", "predicted", "")
    fig.suptitle("Intent confusion on the test set (each row sums to 100%)", fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "report_intent_confusion.png", dpi=200)
    plt.close(fig)


def rule_check(df: pd.DataFrame) -> None:
    d = df.copy()
    d["next_intent"] = d.groupby("rally_id", sort=False)["intent"].shift(-1)
    d = d[(d["intent"] != "service") & d["next_intent"].isin(ie.INTENTS)]
    m = pd.crosstab(d["intent"], d["next_intent"], normalize="index").reindex(index=ie.INTENTS, columns=ie.INTENTS)
    fig, ax = plt.subplots(figsize=(4.8, 4))
    heat(ax, m.to_numpy(), "", "opponent's next stroke", "this stroke")
    fig.suptitle("Intent rules check: attack pushes\nthe opponent into defence", fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "report_rule_check.png", dpi=200)
    plt.close(fig)


def type10(path: Path) -> None:
    s = summary(path)
    order = [m for m in ["Most-frequent", "Markov", "ShuttleNet", "Gemini (gemini-3.6-flash, zero-shot)",
                         "GRU (+loc+player)"] if m in s.index]
    labels = [m.replace("Gemini (gemini-3.6-flash, zero-shot)", "Gemini\nzero-shot")
               .replace("GRU (+loc+player)", "GRU").replace("Most-frequent", "Most-\nfrequent") for m in order]
    colors = [BLUE if m == "GRU (+loc+player)" else GREY for m in order]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    bar_panel(axes[0], labels, s.loc[order, ("accuracy", "mean")].to_numpy(),
              s.loc[order, ("accuracy", "std")].to_numpy(), colors, "Accuracy", 0.1)
    bar_panel(axes[1], labels, s.loc[order, ("top3_accuracy", "mean")].to_numpy(),
              s.loc[order, ("top3_accuracy", "std")].to_numpy(), colors, "Top-3 accuracy", 0.3)
    axes[1].set_ylim(0, 1.15)
    fig.suptitle("Supplementary: 10 merged shot types (stroke 6)", fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "report_type10.png", dpi=200)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = ie.load()
    s = summary(ie.RESULTS)
    main_comparison(s)
    ablation(s)
    rule_check(df)
    type10(Path("results/metrics.csv"))
    intent_confusion(df)
    print("Saved:", *sorted(p.name for p in OUT.glob("report_*.png")), sep="\n  ")


if __name__ == "__main__":
    main()
