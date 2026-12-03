# AI Badminton Coach

Predicting the next stroke of a badminton singles rally — its **tactical intent** and **where it will land** —
and turning the predictions into a coach-style interval report.

> Final project for the Deep Learning course (NYCU, Fall 2026).
> This is an independent student project and is **not affiliated with** the ShuttleSet / ShuttleNet authors.

## Overview

Given the first strokes of a rally (shot, contact height, landing point, hitter), the system predicts the next stroke's

1. **intent** — attack / defence / transition (main task),
2. **landing zone** — the six-point footwork positions 1–6, and front / mid / rear court,
3. **shot type** — the 10 merged ShuttleSet groups (supplementary, for comparison with ShuttleNet).

| Component | What it does |
| --- | --- |
| Intent labels | Rules defined by the author (a former competitive singles player) from the original 18 shot types and contact height |
| **GRU-MT** (main model) | Multi-task GRU: one recurrent encoder, heads for intent, zone, shot type and landing point |
| Baselines | Most-frequent; first-order Markov (last shot only) |
| ShuttleNet | Official code (Wang et al., AAAI 2022); 10 shot types only |
| Gemini | LLM baseline, zero-shot and with player statistics |
| Interval report | Gemini writes a coach's report from statistics and GRU-MT predictions only |
| Demo app | Streamlit, English / 中文, replays real test rallies with live predictions |

## Results

Test set: 336 rallies; predict stroke 6 from strokes 1–5.
Mean ± SD over 3 seeds for trained models; baselines are deterministic; Gemini was run once (temperature 0).

### Main task: intent and landing zone

| Model | Intent acc | Intent macro-F1 | Front/mid/rear acc | Six-point zone acc | Landing error (m) |
| --- | --- | --- | --- | --- | --- |
| Most-frequent | 0.357 | 0.175 | 0.241 | 0.122 | 2.18 |
| Markov (last shot only) | 0.488 | 0.466 | 0.381 | 0.202 | 2.11 |
| Gemini 3.6 Flash, zero-shot | 0.482 | 0.477 | 0.482 | 0.190 | 2.77* |
| Gemini 3.6 Flash, + player stats | 0.426 | 0.419 | 0.533 | 0.262 | 2.59* |
| GRU-MT (shot type) | 0.586 ± 0.006 | 0.590 ± 0.006 | 0.588 ± 0.006 | 0.317 ± 0.005 | 2.10 |
| GRU-MT (+ location) | 0.586 ± 0.014 | 0.588 ± 0.015 | **0.599 ± 0.006** | **0.400 ± 0.007** | 1.99 |
| **GRU-MT (+ location + player)** | **0.590 ± 0.006** | **0.592 ± 0.006** | 0.591 ± 0.014 | 0.395 ± 0.014 | **1.99** |

\* Gemini answers a zone, scored at that zone's average point, so its landing error is not directly comparable.
Uniform guessing gives 0.33 (intent, depth zone) and 0.17 (six-point zone).
With 336 test samples, one sample ≈ 0.3 percentage points.

![Main comparison](results/figures/report_main_comparison.png)

**Findings**
- GRU-MT beats the Markov baseline by about 10 points on intent: the whole 5-stroke context matters, not only the last shot.
- Predicting the zone directly with its own head raised front/mid/rear accuracy from 0.42 to 0.59; deriving zones from a regressed point pulled predictions towards mid-court.
- Landing locations of earlier strokes are the most useful input for the six-point zone (0.32 → 0.40); player identity adds little at this data size.
- Gemini has general badminton knowledge (≈ Markov on intent). Adding player statistics improved its zones but lowered its intent accuracy.

### Supplementary: 10 merged shot types

| Model | Accuracy | Macro-F1 | Top-3 accuracy |
| --- | --- | --- | --- |
| Most-frequent | 0.304 | 0.058 | 0.583 |
| Markov | 0.491 | 0.341 | 0.923 |
| ShuttleNet (official code) | 0.436 ± 0.036 | 0.231 ± 0.054 | 0.743 ± 0.087 |
| Gemini 3.6 Flash, zero-shot | 0.423 | 0.324 | 0.827 |
| GRU (+ location + player) | **0.537 ± 0.017** | **0.399 ± 0.040** | **0.937 ± 0.007** |

ShuttleNet was trained with its default settings (150 epochs, no early stopping). Our accuracy uses the single most likely
answer; the original paper reports cross-entropy and the best of several sampled predictions, so the numbers are not comparable.

All figures: [`results/figures/`](results/figures/) · raw numbers: [`results/metrics_intent.csv`](results/metrics_intent.csv), [`results/metrics.csv`](results/metrics.csv)

## Method

**Data.** ShuttleSet (44 men's and women's singles matches, 27 players). The official ShuttleNet preprocessing keeps
2,372 of 3,683 rallies (24,471 strokes). Split per match: first 80% of rallies → train, last 20% → test, so every player
appears in training. GRU models hold out the last 10% of training rallies per match for early stopping.

**Intent rules** (author-defined, from the original 18 shot types):

| Intent | Shots |
| --- | --- |
| attack | smash, wrist smash, rush, push, drive, driven flight, drop; net shots taken above the net; fast (flat) clears |
| defence | return net (block), defensive lob, defensive drive, lob |
| transition | passive drop, back-court drive; net shots taken below the net; high clears |

Class balance: attack 36%, transition 35%, defence 30%. Sanity check: after an attack, the opponent's next stroke is
defence 45% of the time (30% overall); after a defence, the opponent attacks 55% of the time
([figure](results/figures/report_rule_check.png)).

**Zones.** Front < 2.5 m from the net, mid 2.5–4.6 m, rear beyond; left/right as seen by the player who returns the shot.
ShuttleSet's "landing" point is usually where the opponent meets the shuttle (median short-service landing 1.6 m from the net),
so zones describe where the returning player has to move — the six-point footwork positions.

**Models.** GRU-MT reads, per stroke: original shot type (18), contact height, landing point, and hitter;
the hitter of the next stroke is added before the output heads. Loss = intent CE + zone CE + shot-type CE + landing MSE.

## Demo app

```bash
python -m streamlit run app/app.py
```

- Pick a match and a test rally; step through it with ◀ ▶ or **Play**; reveal the actual next stroke.
- Court view: earlier strokes, predicted six-point zone probabilities, predicted point.
- GRU-MT vs Markov intent probabilities, the next hitter's habits, and the coach's interval report.
- Switch **English / 中文** at the top of the sidebar.

Only test rallies are shown, so every prediction is on data the model never trained on.

## Interval report

At the interval late in a match (after the training rallies, before the test rallies shown in the demo),
Gemini writes a short report for each player. It receives only numbers computed in this repository, from three
labelled sources, and must name the source of every number it quotes:

| Source | Content |
| --- | --- |
| A — dataset | the opponent's habits in all training rallies (several matches) |
| B — this match | actual counts from the rallies already played |
| C — model | GRU-MT's predicted reply of the opponent after each kind of shot you play |

Example (Match 1, Kento MOMOTA vs CHOU Tien Chen): [English](results/reports/interval_1_Kento_MOMOTA_en.md) ·
[中文](results/reports/interval_1_Kento_MOMOTA_zh.md)

## Setup

```bash
git clone https://github.com/wuuyf/AI_Badminton_Coach.git
cd AI_Badminton_Coach
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

bash scripts/setup_data.sh          # downloads ShuttleSet + ShuttleNet (not redistributed here)
cp .env.example .env                # only needed for new Gemini calls; put your own key in .env

chmod +x scripts/*.sh
ln -sf ../../scripts/check_secrets.sh .git/hooks/pre-commit   # blocks API keys, data and weights
```

Get a Gemini API key at [Google AI Studio](https://aistudio.google.com/). Gemini answers are cached in
`results/advice_cache.json`, so the published results reproduce without a key.

## Reproduce

```bash
# 1. Preprocess (official cleaner), split, attach raw annotations, label intent
cd "third_party/CoachAI-Projects/Stroke Forecasting"
python -c "from badmintoncleaner import BadmintonCleaner; BadmintonCleaner('../ShuttleSet/set/', 'match.csv')"
cd ../../..
python -m badminton_coach.data
python -m badminton_coach.raw_features
python -m badminton_coach.intent
python -m badminton_coach.player_stats

# 2. Main task: baselines + GRU-MT ablation (3 inputs x 3 seeds)
bash scripts/train_multitask.sh
python -m badminton_coach.gemini_intent                 # ~12 requests (cached)
python -m badminton_coach.gemini_intent --with-stats    # ~12 requests (cached)

# 3. Supplementary: 10 shot types
python -m badminton_coach.baselines
bash scripts/train_shuttlenet.sh
bash scripts/train_gru.sh
python -m badminton_coach.gemini_forecast --model gemini-3.6-flash

# 4. Report, figures, demo
python -m badminton_coach.interval_report --match 1 [--lang zh]   # 2 requests (cached)
python -m badminton_coach.figures
python -m badminton_coach.demo_candidates --match 1
```

Everything runs on a laptop CPU (tested on a MacBook Air M2): GRU-MT about 1 minute per run, ShuttleNet about 5 minutes per seed.

**Everyday commands**

| Command | What it does |
| --- | --- |
| `bash scripts/status.sh` | file tree, git state, code fingerprints |
| `python -m badminton_coach.intent_eval` | print the main results table |
| `python -m badminton_coach.evaluate` | print the 10-shot-type table |
| `python -m streamlit run app/app.py` | start the demo |

## Limitations

- Intent labels come from expert rules on the annotations, not from frame-by-frame video review; the rules were checked against the data (see above), not against a second annotator.
- `hit_height` is undocumented in ShuttleSet; 1 = above and 2 = below net height is inferred from its distribution. Court geometry (net position, ≈ 57.5 units per metre) is also estimated from the data.
- Small test set (336 rallies from 44 matches); differences of a few points are trends. Gemini was run once per setting.
- The interval report is written by an LLM: its numbers are checked against the given facts by prompt rules only, and its badminton wording is not always idiomatic.

## Repository structure

```
AI_Badminton_Coach/
├── app/app.py                    # Streamlit demo (English / 中文)
├── scripts/                      # setup, training runs, status, pre-commit hook
├── src/badminton_coach/
│   ├── data.py                   # split, 10-type vocabulary
│   ├── raw_features.py           # original 18 types, contact height, zones
│   ├── intent.py                 # intent rules
│   ├── intent_eval.py            # main-task metrics, baselines, rule check
│   ├── multitask.py              # GRU-MT (main model)
│   ├── gemini_intent.py          # Gemini baseline (main task)
│   ├── interval_report.py        # coach's interval report
│   ├── player_stats.py           # per-player statistics (training rallies)
│   ├── figures.py, demo_candidates.py, court.py
│   ├── evaluate.py, baselines.py, gru_model.py, shuttlenet_eval.py, gemini_forecast.py   # 10-type task
│   └── llm_client.py             # Gemini client: key loading, retry, cache
├── results/                      # metrics, figures, statistics, reports, Gemini cache
├── data/, third_party/           # empty in git; filled by setup_data.sh
└── LICENSE                       # MIT, own code only
```

## Data and code sources

This repository contains **no** ShuttleSet data, **no** ShuttleNet source code and **no** pretrained weights.
Everything is downloaded from the original repository by `scripts/setup_data.sh` (pinned commit `45517f7`).

| Resource | Source | License |
| --- | --- | --- |
| ShuttleSet (KDD 2023) | [CoachAI-Projects/ShuttleSet](https://github.com/wywyWang/CoachAI-Projects/tree/main/ShuttleSet) | Provided in a repository under the MIT License (© 2022 Wei-Yao Wang); no separate dataset license is stated. Please cite the paper. |
| ShuttleNet code (AAAI 2022) | [CoachAI-Projects/Stroke Forecasting](https://github.com/wywyWang/CoachAI-Projects/tree/main/Stroke%20Forecasting) | MIT License (© 2021 Wei-Yao Wang) |

The original match videos belong to their broadcasters / rights holders. This project uses only the stroke-level
annotations and contains no video, frame or screenshot.

## Citation

```bibtex
@article{ShuttleSet,
  author  = {Wei{-}Yao Wang and Yung{-}Chang Huang and Tsi{-}Ui Ik and Wen{-}Chih Peng},
  title   = {ShuttleSet: A Human-Annotated Stroke-Level Singles Dataset for Badminton Tactical Analysis},
  journal = {CoRR},
  volume  = {abs/2306.04948},
  year    = {2023}
}

@inproceedings{ShuttleNet,
  author    = {Wei{-}Yao Wang and Hong{-}Han Shuai and Kai{-}Shiang Chang and Wen{-}Chih Peng},
  title     = {ShuttleNet: Position-Aware Fusion of Rally Progress and Player Styles for Stroke Forecasting in Badminton},
  booktitle = {AAAI},
  pages     = {4219--4227},
  year      = {2022}
}
```

## License

The code written for this project is released under the [MIT License](LICENSE).
This license does not apply to ShuttleSet or ShuttleNet; see their original repository.
