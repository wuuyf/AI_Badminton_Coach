"""AI Badminton Coach - demo app (v3: intent, six-point zones, interval report, English / 中文).

Run from the project root, with the .venv activated:
  python -m streamlit run app/app.py
(Use "python -m" so Streamlit runs with this project's .venv, not another Python.)

Needs: data/processed/strokes_intent.parquet (badminton_coach.intent), a trained multi-task GRU
in model/ (scripts/train_multitask.sh) and, for the coach's report, results/reports/
(badminton_coach.interval_report). Only TEST rallies are shown.
"""
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

from badminton_coach import court
from badminton_coach import intent_eval as ie
from badminton_coach.gemini_intent import player_intent_stats
from badminton_coach.interval_report import report_path
from badminton_coach.multitask import MultiTaskGRU, predict as mt_predict

# Chinese labels on the court need a CJK font. Only fonts that are installed are listed,
# so matplotlib does not print "findfont: ... not found" for the others (macOS: Heiti TC).
from matplotlib import font_manager

_installed = {f.name for f in font_manager.fontManager.ttflist}
matplotlib.rcParams["font.family"] = [f for f in ["Heiti TC", "PingFang TC", "Arial Unicode MS", "Noto Sans CJK TC"]
                                      if f in _installed] + ["DejaVu Sans"]

MODEL_PATH = Path("model/gru_mt_type_loc_player_seed42.pt")
MATCH_CSV = Path("data/raw/match.csv")
TYPE10 = ["", "發短球", "發長球", "網前球", "推撲球", "挑球", "長球", "殺球", "切球", "平球", "接殺防守"]
TYPE10_EN = ["", "short service", "long service", "net shot", "push/rush", "lob", "clear", "smash",
             "drop", "drive", "defensive return"]

T = {
    "en": {
        "language": "Language", "match": "Match", "rally": "Rally (test set)",
        "rally_fmt": "Set {s} · rally {r} · {n} strokes", "play": "Play", "observed": "Strokes observed",
        "reveal": "Reveal the actual next stroke", "report_for": "Interval report for",
        "caption": "Model: GRU-MT (type + location + player). Baseline: Markov (last shot only). "
                   "Only test rallies are shown (the last 20% of each match).",
        "title": "Stroke {k}: what will {p} do next?",
        "court_cap": "Dot = where a shot was **played/landed**, colour = who **hit** it (🔵 {a}, 🟡 {b}). "
                     "Orange zones = predicted six-point zone of the next shot (outlined = most likely). "
                     "⭐ = predicted point",
        "court_cap_reveal": ", ❌ = actual.",
        "intent_h": "Next-stroke intent", "markov": "Markov (last shot only)",
        "where_h": "Where and what", "zone_line": "Most likely zone: **{z} ({name})** · {p:.0%}",
        "shots_line": "Likely shots: ", "actual": "Actual stroke {k}: **{shot}** ({intent}), zone {z}",
        "habits_h": "{p}: habits in training rallies", "mix": "Intent mix: ",
        "after": "After the opponent's **{i}**: ",
        "report_h": "Coach's interval report",
        "report_exp": "For {p} (written by Gemini from this match's first 80% and training statistics)",
        "no_report": "No report yet. Run: `{cmd}`", "strokes_h": "Strokes so far",
        "cols": ["hitter", "shot", "intent", "contact"], "above": "above net", "below": "below net",
        "side": "{p}'s side",
        "intent": {"attack": "⚔️ attack", "defence": "🛡️ defence", "transition": "🔄 transition", "service": "service"},
        "intent_short": {"attack": "att", "defence": "def", "transition": "tra", "service": "ser"},
        "zone": {1: "front right", 2: "front left", 5: "mid right", 6: "mid left", 3: "rear right", 4: "rear left"},
    },
    "zh": {
        "language": "語言", "match": "比賽", "rally": "回合（測試集）",
        "rally_fmt": "第 {s} 局 · 第 {r} 分 · {n} 拍", "play": "播放", "observed": "已觀察的拍數",
        "reveal": "揭曉實際的下一拍", "report_for": "局間報告對象",
        "caption": "模型：GRU-MT（球種＋落點＋選手）。對照：Markov（只看上一拍）。"
                   "只顯示測試集的回合（每場比賽的最後 20%）。",
        "title": "第 {k} 拍：{p} 接下來會怎麼打？",
        "court_cap": "圓點＝球的**擊球／落點位置**，顏色＝**誰打的**（🔵 {a}、🟡 {b}）。"
                     "橘色區域＝下一拍落在米字步各區的預測機率（橘框＝最可能）。⭐＝預測落點",
        "court_cap_reveal": "，❌＝實際落點。",
        "intent_h": "下一拍的意圖", "markov": "Markov（只看上一拍）",
        "where_h": "落點與球種", "zone_line": "最可能的區域：**{z} 號（{name}）** · {p:.0%}",
        "shots_line": "可能的球種：", "actual": "實際的第 {k} 拍：**{shot}**（{intent}），{z} 號區",
        "habits_h": "{p}：訓練資料中的習慣", "mix": "攻守比例：",
        "after": "對手 **{i}** 之後：",
        "report_h": "教練的局間分析報告",
        "report_exp": "給 {p}（由 Gemini 根據這場比賽前 80% 的回合和訓練資料統計撰寫）",
        "no_report": "還沒有報告，請執行：`{cmd}`", "strokes_h": "目前的擊球紀錄",
        "cols": ["擊球者", "球種", "意圖", "擊球點"], "above": "網上", "below": "網下",
        "side": "{p} 的場地",
        "intent": {"attack": "⚔️ 攻擊", "defence": "🛡️ 防守", "transition": "🔄 過渡", "service": "發球"},
        "intent_short": {"attack": "攻", "defence": "守", "transition": "渡", "service": "發"},
        "zone": {1: "右前場", 2: "左前場", 5: "右中場", 6: "左中場", 3: "右後場", 4: "左後場"},
    },
}

st.set_page_config(page_title="AI Badminton Coach", page_icon="🏸", layout="wide")


# ---------------------------------------------------------------- loading
@st.cache_data
def load_data():
    df = ie.load()
    return df, pd.read_csv(MATCH_CSV).set_index("id"), player_intent_stats(df)


@st.cache_resource
def load_models(_df):
    model = MultiTaskGRU(int(_df["player_id"].max()) + 1, use_loc=True, use_player=True)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model, ie.fit_markov(_df)


df, matches, habits = load_data()
gru, markov = load_models(df)
id2player = dict(zip(df["player_id"], df["player"]))


# ---------------------------------------------------------------- sidebar
st.sidebar.title("🏸 AI Badminton Coach")
lang = st.sidebar.radio("Language / 語言", ["en", "zh"], horizontal=True,
                        format_func=lambda x: "English" if x == "en" else "中文")
L = T[lang]
shot_name = ({ie.RAW_ID[t]: en for t, en in ie.RAW_TYPE_EN.items()} if lang == "en"
             else {ie.RAW_ID[t]: t for t in ie.RAW_TYPE_EN})
type10 = TYPE10_EN if lang == "en" else TYPE10

test = df[df["split"] == "test"]
lengths = test.groupby("rally_id").size()
test = test[test["rally_id"].isin(lengths[lengths >= 3].index)]


def match_label(m):
    r = matches.loc[m]
    return f"{r['winner']} vs {r['loser']} · {r['tournament']} {r['year']} {r['round']}"


mid = st.sidebar.selectbox(L["match"], test["match_id"].unique(), format_func=match_label)
rallies = test[test["match_id"] == mid].groupby("rally_id", sort=False).agg(
    set=("set", "first"), rally=("rally", "first"), n=("ball_round", "size"))
rid = st.sidebar.selectbox(L["rally"], rallies.index, format_func=lambda r: L["rally_fmt"].format(
    s=rallies.loc[r, "set"], r=rallies.loc[r, "rally"], n=rallies.loc[r, "n"]))
n_strokes = int(rallies.loc[rid, "n"])

key = f"k_{rid}"
if key not in st.session_state:
    st.session_state[key] = min(5, n_strokes - 1)
if "_next_k" in st.session_state:                     # set by auto-play on the previous run
    st.session_state[key] = st.session_state.pop("_next_k")
c1, c2, c3 = st.sidebar.columns(3)
if c1.button("◀", use_container_width=True):
    st.session_state[key] = max(2, st.session_state[key] - 1)
if c3.button("▶", use_container_width=True):
    st.session_state[key] = min(n_strokes - 1, st.session_state[key] + 1)
autoplay = c2.toggle(L["play"], value=False)
k = st.sidebar.slider(L["observed"], 2, n_strokes - 1, key=key)
reveal = st.sidebar.checkbox(L["reveal"], value=autoplay)
players = [matches.loc[mid, "winner"], matches.loc[mid, "loser"]]
coach_for = st.sidebar.radio(L["report_for"], players)
st.sidebar.caption(L["caption"])


# ---------------------------------------------------------------- predictions
row = ie.next_table(df[df["rally_id"] == rid], "test", k=k)
p_intent, p_type, p_zone, xy = mt_predict(gru, row)
mk_intent, _ = ie.markov_predict(markov, row)
r = row.iloc[0]

hitters = [id2player[p] for p in r["ctx_player"]]
shots = [shot_name[t] for t in r["ctx_raw"]]
cx, cy = ie.to_court(r["ctx_x"], r["ctx_y"])
px, py = ie.to_court(xy[0, 0], xy[0, 1])
tx, ty = ie.to_court(r["target_x"], r["target_y"])
next_hitter = id2player[r["target_player"]]
bottom_half = bool(r["ctx_y"][-2] > 0)              # next shot lands on the half of stroke k-1
z_best = int(p_zone[0].argmax()) + 1
actual_intent = ie.INTENTS[r["target_intent"]] if r["target_intent"] >= 0 else "service"


# ---------------------------------------------------------------- layout
st.subheader(L["title"].format(k=k + 1, p=next_hitter))
left, right = st.columns([1, 1.3])

with left:
    fig, ax = plt.subplots(figsize=(4.2, 8))
    court.draw_court(ax)
    court.draw_zones(ax, p_zone[0], bottom_half, highlight=z_best)
    labels = [f"{s} · {L['intent_short'][i]}" for s, i in zip(shots, r["ctx_intent"])]
    court.draw_rally(ax, list(cx), list(cy), hitters, labels, hitters[0], side_fmt=L["side"])
    ax.scatter(px, py, s=180, marker="*", c=court.COLORS["pred"], edgecolors="black", lw=0.8, zorder=7)
    if reveal:
        ax.scatter(tx, ty, s=120, marker="X", c=court.COLORS["true"], edgecolors="black", lw=0.8, zorder=7)
    st.pyplot(fig)
    plt.close(fig)
    st.caption(L["court_cap"].format(a=hitters[0], b=hitters[1]) + (L["court_cap_reveal"] if reveal else "."))

with right:
    st.markdown(f"#### {L['intent_h']}")
    a, b = st.columns(2)
    for col, name, probs in [(a, "GRU-MT", p_intent[0]), (b, L["markov"], mk_intent[0])]:
        with col:
            st.markdown(f"**{name}**")
            for i in np.argsort(-probs):
                tick = " ✅" if reveal and ie.INTENTS[i] == actual_intent else ""
                st.progress(float(probs[i]), text=f"{L['intent'][ie.INTENTS[i]]} · {probs[i]:.0%}{tick}")

    st.markdown(f"#### {L['where_h']}")
    t3 = np.argsort(-p_type[0, 1:])[:3] + 1
    st.markdown(L["zone_line"].format(z=z_best, name=L["zone"][z_best], p=p_zone[0].max()) + "  \n"
                + L["shots_line"] + ", ".join(f"{type10[t]} {p_type[0, t]:.0%}" for t in t3))
    if reveal:
        st.success(L["actual"].format(k=k + 1, shot=shot_name[r["target_raw"]],
                                      intent=L["intent"][actual_intent], z=int(r["target_zone6"])))

    st.markdown(f"#### {L['habits_h'].format(p=next_hitter)}")
    h = habits[next_hitter]
    mix = ", ".join(f"{L['intent'][i]} {h['intent_mix'].get(i, 0):.0%}" for i in ie.INTENTS)
    last_intent = r["ctx_intent"][-1]
    after = h["after_opponent"].get(last_intent)
    st.markdown(L["mix"] + mix + "  \n"
                + (L["after"].format(i=L["intent"][last_intent])
                   + ", ".join(f"{L['intent'][i]} {after.get(i, 0):.0%}" for i in ie.INTENTS) if after else ""))

    st.markdown(f"#### {L['report_h']}")
    rp = report_path(int(mid), coach_for, lang)
    if rp.exists():
        with st.expander(L["report_exp"].format(p=coach_for), expanded=False):
            st.markdown(rp.read_text(encoding="utf-8").split("\n", 1)[1])
    else:
        cmd = f"python -m badminton_coach.interval_report --match {int(mid)}" + (" --lang zh" if lang == "zh" else "")
        st.info(L["no_report"].format(cmd=cmd))

with st.expander(L["strokes_h"]):
    st.table(pd.DataFrame({"#": range(1, k + 1), L["cols"][0]: hitters, L["cols"][1]: shots,
                           L["cols"][2]: [L["intent"][i] for i in r["ctx_intent"]],
                           L["cols"][3]: [L["above"] if hh == 1 else L["below"] for hh in r["ctx_high"]]}
                          ).set_index("#"))

# auto-play: advance one stroke every 2.5 s
if autoplay and k < n_strokes - 1:
    time.sleep(2.5)
    st.session_state["_next_k"] = k + 1
    st.rerun()
