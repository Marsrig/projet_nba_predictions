import json
import re
import html
import random
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# ==============================================================================
# CONFIGURATION
# ==============================================================================
st.set_page_config(
    page_title="Pronostics NBA",
    layout="wide",
    page_icon=str(Path(__file__).resolve().parent / "assets" / "basketball.svg"),
    initial_sidebar_state="expanded",
)

if "only_strong" not in st.session_state:
    st.session_state["only_strong"] = False
if "kelly_filter" not in st.session_state:
    st.session_state["kelly_filter"] = "Tous"
if "spotlight_match" not in st.session_state:
    st.session_state["spotlight_match"] = None

KELLY_FRACTION_DISPLAY = 0.10
MAX_TRUSTED_EV_PCT = 15.0
MIN_BETS_FOR_CONCLUSION = 30
MIN_MATCHS_TEAM = 3
DIFF_SCALE_MAX = 10.0
HOOP = "<svg class='hoop-line' viewBox='0 0 80 96' fill='none' xmlns='http://www.w3.org/2000/svg'><path d='M18 8 C34 2 58 4 68 14 C76 26 72 48 60 56 C44 64 22 58 14 44 C8 32 10 18 18 8 Z' stroke='var(--text)' stroke-width='1.5'/><path d='M26 24 C36 18 50 20 56 28' stroke='var(--primary)' stroke-width='1.5' stroke-linecap='round'/><path d='M10 58 C26 50 54 50 70 58' stroke='var(--primary)' stroke-width='3' stroke-linecap='round'/><path d='M20 58 C24 70 24 82 28 92 M40 58 C40 72 40 84 40 94 M60 58 C56 72 56 84 52 92 M28 74 C40 68 52 68 64 74' stroke='var(--muted)' stroke-width='1.2' stroke-linecap='round'/></svg>"
BALL = "<svg class='ball-line' viewBox='0 0 64 64' fill='none' xmlns='http://www.w3.org/2000/svg'><path d='M32 4 C48 4 60 16 60 32 C60 48 48 60 32 60 C16 60 4 48 4 32 C4 16 16 4 32 4 Z' stroke='var(--text)' stroke-width='1.5'/><path d='M4 32 C18 26 46 26 60 32 M32 4 C26 18 26 46 32 60 M12 14 C30 26 34 42 12 50 M52 14 C34 26 30 42 52 50' stroke='var(--muted)' stroke-width='1.2' stroke-linecap='round'/></svg>"
BRAND_BALL = "<svg class='brand-ball' viewBox='0 0 32 32' fill='none' xmlns='http://www.w3.org/2000/svg'><circle cx='16' cy='16' r='12' stroke='var(--text)' stroke-width='1.5'/><path d='M4 16 C10 13 22 13 28 16 M16 4 C13 10 13 22 16 28 M8 8 C14 13 18 19 8 24 M24 8 C18 13 14 19 24 24' stroke='var(--muted)' stroke-width='1.2' stroke-linecap='round'/></svg>"
HERO_SCENE = "<svg class='hero-scene' viewBox='0 0 120 120' fill='none' xmlns='http://www.w3.org/2000/svg'><g class='line-draw'><circle cx='60' cy='60' r='38' stroke='var(--text)' stroke-width='1.5'/><path d='M22 60 C38 52 82 52 98 60 M60 22 C52 38 52 82 60 98 M36 36 C52 50 68 70 36 84 M84 36 C68 50 52 70 84 84' stroke='var(--muted)' stroke-width='1.2' stroke-linecap='round'/></g></svg>"

TIMEZONES = {
    "Montréal (HE)": "America/Montreal",
    "Paris": "Europe/Paris",
    "Heure de l'Est (NBA)": "America/New_York",
    "Vancouver": "America/Vancouver",
}

UPSET_WIN_THRESHOLD = 35.0
UPSET_LOSS_THRESHOLD = 65.0

CHART_MAIN = "#A08A5E"
CHART_ALT = "#7D5BA6"
CHART_FLAT = "#6D9A6B"
CHART_CONF = "#C4605D"
CHART_OPT = "#5AA6A0"
CHART_ODDS = "#D4A359"
CHART_REF = "#8A8294"

PROB_BINS = [0.0, 50.0, 60.0, 70.0, 75.0, 80.0, 101.0]
PROB_LABELS = ["0-49,9%", "50-59,9%", "60-69,9%", "70-74,9%", "75-79,9%", "80%+"]

ODDS_BINS = [1.0, 1.60, 2.00, 2.40, 2.80, 10.0]
ODDS_LABELS = ["< 1.60", "1.60 – 1.99", "2.00 – 2.39", "2.40 – 2.79", "2.80+"]

RANGE_OPTIONS = {
    "50% à 59,9%": (50.0, 60.0),
    "60% à 69,9%": (60.0, 70.0),
    "70% à 74,9%": (70.0, 75.0),
    "75% à 79,9%": (75.0, 80.0),
    "80% et plus": (80.0, float("inf")),
}

COLS_BILAN = {
    "Date": "Date", "Match": "Match", "Équipe prédite": "Vainqueur prévu",
    "Prob (%)": "Probabilité (%)", "Vrai vainqueur": "Vainqueur réel",
    "Diff prédit": "Écart prévu", "Diff réel": "Écart réel", "Résultat": "Statut",
}
COLS_BLESSURES = {
    "team_name": "Équipe", "player_name": "Joueur", "status": "Statut",
    "updated_et": "Dernière mise à jour (HE)", "comment": "Détail",
}

TEAM_ALIASES = {
    "ATL": "Atlanta Hawks", "BOS": "Boston Celtics", "BKN": "Brooklyn Nets",
    "BRK": "Brooklyn Nets", "CHA": "Charlotte Hornets", "CHO": "Charlotte Hornets",
    "CHI": "Chicago Bulls", "CLE": "Cleveland Cavaliers", "DAL": "Dallas Mavericks",
    "DEN": "Denver Nuggets", "DET": "Detroit Pistons", "GSW": "Golden State Warriors",
    "GS": "Golden State Warriors", "HOU": "Houston Rockets", "IND": "Indiana Pacers",
    "LAC": "LA Clippers", "LAL": "Los Angeles Lakers", "MEM": "Memphis Grizzlies",
    "MIA": "Miami Heat", "MIL": "Milwaukee Bucks", "MIN": "Minnesota Timberwolves",
    "NOP": "New Orleans Pelicans", "NO": "New Orleans Pelicans", "NYK": "New York Knicks",
    "NY": "New York Knicks", "OKC": "Oklahoma City Thunder", "ORL": "Orlando Magic",
    "PHI": "Philadelphia 76ers", "PHX": "Phoenix Suns", "PHO": "Phoenix Suns",
    "POR": "Portland Trail Blazers", "SAC": "Sacramento Kings", "SAS": "San Antonio Spurs",
    "SA": "San Antonio Spurs", "TOR": "Toronto Raptors", "UTA": "Utah Jazz",
    "UTAH": "Utah Jazz", "WAS": "Washington Wizards", "WSH": "Washington Wizards",
}

TEAM_LOGO_IDS = {
    "ATL": 1610612737, "BOS": 1610612738, "BKN": 1610612751,
    "CHA": 1610612766, "CHI": 1610612741, "CLE": 1610612739,
    "DAL": 1610612742, "DEN": 1610612743, "DET": 1610612765,
    "GSW": 1610612744, "HOU": 1610612745, "IND": 1610612754,
    "LAC": 1610612746, "LAL": 1610612747, "MEM": 1610612763,
    "MIA": 1610612748, "MIL": 1610612749, "MIN": 1610612750,
    "NOP": 1610612740, "NYK": 1610612752, "OKC": 1610612760,
    "ORL": 1610612753, "PHI": 1610612755, "PHX": 1610612756,
    "POR": 1610612757, "SAC": 1610612758, "SAS": 1610612759,
    "TOR": 1610612761, "UTA": 1610612762, "WAS": 1610612764,
}

NO_PICK_VALUES = {"", "-", "AUCUN", "NONE", "NAN"}
FINAL_STATUS_IDS = {"3"}
LIVE_STATUS_IDS = {"2"}
SCHEDULED_STATUS_IDS = {"1"}

# ==============================================================================
# CHEMINS
# ==============================================================================
def resolve_root_dir() -> Path:
    current = Path(__file__).resolve().parent
    for candidate in [current, *current.parents]:
        if candidate.name == "Sport-bet-prediction":
            return candidate
    return Path(__file__).resolve().parent.parent


ROOT_DIR = resolve_root_dir()
ANALYSIS_CSV = ROOT_DIR / "model-training" / "model-output" / "predictions_analyse.csv"
INJURIES_CSV = ROOT_DIR / "api-data" / "raw" / "nba_injuries.csv"
GAMES_CSV = ROOT_DIR / "api-data" / "raw" / "nba_todays_games.csv"

# ==============================================================================
# CSS ÉPURÉ + ANIMATIONS CIBLÉES
# ==============================================================================
BASE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Serif:wght@500;600;700&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;700&display=swap');

:root {
  --bg: #171419;
  --card: #211C24;
  --card-2: #1B171F;
  --surface: #2C2530;
  --primary: #8B6FC0;
  --home-bar: #8C82D8;
  --home-text: #E2DDF4;
  --away-bar: #D98A8A;
  --away-text: #F0C4CC;
  --win: #8FBC9A;
  --loss: #D98A8A;
  --pending: #D0B27A;
  --text: #F1E9E2;
  --muted: #B7A99A;
  --line: rgba(241, 233, 226, 0.12);
  --line-strong: rgba(241, 233, 226, 0.20);
  --font-ui: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  --font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace;
}

@media (prefers-color-scheme: light) {
  :root {--bg:#F7F4F8;--card:#FFFFFF;--card-2:#F4F0F7;--surface:#E9E2EE;--primary:#5B3A8E;--home-bar:#6D4AA2;--home-text:#43187A;--away-bar:#B85A50;--away-text:#8F3D35;--win:#4F7A5A;--loss:#A34A4A;--pending:#9A6A2A;--text:#241B2E;--muted:#6E6258;--line:#241B2E1A;--line-strong:#241B2E33;}
}

header[data-testid="stHeader"] {
  background: transparent !important;
  height: 0 !important;
  min-height: 0 !important;
  overflow: hidden !important;
  pointer-events: none;
}
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"] {
  display: none !important;
}
[data-testid="collapsedControl"] {
  pointer-events: auto;
  top: 0.6rem !important;
  left: 0.6rem !important;
}

html, body, .stApp { font-family: var(--font-ui) !important; }
.stApp { background: var(--bg) !important; color: var(--text) !important; }
.block-container { max-width: 1280px; padding-top: 1.5rem; padding-bottom: 3rem; }
.mono, .num, .stat-value, .ticker-chip .score, .pbar, .diff-value {
  font-family: var(--font-mono) !important;
  font-variant-numeric: tabular-nums;
}

/* Animations */
@keyframes railScroll { 0% { transform: translateX(0); } 100% { transform: translateX(-50%); } }
@keyframes shimmerSweep {
  0% { background-position: -220% 0; }
  100% { background-position: 220% 0; }
}
@keyframes ringDraw { from { stroke-dashoffset: 188.5; } }
@keyframes scoreSlideUp {
  from { opacity: 0; transform: translateY(10px); }
  to { opacity: 1; transform: translateY(0); }
}
@keyframes barFillIn {
  from { transform: scaleX(0); }
  to { transform: scaleX(1); }
}
@keyframes centerGrow {
  from { transform: scaleX(0); }
  to { transform: scaleX(1); }
}
@keyframes ledPulse {
  0%, 100% { box-shadow: 0 0 0 0 rgba(109, 154, 107, 0.65); }
  50% { box-shadow: 0 0 0 5px rgba(109, 154, 107, 0); }
}
@keyframes drawerOpen {
  from { opacity: 0; transform: translateY(-4px); }
  to { opacity: 1; transform: translateY(0); }
}

/* Respect des préférences système */
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation-duration: 0.01ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.01ms !important;
  }
}

.top-header { border-bottom: 1px solid var(--line); padding-bottom: 0.75rem; margin-bottom: 0.9rem; }
.top-title { font-size: 1.75rem; font-weight: 700; letter-spacing: -0.02em; margin: 0; color: var(--text); }
.top-sub { font-size: 0.85rem; color: var(--muted); margin: 0.2rem 0 0; }

.box {
  border: 1px solid var(--line); border-left: 3px solid var(--primary); border-radius: 6px;
  background: var(--card); padding: 0.65rem 0.95rem; margin: 0.4rem 0 1.1rem;
  font-size: 0.82rem; color: var(--muted); line-height: 1.45;
}
.box strong { color: var(--text); }

/* Bandeau de chiffres */
.strip-row {
  display: flex; flex-wrap: wrap; align-items: center;
  border: 1px solid var(--line); border-radius: 8px;
  overflow: hidden; background: var(--card); margin: 0.5rem 0 1.15rem;
}
.stat {
  flex: 1 1 135px; padding: 0.7rem 0.9rem; border-right: 1px solid var(--line);
  animation: scoreSlideUp 0.48s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.stat:nth-child(2) { animation-delay: 0.05s; }
.stat:nth-child(3) { animation-delay: 0.10s; }
.stat:nth-child(4) { animation-delay: 0.15s; }
.stat:nth-child(5) { animation-delay: 0.20s; }
.stat:nth-child(6) { animation-delay: 0.25s; }
.stat:nth-child(7) { animation-delay: 0.30s; }
.stat:last-child { border-right: none; }
.stat-label { font-size: 0.67rem; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
.stat-value { font-size: 1.15rem; font-weight: 700; color: var(--text); margin-top: 0.16rem; }

/* Transition douce des onglets */
[data-testid="stTabs"] [data-baseweb="tab-panel"] {
  animation: scoreSlideUp 0.32s cubic-bezier(0.22, 1, 0.36, 1) both;
}

/* Donut SVG animé */
.ring-wrap { display: inline-flex; align-items: center; gap: 0.65rem; }
.ring-svg { transform: rotate(-90deg); flex-shrink: 0; }
.ring-prog { animation: ringDraw 0.95s cubic-bezier(0.22, 1, 0.36, 1) both; }

/* Barre d'exposition Kelly */
.expo-wrap { margin: 0.35rem 0 1.1rem; }
.expo-head { display: flex; justify-content: space-between; font-size: 0.78rem; color: var(--muted); margin-bottom: 0.28rem; }
.expo-head strong { color: var(--text); font-family: var(--font-mono); }
.expo-track { height: 9px; border-radius: 999px; background: var(--surface); overflow: hidden; }
.expo-fill {
  height: 100%; border-radius: 999px;
  transform-origin: left center;
  animation: barFillIn 0.75s cubic-bezier(0.22, 1, 0.36, 1) both;
  transition: width 0.45s ease;
}

/* 5 derniers pronostics */
.form-pill {
  display: inline-flex; align-items: center; gap: 0.45rem;
  padding: 0.18rem 0.65rem; border-radius: 999px;
  background: var(--card); border: 1px solid var(--line);
  font-size: 0.72rem; color: var(--muted); font-weight: 500;
}
.form-dots { display: inline-flex; align-items: center; gap: 0.32rem; }
.form-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
.form-dot.win { background: var(--win); box-shadow: 0 0 6px rgba(109, 154, 107, 0.45); }
.form-dot.loss { background: var(--loss); }
.form-dot:last-child.win { animation: ledPulse 2.4s ease-in-out infinite; }

/* Mini-points de forme par équipe */
.team-form { display: inline-flex; align-items: center; gap: 0.22rem; vertical-align: middle; margin: 0 0.32rem; }
.team-dot { width: 6px; height: 6px; border-radius: 50%; display: inline-block; opacity: 0.92; }
.team-dot.win { background: var(--win); }
.team-dot.loss { background: var(--loss); }

/* Rail des scores d'hier */
.recap-head {
  display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
  gap: 0.5rem; margin: 0.35rem 0 0.4rem; font-size: 0.84rem; color: var(--text);
}
.mood-note { font-size: 0.78rem; color: var(--muted); margin: -0.65rem 0 1.05rem; }
.rail-shell {
  position: relative; overflow: hidden; border: 1px solid var(--line); border-radius: 8px;
  background: linear-gradient(110deg, var(--card) 30%, rgba(196, 169, 110, 0.08) 50%, var(--card) 70%);
  background-size: 220% 100%;
  animation: shimmerSweep 9s ease-in-out infinite;
  padding: 0.65rem 0; margin-bottom: 1rem;
  -webkit-mask-image: linear-gradient(to right, transparent, black 3%, black 97%, transparent);
  mask-image: linear-gradient(to right, transparent, black 3%, black 97%, transparent);
}
.rail-track { display: flex; align-items: center; width: max-content; animation: railScroll 36s linear infinite; gap: 0.55rem; }
.rail-shell:hover .rail-track { animation-play-state: paused; }
.ticker-chip {
  display: inline-flex; flex-direction: column; justify-content: center;
  min-width: 175px; padding: 0.4rem 0.75rem; border-radius: 6px;
  background: var(--card-2); border: 1px solid var(--line); border-left: 3px solid var(--muted);
  font-size: 0.76rem; line-height: 1.3;
  transition: transform 0.18s ease, border-color 0.18s ease;
}
.ticker-chip:hover { transform: translateY(-2px); border-color: var(--line-strong); }
.ticker-chip.win { border-left-color: var(--win); }
.ticker-chip.loss { border-left-color: var(--loss); }
.ticker-chip.pending { border-left-color: var(--pending); }
.ticker-chip .score { font-weight: 700; color: var(--text); }
.ticker-chip .meta { color: var(--muted); font-size: 0.69rem; margin-top: 0.08rem; }

.badge {
  display: inline-block; padding: 0.1rem 0.5rem; margin-left: 0.25rem;
  font-size: 0.69rem; font-weight: 500; border-radius: 999px; border: 1px solid var(--line); background: var(--card);
}
.badge-win { color: var(--win); border-color: var(--win); }
.badge-loss { color: var(--loss); border-color: var(--loss); }
.badge-pending { color: var(--pending); border-color: var(--pending); }

/* Cartes de match avec apparition fluide */
.match-card {
  position: relative; overflow: hidden; background: var(--card); border: 1px solid var(--line);
  border-radius: 8px; padding: 0.9rem 1.1rem; margin-bottom: 0.7rem;
  animation: scoreSlideUp 0.42s cubic-bezier(0.22, 1, 0.36, 1) both;
  transition: border-color 0.2s ease, transform 0.2s ease;
}
.match-card:hover { border-color: var(--line-strong); transform: translateY(-2px); }
.match-card.spotlight {
  border-left: 3px solid var(--pending);
  background: linear-gradient(110deg, var(--card-2) 25%, rgba(196, 169, 110, 0.09) 50%, var(--card-2) 75%);
  background-size: 240% 100%;
  animation: scoreSlideUp 0.42s cubic-bezier(0.22, 1, 0.36, 1) both, shimmerSweep 7s ease-in-out infinite;
  margin-top: 0.55rem; margin-bottom: 1.1rem;
}
.match-card.strong { border-left: 3px solid var(--pending); }
.match-card.strong:hover {
  background: linear-gradient(110deg, var(--card) 25%, rgba(196, 169, 110, 0.07) 50%, var(--card) 75%);
  background-size: 220% 100%;
  animation: shimmerSweep 2.2s ease-out 1;
}
.match-card.value { border-left: 3px solid var(--win); }

.spot-label {
  font-family: var(--font-mono); font-size: 0.68rem; font-weight: 700;
  text-transform: uppercase; letter-spacing: 0.06em; color: var(--pending); margin-bottom: 0.35rem;
}
.match-top { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 0.5rem; }
.match-teams { font-size: 1.04rem; font-weight: 700; display: flex; flex-wrap: wrap; align-items: center; }
.match-meta { display: flex; flex-wrap: wrap; align-items: center; gap: 0.35rem 0.65rem; font-size: 0.79rem; color: var(--muted); }
.team-home { color: var(--home-text) !important; font-weight: 700; }
.team-away { color: var(--away-text) !important; font-weight: 700; }
.team-vs { color: var(--muted) !important; font-weight: 500; margin: 0 0.32rem; font-size: 0.8rem; }

.pbar {
  display: flex; height: 20px; border-radius: 5px; overflow: hidden;
  background: var(--surface); margin: 0.6rem 0 0.4rem; font-size: 0.7rem; font-weight: 700;
}
.pbar-home {
  background: var(--home-bar); color: #F6F2EA; display: flex; align-items: center;
  padding-left: 0.55rem; white-space: nowrap; overflow: hidden;
  transform-origin: left center; animation: barFillIn 0.65s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.pbar-away {
  background: var(--away-bar); color: #F6F2EA; display: flex; align-items: center;
  justify-content: flex-end; padding-right: 0.55rem; white-space: nowrap; overflow: hidden;
  transform-origin: right center; animation: barFillIn 0.65s cubic-bezier(0.22, 1, 0.36, 1) both;
}

.pill {
  display: inline-block; padding: 0.1rem 0.48rem; border-radius: 999px;
  font-family: var(--font-mono); font-size: 0.64rem; font-weight: 700;
  text-transform: uppercase; border: 1px solid var(--line-strong); color: var(--muted);
}
.pill-strong { border-color: var(--pending); color: var(--pending); }
.pill-value { border-color: var(--win); color: var(--win); }
.pill-split { border-color: var(--loss); color: var(--loss); }
.pill-b2b { border-color: var(--muted); color: var(--text); font-size: 0.6rem; padding: 0.08rem 0.42rem; }
.pill-warn { border-color: var(--pending); color: var(--pending); }

/* Tiroirs dépliables */
details.card-drawer { margin-top: 0.45rem; border-top: 1px solid var(--line); padding-top: 0.45rem; }
details.card-drawer summary {
  cursor: pointer; font-size: 0.78rem; font-weight: 500; color: var(--muted);
  list-style: none; user-select: none; transition: color 0.18s ease;
}
details.card-drawer summary::-webkit-details-marker { display: none; }
details.card-drawer summary:hover { color: var(--text); }
details.card-drawer summary::before { content: "▸ "; }
details.card-drawer[open] summary::before { content: "▾ "; }
details.card-drawer[open] .drawer-body { animation: drawerOpen 0.24s ease-out both; }
.drawer-body { padding: 0.45rem 0.1rem 0.1rem; }

.odds-row { margin-top: 0.4rem; font-size: 0.8rem; color: var(--text); }
.odds-row.muted { color: var(--muted); }
.kelly-line { margin-top: 0.3rem; font-size: 0.8rem; color: var(--text); }
.kelly-yes { color: var(--win) !important; font-weight: 700; }
.kelly-no, .kelly-src { color: var(--muted); }
.kelly-src { font-size: 0.73rem; }

/* Blessures */
.inj { display: inline-block; padding: 0.06rem 0.38rem; margin: 0.1rem 0.14rem; font-size: 0.74rem; border-radius: 5px; border: 1px solid var(--line); color: var(--text); }
.inj-out { color: var(--loss) !important; border-color: var(--loss); font-weight: 600; }
.inj-q { color: var(--pending) !important; border-color: var(--pending); font-weight: 600; }
.inj-line { margin: 0.3rem 0; font-size: 0.78rem; color: var(--text); }

/* Légende & jauge d'écart façon demi-terrain */
.legend { display: flex; flex-wrap: wrap; gap: 0.4rem 1.2rem; font-size: 0.78rem; color: var(--muted); margin: 0.2rem 0 0.7rem; }
.legend-dot { display: inline-block; width: 0.65rem; height: 0.65rem; border-radius: 2px; margin-right: 0.35rem; vertical-align: middle; }
.diff-box { margin-top: 0.35rem; font-size: 0.8rem; color: var(--text); }
.diff-text { margin-bottom: 0.22rem; }
.diff-track { position: relative; height: 0.48rem; border-radius: 999px; margin: 0.45rem 0 0.18rem; background: var(--surface); }
.diff-center {
  position: absolute; left: 50%; top: 50%; transform: translate(-50%, -50%);
  width: 0.78rem; height: 0.78rem; border-radius: 50%;
  border: 1.5px solid var(--muted); background: var(--card); z-index: 2;
}
.diff-fill {
  position: absolute; top: 0; bottom: 0; border-radius: 999px;
  animation: centerGrow 0.6s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.diff-scale { display: flex; justify-content: space-between; font-size: 0.68rem; color: var(--muted); }
.diff-alert {
  margin-top: 0.45rem; padding: 0.45rem 0.7rem;
  border: 1px solid var(--loss); border-left: 3px solid var(--loss); border-radius: 6px;
  background: rgba(196,96,93,0.08); font-size: 0.78rem; line-height: 1.4; color: var(--text);
}
.diff-alert-title { font-weight: 700; color: var(--loss); margin-bottom: 0.15rem; }
.diff-muted { color: var(--muted); }
.diff-tick { position: absolute; top: 0; bottom: 0; width: 1px; background: var(--line); }
.diff-value { position: absolute; top: -1.15rem; transform: translateX(-50%); font-size: 0.68rem; font-weight: 700; white-space: nowrap; color: var(--text); }

/* Refonte : accueil typographique, affiches de match, dock de navigation */
[data-testid="stSidebar"], [data-testid="collapsedControl"] { display:none !important; }
.block-container { max-width:1400px; padding-bottom:8rem; }
.brand { display:flex; justify-content:space-between; font-weight:700; letter-spacing:.12em; font-size:.8rem; border-bottom:1px solid var(--line-strong); padding-bottom:.8rem; }
.brand b { color:var(--pending); }
.hero { padding:3rem 0 2rem; }
.hero h1, .side b, .side em, .stApp h2, .stApp h3, .stat-value, .pick, .score-led { font-family:'Anton', sans-serif !important; font-weight:400; text-transform:uppercase; }
.hero h1 { font-size:clamp(3.5rem, 13vw, 11rem); line-height:.95; margin:0; padding:0; }
.hero h1 span { display:block; animation:rise .9s cubic-bezier(.16,1,.3,1) both; }
.hero h1 span + span { color:var(--primary); animation-delay:.12s; }
.hero p { color:var(--muted); }
[data-testid="stTabs"] [data-baseweb="tab-list"] { position:fixed; bottom:1rem; left:50%; transform:translateX(-50%); z-index:999; max-width:94vw; overflow-x:auto;
  background:var(--card); border:1px solid var(--line-strong); border-radius:999px; padding:.4rem; box-shadow:0 12px 40px #0008; }
[data-testid="stTabs"] [data-testid="stTabs"] [data-baseweb="tab-list"] { position:static; transform:none; box-shadow:none; width:max-content; }
[data-baseweb="tab"] { border-radius:999px; padding:0 1rem; white-space:nowrap; }
[data-baseweb="tab"][aria-selected="true"] { background:var(--primary); }
[data-baseweb="tab"][aria-selected="true"] p { color:#fff; }
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display:none; }
[data-testid="stTabs"] [data-baseweb="tab-panel"] { animation:none; }
.posters { display:grid; grid-template-columns:repeat(auto-fill, minmax(min(100%, 420px), 1fr)); gap:1rem; align-items:start; }
.poster { background:var(--card); border-radius:24px; padding:1.4rem; animation:rise .7s cubic-bezier(.16,1,.3,1) both; transition:translate .35s, background .35s; container-type:inline-size; }
.poster:hover { translate:0 -6px; background:var(--surface); }
.poster.spotlight { background:linear-gradient(135deg, var(--surface), var(--card)); padding:2rem; margin-bottom:1rem; }
.p-top { display:flex; flex-wrap:wrap; justify-content:space-between; gap:.5rem; font-size:.75rem; color:var(--muted); }
.duel { display:grid; grid-template-columns:1fr auto 1fr; align-items:center; margin:1.2rem 0; }
.duel i { color:var(--muted); padding:0 .5rem; }
.side { display:flex; flex-direction:column; min-width:0; }
.side:last-child { align-items:flex-end; text-align:right; }
.side small { color:var(--muted); font-size:.7rem; }
.side b { font-size:clamp(1.3rem, 8cqw, 4.5rem); line-height:1.2; }
.side em { font-style:normal; font-size:clamp(1.8rem, 11cqw, 6rem); line-height:1.1; color:var(--muted); }
.side.fav em { color:var(--pending); }
.strip-row { background:var(--card); border:0; border-radius:24px; }
.stat-value { font-size:2.2rem; }
.pick { font-size:1.6rem; }
.score-led { font-size:2.2rem; color:var(--win); animation:rise .45s both; }
.stamp { display:inline-block; border:1px solid var(--loss); color:var(--loss); border-radius:999px; padding:.3rem 1rem; }
@keyframes rise { from { opacity:0; transform:translateY(60px); } }
/* Clarté : titres mesurés, texte plus grand, mouvements discrets */
.brand { border:0; background:var(--card); border-radius:999px; padding:.8rem 1.4rem; }
.hero { padding:2rem 0 .8rem; }
.hero h1 { font:600 clamp(1.8rem, 3.5vw, 2.6rem)/1.2 var(--font-ui) !important; text-transform:none; letter-spacing:-.03em; animation:rise .6s both; }
.hero h1 em { font-style:normal; color:var(--pending); }
.hero p { font-size:.9rem; margin:.3rem 0 0; }
.sec { font-size:1.05rem; font-weight:600; margin:1.8rem 0 .7rem; }
.poster, .poster.spotlight { border-radius:18px; padding:1.3rem; background:var(--card); border:1px solid var(--line); }
.poster.spotlight { border-color:var(--pending); }
.poster:hover { translate:0 -3px; background:var(--card); border-color:var(--line-strong); }
.p-top { font-size:.85rem; }
.duel { margin:1rem 0; }
.side small { font-size:.8rem; }
.side b { font:700 clamp(1.1rem, 5.5cqw, 1.8rem)/1.3 var(--font-ui) !important; text-transform:none; }
.team-name {
    display: flex;
    align-items: center;
    gap: .5rem;
    min-width: 0;
}
.team-logo {
    display: inline-block;
    width: 26px !important;
    height: 26px !important;
    max-width: 26px !important;
    max-height: 26px !important;
    flex: 0 0 26px;
    object-fit: contain;
    vertical-align: middle;
}
.side:first-child .team-name { justify-content: flex-start; }
.side:last-child .team-name { justify-content: flex-end; }

.side em { font-size:clamp(2rem, 8cqw, 3rem); }
.side.fav small::after { content:" · favori du modèle"; color:var(--pending); }
.card-drawer summary { font-size:.9rem !important; }
.drawer-body, .odds-row, .kelly-line, .diff-box { font-size:.9rem; line-height:1.6; }
.stApp h2, .stApp h3, .pick { font-family:var(--font-ui) !important; font-weight:700; text-transform:none; letter-spacing:-.02em; }
.stat-value, .score-led { font-family:var(--font-ui) !important; font-weight:700; font-size:1.7rem; }
.stat-label { font-size:.78rem; }
/* Widgets natifs alignés sur le thème */
[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"], input, [data-testid="stNumberInput"] button,
[data-baseweb="popover"] > div, [data-baseweb="menu"], [role="listbox"], [data-testid="stPopoverBody"], .stButton button, [data-testid="stPopover"] button
  { background-color:var(--card) !important; color:var(--text) !important; }
.stApp label p, .stApp [data-testid="stMarkdownContainer"] li, [role="option"] { color:var(--text); }
.tbl-wrap { overflow:auto; max-height:460px; border:1px solid var(--line); border-radius:18px; background:var(--card); margin-bottom:1rem; }
.tbl { width:100%; border-collapse:collapse; font-size:.9rem; color:var(--text); }
.tbl th { position:sticky; top:0; background:var(--surface); text-align:left !important; }
.tbl th, .tbl td { padding:.6rem .9rem; border:0 !important; border-bottom:1px solid var(--line) !important; white-space:nowrap; }
.tbl tbody tr { animation:fade .45s both; transition:background .2s; }
.tbl tbody tr:nth-child(2) { animation-delay:.04s; } .tbl tbody tr:nth-child(3) { animation-delay:.08s; }
.tbl tbody tr:nth-child(4) { animation-delay:.12s; } .tbl tbody tr:nth-child(n+5) { animation-delay:.16s; }
.tbl tbody tr:hover { background:var(--surface); }
.inj-row { display:flex; justify-content:space-between; padding:.35rem 0; border-bottom:1px solid var(--line); animation:fade .5s both; }
@keyframes fade { from { opacity:0; transform:translateX(-14px); } }
@keyframes reveal { from { clip-path:inset(0 100% 0 0); } to { clip-path:inset(0 0 0 0); } }
[data-testid="stVegaLiteChart"] { animation:reveal 1s ease-out both; }
[data-testid="stTabs"] [data-baseweb="tab-panel"] { animation:fade .4s both; }
.sec { animation:fade .5s both; }
.pbar-home, .pbar-away { transition:width .5s; }
[data-baseweb="tab"] { transition:background .25s, transform .2s; }
[data-baseweb="tab"]:hover { transform:translateY(-2px); }
@supports (animation-timeline: view()) { .posters .poster { animation:rise both linear; animation-timeline:view(); animation-range:entry 0% entry 70%; } }
.warn { border:1px solid var(--loss); border-left-width:6px; border-radius:14px; padding:.9rem 1.1rem; margin-top:.8rem; line-height:1.6; }
.warn strong { color:var(--loss); display:block; font-size:1.15rem; }
.verdict { border-radius:12px; padding:.7rem 1rem; margin:.6rem 0; background:var(--surface); color:var(--muted); }
.verdict.go { color:var(--text); border:1px solid var(--win); animation:fade .6s both; }
.poster { position:relative; overflow:hidden; }
.side { cursor:pointer; border-radius:14px; padding:.5rem; transition:background .25s; overflow:hidden; }
.side:hover { background:var(--surface); transform:none; }
.side.mine { background:var(--surface); box-shadow:inset 0 0 0 1px var(--primary); }
.choice { text-align:center; font-weight:600; color:var(--primary); animation:fadeUp .4s ease both; }
[data-baseweb="select"] *, .stButton button *, [data-testid="stPopover"] button *, [data-testid="stCaptionContainer"] *,
[data-testid="stWidgetLabel"] *, [data-testid="stRadio"] *, [data-testid="stCheckbox"] *, [data-testid="stExpander"] summary *, [data-baseweb="tab"] p { color:var(--text) !important; }
[data-baseweb="tab"][aria-selected="true"] p { color:#fff !important; }
.stat { position:relative; overflow:hidden; }
.court { display:flex; align-items:center; gap:.5rem; margin:.4rem 0 .2rem; }
.track { position:relative; flex:1; height:12px; border-radius:99px; background:var(--away-bar); }
.fill { position:absolute; inset:0 auto 0 0; width:var(--p); border-radius:99px; background:var(--home-bar); animation:fillin 1.2s cubic-bezier(.3,1.4,.5,1) both; }
.bball {
    position: absolute;
    bottom: 2px;
    left: var(--p);
    translate: -50% 0;
    font-size: 1.6rem;
    line-height: 1;
    transform-origin: bottom;
    animation: bounce .55s cubic-bezier(.3,0,.7,1) infinite alternate;
    animation-play-state: paused;
}

.poster:hover .bball {
    animation-play-state: running;
}
.court { margin-top:1.8rem !important; }
.hoop { width:34px; height:38px; flex-shrink:0; }
.flip { display:inline-flex; transform:scaleX(-1); }
.mot { text-align:center; font-size:.8rem; color:var(--muted); margin-bottom:.4rem; }
.swish { display:inline-block; position:relative; margin-left:1rem; width:52px; height:58px; vertical-align:middle; }
.swish .hoop { width:52px; height:58px; }
.swish i { position:absolute; left:15px; top:0; font-style:normal; font-size:1.4rem; line-height:1; z-index:1; animation:shot 2.4s ease-in infinite; }
@keyframes fillin { from { width:50%; } }
@keyframes arrive { from { left:50%; } }
@keyframes bounce { 0% { transform:translateY(-24px) scale(1); } 85% { transform:translateY(0) scale(1); } 100% { transform:translateY(0) scale(1.18,.8); } }
@keyframes shot { 0% { transform:translate(60px,10px) rotate(0); opacity:0; } 15% { opacity:1; }
  45% { transform:translate(20px,-30px) rotate(-200deg); } 70% { transform:translate(0,6px) rotate(-360deg); opacity:1; }
  100% { transform:translate(0,48px) rotate(-420deg); opacity:0; } }
.duel { grid-template-columns:minmax(0,1fr) 2.5rem minmax(0,1fr); column-gap:.6rem; }
.duel i { text-align:center; padding:0; position:relative; z-index:2; }
.side b { overflow-wrap:anywhere; }

.num, .mono, .stat-value, .score-led, .pick, .side em, .ticker-chip .score, .ticker-chip .meta, .pbar, .diff-value, .hero h1 em {
  font-family:var(--font-mono) !important;
  font-variant-numeric:tabular-nums;
}
.stApp { background:var(--bg) !important; }
.hero h1, .sec, .stApp h2, .stApp h3 {
  font-family:'IBM Plex Serif', Georgia, serif !important;
  font-weight:600;
  letter-spacing:0;
  text-transform:none;
}
.hero h1 {
  font-size:clamp(2rem, 4vw, 3rem) !important;
  line-height:1.25 !important;
  animation:fadeUp .8s ease both;
}
.hero h1 em { color:var(--pending); }
.brand {
  border:1px solid var(--line-strong);
  border-radius:18px;
  background:var(--card);
}
.brand span {
  font-family:var(--font-ui) !important;
  text-transform:uppercase;
  letter-spacing:.18em;
}
.poster, .poster.spotlight {
  border:1px solid var(--line-strong);
  border-radius:24px 18px 26px 20px;
  background:var(--card);
  box-shadow:0 10px 30px color-mix(in srgb, var(--primary) 6%, transparent);
  animation:fadeUp .7s ease both;
  transition:translate .25s ease, background .25s, border-color .25s, box-shadow .25s;
}
.posters .poster { animation:fadeUp .7s ease both; animation-timeline:auto; }
.poster.spotlight { border-color:var(--primary); }
.poster:hover {
  translate:0 -3px;
  background:color-mix(in srgb, var(--card) 92%, var(--surface));
  border-color:var(--primary);
  box-shadow:0 16px 36px color-mix(in srgb, var(--primary) 10%, transparent);
}
.strip-row {
  border:1px solid var(--line-strong);
  border-radius:18px;
  background:var(--card);
  box-shadow:none;
}
.stat {
  animation:fadeUp .5s ease both;
  transition:background .25s;
}
.stat:hover { background:var(--surface); }
.side { border-radius:14px; }
.side:hover { background:var(--surface); transform:none; }
.warn, .verdict, .box, .diff-alert {
  border:1px solid var(--line-strong);
  border-radius:16px;
  box-shadow:none;
}
.warn { border-left:3px solid var(--loss); }
.verdict.go { border-color:var(--win); animation:fadeUp .5s ease both; }
.tbl-wrap {
  border:1px solid var(--line-strong);
  border-radius:18px;
}
.tbl th {
  background:var(--surface);
  color:var(--text);
  font-family:var(--font-ui) !important;
  border-bottom:1px solid var(--line-strong) !important;
}
.tbl tbody tr { animation:fadeUp .45s ease both; }
.card-drawer, .drawer-body, .odds-row, .kelly-line, .diff-box { border-radius:14px; }
button, input, select, textarea, .stButton button, [data-baseweb="tab"], [data-baseweb="select"] > div,
[data-baseweb="input"], [data-baseweb="base-input"], [data-testid="stNumberInput"] button,
[data-baseweb="popover"] > div, [data-testid="stPopover"] button, [data-testid="stTabs"] [data-baseweb="tab-list"],
.stAlert, [data-testid="stMetric"], [data-testid="stExpander"] { border-radius:12px !important; }
.stButton button, [data-baseweb="tab"] {
  border:1px solid var(--line-strong) !important;
  background:var(--card);
  box-shadow:none;
  font-family:var(--font-ui) !important;
  font-weight:600;
  transition:translate .2s ease, background .2s, border-color .2s;
}
.stButton button:hover, [data-baseweb="tab"]:hover {
  translate:0 -1px;
  transform:none;
  background:var(--surface);
  border-color:var(--primary);
}
.stButton button:active, [data-baseweb="tab"]:active { translate:0 1px; }
[data-testid="stTabs"] [data-baseweb="tab-list"] {
  border:1px solid var(--line-strong);
  border-radius:999px;
  box-shadow:none;
}
[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"],
[data-testid="stNumberInput"] button, [data-baseweb="popover"] > div, [data-testid="stPopover"] button {
  border:1px solid var(--line-strong) !important;
  box-shadow:none;
}
[data-baseweb="select"] > div:focus-within, [data-baseweb="input"]:focus-within,
[data-baseweb="base-input"]:focus-within, .stButton button:focus-visible, [data-baseweb="tab"]:focus-visible {
  outline:2px solid var(--primary);
  outline-offset:2px;
}
.pbar-home, .pbar-away { transition:width .6s ease; }
.fill { animation:fillin 1.2s ease both; }
[data-testid="stVegaLiteChart"] { animation:fadeUp .8s ease both; }
[data-testid="stTabs"] [data-baseweb="tab-panel"] { animation:fadeUp .5s ease both; }
.team-logo { transition:transform .25s ease; }
.side:hover .team-logo { transform:translateY(-2px); }
.rail-shell {
  border:1px solid var(--line-strong);
  border-radius:20px;
  animation:none;
  background:var(--card);
}
.ticker-chip {
  border:1px solid var(--line-strong);
  border-radius:16px 20px 14px 22px;
  cursor:pointer;
  transition:transform .25s ease, border-color .25s, background .25s;
}
.ticker-chip:hover { transform:translateY(-2px); background:var(--surface); }
.ticker-chip-active { box-shadow:inset 0 0 0 1px var(--primary); }
.line-toast {
  position:fixed; right:16px; bottom:16px; z-index:10000; max-width:min(420px,90vw);
  padding:10px 14px; border:1px solid var(--line-strong); border-radius:18px;
  background:var(--card); color:var(--text);
  box-shadow:0 12px 30px color-mix(in srgb, var(--primary) 8%, transparent);
  font-family:var(--font-mono) !important; font-size:.75rem; line-height:1.4;
  opacity:0; transform:translateY(8px); pointer-events:none;
  transition:opacity .25s ease, transform .25s ease;
}
.line-toast-show { opacity:1; transform:translateY(0); }
.spark-line {
  position:fixed; width:6px; height:6px; border:1px solid; border-radius:50%;
  z-index:9999; pointer-events:none;
}
.hoop-line { width:44px; height:54px; flex-shrink:0; }
.bball {
  width:34px; height:34px;
  animation:ballFloat 1.2s ease-in-out infinite alternate;
  animation-play-state:paused;
}
.poster:hover .bball { animation-play-state:running; }
.bball .ball-line { display:block; width:34px; height:34px; }
.hero-scene { width:120px; height:140px; margin-left:1rem; vertical-align:middle; overflow:visible; }
.hero-scene .line-draw path {
  stroke-dasharray:600;
  stroke-dashoffset:600;
  animation:lineDraw 2.4s ease forwards;
}
.hero-scene .float-slow, .hero-scene .float-slower {
  transform-box:fill-box;
  transform-origin:center;
}
.hero-scene .float-slow { animation:floatSlow 7s ease-in-out infinite; }
.hero-scene .float-slower { animation:floatSlow 9s ease-in-out infinite reverse; }
@keyframes fadeUp {
  from { opacity:0; transform:translateY(8px); }
  to { opacity:1; transform:translateY(0); }
}
@keyframes lineDraw { to { stroke-dashoffset:0; } }
@keyframes floatSlow {
  0%, 100% { transform:translateY(0); }
  50% { transform:translateY(-4px); }
}
@keyframes ballFloat {
  from { transform:translateY(-4px); }
  to { transform:translateY(2px); }
}

.ticker-chip { min-width:190px; }
.ticker-chip.win { background:color-mix(in srgb, var(--win) 10%, var(--card)); border-color:var(--win); }
.ticker-chip.loss { background:color-mix(in srgb, var(--loss) 10%, var(--card)); border-color:var(--loss); }
.ticker-chip.pending { background:color-mix(in srgb, var(--pending) 12%, var(--card)); border-color:var(--pending); }
.ticker-status {
  display:inline-block; align-self:flex-start; margin-bottom:.3rem; padding:.12rem .45rem;
  border-radius:999px; font-family:var(--font-ui) !important; font-size:.65rem;
  font-weight:700; letter-spacing:.08em; text-transform:uppercase;
}
.ticker-chip.win .ticker-status { background:var(--win); color:var(--bg); }
.ticker-chip.loss .ticker-status { background:var(--loss); color:var(--bg); }
.ticker-chip.pending .ticker-status { background:var(--pending); color:var(--bg); }
.badge { font-weight:700; }
.badge-win { background:color-mix(in srgb, var(--win) 12%, var(--card)); }
.badge-loss { background:color-mix(in srgb, var(--loss) 12%, var(--card)); }
.badge-pending { background:color-mix(in srgb, var(--pending) 14%, var(--card)); }
.hero-scene { width:110px; height:130px; }

body { background:var(--bg) !important; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background:transparent !important; }
.block-container { position:relative; isolation:isolate; }
.block-container > *:not(#celestial-bg) { position:relative; z-index:1; }
#celestial-bg { position:fixed; inset:0; z-index:0; pointer-events:none; overflow:hidden; }
[data-testid="stDataFrame"], [data-testid="stTable"], [data-testid="stVegaLiteChart"], [data-testid="stPlotlyChart"] {
  border:1px solid var(--line-strong); border-radius:18px; overflow:hidden; background:var(--card);
}
.stAlert, [data-testid="stAlert"] { border:1px solid var(--line-strong); border-radius:16px; background:var(--card); }
[data-testid="stMetric"] { border:1px solid var(--line-strong); border-radius:18px; background:var(--card); padding:1rem; }
[data-testid="stExpander"] { border:1px solid var(--line-strong); border-radius:16px; background:var(--card); }

.num, .mono, .stat-value, .score-led, .pick, .side em, .ticker-chip .score, .ticker-chip .meta, .pbar, .diff-value, .hero h1 em {
  font-family:var(--font-mono) !important;
  font-variant-numeric:tabular-nums;
}
body { background:var(--bg) !important; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background:transparent !important; }
.block-container { position:relative; isolation:isolate; }
.block-container > *:not(#celestial-bg) { position:relative; z-index:1; }
#celestial-bg { position:fixed; inset:0; z-index:0; pointer-events:none; overflow:hidden; }
#celestial-bg svg { display:block; width:100%; height:100%; }
.constellation-star, .constellation-line { animation:starFade .45s ease both; }
@keyframes starFade { from { opacity:0; } to { opacity:1; } }
.hero h1, .sec, .stApp h2, .stApp h3 {
  font-family:'IBM Plex Serif', Georgia, serif !important;
  font-weight:600;
  letter-spacing:0;
  text-transform:none;
}
.hero h1 {
  font-size:clamp(2.2rem, 4vw, 3.2rem) !important;
  line-height:1.2 !important;
  animation:fadeUp .8s ease both;
}
.hero h1 em { color:var(--pending); }
.brand {
  border:1px solid var(--line-strong);
  border-radius:18px;
  background:var(--card);
}
.brand span {
  font-family:var(--font-ui) !important;
  text-transform:uppercase;
  letter-spacing:.18em;
}
.poster, .poster.spotlight {
  border:1px solid var(--line-strong);
  border-radius:24px 18px 26px 20px;
  background:var(--card);
  box-shadow:0 10px 30px color-mix(in srgb, var(--primary) 5%, transparent);
  animation:fadeUp .7s ease both;
  transition:translate .25s ease, background .25s, border-color .25s, box-shadow .25s;
}
.posters .poster { animation:fadeUp .7s ease both; animation-timeline:auto; }
.poster.spotlight { border-color:var(--primary); }
.poster:hover {
  translate:0 -3px;
  background:color-mix(in srgb, var(--card) 94%, var(--surface));
  border-color:var(--primary);
  box-shadow:0 16px 36px color-mix(in srgb, var(--primary) 8%, transparent);
}
.strip-row {
  border:1px solid var(--line-strong);
  border-radius:18px;
  background:var(--card);
  box-shadow:none;
}
.stat {
  animation:fadeUp .5s ease both;
  transition:background .25s;
}
.stat:hover { background:var(--surface); }
.side { border-radius:14px; }
.side:hover { background:var(--surface); transform:none; }
.warn, .verdict, .box, .diff-alert {
  border:1px solid var(--line-strong);
  border-radius:16px;
  box-shadow:none;
}
.warn { border-left:3px solid var(--loss); }
.verdict.go { border-color:var(--win); animation:fadeUp .5s ease both; }
.tbl-wrap {
  border:1px solid var(--line-strong);
  border-radius:18px;
}
.tbl th {
  background:var(--surface);
  color:var(--text);
  font-family:var(--font-ui) !important;
  border-bottom:1px solid var(--line-strong) !important;
}
.tbl tbody tr { animation:fadeUp .45s ease both; }
.card-drawer, .drawer-body, .odds-row, .kelly-line, .diff-box { border-radius:14px; }
button, input, select, textarea, .stButton button, [data-baseweb="tab"], [data-baseweb="select"] > div,
[data-baseweb="input"], [data-baseweb="base-input"], [data-testid="stNumberInput"] button,
[data-baseweb="popover"] > div, [data-testid="stPopover"] button, [data-testid="stTabs"] [data-baseweb="tab-list"],
.stAlert, [data-testid="stMetric"], [data-testid="stExpander"] { border-radius:12px !important; }
.stButton button, [data-baseweb="tab"] {
  border:1px solid var(--line-strong) !important;
  background:var(--card);
  box-shadow:none;
  font-family:var(--font-ui) !important;
  font-weight:600;
  transition:translate .2s ease, background .2s, border-color .2s;
}
.stButton button:hover, [data-baseweb="tab"]:hover {
  translate:0 -1px;
  transform:none;
  background:var(--surface);
  border-color:var(--primary);
}
.stButton button:active, [data-baseweb="tab"]:active { translate:0 1px; }
[data-testid="stTabs"] [data-baseweb="tab-list"] {
  border:1px solid var(--line-strong);
  border-radius:999px;
  box-shadow:none;
}
[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"],
[data-testid="stNumberInput"] button, [data-baseweb="popover"] > div, [data-testid="stPopover"] button {
  border:1px solid var(--line-strong) !important;
  box-shadow:none;
}
[data-baseweb="select"] > div:focus-within, [data-baseweb="input"]:focus-within,
[data-baseweb="base-input"]:focus-within, .stButton button:focus-visible, [data-baseweb="tab"]:focus-visible {
  outline:2px solid var(--primary);
  outline-offset:2px;
}
.pbar-home, .pbar-away { transition:width .6s ease; }
.fill { animation:fillin 1.2s ease both; }
[data-testid="stVegaLiteChart"] { animation:fadeUp .8s ease both; }
[data-testid="stTabs"] [data-baseweb="tab-panel"] { animation:fadeUp .5s ease both; }
.team-logo { transition:transform .25s ease; }
.side:hover .team-logo { transform:translateY(-2px); }
.rail-shell {
  border:1px solid var(--line-strong);
  border-radius:20px;
  animation:none;
  background:var(--card);
}
.ticker-chip {
  min-width:190px;
  border:1px solid var(--line-strong);
  border-radius:16px 20px 14px 22px;
  cursor:pointer;
  transition:transform .25s ease, border-color .25s, background .25s;
}
.ticker-chip:hover { transform:translateY(-2px); background:var(--surface); }
.ticker-chip.win { background:color-mix(in srgb, var(--win) 10%, var(--card)); border-color:var(--win); }
.ticker-chip.loss { background:color-mix(in srgb, var(--loss) 10%, var(--card)); border-color:var(--loss); }
.ticker-chip.pending { background:color-mix(in srgb, var(--pending) 12%, var(--card)); border-color:var(--pending); }
.ticker-chip-active { box-shadow:inset 0 0 0 1px var(--primary); }
.ticker-status {
  display:inline-block; align-self:flex-start; margin-bottom:.3rem; padding:.12rem .45rem;
  border-radius:999px; font-family:var(--font-ui) !important; font-size:.65rem;
  font-weight:700; letter-spacing:.08em; text-transform:uppercase;
}
.ticker-chip.win .ticker-status { background:var(--win); color:var(--bg); }
.ticker-chip.loss .ticker-status { background:var(--loss); color:var(--bg); }
.ticker-chip.pending .ticker-status { background:var(--pending); color:var(--bg); }
.badge { font-weight:700; }
.badge-win { background:color-mix(in srgb, var(--win) 12%, var(--card)); }
.badge-loss { background:color-mix(in srgb, var(--loss) 12%, var(--card)); }
.badge-pending { background:color-mix(in srgb, var(--pending) 14%, var(--card)); }
.line-toast {
  position:fixed; right:16px; bottom:16px; z-index:10000; max-width:min(420px,90vw);
  padding:10px 14px; border:1px solid var(--line-strong); border-radius:18px;
  background:var(--card); color:var(--text);
  box-shadow:0 12px 30px color-mix(in srgb, var(--primary) 8%, transparent);
  font-family:var(--font-mono) !important; font-size:.75rem; line-height:1.4;
  opacity:0; transform:translateY(8px); pointer-events:none;
  transition:opacity .25s ease, transform .25s ease;
}
.line-toast-show { opacity:1; transform:translateY(0); }
.spark-line {
  position:fixed; width:5px; height:5px; border:1px solid; border-radius:50%;
  z-index:9999; pointer-events:none;
}
.hoop-line { width:44px; height:54px; flex-shrink:0; }
.bball {
  width:34px; height:34px;
  animation:ballFloat 1.6s ease-in-out infinite alternate;
  animation-play-state:paused;
}
.poster:hover .bball { animation-play-state:running; }
.bball .ball-line { display:block; width:34px; height:34px; transform:rotate(-8deg); }
.hero-scene { width:120px; height:140px; margin-left:1rem; vertical-align:middle; overflow:visible; }
.hero-scene .line-draw path {
  stroke-dasharray:600;
  stroke-dashoffset:600;
  animation:lineDraw 2.4s ease forwards;
}
.hero-scene .float-slow, .hero-scene .float-slower {
  transform-box:fill-box;
  transform-origin:center;
}
.hero-scene .float-slow { animation:floatSlow 7s ease-in-out infinite; }
.hero-scene .float-slower { animation:floatSlow 9s ease-in-out infinite reverse; }
[data-testid="stDataFrame"], [data-testid="stTable"], [data-testid="stVegaLiteChart"], [data-testid="stPlotlyChart"] {
  border:1px solid var(--line-strong); border-radius:18px; overflow:hidden; background:var(--card);
}
.stAlert, [data-testid="stAlert"] { border:1px solid var(--line-strong); border-radius:16px; background:var(--card); }
[data-testid="stMetric"] { border:1px solid var(--line-strong); border-radius:18px; background:var(--card); padding:1rem; }
[data-testid="stExpander"] { border:1px solid var(--line-strong); border-radius:16px; background:var(--card); }
@keyframes fadeUp {
  from { opacity:0; transform:translateY(8px); }
  to { opacity:1; transform:translateY(0); }
}
@keyframes lineDraw { to { stroke-dashoffset:0; } }
@keyframes floatSlow {
  0%, 100% { transform:translateY(0); }
  50% { transform:translateY(-4px); }
}
@keyframes ballFloat {
  from { transform:translateY(-4px); }
  to { transform:translateY(2px); }
}

.num, .mono, .stat-value, .score-led, .pick, .side em, .ticker-chip .score, .ticker-chip .meta, .pbar, .diff-value, .hero h1 em {
  font-family:var(--font-mono) !important;
  font-variant-numeric:tabular-nums;
}
body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background:var(--bg) !important; }
#celestial-bg { display:none !important; }
.hero h1, .sec, .stApp h2, .stApp h3 {
  font-family:'IBM Plex Serif', Georgia, serif !important;
  font-weight:600;
  letter-spacing:0;
  text-transform:none;
}
.hero h1 {
  font-size:clamp(2rem, 4vw, 3rem) !important;
  line-height:1.25 !important;
  animation:fadeUp .7s ease both;
}
.hero h1 em { color:var(--pending); }
.brand {
  border:1px solid var(--line-strong);
  border-radius:16px;
  background:var(--card);
}
.brand-identity { display:inline-flex; align-items:center; gap:.5rem; }
.brand-ball { width:22px; height:22px; flex-shrink:0; }
.brand span {
  font-family:var(--font-ui) !important;
  text-transform:uppercase;
  letter-spacing:.14em;
}
.poster, .poster.spotlight {
  border:1px solid var(--line-strong);
  border-radius:18px;
  background:var(--card);
  box-shadow:none;
  animation:fadeUp .6s ease both;
  transition:translate .2s ease, background .2s, border-color .2s;
}
.posters .poster { animation:fadeUp .6s ease both; animation-timeline:auto; }
.poster.spotlight { border-color:var(--primary); }
.poster:hover {
  translate:0 -2px;
  background:color-mix(in srgb, var(--card) 94%, var(--surface));
  border-color:var(--primary);
}
.strip-row {
  border:1px solid var(--line-strong);
  border-radius:16px;
  background:var(--card);
  box-shadow:none;
}
.stat {
  animation:fadeUp .45s ease both;
  transition:background .2s;
}
.stat:hover { background:var(--surface); }
.side { border-radius:12px; }
.side:hover { background:var(--surface); transform:none; }
.warn, .verdict, .box, .diff-alert {
  border:1px solid var(--line-strong);
  border-radius:14px;
  box-shadow:none;
}
.warn { border-left:3px solid var(--loss); }
.verdict.go { border-color:var(--win); animation:fadeUp .45s ease both; }
.tbl-wrap {
  border:1px solid var(--line-strong);
  border-radius:16px;
}
.tbl th {
  background:var(--surface);
  color:var(--text);
  font-family:var(--font-ui) !important;
  border-bottom:1px solid var(--line-strong) !important;
}
.tbl tbody tr { animation:fadeUp .4s ease both; }
.card-drawer, .drawer-body, .odds-row, .kelly-line, .diff-box { border-radius:12px; }
button, input, select, textarea, .stButton button, [data-baseweb="tab"], [data-baseweb="select"] > div,
[data-baseweb="input"], [data-baseweb="base-input"], [data-testid="stNumberInput"] button,
[data-baseweb="popover"] > div, [data-testid="stPopover"] button, [data-testid="stTabs"] [data-baseweb="tab-list"],
.stAlert, [data-testid="stMetric"], [data-testid="stExpander"] { border-radius:10px !important; }
.stButton button, [data-baseweb="tab"] {
  border:1px solid var(--line-strong) !important;
  background:var(--card);
  box-shadow:none;
  font-family:var(--font-ui) !important;
  font-weight:600;
  transition:translate .2s ease, background .2s, border-color .2s;
}
.stButton button:hover, [data-baseweb="tab"]:hover {
  translate:0 -1px;
  transform:none;
  background:var(--surface);
  border-color:var(--primary);
}
.stButton button:active, [data-baseweb="tab"]:active { translate:0 1px; }
[data-testid="stTabs"] [data-baseweb="tab-list"] {
  border:1px solid var(--line-strong);
  border-radius:999px;
  box-shadow:none;
}
[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"],
[data-testid="stNumberInput"] button, [data-baseweb="popover"] > div, [data-testid="stPopover"] button {
  border:1px solid var(--line-strong) !important;
  box-shadow:none;
}
[data-baseweb="select"] > div:focus-within, [data-baseweb="input"]:focus-within,
[data-baseweb="base-input"]:focus-within, .stButton button:focus-visible, [data-baseweb="tab"]:focus-visible {
  outline:2px solid var(--primary);
  outline-offset:2px;
}
.pbar-home, .pbar-away { transition:width .5s ease; }
.fill { animation:fillin 1s ease both; }
[data-testid="stVegaLiteChart"] { animation:fadeUp .7s ease both; }
[data-testid="stTabs"] [data-baseweb="tab-panel"] { animation:fadeUp .45s ease both; }
.team-logo { transition:transform .2s ease; }
.side:hover .team-logo { transform:translateY(-2px); }
.rail-shell {
  border:1px solid var(--line-strong);
  border-radius:18px;
  animation:none;
  background:var(--card);
}
.ticker-chip {
  min-width:190px;
  border:1px solid var(--line-strong);
  border-radius:14px;
  cursor:pointer;
  transition:transform .2s ease, border-color .2s, background .2s;
}
.ticker-chip:hover { transform:translateY(-2px); background:var(--surface); }
.ticker-chip.win { background:color-mix(in srgb, var(--win) 10%, var(--card)); border-color:var(--win); }
.ticker-chip.loss { background:color-mix(in srgb, var(--loss) 10%, var(--card)); border-color:var(--loss); }
.ticker-chip.pending { background:color-mix(in srgb, var(--pending) 12%, var(--card)); border-color:var(--pending); }
.ticker-chip-active { box-shadow:inset 0 0 0 1px var(--primary); }
.ticker-status {
  display:inline-block; align-self:flex-start; margin-bottom:.3rem; padding:.12rem .45rem;
  border-radius:6px; font-family:var(--font-ui) !important; font-size:.65rem;
  font-weight:700; letter-spacing:.08em; text-transform:uppercase;
}
.ticker-chip.win .ticker-status { background:var(--win); color:var(--bg); }
.ticker-chip.loss .ticker-status { background:var(--loss); color:var(--bg); }
.ticker-chip.pending .ticker-status { background:var(--pending); color:var(--bg); }
.badge { font-weight:700; border-radius:6px; }
.badge-win { background:color-mix(in srgb, var(--win) 12%, var(--card)); }
.badge-loss { background:color-mix(in srgb, var(--loss) 12%, var(--card)); }
.badge-pending { background:color-mix(in srgb, var(--pending) 14%, var(--card)); }
.line-toast {
  position:fixed; right:16px; bottom:16px; z-index:10000; max-width:min(420px,90vw);
  padding:10px 14px; border:1px solid var(--line-strong); border-radius:16px;
  background:var(--card); color:var(--text);
  box-shadow:0 12px 30px color-mix(in srgb, var(--primary) 8%, transparent);
  font-family:var(--font-mono) !important; font-size:.75rem; line-height:1.4;
  opacity:0; transform:translateY(8px); pointer-events:none;
  transition:opacity .2s ease, transform .2s ease;
}
.line-toast-show { opacity:1; transform:translateY(0); }
.hoop-line { width:44px; height:54px; flex-shrink:0; }
.bball {
  width:34px; height:34px;
  animation:none;
  transition:transform .2s ease;
}
.poster:hover .bball { transform:translateY(-2px); }
.bball .ball-line { display:block; width:34px; height:34px; transform:none; }
.hero-scene { width:96px; height:96px; margin-left:1rem; vertical-align:middle; overflow:visible; }
.hero-scene .line-draw path {
  stroke-dasharray:600;
  stroke-dashoffset:600;
  animation:lineDraw 2s ease forwards;
}
[data-testid="stDataFrame"], [data-testid="stTable"], [data-testid="stVegaLiteChart"], [data-testid="stPlotlyChart"] {
  border:1px solid var(--line-strong); border-radius:16px; overflow:hidden; background:var(--card);
}
.stAlert, [data-testid="stAlert"] { border:1px solid var(--line-strong); border-radius:14px; background:var(--card); }
[data-testid="stMetric"] { border:1px solid var(--line-strong); border-radius:16px; background:var(--card); padding:1rem; }
[data-testid="stExpander"] { border:1px solid var(--line-strong); border-radius:14px; background:var(--card); }
@keyframes fadeUp {
  from { opacity:0; transform:translateY(8px); }
  to { opacity:1; transform:translateY(0); }
}
@keyframes lineDraw { to { stroke-dashoffset:0; } }

.stat-value, .score-led, .ticker-chip .score { animation:numberIn .45s ease both; }
.poster:hover .hoop-line path, .poster:hover .ball-line path {
  stroke-dasharray:600;
  stroke-dashoffset:600;
  animation:lineDraw 1.2s ease forwards;
}
.fill { transition:filter .25s ease; }
.poster:hover .fill, .pbar:hover .pbar-home, .pbar:hover .pbar-away { filter:brightness(1.08); }
.ticker-chip-active .ticker-status { animation:statusPulse .6s ease; }
.pbar-home, .pbar-away {
  color:var(--bg) !important;
  transition:width .5s ease, filter .25s ease;
}
@keyframes numberIn {
  from { opacity:0; transform:translateY(4px); }
  to { opacity:1; transform:translateY(0); }
}
@keyframes statusPulse { 50% { transform:scale(1.08); } }

/* Refonte éditoriale : un tableau de bord lisible, sans surcharge */
.block-container { max-width:1360px; padding-top:1.25rem; }
.brand {
  align-items:center; gap:1rem; border:1px solid var(--line-strong); border-radius:20px;
  background:var(--card); padding:1rem 1.25rem;
}
.brand-identity { display:inline-flex; align-items:center; gap:.65rem; }
.brand-ball { width:26px; height:26px; flex-shrink:0; }
.brand-tagline { color:var(--muted); font-size:.72rem; letter-spacing:.08em; text-transform:uppercase; }
.hero {
  display:grid; grid-template-columns:minmax(0,1fr) auto; gap:1rem 2rem;
  align-items:center; padding:2.8rem 0 1.5rem;
}
.hero-copy { min-width:0; }
.hero-kicker, .eyebrow {
  display:inline-block; color:var(--pending); font-family:var(--font-mono);
  font-size:.68rem; font-weight:700; letter-spacing:.14em; text-transform:uppercase;
}
.hero h1 {
  max-width:850px; margin:.55rem 0 .65rem;
  font-size:clamp(2.4rem,5vw,4.2rem) !important; line-height:1.08 !important;
  letter-spacing:-.035em !important;
}
.hero h1 em { color:var(--away-bar); }
.hero p { max-width:680px; margin:0; color:var(--muted); font-size:.98rem; line-height:1.6; }
.hero-meta { display:inline-block; margin-top:1rem; color:var(--muted); font-size:.75rem; }
.hero-scene { width:150px; height:150px; margin:0; opacity:.85; }
.hero .warn {
  grid-column:1/-1; margin-top:.5rem; border:1px solid var(--line-strong);
  border-left:3px solid var(--pending); border-radius:16px; background:var(--card-2); color:var(--muted);
}
.warn strong { color:var(--text); }

.results-hero {
  position:relative; overflow:hidden; display:grid; grid-template-columns:minmax(0,1fr) 220px;
  gap:2rem; padding:2rem; border:1px solid var(--line-strong); border-radius:26px;
  background:linear-gradient(135deg,var(--card),var(--card-2));
  box-shadow:0 18px 50px color-mix(in srgb,var(--primary) 7%,transparent);
  animation:fadeUp .65s ease both;
}
.results-hero::before {
  content:""; position:absolute; right:-100px; top:-145px; width:360px; height:360px;
  border:1px solid var(--line-strong); border-radius:50%; pointer-events:none;
  box-shadow:0 0 0 28px color-mix(in srgb,var(--primary) 3%,transparent),0 0 0 29px var(--line);
}
.results-hero > * { position:relative; z-index:1; }
.results-hero-copy { min-width:0; }
.results-hero h2 {
  margin:.45rem 0 .35rem; font-size:clamp(1.45rem,2.5vw,2.15rem) !important;
  line-height:1.2 !important; letter-spacing:-.025em !important;
}
.results-hero-copy > p { margin:0; color:var(--muted); font-size:.9rem; }
.result-metrics { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:.75rem; margin:1.4rem 0; }
.result-metric {
  padding:.8rem 1rem; border:1px solid var(--line); border-radius:14px;
  background:color-mix(in srgb,var(--card) 82%,var(--surface));
}
.result-metric span { display:block; color:var(--muted); font-size:.72rem; font-weight:600; }
.result-metric strong { display:block; margin-top:.2rem; font-family:var(--font-mono); font-size:1.8rem; line-height:1.1; }
.result-metric.win strong { color:var(--win); }
.result-metric.loss strong { color:var(--loss); }
.result-metric.pending strong { color:var(--pending); }
.results-hero-footer { display:flex; flex-wrap:wrap; align-items:center; gap:.65rem; }
.results-legend { display:inline-flex; flex-wrap:wrap; gap:.3rem; }
.results-ring { display:flex; align-items:center; justify-content:center; }
.results-ring .ring-wrap { flex-direction:column; gap:.8rem; text-align:center; }
.results-ring .ring-svg { width:150px; height:150px; }
.results-ring .ring-prog { stroke-width:5; }
.results-ring .stat-value { font-size:2rem !important; }
.results-ring .stat-label { font-size:.72rem; }
.results-section-head { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:end; gap:.75rem; margin:2rem 0 1rem; }
.results-section-head h3 { margin:.25rem 0 0; font-size:1.45rem !important; }
.results-count { color:var(--muted); font-size:.78rem; }
.result-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr)); gap:1rem; align-items:start; }
.result-card {
  position:relative; padding:1.2rem; border:1px solid var(--line-strong); border-radius:20px;
  background:var(--card); animation:fadeUp .55s ease both;
  transition:translate .2s ease,border-color .2s ease,box-shadow .2s ease;
}
.result-card:hover {
  translate:0 -3px; border-color:var(--primary);
  box-shadow:0 14px 30px color-mix(in srgb,var(--primary) 8%,transparent);
}
.result-card.win { border-top:3px solid var(--win); }
.result-card.loss { border-top:3px solid var(--loss); }
.result-card.pending { border-top:3px solid var(--pending); }
.result-card-top { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:.5rem; }
.result-status {
  display:inline-block; padding:.18rem .55rem; border-radius:999px;
  font-size:.66rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase;
}
.result-card.win .result-status { color:var(--win); background:color-mix(in srgb,var(--win) 13%,var(--card)); }
.result-card.loss .result-status { color:var(--loss); background:color-mix(in srgb,var(--loss) 13%,var(--card)); }
.result-card.pending .result-status { color:var(--pending); background:color-mix(in srgb,var(--pending) 14%,var(--card)); }
.result-date { color:var(--muted); font-size:.72rem; }
.result-match { display:grid; grid-template-columns:minmax(0,1fr) auto minmax(0,1fr); gap:.75rem; align-items:center; margin:1.1rem 0; }
.result-team { display:flex; align-items:center; gap:.55rem; min-width:0; }
.result-team-away { flex-direction:row-reverse; text-align:right; }
.result-team small { display:block; color:var(--muted); font-size:.65rem; }
.result-team strong { display:block; font-size:.88rem; line-height:1.25; overflow-wrap:anywhere; }
.result-team .team-logo { width:30px !important; height:30px !important; max-width:30px !important; max-height:30px !important; flex-basis:30px; }
.result-score { font-size:1.25rem; font-weight:700; white-space:nowrap; }
.result-score i { padding:0 .25rem; color:var(--muted); font-style:normal; font-weight:400; }
.result-prediction, .result-actual {
  display:flex; flex-wrap:wrap; justify-content:space-between; align-items:baseline; gap:.35rem .6rem;
  padding:.48rem 0; border-top:1px solid var(--line); font-size:.8rem;
}
.result-prediction > span, .result-actual > span { color:var(--muted); }
.result-prediction strong, .result-actual strong { font-weight:600; }
.result-prediction em { color:var(--pending); font-style:normal; font-weight:700; }
.result-card .pbar { height:16px; margin:.8rem 0 .35rem; font-size:.62rem; }
.result-card .pbar-home, .result-card .pbar-away { padding-left:.4rem; padding-right:.4rem; }
.result-drawer { margin-top:.6rem; border-top:1px solid var(--line); padding-top:.6rem; }
.result-drawer summary { cursor:pointer; color:var(--muted); font-size:.78rem; list-style:none; user-select:none; }
.result-drawer summary::-webkit-details-marker { display:none; }
.result-drawer summary::before { content:"＋"; display:inline-block; margin-right:.35rem; color:var(--primary); }
.result-drawer[open] summary::before { content:"−"; }
.result-drawer summary:hover { color:var(--text); }
.result-drawer-body { padding-top:.5rem; }
.result-card:hover .team-logo { transform:translateY(-2px); }

/* Navigation et composants natifs */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
  border:1px solid var(--line-strong); border-radius:999px; background:var(--card);
  box-shadow:0 12px 40px color-mix(in srgb,var(--primary) 12%,transparent); padding:.35rem;
}
[data-testid="stTabs"] [data-baseweb="tab-panel"] [data-baseweb="tab-list"] {
  position:static; transform:none; left:auto; bottom:auto; max-width:none; width:max-content;
  box-shadow:none; background:transparent; border:0; padding:0;
}
[data-baseweb="tab"] { border-radius:999px !important; }
[data-baseweb="tab"][aria-selected="true"] { background:var(--text) !important; border-color:var(--text) !important; }
[data-baseweb="tab"][aria-selected="true"] p { color:var(--bg) !important; }
.stButton button, [data-testid="stMetric"], [data-testid="stExpander"], .stAlert, [data-testid="stAlert"] {
  border-radius:16px !important;
}
.tbl-wrap { border-radius:18px; }

@media (max-width:800px) {
  .brand { align-items:flex-start; flex-direction:column; gap:.55rem; }
  .hero { grid-template-columns:1fr; padding-top:2rem; }
  .hero-scene { width:100px; height:100px; }
  .results-hero { grid-template-columns:1fr; gap:1.25rem; padding:1.35rem; }
  .results-ring { justify-content:flex-start; }
  .results-ring .ring-wrap { flex-direction:row; text-align:left; }
  .results-ring .ring-svg { width:110px; height:110px; }
}
@media (max-width:520px) {
  .result-metrics { gap:.45rem; }
  .result-metric { padding:.65rem .55rem; }
  .result-metric strong { font-size:1.45rem; }
  .result-match { grid-template-columns:1fr; gap:.65rem; }
  .result-team-away { flex-direction:row; text-align:left; }
  .result-score { text-align:center; }
  .results-hero-footer { align-items:flex-start; flex-direction:column; }
}

/* Version compacte des résultats et cartes Matchs unifiées */
.results-hero-compact { grid-template-columns:minmax(0,1fr) auto; gap:1.25rem; padding:1.35rem 1.5rem; box-shadow:none; }
.results-hero-compact::before { display:none; }
.results-hero-compact h2 { font-size:1.35rem !important; }
.results-hero-compact .result-metrics { min-width:330px; margin:0; }
.results-hero-compact .result-metric { padding:.6rem .75rem; }
.results-hero-compact .result-metric strong { font-size:1.4rem; }
.results-section-head-compact { margin:1.25rem 0 .65rem; }
.results-section-head-compact h3 { font-size:1.15rem !important; }
.result-list { display:grid; gap:.5rem; }
.result-row {
  display:grid; grid-template-columns:105px minmax(0,1.5fr) minmax(0,1fr) auto; gap:.75rem;
  align-items:center; padding:.65rem .8rem; border:1px solid var(--line);
  border-left:3px solid var(--muted); border-radius:12px; background:var(--card);
  animation:fadeUp .4s ease both; transition:background .2s,border-color .2s;
}
.result-row:hover { background:var(--card-2); border-color:var(--line-strong); }
.result-row.win { border-left-color:var(--win); }
.result-row.loss { border-left-color:var(--loss); }
.result-row.pending { border-left-color:var(--pending); }
.result-row .result-status { font-size:.58rem; padding:.14rem .4rem; }
.result-row.win .result-status { color:var(--win); background:color-mix(in srgb,var(--win) 13%,var(--card)); }
.result-row.loss .result-status { color:var(--loss); background:color-mix(in srgb,var(--loss) 13%,var(--card)); }
.result-row.pending .result-status { color:var(--pending); background:color-mix(in srgb,var(--pending) 14%,var(--card)); }
.result-row-match { display:flex; align-items:center; gap:.35rem; min-width:0; }
.result-row-match strong { font-size:.78rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.result-row-match .team-logo { width:21px !important; height:21px !important; max-width:21px !important; max-height:21px !important; flex-basis:21px; }
.result-vs { color:var(--muted); font-size:.68rem; }
.result-row-prediction { min-width:0; color:var(--muted); font-size:.74rem; }
.result-row-prediction strong { color:var(--text); font-weight:600; }
.result-row-prediction em { color:var(--pending); font-style:normal; font-weight:700; }
.result-row-score { font-size:.82rem; white-space:nowrap; }

.matchs-heading { margin:1.4rem 0 1rem; }
.matchs-heading h2 { margin:.25rem 0; font-size:1.65rem !important; }
.matchs-heading p { margin:0; color:var(--muted); font-size:.88rem; }
.match-prob-label { margin:.75rem 0 .25rem; color:var(--muted); font-size:.72rem; font-weight:600; }
.poster.match-card, .poster.match-card.spotlight {
  border:1px solid var(--line-strong); border-radius:20px; padding:1.2rem;
  background:var(--card); box-shadow:none; animation:fadeUp .55s ease both;
}
.poster.match-card.spotlight { border-color:var(--primary); background:linear-gradient(135deg,var(--card),var(--card-2)); }
.poster.match-card:hover {
  translate:0 -2px; border-color:var(--primary);
  box-shadow:0 12px 28px color-mix(in srgb,var(--primary) 8%,transparent);
}
.poster.match-card .p-top { font-size:.75rem; }
.poster.match-card .duel { grid-template-columns:minmax(0,1fr) 2rem minmax(0,1fr); margin:.85rem 0; }
.poster.match-card .side { padding:.45rem; border-radius:12px; }
.poster.match-card .side small { font-size:.7rem; }
.poster.match-card .side b { font:600 1rem/1.3 var(--font-ui) !important; text-transform:none; }
.poster.match-card .side em { font:700 1.15rem var(--font-mono) !important; color:var(--muted); }
.poster.match-card .side.fav em { color:var(--pending); }
.poster.match-card .team-logo { width:28px !important; height:28px !important; max-width:28px !important; max-height:28px !important; flex-basis:28px; }
.poster.match-card .pbar { height:18px; margin:.55rem 0 .35rem; font-size:.65rem; }
.poster.match-card .verdict { border-radius:12px; }
.poster.match-card .card-drawer summary { font-size:.82rem !important; }
.poster.match-card .drawer-body, .poster.match-card .odds-row, .poster.match-card .kelly-line { font-size:.85rem; }

@media (max-width:800px) {
  .results-hero-compact { grid-template-columns:1fr; }
  .results-hero-compact .result-metrics { min-width:0; }
  .result-row { grid-template-columns:95px minmax(0,1fr) auto; }
  .result-row-prediction { grid-column:2/-1; }
}
@media (max-width:520px) {
  .result-row { grid-template-columns:1fr auto; gap:.45rem; }
  .result-row-match, .result-row-prediction { grid-column:1/-1; }
  .result-row-score { grid-column:2; grid-row:1; }
}

/* Ballon dessiné et rail de l'app.py d'origine */
.poster.match-card .court { margin:1.1rem 0 .35rem !important; gap:.45rem; }
.poster.match-card .track { height:10px; background:color-mix(in srgb,var(--away-bar) 65%,var(--surface)); }
.poster.match-card .fill { background:var(--home-bar); }
.poster.match-card .bball { width:28px; height:28px; }
.poster.match-card .bball .ball-line { width:28px; height:28px; }
.poster.match-card .hoop-line { width:32px; height:40px; }
.poster.match-card .mot { font-size:.72rem; }
.poster.match-card .flip { opacity:.75; }
</style>
"""

# ==============================================================================
# UTILITAIRES
# ==============================================================================
def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [str(c).strip().replace("\ufeff", "") for c in df.columns]
    return df


def _text(value) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def _num(value) -> float:
    s = _text(value).replace(",", ".").replace("%", "").replace(" ", "")
    if s.lower() in {"", "-", "nan", "none", "null"}:
        return np.nan
    return pd.to_numeric(s, errors="coerce")


def to_float(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str).str.replace(",", ".", regex=False).str.replace("%", "", regex=False).str.strip(),
        errors="coerce",
    )


def normalize_flag(value) -> str:
    return re.sub(r"[\s_-]+", " ", _text(value).upper()).strip()


def is_strong_confidence(value) -> bool:
    return normalize_flag(value) in {
        "OUI", "YES", "TRUE", "VRAI", "1", "1.0", "✓", "✔",
        "FORTE", "FORT", "CONFIANCE FORTE", "HIGH", "STRONG",
    }


def is_yes(value) -> bool:
    return normalize_flag(value) in {"OUI", "YES", "TRUE", "1"}


def convertir_heure(date_utc_str: str, tz: ZoneInfo) -> str:
    dt = pd.to_datetime(date_utc_str, errors="coerce", utc=True)
    if pd.isna(dt):
        return ""
    return dt.tz_convert(tz).strftime("%H:%M")


def same_team(a: str, b: str) -> bool:
    a, b = _text(a).lower(), _text(b).lower()
    if a == b:
        return bool(a)
    fa = TEAM_ALIASES.get(a.upper(), "").lower()
    fb = TEAM_ALIASES.get(b.upper(), "").lower()
    return bool((fa and fa == b) or (fb and fb == a) or (fa and fb and fa == fb))


def team_logo_html(team: str) -> str:
    """Retourne le logo NBA correspondant au tricode ou au nom de l'équipe."""
    token = _text(team).upper()
    if token not in TEAM_LOGO_IDS:
        token = next(
            (code for code, full_name in TEAM_ALIASES.items()
             if full_name.upper() == token and code in TEAM_LOGO_IDS),
            ""
        )
    team_id = TEAM_LOGO_IDS.get(token)
    if not team_id:
        return ""
    logo_url = f"https://cdn.nba.com/logos/nba/{team_id}/global/L/logo.svg"
    return (
        f"<img class='team-logo' src='{logo_url}' "
        f"alt='Logo {html.escape(_text(team), quote=True)}' "
        f"loading='lazy' onerror='this.style.display=\'none\''>"
    )


def team_mask(series: pd.Series, token: str) -> pd.Series:
    token = _text(token)
    full = TEAM_ALIASES.get(token.upper())
    if full:
        return series.astype(str).str.strip().str.lower().eq(full.lower())
    return series.astype(str).str.contains(re.escape(token), case=False, na=False)


def predicted_side(row: pd.Series) -> str:
    match, pred = _text(row.get("Match")), _text(row.get("Équipe prédite"))
    if " vs " not in match or not pred:
        return "Inconnu"
    home, away = [x.strip() for x in match.split(" vs ", 1)]
    if same_team(pred, home):
        return "Domicile"
    if same_team(pred, away):
        return "Extérieur"
    return "Inconnu"


def time_sort_key(txt: str) -> int:
    m = re.search(r"(\d{1,2}):(\d{2})\s*(am|pm)", _text(txt).lower())
    if not m:
        m = re.search(r"(\d{1,2}):(\d{2})", _text(txt))
        if not m:
            return 9999
        return int(m.group(1)) * 60 + int(m.group(2))
    hour = int(m.group(1)) % 12 + (12 if m.group(3) == "pm" else 0)
    return hour * 60 + int(m.group(2))


def file_updated_text(path: Path, tz: ZoneInfo) -> str:
    if not path.exists():
        return "inconnue"
    ts = datetime.fromtimestamp(path.stat().st_mtime, tz)
    return ts.strftime("%d/%m/%Y à %H:%M")


def team_form_dots_html(team: str, form_map: dict) -> str:
    results = form_map.get(team) or []
    if not results:
        return ""
    dots = [
        f"<span class='team-dot {'win' if is_w else 'loss'}' title='{html.escape(tip)}'></span>"
        for is_w, tip in results
    ]
    return f"<span class='team-form' title='{len(results)} derniers matchs de {html.escape(team)}'>{''.join(dots)}</span>"


def format_match_html(match_str: str, form_map: dict | None = None) -> str:
    if " vs " not in _text(match_str):
        return html.escape(_text(match_str))
    home, away = [x.strip() for x in match_str.split(" vs ", 1)]
    home_dots = team_form_dots_html(home, form_map) if form_map else ""
    away_dots = team_form_dots_html(away, form_map) if form_map else ""
    return (
        f"<span class='team-home'>{html.escape(home)}</span>{home_dots}"
        f"<span class='team-vs'>vs</span>"
        f"{away_dots}<span class='team-away'>{html.escape(away)}</span>"
    )


def premiere_date_donnees(df: pd.DataFrame) -> str:
    dates = df["Date_dt"].dropna()
    if dates.empty:
        return "inconnue"
    return dates.min().strftime("%d/%m/%Y")


def prob_bar_html(row: pd.Series) -> str:
    match = _text(row.get("Match"))
    prob = _num(row.get("Prob (%)"))
    if " vs " not in match or pd.isna(prob):
        return ""
    home, away = [html.escape(x.strip()) for x in match.split(" vs ", 1)]
    prob = float(np.clip(prob, 0, 100))
    side = predicted_side(row)
    p_home = prob if side == "Domicile" else (100 - prob if side == "Extérieur" else 50)
    p_away = 100 - p_home
    return (
        f"<div class='pbar'><div class='pbar-home' style='width:{p_home:.1f}%'>{home} {p_home:.0f}%</div>"
        f"<div class='pbar-away' style='width:{p_away:.1f}%'>{p_away:.0f}% {away}</div></div>"
    )


def diff_block_html(row: pd.Series) -> str:
    match = _text(row.get("Match"))
    diff = _num(row.get("Diff prédit"))
    if " vs " not in match or pd.isna(diff):
        return "<div class='diff-box diff-muted'>Écart prévu : pas dispo pour ce match</div>"

    home, away = [x.strip() for x in match.split(" vs ", 1)]
    side = predicted_side(row)
    pred_name = home if side == "Domicile" else (away if side == "Extérieur" else "-")
    other_name = away if side == "Domicile" else home
    pred_margin = diff if side == "Domicile" else -diff
    abs_diff = abs(diff)

    clipped = float(np.clip(abs_diff, 0, DIFF_SCALE_MAX))
    half = clipped / DIFF_SCALE_MAX * 50
    fill_color = "var(--home-bar)" if diff >= 0 else "var(--away-bar)"
    fill_left = 50 if diff >= 0 else 50 - half
    origin = "left center" if diff >= 0 else "right center"

    gauge = (
        "<div class='diff-track'>"
        "<div class='diff-center'></div>"
        "<div class='diff-tick' style='left:25%'></div>"
        "<div class='diff-tick' style='left:75%'></div>"
        f"<div class='diff-fill' style='left:{fill_left:.1f}%;width:{half:.1f}%;background:{fill_color};transform-origin:{origin}'></div>"
        f"<div class='diff-value' style='left:{50 + half if diff >= 0 else 50 - half:.1f}%'>{diff:+.1f}</div>"
        "</div>"
        f"<div class='diff-scale'><span>{html.escape(away)}</span>"
        f"<span>-{DIFF_SCALE_MAX / 2:.0f}</span><span>0</span><span>+{DIFF_SCALE_MAX / 2:.0f}</span>"
        f"<span>{html.escape(home)}</span></div>"
    )

    if side == "Inconnu":
        headline = f"Écart prévu : {diff:+.1f} pt (domicile)"
        warn = ""
    elif pred_margin >= 0:
        headline = (f"Écart prévu : <strong>{html.escape(pred_name)}</strong> devant de "
                    f"<strong>{pred_margin:.1f} pt</strong>")
        warn = ""
    else:
        headline = (f"Écart prévu : <strong>{html.escape(other_name)}</strong> devant de "
                    f"<strong>{abs_diff:.1f} pt</strong>")
        warn = (f"<div class='diff-alert'>"
                f"<div class='diff-alert-title'>Modèles partagés</div>"
                f"<div>Classif : <strong>{html.escape(pred_name)}</strong> · "
                f"Régresseur : <strong>{html.escape(other_name)}</strong> ({abs_diff:.1f} pt).</div></div>")

    return f"<div class='diff-box'><div class='diff-text'>{headline}</div>{gauge}{warn}</div>"


def game_badges_html(row: pd.Series, b2b_map: set | None = None) -> str:
    strong = bool(row.get("_strong", False))
    disagree = bool(row.get("_disagree", False))
    ev = kelly_ev(row)
    is_value = is_yes(row.get("Miser (Kelly)")) and pd.notna(ev) and ev > 0

    badges = []
    if is_value:
        badges.append(f"<span class='pill pill-value'>Valeur +{ev:.1f}%</span>")
    if strong:
        badges.append("<span class='pill pill-strong'>Forte</span>")
    if disagree:
        badges.append("<span class='pill pill-split'>Partagé</span>")

    if b2b_map:
        dt = row.get("Date_dt")
        match = _text(row.get("Match"))
        if pd.notna(dt) and " vs " in match:
            d_key = dt.date()
            home, away = [x.strip() for x in match.split(" vs ", 1)]
            b2b_teams = [t for t in (home, away) if (d_key, t) in b2b_map]
            if b2b_teams:
                tip = f"Back-to-back (a joué hier) : {', '.join(b2b_teams)}"
                badges.append(f"<span class='pill pill-b2b' title='{html.escape(tip)}'>B2B {'/'.join(b2b_teams)}</span>")
    return " ".join(badges)


# ==============================================================================
# DONUT SVG RÉUTILISABLE
# ==============================================================================
def donut_html(pct: float, label: str, sub: str = "") -> str:
    pct = float(np.clip(pct, 0, 100))
    circ = 2 * np.pi * 30
    offset = circ * (1 - pct / 100)
    color = "var(--win)" if pct >= 55 else ("var(--pending)" if pct >= 50 else "var(--loss)")
    sub_html = f"<div style='font-size:0.7rem;color:var(--muted)'>{html.escape(sub)}</div>" if sub else ""
    return (
        "<div class='ring-wrap'>"
        "<svg class='ring-svg' width='66' height='66' viewBox='0 0 72 72'>"
        "<circle cx='36' cy='36' r='30' fill='none' stroke='var(--surface)' stroke-width='7'/>"
        f"<circle class='ring-prog' cx='36' cy='36' r='30' fill='none' stroke='{color}' stroke-width='7' "
        f"stroke-linecap='round' stroke-dasharray='{circ:.1f}' stroke-dashoffset='{offset:.1f}'/>"
        "</svg>"
        f"<div><div class='stat-label'>{html.escape(label)}</div>"
        f"<div class='stat-value num'>{pct:.1f}%</div>{sub_html}</div>"
        "</div>"
    )


# ==============================================================================
# CHARGEMENT DES DONNÉES
# ==============================================================================
@st.cache_data(ttl=60)
def load_analysis_data(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        return pd.DataFrame()
    df = pd.read_csv(csv_path, sep=";", encoding="utf-8-sig", dtype=str)
    df = clean_columns(df).fillna("")
    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()

    for col in ["Date", "Match", "Prob (%)", "Confiance (%)", "CONFIANCE FORTE",
                "Miser (Kelly)", "Résultat", "Équipe prédite", "Vrai vainqueur",
                "Score domicile", "Score extérieur", "Diff prédit", "Diff réel", "Cote H", "Cote A", "Bookmaker", "Pari sur", "Mise Kelly"]:
        if col not in df.columns:
            df[col] = ""

    df["Date_dt"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Prob_num"] = to_float(df["Prob (%)"])
    df["Conf_num"] = to_float(df["Confiance (%)"])
    df["_strong"] = df["CONFIANCE FORTE"].apply(is_strong_confidence)
    return df


@st.cache_data(ttl=60)
def load_injuries_data(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        return pd.DataFrame()
    df = clean_columns(pd.read_csv(csv_path, encoding="utf-8-sig", dtype=str).fillna(""))
    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()
    if "date" in df.columns:
        parsed = pd.to_datetime(df["date"], errors="coerce", utc=True).dt.tz_convert("America/New_York")
        df["updated_et"] = parsed.dt.strftime("%Y-%m-%d %H:%M").fillna("")
        df["_updated_dt"] = parsed
    return df


@st.cache_data(ttl=60)
def load_games_data(csv_path: Path) -> dict:
    if not csv_path.exists():
        return {}
    df = clean_columns(pd.read_csv(csv_path, encoding="utf-8-sig", dtype=str).fillna(""))
    if not {"homeTeamTricode", "awayTeamTricode"}.issubset(df.columns):
        return {}

    dates = (pd.to_datetime(df["gameDate"], errors="coerce").dt.strftime("%Y-%m-%d").fillna("")
             if "gameDate" in df.columns else pd.Series("", index=df.index))

    home_score_col = next((c for c in ["homeTeamScore", "homeScore", "home_score"] if c in df.columns), None)
    away_score_col = next((c for c in ["awayTeamScore", "awayScore", "away_score"] if c in df.columns), None)

    result = {}
    for idx, row in df.iterrows():
        key = (dates.loc[idx], _text(row.get("homeTeamTricode")).upper(), _text(row.get("awayTeamTricode")).upper())
        result[key] = {
            "status_text": _text(row.get("gameStatusText")),
            "status_id": _text(row.get("gameStatusId")),
            "home_score": _text(row.get(home_score_col)) if home_score_col else "",
            "away_score": _text(row.get(away_score_col)) if away_score_col else "",
            "start_utc": _text(row.get("gameTimeUTC")),
        }
    return result


def lookup_game_meta(date_value, match_value, games_meta: dict):
    match = _text(match_value)
    if " vs " not in match:
        return None
    home, away = [x.strip().upper() for x in match.split(" vs ", 1)]
    date = pd.to_datetime(date_value, errors="coerce")
    date_key = date.strftime("%Y-%m-%d") if pd.notna(date) else _text(date_value)[:10]

    exact = games_meta.get((date_key, home, away))
    if exact:
        return exact
    swapped = games_meta.get((date_key, away, home))
    if swapped:
        return {**swapped,
                "home_score": swapped.get("away_score", ""),
                "away_score": swapped.get("home_score", "")}
    return None


# ==============================================================================
# STATUT, FORME & BACK-TO-BACK (B2B)
# ==============================================================================
def _has_settled_result(row: pd.Series) -> bool:
    real = _text(row.get("Vrai vainqueur"))
    return bool(real) and real.upper() not in NO_PICK_VALUES


def match_state(row: pd.Series, games_meta: dict) -> str:
    meta = lookup_game_meta(row.get("Date", ""), row.get("Match", ""), games_meta)
    sid = _text(meta.get("status_id")) if meta else ""
    status_text = normalize_flag(meta.get("status_text")) if meta else ""
    settled = _has_settled_result(row)

    if sid in SCHEDULED_STATUS_IDS:
        start = pd.to_datetime(meta.get("start_utc", ""), errors="coerce", utc=True)
        return "live" if pd.notna(start) and start <= pd.Timestamp.now(tz="UTC") else "scheduled"
    if sid in LIVE_STATUS_IDS:
        return "live"
    if sid in FINAL_STATUS_IDS or "FINAL" in status_text:
        return "final_settled" if settled else "final_pending"

    if settled:
        return "final_settled"
    res_flag = normalize_flag(row.get("Résultat", ""))
    if res_flag in {"EN ATTENTE", "ATTENTE", "", "-", "NAN"} or res_flag.startswith("EN ATTENTE"):
        date = pd.to_datetime(row.get("Date"), errors="coerce")
        today = datetime.now(ZoneInfo("America/New_York")).date()
        if pd.notna(date) and date.date() < today:
            return "final_pending"
        return "scheduled"
    return "unknown"


def is_not_started(row: pd.Series, games_meta: dict) -> bool:
    return match_state(row, games_meta) == "scheduled"


def get_game_time(date_str, match_str, games_meta, tz: ZoneInfo) -> str:
    meta = lookup_game_meta(date_str, match_str, games_meta)
    if not meta:
        return ""
    return convertir_heure(meta.get("start_utc", ""), tz) or meta.get("status_text", "")


def prediction_outcome(row: pd.Series) -> tuple[str, str, str]:
    result = normalize_flag(row.get("Résultat", ""))
    pred = _text(row.get("Équipe prédite"))
    real = _text(row.get("Vrai vainqueur"))
    if result in {"GAGNÉ", "GAGNE", "WON", "WIN", "1", "TRUE", "VRAI", "OK"}:
        return "yesterday-win", "✓", "Bon pronostic"
    if result in {"PERDU", "LOST", "LOSS", "0", "FALSE", "FAUX", "KO"}:
        return "yesterday-loss", "✕", "Raté"
    if pred and _has_settled_result(row):
        return ("yesterday-win", "✓", "Bon pronostic") if same_team(pred, real) \
            else ("yesterday-loss", "✕", "Raté")
    return "yesterday-pending", "•", "En attente"


def last_five_dots_html(df: pd.DataFrame, games_meta: dict) -> str:
    if df.empty or "Date_dt" not in df.columns:
        return ""
    valid = df.dropna(subset=["Date_dt"]).copy()
    valid["_state"] = valid.apply(lambda r: match_state(r, games_meta), axis=1)
    settled = valid[valid["_state"] == "final_settled"].copy()
    if settled.empty:
        return ""
    settled["_outcome"] = settled.apply(lambda r: prediction_outcome(r)[0], axis=1)
    settled = settled[settled["_outcome"].isin(["yesterday-win", "yesterday-loss"])]
    if settled.empty:
        return ""

    last5 = settled.sort_values(["Date_dt", "Match"]).tail(5)
    dots, wins = [], 0
    for _, r in last5.iterrows():
        is_win = r["_outcome"] == "yesterday-win"
        if is_win:
            wins += 1
        cls = "win" if is_win else "loss"
        tip = f"{_text(r.get('Match'))} — {'Bon' if is_win else 'Raté'}"
        dots.append(f"<span class='form-dot {cls}' title='{html.escape(tip)}'></span>")

    return (
        f"<span class='form-pill' title='Les {len(last5)} derniers pronostics réglés'>"
        f"<span>5 derniers ({wins}/{len(last5)})</span>"
        f"<span class='form-dots'>{''.join(dots)}</span>"
        f"</span>"
    )


def team_form_map(df: pd.DataFrame, games_meta: dict, n: int = 5) -> dict[str, list[tuple[bool, str]]]:
    if df.empty or "Date_dt" not in df.columns:
        return {}
    valid = df.dropna(subset=["Date_dt"]).copy()
    valid["_state"] = valid.apply(lambda r: match_state(r, games_meta), axis=1)
    settled = valid[valid["_state"] == "final_settled"].sort_values(["Date_dt", "Match"])

    history: dict[str, list[tuple[bool, str]]] = {}
    for _, r in settled.iterrows():
        match = _text(r.get("Match"))
        real = _text(r.get("Vrai vainqueur"))
        if " vs " not in match or not real or real.upper() in NO_PICK_VALUES:
            continue
        home, away = [x.strip() for x in match.split(" vs ", 1)]
        date_txt = _text(r.get("Date"))
        if same_team(real, home):
            history.setdefault(home, []).append((True, f"{date_txt} : V vs {away}"))
            history.setdefault(away, []).append((False, f"{date_txt} : D @ {home}"))
        elif same_team(real, away):
            history.setdefault(away, []).append((True, f"{date_txt} : V @ {home}"))
            history.setdefault(home, []).append((False, f"{date_txt} : D vs {away}"))

    return {team: res[-n:] for team, res in history.items()}


def b2b_set(df: pd.DataFrame) -> set[tuple]:
    """Retourne l'ensemble des (date, équipe) qui ont aussi joué la veille."""
    played = set()
    for _, r in df.dropna(subset=["Date_dt"]).iterrows():
        match = _text(r.get("Match"))
        if " vs " not in match:
            continue
        d = r["Date_dt"].date()
        home, away = [x.strip() for x in match.split(" vs ", 1)]
        played.add((d, home))
        played.add((d, away))
    return {(d, t) for (d, t) in played if (d - timedelta(days=1), t) in played}


# ==============================================================================
# BLESSURES
# ==============================================================================
def match_injuries_html(match_str: str, df_inj: pd.DataFrame) -> str:
    empty = "<span style='color:var(--muted)'>Infirmerie vide pour les deux équipes.</span>"
    if df_inj.empty or " vs " not in _text(match_str):
        return empty

    home, away = [x.strip() for x in match_str.split(" vs ", 1)]
    team_col = next((c for c in ["team_name", "team", "TEAM_ABBREVIATION"] if c in df_inj.columns), None)
    player_col = next((c for c in ["player_name", "player", "PLAYER_NAME"] if c in df_inj.columns), None)
    status_col = next((c for c in ["status", "STATUS"] if c in df_inj.columns), None)
    if not team_col or not player_col:
        return "<span style='color:var(--muted)'>Infos blessures indisponibles.</span>"

    lines, total = [], 0
    for label, tri in [("Domicile", home), ("Extérieur", away)]:
        sub = df_inj[team_mask(df_inj[team_col], tri)].copy()
        if sub.empty:
            continue
        if status_col:
            sub["_priority"] = sub[status_col].str.lower().map(lambda x: 0 if "out" in x else 1)
            sub = sub.sort_values("_priority").drop(columns="_priority")
        total += len(sub)
        tags = []
        for _, r in sub.iterrows():
            name = html.escape(_text(r.get(player_col)))
            status = _text(r.get(status_col)) if status_col else ""
            low = status.lower()
            if "out" in low:
                tags.append(f"<span class='inj inj-out'>{name} (Absent)</span>")
            elif any(x in low for x in ["quest", "doubt", "day-to-day"]):
                tags.append(f"<span class='inj inj-q'>{name} ({html.escape(status)})</span>")
            else:
                tags.append(f"<span class='inj'>{name}</span>")
        lines.append(f"<div class='inj-line'><strong>{label} ({html.escape(tri)})</strong><br>{' '.join(tags)}</div>")
    return "".join(lines) if total else empty


# ==============================================================================
# BANDEAU D'HIER
# ==============================================================================
def format_score(match: str, meta: dict, row: pd.Series) -> str:
    if " vs " not in match:
        return ""
    home, away = [x.strip() for x in match.split(" vs ", 1)]
    hs = _text(meta.get("home_score")) or _text(row.get("Score domicile"))
    aws = _text(meta.get("away_score")) or _text(row.get("Score extérieur"))
    return f"{home} {hs} - {aws} {away}" if hs and aws else ""


def latest_finished_games(df: pd.DataFrame, games_meta: dict):
    if df.empty or "Date_dt" not in df.columns:
        return None, pd.DataFrame()
    valid = df.dropna(subset=["Date_dt"]).drop_duplicates(["Date", "Match"], keep="last").copy()
    if valid.empty:
        return None, pd.DataFrame()

    valid["_state"] = valid.apply(lambda r: match_state(r, games_meta), axis=1)
    finished = valid[valid["_state"].isin(["final_settled", "final_pending"])]
    if finished.empty:
        return None, pd.DataFrame()
    target = finished["Date_dt"].dt.date.max()
    subset = valid[(valid["Date_dt"].dt.date == target) & valid["_state"].isin(["final_settled", "final_pending"])]
    return target, subset.copy()


def yesterday_ticker_html(df: pd.DataFrame, games_meta: dict) -> tuple[str, str, str]:
    target, subset = latest_finished_games(df, games_meta)
    if target is None:
        return "", "", ""

    wins, losses, pending = 0, 0, 0
    cars = []
    for _, row in subset.iterrows():
        match = _text(row.get("Match"))
        meta = lookup_game_meta(row.get("Date", ""), match, games_meta) or {}
        css, _, _ = prediction_outcome(row)
        if row["_state"] == "final_pending":
            box_class = "pending"
            pending += 1
        elif css == "yesterday-win":
            box_class = "win"
            wins += 1
        elif css == "yesterday-loss":
            box_class = "loss"
            losses += 1
        else:
            box_class = "pending"
            pending += 1

        status_icon = {"win": "✓", "loss": "✕", "pending": "•"}[box_class]
        status_label = {"win": "BON", "loss": "RATÉ", "pending": "EN ATTENTE"}[box_class]
        score = format_score(match, meta, row) or f"{match} · Terminé"
        pred = _text(row.get("Équipe prédite")) or "-"
        prob = _num(row.get("Prob (%)"))
        prob_text = f" ({prob:.0f}%)" if pd.notna(prob) else ""

        cars.append(
            f"<div class='ticker-chip {box_class}' role='button' tabindex='0' title='{html.escape(match)} · {status_label}'>"
            f"<span class='ticker-status'>{status_icon} {status_label}</span>"
            f"<span class='score'>{html.escape(score)}</span>"
            f"<span class='meta'>Prévu : {html.escape(pred)}{prob_text}</span>"
            f"</div>"
        )

    settled_n = wins + losses
    if settled_n == 0:
        mood = "On attend encore les scores officiels."
    elif wins / settled_n >= 0.75:
        mood = "Bonne soirée hier."
    elif wins / settled_n >= 0.50:
        mood = "Soirée correcte."
    else:
        mood = "Soirée compliquée hier."

    win_label = "bon" if wins == 1 else "bons"
    loss_label = "raté" if losses == 1 else "ratés"
    title = f"Hier ({target.strftime('%d/%m/%Y')}) · {wins} {win_label} · {losses} {loss_label}"
    if pending:
        title += f" · {pending} en attente"

    convoy = "".join(cars)
    duration = max(24, len(cars) * 4.5)
    ticker = (
        f"<div class='rail-shell'>"
        f"<div class='rail-track' style='animation-duration:{duration:.0f}s'>{convoy}{convoy}</div>"
        f"</div>"
    )
    return title, ticker, mood


def result_summary(rows: pd.DataFrame) -> dict:
    wins = losses = pending = 0
    for _, row in rows.iterrows():
        if _text(row.get("_state")) == "final_pending":
            pending += 1
            continue
        css, _, _ = prediction_outcome(row)
        if css == "yesterday-win":
            wins += 1
        elif css == "yesterday-loss":
            losses += 1
        else:
            pending += 1
    settled = wins + losses
    return {
        "wins": wins,
        "losses": losses,
        "pending": pending,
        "settled": settled,
        "accuracy": wins / settled * 100 if settled else 0.0,
    }


def result_card_html(row: pd.Series, games_meta: dict, delay_idx: int = 0) -> str:
    match = _text(row.get("Match"))
    home, away = [x.strip() for x in match.split(" vs ", 1)] if " vs " in match else (match, "-")
    meta = lookup_game_meta(row.get("Date", ""), match, games_meta) or {}
    state = _text(row.get("_state")) or match_state(row, games_meta)
    css, _, _ = prediction_outcome(row)
    if state == "final_pending":
        box_class = "pending"
    else:
        box_class = {"yesterday-win": "win", "yesterday-loss": "loss"}.get(css, "pending")
    status_icon = {"win": "✓", "loss": "✕", "pending": "•"}[box_class]
    status_label = {"win": "BON", "loss": "RATÉ", "pending": "EN ATTENTE"}[box_class]

    home_name = TEAM_ALIASES.get(home.upper(), home)
    away_name = TEAM_ALIASES.get(away.upper(), away)
    home_score = _text(meta.get("home_score")) or _text(row.get("Score domicile"))
    away_score = _text(meta.get("away_score")) or _text(row.get("Score extérieur"))
    score_html = f"{html.escape(home_score or '–')}<i>:</i>{html.escape(away_score or '–')}"
    pred = _text(row.get("Équipe prédite")) or "-"
    real = _text(row.get("Vrai vainqueur")) or "En attente"
    prob = _num(row.get("Prob (%)"))
    prob_text = f"{prob:.0f}%" if pd.notna(prob) else "—"
    date_label = _text(row.get("Date"))

    return (
        f"<article class='result-card {box_class}' style='animation-delay:{min(delay_idx * .06, .5):.2f}s'>"
        f"<div class='result-card-top'><span class='result-status'>{status_icon} {status_label}</span>"
        f"<span class='result-date num'>{html.escape(date_label)}</span></div>"
        f"<div class='result-match'>"
        f"<div class='result-team'>{team_logo_html(home)}<div><small>Domicile</small><strong>{html.escape(home_name)}</strong></div></div>"
        f"<div class='result-score num'>{score_html}</div>"
        f"<div class='result-team result-team-away'>{team_logo_html(away)}<div><small>Extérieur</small><strong>{html.escape(away_name)}</strong></div></div>"
        f"</div>"
        f"<div class='result-prediction'><span>Pronostic</span><strong>{html.escape(pred)}</strong><em class='num'>{prob_text}</em></div>"
        f"<div class='result-actual'><span>Vainqueur réel</span><strong>{html.escape(real)}</strong></div>"
        f"{prob_bar_html(row)}"
        f"<details class='result-drawer'><summary>Détail du pronostic</summary>"
        f"<div class='result-drawer-body'>{diff_block_html(row)}{odds_block_html(row)}</div></details>"
        f"</article>"
    )


def result_row_html(row: pd.Series, games_meta: dict) -> str:
    match = _text(row.get("Match"))
    home, away = [x.strip() for x in match.split(" vs ", 1)] if " vs " in match else (match, "-")
    meta = lookup_game_meta(row.get("Date", ""), match, games_meta) or {}
    state = _text(row.get("_state")) or match_state(row, games_meta)
    css, _, _ = prediction_outcome(row)
    if state == "final_pending":
        box_class = "pending"
    elif css == "yesterday-win":
        box_class = "win"
    elif css == "yesterday-loss":
        box_class = "loss"
    else:
        box_class = "pending"
    status_icon = {"win": "✓", "loss": "✕", "pending": "•"}[box_class]
    status_label = {"win": "BON", "loss": "RATÉ", "pending": "EN ATTENTE"}[box_class]
    home_score = _text(meta.get("home_score")) or _text(row.get("Score domicile"))
    away_score = _text(meta.get("away_score")) or _text(row.get("Score extérieur"))
    score = f"{home_score or '–'} : {away_score or '–'}"
    pred = _text(row.get("Équipe prédite")) or "-"
    prob = _num(row.get("Prob (%)"))
    prob_text = f"{prob:.0f}%" if pd.notna(prob) else "—"
    real = _text(row.get("Vrai vainqueur")) or "En attente"
    return (
        f"<div class='result-row {box_class}' title='{html.escape(match)} · Vainqueur réel : {html.escape(real)}'>"
        f"<span class='result-status'>{status_icon} {status_label}</span>"
        f"<span class='result-row-match'>{team_logo_html(home)}<strong>{html.escape(home)}</strong>"
        f"<span class='result-vs'>vs</span>{team_logo_html(away)}<strong>{html.escape(away)}</strong></span>"
        f"<span class='result-row-prediction'>Prévu : <strong>{html.escape(pred)}</strong> <em class='num'>{prob_text}</em></span>"
        f"<span class='result-row-score num'>{html.escape(score)}</span></div>"
    )


def recent_results_rows(df: pd.DataFrame, games_meta: dict, limit: int = 10) -> pd.DataFrame:
    if df.empty or "Date_dt" not in df.columns:
        return pd.DataFrame()
    valid = df.dropna(subset=["Date_dt"]).drop_duplicates(["Date", "Match"], keep="last").copy()
    if valid.empty:
        return pd.DataFrame()
    valid["_state"] = valid.apply(lambda r: match_state(r, games_meta), axis=1)
    settled = valid[valid["_state"] == "final_settled"].copy()
    if settled.empty:
        return pd.DataFrame()
    settled["_outcome"] = settled.apply(lambda r: prediction_outcome(r)[0], axis=1)
    settled = settled[settled["_outcome"].isin(["yesterday-win", "yesterday-loss"])]
    settled = settled.sort_values(["Date_dt", "Match"], ascending=[False, False]).head(limit)
    rows = []
    for _, row in settled.iterrows():
        css, _, _ = prediction_outcome(row)
        rows.append({
            "Date": _text(row.get("Date")),
            "Match": _text(row.get("Match")),
            "Pronostic": _text(row.get("Équipe prédite")),
            "Prob (%)": _num(row.get("Prob (%)")),
            "Vainqueur réel": _text(row.get("Vrai vainqueur")),
            "Statut": "BON" if css == "yesterday-win" else "RATÉ",
        })
    return pd.DataFrame(rows)


# ==============================================================================
# KELLY & ANALYSE DES MISES OPTIMALES
# ==============================================================================
def kelly_pick_odds(row) -> float:
    match, pick = _text(row.get("Match")), _text(row.get("Pari sur"))
    if " vs " not in match or pick.upper() in NO_PICK_VALUES:
        return np.nan
    home, away = [x.strip() for x in match.split(" vs ", 1)]
    if same_team(pick, home):
        return _num(row.get("Cote H"))
    if same_team(pick, away):
        return _num(row.get("Cote A"))
    return np.nan


def predicted_pick_odds(row) -> float:
    match, pred = _text(row.get("Match")), _text(row.get("Équipe prédite"))
    if " vs " not in match or pred.upper() in NO_PICK_VALUES:
        return np.nan
    home, away = [x.strip() for x in match.split(" vs ", 1)]
    if same_team(pred, home):
        return _num(row.get("Cote H"))
    if same_team(pred, away):
        return _num(row.get("Cote A"))
    return np.nan


def kelly_ev(row) -> float:
    odds = kelly_pick_odds(row)
    prob = _num(row.get("Prob (%)"))
    pick, pred = _text(row.get("Pari sur")), _text(row.get("Équipe prédite"))
    if pd.isna(odds) or pd.isna(prob) or pick.upper() in NO_PICK_VALUES:
        return np.nan
    p = prob / 100 if same_team(pick, pred) else 1 - prob / 100
    return (p * odds - 1) * 100


def kelly_kpi_text(row) -> str:
    ev = kelly_ev(row)
    return f" · Espérance <strong>{ev:+.1f}%</strong>" if pd.notna(ev) else ""


def home_away_legend_html() -> str:
    return (
        "<div class='legend'>"
        "<span><span class='legend-dot' style='background:var(--home-bar)'></span>Domicile (à gauche de « vs »)</span>"
        "<span><span class='legend-dot' style='background:var(--away-bar)'></span>Extérieur (à droite de « vs »)</span>"
        "</div>"
    )


def upset_table(settled: pd.DataFrame) -> pd.DataFrame:
    stats: dict[str, dict[str, int]] = {}

    def bump(team: str, key: str) -> None:
        stats.setdefault(team, {"Matchs": 0, "Victoires": 0, "Défaites": 0,
                                "Victoires surprises": 0, "Défaites surprises": 0})[key] += 1

    for _, row in settled.iterrows():
        match = _text(row.get("Match"))
        real = _text(row.get("Vrai vainqueur"))
        side = predicted_side(row)
        prob = _num(row.get("Prob (%)"))
        if " vs " not in match or side == "Inconnu" or pd.isna(prob) or not _has_settled_result(row):
            continue
        home, away = [x.strip() for x in match.split(" vs ", 1)]
        p_home = prob if side == "Domicile" else 100 - prob
        probs = {home: p_home, away: 100 - p_home}
        if same_team(real, home):
            winner, loser = home, away
        elif same_team(real, away):
            winner, loser = away, home
        else:
            continue
        bump(home, "Matchs"); bump(away, "Matchs")
        bump(winner, "Victoires")
        bump(loser, "Défaites")
        if probs[winner] < UPSET_WIN_THRESHOLD:
            bump(winner, "Victoires surprises")
        if probs[loser] >= UPSET_LOSS_THRESHOLD:
            bump(loser, "Défaites surprises")

    if not stats:
        return pd.DataFrame()
    out = pd.DataFrame.from_dict(stats, orient="index")
    out["Surprises totales"] = out["Victoires surprises"] + out["Défaites surprises"]
    out["Taux surprise (%)"] = (out["Surprises totales"] / out["Matchs"] * 100).round(1)
    return out.sort_values(["Taux surprise (%)", "Surprises totales"], ascending=False)


def odds_block_html(row) -> str:
    h = _num(row.get("Cote H"))
    a = _num(row.get("Cote A"))
    if pd.isna(h) and pd.isna(a):
        return "<div class='odds-row muted'>Cotes : pas encore publiées</div>"
    fmt = lambda x: f"{x:.2f}" if pd.notna(x) else "-"
    bk = html.escape(_text(row.get("Bookmaker")) or "-")
    return (f"<div class='odds-row'>Cotes : Dom. <strong class='mono'>{fmt(h)}</strong> · "
            f"Ext. <strong class='mono'>{fmt(a)}</strong> <span class='kelly-src'>({bk})</span></div>")


def kelly_advice_html(row) -> str:
    pick = _text(row.get("Pari sur")) or "-"
    stake = html.escape(_text(row.get("Mise Kelly")) or "-")
    bookmaker = html.escape(_text(row.get("Bookmaker")) or "-")
    odds = kelly_pick_odds(row)
    ev = kelly_ev(row)
    if is_yes(row.get("Miser (Kelly)")) and pick.upper() not in NO_PICK_VALUES and pd.notna(odds) and pd.notna(ev) and ev > 0:
        return (
            f"<span class='kelly-yes'>Kelly : option repérée</span> sur <strong>{html.escape(pick)}</strong> "
            f"à <strong class='mono'>{odds:.2f}</strong>, mise <strong class='mono'>{stake}</strong> "
            f"<span class='kelly-src'>({bookmaker})</span>{kelly_kpi_text(row)}"
        )
    if pd.isna(_num(row.get("Cote H"))) and pd.isna(_num(row.get("Cote A"))):
        return "<span class='kelly-no'>Kelly : cotes manquantes</span>"
    return "<span class='kelly-no'>Kelly : rien de spécial sur ce match</span>"


def max_drawdown(capital_series: pd.Series, start: float) -> float:
    curve = pd.concat([pd.Series([start]), capital_series.reset_index(drop=True)], ignore_index=True)
    peak = curve.cummax()
    dd = (curve - peak) / peak * 100
    return float(dd.min()) if not dd.empty else 0.0


def build_kelly_bets(df: pd.DataFrame, capital: float) -> pd.DataFrame:
    """Paris Kelly bruts issus du CSV, avec garde-fou EV > 0."""
    rows = []
    for _, row in df.iterrows():
        if not is_yes(row.get("Miser (Kelly)")):
            continue
        pick = _text(row.get("Pari sur"))
        odds = kelly_pick_odds(row)
        prob = _num(row.get("Prob (%)"))
        pct = _num(row.get("Mise Kelly"))
        if (pd.isna(odds) or pd.isna(prob) or pd.isna(pct) or pick.upper() in NO_PICK_VALUES
                or not _has_settled_result(row)):
            continue
        real = _text(row.get("Vrai vainqueur"))
        pred = _text(row.get("Équipe prédite"))
        p_pick = prob / 100 if same_team(pick, pred) else 1 - prob / 100
        ev_pct = (p_pick * odds - 1) * 100
        if ev_pct <= 0:
            continue
        won = int(same_team(real, pick))
        rows.append({
            "Date_dt": row.get("Date_dt"), "Date": row.get("Date", ""),
            "Match": row.get("Match", ""), "Pari": pick, "Cote": odds,
            "Bookmaker": row.get("Bookmaker", "-"),
            "Mise (%)": pct, "Prob modèle (%)": p_pick * 100,
            "Espérance (%)": ev_pct, "Gagné": won,
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out = out.sort_values(["Date_dt", "Match"], na_position="last").reset_index(drop=True)
    out["Pari #"] = np.arange(1, len(out) + 1)

    bank, stakes, profits, banks, expected = capital, [], [], [], []
    for _, r in out.iterrows():
        stake = bank * r["Mise (%)"] / 100
        profit = stake * (r["Cote"] - 1) if r["Gagné"] else -stake
        bank += profit
        stakes.append(stake); profits.append(profit); banks.append(bank)
        expected.append(stake * r["Espérance (%)"] / 100)
    out["Mise ($)"] = stakes
    out["Profit ($)"] = profits
    out["Capital ($)"] = banks
    out["Gain espéré ($)"] = expected
    out["Gain cumulé ($)"] = out["Capital ($)"] - capital
    out["Gain espéré cumulé ($)"] = np.cumsum(expected)
    out["Capital espéré ($)"] = capital + out["Gain espéré cumulé ($)"]
    return out


# ------------------------------------------------------------------------------
# KELLY OPTIMISÉ : même formule f = (p x cote - 1) / (cote - 1), mais avec
# probabilité corrigée par le marché, seuil d'EV et plafond par soirée.
# ------------------------------------------------------------------------------
DEFAUTS = {"poids": 0.5, "fraction": 0.10, "cote_max": 2.40, "ev_min": 0.02}


def kelly_candidates(df: pd.DataFrame, games_meta: dict, settled: bool) -> list[dict]:
    """Les deux côtés de chaque match coté (la valeur est parfois sur l'outsider)."""
    out = []
    for _, row in df.drop_duplicates(["Date", "Match"], keep="last").iterrows():
        if not (_has_settled_result(row) if settled else is_not_started(row, games_meta)):
            continue
        match, side, prob = _text(row.get("Match")), predicted_side(row), _num(row.get("Prob (%)"))
        oh, oa = _num(row.get("Cote H")), _num(row.get("Cote A"))
        if side == "Inconnu" or pd.isna(prob) or not (oh > 1.05 and oa > 1.05):
            continue
        home, away = [x.strip() for x in match.split(" vs ", 1)]
        p_home = prob / 100 if side == "Domicile" else 1 - prob / 100
        mkt_home = (1 / oh) / (1 / oh + 1 / oa)  # marge du bookmaker retirée
        for team, odds, p, mkt in ((home, oh, p_home, mkt_home), (away, oa, 1 - p_home, 1 - mkt_home)):
            out.append({
                "date": _text(row.get("Date")), "match": match, "pari": team, "cote": float(odds),
                "p": float(p), "mkt": float(mkt), "book": _text(row.get("Bookmaker")) or "-",
                "won": settled and same_team(_text(row.get("Vrai vainqueur")), team),
            })
    return sorted(out, key=lambda c: (c["date"], c["match"]))


def size_day(day: list[dict], cfg: dict, cap_pct: float, day_cap: float) -> list[dict]:
    """Mises d'une soirée, en fraction de la bankroll."""
    bets = []
    for c in day:
        p = cfg["poids"] * c["p"] + (1 - cfg["poids"]) * c["mkt"]
        ev = p * c["cote"] - 1
        if c["cote"] > cfg["cote_max"] or ev <= cfg["ev_min"]:
            continue
        f = min(ev, MAX_TRUSTED_EV_PCT / 100) / (c["cote"] - 1)
        bets.append({**c, "p_adj": p, "ev": ev, "mise": min(f * cfg["fraction"], cap_pct / 100)})
    total = sum(b["mise"] for b in bets)
    if total > day_cap / 100:
        for b in bets:
            b["mise"] *= day_cap / 100 / total
    return bets


def simulate(cands: list[dict], capital: float, cfg: dict, cap_pct: float, day_cap: float) -> dict:
    """Les matchs d'un même soir sont misés sur la même bankroll (comme en vrai)."""
    days: dict[str, list] = {}
    for c in cands:
        days.setdefault(c["date"], []).append(c)
    bank = peak = capital
    dd, n, staked, curve = 0.0, 0, 0.0, []
    for date in sorted(days):
        bets = size_day(days[date], cfg, cap_pct, day_cap)
        stakes = [bank * b["mise"] for b in bets]
        bank += sum(m * (b["cote"] - 1) if b["won"] else -m for m, b in zip(stakes, bets))
        n, staked = n + len(bets), staked + sum(stakes)
        peak = max(peak, bank)
        dd = min(dd, (bank / peak - 1) * 100)
        curve.append(bank)
    return {"final": bank, "n": n, "dd": dd, "curve": curve,
            "rend": (bank / capital - 1) * 100,
            "roi": (bank - capital) / staked * 100 if staked else 0.0}


@st.cache_data(ttl=60)
def optimise_kelly(cands: list[dict], cap_pct: float, day_cap: float, dd_max: float):
    """Réglage sur les 70 % de soirées les plus anciennes, contrôle sur les 30 % récentes."""
    dates = sorted({c["date"] for c in cands})
    if len(dates) < 10:
        return DEFAUTS, None, False
    limit = dates[int(len(dates) * 0.7)]
    train = [c for c in cands if c["date"] < limit]
    test = [c for c in cands if c["date"] >= limit]
    best, best_score = DEFAUTS, None
    for w in (0.25, 0.5, 0.75, 1.0):
        for fr in (0.10, 0.15, 0.25):
            for mo in (2.0, 2.4, 3.0):
                for ev in (0.0, 0.02, 0.05):
                    cfg = {"poids": w, "fraction": fr, "cote_max": mo, "ev_min": ev}
                    r = simulate(train, 1000, cfg, cap_pct, day_cap)
                    if r["n"] >= MIN_BETS_FOR_CONCLUSION and r["dd"] >= -dd_max \
                            and r["final"] > 1000 and (best_score is None or r["final"] > best_score):
                        best, best_score = cfg, r["final"]
    return best, simulate(test, 1000, best, cap_pct, day_cap), best_score is not None


def kelly_summary(bets: pd.DataFrame, capital: float) -> dict:
    n = len(bets)
    wins = int(bets["Gagné"].sum())
    final = float(bets["Capital ($)"].iloc[-1])
    profit = final - capital
    staked = float(bets["Mise ($)"].sum())
    exp_profit = float(bets["Gain espéré cumulé ($)"].iloc[-1])
    return {
        "n": n, "wins": wins, "hit": wins / n * 100,
        "capital_final": final, "profit": profit,
        "rendement": profit / capital * 100,
        "roi": profit / staked * 100 if staked else 0.0,
        "ev_moy": float(bets["Espérance (%)"].mean()),
        "dd": max_drawdown(bets["Capital ($)"], capital),
        "vs_ev": profit - exp_profit,
    }


def models_disagree(row: pd.Series) -> bool:
    diff = _num(row.get("Diff prédit"))
    side = predicted_side(row)
    if pd.isna(diff) or diff == 0 or side == "Inconnu":
        return False
    return (diff > 0) != (side == "Domicile")


def sample_badge_html(n: int) -> str:
    if n >= MIN_BETS_FOR_CONCLUSION:
        return ""
    return f"<span class='pill pill-warn'>Petit échantillon : {n}/{MIN_BETS_FOR_CONCLUSION} matchs</span>"


def bucket_stats(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    tmp = df.dropna(subset=[value_col]).copy()
    if tmp.empty:
        return pd.DataFrame()
    tmp["Tranche"] = pd.cut(tmp[value_col], bins=PROB_BINS, labels=PROB_LABELS, right=False)
    out = tmp.groupby("Tranche", observed=False).agg(
        Matchs=("is_win", "count"), Moyenne=(value_col, "mean"), Gagnes=("is_win", "sum")
    )
    out = out[out["Matchs"] > 0].copy()
    if out.empty:
        return pd.DataFrame()
    out.index = out.index.astype(str)
    out["Réussite (%)"] = (out["Gagnes"] / out["Matchs"] * 100).round(1)
    out["Moyenne"] = out["Moyenne"].round(1)
    return out[["Matchs", "Moyenne", "Réussite (%)"]]


def filter_by_ranges(df: pd.DataFrame, col: str, selected: list[str]) -> pd.DataFrame:
    if not selected or col not in df.columns:
        return df
    mask = pd.Series(False, index=df.index)
    for label in selected:
        low, high = RANGE_OPTIONS[label]
        mask |= (df[col] >= low) & (df[col] < high)
    return df[mask]


def stat_strip(items: list[tuple[str, str]], donut: tuple[float, str, str] | None = None) -> None:
    parts = []
    if donut is not None:
        pct, label, sub = donut
        parts.append(f"<div class='stat' style='flex:1.25 1 190px'>{donut_html(pct, label, sub)}</div>")
    for label, value in items:
        parts.append(
            f"<div class='stat'><div class='stat-label'>{html.escape(label)}</div>"
            f"<div class='stat-value num'>{html.escape(value)}</div></div>"
        )
    st.markdown(f"<div class='strip-row'>{''.join(parts)}</div>", unsafe_allow_html=True)


def show_table(df: pd.DataFrame, hide_index: bool = False) -> None:
    view = df if hide_index else df.reset_index()
    body = view.to_html(index=False, border=0, classes="tbl", na_rep="-",
                        float_format=lambda x: f"{x:,.2f}".rstrip("0").rstrip("."))
    st.markdown(f"<div class='tbl-wrap'>{body}</div>", unsafe_allow_html=True)


# ==============================================================================
# GRAPHIQUES
# ==============================================================================
def style_chart(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure(background="transparent")
        .configure_view(strokeOpacity=0)
        .configure_axis(gridOpacity=0.14, domainOpacity=0.25, labelColor=CHART_REF, titleColor=CHART_REF, labelFont="JetBrains Mono", titleFont="Inter")
        .configure_legend(labelColor=CHART_REF, labelFont="Inter", titleFont="Inter")
    )


def bar_chart(df: pd.DataFrame, x_title: str, y_title: str, height: int = 240,
              y_domain=(0, 100), ref: float | None = 50.0):
    chart = alt.Chart(df).mark_bar(color=CHART_MAIN, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X("x:N", sort=df["x"].tolist(), title=x_title, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("y:Q", title=y_title, scale=alt.Scale(domain=list(y_domain))),
        tooltip=[alt.Tooltip("x:N", title=x_title), alt.Tooltip("y:Q", title=y_title, format=".1f")],
    )
    if ref is not None:
        chart += alt.Chart(pd.DataFrame({"v": [ref]})).mark_rule(
            color=CHART_REF, strokeDash=[4, 4]).encode(y="v:Q")
    return style_chart(chart.properties(height=height))


def line_chart(df: pd.DataFrame, x_title: str, y_title: str,
               series: dict[str, str], height: int = 260, zero_line: bool = False,
               colors: list[str] | None = None, dashed: tuple[str, ...] = ()):
    long = df[["x"] + list(series)].melt(id_vars="x", var_name="serie", value_name="valeur")
    long["serie"] = long["serie"].map(series)
    labels = list(series.values())
    palette = (colors or [CHART_MAIN, CHART_ALT])[:len(labels)]
    dash_values = [[5, 4] if lab in dashed else [1, 0] for lab in labels]
    chart = alt.Chart(long).mark_line(strokeWidth=2.4).encode(
        x=alt.X("x:Q", title=x_title),
        y=alt.Y("valeur:Q", title=y_title),
        color=alt.Color("serie:N", scale=alt.Scale(domain=labels, range=palette),
                        legend=alt.Legend(orient="top", title=None)),
        strokeDash=alt.StrokeDash("serie:N", scale=alt.Scale(domain=labels, range=dash_values), legend=None),
        tooltip=[alt.Tooltip("x:Q", title=x_title), alt.Tooltip("serie:N", title="Série"),
                 alt.Tooltip("valeur:Q", title=y_title, format=".2f")],
    )
    if zero_line:
        chart += alt.Chart(pd.DataFrame({"v": [0]})).mark_rule(color=CHART_REF).encode(y="v:Q")
    return style_chart(chart.properties(height=height))


# ==============================================================================
# CHARGEMENT ET EN-TÊTE
# ==============================================================================
st.markdown(BASE_CSS, unsafe_allow_html=True)

df_ana = load_analysis_data(ANALYSIS_CSV)
df_inj_raw = load_injuries_data(INJURIES_CSV)
games_meta = load_games_data(GAMES_CSV)

yesterday_title, yesterday_ticker, yesterday_mood = yesterday_ticker_html(df_ana, games_meta)
last5_html = last_five_dots_html(df_ana, games_meta)
TEAM_FORM = team_form_map(df_ana, games_meta, n=5)
B2B_MAP = b2b_set(df_ana)

a_venir = df_ana[df_ana.apply(lambda r: is_not_started(r, games_meta), axis=1)].drop_duplicates(["Date", "Match"])
n_next = int((a_venir["Date"] == a_venir["Date"].min()).sum()) if len(a_venir) else 0
st.markdown(
    f"<nav class='brand'><span class='brand-identity'>{BRAND_BALL}<span>PRONOS<b>/</b>NBA</span></span>"
    "<span>Stats + Kelly + Forme</span></nav>"
    f"<header class='hero'><div class='hero-copy'><span class='hero-kicker'>PRONOS NBA · TABLEAU DE BORD</span>"
    "<h1>Nombre de matchs dans la soirée <em>({n_next})</em></h1>"
    "<p>Le bilan de tes pronostics, les probabilités et la prochaine soirée — dans un tableau de bord lisible.</p></div>{HERO_SCENE}"
    "<div class='warn'><strong>Les paris comportent des risques.</strong> "
    "Les cotes sont construites pour avantager les bookmakers sur la durée. Ici, c'est un projet de statistiques, pas des conseils. "
    "Les cotes et les blessures sont datées de ce matin : vérifie-les avant de miser. Ne mise jamais l'argent dont tu as besoin. Besoin d'aide : Joueurs Info Service, 09 74 75 13 13.</div></header>",
    unsafe_allow_html=True,
)
col_f, col_tz, col_th, _ = st.columns([1, 1.4, 1, 2], vertical_alignment="bottom")
theme = col_th.selectbox("Thème", ["Auto", "Clair", "Sombre"], key="theme")
LIGHT = "--bg:#F7F4F8;--card:#FFFFFF;--card-2:#F4F0F7;--surface:#E9E2EE;--primary:#5B3A8E;--home-bar:#6D4AA2;--home-text:#43187A;--away-bar:#B85A50;--away-text:#8F3D35;--win:#4F7A5A;--loss:#A34A4A;--pending:#9A6A2A;--text:#241B2E;--muted:#6E6258;--line:#241B2E1A;--line-strong:#241B2E33"
DARK = "--bg:#171419;--card:#211C24;--card-2:#1B171F;--surface:#2C2530;--primary:#8B6FC0;--home-bar:#8C82D8;--home-text:#E2DDF4;--away-bar:#D98A8A;--away-text:#F0C4CC;--win:#8FBC9A;--loss:#D98A8A;--pending:#D0B27A;--text:#F1E9E2;--muted:#B7A99A;--line:#F1E9E21F;--line-strong:#F1E9E233"
if theme != "Auto":
    st.markdown(f"<style>:root{{{LIGHT if theme == 'Clair' else DARK}}}</style>", unsafe_allow_html=True)
with col_tz:
    fuseau_choisi = st.selectbox("Fuseau horaire", list(TIMEZONES), index=0, key="fuseau_choisi")
TZ_AFFICHAGE = ZoneInfo(TIMEZONES[fuseau_choisi])

if yesterday_ticker:
    st.markdown(
        f"<div class='recap-head'>"
        f"<span style='display:inline-flex;align-items:center;flex-wrap:wrap;gap:0.55rem'>"
        f"<strong>{html.escape(yesterday_title)}</strong>{last5_html}</span>"
        f"<span><span class='badge badge-win'>Bon</span><span class='badge badge-loss'>Raté</span>"
        f"<span class='badge badge-pending'>En attente</span></span></div>"
        f"{yesterday_ticker}<div class='mood-note'>{html.escape(yesterday_mood)}</div>",
        unsafe_allow_html=True,
    )

if df_ana.empty:
    st.error(f"Fichier introuvable ou vide : {ANALYSIS_CSV}. Lance d'abord run_live_pipeline.py.")
    st.stop()

st.caption(
    f"Mis à jour le {file_updated_text(ANALYSIS_CSV, TZ_AFFICHAGE)} · "
    f"Données depuis le {premiere_date_donnees(df_ana)} · "
    f"Fuseau : {fuseau_choisi}"
)

# ==============================================================================
# FILTRES (BARRE LATÉRALE)
# ==============================================================================
with col_f.popover("Filtres", use_container_width=True):
    only_strong = st.checkbox("Confiance forte seulement", key="only_strong")
    kelly_filter = st.selectbox("Miser (Kelly)", ["Tous", "Oui", "Non"], key="kelly_filter")
    prob_groups = st.multiselect("Tranche de probabilité", list(RANGE_OPTIONS), default=[], key="prob_groups")
    conf_groups = st.multiselect("Tranche de confiance", list(RANGE_OPTIONS), default=[], key="conf_groups")

    teams_series = pd.concat([
        df_ana["Match"].astype(str).str.split(" vs ").str[0],
        df_ana["Match"].astype(str).str.split(" vs ").str[1],
    ], ignore_index=True).dropna()
    all_teams = sorted({x.strip() for x in teams_series if x and x.strip()})
    selected_teams = st.multiselect("Équipes", all_teams, default=[], key="selected_teams")
    only_disagree = st.checkbox("Désaccord des modèles seulement", key="only_disagree")

df_ana = df_ana.assign(_disagree=df_ana.apply(models_disagree, axis=1))
df_f = df_ana.copy()
if only_strong:
    df_f = df_f[df_f["_strong"]]
if kelly_filter != "Tous":
    yes_mode = kelly_filter == "Oui"
    df_f = df_f[df_f["Miser (Kelly)"].apply(is_yes) == yes_mode]
df_f = filter_by_ranges(df_f, "Prob_num", prob_groups)
df_f = filter_by_ranges(df_f, "Conf_num", conf_groups)
if selected_teams:
    team_filter = pd.Series(False, index=df_f.index)
    for team in selected_teams:
        team_filter |= df_f["Match"].astype(str).str.contains(re.escape(team), case=False, na=False)
    df_f = df_f[team_filter]
if only_disagree:
    df_f = df_f[df_f["_disagree"]]


def toggle_strong():
    st.session_state["only_strong"] = not st.session_state["only_strong"]


def toggle_kelly():
    current = st.session_state["kelly_filter"]
    st.session_state["kelly_filter"] = "Oui" if current != "Oui" else "Tous"


def reset_filters():
    st.session_state["only_strong"] = False
    st.session_state["kelly_filter"] = "Tous"
    st.session_state["only_disagree"] = False
    st.session_state["prob_groups"] = []
    st.session_state["conf_groups"] = []
    st.session_state["selected_teams"] = []
    st.session_state["spotlight_match"] = None


def verdicts() -> dict:
    cap, day = st.session_state.get("kelly_cap_pct", 3.0), st.session_state.get("kelly_day_cap", 10.0)
    hist = df_ana[~df_ana.apply(models_disagree, axis=1)] if st.session_state.get("kelly_no_split") else df_ana
    cfg = optimise_kelly(kelly_candidates(hist, games_meta, True), cap, day, st.session_state.get("kelly_dd_max", 20.0))[0]
    cfg = {**cfg, "fraction": cfg["fraction"] * st.session_state.get("kelly_mult", 1)}
    days: dict[str, list] = {}
    for c in kelly_candidates(hist, games_meta, False):
        days.setdefault(c["date"], []).append(c)
    bank = 100.0
    return {(b["date"], b["match"]): {**b, "montant": b["mise"] * bank, "mini": (1 + cfg["ev_min"]) / b["p_adj"]}
            for d in days.values() for b in size_day(d, cfg, cap, day)}


def verdict_html(date: str, match: str) -> str:
    b = VERDICT.get((date, match))
    if not b:
        return "<div class='verdict'>On passe</div>"
    return (f"<div class='verdict go'>Miser <strong>{b['montant']:.1f}% de ton capital</strong> sur "
            f"<strong>{html.escape(b['pari'])}</strong>, cote {b['mini']:.2f} minimum</div>")


def tug_html(prob: float, side: str, teams: list[str]) -> str:
    """Barre de % : le ballon roule vers le panier de l'équipe favorite."""
    if pd.isna(prob) or side == "Inconnu":
        return ""
    home = float(np.clip(prob if side == "Domicile" else 100 - prob, 0, 100))
    mot = "Équilibre serré" if abs(home - 50) < 8 else ("Avantage net" if abs(home - 50) < 22 else "Forte domination")
    # le ballon marque la frontière entre les deux probabilités
    away = 100 - home
    label = f"Domicile : {home:.0f}% · Extérieur : {away:.0f}%"
    return (f"<div class='court' style='--p:{home:.0f}%' title='{label}' aria-label='{label}'>{HOOP}<div class='track'><div class='fill'></div>"
            f"<div class='bball'>{BALL}</div></div><span class='flip'>{HOOP}</span></div><div class='mot'>{mot}</div>")


def render_match_card(row: pd.Series, extra_class: str = "", label: str = "",
                      default_open: bool = False, delay_idx: int = 0) -> str:
    match = _text(row.get("Match"))
    teams = [x.strip() for x in match.split(" vs ", 1)] if " vs " in match else [match, "-"]
    prob, side = _num(row.get("Prob (%)")), predicted_side(row)
    halves = []
    for idx, (team, where) in enumerate(zip(teams, ("Domicile", "Extérieur"))):
        full = TEAM_ALIASES.get(team.upper(), team)
        p = "-" if pd.isna(prob) or side == "Inconnu" else f"{prob if side == where else 100 - prob:.0f}%"
        logo = team_logo_html(team)
        name = f"<b>{html.escape((full.split() or ['-'])[-1])}</b>"
        # Les logos se font face au centre : après le nom à gauche, avant le nom à droite.
        team_identity = f"{name}{logo}" if idx == 0 else f"{logo}{name}"
        halves.append(f"<div class='side {'fav' if side == where else ''}'><small>{where}</small>"
                      f"<div class='team-name'>{team_identity}</div>"
                      f"<em>{p}</em>{team_form_dots_html(team, TEAM_FORM)}</div>")
    when = " · ".join(x for x in (_text(row.get("Date")), _text(row.get("_heure"))) if x)
    head = f"<strong>{html.escape(label)}</strong> " if label else ""
    return (
        f"<article class='poster match-card {extra_class}' style='animation-delay:{min(delay_idx * .07, .6):.2f}s'>"
        f"<div class='p-top'><span>{head}{html.escape(when)}</span><span>{game_badges_html(row, B2B_MAP)}</span></div>"
        f"<div class='duel'>{halves[0]}<i>vs</i>{halves[1]}</div>"
        f"<div class='match-prob-label'>Probabilités du modèle</div>{tug_html(prob, side, teams)}"
        f"{verdict_html(_text(row.get('Date')), match)}"
        f"<details class='card-drawer'{' open' if default_open else ''}><summary>Détails du match</summary>"
        f"<div class='drawer-body'>{diff_block_html(row)}{odds_block_html(row)}"
        f"<div class='kelly-line'>{kelly_advice_html(row)}</div>"
        f"<details class='card-drawer'><summary>Infirmerie</summary>"
        f"<div class='drawer-body'>{match_injuries_html(match, df_inj_raw)}</div></details>"
        f"</div></details></article>"
    )


# ==============================================================================
# ONGLETS
# ==============================================================================
tab_results, tab_today, tab_bets, tab_perf = st.tabs(["Résultats", "Matchs", "Paris ou Kelly", "Rendement"])

VERDICT = verdicts()

FX = r"""
(()=>{const showTickerChip=chip=>{document.querySelectorAll('.ticker-chip.ticker-chip-active').forEach(c=>c.classList.remove('ticker-chip-active'));chip.classList.add('ticker-chip-active');const score=chip.querySelector('.score')?.textContent||'';const meta=chip.querySelector('.meta')?.textContent||'';let toast=document.getElementById('line-toast');if(!toast){toast=document.createElement('div');toast.id='line-toast';toast.className='line-toast';toast.setAttribute('role','status');toast.setAttribute('aria-live','polite');document.body.appendChild(toast);}toast.textContent=`${score} · ${meta}`;toast.classList.add('line-toast-show');clearTimeout(toast._lineTimer);toast._lineTimer=setTimeout(()=>toast.classList.remove('line-toast-show'),2400);};
 document.addEventListener('click',e=>{const t=e.target.closest('.side');if(!t)return;const c=t.closest('.poster');c.querySelectorAll('.side').forEach(a=>a.classList.remove('mine'));t.classList.add('mine');const fav=t.classList.contains('fav');let n=c.querySelector('.choice');if(!n){n=document.createElement('div');n.className='choice';c.querySelector('.duel').after(n);}n.textContent=fav?'Ton choix : comme le modèle':'Ton choix : contre le modèle';});
 document.addEventListener('click',e=>{const chip=e.target.closest('.ticker-chip');if(!chip)return;showTickerChip(chip);});
 document.addEventListener('keydown',e=>{const chip=e.target.closest?.('.ticker-chip');if(!chip||e.target!==chip||(e.key!=='Enter'&&e.key!==' '))return;e.preventDefault();showTickerChip(chip);});
})();
"""
components.html(f"<script>const d=window.parent.document;if(!d.getElementById('fx')){{const s=d.createElement('script');s.id='fx';s.textContent={json.dumps(FX)};d.body.appendChild(s);}}</script>", height=0)

with tab_results:
    result_title, result_ticker, result_mood = yesterday_ticker_html(df_f, games_meta)
    if not result_ticker:
        st.info("Aucun résultat disponible avec ces filtres pour le moment.")
    else:
        target, result_rows = latest_finished_games(df_f, games_meta)
        summary = result_summary(result_rows)
        ordered_results = result_rows.sort_values("Match")
        compact_rows = [result_row_html(row, games_meta) for _, row in ordered_results.head(6).iterrows()]
        mood_line = html.escape(result_mood)
        if summary["settled"]:
            mood_line += f" · {summary['accuracy']:.0f}% de réussite"
        st.markdown(
            f"<section class='results-hero results-hero-compact'>"
            f"<div class='results-hero-copy'><span class='eyebrow'>DERNIÈRE SOIRÉE · {target.strftime('%d/%m/%Y')}</span>"
            f"<h2>{html.escape(result_title)}</h2><p>{mood_line}</p></div>"
            f"<div class='result-metrics'>"
            f"<div class='result-metric win'><span>Bons</span><strong class='num'>{summary['wins']}</strong></div>"
            f"<div class='result-metric loss'><span>Ratés</span><strong class='num'>{summary['losses']}</strong></div>"
            f"<div class='result-metric pending'><span>En attente</span><strong class='num'>{summary['pending']}</strong></div>"
            f"</div></section>"
            f"<div class='results-section-head results-section-head-compact'><div><span class='eyebrow'>DERNIERS PRONOSTICS</span>"
            f"<h3>La soirée en un coup d'œil</h3></div><span class='results-count num'>{len(result_rows)} match(s)</span></div>"
            f"<div class='result-list'>{''.join(compact_rows)}</div>",
            unsafe_allow_html=True,
        )
        if len(ordered_results) > 6:
            st.caption("Les autres matchs sont disponibles dans « Détail match par match ».")
        with st.expander("Détail match par match"):
            cards = [result_card_html(row, games_meta, i) for i, (_, row) in enumerate(ordered_results.iterrows())]
            st.markdown(f"{result_ticker}<div class='result-grid'>{''.join(cards)}</div>", unsafe_allow_html=True)
        recent = recent_results_rows(df_f, games_meta)
        if not recent.empty:
            with st.expander("Historique des 10 derniers pronostics"):
                show_table(recent, hide_index=True)

with tab_today:
    st.markdown(
        "<div class='matchs-heading'><span class='eyebrow'>PROCHAINES AFFICHES</span>"
        "<h2>La soirée à venir</h2><p>Les matchs à venir, leurs probabilités et les paris Kelly associés.</p></div>",
        unsafe_allow_html=True,
    )
    upcoming = df_f[df_f.apply(lambda r: is_not_started(r, games_meta), axis=1)].copy()
    unknown_today = int(df_f.apply(lambda r: match_state(r, games_meta) == "unknown", axis=1).sum())
    if unknown_today:
        st.caption(f"{unknown_today} match(s) non classé(s) (ni à venir, ni terminé).")

    if upcoming.empty:
        st.info("Aucun match à venir avec ces filtres.")
        st.button("Réinitialiser les filtres", on_click=reset_filters, type="primary", key="btn_reset_empty")
    else:
        upcoming["_heure"] = upcoming.apply(
            lambda r: get_game_time(r.get("Date", ""), r.get("Match", ""), games_meta, TZ_AFFICHAGE), axis=1)
        upcoming["_sort"] = upcoming["_heure"].apply(time_sort_key)
        upcoming["_ev"] = upcoming.apply(kelly_ev, axis=1).fillna(-999)
        upcoming = upcoming.sort_values(["Date_dt", "_sort", "Match"], na_position="last")

        n_strong = int(upcoming["_strong"].sum())
        n_kelly = int(upcoming["Miser (Kelly)"].apply(is_yes).sum())

        col_a, col_b, col_c, col_d = st.columns(4)
        with col_a:
            st.button(f"Matchs affichés : {len(upcoming)}", key="btn_filtered", use_container_width=True)
        with col_b:
            st.button(f"Confiance forte : {n_strong}", key="btn_strong", on_click=toggle_strong,
                      type="primary" if st.session_state["only_strong"] else "secondary",
                      use_container_width=True)
        with col_c:
            st.button(f"Kelly repérés : {n_kelly}", key="btn_kelly", on_click=toggle_kelly,
                      type="primary" if st.session_state["kelly_filter"] == "Oui" else "secondary",
                      use_container_width=True)
        with col_d:
            if st.button("Match au hasard", key="btn_random", use_container_width=True):
                choices = upcoming["Match"].tolist()
                current = st.session_state.get("spotlight_match")
                pool = [m for m in choices if m != current] if len(choices) > 1 else choices
                st.session_state["spotlight_match"] = random.choice(pool)
                st.rerun()

        vue = st.radio("Afficher", ["Tous", "À miser", "Confiance forte"], horizontal=True, key="vue_rapide")
        garde = upcoming
        if vue == "À miser":
            garde = upcoming[[k in VERDICT for k in zip(upcoming["Date"], upcoming["Match"])]]
        elif vue == "Confiance forte":
            garde = upcoming[upcoming["_strong"]]
        if garde.empty:
            st.info("Rien dans cette vue, voici tous les matchs.")
        else:
            upcoming = garde

        default_spot = upcoming.sort_values(["_ev", "Prob_num"], ascending=[False, False]).iloc[0]
        picked_name = st.session_state.get("spotlight_match")
        if picked_name and picked_name in upcoming["Match"].values:
            spot = upcoming[upcoming["Match"] == picked_name].iloc[0]
            spot_label = "Tirage au sort"
        else:
            spot = default_spot
            spot_label = "Affiche du soir · meilleur signal"

        soir = upcoming[upcoming["Date"] == upcoming["Date"].iloc[0]]
        paris = [VERDICT[k] for k in zip(soir["Date"], soir["Match"]) if k in VERDICT]
        stat_strip([("Prochaine soirée", str(soir["Date"].iloc[0])), ("Matchs", str(len(soir))),
                    ("Paris conseillés", str(len(paris))), ("À engager", f"{sum(b['montant'] for b in paris):.1f}% du capital"),
                    ("Premier match", soir["_heure"].iloc[0] or "-")])
        st.markdown("<div class='sec'>Affiche du soir</div>" + render_match_card(spot, "spotlight", spot_label, False), unsafe_allow_html=True)

        if st.session_state.get("spotlight_match") and st.button("Revenir au meilleur signal", key="btn_reset_spot"):
            st.session_state["spotlight_match"] = None
            st.rerun()

        spot_match_name = _text(spot.get("Match"))
        upcoming_rest = upcoming[upcoming["Match"] != spot_match_name]
        if upcoming_rest.empty:
            st.caption("Aucun autre match à venir pour cette sélection.")
        else:
            cards = [render_match_card(row, delay_idx=i) for i, (_, row) in enumerate(upcoming_rest.iterrows())]
            st.markdown(f"<div class='sec'>Tous les matchs</div><div class='posters'>{''.join(cards)}</div>", unsafe_allow_html=True)

with tab_perf:
    st.caption("Bilan sur les matchs terminés dont le résultat est connu.")
    states_f = df_f.apply(lambda r: match_state(r, games_meta), axis=1)
    settled = df_f[states_f == "final_settled"].copy()
    settled["_outcome"] = settled.apply(lambda r: prediction_outcome(r)[0], axis=1)
    settled = settled[settled["_outcome"].isin(["yesterday-win", "yesterday-loss"])].copy()

    pending_count = int((states_f == "final_pending").sum())
    if pending_count:
        st.caption(f"{pending_count} match(s) terminé(s) encore en attente de mise à jour.")

    if settled.empty:
        st.info("Aucun match terminé exploitable avec ces filtres.")
    else:
        settled["is_win"] = (settled["_outcome"] == "yesterday-win").astype(int)
        ordered = settled.sort_values("Date_dt")
        total = len(ordered)
        wins = int(ordered["is_win"].sum())
        accuracy = wins / total * 100
        results = ordered["is_win"].tolist()
        last10 = ordered["is_win"].tail(10)

        current_streak = 0
        for result in reversed(results):
            if result != results[-1]:
                break
            current_streak += 1
        best_w = best_l = run_w = run_l = 0
        for result in results:
            if result == 1:
                run_w += 1; run_l = 0; best_w = max(best_w, run_w)
            else:
                run_l += 1; run_w = 0; best_l = max(best_l, run_l)

        st.markdown(sample_badge_html(total), unsafe_allow_html=True)
        stat_strip(
            [
                ("Matchs réglés", str(total)),
                ("10 derniers", f"{last10.mean() * 100:.0f}%"),
                ("Série en cours", f"{current_streak} {'V' if results[-1] == 1 else 'D'}"),
                ("Record V / D", f"{best_w}V / {best_l}D"),
            ],
            donut=(accuracy, "Réussite globale", f"{wins}/{total}"),
        )

        tab_vue, tab_tend, tab_det = st.tabs(["Vue d'ensemble", "Évolution", "Tableau complet"])

        with tab_vue:
            def _group_row(label: str, d: pd.DataFrame) -> dict:
                n = len(d)
                return {
                    "Groupe": label, "Matchs": n,
                    "Réussite (%)": round(d["is_win"].mean() * 100, 1) if n else np.nan,
                    "Prob. moyenne (%)": round(d["Prob_num"].mean(), 1) if n else np.nan,
                }

            strong_df = ordered[ordered["_strong"]]
            std_df = ordered[~ordered["_strong"]]
            show_table(pd.DataFrame([_group_row("Confiance forte", strong_df), _group_row("Classique", std_df)]),
                       hide_index=True)

            left_h, right_h = st.columns(2)
            with left_h:
                side_df = ordered.assign(_side=ordered.apply(predicted_side, axis=1))
                side_df = side_df[side_df["_side"].isin(["Domicile", "Extérieur"])]
                if not side_df.empty:
                    side_stats = side_df.groupby("_side").agg(Matchs=("is_win", "count"), Gagnes=("is_win", "sum"))
                    side_stats["y"] = (side_stats["Gagnes"] / side_stats["Matchs"] * 100).round(1)
                    st.altair_chart(
                        bar_chart(side_stats[["y"]].rename_axis("x").reset_index(), "Position prévue", "Réussite (%)"),
                        use_container_width=True,
                    )
            with right_h:
                by_prob = bucket_stats(ordered, "Prob_num")
                if not by_prob.empty:
                    st.altair_chart(
                        bar_chart(by_prob.reset_index().rename(columns={"Tranche": "x", "Réussite (%)": "y"}),
                                  "Tranche de probabilité", "Réussite (%)"),
                        use_container_width=True,
                    )

        with tab_vue, st.expander("Régresseur"):
            reg = ordered.copy()
            reg["_pd"] = to_float(reg["Diff prédit"])
            reg["_rd"] = to_float(reg["Diff réel"])
            reg = reg.dropna(subset=["_pd", "_rd"])
            if reg.empty:
                st.info("Pas assez de données d'écart pour juger le régresseur.")
            else:
                reg["_err"] = (reg["_pd"] - reg["_rd"]).abs()
                reg["_reg_home"] = reg["_pd"] > 0
                reg["_real_home"] = reg["_rd"] > 0
                reg["_reg_ok"] = (reg["_rd"] != 0) & (reg["_reg_home"] == reg["_real_home"])
                reg["_cls_ok"] = reg["is_win"].astype(bool)

                stat_strip([
                    ("Matchs évalués", str(len(reg))),
                    ("Erreur moyenne", f"{reg['_err'].mean():.1f} pt"),
                    ("Erreur médiane", f"{reg['_err'].median():.1f} pt"),
                    ("Bon vainqueur (régresseur)", f"{reg['_reg_ok'].mean() * 100:.1f}%"),
                    ("Bon vainqueur (classificateur)", f"{reg['_cls_ok'].mean() * 100:.1f}%"),
                ])

                left_r, right_r = st.columns([1, 1])
                with left_r:
                    lim = float(np.nanmax(np.abs(reg[["_pd", "_rd"]].to_numpy()))) or 1.0
                    points = (
                        alt.Chart(reg[["_pd", "_rd"]].rename(columns={"_pd": "Écart prévu", "_rd": "Écart réel"}))
                        .mark_circle(size=70, color=CHART_MAIN)
                        .encode(x="Écart prévu", y="Écart réel", tooltip=["Écart prévu", "Écart réel"])
                    )
                    diagonal = (
                        alt.Chart(pd.DataFrame({"Écart prévu": [-lim, lim], "Écart réel": [-lim, lim]}))
                        .mark_line(color=CHART_REF, strokeDash=[4, 4])
                        .encode(x="Écart prévu", y="Écart réel")
                    )
                    st.altair_chart(style_chart((points + diagonal).properties(height=280)), use_container_width=True)
                with right_r:
                    detail = reg.sort_values("Date_dt", ascending=False)[
                        ["Date", "Match", "Diff prédit", "Diff réel", "_err", "_reg_ok"]].copy()
                    detail["_reg_ok"] = detail["_reg_ok"].map({True: "✓", False: "✕"})
                    show_table(
                        detail.rename(columns={"Diff prédit": "Écart prévu", "Diff réel": "Écart réel",
                                               "_err": "Erreur (pt)", "_reg_ok": "Juste ?"}),
                        hide_index=True,
                    )

        with tab_vue, st.expander("Calibration"):
            cal = bucket_stats(ordered, "Prob_num")
            if not cal.empty:
                cal = cal.rename(columns={"Moyenne": "Prob. annoncée (%)"})
                cal["Écart (pts)"] = (cal["Réussite (%)"] - cal["Prob. annoncée (%)"]).round(1)
                show_table(cal)
            conf_stats = bucket_stats(ordered, "Conf_num")
            if not conf_stats.empty:
                st.altair_chart(
                    bar_chart(conf_stats.reset_index().rename(columns={"Tranche": "x", "Réussite (%)": "y"}),
                              "Tranche de confiance", "Réussite (%)"),
                    use_container_width=True,
                )
                show_table(conf_stats)

        with tab_tend:
            trend = pd.DataFrame({
                "x": range(1, total + 1),
                "Moyenne 10": ordered["is_win"].rolling(10, min_periods=3).mean().mul(100).round(1).values,
                "Cumul": (ordered["is_win"].cumsum() / np.arange(1, total + 1) * 100).round(1).values,
            })
            st.altair_chart(
                line_chart(trend, "Match #", "Réussite (%)",
                           {"Cumul": "Réussite cumulée", "Moyenne 10": "Moyenne sur 10 matchs"}),
                use_container_width=True,
            )

        with tab_vue, st.expander("Équipes"):
            upsets = upset_table(ordered)
            ranked = upsets[upsets["Matchs"] >= MIN_MATCHS_TEAM].head(10) if not upsets.empty else pd.DataFrame()
            if ranked.empty:
                st.info("Pas assez de matchs par équipe pour ce classement.")
            else:
                left_u, right_u = st.columns([1.1, 1])
                with left_u:
                    rate_chart = (ranked[["Taux surprise (%)"]].rename(columns={"Taux surprise (%)": "y"})
                                  .rename_axis("x").reset_index())
                    st.altair_chart(bar_chart(rate_chart, "Équipe", "Taux surprise (%)", ref=None),
                                    use_container_width=True)
                with right_u:
                    show_table(
                        ranked[["Matchs", "Victoires surprises", "Défaites surprises",
                                "Surprises totales", "Taux surprise (%)"]]
                        .rename_axis("Équipe").reset_index(),
                        hide_index=True,
                    )

        with tab_det:
            cols = [c for c in COLS_BILAN if c in ordered.columns]
            show_table(ordered.sort_values("Date_dt", ascending=False)[cols].rename(columns=COLS_BILAN), hide_index=True)

with tab_bets:
    c3, c4, c5 = st.columns(3)
    bankroll = capital_init = 100.0  # tout est exprimé en % du capital
    cap_pct = c3.number_input("Max par pari (%)", 0.5, 10.0, 3.0, 0.5, key="kelly_cap_pct")
    day_cap = c4.number_input("Max par soirée (%)", 2.0, 30.0, 10.0, 1.0, key="kelly_day_cap")
    dd_max = c5.number_input("Perte max tolérée (%)", 5.0, 60.0, 20.0, 5.0, key="kelly_dd_max")
    exclude_split = st.checkbox("Écarter les désaccords de modèles", key="kelly_no_split")
    df_k = df_f[~df_f["_disagree"]] if exclude_split else df_f
    hist_all = df_ana[~df_ana["_disagree"]] if exclude_split else df_ana

    # Réglage sur tout l'historique (les filtres ne servent pas à choisir les paramètres)
    cfg, test, found = optimise_kelly(kelly_candidates(hist_all, games_meta, True), cap_pct, day_cap, dd_max)

    mult = st.select_slider("Multiplicateur de mise", [1, 2, 3, 5, 10], value=1, format_func=lambda m: f"x{m}", key="kelly_mult")
    cfg_x = {**cfg, "fraction": cfg["fraction"] * mult}
    past = kelly_candidates(df_k, games_meta, True)
    if past:
        rows = []
        for m in (1, 2, 3, 5, 10):
            r = simulate(past, capital_init, {**cfg, "fraction": cfg["fraction"] * m}, cap_pct, day_cap)
            rows.append({"Mise": f"x{m}", "Rendement (%)": round(r["rend"], 1), "Pire baisse (%)": round(r["dd"], 1), "Paris": r["n"]})
        show_table(pd.DataFrame(rows), hide_index=True)
        st.caption("Simulation sur le passé. Les plafonds par pari et par soirée s'appliquent et freinent les gros multiplicateurs.")
    if mult >= 5:
        st.error(f"x{mult} : si le modèle surestime ses chances, les pertes grossissent bien plus vite que les gains.")

    st.caption(
        f"Réglages {'retenus' if found else 'par défaut (historique insuffisant ou aucun réglage rentable)'} : "
        f"Kelly x {cfg['fraction']:.2f} · poids du modèle {cfg['poids']:.0%} (reste : marché) · "
        f"cote ≤ {cfg['cote_max']:.2f} · EV min {cfg['ev_min']:.0%}")
    if test:
        msg = (f"Contrôle sur les soirées récentes, non utilisées pour le réglage : {test['rend']:+.1f}% "
               f"sur {test['n']} paris (perte max {test['dd']:.1f}%).")
        if test["n"] >= MIN_BETS_FOR_CONCLUSION and test["rend"] > 0:
            st.success(msg + " Encourageant, sans garantie pour la suite.")
        else:
            st.warning(msg + " Pas de preuve d'un avantage : reste en paris fictifs.")

with tab_bets:
    st.markdown("<div class='sec'>→ Kelly de base contre Kelly optimisé</div>", unsafe_allow_html=True)
    base = build_kelly_bets(df_k, capital_init)
    opt = simulate(past, capital_init, cfg_x, cap_pct, day_cap)
    if base.empty or not opt["curve"]:
        st.info("Pas encore assez de paris réglés pour comparer.")
    else:
        summary = kelly_summary(base, capital_init)
        st.markdown(sample_badge_html(summary["n"]), unsafe_allow_html=True)
        stat_strip([("Base : rendement", f"{summary['rendement']:+.1f}%"),
                    ("Base : ROI", f"{summary['roi']:+.1f}%"), ("Base : perte max", f"{summary['dd']:.1f}%")])
        stat_strip([("Optimisé : rendement", f"{opt['rend']:+.1f}%"),
                    ("Optimisé : ROI", f"{opt['roi']:+.1f}%"), ("Optimisé : perte max", f"{opt['dd']:.1f}%")])
        st.caption("La courbe optimisée inclut la période de réglage : elle est flatteuse. Fie-toi au contrôle ci-dessus.")
        by_day = base.groupby("Date")["Capital ($)"].last()
        dates = sorted({c["date"] for c in kelly_candidates(df_k, games_meta, True)} | set(by_day.index))
        opt_by_day = dict(zip(sorted({c["date"] for c in kelly_candidates(df_k, games_meta, True)}), opt["curve"]))
        curve = pd.DataFrame({"x": range(1, len(dates) + 1),
                              "base": by_day.reindex(dates).ffill().fillna(capital_init).values,
                              "opt": pd.Series(opt_by_day).reindex(dates).ffill().fillna(capital_init).values})
        st.altair_chart(line_chart(curve, "Soirée", "Capital (base 100)", {"base": "Kelly de base", "opt": "Kelly optimisé"},
                                   colors=[CHART_MAIN, CHART_OPT]), use_container_width=True)
        with st.expander("Détail des paris du Kelly de base"):
            show_table(base[["Date", "Match", "Pari", "Cote", "Mise (%)"]], hide_index=True)

def flat_stats(bets: pd.DataFrame, low: float, high: float, stake: float) -> dict:
    b = bets[(bets["cote"] >= low) & (bets["cote"] <= high)]
    units = np.where(b["won"], b["cote"] - 1, -1.0)
    return {"Cotes": f"{low:.2f} à {high:.2f}", "Paris": len(b),
            "Réussite (%)": round(b["won"].mean() * 100, 1) if len(b) else 0.0,
            "Gain (% capital)": round(units.sum() * stake, 1),
            "ROI (%)": round(units.mean() * 100, 1) if len(b) else 0.0}


with tab_bets:
    st.markdown("<div class='sec'>→ Mise fixe par tranche de cote</div>", unsafe_allow_html=True)
    f1, f2, f3 = st.columns([2, 1, 1], vertical_alignment="bottom")
    low, high = f1.slider("Cotes entre", 1.05, 5.0, (1.40, 2.40), 0.05, key="flat_range")
    stake = f2.number_input("Mise fixe (% du capital de départ)", 0.5, 10.0, 2.0, 0.5, key="flat_stake")
    value_only = f3.checkbox("Seulement si le modèle voit de la valeur", key="flat_ev")
    rows = []
    for _, r in df_f.drop_duplicates(["Date", "Match"], keep="last").iterrows():
        odds, prob = predicted_pick_odds(r), _num(r.get("Prob (%)"))
        if not _has_settled_result(r) or pd.isna(odds) or pd.isna(prob) or (value_only and prob / 100 * odds <= 1):
            continue
        rows.append({"date": _text(r.get("Date")), "cote": float(odds),
                     "won": same_team(_text(r.get("Vrai vainqueur")), _text(r.get("Équipe prédite")))})
    if not rows:
        st.info("Aucun match réglé avec des cotes pour cette sélection.")
    else:
        bets = pd.DataFrame(rows).sort_values("date")
        res = flat_stats(bets, low, high, stake)
        st.markdown(sample_badge_html(res["Paris"]), unsafe_allow_html=True)
        stat_strip([("Paris", str(res["Paris"])), ("Réussite", f"{res['Réussite (%)']}%"),
                    ("Gain", f"{res['Gain (% capital)']:+.1f}%"), ("ROI", f"{res['ROI (%)']:+.1f}%")])
        cut_date = bets["date"].iloc[int(len(bets) * 0.7)]
        old, new = bets[bets["date"] < cut_date], bets[bets["date"] >= cut_date]
        edges = [1.05, 1.3, 1.5, 1.7, 1.9, 2.1, 2.4, 2.8, 3.5, 5.0]
        found = [(flat_stats(old, a, b, stake), a, b) for i, a in enumerate(edges) for b in edges[i + 1:]]
        found = sorted((x for x in found if x[0]["Paris"] >= MIN_BETS_FOR_CONCLUSION),
                       key=lambda x: x[0]["ROI (%)"], reverse=True)[:5]
        if not found:
            st.info("Pas encore assez de paris pour chercher la meilleure tranche (30 minimum sur les soirées anciennes).")
        else:
            table = []
            for stats, a, b in found:
                check = flat_stats(new, a, b, stake)
                table.append({"Cotes": stats["Cotes"], "Paris (anciens)": stats["Paris"], "ROI ancien (%)": stats["ROI (%)"],
                              "Paris (récents)": check["Paris"], "ROI récent (%)": check["ROI (%)"]})
            st.caption("Les 5 meilleures tranches sur les soirées anciennes, puis leur résultat sur les soirées récentes. "
                       "Une tranche n'est intéressante que si les deux ROI restent positifs.")
            show_table(pd.DataFrame(table), hide_index=True)

st.markdown(
    "<div style='border-top:1px solid var(--line);margin-top:2rem;padding-top:1rem;color:var(--muted);font-size:.85rem'>"
    "Design inspiré de <a href='https://labs.griflan.com/' target='_blank' style='color:var(--text)'>Griflan Labs</a></div>",
    unsafe_allow_html=True,
)

# ==============================================================================
# DIAGNOSTIC (BARRE LATÉRALE)
# ==============================================================================
with st.expander("État des fichiers"):
    st.write(f"Prédictions : {'OK' if ANALYSIS_CSV.exists() else 'introuvable'}")
    st.write(f"Calendrier NBA : {'OK' if GAMES_CSV.exists() else 'introuvable'}")
    st.write(f"Blessures : {'OK' if INJURIES_CSV.exists() else 'introuvable'}")
    st.write(f"Lignes chargées : {len(df_ana)}")
    st.write(f"Confiance forte : {int(df_ana['_strong'].sum())}")
    states_all = df_ana.apply(lambda r: match_state(r, games_meta), axis=1).value_counts().to_dict()
    st.write(f"Statuts : {states_all}")