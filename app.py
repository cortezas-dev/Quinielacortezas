"""
📊 Panel de Cuotas y Partidos — Streamlit + The Odds API
Listo para desplegar en Streamlit Community Cloud (share.streamlit.io) vía GitHub.

Novedades de esta versión:
  • Modo 🤖 Automático: detecta solo las competiciones con partidos (Primera, Segunda, femenino,
    Copa del Rey, Champions y selecciones) y elige la próxima jornada de cada una.
    Usa el calendario gratuito de la API, así que solo gasta créditos donde hay partidos.
  • Probabilidad real: consenso de todas las casas, sin margen (Shin / potencia / proporcional),
    con indicador de fiabilidad. La probabilidad implícita (1/cuota) se sigue mostrando.
  • Pestaña ⚙️ Opciones con todos los ajustes.
"""

import html as htmllib
import math
import random
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import streamlit as st

# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN GENERAL
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Panel de Cuotas",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE = "https://api.the-odds-api.com/v4"
ODDS_TTL = 900  # las cuotas se guardan 15 min en caché para ahorrar créditos
BEST = "⭐ Mejor cuota (todas las casas)"
OTHER = "🏅 Otros deportes"
PROB = "Prob real (%)"

MODE_AUTO = "🤖 Automático (recomendado)"
MODE_AGENDA = "🌍 Agenda manual"
MODE_SINGLE = "🎯 Una competición"
MODES = [MODE_AUTO, MODE_AGENDA, MODE_SINGLE]

GROUP_MAP = {
    "Soccer": "⚽ Fútbol",
    "Basketball": "🏀 Baloncesto",
    "Baseball": "⚾ Béisbol",
    "Tennis": "🎾 Tenis",
}
CATEGORY_ORDER = ["⚽ Fútbol", "🏀 Baloncesto", "⚾ Béisbol", "🎾 Tenis", OTHER]

# Tipos de competición que vigila el modo automático (el orden marca la prioridad)
COMP_TYPES = {
    "primera": "Primera División (masc.)",
    "copa": "Copa del Rey",
    "champions": "Champions League",
    "segunda": "Segunda División (masc.)",
    "femenino": "Fútbol femenino",
    "selecciones": "Selecciones",
}
COMP_ORDER = list(COMP_TYPES)
# Duración típica de una "jornada" (horas desde el primer partido) para agrupar partidos
SPAN_HOURS = {"primera": 96, "copa": 72, "champions": 60, "segunda": 96, "femenino": 96, "selecciones": 96}
NATIONAL_PATTERNS = (
    "world_cup", "nations_league", "european_championship", "euro_qualification",
    "copa_america", "africa_cup", "gold_cup", "asian_cup", "friendl", "international",
)
COPA_KEY = "soccer_spain_copa_del_rey"
SPAIN_FIRST = ["soccer_spain_la_liga", "soccer_spain_segunda_division", COPA_KEY]
PREFERRED_AGENDA = [
    "soccer_spain_la_liga", COPA_KEY, "soccer_spain_segunda_division",
    "soccer_uefa_champs_league", "basketball_nba", "basketball_euroleague", "baseball_mlb",
    "soccer_epl",
]

MAIN_MARKETS = {
    "h2h": "Ganador (1X2 / Moneyline)",
    "totals": "Totales (Over/Under)",
    "spreads": "Hándicap (Spread)",
}
EXTRA_MARKETS = {
    "totals_h1": "Totales 1.ª mitad (Over/Under)",
    "btts": "Ambos equipos marcan (BTTS)",
    "team_totals": "Totales por equipo (Over/Under)",
}
MARKET_LABELS = {**MAIN_MARKETS, **EXTRA_MARKETS}
MARKET_SHORT = {
    "h2h": "1X2/ML", "totals": "O/U", "spreads": "HC",
    "totals_h1": "1H O/U", "btts": "BTTS", "team_totals": "TT O/U",
}
EXTRA_SUPPORT = {
    "btts": {"Soccer"},
    "totals_h1": {"Soccer", "Basketball", "American Football"},
    "team_totals": {"Soccer", "Basketball", "Baseball", "Ice Hockey", "American Football"},
}

# Casas "de referencia" (precios más afinados): pesan más en el consenso
SHARP = {
    "pinnacle": 3.0, "betfair_ex_eu": 3.0, "betfair_ex_uk": 3.0, "betfair_ex_au": 3.0,
    "matchbook": 2.0, "smarkets": 2.0,
}
METHODS = ["Shin (recomendado)", "Potencia", "Proporcional"]
RELIAB_RANK = {"Alta": 3, "Media": 2, "Baja": 1}
RELIAB_ICON = {"Alta": "🟢 Alta", "Media": "🟡 Media", "Baja": "🔴 Baja"}

DIAS = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"]
TIMEZONES = [
    "Europe/Madrid", "Atlantic/Canary", "Europe/London", "America/New_York",
    "America/Mexico_City", "America/Argentina/Buenos_Aires", "UTC",
]

st.markdown(
    """
<style>
.hero{padding:1.2rem 1.6rem;border-radius:16px;
      background:linear-gradient(135deg,#0f766e 0%,#2563eb 100%);color:#fff;margin-bottom:1.1rem}
.hero h1{margin:0;font-size:1.8rem;color:#fff;padding:0}
.hero p{margin:.35rem 0 0;opacity:.92}
.mk-title{font-weight:600;font-size:.78rem;opacity:.75;margin:.2rem 0 .4rem;
          text-transform:uppercase;letter-spacing:.05em}
.chips{display:flex;flex-direction:column;gap:6px}
.chip{display:flex;align-items:center;gap:8px;padding:6px 10px;border-radius:10px;
      background:rgba(128,128,128,.12);border:1px solid rgba(128,128,128,.22)}
.chip-l{flex:1;font-size:.88rem}
.chip-o{font-weight:700;background:#0f766e;color:#fff;padding:2px 9px;border-radius:8px;font-size:.9rem}
.chip-p{font-size:.78rem;opacity:.7;min-width:36px;text-align:right}
.empty{opacity:.55;font-size:.85rem}
</style>
""",
    unsafe_allow_html=True,
)


# ──────────────────────────────────────────────────────────────────────────────
# UTILIDADES
# ──────────────────────────────────────────────────────────────────────────────
def eur(x: float) -> str:
    s = f"{x:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"{s} €"


def fmt_dt(dt) -> str:
    return f"{DIAS[dt.weekday()]} {dt:%d/%m} · {dt:%H:%M}"


def fmt_dt_full(dt) -> str:
    return f"{DIAS[dt.weekday()]} {dt:%d/%m/%Y} · {dt:%H:%M}"


def parse_ts(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def category_of(group: str) -> str:
    return GROUP_MAP.get(group, OTHER)


def sport_sort_key(s: dict):
    k = s["key"]
    return (SPAIN_FIRST.index(k) if k in SPAIN_FIRST else len(SPAIN_FIRST), s["title"])


def get_secret_key() -> str:
    try:
        return str(st.secrets.get("ODDS_API_KEY", ""))
    except Exception:
        return ""


def comp_type(s: dict):
    """Clasifica una competición de fútbol en uno de los tipos del modo automático."""
    if s.get("group") != "Soccer":
        return None
    k = s["key"].lower()
    t = f"{s.get('title', '')} {s.get('description', '')}".lower()
    if "women" in k or "women" in t or "femen" in t or "liga_f" in k:
        return "femenino"
    if "club" in k and "world_cup" in k:
        return None
    if k == "soccer_spain_la_liga":
        return "primera"
    if k == "soccer_spain_segunda_division":
        return "segunda"
    if k == COPA_KEY:
        return "copa"
    if k == "soccer_uefa_champs_league":
        return "champions"
    if any(p in k for p in NATIONAL_PATTERNS):
        return "selecciones"
    return None


def agenda_window(mode: str, tz: ZoneInfo):
    now = datetime.now(tz)
    midnight = datetime.combine(now.date(), datetime.min.time(), tzinfo=tz)
    if mode == "Hoy":
        return now, midnight + timedelta(days=1)
    if mode == "Mañana":
        return midnight + timedelta(days=1), midnight + timedelta(days=2)
    return now, now + timedelta(hours=24)


def next_matchday(events: list[dict], span_hours: int, now: datetime, horizon_days: int) -> list[dict]:
    """Partidos de la próxima jornada: desde el primer partido futuro hasta span_hours después."""
    upcoming = sorted(
        (e for e in events if parse_ts(e["commence_time"]) >= now), key=lambda e: e["commence_time"]
    )
    if not upcoming:
        return []
    first = parse_ts(upcoming[0]["commence_time"])
    if first > now + timedelta(days=horizon_days):
        return []
    end = first + timedelta(hours=span_hours)
    return [e for e in upcoming if parse_ts(e["commence_time"]) <= end]


# ──────────────────────────────────────────────────────────────────────────────
# THE ODDS API
# ──────────────────────────────────────────────────────────────────────────────
class OddsAPIError(Exception):
    def __init__(self, message: str, fatal: bool = False):
        super().__init__(message)
        self.fatal = fatal


def _api_get(path: str, api_key: str, params: dict | None = None):
    query = {"apiKey": api_key, **(params or {})}
    try:
        r = requests.get(f"{API_BASE}{path}", params=query, timeout=20)
    except requests.RequestException as exc:
        raise OddsAPIError(f"Error de conexión con The Odds API: {exc}") from exc

    if r.status_code == 401:
        raise OddsAPIError("API Key no válida o desactivada. Revísala en the-odds-api.com.", fatal=True)
    if r.status_code == 429:
        raise OddsAPIError("Has superado el límite de peticiones o de créditos de tu plan.", fatal=True)
    if r.status_code in (404, 422):
        raise OddsAPIError(str(r.status_code))
    if not r.ok:
        raise OddsAPIError(f"Error {r.status_code}: {r.text[:200]}")
    return r.json(), r.headers.get("x-requests-remaining")


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_sports(api_key: str) -> list[dict]:
    """Lista de competiciones activas. Endpoint gratuito (no gasta créditos)."""
    data, _ = _api_get("/sports/", api_key)
    return data


@st.cache_data(ttl=600, show_spinner=False)
def fetch_events_list(api_key: str, sport_key: str) -> list[dict]:
    """Calendario de partidos SIN cuotas. Endpoint gratuito (no gasta créditos)."""
    try:
        data, _ = _api_get(f"/sports/{sport_key}/events", api_key, {"dateFormat": "iso"})
    except OddsAPIError as exc:
        if str(exc) in ("404", "422"):
            return []
        raise
    return data


def _market_attempts(markets_csv: str) -> list[str]:
    ms = markets_csv.split(",")
    chain = [ms, [m for m in ms if m != "spreads"], [m for m in ms if m != "totals"], ["h2h"]]
    out, seen = [], set()
    for c in chain:
        txt = ",".join(c)
        if c and txt not in seen:
            seen.add(txt)
            out.append(txt)
    return out


@st.cache_data(ttl=ODDS_TTL, show_spinner=False)
def fetch_odds(api_key: str, sport_key: str, region: str, markets_csv: str = "h2h,spreads,totals"):
    """Pide cuotas probando de más a menos mercados (no todos los deportes admiten todos)."""
    last_error = None
    for markets in _market_attempts(markets_csv):
        try:
            return _api_get(
                f"/sports/{sport_key}/odds/",
                api_key,
                {"regions": region, "markets": markets, "oddsFormat": "decimal", "dateFormat": "iso"},
            )
        except OddsAPIError as exc:
            if str(exc) == "422":
                last_error = exc
                continue
            if str(exc) == "404":
                raise OddsAPIError("Competición no encontrada o sin partidos.") from exc
            raise
    raise OddsAPIError(
        "Esta competición no tiene cuotas disponibles ahora mismo para los mercados solicitados."
    ) from last_error


@st.cache_data(ttl=ODDS_TTL, show_spinner=False)
def fetch_event_market(api_key: str, sport_key: str, event_id: str, region: str, market: str):
    """Mercado adicional de UN partido. Se cobra por mercado devuelto y región."""
    try:
        data, remaining = _api_get(
            f"/sports/{sport_key}/events/{event_id}/odds",
            api_key,
            {"regions": region, "markets": market, "oddsFormat": "decimal", "dateFormat": "iso"},
        )
    except OddsAPIError as exc:
        if str(exc) in ("404", "422"):
            return [], None
        raise
    books = data.get("bookmakers", []) if isinstance(data, dict) else []
    return books, remaining


def merge_extra(ev: dict, extra_bookmakers: list[dict]) -> None:
    by_key = {b["key"]: b for b in ev.get("bookmakers", [])}
    for eb in extra_bookmakers:
        if not eb.get("markets"):
            continue
        if eb["key"] in by_key:
            by_key[eb["key"]].setdefault("markets", []).extend(eb["markets"])
        else:
            new_book = {"key": eb["key"], "title": eb.get("title", eb["key"]), "markets": list(eb["markets"])}
            ev.setdefault("bookmakers", []).append(new_book)
            by_key[eb["key"]] = new_book


# ──────────────────────────────────────────────────────────────────────────────
# DATOS DE DEMOSTRACIÓN (mismo formato que The Odds API)
# ──────────────────────────────────────────────────────────────────────────────
DEMO_SPORTS = [
    {"key": "soccer_spain_la_liga", "title": "La Liga – España", "group": "Soccer"},
    {"key": "soccer_spain_segunda_division", "title": "La Liga 2 – España", "group": "Soccer"},
    {"key": COPA_KEY, "title": "Copa del Rey", "group": "Soccer"},
    {"key": "soccer_spain_liga_f_women", "title": "Liga F (femenino) – España", "group": "Soccer"},
    {"key": "soccer_uefa_champs_league", "title": "UEFA Champions League", "group": "Soccer"},
    {"key": "soccer_international_friendlies", "title": "Amistosos de selecciones", "group": "Soccer"},
    {"key": "soccer_epl", "title": "Premier League – Inglaterra", "group": "Soccer"},
    {"key": "basketball_nba", "title": "NBA", "group": "Basketball"},
    {"key": "basketball_euroleague", "title": "Euroliga", "group": "Basketball"},
    {"key": "baseball_mlb", "title": "MLB", "group": "Baseball"},
    {"key": "tennis_atp_demo", "title": "ATP Tour (demo)", "group": "Tennis"},
    {"key": "icehockey_nhl", "title": "NHL", "group": "Ice Hockey"},
    {"key": "americanfootball_nfl", "title": "NFL", "group": "American Football"},
]

DEMO_TEAMS = {
    "soccer_spain_la_liga": [
        "Real Madrid", "FC Barcelona", "Atlético de Madrid", "Athletic Club",
        "Real Sociedad", "Villarreal", "Real Betis", "Sevilla FC", "Valencia CF",
        "Girona FC", "Celta de Vigo", "RCD Mallorca",
    ],
    "soccer_spain_segunda_division": [
        "Racing de Santander", "Real Zaragoza", "Deportivo de La Coruña", "Sporting de Gijón",
        "Elche CF", "Málaga CF", "Real Oviedo", "CD Leganés", "Granada CF", "UD Almería",
    ],
    COPA_KEY: [
        "Real Madrid", "FC Barcelona", "Atlético de Madrid", "Athletic Club", "Real Sociedad",
        "Villarreal", "Levante", "Tarancón", "Racing de Santander", "Real Zaragoza",
        "CD Eldense", "UD Logroñés",
    ],
    "soccer_spain_liga_f_women": [
        "FC Barcelona Femení", "Real Madrid Femenino", "Atlético de Madrid Femenino",
        "Athletic Club Femenino", "Levante Las Planas", "Real Sociedad Femenino",
        "Costa Adeje Tenerife", "Sevilla FC Femenino",
    ],
    "soccer_uefa_champs_league": [
        "Real Madrid", "Bayern Munich", "Paris Saint-Germain", "Inter", "FC Barcelona",
        "Manchester City", "Arsenal", "Borussia Dortmund", "Juventus", "Benfica",
    ],
    "soccer_international_friendlies": [
        "España", "Francia", "Inglaterra", "Alemania", "Portugal", "Italia",
        "Países Bajos", "Bélgica", "Croacia", "Dinamarca",
    ],
    "soccer_epl": [
        "Manchester City", "Arsenal", "Liverpool", "Chelsea", "Tottenham",
        "Newcastle", "Aston Villa", "Manchester United", "Brighton", "West Ham",
    ],
    "basketball_nba": [
        "Los Angeles Lakers", "Boston Celtics", "Golden State Warriors", "Denver Nuggets",
        "Milwaukee Bucks", "New York Knicks", "Miami Heat", "Dallas Mavericks",
        "Phoenix Suns", "Philadelphia 76ers",
    ],
    "basketball_euroleague": [
        "Real Madrid", "FC Barcelona", "Olympiacos", "Panathinaikos", "Fenerbahçe",
        "Anadolu Efes", "Partizan", "Maccabi Tel Aviv", "Baskonia", "Valencia Basket",
    ],
    "baseball_mlb": [
        "New York Yankees", "Los Angeles Dodgers", "Boston Red Sox", "Atlanta Braves",
        "Houston Astros", "New York Mets", "Chicago Cubs", "San Diego Padres",
        "Philadelphia Phillies", "San Francisco Giants",
    ],
    "tennis_atp_demo": [
        "Carlos Alcaraz", "Jannik Sinner", "Novak Djokovic", "Alexander Zverev",
        "Daniil Medvedev", "Taylor Fritz", "Casper Ruud", "Alex de Minaur",
        "Holger Rune", "Andrey Rublev",
    ],
    "icehockey_nhl": [
        "Boston Bruins", "Toronto Maple Leafs", "Edmonton Oilers", "Colorado Avalanche",
        "Vegas Golden Knights", "New York Rangers", "Florida Panthers", "Dallas Stars",
    ],
    "americanfootball_nfl": [
        "Kansas City Chiefs", "San Francisco 49ers", "Philadelphia Eagles", "Buffalo Bills",
        "Dallas Cowboys", "Baltimore Ravens", "Detroit Lions", "Miami Dolphins",
    ],
}

DEMO_BOOKS = [("bet365", "Bet365", 0.055), ("codere", "Codere", 0.070), ("pinnacle", "Pinnacle", 0.030)]
DEMO_STEP = {
    "Soccer": (1.0, 0.17), "Basketball": (5.0, 0.09), "Baseball": (1.0, 0.10),
    "Tennis": (1.0, 0.10), "Ice Hockey": (1.0, 0.12), "American Football": (3.0, 0.08),
}


def _book_odds(p: float, margin: float, rng: random.Random) -> float:
    return max(1.02, round(1 / (p * (1 + margin)) * rng.uniform(0.97, 1.03), 2))


def _base_total(key: str, group: str, rng: random.Random) -> float:
    if group == "Soccer":
        return rng.choice([2.5, 2.5, 3.5])
    if group == "Basketball":
        return (rng.randint(155, 170) if "euroleague" in key else rng.randint(214, 238)) + 0.5
    if group == "Baseball":
        return rng.choice([7.5, 8.5, 9.5])
    if group == "Tennis":
        return rng.choice([20.5, 21.5, 22.5])
    if group == "Ice Hockey":
        return rng.choice([5.5, 6.5])
    return rng.randint(40, 52) + 0.5


def _spread_size(group: str, rng: random.Random) -> float:
    if group == "Soccer":
        return rng.choice([0.5, 1.5])
    if group == "Basketball":
        return round(rng.uniform(1.5, 11.5) * 2) / 2
    if group == "Tennis":
        return rng.choice([1.5, 2.5, 3.5])
    if group == "American Football":
        return round(rng.uniform(1, 10) * 2) / 2
    return 1.5


def generate_demo_events(sport_key: str) -> list[dict]:
    meta = next(s for s in DEMO_SPORTS if s["key"] == sport_key)
    group = meta["group"]
    is_soccer = group == "Soccer"
    teams = DEMO_TEAMS[sport_key]
    base = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    rng = random.Random(f"{sport_key}-{base.date()}")
    step, shift = DEMO_STEP[group]
    n_events = 6 if group == "Tennis" else 8

    events = []
    for i in range(n_events):
        home, away = rng.sample(teams, 2)
        hours = rng.randint(1, 20) if rng.random() < 0.45 else rng.randint(1, 160)
        kickoff = base + timedelta(hours=hours, minutes=rng.choice([0, 15, 30, 45]))

        if is_soccer:
            p_home = rng.uniform(0.25, 0.62)
            p_draw = rng.uniform(0.20, 0.30)
            p_away = max(0.08, 1 - p_home - p_draw)
        else:
            p_home = rng.uniform(0.30, 0.75)
            p_draw, p_away = 0.0, 1 - p_home

        main_total = _base_total(sport_key, group, rng)
        spread = _spread_size(group, rng)
        home_is_fav = p_home >= p_away
        home_pt = -spread if home_is_fav else spread
        p_cover = rng.uniform(0.47, 0.53)

        bookmakers = []
        for bkey, btitle, margin in DEMO_BOOKS:
            h2h = [{"name": home, "price": _book_odds(p_home, margin, rng)}]
            if is_soccer:
                h2h.append({"name": "Draw", "price": _book_odds(p_draw, margin, rng)})
            h2h.append({"name": away, "price": _book_odds(p_away, margin, rng)})

            totals = []
            for k in (-1, 0, 1):
                line = main_total + k * step
                p_over = min(0.92, max(0.08, 0.5 - k * shift))
                totals.append({"name": "Over", "price": _book_odds(p_over, margin, rng), "point": line})
                totals.append({"name": "Under", "price": _book_odds(1 - p_over, margin, rng), "point": line})

            spreads = [
                {"name": home, "price": _book_odds(p_cover, margin, rng), "point": home_pt},
                {"name": away, "price": _book_odds(1 - p_cover, margin, rng), "point": -home_pt},
            ]
            bookmakers.append({
                "key": bkey,
                "title": btitle,
                "markets": [
                    {"key": "h2h", "outcomes": h2h},
                    {"key": "totals", "outcomes": totals},
                    {"key": "spreads", "outcomes": spreads},
                ],
            })

        events.append({
            "id": f"demo-{sport_key}-{i}",
            "sport_key": sport_key,
            "commence_time": kickoff.isoformat().replace("+00:00", "Z"),
            "home_team": home,
            "away_team": away,
            "bookmakers": bookmakers,
        })
    return sorted(events, key=lambda e: e["commence_time"])


def _h1_lines(sport_key: str, group: str):
    if group == "Soccer":
        return [(0.5, 0.70), (1.5, 0.36)]
    if group == "Basketball":
        return [((78.5 if "euroleague" in sport_key else 110.5), 0.5)]
    if group == "American Football":
        return [(21.5, 0.5)]
    return []


def _team_lines(sport_key: str, group: str):
    if group == "Soccer":
        return [(0.5, 0.72), (1.5, 0.38)]
    if group == "Basketball":
        return [((82.5 if "euroleague" in sport_key else 112.5), 0.5)]
    if group == "Baseball":
        return [(4.5, 0.5)]
    if group == "Ice Hockey":
        return [(2.5, 0.5)]
    if group == "American Football":
        return [(23.5, 0.5)]
    return []


def demo_extra_bookmakers(ev: dict, group: str, markets: list[str]) -> list[dict]:
    rng = random.Random(f"{ev['id']}-extra")
    sk, home, away = ev["sport_key"], ev["home_team"], ev["away_team"]
    p_yes = rng.uniform(0.42, 0.62)
    jitter = {home: rng.uniform(-0.05, 0.05), away: rng.uniform(-0.05, 0.05)}

    out = []
    for bkey, btitle, margin in DEMO_BOOKS:
        mks = []
        if "btts" in markets and group in EXTRA_SUPPORT["btts"]:
            mks.append({"key": "btts", "outcomes": [
                {"name": "Yes", "price": _book_odds(p_yes, margin, rng)},
                {"name": "No", "price": _book_odds(1 - p_yes, margin, rng)},
            ]})
        if "totals_h1" in markets and group in EXTRA_SUPPORT["totals_h1"]:
            outs = []
            for line, p in _h1_lines(sk, group):
                outs.append({"name": "Over", "price": _book_odds(p, margin, rng), "point": line})
                outs.append({"name": "Under", "price": _book_odds(1 - p, margin, rng), "point": line})
            if outs:
                mks.append({"key": "totals_h1", "outcomes": outs})
        if "team_totals" in markets and group in EXTRA_SUPPORT["team_totals"]:
            outs = []
            for team in (home, away):
                for line, p in _team_lines(sk, group):
                    p_over = min(0.9, max(0.1, p + jitter[team]))
                    outs.append({"name": "Over", "description": team,
                                 "price": _book_odds(p_over, margin, rng), "point": line})
                    outs.append({"name": "Under", "description": team,
                                 "price": _book_odds(1 - p_over, margin, rng), "point": line})
            if outs:
                mks.append({"key": "team_totals", "outcomes": outs})
        if mks:
            out.append({"key": bkey, "title": btitle, "markets": mks})
    return out


# ──────────────────────────────────────────────────────────────────────────────
# MOTOR DE PROBABILIDAD REAL
# ──────────────────────────────────────────────────────────────────────────────
def devig(odds: list[float], method: str) -> list[float]:
    """Quita el margen de la casa a un conjunto de cuotas que cubre todos los resultados."""
    q = [1.0 / o for o in odds]
    s = sum(q)
    if s <= 0:
        return [float("nan")] * len(q)
    if method == "Proporcional" or s <= 1.0:
        return [x / s for x in q]
    if method == "Potencia":
        lo, hi = 1.0, 20.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if sum(x ** mid for x in q) > 1:
                lo = mid
            else:
                hi = mid
        p = [x ** ((lo + hi) / 2) for x in q]
    else:  # Shin: corrige el sesgo favorito-longshot (cuotas altas sobrevaloradas)
        def shin(z: float) -> list[float]:
            return [(math.sqrt(z * z + 4 * (1 - z) * x * x / s) - z) / (2 * (1 - z)) for x in q]

        lo, hi = 0.0, 0.999
        for _ in range(60):
            mid = (lo + hi) / 2
            if sum(shin(mid)) > 1:
                lo = mid
            else:
                hi = mid
        p = shin((lo + hi) / 2)
    t = sum(p)
    return [x / t for x in p]


def reliability(n_books: int, std: float, has_sharp: bool) -> str:
    """Fiabilidad según cuántas casas opinan y cuánto discrepan (en puntos porcentuales)."""
    if n_books == 0:
        return "Baja"
    std = 0.0 if pd.isna(std) else float(std)
    if (n_books >= 4 and std <= 2.0) or (has_sharp and n_books >= 3 and std <= 2.5):
        return "Alta"
    if (n_books >= 2 and std <= 4.0) or (n_books == 1 and has_sharp):
        return "Media"
    return "Baja"


def apply_reliability(d: pd.DataFrame, min_label: str) -> pd.DataFrame:
    need = {"Cualquiera": 1, "Media o alta": 2, "Solo alta": 3}[min_label]
    if d.empty:
        return d
    return d[d["Fiabilidad"].map(RELIAB_RANK) >= need]


# ──────────────────────────────────────────────────────────────────────────────
# PROCESADO DE CUOTAS
# ──────────────────────────────────────────────────────────────────────────────
def _selection_name(mkey: str, o: dict, home: str, is_soccer: bool) -> str:
    name, point = o["name"], o.get("point")
    if mkey == "h2h":
        if name.lower() == "draw":
            return "Empate (X)"
        if name == home:
            return f"{name} (1 · Local)" if is_soccer else f"{name} (Local)"
        return f"{name} (2 · Visitante)" if is_soccer else f"{name} (Visitante)"
    if mkey == "btts":
        return "Ambos marcan: Sí" if name.lower() == "yes" else "Ambos marcan: No"
    side = "Más de" if name.lower() == "over" else "Menos de"
    if mkey == "totals":
        return f"{side} {point:g}"
    if mkey == "totals_h1":
        return f"{side} {point:g} (1.ª mitad)"
    if mkey == "team_totals":
        return f"{o.get('description') or 'Equipo'}: {side} {point:g}"
    return f"{name} {point:+g}"


def _order(mkey: str, o: dict, home: str) -> int:
    name = o["name"]
    if mkey == "btts":
        return 0 if name.lower() == "yes" else 1
    if mkey in ("totals", "totals_h1"):
        return 0 if name.lower() == "over" else 1
    if mkey == "team_totals":
        return (0 if o.get("description") == home else 2) + (0 if name.lower() == "over" else 1)
    if name == home:
        return 0
    return 1 if name.lower() == "draw" else 2


def _gkey(mkey: str, o: dict) -> str:
    """Identifica el conjunto de resultados que suma 100 % dentro de una casa."""
    p = o.get("point")
    if mkey in ("h2h", "btts"):
        return mkey
    if mkey == "spreads":
        return f"spreads|{abs(p):g}"
    if mkey == "team_totals":
        return f"team_totals|{o.get('description')}|{p:g}"
    return f"{mkey}|{p:g}"


def market_name(group: str, mkey: str) -> str:
    unit = {
        "Soccer": "goles", "Basketball": "puntos", "Baseball": "carreras",
        "Tennis": "juegos", "Ice Hockey": "goles", "American Football": "puntos",
    }.get(group, "puntos/goles")
    if mkey == "h2h":
        return "Resultado final (1X2)" if group == "Soccer" else "Ganador del partido (Moneyline)"
    if mkey == "totals":
        return f"Total de {unit} (Over/Under)"
    if mkey == "totals_h1":
        return f"Total de {unit} 1.ª mitad (Over/Under)"
    if mkey == "btts":
        return "Ambos equipos marcan (BTTS)"
    if mkey == "team_totals":
        return f"Total de {unit} por equipo (Over/Under)"
    return "Hándicap asiático" if group == "Soccer" else "Hándicap / Spread"


def build_selections(
    events: list[dict], tz: ZoneInfo, bookmaker: str, league: str, group: str,
    comp_label: str, method: str, weight_sharp: bool,
) -> pd.DataFrame:
    """Una fila por selección: mejor cuota + probabilidad real (consenso de casas sin margen)."""
    is_soccer = group == "Soccer"
    needs_point = {"totals", "totals_h1", "team_totals", "spreads"}
    rows = []
    for ev in events:
        kickoff = parse_ts(ev["commence_time"]).astimezone(tz)
        home, away = ev["home_team"], ev["away_team"]
        for bk in ev.get("bookmakers", []):
            for mk in bk.get("markets", []):
                mkey = mk["key"]
                if mkey not in MARKET_LABELS:
                    continue
                for o in mk.get("outcomes", []):
                    price = o.get("price")
                    if not price or price <= 1:
                        continue
                    if mkey in needs_point and o.get("point") is None:
                        continue
                    rows.append({
                        "event_id": ev["id"],
                        "Grupo": group,
                        "Deporte": category_of(group),
                        "Liga": league,
                        "Tipo": comp_label,
                        "Partido": f"{home} vs {away}",
                        "Local": home,
                        "Inicio": kickoff,
                        "Fecha y hora": fmt_dt_full(kickoff),
                        "mkey": mkey,
                        "Mercado": market_name(group, mkey),
                        "Selección": _selection_name(mkey, o, home, is_soccer),
                        "Línea": o.get("point"),
                        "Equipo": o.get("description") if mkey == "team_totals" else None,
                        "Cuota": float(price),
                        "bk": bk["key"],
                        "Casa": bk["title"],
                        "gkey": _gkey(mkey, o),
                        "orden": _order(mkey, o, home),
                    })
    raw = pd.DataFrame(rows)
    if raw.empty:
        return raw
    raw["Línea"] = pd.to_numeric(raw["Línea"], errors="coerce")

    # 1) Probabilidad justa de cada casa: quita el margen dentro de cada mercado completo
    fair = [float("nan")] * len(raw)
    odds_arr = raw["Cuota"].to_numpy()
    mkey_arr = raw["mkey"].to_numpy()
    for pos in raw.groupby(["event_id", "bk", "gkey"]).indices.values():
        mkey = mkey_arr[pos[0]]
        allowed = (3,) if (mkey == "h2h" and is_soccer) else ((2, 3) if mkey == "h2h" else (2,))
        if len(pos) not in allowed:
            continue
        for p_i, prob in zip(pos, devig([odds_arr[i] for i in pos], method)):
            fair[p_i] = prob * 100
    raw["fair"] = fair
    raw["w"] = raw["bk"].map(lambda k: SHARP.get(k, 1.0) if weight_sharp else 1.0)

    # 2) Consenso entre casas (media ponderada) + discrepancia
    keys = ["event_id", "mkey", "Selección"]
    valid = raw.dropna(subset=["fair"]).copy()
    valid["wf"] = valid["fair"] * valid["w"]
    g = valid.groupby(keys)
    cons = pd.DataFrame({
        "p_real": g["wf"].sum() / g["w"].sum(),
        "Casas": g["bk"].nunique(),
        "std": g["fair"].std(ddof=0),
    })
    sharp_cnt = valid[valid["bk"].isin(SHARP)].groupby(keys).size()
    cons["has_sharp"] = sharp_cnt.reindex(cons.index).fillna(0) > 0
    cons = cons.reset_index()

    # 3) Mejor cuota disponible (o la de la casa elegida)
    price = raw if bookmaker == BEST else raw[raw["Casa"] == bookmaker]
    price = price.sort_values("Cuota", ascending=False).drop_duplicates(keys)
    df = price.merge(cons, on=keys, how="left").reset_index(drop=True)

    df["Casas"] = df["Casas"].fillna(0).astype(int)
    df["has_sharp"] = df["has_sharp"].fillna(False).astype(bool)
    df["Prob implícita (%)"] = 100 / df["Cuota"]

    # 4) Coherencia: las probabilidades de cada mercado suman 100 %
    has = df["p_real"].notna()
    need = pd.Series(2, index=df.index)
    if is_soccer:
        need[df["mkey"] == "h2h"] = 3
    sub = df[has]
    if not sub.empty:
        grp = sub.groupby(["event_id", "gkey"])["p_real"]
        tot, cnt = grp.transform("sum"), grp.transform("count")
        ok = cnt >= need[sub.index]
        df.loc[sub.index[ok], "p_real"] = (sub["p_real"] / tot * 100)[ok]

    df[PROB] = df["p_real"].fillna(df["Prob implícita (%)"])
    df["Fiabilidad"] = [
        reliability(n, s, h) for n, s, h in zip(df["Casas"], df["std"], df["has_sharp"])
    ]
    df["Valor (%)"] = (df[PROB] / 100 * df["Cuota"] - 1) * 100
    return df.drop(columns=["bk", "gkey", "fair", "w", "p_real", "std", "has_sharp"])


def best_pick_per_event(df: pd.DataFrame, min_odds: float) -> pd.DataFrame:
    """Selección con mayor probabilidad real de cada partido (entre todos los mercados cargados)."""
    if df.empty:
        return df
    cand = df[df["Cuota"] >= min_odds]
    if cand.empty:
        return cand
    idx = cand.groupby("event_id")[PROB].idxmax()
    return cand.loc[idx].sort_values("Inicio")


def balanced_line(sub: pd.DataFrame) -> pd.DataFrame:
    if sub.empty:
        return sub
    tmp = sub.assign(_k=sub["Línea"].abs())
    spreads = tmp.groupby("_k")["Cuota"].agg(lambda s: s.max() - s.min() if len(s) > 1 else 99)
    return tmp[tmp["_k"] == spreads.idxmin()].drop(columns="_k").sort_values("orden")


def team_block(sub: pd.DataFrame) -> pd.DataFrame:
    if sub.empty:
        return sub
    parts = [balanced_line(sub[sub["Equipo"] == t]) for t in sub["Equipo"].dropna().unique()]
    return pd.concat(parts).sort_values("orden") if parts else sub


def chips_html(rows: pd.DataFrame) -> str:
    if rows.empty:
        return '<div class="empty">Sin cuotas</div>'
    items = "".join(
        f'<div class="chip"><span class="chip-l">{htmllib.escape(r["Selección"])}</span>'
        f'<span class="chip-o">{r["Cuota"]:.2f}</span>'
        f'<span class="chip-p">{r[PROB]:.0f}%</span></div>'
        for _, r in rows.iterrows()
    )
    return f'<div class="chips">{items}</div>'


def render_event_card(ev_df: pd.DataFrame):
    first = ev_df.iloc[0]
    with st.container(border=True):
        st.markdown(
            f"**{first['Partido']}**  \n🕒 {fmt_dt(first['Inicio'])} · _{first['Deporte']} · {first['Liga']}_"
        )
        main = [
            ("Ganador", ev_df[ev_df.mkey == "h2h"].sort_values("orden")),
            ("Over / Under", balanced_line(ev_df[ev_df.mkey == "totals"])),
            ("Hándicap", balanced_line(ev_df[ev_df.mkey == "spreads"])),
        ]
        if any(not sub.empty for _, sub in main):
            for col, (title, sub) in zip(st.columns(3), main):
                with col:
                    st.markdown(f'<div class="mk-title">{title}</div>{chips_html(sub)}',
                                unsafe_allow_html=True)

        extra = [
            ("Ambos marcan", ev_df[ev_df.mkey == "btts"].sort_values("orden")),
            ("Over / Under 1.ª mitad", balanced_line(ev_df[ev_df.mkey == "totals_h1"])),
            ("Totales por equipo", team_block(ev_df[ev_df.mkey == "team_totals"])),
        ]
        extra = [(title, sub) for title, sub in extra if not sub.empty]
        if extra:
            for col, (title, sub) in zip(st.columns(len(extra)), extra):
                with col:
                    st.markdown(f'<div class="mk-title">{title}</div>{chips_html(sub)}',
                                unsafe_allow_html=True)


ALT_NAMES = {
    "h2h": '"1X2", "Match Winner", "Moneyline" o "Ganador del partido"',
    "totals": '"Total", "Más/Menos" u "Over/Under"',
    "spreads": '"Hándicap", "Spread" o "Línea"',
    "totals_h1": '"1.ª mitad – Total de goles/puntos" u "Over/Under 1st Half"',
    "btts": '"Ambos equipos marcan", "Both Teams To Score" o "BTTS"',
    "team_totals": '"Total del equipo", "Team Totals" o "Goles/puntos del equipo"',
}


def steps_md(row: pd.Series) -> str:
    return (
        f"1. Abre tu casa de apuestas y ve a **{row['Liga']}**.\n"
        f"2. Busca el partido **{row['Partido']}** ({row['Fecha y hora']}).\n"
        f"3. Abre el mercado **{row['Mercado']}** (también puede llamarse {ALT_NAMES[row['mkey']]}).\n"
        f"4. Elige **{row['Selección']}** — cuota de referencia **{row['Cuota']:.2f}** "
        f"(la mejor encontrada: {row['Casa']}).\n"
        f"5. Pon tu importe y comprueba el retorno antes de confirmar."
    )


# ──────────────────────────────────────────────────────────────────────────────
# BARRA LATERAL
# ──────────────────────────────────────────────────────────────────────────────
st.sidebar.title("⚙️ Configuración")

use_demo = st.sidebar.toggle("🧪 Datos de demostración", value=True,
                             help="Actívalo para probar la app sin API Key.")
api_key = st.sidebar.text_input(
    "API Key de The Odds API",
    value=get_secret_key(),
    type="password",
    disabled=use_demo,
    help="Consíguela gratis en the-odds-api.com. También puedes guardarla como "
         "secreto ODDS_API_KEY en Streamlit Cloud.",
).strip()
region = st.sidebar.selectbox("Región de casas de apuestas", ["eu", "uk", "us", "au"], index=0,
                              disabled=use_demo)

if not use_demo and not api_key:
    st.sidebar.warning("Introduce tu API Key o activa los datos de demostración.")
    st.markdown(
        '<div class="hero"><h1>📊 Panel de Cuotas y Partidos</h1>'
        "<p>Introduce tu API Key en la barra lateral o activa el modo demostración.</p></div>",
        unsafe_allow_html=True,
    )
    st.stop()

# Lista de competiciones (gratis)
try:
    if use_demo:
        sports = DEMO_SPORTS
    else:
        sports = [s for s in fetch_sports(api_key) if s.get("active") and not s.get("has_outrights")]
except OddsAPIError as exc:
    st.error(f"❌ {exc}")
    st.stop()

by_category: dict[str, list[dict]] = {}
for s in sports:
    by_category.setdefault(category_of(s["group"]), []).append(s)
categories = [c for c in CATEGORY_ORDER if c in by_category]
if not categories:
    st.error("No se han encontrado competiciones activas.")
    st.stop()

mode = st.sidebar.selectbox("Modo", MODES, index=0)
is_auto, is_agenda_manual, is_single = mode == MODE_AUTO, mode == MODE_AGENDA, mode == MODE_SINGLE
agenda_like = not is_single
category, agenda_day, horizon, metas_manual = None, None, 7, []

if is_auto:
    st.sidebar.caption(
        "🤖 Detecta solo las competiciones con partidos y elige la próxima jornada de cada una. "
        "Ajusta qué vigila en la pestaña **Opciones**."
    )
elif is_agenda_manual:
    agenda_titles = {
        s["key"]: f"{category_of(s['group'])} · {s['title']}"
        for s in sorted(sports, key=lambda s: (CATEGORY_ORDER.index(category_of(s["group"])), *sport_sort_key(s)))
    }
    default_keys = list(agenda_titles) if use_demo else [k for k in PREFERRED_AGENDA if k in agenda_titles][:4]
    selected_keys = st.sidebar.multiselect(
        "Competiciones de la agenda", list(agenda_titles), default=default_keys,
        format_func=lambda k: agenda_titles.get(k, k), max_selections=15,
    )
    agenda_day = st.sidebar.selectbox("Día de la agenda", ["Hoy", "Mañana", "Próximas 24 horas"])
    metas_manual = [s for s in sports if s["key"] in selected_keys]
    if not use_demo:
        st.sidebar.warning(
            f"⚠️ La agenda consulta cada competición seleccionada: hasta 3 créditos por competición "
            f"(≈ {len(metas_manual) * 3} ahora)."
        )
else:
    category = st.sidebar.selectbox("Deporte", categories)
    leagues = sorted(by_category[category], key=sport_sort_key)
    league_titles = {s["key"]: s["title"] for s in leagues}
    sport_key = st.sidebar.selectbox("Competición", list(league_titles),
                                     format_func=lambda k: league_titles.get(k, k))
    metas_manual = [next(s for s in leagues if s["key"] == sport_key)]
    horizon = st.sidebar.slider("Partidos de los próximos … días", 1, 14, 7)

if not use_demo and not is_single and COPA_KEY not in {s["key"] for s in sports}:
    st.sidebar.caption(
        "ℹ️ La Copa del Rey no figura ahora mismo entre las competiciones activas de The Odds API "
        "(aparece cuando hay partidos próximos con cuotas)."
    )
if not use_demo and is_single and category == "⚽ Fútbol" and COPA_KEY not in {s["key"] for s in sports}:
    st.sidebar.caption(
        "ℹ️ La Copa del Rey no figura ahora mismo entre las competiciones activas de The Odds API "
        "(aparece cuando hay partidos próximos con cuotas)."
    )

tz_name = st.sidebar.selectbox("Zona horaria", TIMEZONES, index=0)
tz = ZoneInfo(tz_name)

# ──────────────────────────────────────────────────────────────────────────────
# ESQUELETO DE LA PÁGINA (se rellena después de cargar los datos)
# ──────────────────────────────────────────────────────────────────────────────
hero_slot = st.empty()
banner = st.container()
first_tab = {MODE_AUTO: "🤖 Automático", MODE_AGENDA: "🗓️ Agenda del día", MODE_SINGLE: "📅 Partidos y cuotas"}[mode]
tab_main, tab_analysis, tab_sim, tab_opts, tab_guide = st.tabs(
    [first_tab, "🎯 Análisis conservador", "💶 Simulador", "⚙️ Opciones", "📚 Guía de mercados"]
)


def set_hero(subtitle: str) -> None:
    hero_slot.markdown(
        f'<div class="hero"><h1>📊 Panel de Cuotas y Partidos</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


# ──────────────────────────────────────────────────────────────────────────────
# TAB OPCIONES (parte 1: ajustes que se necesitan antes de cargar datos)
# ──────────────────────────────────────────────────────────────────────────────
with tab_opts:
    st.subheader("⚙️ Opciones")
    st.caption("Todo viene ya configurado: no necesitas tocar nada para que funcione solo. "
               "Estos ajustes sirven para afinarlo.")
    oc1, oc2 = st.columns(2)
    with oc1:
        st.markdown("#### 🤖 Modo automático")
        types_sel = st.multiselect(
            "Competiciones que vigila", COMP_ORDER, default=COMP_ORDER,
            format_func=COMP_TYPES.get, key="opt_types",
        )
        auto_horizon = st.slider(
            "Ignorar competiciones sin partidos en los próximos … días", 2, 21, 10, key="opt_horizon",
        )
        max_comps = st.slider(
            "Máx. competiciones con cuotas por actualización", 1, 12, 6, key="opt_maxcomps",
            help="Cada competición con partidos cuesta 2 créditos (3 si incluyes hándicap). "
                 "Las que no tienen partidos no cuestan nada.",
        )
        auto_spreads = st.checkbox("Incluir hándicap (+1 crédito por competición)", value=False,
                                   key="opt_spreads")
    with oc2:
        st.markdown("#### 🎯 Probabilidad real")
        method = st.selectbox(
            "Método para quitar el margen de las casas", METHODS, index=0, key="opt_method",
            help="Shin y Potencia corrigen el sesgo de las casas hacia los favoritos/no favoritos; "
                 "Proporcional reparte el margen por igual.",
        )
        weight_sharp = st.checkbox(
            "Dar más peso a casas de referencia (Pinnacle, Betfair, Matchbook, Smarkets)",
            value=True, key="opt_sharp",
        )
        st.markdown("#### ✅ Apuestas sugeridas")
        sug_min = st.slider("Cuota mínima de la apuesta sugerida", 1.01, 2.00, 1.10, step=0.01, key="opt_min")
        min_reliab = st.selectbox(
            "Fiabilidad mínima", ["Cualquiera", "Media o alta", "Solo alta"], index=1, key="opt_reliab",
            help="La fiabilidad depende de cuántas casas opinan y de cuánto discrepan entre sí.",
        )
method_name = method.split(" ")[0]

# ──────────────────────────────────────────────────────────────────────────────
# CARGA DE PARTIDOS
# ──────────────────────────────────────────────────────────────────────────────
now_utc = datetime.now(timezone.utc)
events_by_sport: dict[str, list[dict]] = {}
metas: list[dict] = []
skipped: list[tuple[str, str]] = []
radar: list[dict] = []
remaining = None
credits_est = 0

if is_agenda_manual and not metas_manual:
    set_hero("Elige al menos una competición para construir la agenda.")
    banner.info("Selecciona competiciones en la barra lateral.")
    st.stop()

with banner:
    with st.spinner("Buscando partidos y cuotas…"):
        if is_auto:
            markets_csv = "h2h,totals,spreads" if auto_spreads else "h2h,totals"
            n_markets = len(markets_csv.split(","))
            targets = sorted(
                (s for s in sports if comp_type(s) in types_sel),
                key=lambda s: (COMP_ORDER.index(comp_type(s)), *sport_sort_key(s)),
            )
            found_types = {comp_type(s) for s in targets}
            calendar = []
            for meta in targets:
                ctype = comp_type(meta)
                try:
                    cal = generate_demo_events(meta["key"]) if use_demo else fetch_events_list(api_key, meta["key"])
                except OddsAPIError as exc:
                    if exc.fatal:
                        st.error(f"❌ {exc}")
                        st.stop()
                    radar.append({"Competición": meta["title"], "Tipo": COMP_TYPES[ctype],
                                  "Estado": f"⚠️ {exc}", "Próximo partido": "—", "Partidos": 0})
                    continue
                day = next_matchday(cal, SPAN_HOURS[ctype], now_utc, auto_horizon)
                if not day:
                    radar.append({"Competición": meta["title"], "Tipo": COMP_TYPES[ctype],
                                  "Estado": f"⏸️ Sin partidos en los próximos {auto_horizon} días",
                                  "Próximo partido": "—", "Partidos": 0})
                    continue
                calendar.append((meta, ctype, day))
            calendar.sort(key=lambda t: t[2][0]["commence_time"])

            for i, (meta, ctype, day) in enumerate(calendar):
                first_local = parse_ts(day[0]["commence_time"]).astimezone(tz)
                row = {"Competición": meta["title"], "Tipo": COMP_TYPES[ctype],
                       "Próximo partido": fmt_dt_full(first_local), "Partidos": len(day)}
                if i >= max_comps:
                    row["Estado"] = "⏭️ Omitida por el límite de competiciones (ver Opciones)"
                    radar.append(row)
                    continue
                if use_demo:
                    evs, rem = day, None
                else:
                    try:
                        odds_evs, rem = fetch_odds(api_key, meta["key"], region, markets_csv)
                    except OddsAPIError as exc:
                        if exc.fatal:
                            st.error(f"❌ {exc}")
                            st.stop()
                        row["Estado"] = f"⚠️ {exc}"
                        radar.append(row)
                        continue
                    ids = {e["id"] for e in day}
                    evs = [e for e in odds_evs if e["id"] in ids]
                    credits_est += n_markets
                if not evs:
                    row["Estado"] = "⚠️ Aún sin cuotas publicadas"
                    radar.append(row)
                    continue
                if rem is not None:
                    remaining = rem
                row["Estado"] = f"✅ Próxima jornada · {len(evs)} partidos con cuotas"
                radar.append(row)
                events_by_sport[meta["key"]] = evs
                metas.append(meta)
            for t in types_sel:
                if t not in found_types:
                    radar.append({"Competición": "—", "Tipo": COMP_TYPES[t],
                                  "Estado": "🚫 Sin competición activa en The Odds API ahora mismo",
                                  "Próximo partido": "—", "Partidos": 0})
        else:
            metas = metas_manual
            for meta in metas:
                try:
                    if use_demo:
                        evs, rem = generate_demo_events(meta["key"]), None
                    else:
                        evs, rem = fetch_odds(api_key, meta["key"], region)
                except OddsAPIError as exc:
                    if exc.fatal or is_single:
                        st.error(f"❌ {exc}")
                        st.stop()
                    skipped.append((meta["title"], str(exc)))
                    continue
                if rem is not None:
                    remaining = rem
                events_by_sport[meta["key"]] = evs

            if is_agenda_manual:
                w_start, w_end = agenda_window(agenda_day, tz)
            else:
                w_start = datetime.now(timezone.utc)
                w_end = w_start + timedelta(days=horizon)
            for k, evs in events_by_sport.items():
                events_by_sport[k] = [e for e in evs if w_start <= parse_ts(e["commence_time"]) <= w_end]

_type_order = {label: i for i, label in enumerate(COMP_TYPES.values())}
radar.sort(key=lambda r: (_type_order.get(r["Tipo"], 99), r["Competición"]))

bookmakers_available = sorted({
    b["title"] for evs in events_by_sport.values() for e in evs for b in e.get("bookmakers", [])
})
bookmaker = st.sidebar.selectbox(
    "Casa de apuestas", [BEST] + bookmakers_available,
    help="Cambia las cuotas mostradas. El % real siempre usa el consenso de todas las casas.",
)

# ──────────────────────────────────────────────────────────────────────────────
# TAB OPCIONES (parte 2: mercados extra, necesitan los partidos ya cargados)
# ──────────────────────────────────────────────────────────────────────────────
with tab_opts:
    st.markdown("#### ➕ Mercados extra (opcional)")
    extra_sel = st.multiselect(
        "Mercados extra", list(EXTRA_MARKETS), format_func=EXTRA_MARKETS.get, key="opt_extra",
        help="Se piden partido a partido y solo existen en algunas casas y deportes. "
             "Si no hay datos, simplemente no aparecen.",
    )
    extra_events_loaded = 0
    if extra_sel:
        max_extra_events = int(st.number_input("Máx. partidos con mercados extra", 1, 30, 5, key="opt_maxextra"))
        eligible = sorted(
            [(meta, ev) for meta in metas for ev in events_by_sport.get(meta["key"], [])],
            key=lambda t: t[1]["commence_time"],
        )
        plan = []
        for meta, ev in eligible:
            mk = [m for m in extra_sel if meta["group"] in EXTRA_SUPPORT[m]]
            if mk:
                plan.append((meta, ev, mk))
        plan = plan[:max_extra_events]
        max_credits = sum(len(mk) for _, _, mk in plan)

        do_fetch = bool(plan)
        if use_demo:
            st.caption("🧪 En modo demostración los mercados extra son ficticios y no gastan créditos.")
        else:
            st.warning(
                f"⚠️ Cada mercado extra se cobra por partido: 1 crédito por mercado devuelto y región. "
                f"Para {len(plan)} partidos, hasta **{max_credits} créditos** adicionales "
                f"(solo se cobran los mercados con datos)."
            )
            do_fetch = bool(plan) and st.checkbox("Confirmo el consumo de créditos", value=False, key="opt_confirm")

        if do_fetch:
            with st.spinner("Cargando mercados extra…"):
                stop_extra = False
                for meta, ev, mk in plan:
                    if use_demo:
                        merge_extra(ev, demo_extra_bookmakers(ev, meta["group"], mk))
                        continue
                    for m in mk:
                        try:
                            books, rem = fetch_event_market(api_key, meta["key"], ev["id"], region, m)
                        except OddsAPIError as exc:
                            st.error(f"❌ Mercados extra: {exc}")
                            stop_extra = True
                            break
                        if rem is not None:
                            remaining = rem
                        merge_extra(ev, books)
                    if stop_extra:
                        break
            extra_events_loaded = sum(
                1 for _, ev, _ in plan
                if any(m["key"] in EXTRA_MARKETS for b in ev.get("bookmakers", []) for m in b.get("markets", []))
            )
            st.caption(f"Mercados extra encontrados en **{extra_events_loaded}** de {len(plan)} partidos.")
        elif not plan:
            st.caption("Ningún partido de la selección admite esos mercados extra.")

    st.markdown("#### 💳 Créditos")
    if use_demo:
        st.caption("Modo demostración: no se gasta ningún crédito.")
    else:
        st.caption(
            "El calendario y la lista de competiciones son gratuitos. Las cuotas se guardan 15 minutos "
            "en memoria, así que recargar la página no vuelve a gastar. "
            + (f"Esta actualización ha costado ≈ **{credits_est}** créditos. " if is_auto else "")
            + (f"Te quedan **{remaining}**." if remaining is not None else "")
        )
    if st.button("🔄 Actualizar datos ahora", key="opt_refresh"):
        st.cache_data.clear()
        st.rerun()

if remaining is not None:
    st.sidebar.caption(f"Créditos restantes de la API: **{remaining}**")
if not use_demo:
    st.sidebar.caption("El calendario es gratis; solo las cuotas consumen créditos.")

# ──────────────────────────────────────────────────────────────────────────────
# DATAFRAME PRINCIPAL
# ──────────────────────────────────────────────────────────────────────────────
if use_demo:
    banner.info("🧪 **Modo demostración**: las cuotas son ficticias y solo sirven para probar la app.")
if skipped:
    with banner.expander(f"⚠️ {len(skipped)} competición(es) sin datos"):
        for title, msg in skipped:
            st.write(f"**{title}**: {msg}")

frames = []
for meta in metas:
    evs = events_by_sport.get(meta["key"], [])
    if not evs:
        continue
    ctype = comp_type(meta)
    frame = build_selections(
        evs, tz, bookmaker, meta["title"], meta["group"],
        COMP_TYPES.get(ctype, category_of(meta["group"])), method_name, weight_sharp,
    )
    if not frame.empty:
        frames.append(frame)
df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def render_radar():
    st.markdown("#### 📡 Radar de competiciones")
    if not radar:
        st.caption("Sin competiciones que vigilar: activa algún tipo en la pestaña Opciones.")
        return
    st.dataframe(
        pd.DataFrame(radar)[["Competición", "Tipo", "Estado", "Próximo partido", "Partidos"]],
        width="stretch", hide_index=True,
    )


if df.empty:
    if is_auto:
        set_hero(f"🤖 Automático · sin partidos con cuotas · horario {tz_name}")
        with tab_main:
            st.info("Ahora mismo no hay partidos con cuotas en las competiciones vigiladas. "
                    "La app volverá a detectarlos sola en cuanto se publiquen.")
            render_radar()
    elif is_agenda_manual:
        set_hero(f"🌍 Agenda manual · {agenda_day} · horario {tz_name}")
        banner.warning("No hay partidos con cuotas para ese día en las competiciones elegidas. "
                       "Prueba con «Mañana», «Próximas 24 horas» o añade más competiciones.")
    else:
        set_hero(f"{category} · {metas[0]['title']} · horario {tz_name}")
        banner.warning("No hay partidos con cuotas en este rango. Prueba con más días u otra competición.")
    st.stop()

n_matches, n_comps = df["event_id"].nunique(), df["Liga"].nunique()
if is_auto:
    set_hero(f"🤖 Automático · {n_matches} partidos en {n_comps} competiciones · horario {tz_name}")
elif is_agenda_manual:
    set_hero(f"🌍 Agenda manual · {agenda_day} · horario {tz_name}")
else:
    set_hero(f"{category} · {metas[0]['title']} · horario {tz_name}")

# ──────────────────────────────────────────────────────────────────────────────
# TAB 1 · AUTOMÁTICO / AGENDA / PARTIDOS
# ──────────────────────────────────────────────────────────────────────────────
with tab_main:
    if is_auto:
        with st.expander("📡 Radar de competiciones (qué ha detectado la app)", expanded=False):
            render_radar()

    if agenda_like:
        markets_view = st.multiselect(
            "Mercados analizados", list(MARKET_LABELS), default=list(MARKET_LABELS),
            format_func=MARKET_LABELS.get, key="mk_view",
        )
        view_df = df[df["mkey"].isin(markets_view)]
        picks = best_pick_per_event(apply_reliability(view_df, min_reliab), sug_min)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Partidos", n_matches)
        c2.metric("Con apuesta sugerida", len(picks))
        c3.metric("Competiciones", n_comps)
        c4.metric("Fiabilidad Alta", int((picks["Fiabilidad"] == "Alta").sum()) if not picks.empty else 0)

        if picks.empty:
            st.info("Ningún partido tiene una selección que cumpla la cuota mínima y la fiabilidad "
                    "mínima elegidas (pestaña Opciones).")
        else:
            ag = picks.copy()
            ag["Deporte / Liga"] = ag["Deporte"] + " · " + ag["Liga"]
            ag["Apuesta (mayor prob.)"] = ag["Selección"]
            ag["Fiabilidad"] = ag["Fiabilidad"].map(RELIAB_ICON)
            ag["Acción exacta"] = ag.apply(
                lambda r: f"Mercado «{r['Mercado']}» → elegir «{r['Selección']}»", axis=1
            )
            ag = ag.rename(columns={"Fecha y hora": "Día y hora"})
            st.dataframe(
                ag[["Día y hora", "Deporte / Liga", "Partido", "Apuesta (mayor prob.)",
                    "Cuota", PROB, "Fiabilidad", "Acción exacta"]],
                width="stretch",
                hide_index=True,
                column_config={
                    "Cuota": st.column_config.NumberColumn(format="%.2f"),
                    PROB: st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
                },
            )
            st.caption(
                "Ordenado por hora. Cada fila es la selección con mayor **probabilidad real** del partido "
                "(consenso de las casas, sin margen) que cumple tu cuota y fiabilidad mínimas. "
                "Probabilidad alta no significa que vaya a ganar: un 80 % falla 2 de cada 10 veces."
            )
            pos = st.selectbox(
                "🧭 Ver paso a paso de…", list(range(len(picks))),
                format_func=lambda i: f"{ag.iloc[i]['Día y hora']} · {ag.iloc[i]['Partido']}",
            )
            st.markdown(steps_md(picks.iloc[pos]))

        with st.expander("Ver todas las cuotas (tarjetas)"):
            ids = view_df.drop_duplicates("event_id").sort_values("Inicio")["event_id"].tolist()
            for ev_id in ids[:30]:
                render_event_card(view_df[view_df["event_id"] == ev_id])
            if len(ids) > 30:
                st.caption(f"Mostrando 30 de {len(ids)} partidos.")
    else:
        markets_view = st.multiselect(
            "Mercados a mostrar", list(MARKET_LABELS), default=list(MARKET_LABELS),
            format_func=MARKET_LABELS.get, key="mk_view",
        )
        view = st.radio("Vista", ["Tarjetas", "Tabla"], horizontal=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("Partidos", n_matches)
        c2.metric("Selecciones con cuota", len(df))
        c3.metric("Casas de apuestas", len(bookmakers_available) if bookmaker == BEST else 1)

        view_df = df[df["mkey"].isin(markets_view)]
        if view == "Tarjetas":
            for ev_id in view_df.drop_duplicates("event_id").sort_values("Inicio")["event_id"]:
                render_event_card(view_df[view_df["event_id"] == ev_id])
        else:
            table = view_df.sort_values(["Inicio", "Partido", "mkey", "orden"]).copy()
            table["Fecha"] = table["Inicio"].dt.strftime("%d/%m/%Y")
            table["Hora"] = table["Inicio"].dt.strftime("%H:%M")
            table["Fiabilidad"] = table["Fiabilidad"].map(RELIAB_ICON)
            st.dataframe(
                table[["Fecha", "Hora", "Partido", "Mercado", "Selección", "Cuota", PROB,
                       "Fiabilidad", "Casa"]],
                width="stretch",
                hide_index=True,
                column_config={
                    "Cuota": st.column_config.NumberColumn(format="%.2f"),
                    PROB: st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
                },
            )

# ──────────────────────────────────────────────────────────────────────────────
# TAB 2 · ANÁLISIS CONSERVADOR
# ──────────────────────────────────────────────────────────────────────────────
with tab_analysis:
    st.subheader("Selecciones con mayor probabilidad real")
    st.caption(
        "**Prob real** = consenso de todas las casas sin el margen. **Prob implícita** = 1 / cuota × 100 "
        "(incluye el margen de la casa). **Valor** = prob real × cuota − 1: si es negativo, la cuota "
        "paga menos de lo que el mercado considera justo. Una probabilidad alta no garantiza ganar."
    )
    f1, f2, f3 = st.columns(3)
    min_odds, max_odds = f1.slider("Rango de cuotas", 1.01, 3.00, (1.10, 1.60), step=0.01)
    markets_an = f2.multiselect(
        "Mercados", list(MARKET_LABELS), default=list(MARKET_LABELS),
        format_func=MARKET_LABELS.get, key="mk_an",
    )
    top_n = f3.number_input("Nº de selecciones", 3, 50, 10)
    one_per_event = st.checkbox("Máximo una selección por partido", value=True)

    pool = (
        apply_reliability(df[df["mkey"].isin(markets_an) & df["Cuota"].between(min_odds, max_odds)], min_reliab)
        .sort_values([PROB, "Inicio"], ascending=[False, True])
        .reset_index(drop=True)
    )
    ranking = pool.drop_duplicates("event_id") if one_per_event else pool
    ranking = ranking.head(int(top_n)).copy()

    if ranking.empty:
        st.warning("Ninguna selección cumple los filtros (ni la fiabilidad mínima de Opciones). "
                   "Amplía el rango de cuotas.")
    else:
        show = ranking.copy()
        show.insert(0, "#", range(1, len(show) + 1))
        show["Deporte / Liga"] = show["Deporte"] + " · " + show["Liga"]
        show["Fiabilidad"] = show["Fiabilidad"].map(RELIAB_ICON)
        cols = ["#", "Fecha y hora"] + (["Deporte / Liga"] if agenda_like else []) + [
            "Partido", "Mercado", "Selección", "Cuota", PROB, "Prob implícita (%)",
            "Valor (%)", "Fiabilidad", "Casas", "Casa"]
        st.dataframe(
            show[cols],
            width="stretch",
            hide_index=True,
            column_config={
                "Cuota": st.column_config.NumberColumn(format="%.2f"),
                PROB: st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
                "Prob implícita (%)": st.column_config.NumberColumn(format="%.1f%%"),
                "Valor (%)": st.column_config.NumberColumn(format="%+.1f%%"),
                "Casas": st.column_config.NumberColumn(help="Casas que opinan sobre esta selección"),
            },
        )

        chart = pd.Series(
            ranking[PROB].values,
            index=[f"{i + 1}. {s}" for i, s in enumerate(ranking["Selección"])],
        )
        st.bar_chart(chart, horizontal=True)

        st.subheader("🧭 Paso a paso: dónde buscar cada selección")
        for i, (_, row) in enumerate(ranking.head(10).iterrows(), start=1):
            with st.expander(
                f"{i}. {row['Partido']} → {row['Selección']} @ {row['Cuota']:.2f} "
                f"({row[PROB]:.1f}%) · {row['Fecha y hora']}"
            ):
                st.markdown(steps_md(row))

# ──────────────────────────────────────────────────────────────────────────────
# TAB 3 · SIMULADOR
# ──────────────────────────────────────────────────────────────────────────────
with tab_sim:
    st.subheader("Simulador de apuesta baja")
    stake = st.number_input("Importe a apostar (€)", min_value=0.10, value=1.00, step=0.50, format="%.2f")

    if ranking.empty:
        st.info("Ajusta los filtros de la pestaña de análisis para tener selecciones que simular.")
    else:
        st.markdown("**Apuestas simples** (las del ranking)")
        sim = ranking.copy()
        sim["Deporte / Liga"] = sim["Deporte"] + " · " + sim["Liga"]
        sim["Retorno total"] = (stake * sim["Cuota"]).round(2)
        sim["Beneficio neto"] = (sim["Retorno total"] - stake).round(2)
        sim_cols = ["Fecha y hora"] + (["Deporte / Liga"] if agenda_like else []) + [
            "Partido", "Selección", "Cuota", PROB, "Retorno total", "Beneficio neto"]
        st.dataframe(
            sim[sim_cols], width="stretch", hide_index=True,
            column_config={
                "Cuota": st.column_config.NumberColumn(format="%.2f"),
                PROB: st.column_config.NumberColumn(format="%.1f%%"),
                "Retorno total": st.column_config.NumberColumn(format="%.2f €"),
                "Beneficio neto": st.column_config.NumberColumn(format="%.2f €"),
            },
        )

        st.markdown("**Apuesta combinada**")
        combo_pool = pool.copy()
        combo_pool["Etiqueta"] = combo_pool.apply(
            lambda r: f"{r['Fecha y hora']} · {r['Partido']} — {r['Selección']} "
                      f"@ {r['Cuota']:.2f} [{MARKET_SHORT[r['mkey']]}]",
            axis=1,
        )
        combo_pool = combo_pool.drop_duplicates("Etiqueta").set_index("Etiqueta")
        default_labels = list(
            combo_pool.reset_index().drop_duplicates("event_id")["Etiqueta"].head(3)
        )
        chosen = st.multiselect("Elige las selecciones de tu combinada", list(combo_pool.index),
                                default=default_labels)

        if len(chosen) >= 2:
            picks_c = combo_pool.loc[chosen]
            if picks_c["event_id"].duplicated().any():
                st.warning("⚠️ Has elegido varias selecciones del mismo partido: las casas suelen "
                           "no permitirlo en una combinada.")
            st.dataframe(
                picks_c[["Fecha y hora", "Partido", "Selección", "Cuota", PROB]].reset_index(drop=True),
                width="stretch", hide_index=True,
                column_config={
                    "Cuota": st.column_config.NumberColumn(format="%.2f"),
                    PROB: st.column_config.NumberColumn(format="%.1f%%"),
                },
            )
            combo_odds = float(picks_c["Cuota"].prod())
            combo_prob = float((picks_c[PROB] / 100).prod() * 100)
            ret = stake * combo_odds
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Cuota combinada", f"{combo_odds:.2f}")
            m2.metric("Prob. real combinada", f"{combo_prob:.1f}%")
            m3.metric("Retorno total", eur(ret))
            m4.metric("Beneficio neto", eur(ret - stake))
            st.caption(f"Si fallas una sola selección pierdes los {eur(stake)} apostados. "
                       "La probabilidad combinada asume eventos independientes.")
        elif len(chosen) == 1:
            st.info("Elige al menos 2 selecciones para calcular una combinada.")

# ──────────────────────────────────────────────────────────────────────────────
# TAB 5 · GUÍA DE MERCADOS
# ──────────────────────────────────────────────────────────────────────────────
with tab_guide:
    st.subheader("Guía rápida")
    st.markdown("""
### 🤖 Cómo funciona el modo automático
1. Pide a The Odds API la lista de competiciones activas (**gratis**) y se queda con las que vigilas en *Opciones*:
   Primera, Segunda, Copa del Rey, Champions, fútbol femenino y selecciones. Las reconoce por su clave y título,
   así que se adapta si la API añade o retira torneos.
2. Consulta el **calendario** de cada una (**también gratis**) y detecta la **próxima jornada**: desde el primer partido
   futuro hasta unas 60-96 horas después, según el tipo de competición.
3. Solo pide **cuotas** (esto sí gasta créditos) en las competiciones que tienen jornada próxima.
   Si una competición no tiene partidos o la API no la lista, el *Radar* te lo cuenta.

### 🎯 Probabilidad real, implícita y fiabilidad
- **Probabilidad implícita** = 1 / cuota × 100. Incluye el margen de la casa, así que todo parece algo más probable de lo que es.
- **Probabilidad real (en esta app)** = estimación por consenso: para cada casa se quita el margen mercado a mercado
  (método **Shin** por defecto, que corrige que las casas inflan las cuotas de los no favoritos), se hace la media de
  todas las casas —las de referencia como Pinnacle o Betfair pesan más— y se reajusta para que cada mercado sume 100 %.
- **Fiabilidad:** 🟢 Alta = varias casas coinciden; 🟡 Media = pocas casas o algo de discrepancia; 🔴 Baja = una sola casa
  o mucha discrepancia (en ese caso la prob. real se aproxima con la implícita).
- **Valor (%)** = prob real × cuota − 1. Con valor negativo la cuota paga menos de lo justo.
- ⚠️ **No existe un porcentaje "verdadero" que se pueda conocer**: esta cifra es la mejor estimación pública del mercado,
  y el mercado también se equivoca. Un 75 % significa que falla 1 de cada 4 veces. Las lesiones o alineaciones que se
  conocen tarde pueden mover las cuotas después de cargarlas.

### 🏆 Ganador (1X2 / Moneyline)
- **1X2 (fútbol):** apuestas a **1** = gana el local, **X** = empate, **2** = gana el visitante (90 min + descuento).
- **Moneyline (NBA, MLB, tenis…):** apuestas a quién gana el partido. Normalmente no hay empate.
- **Copa del Rey y selecciones:** el 1X2 suele referirse a los **90 minutos**, sin prórroga ni penaltis. Apostar a quién
  *se clasifica* es otro mercado que esta app no consulta; búscalo en tu casa de apuestas.

### 🛡️ Doble oportunidad (fútbol)
Cubres dos de los tres resultados: **1X** (local gana o empata), **X2** (visitante gana o empata) o **12** (no hay empate).
Las cuotas son más bajas porque es más probable. The Odds API lo ofrece como mercado adicional (`double_chance`),
pero **esta app no lo consulta**: búscalo directamente en tu casa de apuestas.

### ⚖️ Hándicap / Spread
Se da una ventaja o desventaja ficticia a un equipo antes de empezar.
- **Real Madrid −1.5:** debe ganar por **2 o más** goles.
- **Rival +1.5:** gana la apuesta si empata, gana o pierde por **un solo** gol.

### 📈 Totales (Over / Under)
Apuestas a la suma total de goles, puntos o carreras.
- **Más de 2.5 goles (Over):** se necesitan 3 o más goles.
- **Menos de 2.5 goles (Under):** 0, 1 o 2 goles.

### ➕ Mercados extra (opcionales en la pestaña Opciones)
- **Totales 1.ª mitad (`totals_h1`):** Over/Under pero solo con los goles o puntos de la primera mitad.
- **Ambos equipos marcan (`btts`):** **Sí** si los dos equipos marcan al menos un gol; **No** si alguno se queda a cero. Solo fútbol.
- **Totales por equipo (`team_totals`):** Over/Under con los goles o puntos de **un solo equipo**.

**Cómo se consultan y cuánto cuestan:** estos mercados no vienen en la consulta general: la API los sirve **partido a
partido**, y cada mercado devuelto cuesta **1 crédito por región**. Por eso la app limita el número de partidos,
muestra el coste máximo y pide confirmación. La cobertura es irregular: si un mercado no está disponible, no aparece.

### 🚫 Mercados que esta app no consulta: córners, tarjetas y rebotes
- **Córners y tarjetas (fútbol):** la API los lista (`alternate_totals_corners`, `alternate_totals_cards`, `corners_1x2`…),
  pero con cobertura muy limitada a unas pocas casas y competiciones.
- **Rebotes y demás props de jugador (NBA):** existen (`player_rebounds`, `player_points`…), pero la cobertura se centra en
  deportes y casas de EE. UU. (región `us`), y cada mercado cuesta créditos.
- Con la región `eu` por defecto y un plan gratuito de 500 créditos al mes, consultarlos por partido sería muy caro y
  casi siempre devolvería vacío, así que no están incluidos.

### 🧮 Retorno y combinadas
- **Retorno** = importe × cuota · **Beneficio neto** = retorno − importe.
- **Combinadas:** se multiplican las cuotas; **basta fallar una selección para perderlo todo**.

> **Ejemplo con 1 €:** cuota 1.50 → retorno 1,50 € y beneficio neto 0,50 €.
""")
    st.warning(
        "🔞 **Juego responsable:** las apuestas son solo para mayores de 18 años y siempre tienen riesgo. "
        "Esta app es informativa y no garantiza resultados. Apuesta solo lo que puedas permitirte perder; "
        "si sientes que pierdes el control, visita jugarbien.es."
    )

st.caption("Datos: The Odds API · Esta herramienta no es asesoramiento financiero ni de apuestas.")
