"""
quiniela_champions.py  ·  Champions League y otras competiciones europeas: partidos, horas y % de victoria

FUENTES (todas gratuitas)
  · Partidos, día/hora y marcador: API pública de ESPN (site.api.espn.com, sin clave; no es oficial/documentada).
  · Cuotas de casas de apuestas: las que traiga ESPN y, si pones tu clave, The Odds API (opcional).
  · Fuerza de cada club: ClubElo (api.clubelo.com, sin clave). Con el Elo se calcula 1/X/2 (ver elo_probs).

LIMITACIONES
  · No he podido probar estas direcciones contra internet real desde donde desarrollé el código: están probadas con
    respuestas de ejemplo con el formato conocido. Si una fuente cambia o falla, la app lo avisa y sigue con las demás.
  · ClubElo solo cubre fútbol masculino: la Champions femenina solo tendrá probabilidad si hay cuotas.
"""
from __future__ import annotations

import difflib
import io
import re
import unicodedata

import numpy as np
import pandas as pd
import requests

ESPN = "https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; QuinielaPersonalApp/1.0)", "Accept-Language": "es-ES,es;q=0.9"}
TZ = "Europe/Madrid"

COMPETICIONES = {
    "esp.1": "Primera División", "esp.2": "Segunda División", "esp.w.1": "Liga F", "esp.copa_del_rey": "Copa del Rey",
    "uefa.champions": "Champions League", "uefa.wchampions": "Champions femenina", "uefa.europa": "Europa League",
    "uefa.europa.conf": "Conference League", "uefa.nations": "Nations League", "fifa.friendly": "Amistosos",
    "uefa.euroq": "Clasificación Eurocopa",
}
FEMENINAS = {"uefa.wchampions", "esp.w.1"}
SELECCIONES = {"uefa.nations", "fifa.friendly", "uefa.euroq"}
ODDS_API_SPORT = {
    "esp.1": "soccer_spain_la_liga", "esp.2": "soccer_spain_segunda_division",
    "uefa.champions": "soccer_uefa_champs_league", "uefa.wchampions": "soccer_uefa_champs_league_women",
    "uefa.europa": "soccer_uefa_europa_league", "uefa.europa.conf": "soccer_uefa_europa_conference_league",
    "uefa.nations": "soccer_uefa_nations_league",
}


class FuenteError(RuntimeError):
    """Una fuente de datos no respondió o cambió de formato."""


# --------------------------------------------------------------------------------------
# Utilidades
# --------------------------------------------------------------------------------------
def compact(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]", "", s)


def _num(x):
    try:
        return float(str(x).replace("+", "").strip())
    except (TypeError, ValueError):
        return None


def _american_to_prob(ml: float) -> float:
    return 100 / (ml + 100) if ml > 0 else -ml / (-ml + 100)


def _normalize(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return v / v.sum()


# --------------------------------------------------------------------------------------
# 1) PARTIDOS (ESPN)
# --------------------------------------------------------------------------------------
def _odds_espn(comp: dict):
    """Cuotas (moneyline americano) de ESPN -> probabilidades sin margen [1, X, 2], o None."""
    for o in comp.get("odds") or []:
        ml = [_num((o.get(k) or {}).get("moneyLine")) for k in ("homeTeamOdds", "drawOdds", "awayTeamOdds")]
        if all(x is not None for x in ml):
            return _normalize([_american_to_prob(x) for x in ml])
    return None


def parse_scoreboard(js: dict, slug: str) -> list[dict]:
    rows = []
    for ev in js.get("events") or []:
        comp = (ev.get("competitions") or [{}])[0]
        cs = comp.get("competitors") or []
        home = next((c for c in cs if c.get("homeAway") == "home"), None)
        away = next((c for c in cs if c.get("homeAway") == "away"), None)
        if not home or not away or not ev.get("date"):
            continue
        st = (ev.get("status") or {}).get("type") or {}
        notas = comp.get("notes") or ev.get("notes") or [{}]
        goles = lambda c: int(c["score"]) if str(c.get("score", "")).isdigit() else None
        rows.append({
            "slug": slug, "competicion": COMPETICIONES.get(slug, slug), "id": ev.get("id"),
            "kickoff": pd.Timestamp(ev["date"]).tz_convert(TZ),
            "local": (home.get("team") or {}).get("displayName", "?"),
            "visitante": (away.get("team") or {}).get("displayName", "?"),
            "estado": st.get("state", "pre"), "detalle": st.get("shortDetail") or st.get("description") or "",
            "goles_l": goles(home), "goles_v": goles(away),
            "ronda": (notas[0] or {}).get("headline", "") if notas else "",
            "odds_espn": _odds_espn(comp),
        })
    return rows


def fetch_competicion(slug: str, inicio, fin, timeout: int = 20) -> list[dict]:
    params = {"dates": f"{pd.Timestamp(inicio):%Y%m%d}-{pd.Timestamp(fin):%Y%m%d}", "limit": 200}
    try:
        r = requests.get(ESPN.format(slug=slug), params=params, headers=HEADERS, timeout=timeout)
        r.raise_for_status()
        return parse_scoreboard(r.json(), slug)
    except (requests.RequestException, ValueError) as exc:
        raise FuenteError(f"{COMPETICIONES.get(slug, slug)}: {exc}") from exc


def fetch_partidos(slugs, inicio, fin) -> tuple[pd.DataFrame, list[str]]:
    """
    Partidos de varias competiciones (peticiones en paralelo). Devuelve (tabla, avisos): un fallo de una
    competición (o una dirección que ESPN no reconoce) no tumba las demás.
    """
    from concurrent.futures import ThreadPoolExecutor
    slugs = list(slugs)
    filas, avisos = [], []
    with ThreadPoolExecutor(max_workers=min(8, max(1, len(slugs)))) as ex:
        futuros = {s: ex.submit(fetch_competicion, s, inicio, fin) for s in slugs}
    for s, f in futuros.items():
        try:
            filas += f.result()
        except FuenteError as exc:
            avisos.append(str(exc))
    df = pd.DataFrame(filas)
    if not df.empty:
        df = df.drop_duplicates(["slug", "id"]).sort_values("kickoff").reset_index(drop=True)
    return df, avisos


# --------------------------------------------------------------------------------------
# 2) CUOTAS (The Odds API, opcional)
# --------------------------------------------------------------------------------------
def fetch_odds_api(slug: str, api_key: str, timeout: int = 20) -> list[dict]:
    """Media (sin margen) de las probabilidades de todas las casas para cada partido."""
    sport = ODDS_API_SPORT.get(slug)
    if not sport or not api_key:
        return []
    try:
        r = requests.get(f"https://api.the-odds-api.com/v4/sports/{sport}/odds/", timeout=timeout,
                         params={"apiKey": api_key, "regions": "eu", "markets": "h2h", "oddsFormat": "decimal"})
        r.raise_for_status()
        data = r.json()
    except (requests.RequestException, ValueError) as exc:
        raise FuenteError(f"The Odds API: {exc}") from exc
    out = []
    for ev in data:
        acc = []
        for bk in ev.get("bookmakers") or []:
            for mk in bk.get("markets") or []:
                if mk.get("key") != "h2h":
                    continue
                precios = {o["name"]: o["price"] for o in mk.get("outcomes") or []}
                try:
                    v = [1 / precios[ev["home_team"]], 1 / precios["Draw"], 1 / precios[ev["away_team"]]]
                except (KeyError, ZeroDivisionError):
                    continue
                acc.append(_normalize(v))
        if acc:
            out.append({"local": ev["home_team"], "visitante": ev["away_team"], "probs": np.mean(acc, axis=0),
                        "casas": len(acc)})
    return out


def _mismo_equipo(a: str, b: str) -> bool:
    ca, cb = compact(a), compact(b)
    return ca == cb or (min(len(ca), len(cb)) >= 5 and (ca in cb or cb in ca)) or \
        difflib.SequenceMatcher(None, ca, cb).ratio() >= 0.85


def buscar_odds(odds_events: list[dict], local: str, visitante: str):
    for e in odds_events:
        if _mismo_equipo(e["local"], local) and _mismo_equipo(e["visitante"], visitante):
            return e
    return None


# --------------------------------------------------------------------------------------
# 3) FUERZA DE LOS CLUBES (ClubElo) Y PROBABILIDADES
# --------------------------------------------------------------------------------------
# nombre habitual (ESPN o Quiniela, normalizado) -> nombre en ClubElo
ALIAS = {
    "parissaintgermain": "Paris SG", "psg": "Paris SG", "manchestercity": "Man City", "mancity": "Man City",
    "manchesterunited": "Man United", "manunited": "Man United", "bayernmunich": "Bayern", "bayernmunchen": "Bayern",
    "bmunich": "Bayern", "intermilan": "Inter", "internazionale": "Inter", "atleticomadrid": "Atletico",
    "atmadrid": "Atletico", "atlmadrid": "Atletico", "borussiadortmund": "Dortmund", "bayerleverkusen": "Leverkusen",
    "tottenhamhotspur": "Tottenham", "newcastleunited": "Newcastle", "sportingcp": "Sporting", "fcporto": "Porto",
    "psveindhoven": "PSV", "clubbrugge": "Brugge", "olympiacos": "Olympiakos", "acmilan": "Milan",
    "asmonaco": "Monaco", "athleticclub": "Bilbao", "athclub": "Bilbao", "eintrachtfrankfurt": "Frankfurt",
    "unionsaintgilloise": "St Gillis", "bodoglimt": "Bodoe Glimt", "fccopenhagen": "Kobenhavn",
    "copenhagen": "Kobenhavn", "slaviaprague": "Slavia Praha", "realsociedad": "Sociedad", "rsociedad": "Sociedad",
    "borussiamonchengladbach": "Gladbach", "westhamunited": "West Ham", "brightonhovealbion": "Brighton",
    "wolverhamptonwanderers": "Wolves", "leedsunited": "Leeds", "fcbarcelona": "Barcelona",
    "olympiquemarseille": "Marseille", "olympiquelyonnais": "Lyon", "kairatalmaty": "Kairat",
    "redbullsalzburg": "Salzburg", "shakhtardonetsk": "Shakhtar", "spartaprague": "Sparta Praha",
    "viktoriaplzen": "Plzen", "qarabag": "Qarabag", "asroma": "Roma", "rmadrid": "Real Madrid",
}


def load_elo(fecha=None, timeout: int = 25) -> pd.DataFrame:
    """Elo de todos los clubes europeos en una fecha (por defecto hoy): columnas Club, Country, Elo."""
    d = pd.Timestamp(fecha or pd.Timestamp.today()).strftime("%Y-%m-%d")
    ultimo = None
    for base in ("http://api.clubelo.com/", "https://api.clubelo.com/"):
        try:
            r = requests.get(base + d, headers=HEADERS, timeout=timeout)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text))
            if {"Club", "Elo"} <= set(df.columns):
                return df[[c for c in ("Club", "Country", "Elo") if c in df.columns]].dropna(subset=["Elo"])
        except (requests.RequestException, ValueError) as exc:
            ultimo = exc
    raise FuenteError(f"ClubElo: {ultimo}")


def map_club_full(nombre: str, elo: pd.DataFrame):
    """Nombre de un club -> (nombre en ClubElo, Elo, país) o None."""
    if elo is None or elo.empty:
        return None
    por_compacto = {compact(c): c for c in elo["Club"]}
    c = compact(nombre)
    club = None
    for clave in (c, compact(ALIAS.get(c, ""))):
        if clave and clave in por_compacto:
            club = por_compacto[clave]
            break
    if club is None:
        cerca = difflib.get_close_matches(c, list(por_compacto), n=1, cutoff=0.85)
        club = por_compacto[cerca[0]] if cerca else None
    if club is None:
        return None
    fila = elo.loc[elo["Club"] == club].iloc[0]
    return club, float(fila["Elo"]), (str(fila["Country"]) if "Country" in elo.columns else "")


def map_club(nombre: str, elo: pd.DataFrame):
    """Nombre de un club -> (nombre en ClubElo, Elo) o None."""
    r = map_club_full(nombre, elo)
    return (r[0], r[1]) if r else None


def elo_probs(elo_local: float, elo_visit: float, ventaja_local: float = 70.0, nu: float = 0.74) -> np.ndarray:
    """
    Probabilidades [1, X, 2] a partir de los Elo (modelo de Davidson):
      · fuerza = 10 ** (Elo / 400); el local suma `ventaja_local` puntos de Elo por jugar en casa.
      · P(empate) crece cuando los equipos están igualados (nu = 0,74 da ~27 % entre iguales).
    """
    ph, pa = 10 ** ((elo_local + ventaja_local) / 400), 10 ** (elo_visit / 400)
    d = nu * np.sqrt(ph * pa)
    return _normalize([ph, d, pa])


# --------------------------------------------------------------------------------------
# 4) ESTIMACIÓN FINAL DE CADA PARTIDO
# --------------------------------------------------------------------------------------
def estimar(df: pd.DataFrame, elo: pd.DataFrame | None, odds_events: dict[str, list[dict]] | None,
            alpha: float = 0.5) -> pd.DataFrame:
    """
    Añade a cada partido: P1, PX, P2, fuente y un texto `por_que` que explica de dónde sale.
      Elo + casas : alpha * Elo + (1 - alpha) * casas      · casas : solo cuotas      · Elo : solo Elo
      sin datos   : no hay Elo ni cuotas (p. ej. Champions femenina sin cuotas)
    """
    odds_events = odds_events or {}
    P, fuente, texto, elo_l, elo_v = [], [], [], [], []
    for r in df.itertuples():
        ml = map_club(r.local, elo) if (elo is not None and r.slug not in FEMENINAS) else None
        mv = map_club(r.visitante, elo) if (elo is not None and r.slug not in FEMENINAS) else None
        p_elo = elo_probs(ml[1], mv[1]) if ml and mv else None
        ev = buscar_odds(odds_events.get(r.slug, []), r.local, r.visitante)
        p_casas = ev["probs"] if ev else r.odds_espn
        origen = f"{ev['casas']} casas (The Odds API)" if ev else "las cuotas de ESPN"
        partes = []
        if p_elo is not None:
            partes.append(f"Elo: {r.local} {ml[1]:.0f} · {r.visitante} {mv[1]:.0f}. El local suma +70 puntos por jugar en casa. "
                          f"Eso da {p_elo[0] * 100:.0f}% / {p_elo[1] * 100:.0f}% / {p_elo[2] * 100:.0f}%.")
        if p_casas is not None:
            partes.append(f"Según {origen}: {p_casas[0] * 100:.0f}% / {p_casas[1] * 100:.0f}% / {p_casas[2] * 100:.0f}%.")
        if p_elo is not None and p_casas is not None:
            P.append(alpha * p_elo + (1 - alpha) * p_casas)
            fuente.append("Elo + casas")
            partes.append(f"Mezclo {alpha * 100:.0f}% Elo y {100 - alpha * 100:.0f}% casas.")
        elif p_casas is not None:
            P.append(p_casas)
            fuente.append("casas")
        elif p_elo is not None:
            P.append(p_elo)
            fuente.append("Elo")
        else:
            P.append(np.full(3, np.nan))
            fuente.append("sin datos")
            partes.append("No hay Elo ni cuotas para este partido, así que no puedo estimarlo.")
        texto.append(" ".join(partes))
        elo_l.append(ml[1] if ml else np.nan)
        elo_v.append(mv[1] if mv else np.nan)
    out = df.copy()
    out[["P1", "PX", "P2"]] = np.array(P)
    out["fuente"], out["por_que"], out["elo_l"], out["elo_v"] = fuente, texto, elo_l, elo_v
    return out
