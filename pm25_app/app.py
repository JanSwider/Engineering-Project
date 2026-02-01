import os
import datetime
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gradio as gr
import re
import plotly.graph_objects as go
import plotly.express as px
import folium
import branca.colormap as bcm
import unicodedata
from folium.plugins import MarkerCluster
from difflib import get_close_matches
from functools import partial



from pm25_backend import interpret_question, predict_pm25_for_city_and_offset, cities_df, classify_air_quality

# Wczytanie CSS z pliku
CSS_PATH = os.path.join(os.path.dirname(__file__), "style.css")
with open(CSS_PATH, "r", encoding="utf-8") as f:
    CUSTOM_CSS = f.read()


# -------------------------------
# 1) Small talk (powitania / podziękowania / pomoc)
# -------------------------------
GREETINGS = {"cześć","czesc","siema","siemka","siemanko","ej","hej","hejka","hejko","halo","elo","elo elo","witam","dzień dobry","dzien dobry","dobry","dobry wieczór"}
THANKS    = {"dzięki","dzieki","dziękuję","dziekuje","thx","thanks"}
HELP      =  {"pomoc","help","instrukcja","co potrafisz","co umiesz","co ogarniasz","co możesz","co mozesz","co robisz","co ty robisz","czym się zajmujesz","czym sie zajmujesz","jak działasz",
             "jak dzialasz","jakto działa","jak to dziala","jak korzystać","jak korzystac","jak używać","jak uzywac","jak mam z ciebie korzystać","jak mam z ciebie korzystac", "do czego służysz"}
YES_WORDS = {"ta","taak","tak", "poproszę", "poprosze", "chcę", "chce", "jasne", "pewnie", "ok", "okej", "dawaj","przygotuj","możesz","możesz","mógłbyś","moglbys","no"}
NO_WORDS = {"nie", "nie chce", "nie chcę", "nie bardzo", "nie za bardzo", "nie teraz", "później", "pozniej", "nie trzeba"}

def detect_yes_no(text: str) -> str | None:
    t = text.lower().strip()

    # najpierw NO → bo jest bardziej „wrażliwe”
    if any(t.startswith(w) or w in t for w in NO_WORDS):
        return "no"

    # potem YES
    if any(t.startswith(w) or w in t for w in YES_WORDS):
        return "yes"

    return None

def is_help_like(text: str) -> bool:
    """
    Luźne wykrywanie pytań typu:
    - 'jak Ciebie używać'
    - 'daj instrukcję'
    - 'co potrafisz'
    - 'jak mam z ciebie korzystać'
    itp.
    """
    t = _norm(text)  # bez polskich znaków, małe litery

    HELP_STEMS = [
        "pomoc",
        "help",
        "instrukc",              # instrukcja, instrukcje, instrukcję

        "co potrafisz",
        "co umiesz",
        "co ogarniasz",
        "co mozesz",
        "co robisz",
        "czym sie zajmujesz",

        "jak dzialasz",
        "jak to dzial",

        # korzystanie / używanie – łapiemy różne wersje
        "jak korzystac",
        "jak korzyst",
        "korzystac",            # <- NOWE: samo 'korzystac'
        "jak uzywac",
        "jak uzyw",
        "uzywac",               # <- NOWE: samo 'uzywac'
        "jak ciebie uzywac",    # <- NOWE: dokładnie Twój case

        "jak mam z ciebie korzystac",
        "do czego sluzysz",
    ]

    return any(stem in t for stem in HELP_STEMS)

    

def detect_small_talk(text: str) -> str | None:
    t = text.lower().strip()
    if any(re.search(rf"\b{w}\b", t) for w in GREETINGS):
        return (
            "Hej! 👋 Miło Cię widzieć.\n"
            "Chcesz żebym opowiedział Ci **co potrafię i jak ze mnie korzystać**?"
        )
    if any(w in t for w in THANKS):
        return "Nie ma sprawy! 🙂 W razie czego pytaj dalej."
    if any(w in t for w in HELP):
        return (
            "Jestem asystentem prognoz PM₂.₅ dla miast w Polsce. Mogę m.in.:\n"
            "1. **Sprawdzać prognozowane stężenie PM₂.₅** od 7 dni wstecz do 7 dni w przód dla wielu polskich miast.\n"
            "2. **Rysować wykresy PM₂.₅** dla wybranego miasta i zakresu dni,\n"
            "   np. *„wykres z ostatnich 3 dni dla Krakowa”* albo *„wykres na najbliższe 5 dni w Warszawie”*.\n"
            "3. **Wyjaśniać pojęcia** – co to jest PM₂.₅, jakie są progi jakości, jakie są normy.\n"
            "4. **Tłumaczyć wpływ PM₂.₅ na zdrowie** oraz pomagać zinterpretować liczby,\n"
            "   np. *„czy 40 µg/m³ PM2.5 to dużo?”*.\n"
            "5. W zakładce **„Mapy”** pokazywać mapę jakości powietrza dla Polski.\n\n"
            "Przykładowe pytania, które możesz zadać:\n"
            "• *„Jakie będzie jutro PM2.5 w Katowicach?”*\n"
            "• *„Jakie było 3 dni temu PM2.5 w Gdańsku?”*\n"
            "• *„Przygotuj wykres z ostatnich 4 dni dla Wrocławia.”*\n"
            "• *„Co to jest PM2.5?”*\n"
            "• *„Czy 25 µg/m³ to duże stężenie PM2.5?”*"
        )
    return None

# -------------------------------
# 1a) Pytania wiedzo­we o PM2.5 / normy / zdrowie
# -------------------------------
def _normalize(text: str) -> str:
    """
    Prosta normalizacja:
    - małe litery
    - bez polskich znaków
    - zamiana kilku typowych separatorów
    """
    text = text.lower()
    text = "".join(
        c for c in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(c)
    )
    text = text.replace("µg/m3", "ugm3").replace("μg/m3", "ugm3")
    return text

# -------------------------------
# Prosta normalizacja kilku słów-kluczy (literówki)
# -------------------------------
KEYWORDS = {
    "wykres": ["wykres", "wykrres", "wykrez", "wykrse"],
    "jutro": ["jutro", "jutrr", "jutrro"],
    "wczoraj": ["wczoraj", "wcoraj", "wczorajj"],
    "dzisiaj": ["dzisiaj", "dzisaj", "dzisia"],
    "pm2.5": ["pm2.5", "pm 2.5", "pm25", "pm 25"],
}

REVERSE_KEYWORDS = {}
for canon, variants in KEYWORDS.items():
    for v in variants:
        REVERSE_KEYWORDS[_normalize(v)] = canon


def normalize_keywords_in_text(text: str) -> str:
    """
    Podmienia najpopularniejsze literówki słów-kluczy
    na ich kanoniczne formy (np. 'wykrez' -> 'wykres').
    """
    # rozbijamy na tokeny, ale zachowujemy spacje i znaki interpunkcji
    tokens = re.findall(r"\w+|\s+|[^\w\s]", text, re.UNICODE)
    out = []
    for tok in tokens:
        norm = _normalize(tok)
        if norm in REVERSE_KEYWORDS:
             out.append(REVERSE_KEYWORDS[norm])
        else:
            out.append(tok)
    return "".join(out)



def detect_knowledge_question(text: str) -> str | None:
    t = _normalize(text)

    # -------- 1) Definicja PM2.5 / co to jest --------
    if (
        ("pm2.5" in t or "pm 2.5" in t or "pm25" in t or "pm 25" in t or "pyl zawieszony" in t)
        and (
            "co to" in t
            or "co jest" in t
            or "co oznacza" in t
            or "co znaczy" in t
            or "definicja" in t
            or "wyjasnij" in t
            or "wytlumacz" in t
        )
    ) or (
        "co to za py" in t and ("pm2.5" in t or "pm25" in t)
    ):
        return (
            "PM₂.₅ to pył zawieszony o średnicy cząstek nie większej niż 2,5 µm.\n"
            "Takie drobne cząstki mogą wnikać głęboko do układu oddechowego, aż do pęcherzyków płucnych. "
            "Najczęściej pochodzą z:\n"
            "• spalania węgla lub drewna w domowych piecach,\n"
            "• ruchu samochodowego,\n"
            "• przemysłu.\n\n"
            "W skrócie: im wyższe PM₂.₅, tym gorsza jakość powietrza i większe ryzyko zdrowotne."
        )

    

    
    # -------- 2) Normy / progi / przedziały PM2.5 --------
    if (
        "pm2.5" in t
        or "pm25" in t
        or "pm 2.5" in t
        or "pm 25" in t
        or "pyl" in t
    ) and (
        "norma" in t
        or "normy" in t
        or "prog" in t        # prog / progi / progow
        or "dopuszczal" in t  # dopuszczalne, dopuszczalna
        or "poziom" in t
        or "przedzial" in t
        or "zakres" in t
        or "jaka jakosc" in t
        or "jakosc powietrza" in t
        or "skala" in t
    ):
        return (
            "W aplikacji używam następujących progów jakości dla dobowego PM₂.₅:\n"
            "• 0–12 µg/m³ – **bardzo dobra**\n"
            "• 12–25 µg/m³ – **dobra**\n"
            "• 25–50 µg/m³ – **umiarkowana**\n"
            "• 50–75 µg/m³ – **zła**\n"
            "• >75 µg/m³ – **bardzo zła**\n\n"
            "Te same progi są używane przy klasyfikacji jakości powietrza w prognozach i na mapach."
        )

    # -------- 3) Wpływ na zdrowie / czy to szkodliwe --------
    if (
        "pm2.5" in t
        or "pm25" in t
        or "smog" in t
        or "zanieczyszczenie" in t
        or "brudne powietrze" in t
        or "jakosc powietrza" in t
    ) and (
        "zdrow" in t          # zdrowie, zdrowotne
        or "szkod" in t       # szkodliwe, szkodzi
        or "niebezpiecz" in t
        or "wplyw" in t
        or "dzialanie" in t
        or "skutki" in t
        or "konsekwencje" in t
    ):
        return (
            "Wysokie stężenia PM₂.₅ mogą:\n"
            "• nasilać objawy astmy i chorób płuc,\n"
            "• zwiększać ryzyko infekcji dróg oddechowych,\n"
            "• pogarszać samopoczucie (ból głowy, zmęczenie),\n"
            "• przy długotrwałej ekspozycji zwiększać ryzyko chorób sercowo-naczyniowych.\n\n"
            "Szczególnie wrażliwe są dzieci, osoby starsze oraz osoby z chorobami układu "
            "oddechowego i układu krążenia."
        )

    # -------- 4) „Czy X to dużo / mało / dobre / bezpieczne?” --------
    # obsłuż więcej wariantów: duzo/duża/duze, malo/mala/male, bezpieczne, ok, dobre/zle
    if (
        "pm2.5" in t
        or "pm25" in t
        or "pm 2.5" in t
        or "pm 25" in t
        or "ugm3" in t
        or "ug/m3" in t
        or "mikrogram" in t
        or "mikro gram" in t
        or "py" in t         # ogólniej o pyle
    ) and (
        "duzo" in t
        or "duza" in t
        or "duze" in t
        or "malo" in t
        or "mala" in t
        or "male" in t
        or "wysok" in t      # wysokie, wysoka
        or "nisk" in t       # niskie, niska
        or "ok?" in t
        or "ok ?" in t
        or "ok jest" in t
        or "czy to ok" in t
        or "czy jest ok" in t
        or "czy jest w porzadku" in t
        or "bezpiecz" in t
        or "bezpieczne" in t
        or "czy to dobre" in t
        or "czy to zle" in t
    ):
        # poszukaj pierwszej liczby w zdaniu
        m = re.search(r"(\d+([.,]\d+)?)", t)
        if m:
            val_str = m.group(1).replace(",", ".")
            try:
                val = float(val_str)
            except ValueError:
                val = None
        else:
            val = None

        if val is not None:
            quality = classify_air_quality(val)
            return (
                f"Wartość **{val:.1f} µg/m³** odpowiada jakości: **{quality}**.\n"
                "Im wyższe PM₂.₅, tym gorsze powietrze. Dla przypomnienia:\n"
                "• 0–12 – bardzo dobra,\n"
                "• 12–25 – dobra,\n"
                "• 25–50 – umiarkowana,\n"
                "• 50–75 – zła,\n"
                "• >75 – bardzo zła."
            )

    return None


# -------------------------------
# 2) Budowa serii –7..+7 i rysowanie wykresu
# -------------------------------
def make_forecast_series(city: str, start_off: int = -7, end_off: int = 7) -> pd.DataFrame:
    start_off = max(-7, min(7, start_off))
    end_off   = max(-7, min(7, end_off))
    if start_off > end_off:
        start_off, end_off = end_off, start_off

    rows = []
    for off in range(start_off, end_off + 1):
        res = predict_pm25_for_city_and_offset(city, off)
        if res.get("success"):
            rows.append({
                "day_offset": off,
                "date": (datetime.date.today() + datetime.timedelta(days=off)).isoformat(),
                "pm25": float(res["pm25_pred"])
            })
    df = pd.DataFrame(rows).sort_values("day_offset")
    return df

def format_range_human(start_off: int, end_off: int) -> str:
    """
    Zamienia zakres offsetów (np. -3..0) na przyjazny opis z datami,
    bez dziwnych nawiasów.
    """
    import datetime as _dt

    if start_off > end_off:
        start_off, end_off = end_off, start_off

    today = _dt.date.today()
    start_date = today + _dt.timedelta(days=start_off)
    end_date = today + _dt.timedelta(days=end_off)

    # pojedynczy dzień
    if start_off == end_off:
        if start_off == 0:
            return f"dziś – {start_date.isoformat()}"
        elif start_off < 0:
            return f"{abs(start_off)} dni temu – {start_date.isoformat()}"
        else:
            return f"za {start_off} dni – {start_date.isoformat()}"

    # typowe „ostatnie N dni”
    if end_off == 0 and start_off < 0:
        n = -start_off
        return f"z ostatnich {n} dni – od {start_date.isoformat()} do {end_date.isoformat()}"

    # typowe „najbliższe N dni”
    if start_off == 0 and end_off > 0:
        n = end_off
        return f"na najbliższe {n} dni – od {start_date.isoformat()} do {end_date.isoformat()}"
        
    # NOWE: zakres obejmujący wstecz i w przód
    if start_off < 0 and end_off > 0:
        n_past = -start_off
        n_future = end_off
        return (
            f"z ostatnich {n_past} dni i na najbliższe {n_future} dni – "
            f"od {start_date.isoformat()} do {end_date.isoformat()}"
        )

    # ogólnie
    return f"od {start_date.isoformat()} do {end_date.isoformat()}"



def _quality_band(pm):
    if pm <= 12: return "bardzo dobra", "#69c779"
    if pm <= 25: return "dobra",        "#9bd36a"
    if pm <= 50: return "umiarkowana",  "#ffd35e"
    if pm <= 75: return "zła",          "#ff9b5e"
    return "bardzo zła",                 "#ff6b6b"

def plot_forecast_interactive(df: pd.DataFrame, city: str) -> go.Figure:
    """
    Interaktywny wykres –7…+7 z pasmami jakości, linią 'dziś' i tooltipami.
    x = day_offset (–7 … +7), hover pokazuje także datę.
    """
    if df.empty:
        return go.Figure()

    # Pasy jakości (WHO progi: 12, 25, 50, 75)
    bands = [
        (0, 12,    "bardzo dobra", "rgba(105,199,121,0.18)"),
        (12, 25,   "dobra",        "rgba(155,211,106,0.18)"),
        (25, 50,   "umiarkowana",  "rgba(255,211,94,0.18)"),
        (50, 75,   "zła",          "rgba(255,155,94,0.18)"),
        (75, 120,  "bardzo zła",   "rgba(255,107,107,0.18)"),
    ]

    start_off = int(df["day_offset"].min())
    end_off   = int(df["day_offset"].max())

    range_desc = format_range_human(start_off, end_off)

    # Linia i markery w kolorze zależnym od jakości każdego punktu
    colors = []
    qualities = []
    for v in df["pm25"]:
        q, c = _quality_band(v)
        qualities.append(q)
        colors.append(c)

    fig = go.Figure()
    # Ticki na osi X: dokładnie jedna etykieta na każdy dzień z danych
    tick_vals = pd.to_datetime(sorted(df["date"].unique()))
    tick_text = [d.strftime("%Y-%m-%d") for d in tick_vals]

    # Pasy tła
    for y0, y1, label, rgba in bands:
        fig.add_shape(
            type="rect",
            x0=df["date"].min(), 
            x1=df["date"].max(),
            y0=y0, y1=y1,
            fillcolor=rgba, line=dict(width=0),
            layer="below"
        )

    # Linia „dziś”
    today = datetime.date.today().isoformat()
    fig.add_vline(x=today, line_width=2, line_dash="dash", line_color="rgba(0,0,0,0.4)")

    # Główna seria
    x_vals = pd.to_datetime(df["date"])
    fig.add_trace(go.Scatter(
        x=x_vals,
        y=df["pm25"],
        mode="lines+markers",
        line=dict(width=3, color="#2F5597"),
        marker=dict(size=8, color=colors, line=dict(width=1, color="#1f1f1f")),
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"  # data
            "PM₂.₅: <b>%{y:.1f} µg/m³</b><br>"
            "Jakość: %{customdata[1]}<extra></extra>"
        ),
        customdata=np.c_[df["date"], qualities],
        name="PM₂.₅"
    ))

    # Estetyka osi i layout
    fig.update_layout(
        template="plotly_white",
        height=420,
        margin=dict(l=50, r=20, t=50, b=50),
        title=dict(text=f"PM₂.₅ — {city} {range_desc}", x=0.02),
        xaxis=dict(
            title="Data",
            type="date",
            showgrid=False,
            tickmode="array",
            tickvals=tick_vals,   # konkretne daty jako wartości
            ticktext=tick_text,   # jak je wyświetlać (tu: YYYY-MM-DD)
        ),

        yaxis=dict(
            title="PM₂.₅ [µg/m³]",
            rangemode="tozero",
            gridcolor="rgba(0,0,0,0.08)"
        ),
        hoverlabel=dict(bgcolor="white", font_size=12),
        showlegend=False
    )

    # Delikatny cień pod linią (fill)
    fig.update_traces(fill="tozeroy", fillcolor="rgba(47,85,151,0.08)")

    return fig


# -------------------------------
# Parser dat po polsku (np. "14 listopada", "14.11", "2025-11-14")
# -------------------------------
MONTHS_PL = {
    "stycznia": 1,
    "lutego": 2,
    "marca": 3,
    "kwietnia": 4,
    "maja": 5,
    "czerwca": 6,
    "lipca": 7,
    "sierpnia": 8,
    "wrzesnia": 9, "września": 9,
    "pazdziernika": 10, "października": 10,
    "listopada": 11,
    "grudnia": 12,
}

def parse_explicit_date(text: str) -> datetime.date | None:
    """
    Próbuje wyłuskać z tekstu konkretną datę kalendarzową.

    Obsługiwane formaty:
      1) słowne:
         - "14 listopada"
         - "14 listopada 2025"
         - "14 listopada 2025 roku"
      2) numeryczne:
         - "2025-11-14"
         - "14.11.2025", "14-11-2025"
         - "14.11", "14-11"  (bez roku → bieżący)
    """
    import re
    today = datetime.date.today()

    # --- surowy tekst z polskimi znakami ---
    t = text.lower()

    # usuwamy "roku", "r."
    t = t.replace("roku", " ").replace("r.", " ")

    # 🔧 KRYTYCZNA ZMIANA:
    # usuwamy/masujemy liczby związane z PM i jednostkami,
    # aby nie były mylone z datą (np. "PM 2.5", "10.5 µg/m3")
    # 1) "pm 2.5", "pm2.5", "pm 10.5" itp.
    t = re.sub(r"pm\s*\d+[.,]\d+", "pm", t)
    t = re.sub(r"pm\d+[.,]\d+", "pm", t)

    # 2) "10.5 µg/m3", "12,3 ug/m3", "8.7 ugm3" itp.
    t = re.sub(r"\d+[.,]\d+\s*(µg/m3|μg/m3|ug/m3|ugm3)", " ", t)

    # -------- 1) ISO: "2025-11-14" --------
    m = re.search(r"\b(\d{4})[.\-/](\d{1,2})[.\-/](\d{1,2})\b", t)
    if m:
        y = int(m.group(1))
        mth = int(m.group(2))
        d = int(m.group(3))
        try:
            return datetime.date(y, mth, d)
        except ValueError:
            return None

    # -------- 2) numeryczne z rokiem: "14.11.2025" --------
    m = re.search(r"\b(\d{1,2})[.\-/](\d{1,2})[.\-/](\d{4})\b", t)
    if m:
        d = int(m.group(1))
        mth = int(m.group(2))
        y = int(m.group(3))
        try:
            return datetime.date(y, mth, d)
        except ValueError:
            return None

    # -------- 3) słowny miesiąc: "14 listopada (2025)" --------
    m = re.search(r"\b(\d{1,2})\s+([a-ząćęłńóśźż]+)\s*(\d{4})?\b", t)
    if m:
        d = int(m.group(1))
        month_word = m.group(2)
        year_str = m.group(3)
        month = MONTHS_PL.get(month_word)
        if month:
            y = int(year_str) if year_str else today.year
            try:
                return datetime.date(y, month, d)
            except ValueError:
                return None

    # -------- 4) numeryczne bez roku: "14.11" / "14-11" --------
    m = re.search(r"\b(\d{1,2})[.\-/](\d{1,2})(?!\d)", t)
    if m:
        d = int(m.group(1))
        mth = int(m.group(2))
        y = today.year
        try:
            return datetime.date(y, mth, d)
        except ValueError:
            return None

    # -------- 5) Fallback na wersji znormalizowanej (bez polskich znaków) --------
    t_norm = _norm(t)
    months_norm = { _norm(k): v for k, v in MONTHS_PL.items() }

    m = re.search(r"\b(\d{1,2})\s+([a-z]+)\s*(\d{4})?\b", t_norm)
    if m:
        d = int(m.group(1))
        month_word_norm = m.group(2)
        year_str = m.group(3)
        month = months_norm.get(month_word_norm)
        if month:
            y = int(year_str) if year_str else today.year
            try:
                return datetime.date(y, month, d)
            except ValueError:
                return None

    return None




def _norm(s: str) -> str:
    """
    Prosta normalizacja do porównań:
    - małe litery
    - bez polskich znaków
    """
    s = s.lower()
    s = "".join(
        c for c in unicodedata.normalize("NFKD", s)
        if not unicodedata.combining(c)
    )
    return s

# -------------------------------
# Fuzzy-matching dla nazw miast (literówki)
# -------------------------------
CITY_VOCAB = [_norm(str(c)) for c in cities_df["city"]]
CITY_BY_NORM = { _norm(str(c)): str(c) for c in cities_df["city"] }

def fuzzy_city_from_token(token: str, cutoff: float = 0.7) -> str | None:
    """
    Bardziej elastyczne dopasowanie nazw miast (literówki, brak polskich znaków).
    Np. 'wroclwiu' → 'Wrocław', 'krakowiee' → 'Kraków'.
    """
    tok = _norm(token)

    # idealne dopasowanie
    if tok in CITY_BY_NORM:
        return CITY_BY_NORM[tok]

    # fuzzy matching (bardziej tolerancyjny)
    matches = get_close_matches(tok, CITY_VOCAB, n=1, cutoff=cutoff)
    if matches:
        best = matches[0]
        # dodatkowe zabezpieczenie — różnica długości max 3 litery
        if abs(len(best) - len(tok)) <= 3:
            return CITY_BY_NORM[best]

    # fallback — znajdź miasto, które zawiera dany fragment (np. 'wrocl' → 'Wrocław')
    for cnorm, cname in CITY_BY_NORM.items():
        if tok in cnorm and abs(len(cnorm) - len(tok)) <= 3:
            return cname

    return None




FORBIDDEN_FAKE_CITY = {
    "bedzie","będzie","gdzie","trend","trendu","pokaz","pokaż","pokazesz","prosze",
    "daj","zrob","zrobi","we","na","do","od","jak","jutro","dzis","dzisiaj","wczoraj"
}

def city_appears_in_text(message: str, city_name: str) -> bool:
    msg = _norm(message)
    city = _norm(city_name)

    tokens = re.findall(r"[a-ząćęłńóśźż]+", msg)

    for tok in tokens:

        # 0) blokada słów wyglądających jak miasta, ale nimi nie są
        if tok in FORBIDDEN_FAKE_CITY:
            continue

        # 1) dokładne dopasowanie
        if tok == city:
            return True

        # 2) dopasowanie fleksyjne: miasto + końcówka
        if tok.startswith(city) and len(tok) - len(city) <= 3:
            return True

        # 3) ucięta forma miasta (Katowic(e), Gdańsk(a/e/u) itp.)
        if len(city) >= 5:
            stem = city[:-1]
            if tok.startswith(stem) and len(tok) - len(stem) <= 3:
                return True

    return False





def extract_city_from_text(message: str) -> str | None:
    """
    1) Najpierw próbuje dopasować miasto dokładnie / fleksyjnie (city_appears_in_text).
    2) Jeśli się nie uda – próbuje fuzzy matching na pojedynczych tokenach
       (literówki typu 'Krakowiee', 'Wrszawie').
    """
    # 1) klasyczne dopasowanie po pełnej liście miast
    for name in cities_df["city"]:
        if city_appears_in_text(message, str(name)):
            return str(name)

    # 2) fuzzy na tokenach – łapie literówki
    tokens = re.findall(r"[a-zA-ZąćęłńóśźżĄĆĘŁŃÓŚŹŻ]+", message)
    candidates = []
    for tok in tokens:
        c = fuzzy_city_from_token(tok)
        if c:
            candidates.append(c)

    if not candidates:
        return None

    # Na start bierzemy po prostu pierwszego kandydata.
    # Później można rozwijać logikę (liczba wystąpień itp.).
    return candidates[0]


def clamp7(x: int) -> int:
    return max(-7, min(7, x))


# -------------------------------
# Mapowanie słów dni (do parsera zakresów wykresu)
# -------------------------------
DAY_WORDS = {
    "przedwczoraj": -2,
    "wczoraj": -1,
    "dzis": 0,
    "dziś": 0,
    "dzisiaj": 0,
    "jutro": 1,
    "pojutrze": 2,
}

def parse_plot_request(text: str) -> tuple[bool, int, int]:
    """
    Zwraca (is_plot, start_off, end_off).
    Obsługuje m.in.:
      - 'wykres najbliższe 3 dni'  -> (0, +3)
      - 'wykres ostatnie 5 dni'    -> (-5, 0)
      - 'wykres od wczoraj do jutra' -> (-1, +1)
      - 'wykres od wczoraj do najbliższych 3 dni' -> (-1, +3)
      - 'wykres -3..+4'            -> (-3, +4)
    """
    t = text.lower().strip()
    if "wykres" not in t:
        return (False, 0, 0)

    # Słowa-klucze dni
    DAY_WORDS = {
        "przedwczoraj": -2,
        "wczoraj": -1,
        "dzis": 0,
        "dziś": 0,
        "dzisiaj": 0,
        "jutro": 1,
        "pojutrze": 2,
    }

    # ✅ TYLKO JEDNA wersja funkcji pomocniczej parse_side()
    def parse_side(side: str) -> int | None:
        side = side.strip()
        # dopasowanie pojedynczych słów
        for k, v in DAY_WORDS.items():
            if k in side:
                return v

        # „za X dni”
        m1 = re.search(r"za\s+(\d+)\s+dni", side)
        if m1:
            return clamp7(int(m1.group(1)))

        # „X dni temu”
        m2 = re.search(r"(\d+)\s+dni temu", side)
        if m2:
            return clamp7(-int(m2.group(1)))

        # „najbliższe / najbliższych X dni”
        m3 = re.search(r"(najblizsze|najbliższe|najblizszych|najbliższych)\s+(\d+)\s+dni", side)
        if m3:
            return clamp7(int(m3.group(2)))

        # liczba sama w sobie
        m4 = re.search(r"([\-–+]?\d+)", side)
        if m4:
            return clamp7(int(m4.group(1).replace("–", "-")))

        return None

    # 0) Proste przypadki
    if "wykres jutro" in t:
        return (True, 0, 1)
    if "wykres wczoraj" in t:
        return (True, -1, 0)
    if "wykres pojutrze" in t:
        return (True, 1, 2)
    if "wykres dzis" in t or "wykres dziś" in t or "wykres dzisiaj" in t:
        return (True, -1, 1)

    # 1) Ostatnie / najbliższe X dni
    m_last = re.search(r"(?:z\s+)?ostatni(?:e|ch)?\s+(\d+)\s+dni", t)
    if m_last:
        n = clamp7(int(m_last.group(1)))
        return (True, -n, 0)
    m_next = re.search(r"(najbliższe|najblizsze|najbliższych|najblizszych)\s+(\d+)\s+dni", t)
    if m_next:
        n = clamp7(int(m_next.group(2)))
        return (True, 0, n)

    # 2) Od X do Y — np. „od wczoraj do jutra”, „od -3 do +4”, „od 3 dni temu do jutra”
    m_range = re.search(
        r"od\s+([a-ząćęłńóśźż0-9\+\- ]+?)\s+do\s+([a-ząćęłńóśźż0-9\+\- ]+?)(?:\s+w\s+[a-ząćęłńóśźż\-]+)?$",
        t
    )
    if m_range:
        a_raw = m_range.group(1)
        b_raw = m_range.group(2)
        a_clean = a_raw.strip()
        b_clean = b_raw.strip()

        # ✅ użycie istniejącej parse_side()
        a = parse_side(a_clean)
        b = parse_side(b_clean)

        if a is not None and b is not None:
            if a > b:
                a, b = b, a
            return (True, a, b)

    # 2b) „od X” bez „do ...”
    m_from = re.search(r"od\s+([a-ząćęłńóśźż0-9\+\- ]+)", t)
    if m_from and "do" not in t:
        a_raw = m_from.group(1)
        a = parse_side(a_raw)
        if a is not None:
            return (True, a, 0)

    # 3) Zapis -3..+4
    m_dots = re.search(r"([\-–]?\d+)\s*[\.\-–…]+\s*(\+?\-?\d+)", t)
    if m_dots:
        a = clamp7(int(m_dots.group(1).replace("–", "-")))
        b = clamp7(int(m_dots.group(2).replace("–", "-")))
        if a > b:
            a, b = b, a
        return (True, a, b)

    # 4) Za X dni / X dni temu
    m_in = re.search(r"za\s+(\d+)\s+dni", t)
    if m_in:
        n = clamp7(int(m_in.group(1)))
        return (True, 0, n)

    m_ago = re.search(r"(\d+)\s+dni temu", t)
    if m_ago:
        n = clamp7(int(m_ago.group(1)))
        return (True, -n, 0)

    # fallback
    return (False, 0, 0)




def run_quick_query(query_type, last_city_state, chatbot):
    if not last_city_state:
        return (
            chatbot + [{"role": "assistant", "content": "❗ Najpierw zapytaj o konkretne miasto, np. *'Dziś w Krakowie'*."}],
            gr.update(value=""),
            last_city_state,
            False,
            False,
            gr.update(visible=False),
            gr.update(visible=False),
        )

    queries = {
        "today": f"Dziś w {last_city_state}",
        "tomorrow": f"Jutro w {last_city_state}",
        "last3": f"Wykres z ostatnich 3 dni w {last_city_state}",
        "next3": f"Wykres na najbliższe 3 dni w {last_city_state}",
    }
    message = queries.get(query_type, "")
    return respond(message, chatbot, last_city_state, False, False)



# -------------------------------
# PORÓWNANIE MIAST – tekst + wykres słupkowy
# -------------------------------
COMPARE_KEYWORDS = [
    "porównaj", "porownaj", "porównanie", "porownanie",
    "zestaw", "różnica", "roznica", "na tle", "a jak w", "jak wypada", "vs", "versus"
]

def detect_compare_query(text: str) -> bool:
    """Sprawdza, czy zapytanie dotyczy porównania miast."""
    t = text.lower()
    return any(k in t for k in COMPARE_KEYWORDS)

def extract_multiple_cities_from_text(message: str, max_n: int = 10) -> list[str]:
    """Wyciąga do 10 nazw miast z tekstu."""
    tokens = re.findall(r"[a-zA-ZąćęłńóśźżĄĆĘŁŃÓŚŹŻ]+", message)
    found = []
    for tok in tokens:
        c = fuzzy_city_from_token(tok)
        if c and c not in found:
            found.append(c)
        if len(found) >= max_n:
            break
    return found


def compare_pm25_between_cities(cities: list[str], offset: int = 0) -> tuple[str, go.Figure]:
    """Porównuje maks. 4 miasta dla danego dnia (offset)."""
    rows = []
    for city in cities:
        res = predict_pm25_for_city_and_offset(city, offset)
        if res.get("success"):
            val = res["pm25_pred"]
            q, color = _quality_band(val)
            rows.append((city, val, q, color))
    if not rows:
        return "Nie udało się uzyskać danych dla wskazanych miast.", go.Figure()

    # Sortowanie malejąco po PM2.5
    rows.sort(key=lambda x: x[1], reverse=True)

    # Tabela tekstowa (Markdown)
    text = "### 📊 Porównanie stężeń PM₂.₅\n\n"
    text += f"Prognoza dla dnia **{(datetime.date.today() + datetime.timedelta(days=offset)).isoformat()}**.\n\n"
    text += "| Miasto | PM₂.₅ [µg/m³] | Jakość powietrza |\n|:--|--:|:--|\n"
    for city, val, q, _ in rows:
        text += f"| **{city}** | {val:.1f} | {q} |\n"

    # Wykres słupkowy
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[r[0] for r in rows],
        y=[r[1] for r in rows],
        marker_color=[r[3] for r in rows],
        text=[r[2] for r in rows],
        textposition="outside"
    ))
    fig.update_layout(
        title=f"Porównanie PM₂.₅ — {len(rows)} miasta",
        xaxis_title="Miasto",
        yaxis_title="PM₂.₅ [µg/m³]",
        template="plotly_white",
        height=400
    )
    return text, fig

def detect_add_remove_city(text: str) -> tuple[str, list[str]]:
    """
    Rozpoznaje, czy użytkownik chce dodać lub usunąć miasto z aktualnego zestawienia.
    Zwraca: ("add"|"remove"|None, [lista miast])
    """
    t = text.lower()
    action = None
    if any(w in t for w in ["dodaj", "dodaj do", "dodaj jeszcze", "dołóż", "dodac"]):
        action = "add"
    elif any(w in t for w in ["usuń", "usun", "wyrzuć", "wyrzuc", "usuń z", "usuń miasto"]):
        action = "remove"
    else:
        return None, []

    cities = extract_multiple_cities_from_text(text)
    return action, cities


# -------------------------------
# OBSŁUGA WOJEWÓDZTW
# -------------------------------

VOIVODESHIPS = [
    "dolnośląskie", "kujawsko-pomorskie", "lubelskie", "lubuskie",
    "łódzkie", "małopolskie", "mazowieckie", "opolskie", "podkarpackie",
    "podlaskie", "pomorskie", "śląskie", "świętokrzyskie",
    "warmińsko-mazurskie", "wielkopolskie", "zachodniopomorskie"
]

def extract_voivodeships_from_text(text: str) -> list[str]:
    """
    Znajduje nazwy województw w tekście użytkownika,
    rozpoznając także formy odmienione (np. 'w podlaskim' -> 'podlaskie').
    """
    t = text.lower()

    # mapowanie odmian -> forma podstawowa
    VOIVOD_FORMS = {
        "dolnośląsk": "dolnośląskie",
        "kujawsko-pomorsk": "kujawsko-pomorskie",
        "lubelsk": "lubelskie",
        "lubusk": "lubuskie",
        "łódzk": "łódzkie",
        "lodzk": "łódzkie",
        "małopolsk": "małopolskie",
        "malopolsk": "małopolskie",
        "mazowieck": "mazowieckie",
        "opolsk": "opolskie",
        "podkarpack": "podkarpackie",
        "podlask": "podlaskie",
        "pomorsk": "pomorskie",
        "śląsk": "śląskie",
        "slask": "śląskie",
        "świętokrzysk": "świętokrzyskie",
        "swietokrzysk": "świętokrzyskie",
        "warmińsko-mazursk": "warmińsko-mazurskie",
        "warminsko-mazursk": "warmińsko-mazurskie",
        "wielkopolsk": "wielkopolskie",
        "zachodniopomorsk": "zachodniopomorskie",
    }

    found = []
    for stem, base in VOIVOD_FORMS.items():
        if stem in t:
            found.append(base)

    return found


def get_avg_pm25_for_voivodeship(voivodeship: str, offset: int = 0):
    """Średnie PM2.5 dla danego województwa"""
    subset = cities_df[cities_df["województwo"].str.lower() == voivodeship.lower()]
    if subset.empty:
        return f"Nie mam danych dla województwa **{voivodeship}**.", go.Figure()

    vals = []
    for city in subset["city"].tolist():
        res = predict_pm25_for_city_and_offset(city, offset)
        if res.get("success"):
            vals.append(res["pm25_pred"])
    if not vals:
        return f"Brak danych prognozy dla województwa **{voivodeship}**.", go.Figure()

    avg_val = np.mean(vals)
    quality, color = _quality_band(avg_val)
    date = (datetime.date.today() + datetime.timedelta(days=offset)).isoformat()
    text = (
        f"Średnie PM₂.₅ w województwie **{voivodeship.capitalize()}** "
        f"({date}): **{avg_val:.1f} µg/m³** – {quality}."
    )

    # Wykres (miasta w danym województwie)
    df_plot = pd.DataFrame({"city": subset["city"].tolist(), "pm25": vals})
    df_plot = df_plot.sort_values("pm25", ascending=False)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=df_plot["city"],
        y=df_plot["pm25"],
        marker_color=color,
        text=[f"{v:.1f}" for v in df_plot["pm25"]],
        textposition="outside"
    ))
    fig.update_layout(
        title=f"PM₂.₅ w miastach województwa {voivodeship.capitalize()} ({date})",
        xaxis_title="Miasto",
        yaxis_title="PM₂.₅ [µg/m³]",
        template="plotly_white",
        height=400
    )
    return text, fig

def make_voivodeship_ranking(offset: int = 0):
    """Ranking województw według średniego PM2.5"""
    rows = []
    for v in VOIVODESHIPS:
        subset = cities_df[cities_df["województwo"].str.lower() == v]
        vals = []
        for city in subset["city"].tolist():
            res = predict_pm25_for_city_and_offset(city, offset)
            if res.get("success"):
                vals.append(res["pm25_pred"])
        if vals:
            rows.append((v, np.mean(vals)))

    if not rows:
        return "Brak danych do rankingu.", go.Figure()

    df = pd.DataFrame(rows, columns=["województwo", "pm25"]).sort_values("pm25")
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=df["województwo"].str.capitalize(),
        y=df["pm25"],
        marker_color=["#69c779" if v < 25 else "#ffd35e" if v < 50 else "#ff6b6b" for v in df["pm25"]],
        text=[f"{v:.1f}" for v in df["pm25"]],
        textposition="outside"
    ))
    fig.update_layout(
        title=f"Ranking województw ({(datetime.date.today() + datetime.timedelta(days=offset)).isoformat()})",
        xaxis_title="Województwo",
        yaxis_title="Średnie PM₂.₅ [µg/m³]",
        template="plotly_white",
        height=500
    )

    text = "### 🗺️ Ranking województw wg średniego PM₂.₅\n\n"
    text += "| Województwo | Średnie PM₂.₅ |\n|:--|--:|\n"
    for _, row in df.iterrows():
        text += f"| {row['województwo'].capitalize()} | {row['pm25']:.1f} |\n"

    return text, fig



# -------------------------------
# 3) Logika czatu
# ------------------------------


def respond(message, chat_history, last_city_state, offer_pending_state, greet_pending_state, compare_state):
    # Najpierw normalizacja najpopularniejszych literówek słów-kluczy
    message = normalize_keywords_in_text(message)

    msg_norm = message.lower().strip()
    words = msg_norm.split()
    yn = detect_yes_no(message)  # "yes" / "no" / None


    # 0a) Jeśli wiadomość brzmi jak prośba o instrukcję („jak używać”, „instrukcja” itp.)
    #     → od razu zwróć blok pomocy, niezależnie od tego, czy jest tam "elo", "cześć" itd.
    if is_help_like(message):
        chat_history = chat_history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": detect_small_talk("instrukcja")},
        ]
        return (
            chat_history,
            gr.update(value=""),
            last_city_state,
            False,   # offer_pending_state
            False,   # greet_pending_state
            gr.update(visible=False),
            gr.update(visible=False),
            compare_state,
        )


    # -----------------------------
    # 0) Small talk (powitanie / dzięki / pomoc)
    # -----------------------------
    st = detect_small_talk(message)
    is_greeting = st is not None and isinstance(st, str) and st.startswith("Hej!")

    # --- WYKRYWANIE PORÓWNANIA / DODAWANIA / USUWANIA MIAST ---
    if detect_compare_query(message):
        cities = extract_multiple_cities_from_text(message)
        if len(cities) >= 2:
            compare_state_value = cities
        else:
            compare_state_value = []
    else:
        action, cities_mod = detect_add_remove_city(message)
        compare_state_value = compare_state or []

        if action == "add" and cities_mod:
            for c in cities_mod:
                if c not in compare_state_value and len(compare_state_value) < 10:
                    compare_state_value.append(c)
        elif action == "remove" and cities_mod:
            compare_state_value = [c for c in compare_state_value if c not in cities_mod]

    # Jeśli mamy aktywne zestawienie porównawcze
    if compare_state_value and (detect_compare_query(message) or action in {"add", "remove"}):
        explicit_date = parse_explicit_date(message)
        if explicit_date:
            today = datetime.date.today()
            offset = (explicit_date - today).days
        elif "jutro" in message.lower():
            offset = 1
        elif "pojutrze" in message.lower():
            offset = 2
        elif "wczoraj" in message.lower():
            offset = -1
        elif "dni temu" in message.lower():
            m = re.search(r"(\d+)\s+dni temu", message.lower())
            offset = -int(m.group(1)) if m else 0
        elif "za" in message.lower() and "dni" in message.lower():
            m = re.search(r"za\s+(\d+)\s+dni", message.lower())
            offset = int(m.group(1)) if m else 0
        else:
            offset = 0

        offset = clamp7(offset)
        text, fig = compare_pm25_between_cities(compare_state_value, offset)
        chat_history += [
            {"role": "user", "content": message},
            {"role": "assistant", "content": text},
        ]
        return (
            chat_history,
            gr.update(value=""),
            last_city_state,
            False,
            False,
            gr.update(visible=False),
            gr.update(value=fig, visible=True),
            compare_state_value,
        )



        # --- Jeśli użytkownik ma już zapisane zestawienie i pyta o inny dzień (jutro, wczoraj itd.) ---
    if compare_state and not detect_compare_query(message):
        t = message.lower()
        offset = 0

        # słowa-klucze czasu
        if "jutro" in t:
            offset = 1
        elif "pojutrze" in t:
            offset = 2
        elif "wczoraj" in t:
            offset = -1
        elif "przedwczoraj" in t:
            offset = -2
        elif "dzis" in t or "dziś" in t:
            offset = 0
        elif re.search(r"(\d+)\s+dni temu", t):
            m = re.search(r"(\d+)\s+dni temu", t)
            if m:
                offset = -int(m.group(1))
        elif re.search(r"za\s+(\d+)\s+dni", t):
            m = re.search(r"za\s+(\d+)\s+dni", t)
            if m:
                offset = int(m.group(1))

        offset = clamp7(offset)

        # jeśli rozpoznano przesunięcie – generujemy nowe porównanie
        if any(word in t for word in ["jutro", "wczoraj", "dziś", "dzis", "pojutrze", "za", "dni temu", "przedwczoraj"]):
            text, fig = compare_pm25_between_cities(compare_state, offset)
            chat_history += [
                {"role": "user", "content": message},
                {"role": "assistant", "content": (
                    f"Używam poprzedniego zestawienia miast: {', '.join(compare_state)}.\n\n" + text
                )},
            ]
            return (
                chat_history,
                gr.update(value=""),
                last_city_state,
                False,
                False,
                gr.update(visible=False),
                gr.update(value=fig, visible=True),
                compare_state,
            )

    # --- WYKRYWANIE ZAPYTAŃ O WOJEWÓDZTWA / RANKING ---
    voivs = extract_voivodeships_from_text(message)
    if voivs:
        # wykryj przesunięcie czasu
        offset = 0
        if "jutro" in message.lower(): offset = 1
        elif "pojutrze" in message.lower(): offset = 2
        elif "wczoraj" in message.lower(): offset = -1
        elif re.search(r"za\s+(\d+)\s+dni", message.lower()):
            offset = int(re.search(r"za\s+(\d+)\s+dni", message.lower()).group(1))
        elif re.search(r"(\d+)\s+dni temu", message.lower()):
            offset = -int(re.search(r"(\d+)\s+dni temu", message.lower()).group(1))

        text, fig = get_avg_pm25_for_voivodeship(voivs[0], offset)
        chat_history += [
            {"role": "user", "content": message},
            {"role": "assistant", "content": text},
        ]
        return (
            chat_history,
            gr.update(value=""),
            last_city_state,
            False,
            False,
            gr.update(visible=False),
            gr.update(value=fig, visible=True),
            compare_state,
        )

    if "ranking" in message.lower() and "województw" in message.lower():
        offset = 0
        if "jutro" in message.lower(): offset = 1
        elif "wczoraj" in message.lower(): offset = -1
        text, fig = make_voivodeship_ranking(offset)
        chat_history += [
            {"role": "user", "content": message},
            {"role": "assistant", "content": text},
        ]
        return (
            chat_history,
            gr.update(value=""),
            last_city_state,
            False,
            False,
            gr.update(visible=False),
            gr.update(value=fig, visible=True),
            compare_state,
        )

    
    # Jeśli greeting, ale wiadomość ZAWIERA już realne pytanie → pomiń greeting i przejdź dalej
    has_real_question = any(kw in msg_norm for kw in [
        "pm2.5", "pm25", "pm 2.5", "wykres", "powietrze",
        "zanieczyszczenie", "smog", "jakość", "jakosc",
        "stężenie", "stezenie", "prognoza", "jaki", "jak wygląda"
    ])

    if is_greeting and has_real_question:
        # Nie uruchamiamy greeting-mode, ustawiamy st = None, żeby przejść do normalnej logiki
        st = None
        is_greeting = False


    # 0a) Jeśli JESTEŚMY w trybie greeting (po „siema”) → najpierw obsłuż krótkie TAK/NIE.
    if greet_pending_state:
        has_query_keywords = any(kw in msg_norm for kw in [
            "pm2.5", "pm 2.5", "pm25", "pm 25",
            "wykres",
            "powietrze", "zanieczyszczenie", "smog",
            "jakość powietrza", "jakosc powietrza",
        ])
        is_short_reply = len(words) <= 3 and not has_query_keywords

        if yn == "yes" and is_short_reply:
            help_text = detect_small_talk("instrukcja")
            chat_history = chat_history + [
                {"role": "user", "content": message},
                {"role": "assistant", "content": help_text},
            ]
            return (
                chat_history,
                gr.update(value=""),
                last_city_state,
                offer_pending_state,
                False,                  # wychodzimy z greeting-mode
                gr.update(visible=False),
                gr.update(visible=False),
                compare_state,
            )

        if yn == "no" and is_short_reply:
            chat_history = chat_history + [
                {"role": "user", "content": message},
                {"role": "assistant", "content": "Okej! To o co chcesz zapytać? 🙂"},
            ]
            return (
                chat_history,
                gr.update(value=""),
                last_city_state,
                offer_pending_state,
                False,                  # wychodzimy z greeting-mode
                gr.update(visible=False),
                gr.update(visible=False),
                compare_state,
            )

        # jeśli to już nie jest "tak/nie", traktujemy jako nowe pytanie
        greet_pending_state = False

    # 1) Nowe powitanie (tylko jeśli NIE jesteśmy w greeting-mode)
    if is_greeting and not greet_pending_state:
        has_pm_keywords = any(kw in msg_norm for kw in [
            "pm2.5", "pm 2.5", "pm25", "pm 25",
            "wykres", "prognoz", "stężenie", "stezenie",
            "dzis", "dziś", "wczoraj", "jutro", "ostatnie", "ostatnich",
        ])

        if len(words) <= 4 and not has_pm_keywords:
            chat_history = chat_history + [
                {"role": "user", "content": message},
                {
                    "role": "assistant",
                    "content": (
                        "Hej! 👋 Miło Cię widzieć.\n"
                        "Chcesz żebym opowiedział Ci **co potrafię i jak ze mnie korzystać**?"
                    ),
                },
            ]
            return (
                chat_history,
                gr.update(value=""),
                last_city_state,
                offer_pending_state,
                True,                   # wchodzimy w greeting-mode
                gr.update(visible=False),
                gr.update(visible=False),
                compare_state,
            )
        # greeting + konkretne pytanie → lecimy dalej

    # 1c) Podziękowania – szybka odpowiedź
    if st is not None and isinstance(st, str) and st.startswith("Nie ma sprawy"):
        chat_history = chat_history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": st},
        ]
        return (
            chat_history,
            gr.update(value=""),
            last_city_state,
            False,   # offer_pending_state
            False,   # greet_pending_state
            gr.update(visible=False),
            gr.update(visible=False),
            compare_state,
        )

    # -----------------------------
    # 2) Wiedza o PM2.5 (definicje, normy, zdrowie, "czy X to dużo?")
    # -----------------------------
    info_answer = detect_knowledge_question(message)
    if info_answer is not None:
        chat_history = chat_history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": info_answer},
        ]
        return (
            chat_history,
            gr.update(value=""),
            last_city_state,
            offer_pending_state,
            False,
            gr.update(visible=False),
            gr.update(visible=False),
            compare_state,
        )

    # -----------------------------
    # 3) YES/NO dla oferty wykresu – tylko bardzo krótkie odpowiedzi
    # -----------------------------
    short_reply_for_offer = (
        len(words) <= 3
        and "wykres" not in msg_norm
        and "pm" not in msg_norm
        and "powietrze" not in msg_norm
        and "zanieczyszczenie" not in msg_norm
        and "smog" not in msg_norm
    )

    if short_reply_for_offer and yn == "yes" and offer_pending_state and last_city_state:
        df = make_forecast_series(last_city_state, -7, +7)
        if df.empty:
            reply = f"Próbowałem przygotować wykres dla **{last_city_state}**, ale nie mam danych."
            chat_history += [
                {"role": "user", "content": message},
                {"role": "assistant", "content": reply},
            ]
            return (
                chat_history,
                gr.update(value=""),
                last_city_state,
                False,
                False,
                gr.update(visible=False),
                gr.update(visible=False),
                compare_state,
            )

        fig = plot_forecast_interactive(df, last_city_state)
        rng = format_range_human(-7, 7)
        reply = f"Gotowe! 📈 Oto wykres PM₂.₅ dla **{last_city_state}** {rng}."
        chat_history += [
            {"role": "user", "content": message},
            {"role": "assistant", "content": reply},
        ]
        return (
            chat_history,
            gr.update(value=""),
            last_city_state,
            False,
            False,
            gr.update(visible=False),
            gr.update(value=fig, visible=True),
            compare_state,
        )

    if short_reply_for_offer and yn == "no" and offer_pending_state:
        reply = (
            f"Jasne — bez wykresu. Jeśli kiedyś będziesz chciał zobaczyć "
            f"zmiany PM₂.₅ dla miasta **{last_city_state}**, po prostu daj znać."
        )
        chat_history += [
            {"role": "user", "content": message},
            {"role": "assistant", "content": reply},
        ]
        return (
            chat_history,
            gr.update(value=""),
            last_city_state,
            False,
            False,
            gr.update(visible=False),
            gr.update(visible=False),
            compare_state,
        )

    # ============================================================
    # 4) Analiza zapytania (miasto + zakres czasowy / wykres / konkretna data)
    # ============================================================

    # 4.1 Konkretny dzień (data kalendarzowa)
    explicit_date = parse_explicit_date(message)
    explicit_offset = None
    if explicit_date is not None:
        today = datetime.date.today()
        explicit_offset = (explicit_date - today).days

    # 4.2 „ostatnie / ostatnich X dni” (bez słowa „wykres”) → zakres wielodniowy
    multi_days = None
    m_multi = re.search(
        r"(?:przez\s+)?(?:z\s+)?ostatni(?:e|ch|ego)?\s+(\d+)\s+dni",
        msg_norm
    )
    if m_multi:
        multi_days = clamp7(int(m_multi.group(1)))  # max 7


    # 4.2a „na najbliższe X dni / kolejne X dni” (bez słowa „wykres”)
    future_days = None
    m_future = re.search(
        r"(?:na\s+)?(najblizsze|najbliższe|najblizszych|najbliższych|kolejne|nastepne|następne)\s+(\d+)\s+dni",
        msg_norm
    )
    if m_future:
        future_days = clamp7(int(m_future.group(2)))  # max 7

    # 4.3 Czy użytkownik prosi o wykres (z użyciem słowa „wykres”)?
    is_plot, start_off, end_off = parse_plot_request(message)
    
    # 🆕 [PATCH] Wykresy dla konkretnych dat lub zakresów dat
    # Jeśli użytkownik podał konkretne daty kalendarzowe (np. "wykres 10.12.2025" albo "od 10.12.2025 do 12.12.2025")
    m_date_range = re.search(
        r"od\s+(\d{1,2}[.\-/]\d{1,2}(?:[.\-/]\d{4})?)\s+do\s+(\d{1,2}[.\-/]\d{1,2}(?:[.\-/]\d{4})?)",
        message
    )
    if "wykres" in message.lower() and m_date_range:
        date_a = parse_explicit_date(m_date_range.group(1))
        date_b = parse_explicit_date(m_date_range.group(2))
        if date_a and date_b:
            today = datetime.date.today()
            start_off = (date_a - today).days
            end_off = (date_b - today).days
            # sprawdzamy, czy w zakresie modelu
            if start_off < -7 or end_off > 7:
                reply = (
                    "Prognozuję tylko dla okresu **7 dni wstecz i 7 dni w przód**.\n"
                    f"Podany zakres: **{date_a} – {date_b}** wykracza poza ten przedział."
                )
                chat_history += [
                    {"role": "user", "content": message},
                    {"role": "assistant", "content": reply},
                ]
                return (
                    chat_history,
                    gr.update(value=""),
                    last_city_state,
                    False,
                    False,
                    gr.update(visible=False),
                    gr.update(visible=False),
                    compare_state,
                )
            is_plot = True

    # pojedyncza data, np. "wykres 11.12.2025"
    if "wykres" in message.lower() and not m_date_range:
        m_single = re.search(r"(\d{1,2}[.\-/]\d{1,2}(?:[.\-/]\d{4})?)", message)
        if m_single:
            date_single = parse_explicit_date(m_single.group(1))
            if date_single:
                today = datetime.date.today()
                off = (date_single - today).days
                if -7 <= off <= 7:
                    is_plot = True
                    start_off = end_off = off
                else:
                    reply = (
                        "Prognozuję tylko w zakresie **7 dni wstecz i 7 dni w przód**.\n"
                        f"Data **{date_single}** wypada poza tym zakresem."
                    )
                    chat_history += [
                        {"role": "user", "content": message},
                        {"role": "assistant", "content": reply},
                    ]
                    return (
                        chat_history,
                        gr.update(value=""),
                        last_city_state,
                        False,
                        False,
                        gr.update(visible=False),
                        gr.update(visible=False),
                        compare_state,
                    )


    # --- TRWAŁA POPRAWKA: zachowaj faktyczny zakres wykresu ---
    # Jeśli parser faktycznie rozpoznał zakres (różny od domyślnego 0..0), to zostaw.
    # Jeśli nie rozpoznał nic konkretnego (0,0) → wtedy dopiero fallback na pełny zakres.
    if not is_plot:
        start_off, end_off = 0, 0
    elif start_off == 0 and end_off == 0:
        start_off, end_off = -7, 7  # brak rozpoznania → pełen zakres
    else:
        # nic nie zmieniamy – parser ustawił poprawne wartości (np. -1..+1)
        pass



    # 4.2b „trend” bez słowa „wykres” → potraktuj jako „ostatnich 7 dni”
    if "trend" in msg_norm and multi_days is None and not is_plot:
        multi_days = 7

    # 4.3a Surowe sprawdzenie "X dni temu" / "za X dni" PRZED interpret_question.
    # Jeśli użytkownik pyta np. "8 dni temu" albo "za 10 dni" (pojedynczy dzień),
    # a to wychodzi poza zakres ±7, to od razu odpowiadamy, zamiast ciągnąć backend.

    if explicit_offset is None and multi_days is None and future_days is None and not is_plot:
        raw_n = None
        direction_label = None  # do tekstu odpowiedzi

        m_past_raw = re.search(r"(\d+)\s+dni temu", msg_norm)
        m_future_raw = re.search(r"za\s+(\d+)\s+dni", msg_norm)

        if m_past_raw:
            raw_n = int(m_past_raw.group(1))
            direction_label = "dni temu"
        elif m_future_raw:
            raw_n = int(m_future_raw.group(1))
            direction_label = "dni do przodu"

        if raw_n is not None and raw_n > 7:
            today = datetime.date.today()
            min_date = (today + datetime.timedelta(days=-7)).isoformat()
            max_date = (today + datetime.timedelta(days=7)).isoformat()

            reply = (
                "Prognozuję stężenie PM₂.₅ tylko w zakresie **7 dni wstecz i 7 dni w przód**.\n"
                f"Twoje pytanie dotyczy **{raw_n} {direction_label}**, co wypada poza tym zakresem.\n\n"
                f"Mogę odpowiedzieć na pytania dla dni pomiędzy **{min_date}** a **{max_date}**, "
                "albo w formie: *„7 dni temu”, „za 7 dni”, „3 dni temu”, „jutro”*."
            )

            chat_history += [
                {"role": "user", "content": message},
                {"role": "assistant", "content": reply},
            ]
            return (
                chat_history,
                gr.update(value=""),
                last_city_state,
                False,
                False,
                gr.update(visible=False),
                gr.update(visible=False),
                compare_state,
            )


    # 4.4 Interpretacja pytania przez backend (miasto + względny offset typu „jutro”)
    info = interpret_question(message)
    city_nlp = info.get("city")
    nlp_offset = info.get("day_offset", 0)  # nazwa pomocnicza
    off = nlp_offset

    
    
    # 4.5 Wybór miasta:
    #  - jeśli interpret_question zwróciło miasto:
    #       * jeśli jest wielowyrazowe (np. "Nowy Sącz") → ufamy mu od razu
    #       * jeśli jednowyrazowe → dodatkowo sprawdzamy, czy realnie występuje w tekście
    #  - inaczej, jeśli mamy last_city_state → używamy miasta z kontekstu
    if city_nlp:
        city_nlp_stripped = city_nlp.strip()
        if " " in city_nlp_stripped:
            # np. "Nowy Sącz", "Bielsko-Biała" – ufamy NLP
            city = city_nlp_stripped
        elif city_appears_in_text(message, city_nlp_stripped):
            city = city_nlp_stripped
        elif last_city_state:
            city = last_city_state
        else:
            city = None
    elif last_city_state:
        city = last_city_state
    else:
        city = None


    # Przy poleceniach wykresu na wszelki wypadek spróbuj jeszcze last_city_state
    if is_plot and not city:
        city = last_city_state

    if not city:
        # Czy wiadomość jest kompletnie niezrozumiała lub nie zawiera słów kluczowych?
        no_keywords = not any(kw in msg_norm for kw in [
            "pm", "powietrze", "smog", "zanieczyszczenie", "wykres",
            "województw", "wojewodztw", "ranking", "porównaj", "porownaj",
            "województwo", "wojewodztwo", "miasto", "miasta"
        ])

        if no_keywords:
            reply = (
                "🤔 Nie do końca rozumiem, o co chodzi. "
                "Spróbuj proszę sformułować pytanie inaczej — "
                "np. *„Jakie jest dziś PM2.5 w Krakowie?”* albo "
                "*„Pokaż mi ranking województw.”*"
            )
        else:
            reply = (
                "Nie udało się rozpoznać miasta ani kontekstu pytania. "
                "Spróbuj np.: *„wykres z ostatnich 3 dni w Krakowie”* albo "
                "*„Jakie będzie jutro PM2.5 w Zamościu?”*"
            )

        chat_history += [
            {"role": "user", "content": message},
            {"role": "assistant", "content": reply},
        ]
        return (
            chat_history,
            gr.update(value=""),
            last_city_state,
            False,
            False,
            gr.update(visible=False),
            gr.update(visible=False),
            compare_state,
        )


    # ---------------- WIELO DNI: „ostatnie 3 dni” (bez słowa „wykres”) ----------------
    if multi_days is not None and not is_plot:
        n = multi_days
        start_off = -n
        end_off = 0
        df = make_forecast_series(city, start_off, end_off)
        if df.empty:
            reply = (
                f"Próbowałem pobrać dane PM₂.₅ dla **{city}** z ostatnich {n} dni, "
                "ale nie mam kompletnych danych."
            )
            chat_history += [
                {"role": "user", "content": message},
                {"role": "assistant", "content": reply},
            ]
            return (
                chat_history,
                gr.update(value=""),
                city,
                False,
                False,
                gr.update(visible=False),
                gr.update(visible=False),
                compare_state,
            )

        # Tekstowe podsumowanie każdego dnia
        lines = []
        for _, row in df.iterrows():
            date_str = row["date"]
            v = row["pm25"]
            q, _c = _quality_band(v)
            off_i = int(row["day_offset"])
            if off_i == 0:
                label = "dzisiaj"
            elif off_i == -1:
                label = "wczoraj"
            else:
                label = f"{abs(off_i)} dni temu"
            lines.append(f"- {label} ({date_str}): **{v:.1f} µg/m³** – {q}")

        header = (
            f"Oto jak wyglądało prognozowane stężenie PM₂.₅ w **{city}** "
            f"z ostatnich {n} dni:"
        )
        reply = header + "\n\n" + "\n".join(lines) + "\n\n"
        reply += "Dodatkowo poniżej pokazuję wykres z tego okresu. 📈"

        fig = plot_forecast_interactive(df, city)

        chat_history += [
            {"role": "user", "content": message},
            {"role": "assistant", "content": reply},
        ]
        return (
            chat_history,
            gr.update(value=""),
            city,                 # aktualizujemy kontekst miasta
            False,                # nie proponujemy osobno wykresu – już go pokazaliśmy
            False,
            gr.update(visible=False),
            gr.update(value=fig, visible=True),
            compare_state,
        )

    # ---------------- WIELO DNI: „na najbliższe 3 dni” (bez słowa „wykres”) ----------------
    if future_days is not None and not is_plot:
        n = future_days
        start_off = 0
        end_off = n  # spójne z parse_plot_request (0..n)

        df = make_forecast_series(city, start_off, end_off)
        if df.empty:
            reply = (
                f"Próbowałem pobrać prognozę PM₂.₅ dla **{city}** na najbliższe {n} dni, "
                "ale nie mam kompletnych danych."
            )
            chat_history += [
                {"role": "user", "content": message},
                {"role": "assistant", "content": reply},
            ]
            return (
                chat_history,
                gr.update(value=""),
                city,
                False,
                False,
                gr.update(visible=False),
                gr.update(visible=False),
                compare_state
            )

        # Tekstowe podsumowanie każdego dnia do przodu
        lines = []
        for _, row in df.iterrows():
            date_str = row["date"]
            v = row["pm25"]
            q, _c = _quality_band(v)
            off_i = int(row["day_offset"])
            if off_i == 0:
                label = "dzisiaj"
            elif off_i == 1:
                label = "jutro"
            else:
                label = f"za {off_i} dni"
            lines.append(f"- {label} ({date_str}): **{v:.1f} µg/m³** – {q}")

        header = (
            f"Oto prognozowane stężenie PM₂.₅ w **{city}** "
            f"na najbliższe {n} dni:"
        )
        reply = header + "\n\n" + "\n".join(lines) + "\n\n"
        reply += "Dodatkowo poniżej pokazuję wykres z tego okresu. 📈"

        fig = plot_forecast_interactive(df, city)

        chat_history += [
            {"role": "user", "content": message},
            {"role": "assistant", "content": reply},
        ]
        return (
            chat_history,
            gr.update(value=""),
            city,                 # aktualizujemy kontekst miasta
            False,                # nie proponujemy osobno wykresu – już jest
            False,
            gr.update(visible=False),
            gr.update(value=fig, visible=True),
            compare_state,
        )


    # ---------------- WYKRES (z użyciem słowa „wykres”) ----------------
    if is_plot:
        df = make_forecast_series(city, start_off, end_off)
        if df.empty:
            reply = f"Nie mogę zbudować wykresu dla **{city}** (brak danych)."
            chat_history += [
                {"role": "user", "content": message},
                {"role": "assistant", "content": reply},
            ]
            return (
                chat_history,
                gr.update(value=""),
                city,
                False,
                False,
                gr.update(visible=False),
                gr.update(visible=False),
                compare_state,
            )

        fig = plot_forecast_interactive(df, city)
        rng = format_range_human(start_off, end_off)
        reply = f"Gotowe! 📈 Interaktywny wykres PM₂.₅ dla miasta **{city}** {rng}."

        chat_history += [
            {"role": "user", "content": message},
            {"role": "assistant", "content": reply},
        ]
        return (
            chat_history,
            gr.update(value=""),
            city,
            False,   # offer_pending_state
            False,   # greet_pending_state
            gr.update(visible=False),
            gr.update(value=fig, visible=True),
            compare_state,
        )

    # --- jeśli użytkownik podał konkretną datę spoza zakresu (np. 07.04) ---
    if explicit_offset is not None and (explicit_offset < -7 or explicit_offset > 7):
        today = datetime.date.today()
        min_date = (today + datetime.timedelta(days=-7)).isoformat()
        max_date = (today + datetime.timedelta(days=7)).isoformat()
        reply = (
            "Prognozuję stężenie PM₂.₅ tylko w zakresie **7 dni wstecz i 7 dni w przód**.\n"
            f"Data **{explicit_date.isoformat()}** wypada poza tym zakresem.\n\n"
            f"Mogę przygotować wykres tylko dla dat między **{min_date}** a **{max_date}**."
        )
        chat_history += [
            {"role": "user", "content": message},
            {"role": "assistant", "content": reply},
        ]
        return (
            chat_history,
            gr.update(value=""),
            last_city_state,
            False,
            False,
            gr.update(visible=False),
            gr.update(visible=False),
            compare_state,
        )


    # ---------------- POJEDYNCZY DZIEŃ (bez wykresu) ----------------

    # 1) Jeśli mamy konkretną datę i nie ma trybu wielodniowego ani wykresu,
    #    to nadpisujemy offset na podstawie tej daty.
    if explicit_offset is not None and multi_days is None and future_days is None and not is_plot:
        off = explicit_offset

        # 1a) jeśli ta data jest poza zakresem modelu (-7..+7) → komunikat i koniec
        if off < -7 or off > 7:
            today = datetime.date.today()
            min_date = (today + datetime.timedelta(days=-7)).isoformat()
            max_date = (today + datetime.timedelta(days=7)).isoformat()
            reply = (
                "Prognozuję stężenie PM₂.₅ tylko w zakresie **7 dni wstecz i 7 dni w przód**.\n"
                f"Data **{explicit_date.isoformat()}** wypada poza tym zakresem.\n\n"
                f"Mogę odpowiedzieć na pytania dla dat między **{min_date}** a **{max_date}**, "
                "albo w formie: *„3 dni temu”, „jutro”, „za 2 dni”*."
            )
            chat_history += [
                {"role": "user", "content": message},
                {"role": "assistant", "content": reply},
            ]
            return (
                chat_history,
                gr.update(value=""),
                last_city_state,   # nie zmieniamy miasta kontekstowego
                False,
                False,
                gr.update(visible=False),
                gr.update(visible=False),
                compare_state,
            )

    # 2) Data/offset OK → zwykła prognoza jednego dnia
    res = predict_pm25_for_city_and_offset(city, off)
    reply = res["text"] if res.get("success") else res.get("message", "Coś poszło nie tak.")
    reply += (
        f"\n\nJeśli chcesz, mogę przygotować wykres pokazujący zmiany PM₂.₅ dla **{city}** "
        "z ostatnich 7 dni oraz prognozę na najbliższy tydzień."
    )
    chat_history += [
        {"role": "user", "content": message},
        {"role": "assistant", "content": reply},
    ]
    return (
        chat_history,
        gr.update(value=""),
        city,                 # aktualizujemy kontekst miasta
        True,                 # offer_pending_state – można odpowiedzieć "tak/nie"
        False,                # greet_pending_state
        gr.update(visible=True),
        gr.update(visible=False),
        compare_state,
    )




def show_plot(last_city_state):
    if not last_city_state:
        return gr.update(visible=False)
    df = make_forecast_series(last_city_state, -7, 7)
    if df.empty:
        return gr.update(visible=False)
    fig = plot_forecast_interactive(df, last_city_state)
    return gr.update(value=fig, visible=True)


# -------------------------------
# MAPY: 1) markery miast, 
# -------------------------------
# --- CACHE PREDYKCJI DLA MAP ---
from functools import lru_cache

@lru_cache(maxsize=50000)
def cached_predict_pm25_for_latlon_offset(lat: float, lon: float, day_offset: int) -> float | None:
    # zaokrąglamy do 0.1°, żeby łączyć bliskie punkty (mniej requestów)
    lat_r = round(float(lat), 1)
    lon_r = round(float(lon), 1)
    return predict_pm25_for_latlon_offset(lat_r, lon_r, day_offset)


from pm25_backend import (
    predict_pm25_for_latlon_offset,
    poland_grid,
    # już masz: interpret_question, predict_pm25_for_city_and_offset
)

def _pm25_color(v: float) -> str:
    # spójne z jakością z backendu (progi 12/25/50/75)
    if v is None: return "#999999"
    if v <= 12:  return "#2ecc71"
    if v <= 25:  return "#9bd36a"
    if v <= 50:  return "#ffd35e"
    if v <= 75:  return "#ff9b5e"
    return "#ff6b6b"

def _pm25_quality(v: float) -> str:
    if v is None: return "brak danych"
    if v <= 12:  return "bardzo dobra"
    if v <= 25:  return "dobra"
    if v <= 50:  return "umiarkowana"
    if v <= 75:  return "zła"
    return "bardzo zła"

def build_city_markers_map(cities_df: pd.DataFrame, day_offset: int, limit: int | None = 200) -> str:
    # środek PL
    m = folium.Map(location=[52.1, 19.4], zoom_start=6, control_scale=True, tiles="cartodbpositron")

    # legenda progów
    cmap = bcm.StepColormap(
        colors=["#2ecc71","#9bd36a","#ffd35e","#ff9b5e","#ff6b6b"],
        index=[0, 12, 25, 50, 75, 120],
        vmin=0, vmax=120, caption="PM₂.₅ [µg/m³] — progi jakości"
    )
    cmap.add_to(m)

    # KLASTRY — klikalne grupowanie
    cluster = MarkerCluster(name="Miasta").add_to(m)

    # sampling (szybciej przy dużej liczbie miast)
    df = cities_df.copy()
    if limit is not None:
        df = df.sample(min(limit, len(df)), random_state=42)

    for _, row in df.iterrows():
        city = row["city"]
        lat, lon = float(row["lat"]), float(row["lon"])
        val = cached_predict_pm25_for_latlon_offset(lat, lon, day_offset)
        color = _pm25_color(val)
        qual  = _pm25_quality(val)

        if val is not None:
            txt = (f"<div style='font-family:system-ui,Segoe UI,Roboto; font-size:13px;'>"
                   f"<b style='font-size:14px;'>{city}</b><br>"
                   f"PM₂.₅: <b>{val:.1f} µg/m³</b><br>"
                   f"Jakość: <b>{qual}</b></div>")
        else:
            txt = (f"<div style='font-family:system-ui,Segoe UI,Roboto; font-size:13px;'>"
                   f"<b style='font-size:14px;'>{city}</b><br>"
                   f"Brak danych</div>")

        folium.CircleMarker(
            location=[lat, lon],
            radius=6,
            color=color,
            fill=True, fill_opacity=0.95, weight=1,
            popup=folium.Popup(txt, max_width=260)
        ).add_to(cluster)

    folium.LayerControl(collapsed=True).add_to(m)
    return m._repr_html_()


def build_pm_raster_map(day_offset: int, nx: int = 40, ny: int = 40,
                        lat_min: float = 49.0, lat_max: float = 55.0,
                        lon_min: float = 14.0, lon_max: float = 24.2,
                        alpha: float = 0.55) -> str:
    """
    Szybka mapa „rasterowa” PM2.5: kolorowane prostokąty komórek siatki.
    nx, ny – liczba komórek w poziomie i pionie (40x40 ≈ 1600 prostokątów).
    """
    m = folium.Map(location=[52.1, 19.4], zoom_start=6, control_scale=True, tiles="cartodbpositron")

    # kolormap (te same progi jakości)
    cmap = bcm.StepColormap(
        colors=["#2ecc71","#9bd36a","#ffd35e","#ff9b5e","#ff6b6b"],
        index=[0, 12, 25, 50, 75, 120], vmin=0, vmax=120,
        caption="PM₂.₅ [µg/m³] — progi jakości"
    )
    cmap.add_to(m)

    # rozmiar komórki
    dlat = (lat_max - lat_min) / ny
    dlon = (lon_max - lon_min) / nx

    for iy in range(ny):
        for ix in range(nx):
            lat0 = lat_min + iy * dlat
            lon0 = lon_min + ix * dlon
            lat1 = lat0 + dlat
            lon1 = lon0 + dlon
            # środek komórki
            lat_c = (lat0 + lat1) / 2
            lon_c = (lon0 + lon1) / 2

            val = cached_predict_pm25_for_latlon_offset(lat_c, lon_c, day_offset)
            if val is None:
                continue
            val_clip = float(max(0.0, min(120.0, val)))
            color = cmap(val_clip)

            # półprzezroczysty prostokąt z popupem
            folium.Rectangle(
                bounds=[[lat0, lon0], [lat1, lon1]],
                color=None, weight=0,
                fill=True, fill_color=color, fill_opacity=alpha,
                popup=folium.Popup(f"PM₂.₅: <b>{val_clip:.1f}</b> µg/m³", max_width=180)
            ).add_to(m)

    # zarys PL (opcjonalnie, czysto wizualnie)
    folium.Rectangle(bounds=[[lat_min, lon_min],[lat_max, lon_max]],
                     color="#333", weight=1, fill=False).add_to(m)

    return m._repr_html_()


with gr.Blocks(css="style.css", title="PM2.5 Chat") as demo:
    with gr.Column(elem_id="container"):
        # --- Nagłówek ---
        gr.Markdown("""
        <h1 class="main-title">🌫️ PM₂.₅ – Prognozy jakości powietrza</h1>
        <p class="description">Interaktywny czat do sprawdzania jakości powietrza w miastach Polski</p>
        """, elem_id="header")

        # --- CZAT + INPUT ---
        chatbot = gr.Chatbot(label="Chat", elem_id="chatbot", type="messages")
        user_in = gr.Textbox(placeholder="Napisz pytanie o PM2.5", show_label=False, elem_id="chat-input")
        send_btn = gr.Button("📤 Wyślij", elem_id="send-btn")

        # --- PRZYCISK PODCZAS CZATU ---
        with gr.Row(visible=False) as actions_row:
            plot_btn = gr.Button("📊 Pokaż wykres z ostatnich 7 dni i na najbliższy tydzień")

        # --- WYKRES POD CZATEM ---
        plot_fig = gr.Plot(visible=False, elem_id="forecast-plot")

        # --- MAPY (osobna zakładka) ---
        with gr.Tab("🗺️ Mapy"):
            gr.Markdown("### Mapa punktowa PM₂.₅ dla Polski")
            map_day = gr.Dropdown(
                choices=[
                    ("7 dni temu", -7),
                    ("6 dni temu", -6),
                    ("5 dni temu", -5),
                    ("4 dni temu", -4),
                    ("3 dni temu", -3),
                    ("2 dni temu", -2),
                    ("Wczoraj", -1),
                    ("Dziś", 0),
                    ("Jutro", 1),
                    ("Pojutrze", 2),
                    ("Za 3 dni", 3),
                    ("Za 4 dni", 4),
                    ("Za 5 dni", 5),
                    ("Za 6 dni", 6),
                    ("Za 7 dni", 7)
                ],

                value=0, label="Dzień względem dziś"
            )
            limit_cities = gr.Slider(minimum=50, maximum=1000, value=200, step=10, label="Ile miast narysować (50–1000)")
            status_label = gr.Markdown(visible=True)
            draw_btn = gr.Button("🗺️ Rysuj mapę")
            map_html = gr.HTML()



        # --- Stany ---
        last_city = gr.State(value=None)
        offer_pending = gr.State(value=False)
        greet_pending = gr.State(value=False)
        compare_state = gr.State(value=[])


        # --- Callbacki ---
        send_btn.click(
            fn=respond,
            inputs=[user_in, chatbot, last_city, offer_pending, greet_pending, compare_state],
            outputs=[chatbot, user_in, last_city, offer_pending, greet_pending, actions_row, plot_fig, compare_state],
        )

        user_in.submit(
            fn=respond,
            inputs=[user_in, chatbot, last_city, offer_pending, greet_pending, compare_state],
            outputs=[chatbot, user_in, last_city, offer_pending, greet_pending, actions_row, plot_fig, compare_state],
        )


        plot_btn.click(
            fn=show_plot,
            inputs=[last_city],
            outputs=[plot_fig],
        )

        def draw_markers_with_status(day_off, limit):
            yield "⏳ Generuję mapę miast…", ""
            df = cities_df.sample(min(int(limit), len(cities_df)), random_state=42)
            html = build_city_markers_map(df, int(day_off))
            yield "✅ Gotowe!", html


        draw_btn.click(
            fn=draw_markers_with_status,
            inputs=[map_day, limit_cities],
            outputs=[status_label, map_html]
        )


if __name__ == "__main__":
    demo.launch()
