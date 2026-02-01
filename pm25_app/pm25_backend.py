# pm25_backend.py
# ====================
# Backend do przewidywania PM2.5 na podstawie:
# - modelu LightGBM (pm25_lightgbm_model.txt)
# - listy cech (pm25_features.csv)
# - listy polskich miast z współrzędnymi (polishCities.csv)
# - bieżących danych z Open-Meteo (meteo + AOD + wysokość)

import pandas as pd
import numpy as np
import datetime
import requests
import difflib
import re

import lightgbm as lgb

# -------------------------------------------------------------------
# 1. Wczytanie modelu LightGBM, listy cech i listy miast
# -------------------------------------------------------------------

MODEL_FILE = "pm25_lightgbm_model.txt"
FEATURES_FILE = "pm25_features.csv"
CITIES_FILE = "PolishCitiesV.csv"

# model
model = lgb.Booster(model_file=MODEL_FILE)

# lista cech
features = pd.read_csv(FEATURES_FILE)
feature_names = features["feature"].tolist()

# lista miast
# --- Lista miast z województwami ---
try:
    # próba wczytania z poprawnym kodowaniem (UTF-8-SIG usuwa BOM)
    cities_df = pd.read_csv(CITIES_FILE, sep=";", encoding="utf-8-sig")
except Exception as e:
    raise RuntimeError(f"Nie udało się wczytać pliku {CITIES_FILE}: {e}")

# sprawdź, ile kolumn naprawdę ma plik
if cities_df.shape[1] == 1:
    # możliwe, że separator to przecinek lub tabulator – próbujemy ponownie
    cities_df = pd.read_csv(CITIES_FILE, sep=",", encoding="utf-8-sig")

# dopasowanie nazw kolumn niezależnie od kolejności
expected_cols = ["city", "województwo", "lat", "lon"]
if len(cities_df.columns) != 4:
    raise ValueError(f"Nieprawidłowy format pliku {CITIES_FILE}. Odczytano kolumny: {list(cities_df.columns)}")

cities_df.columns = expected_cols
cities_df["lat"] = pd.to_numeric(cities_df["lat"], errors="coerce")
cities_df["lon"] = pd.to_numeric(cities_df["lon"], errors="coerce")
cities_df = cities_df.dropna(subset=["lat", "lon"]).reset_index(drop=True)

# czyszczenie nazw miast
cities_df["city"] = (
    cities_df["city"]
    .str.replace(r"\s*\(.*?\)", "", regex=True)
    .str.strip()
)




def get_city_coordinates(city_name: str):
    """Zwraca (lat, lon) dla podanego miasta lub None, jeśli go nie ma w bazie."""
    row = cities_df[cities_df["city"] == city_name]
    if row.empty:
        return None
    lat = float(row["lat"].iloc[0])
    lon = float(row["lon"].iloc[0])
    return lat, lon


# -------------------------------------------------------------------
# 2. Normalizacja tekstu i logika wyciągania nazwy miasta
# -------------------------------------------------------------------

polish_map = str.maketrans({
    "ą": "a", "ć": "c", "ę": "e", "ł": "l",
    "ń": "n", "ó": "o", "ś": "s", "ź": "z", "ż": "z"
})


def normalize_text(s: str) -> str:
    s = s.lower()
    s = s.translate(polish_map)
    s = re.sub(r"[^a-z\s]", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


CITY_STOPWORDS = {
    "jakie", "jaka", "jak", "bedzie", "jest", "bylo", "byla", "byl",
    "za", "na", "w", "we", "z", "ze",
    "dni", "dzien", "dziennie", "dnia",
    "pm", "smog", "powietrza", "jakosc", "prognoza",
    "czy", "tam", "to",
    "wczoraj", "dzisiaj", "dzis", "jutro", "pojutrze", "tydzien", "temu"
}

cities_df["city_norm"] = cities_df["city"].apply(normalize_text)
city_norm_to_original = dict(zip(cities_df["city_norm"], cities_df["city"]))
all_city_norms = list(city_norm_to_original.keys())

CITY_EXCEPTIONS = {
    "bialej podlaskiej": "Biała Podlaska",
    "lesznie": "Leszno",
    "sopocie": "Sopot",
    "katowicach": "Katowice",
    "kielcach": "Kielce",
    "gorzowie wielkopolskim": "Gorzów Wielkopolski",
    "jelczu laskowicach": "Jelcz-Laskowice",
    "obornikach slaskich": "Oborniki Śląskie",
    "tarnowskich gorach": "Tarnowskie Góry",
    "sepolno krajenskie": "Sępólno Krajeńskie",
    "strzelce krajenskie": "Strzelce Krajeńskie",
    "miasteczko krajenskie": "Miasteczko Krajeńskie",
    "miasteczko slaskie": "Miasteczko Śląskie",
    "siemianowice slaskie": "Siemianowice Śląskie",
    "piekary slaskie": "Piekary Śląskie",
    "katy wroclawskie": "Kąty Wrocławskie",
    "jelcz laskowice": "Jelcz-Laskowice",
    "zabkowice slaskie": "Ząbkowice Śląskie",
    "kolonowskie": "Kolonowskie",
    "nowe miasto lubawskie": "Nowe Miasto Lubawskie",
    "dabie": "Dąbie",
    "blonie": "Błonie",
    "opole lubelskie": "Opole Lubelskie",
    "tarnowskie gory": "Tarnowskie Góry",
    "krosno odrzanskie": "Krosno Odrzańskie",
    "ujscie": "Ujście",
    "wysokie mazowieckie": "Wysokie Mazowieckie",
    "stronie slaskie": "Stronie Śląskie",
    "swinoujscie": "Świnoujście",
    "kowalewo pomorskie": "Kowalewo Pomorskie",
    "krzeszowice": "Krzeszowice",
}


def extract_city(question: str) -> str | None:
    """Próbuje wyciągnąć nazwę miasta z pytania w języku polskim."""
    q_norm = normalize_text(question)
    q_norm = re.sub(r"\([^)]*\)", "", q_norm).strip()

    # spec-case Świnoujście
    if "swinoujscie" in q_norm:
        return "Świnoujście"

    # 1) wyjątki (pełne formy odmienione)
    for form, city_name in CITY_EXCEPTIONS.items():
        if form in q_norm:
            return city_name

    # 2) korekta końcówek miejscownika
    endings_map = {
        "iej": "ia", "ej": "a", "ach": "a", "kach": "ka",
        "owicach": "owice", "owie": "ow", "ie": "a", "cie": "c",
        "nie": "n", "wie": "w", "ce": "c", "u": "a"
    }
    for old, new in endings_map.items():
        q_norm = re.sub(rf"{old}\b", new, q_norm)

    # 3) bezpośrednie dopasowanie substringu (od najdłuższych)
    for city_norm in sorted(all_city_norms, key=len, reverse=True):
        if city_norm in q_norm:
            return city_norm_to_original[city_norm]

    # 4) budowanie kandydatów (pojedyncze słowa + pary)
    words = q_norm.split()
    candidates = set()
    for i in range(len(words)):
        w = words[i]
        if len(w) >= 2 and w not in CITY_STOPWORDS:
            candidates.add(w)
        if i < len(words) - 1:
            pair = f"{words[i]} {words[i+1]}"
            if len(pair.replace(" ", "")) >= 3:
                candidates.add(pair)

    SPECIAL_CASES = {
        "sepolno krajenskie": "Sępólno Krajeńskie",
        "oborniki slaskie": "Oborniki Śląskie",
        "strzelce krajenskie": "Strzelce Krajeńskie",
        "miasteczko krajenskie": "Miasteczko Krajeńskie",
        "miasteczko slaskie": "Miasteczko Śląskie",
        "siemianowice slaskie": "Siemianowice Śląskie",
        "piekary slaskie": "Piekary Śląskie",
        "katy wroclawskie": "Kąty Wrocławskie",
        "jelcz laskowice": "Jelcz-Laskowice",
    }
    for form, proper in SPECIAL_CASES.items():
        if form in q_norm:
            return proper

    # 5) preferencja krótkich miast, jeśli substring pasuje
    short_cities = [c for c in all_city_norms if len(c) <= 6]
    for sc in short_cities:
        if sc in q_norm:
            return city_norm_to_original[sc]

    # 6) fuzzy matching
    best_city_norm, best_score = None, 0.0
    for cand in candidates:
        for city_norm in all_city_norms:
            score = difflib.SequenceMatcher(None, cand, city_norm).ratio()
            if score > best_score:
                best_score, best_city_norm = score, city_norm

    threshold = 0.75 if len(question) > 20 else 0.7
    if best_city_norm is None or best_score < threshold:
        return None

    # 7) preferencja dłuższej nazwy, jeśli zawiera krótszą
    for cn in all_city_norms:
        if best_city_norm in cn and len(cn) > len(best_city_norm):
            best_city_norm = cn
            break

    return city_norm_to_original[best_city_norm]


# -------------------------------------------------------------------
# 3. Dzień (wczoraj / dziś / jutro / za X dni)
# -------------------------------------------------------------------

# --- Parser dnia ---
def parse_day_offset_rule_based(question: str):
    q = question.lower()

    # 1) Proste słowa-klucze
    if "przedwczoraj" in q:
        return -2
    if "wczoraj" in q:
        return -1
    if "dzisiaj" in q or "dziś" in q:
        return 0
    if "jutro" in q:
        return 1
    if "pojutrze" in q:
        return 2
    if "tydzień temu" in q or "tydzien temu" in q:
        return -7
    if "za tydzień" in q or "za tydzien" in q:
        return 7

    # 2) Słowne liczebniki: „trzy dni temu”, „za cztery dni” itd.
    word_to_num = {
        "jeden": 1, "jednego": 1, "jedna": 1,
        "dwa": 2, "dwie": 2,
        "trzy": 3,
        "cztery": 4,
        "pięć": 5, "piec": 5,
        "sześć": 6, "szesc": 6,
        "siedem": 7
    }

    for word, n in word_to_num.items():
        if f"{word} dni temu" in q:
            return -min(n, 7)
        if f"za {word} dni" in q:
            return min(n, 7)

    # 3) Wersja z cyframi: „3 dni temu”, „za 5 dni”
    m = re.search(r"(\d+)\s+dni temu", q)
    if m:
        return -min(int(m.group(1)), 7)

    m = re.search(r"za\s+(\d+)\s+dni", q)
    if m:
        return min(int(m.group(1)), 7)

    return None



def offset_to_day_text(day_offset: int) -> str:
    mapping = {
        -2: "przedwczoraj",
        -1: "wczoraj",
        0: "dzisiaj",
        1: "jutro",
        2: "pojutrze",
    }
    if day_offset in mapping:
        return mapping[day_offset]
    if day_offset < 0:
        return f"{abs(day_offset)} dni temu"
    if day_offset > 0:
        return f"za {day_offset} dni"


def choose_tense(day_offset: int):
    """Zwraca (czasownik_do_PM25, czasownik_do_jakości) w odpowiednim czasie."""
    if day_offset < 0:
        return "wynosiło", "była"
    elif day_offset == 0:
        return "wynosi", "jest"
    else:
        return "będzie wynosiło", "będzie"


def interpret_question(question: str):
    """Łączy rozpoznanie miasta i dnia w jedną strukturę."""
    city = extract_city(question)
    lat, lon = None, None
    if city:
        coords = get_city_coordinates(city)
        if coords:
            lat, lon = coords

    rule_offset = parse_day_offset_rule_based(question)
    if rule_offset is not None:
        day_offset = rule_offset
        day_label = offset_to_day_text(day_offset)
    else:
        day_offset = 0
        day_label = "dzisiaj"

    return {
        "city": city,
        "lat": lat,
        "lon": lon,
        "day_label": day_label,
        "day_offset": day_offset,
    }


# -------------------------------------------------------------------
# 4. Pobieranie danych z Open-Meteo
# -------------------------------------------------------------------

TIMEZONE = "Europe/Warsaw"


def fetch_realtime_env(lat: float, lon: float, target_date: datetime.date):
    date_str = target_date.isoformat()

    # --- METEO ---
    weather_url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        "&hourly=temperature_2m,dewpoint_2m,relative_humidity_2m,"
        "wind_speed_10m,precipitation,surface_pressure,boundary_layer_height"
        f"&timezone={TIMEZONE}"
        f"&start_date={date_str}&end_date={date_str}"
        "&windspeed_unit=ms"
    )
    w_resp = requests.get(weather_url)
    w_resp.raise_for_status()
    w = w_resp.json()
    times = w["hourly"]["time"]
    idx = next((i for i, t in enumerate(times) if t.endswith("T12:00")), len(times) // 2)

    t2m = w["hourly"]["temperature_2m"][idx]
    d2m = w["hourly"]["dewpoint_2m"][idx]
    rh = w["hourly"]["relative_humidity_2m"][idx]
    wind = w["hourly"]["wind_speed_10m"][idx]
    tp = w["hourly"]["precipitation"][idx]
    sp = w["hourly"]["surface_pressure"][idx]
    pblh = w["hourly"]["boundary_layer_height"]
    PBLH_mean = float(np.mean(pblh))
    PBLH_min = float(np.min(pblh))

    # --- AOD ---
    AOD055 = np.nan
    aod_url = (
        "https://air-quality-api.open-meteo.com/v1/air-quality"
        f"?latitude={lat}&longitude={lon}"
        "&hourly=aerosol_optical_depth"
        f"&timezone={TIMEZONE}"
        f"&start_date={date_str}&end_date={date_str}"
    )
    try:
        aod_resp = requests.get(aod_url)
        aod_resp.raise_for_status()
        aod = aod_resp.json()
        if "hourly" in aod and "aerosol_optical_depth" in aod["hourly"]:
            values = aod["hourly"]["aerosol_optical_depth"]
            if values:
                # weź środkową godzinę lub pierwszą nie-None
                mid = len(values) // 2
                raw_val = values[mid]
                if raw_val is None:
                    valid = [v for v in values if v is not None]
                    if valid:
                        raw_val = valid[0]
                if raw_val is not None:
                    AOD055 = float(raw_val)
    except requests.HTTPError:
        AOD055 = np.nan

    # --- Wysokość n.p.m. ---
    elev_url = f"https://api.open-meteo.com/v1/elevation?latitude={lat}&longitude={lon}"
    e_resp = requests.get(elev_url)
    e_resp.raise_for_status()
    e = e_resp.json()
    elevation = e.get("elevation", [None])[0]

    return {
        "AOD055": AOD055,
        "t2m_C": t2m,
        "d2m_C": d2m,
        "RH_perc": rh,
        "wind_ms": wind,
        "tp_mm": tp,
        "sp_hPa": sp,
        "PBLH_mean_m": PBLH_mean,
        "PBLH_min_m": PBLH_min,
        "elevation_m_asl": elevation,
    }


# -------------------------------------------------------------------
# 5. Przygotowanie cech pod LightGBM
# -------------------------------------------------------------------

def prepare_features(lat: float, lon: float, day_offset: int) -> pd.DataFrame:
    target_date = datetime.date.today() + datetime.timedelta(days=day_offset)
    env = fetch_realtime_env(lat, lon, target_date)
    month = target_date.month
    season = (month % 12 + 3) // 3  # 1–4

    base = {
        "AOD055": env["AOD055"],
        "t2m_C": env["t2m_C"],
        "d2m_C": env["d2m_C"],
        "RH_perc": env["RH_perc"],
        "wind_ms": env["wind_ms"],
        "tp_mm": env["tp_mm"],
        "sp_hPa": env["sp_hPa"],
        "PBLH_mean_m": env["PBLH_mean_m"],
        "PBLH_min_m": env["PBLH_min_m"],
        "elevation_m_asl": env["elevation_m_asl"],
        "lat": lat,
        "lon": lon,
        "month": month,
        "season": season,
    }

    row = {f: base.get(f, np.nan) for f in feature_names}
    df = pd.DataFrame([row])
    return df.astype(float)


# -------------------------------------------------------------------
# 6. Klasyfikacja jakości powietrza + predykcja i odpowiedź tekstowa
# -------------------------------------------------------------------

def classify_air_quality(pm25: float) -> str:
    if pm25 <= 12:
        return "bardzo dobra"
    elif pm25 <= 25:
        return "dobra"
    elif pm25 <= 50:
        return "umiarkowana"
    elif pm25 <= 75:
        return "zła"
    else:
        return "bardzo zła"


def predict_pm25_for_city_and_offset(city: str, day_offset: int) -> dict:
    coords = get_city_coordinates(city)
    if not coords:
        return {"success": False, "message": f"Nie znaleziono miasta: {city}"}

    lat, lon = coords
    X = prepare_features(lat, lon, day_offset)
    y = float(model.predict(X)[0])
    quality = classify_air_quality(y)
    day_text = offset_to_day_text(day_offset)
    pm25_verb, air_verb = choose_tense(day_offset)

    text = (
        f"{day_text.capitalize()} dla miasta {city} "
        f"prognozowane stężenie PM₂.₅ {pm25_verb} {y:.1f} µg/m³, "
        f"co oznacza, że jakość powietrza {air_verb} {quality}."
    )

    return {
        "success": True,
        "city": city,
        "day_offset": day_offset,
        "pm25_pred": y,
        "text": text,
    }


def answer_question(question: str) -> str:
    """Główna funkcja: przyjmuje pytanie tekstowe, zwraca odpowiedź."""
    info = interpret_question(question)
    if not info["city"]:
        return "Nie udało się rozpoznać miasta w pytaniu."
    res = predict_pm25_for_city_and_offset(info["city"], info["day_offset"])
    if not res["success"]:
        return res["message"]
    return res["text"]


# -------------------------------------------------------------------
# 7. Prosty test lokalny
# -------------------------------------------------------------------

if __name__ == "__main__":
    q = "Jakie będzie jutro PM2.5 w Krakowie?"
    print("Pytanie:", q)
    print("Odpowiedź:", answer_question(q))
    
# -------------------------------------------------------------------
# 8. mapa
# -------------------------------------------------------------------
from functools import lru_cache

@lru_cache(maxsize=50000)

# --- PROGNOZA dla lat/lon (do mapy) ---
def predict_pm25_for_latlon_offset(lat: float, lon: float, day_offset: int) -> float | None:
    try:
        X = prepare_features(lat, lon, day_offset)
        return float(model.predict(X)[0])
    except Exception:
        return None


# --- Pomocnicze: szybka siatka nad PL (prosta, „wystarczająca na start”) ---
def poland_grid(step_deg: float = 0.5):
    # bbox Polski (luźny, żeby nie ucinać brzegów)
    min_lat, max_lat = 49.0, 55.0
    min_lon, max_lon = 14.0, 24.5
    lats = np.arange(min_lat, max_lat + 1e-9, step_deg)
    lons = np.arange(min_lon, max_lon + 1e-9, step_deg)
    pts = [(float(la), float(lo)) for la in lats for lo in lons]
    return pts
