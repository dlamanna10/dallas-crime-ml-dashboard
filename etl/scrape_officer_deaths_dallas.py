#!/usr/bin/env python3
"""Build a Dallas fallen-officer dataset with usable map coordinates.

Outputs:
- data/processed/officer_deaths_dallas.csv

This script:
1) Scrapes the Dallas Police fallen-officers table without optional HTML parsers.
2) Pulls Dallas Police memorial records from ODMP's JSON search endpoint.
3) Matches Dallas PD rows to ODMP records by death date + normalized name.
4) Uses incident coordinates when available, otherwise agency-HQ coordinates as
   a labeled fallback so every row can be mapped.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from html import unescape
from pathlib import Path
import difflib
import re
import time
import unicodedata

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "data" / "processed" / "officer_deaths_dallas.csv"

DPD_URL = "https://www.dallaspolice.net/abouts/fallenOfficers"
ODMP_BASE = "https://www.odmp.org"
ODMP_SEARCH_URL = f"{ODMP_BASE}/get/search"
ODMP_OFFICER_TEMPLATE = f"{ODMP_BASE}/get/o/{{officer_id}}"
ODMP_DALLAS_AGENCY_ID = "924"
FALLBACK_LOCATION_LABEL = "Dallas Police Department HQ, Dallas, TX"

TABLE_RE = re.compile(
    r'<div id="FallenOfficersDiv">\s*(?P<table><table\b.*?</table>)\s*</div>',
    flags=re.IGNORECASE | re.DOTALL,
)
ROW_RE = re.compile(r"<tr\b[^>]*>(?P<row>.*?)</tr>", flags=re.IGNORECASE | re.DOTALL)
CELL_RE = re.compile(r"<t[dh]\b[^>]*>(?P<cell>.*?)</t[dh]>", flags=re.IGNORECASE | re.DOTALL)
TAG_RE = re.compile(r"<[^>]+>")
SPACE_RE = re.compile(r"\s+")

SUFFIX_TOKENS = {"ii", "iii", "iv", "jr", "sr", "v"}


def _is_missing(value: object) -> bool:
    if value is None or value is pd.NA:
        return True
    try:
        return bool(pd.isna(value))
    except TypeError:
        return False


def _clean_text(value: object) -> str:
    if _is_missing(value):
        return ""
    text = unescape(str(value))
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u200b", "")
    text = text.replace("\ufeff", "")
    text = text.replace("\xa0", " ")
    text = text.replace("“", '"').replace("”", '"')
    text = text.replace("’", "'").replace("‘", "'")
    return SPACE_RE.sub(" ", text).strip()


def _strip_tags(html_fragment: str) -> str:
    with_breaks = re.sub(r"<br\s*/?>", " ", html_fragment, flags=re.IGNORECASE)
    return _clean_text(TAG_RE.sub(" ", with_breaks))


def _normalize_person_name(name: object) -> str:
    text = _clean_text(name)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = text.replace(".", " ").replace(",", " ")
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    while tokens and tokens[-1] in SUFFIX_TOKENS:
        tokens.pop()
    return " ".join(tokens)


def _name_tokens(name: object) -> list[str]:
    return [t for t in _normalize_person_name(name).split() if t]


def _surname(name: object) -> str:
    tokens = _name_tokens(name)
    return tokens[-1] if tokens else ""


def _parse_float(value: object) -> float | None:
    if _is_missing(value) or str(value).strip() == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_odmp_date(value: object) -> pd.Timestamp:
    if _is_missing(value) or str(value).strip() == "":
        return pd.NaT
    return pd.to_datetime(str(value), errors="coerce")


def _extract_dpd_table(html: str) -> pd.DataFrame:
    match = TABLE_RE.search(html)
    if not match:
        raise RuntimeError("Could not locate the Dallas PD fallen officers table in the page HTML")

    rows: list[dict[str, object]] = []
    for row_html in ROW_RE.findall(match.group("table")):
        cells = [_strip_tags(cell) for cell in CELL_RE.findall(row_html)]
        if len(cells) < 4:
            continue
        if cells[0].lower() == "badge" and cells[1].lower() == "officer":
            continue
        badge, officer_name, death_date, age = cells[:4]
        rows.append(
            {
                "badge": badge or pd.NA,
                "officer_name": officer_name or pd.NA,
                "death_date": pd.to_datetime(death_date, errors="coerce"),
                "age": pd.to_numeric(age, errors="coerce"),
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        raise RuntimeError("Dallas PD fallen officers table was found, but no rows could be parsed")

    out["officer_name"] = out["officer_name"].map(_clean_text)
    out = out[out["officer_name"].ne("")].copy()
    out["year"] = out["death_date"].dt.year
    out["rank"] = pd.NA
    out["incident_location_raw"] = pd.NA
    out["incident_description"] = pd.NA
    out["odmp_id"] = pd.NA
    out["odmp_url"] = pd.NA
    out["incident_lat"] = pd.NA
    out["incident_lon"] = pd.NA
    out["agency_lat"] = pd.NA
    out["agency_lon"] = pd.NA
    out["lat"] = pd.NA
    out["lon"] = pd.NA
    out["location_precision"] = pd.NA
    out["cause_of_death"] = pd.NA
    out["agency_name"] = "Dallas Police Department"
    out["source_dpd"] = DPD_URL
    out["source_odmp"] = pd.NA
    return out


def _fetch_odmp_roster(session: requests.Session) -> list[dict[str, object]]:
    body = {
        "agency": ODMP_DALLAS_AGENCY_ID,
        "limit": 250,
        "offset": 0,
        "sort": "date_eow",
        "order": "DESC",
    }
    try:
        resp = session.post(ODMP_SEARCH_URL, json=body, timeout=30)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not fetch Dallas ODMP roster: {exc}") from exc

    payload = resp.json()
    officers = payload.get("results", {}).get("officers", [])
    prepared: list[dict[str, object]] = []
    for item in officers:
        full_name = item.get("full_name") or ""
        prepared.append(
            {
                **item,
                "full_name": _clean_text(full_name),
                "name_norm": _normalize_person_name(full_name),
                "surname": _surname(full_name),
                "death_date_parsed": _parse_odmp_date(item.get("date_eow")),
            }
        )
    return prepared


def _score_candidate(officer_name: str, death_date: pd.Timestamp, candidate: dict[str, object]) -> float:
    officer_norm = _normalize_person_name(officer_name)
    candidate_norm = str(candidate.get("name_norm") or "")
    officer_tokens = set(officer_norm.split())
    candidate_tokens = set(candidate_norm.split())

    score = 0.0
    if pd.notna(death_date) and pd.notna(candidate.get("death_date_parsed")):
        if death_date.normalize() == candidate["death_date_parsed"].normalize():
            score += 100.0

    if officer_norm == candidate_norm and officer_norm:
        score += 60.0

    if _surname(officer_name) and _surname(officer_name) == candidate.get("surname"):
        score += 25.0

    score += 12.0 * len(officer_tokens & candidate_tokens)
    score += 20.0 * difflib.SequenceMatcher(None, officer_norm, candidate_norm).ratio()
    return score


def _match_odmp_candidate(
    officer_name: str,
    death_date: pd.Timestamp,
    roster_by_date: dict[pd.Timestamp, list[dict[str, object]]],
    roster_by_surname: dict[str, list[dict[str, object]]],
    used_ids: set[str],
) -> dict[str, object] | None:
    candidates: list[dict[str, object]] = []
    if pd.notna(death_date):
        candidates.extend(roster_by_date.get(death_date.normalize(), []))

    surname = _surname(officer_name)
    if surname:
        for candidate in roster_by_surname.get(surname, []):
            if candidate not in candidates:
                candidates.append(candidate)

    ranked: list[tuple[float, dict[str, object]]] = []
    for candidate in candidates:
        candidate_id = str(candidate.get("id") or "")
        if not candidate_id or candidate_id in used_ids:
            continue
        ranked.append((_score_candidate(officer_name, death_date, candidate), candidate))

    if not ranked:
        return None

    ranked.sort(key=lambda item: item[0], reverse=True)
    best_score, best_candidate = ranked[0]
    if best_score < 80:
        return None
    return best_candidate


def _fetch_odmp_details(
    session: requests.Session,
    officer_id: str,
    cache: dict[str, dict[str, object]],
) -> dict[str, object]:
    if officer_id in cache:
        return cache[officer_id]

    try:
        resp = session.get(ODMP_OFFICER_TEMPLATE.format(officer_id=officer_id), timeout=30)
        resp.raise_for_status()
    except requests.RequestException as exc:
        cache[officer_id] = {}
        print(f"Warning: could not fetch ODMP details for officer {officer_id}: {exc}")
        return cache[officer_id]

    payload = resp.json()
    officer = payload.get("officer", {})
    agency = payload.get("agency", {})

    incident_lat = _parse_float(officer.get("incident_loc_lat"))
    incident_lon = _parse_float(officer.get("incident_loc_lon"))
    agency_lat = _parse_float(agency.get("agency_lat"))
    agency_lon = _parse_float(agency.get("agency_lon"))

    if incident_lat is not None and incident_lon is not None:
        lat = incident_lat
        lon = incident_lon
        precision = "incident"
    elif agency_lat is not None and agency_lon is not None:
        lat = agency_lat
        lon = agency_lon
        precision = "agency_hq"
    else:
        lat = None
        lon = None
        precision = None

    url_path = officer.get("url")
    odmp_url = f"{ODMP_BASE}{url_path}" if url_path else pd.NA
    incident_place = ", ".join(
        part for part in [_clean_text(officer.get("city")), _clean_text(officer.get("state_abbr"))] if part
    )

    details = {
        "rank": _clean_text(officer.get("rank")) or pd.NA,
        "incident_location_raw": incident_place or pd.NA,
        "incident_description": _clean_text(officer.get("incident_description")) or pd.NA,
        "odmp_id": officer_id,
        "odmp_url": odmp_url,
        "incident_lat": incident_lat,
        "incident_lon": incident_lon,
        "agency_lat": agency_lat,
        "agency_lon": agency_lon,
        "lat": lat,
        "lon": lon,
        "location_precision": precision or pd.NA,
        "cause_of_death": _clean_text(officer.get("cause")) or pd.NA,
        "agency_name": _clean_text(officer.get("agency")) or _clean_text(agency.get("name")) or pd.NA,
        "source_odmp": odmp_url,
    }
    cache[officer_id] = details
    return details


def _apply_headquarters_fallback(deaths: pd.DataFrame) -> int:
    agency_coords = Counter(
        (float(lat), float(lon))
        for lat, lon in zip(deaths["agency_lat"], deaths["agency_lon"])
        if pd.notna(lat) and pd.notna(lon)
    )
    if not agency_coords:
        return 0

    fallback_lat, fallback_lon = agency_coords.most_common(1)[0][0]
    missing_mask = deaths["lat"].isna() | deaths["lon"].isna()
    if not missing_mask.any():
        return 0

    deaths.loc[missing_mask, "agency_lat"] = deaths.loc[missing_mask, "agency_lat"].fillna(fallback_lat)
    deaths.loc[missing_mask, "agency_lon"] = deaths.loc[missing_mask, "agency_lon"].fillna(fallback_lon)
    deaths.loc[missing_mask, "lat"] = deaths.loc[missing_mask, "lat"].fillna(fallback_lat)
    deaths.loc[missing_mask, "lon"] = deaths.loc[missing_mask, "lon"].fillna(fallback_lon)
    deaths.loc[missing_mask, "location_precision"] = deaths.loc[missing_mask, "location_precision"].fillna(
        "agency_hq_fallback"
    )
    deaths.loc[missing_mask, "incident_location_raw"] = deaths.loc[missing_mask, "incident_location_raw"].fillna(
        FALLBACK_LOCATION_LABEL
    )
    deaths.loc[missing_mask, "agency_name"] = deaths.loc[missing_mask, "agency_name"].fillna("Dallas Police Department")
    return int(missing_mask.sum())


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": "dallas-ml-dashboard/1.0",
            "X-Requested-With": "XMLHttpRequest",
        }
    )

    try:
        resp = session.get(DPD_URL, timeout=30)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise SystemExit(f"Could not reach Dallas PD source page: {exc}") from exc

    deaths = _extract_dpd_table(resp.text)
    roster = _fetch_odmp_roster(session)

    roster_by_date: dict[pd.Timestamp, list[dict[str, object]]] = defaultdict(list)
    roster_by_surname: dict[str, list[dict[str, object]]] = defaultdict(list)
    for candidate in roster:
        if pd.notna(candidate["death_date_parsed"]):
            roster_by_date[candidate["death_date_parsed"].normalize()].append(candidate)
        if candidate["surname"]:
            roster_by_surname[str(candidate["surname"])].append(candidate)

    used_ids: set[str] = set()
    details_cache: dict[str, dict[str, object]] = {}
    matched = 0

    print(f"Loaded {len(deaths):,} Dallas fallen-officer records from Dallas PD")
    print(f"Loaded {len(roster):,} Dallas ODMP roster records")

    for idx, row in deaths.iterrows():
        candidate = _match_odmp_candidate(
            officer_name=str(row["officer_name"]),
            death_date=row["death_date"],
            roster_by_date=roster_by_date,
            roster_by_surname=roster_by_surname,
            used_ids=used_ids,
        )
        if not candidate:
            continue

        officer_id = str(candidate.get("id") or "")
        if not officer_id:
            continue

        details = _fetch_odmp_details(session, officer_id, details_cache)
        if details:
            for key, value in details.items():
                deaths.at[idx, key] = value
            used_ids.add(officer_id)
            matched += 1

        if matched and matched % 10 == 0:
            print(f"Matched {matched}/{len(deaths)} officers to ODMP")
        time.sleep(0.05)

    fallback_rows = _apply_headquarters_fallback(deaths)
    deaths = deaths.sort_values("death_date", ascending=False, na_position="last").reset_index(drop=True)
    deaths.to_csv(OUT_PATH, index=False)

    mappable = deaths[["lat", "lon"]].notna().all(axis=1).sum()
    exact = deaths["location_precision"].eq("incident").sum()
    approx = deaths["location_precision"].isin(["agency_hq", "agency_hq_fallback"]).sum()

    print(
        f"Wrote {OUT_PATH.relative_to(ROOT)} "
        f"({len(deaths):,} rows, {matched:,} matched, {mappable:,} mapped, {exact:,} exact, {approx:,} HQ-based)"
    )
    if fallback_rows:
        print(f"Applied Dallas HQ fallback to {fallback_rows:,} unmatched rows")


if __name__ == "__main__":
    main()
