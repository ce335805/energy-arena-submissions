"""
Marktstammdatenregister (MaStR): the official register of every German generation unit.

We use the solar units of the public bulk export (data/mastr/Gesamtdatenexport_*.zip, ~3.4 GB, daily snapshot,
https://www.marktstammdatenregister.de/MaStR/Datendownload). Only the EinheitenSolar_*.xml members are read
(streamed from the zip, never extracted) and reduced to one row per unit:

    unit, reg (registration date), start (commissioning), stop (final decommissioning), kw_dc (Bruttoleistung,
    module kWp), kw_ac (Nettonennleistung), kw_inv (ZugeordneteWirkleistungWechselrichter, inverter kW), lat, lon, plz, state, azimuth class, tilt class, siting

Location: exact coordinates are published for larger units only; the rest get their postcode centroid
(GeoNames DE postcode table, data/geonames/DE.txt).
Cached as data/mastr/solar_units.parquet.

Leakage note: the export is a snapshot from today. For a forecast made on D−1 we only count units whose
*registration* date is ≤ D−2 (see capacity tables in solar/08_pvphys), i.e. what the register showed back then
(up to later corrections/deletions, which we cannot reconstruct).
"""
from __future__ import annotations
import sys, time, zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "data" / "mastr"
OUT = DIR / "solar_units.parquet"

FIELDS = {"EinheitMastrNummer": "unit", "Registrierungsdatum": "reg", "Inbetriebnahmedatum": "start",
          "DatumEndgueltigeStilllegung": "stop", "Bruttoleistung": "kw_dc", "Nettonennleistung": "kw_ac",
          "Breitengrad": "lat", "Laengengrad": "lon", "Postleitzahl": "plz", "Bundesland": "state",
          "Hauptausrichtung": "az", "HauptausrichtungNeigungswinkel": "tilt", "ArtDerSolaranlage": "siting",
          "ZugeordneteWirkleistungWechselrichter": "kw_inv",
          "EinheitBetriebsstatus": "status", "Land": "country", "Leistungsbegrenzung": "limit"}


def zip_path() -> Path:
    z = sorted(DIR.glob("Gesamtdatenexport_*.zip"))
    if not z: raise FileNotFoundError(f"no MaStR export in {DIR}")
    return z[-1]


def catalogue(zf: zipfile.ZipFile) -> dict[int, str]:
    """Katalogwerte.xml: numeric code → German label (e.g. 695 → 'Süd')."""
    name = next(n for n in zf.namelist() if n.startswith("Katalogwerte"))
    out = {}
    with zf.open(name) as fh:
        for _, el in ET.iterparse(fh):
            if el.tag == "Katalogwert":
                out[int(el.findtext("Id"))] = el.findtext("Wert"); el.clear()
    return out


def _parse_member(zf, name, tag="EinheitSolar", fields=None) -> list[dict]:
    rows, fields = [], fields or FIELDS
    with zf.open(name) as fh:
        for _, el in ET.iterparse(fh):
            if el.tag != tag: continue
            rows.append({v: el.findtext(k) for k, v in fields.items()}); el.clear()
    return rows


def _parse_file(name) -> list[dict]:
    with zipfile.ZipFile(zip_path()) as zf:
        return _parse_member(zf, name)


def parse(refresh: bool = False) -> pd.DataFrame:
    if OUT.exists() and not refresh:
        return pd.read_parquet(OUT)
    t0 = time.time(); zf = zipfile.ZipFile(zip_path())
    members = sorted(n for n in zf.namelist() if n.startswith("EinheitenSolar"))
    cat = catalogue(zf)
    from joblib import Parallel, delayed                                    # 69 files × ~350 MB XML → 8 processes
    parts = Parallel(n_jobs=8, verbose=5)(delayed(_parse_file)(n) for n in members)
    U = pd.concat([pd.DataFrame(p) for p in parts], ignore_index=True)
    for c in ["reg", "start", "stop"]:
        U[c] = pd.to_datetime(U[c], errors="coerce")
    for c in ["kw_dc", "kw_ac", "kw_inv", "lat", "lon"]:
        U[c] = pd.to_numeric(U[c], errors="coerce")
    for c in ["az", "tilt", "siting", "status", "state", "country", "limit"]:
        U[c] = pd.to_numeric(U[c], errors="coerce").map(cat)
    U = _geocode(U)
    U.to_parquet(OUT)
    print(f"MaStR solar: {len(U):,} units, {U.kw_ac.sum() / 1e6:.1f} GW AC, {U.kw_dc.sum() / 1e6:.1f} GWp DC "
          f"({time.time() - t0:.0f} s)", flush=True)
    return U


# ── wind ─────────────────────────────────────────────────────────────────────────────────────────────────
OUT_WIND = DIR / "wind_units.parquet"
FIELDS_WIND = {"EinheitMastrNummer": "unit", "Registrierungsdatum": "reg", "Inbetriebnahmedatum": "start",
               "DatumEndgueltigeStilllegung": "stop", "Bruttoleistung": "kw", "Nettonennleistung": "kw_net",
               "Breitengrad": "lat", "Laengengrad": "lon", "Postleitzahl": "plz", "Bundesland": "state",
               "Nabenhoehe": "hub", "Rotordurchmesser": "rotor", "WindAnLandOderAufSee": "site",
               "EinheitBetriebsstatus": "status", "Land": "country", "Typenbezeichnung": "type",
               "AuflagenAbschaltungSchallimmissionsschutzNachts": "noise_night",
               "AuflagenAbschaltungTierschutz": "animal", "AuflageAbschaltungLeistungsbegrenzung": "limit"}


def parse_wind(refresh: bool = False) -> pd.DataFrame:
    """EinheitenWind.xml → one row per turbine (kW, hub height m, rotor diameter m, site on/offshore, dates,
    curtailment obligations). Cached as data/mastr/wind_units.parquet."""
    if OUT_WIND.exists() and not refresh:
        return pd.read_parquet(OUT_WIND)
    t0 = time.time(); zf = zipfile.ZipFile(zip_path()); cat = catalogue(zf)
    U = pd.DataFrame(_parse_member(zf, "EinheitenWind.xml", "EinheitWind", FIELDS_WIND))
    for c in ["reg", "start", "stop"]:
        U[c] = pd.to_datetime(U[c], errors="coerce")
    for c in ["kw", "kw_net", "lat", "lon", "hub", "rotor"]:
        U[c] = pd.to_numeric(U[c], errors="coerce")
    for c in ["site", "status", "state", "country"]:
        U[c] = pd.to_numeric(U[c], errors="coerce").map(cat)
    for c in ["noise_night", "animal", "limit"]:
        U[c] = pd.to_numeric(U[c], errors="coerce").fillna(0).astype(int)
    U = _geocode(U); U.to_parquet(OUT_WIND)
    print(f"MaStR wind: {len(U):,} units, {U.kw.sum() / 1e6:.1f} GW ({time.time() - t0:.0f} s)", flush=True)
    return U


def _geocode(U: pd.DataFrame) -> pd.DataFrame:
    """Fill lat/lon from the postcode centroid where the register gives no coordinates."""
    G = pd.read_csv(ROOT / "data" / "geonames" / "DE.txt", sep="\t", header=None, dtype={1: str},
                    usecols=[1, 9, 10], names=["plz", "lat", "lon"])
    G = G.groupby("plz")[["lat", "lon"]].mean()
    U["loc_src"] = np.where(U.lat.notna() & U.lon.notna(), "coord", "plz")
    m = U.loc_src == "plz"
    U.loc[m, "lat"] = U.loc[m, "plz"].map(G.lat); U.loc[m, "lon"] = U.loc[m, "plz"].map(G.lon)
    U.loc[U.lat.isna(), "loc_src"] = "none"
    return U


if __name__ == "__main__":
    if "wind" in sys.argv:
        U = parse_wind(refresh="--refresh" in sys.argv)
        print(U.groupby(["site", "status"]).kw.agg(["count", "sum"])); print(U.loc_src.value_counts()); sys.exit()
    U = parse(refresh="--refresh" in sys.argv)
    print(U.head()); print(U.loc_src.value_counts())
