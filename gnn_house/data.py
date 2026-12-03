"""Loading, cleaning and feature engineering for the USA Real Estate dataset.

Expected CSV columns (Kaggle: "USA Real Estate Dataset", Ahmed Shahriar Sakib):
brokered_by, status, price, bed, bath, acre_lot, street, city, state,
zip_code, house_size, prev_sold_date
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

NUMERIC = ["bed", "bath", "acre_lot", "house_size"]
LOG_COLS = ["acre_lot", "house_size"]  # heavily right-skewed -> log1p


@dataclass
class Tabular:
    x: np.ndarray            # (N, F) float32, standardised features (no price!)
    y: np.ndarray            # (N,)   float32, log1p(price)
    zip_rank: np.ndarray     # (N,)   dense rank of zip code (nearby ranks ~ nearby areas)
    meta: pd.DataFrame       # state, zip_code, price, zip_count, any_missing, ...
    feature_names: list[str]
    columns: list[str] = None
    mu: pd.Series = None
    sd: pd.Series = None
    fill: pd.Series = None
    zips: np.ndarray = None  # sorted unique zip codes; zip_rank indexes into this
    loc: np.ndarray = None   # (N, 2) float32 map position in degrees [lat, lon*cos(lat)]; None = no lat/lon


def synthetic_frame(n: int = 20000, seed: int = 0) -> pd.DataFrame:
    """Schema-identical fake data with spatially smooth price levels (for smoke tests)."""
    rng = np.random.default_rng(seed)
    n_zip = min(max(50, n // 20), 30_000)  # the real dataset has ~30k zip codes; more would run out of 5-digit zips
    zips = np.sort(rng.choice(np.arange(1000, 99950), n_zip, replace=False))
    # smooth regional price level along the zip axis (+ small per-zip noise)
    level = np.cumsum(rng.normal(0, 0.08, n_zip))
    level = (level - level.mean()) + rng.normal(0, 0.1, n_zip)
    zi = rng.zipf(1.6, n) % n_zip  # uneven listings per zip
    bed = rng.integers(1, 7, n).astype(float)
    bath = np.clip(bed - rng.integers(0, 3, n), 1, None).astype(float)
    size = np.clip(rng.normal(300 * bed + 600, 300), 400, None)
    acre = np.exp(rng.normal(-1.5, 1.0, n))
    logp = 11.5 + level[zi] + 0.25 * np.log(size / 1500) + 0.05 * bed + 0.02 * np.log(acre) + rng.normal(0, 0.25, n)
    df = pd.DataFrame({
        "brokered_by": rng.integers(0, 5000, n).astype(float),
        "status": rng.choice(["for_sale", "sold", "ready_to_build"], n, p=[.7, .25, .05]),
        "price": np.exp(logp).round(),
        "bed": bed, "bath": bath, "acre_lot": acre,
        "street": rng.integers(0, 10**6, n).astype(float),
        "city": [f"city{z // 3}" for z in zi],
        "state": [f"S{z * 20 // n_zip}" for z in zi],
        "zip_code": zips[zi].astype(float),
        "house_size": size,
        "prev_sold_date": pd.to_datetime("2000-01-01") + pd.to_timedelta(rng.integers(0, 8000, n), unit="D"),
    })
    for c, p in [("bed", .15), ("bath", .15), ("acre_lot", .2), ("house_size", .25), ("prev_sold_date", .3)]:
        df.loc[rng.random(n) < p, c] = np.nan
    return df


ZIP_LATLON = os.path.join(os.path.dirname(__file__), "zip_latlon.csv.gz")


@lru_cache(maxsize=1)
def _zip_table():
    """Zip -> centroid lookup (gnn_house/zip_latlon.csv.gz) plus per-state and overall fallbacks.
    Public geography only, so it carries no information about prices."""
    t = pd.read_csv(ZIP_LATLON)
    t = t[t.lat.between(17, 72) & t.lon.between(-180, -64)]   # drop odd territory / bad rows
    return (t.set_index("zip_code")[["lat", "lon"]],
            t.groupby("state")[["lat", "lon"]].mean(),
            t[["lat", "lon"]].median())


def zip_location(zip_code, state) -> np.ndarray:
    """(N, 2) float32 [lat, lon*cos(lat)] in degrees for each listing, from its zip-code centroid.
    A zip missing from the table gets its state's mean position, then the national median.
    lon is scaled by cos(lat) so one unit is about the same distance (~111 km per degree) in both axes."""
    by_zip, by_state, overall = _zip_table()
    z = pd.Series(np.asarray(zip_code)).astype("int64")
    ll = by_zip.reindex(z.to_numpy()).reset_index(drop=True)
    miss = ll.lat.isna().to_numpy()
    if miss.any():
        fb = by_state.reindex(pd.Series(np.asarray(state)).astype(str)[miss]).reset_index(drop=True)
        fb = fb.fillna(overall)
        ll.loc[miss, ["lat", "lon"]] = fb.to_numpy()
    lat, lon = ll.lat.to_numpy(float), ll.lon.to_numpy(float)
    return np.c_[lat, lon * np.cos(np.radians(lat))].astype(np.float32)


REQUIRED = ["status", "price", "bed", "bath", "acre_lot", "state", "zip_code", "house_size"]
UPLOAD_TYPES = ["csv", "zip", "gz", "xlsx", "xls", "parquet"]


def load_csv(path: str, nrows: int | None = None) -> pd.DataFrame:
    return load_file(path, nrows=nrows)


def load_file(path: str, nrows: int | None = None) -> pd.DataFrame:
    """Read a listings file (.csv, .csv inside .zip/.gz, .xlsx/.xls or .parquet) and check its columns."""
    ext = path.lower().rsplit(".", 1)[-1]
    if ext in ("xlsx", "xls"):
        df = pd.read_excel(path, nrows=nrows)
    elif ext == "parquet":
        df = pd.read_parquet(path)
        df = df.head(nrows) if nrows else df
    else:  # csv, or a csv compressed as .zip / .gz (pandas infers the compression)
        df = pd.read_csv(path, nrows=nrows, low_memory=False)
    return ensure_schema(df)


def ensure_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise column names, check the required ones and fill optional ones."""
    df = df.rename(columns=lambda c: str(c).strip().lower().replace(" ", "_"))
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"The file is missing column(s): {', '.join(missing)}. "
                         f"Expected: {', '.join(REQUIRED)} (prev_sold_date optional).")
    if "prev_sold_date" not in df.columns:
        df["prev_sold_date"] = pd.NaT
    df["prev_sold_date"] = pd.to_datetime(df["prev_sold_date"], errors="coerce")
    for c in ["price", "bed", "bath", "acre_lot", "house_size", "zip_code"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def clean(df: pd.DataFrame, min_price: float = 10_000, max_price: float = 20_000_000) -> pd.DataFrame:
    df = df.dropna(subset=["price", "zip_code", "state"]).copy()
    df = df[(df.price >= min_price) & (df.price <= max_price)]
    df["zip_code"] = df["zip_code"].astype(int)
    for c, hi in [("bed", 20), ("bath", 20)]:      # drop absurd scraped values
        df.loc[df[c] > hi, c] = np.nan
    df.loc[df.house_size > 50_000, "house_size"] = np.nan
    df.loc[df.house_size <= 0, "house_size"] = np.nan
    return df.reset_index(drop=True)


def sample_by_zip(df: pd.DataFrame, max_rows: int, seed: int = 0) -> pd.DataFrame:
    """Subsample whole zip codes (not random rows) so local listing density is preserved."""
    if len(df) <= max_rows:
        return df
    rng = np.random.default_rng(seed)
    zips = df.zip_code.unique()
    rng.shuffle(zips)
    counts = df.zip_code.value_counts()
    keep, total = [], 0
    for z in zips:
        if total >= max_rows:
            break
        keep.append(z)
        total += counts[z]
    return df[df.zip_code.isin(keep)].reset_index(drop=True)


REF_DATE = pd.Timestamp("2023-01-01")


def _numeric_block(df: pd.DataFrame):
    miss = df[NUMERIC].isna()
    feats = df[NUMERIC].copy()
    for c in LOG_COLS:
        feats[c] = np.log1p(feats[c])
    years = (REF_DATE - df["prev_sold_date"]).dt.days / 365.25
    return feats, miss, years


def _assemble(df, feats, miss, years, fill, latlon=True):
    feats = feats.fillna(fill[NUMERIC])
    for c in NUMERIC:
        feats[f"{c}_missing"] = miss[c].astype(float)
    feats["years_since_sold"] = years.fillna(fill["years_since_sold"])
    feats["never_sold_known"] = years.isna().astype(float)
    if latlon:
        loc = zip_location(df["zip_code"], df["state"])
        feats["lat"], feats["lon"] = loc[:, 0], loc[:, 1]
    return pd.concat([
        feats,
        pd.get_dummies(df["status"], prefix="status", dtype=float),
        pd.get_dummies(df["state"], prefix="state", dtype=float),
    ], axis=1)


def make_features(df: pd.DataFrame, train_idx: np.ndarray | None = None, use_latlon: bool = True) -> Tabular:
    """Build the node-feature matrix. The price is never used as a feature.
    use_latlon=True adds the zip centroid (lat, lon) as two features and as the graph's map position."""
    feats, miss, years = _numeric_block(df)
    tr = np.arange(len(df)) if train_idx is None else train_idx
    fill = feats.iloc[tr].median()
    fill["years_since_sold"] = years.iloc[tr].median()
    feats = _assemble(df, feats, miss, years, fill, latlon=use_latlon)

    mu = feats.iloc[tr].mean()
    sd = feats.iloc[tr].std().replace(0, 1).fillna(1)
    x = ((feats - mu) / sd).to_numpy(dtype=np.float32)

    zips, zip_rank = np.unique(df["zip_code"].to_numpy(), return_inverse=True)
    meta = pd.DataFrame({
        "state": df["state"].to_numpy(),
        "zip_code": df["zip_code"].to_numpy(),
        "price": df["price"].to_numpy(),
        "zip_count": df.groupby("zip_code")["price"].transform("size").to_numpy(),
        "any_missing": miss[["bed", "bath", "house_size"]].any(axis=1).to_numpy(),
        "size_missing": miss["house_size"].to_numpy(),
    })
    y = np.log1p(df["price"].to_numpy()).astype(np.float32)
    loc = zip_location(df["zip_code"], df["state"]) if use_latlon else None
    return Tabular(x, y, zip_rank.astype(np.float32), meta, list(feats.columns),
                   columns=list(feats.columns), mu=mu, sd=sd, fill=fill, zips=zips, loc=loc)


def encode_new(tab: Tabular, df_new: pd.DataFrame):
    """Encode unseen listings exactly like the training nodes. Returns (x, zip_rank, loc); loc is None
    for models trained without lat/lon."""
    feats, miss, years = _numeric_block(df_new)
    feats = _assemble(df_new, feats, miss, years, tab.fill).reindex(columns=tab.columns, fill_value=0.0)
    x = ((feats - tab.mu) / tab.sd).to_numpy(dtype=np.float32)
    rank = np.searchsorted(tab.zips, df_new["zip_code"].to_numpy()).astype(np.float32)
    loc = None if getattr(tab, "loc", None) is None else zip_location(df_new["zip_code"], df_new["state"])
    return x, rank, loc


def split_indices(n: int, val: float = 0.15, test: float = 0.15, seed: int = 0):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_te, n_va = int(n * test), int(n * val)
    return perm[n_te + n_va:], perm[n_te:n_te + n_va], perm[:n_te]  # train, val, test
