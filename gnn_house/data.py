"""Loading, cleaning and feature engineering for the USA Real Estate dataset.

Expected CSV columns (Kaggle: "USA Real Estate Dataset", Ahmed Shahriar Sakib):
brokered_by, status, price, bed, bath, acre_lot, street, city, state,
zip_code, house_size, prev_sold_date
"""
from __future__ import annotations

from dataclasses import dataclass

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


# First three digits of a US zip code -> state (start of each range; gaps belong to the range before them).
ZIP3_STATE = [
    (0, "Massachusetts"), (28, "Rhode Island"), (30, "New Hampshire"), (39, "Maine"), (50, "Vermont"),
    (60, "Connecticut"), (70, "New Jersey"), (100, "New York"), (150, "Pennsylvania"), (197, "Delaware"),
    (200, "District of Columbia"), (206, "Maryland"), (220, "Virginia"), (247, "West Virginia"),
    (270, "North Carolina"), (290, "South Carolina"), (300, "Georgia"), (320, "Florida"), (350, "Alabama"),
    (370, "Tennessee"), (386, "Mississippi"), (398, "Georgia"), (400, "Kentucky"), (430, "Ohio"), (460, "Indiana"),
    (480, "Michigan"), (500, "Iowa"), (530, "Wisconsin"), (550, "Minnesota"), (570, "South Dakota"),
    (580, "North Dakota"), (590, "Montana"), (600, "Illinois"), (630, "Missouri"), (660, "Kansas"), (680, "Nebraska"),
    (700, "Louisiana"), (716, "Arkansas"), (730, "Oklahoma"), (750, "Texas"), (800, "Colorado"), (820, "Wyoming"),
    (832, "Idaho"), (840, "Utah"), (850, "Arizona"), (870, "New Mexico"), (885, "Texas"), (889, "Nevada"),
    (900, "California"), (967, "Hawaii"), (970, "Oregon"), (980, "Washington"), (995, "Alaska"),
]
# rough price level of a state against the national typical home (log scale), so the demo has realistic regions
STATE_LEVEL = {"Hawaii": .75, "California": .6, "District of Columbia": .5, "Massachusetts": .4, "Washington": .35,
               "Colorado": .3, "New Jersey": .25, "New York": .25, "Utah": .25, "Oregon": .2, "Idaho": .15,
               "Nevada": .15, "Arizona": .1, "Montana": .15, "Connecticut": .1, "Maryland": .1, "Rhode Island": .1,
               "New Hampshire": .1, "Virginia": .05, "Florida": .05, "Texas": -.05, "Michigan": -.25, "Indiana": -.25,
               "Ohio": -.3, "Kansas": -.25, "Iowa": -.25, "Missouri": -.2, "Kentucky": -.3, "Alabama": -.3,
               "Oklahoma": -.35, "Louisiana": -.3, "Arkansas": -.35, "Mississippi": -.45, "West Virginia": -.5}
CITY_NAMES = ["Springfield", "Riverside", "Franklin", "Greenville", "Clinton", "Fairview", "Madison", "Georgetown",
              "Salem", "Ashland", "Bristol", "Oakland", "Milton", "Dover", "Lexington", "Hudson", "Kingston", "Auburn",
              "Marion", "Jackson", "Newport", "Burlington", "Manchester", "Oxford", "Arlington", "Clayton",
              "Lakewood", "Centerville", "Mount Vernon", "Winchester"]


def zip_to_state(zip_code) -> np.ndarray:
    starts = np.array([z for z, _ in ZIP3_STATE])
    names = np.array([st for _, st in ZIP3_STATE])
    return names[np.searchsorted(starts, np.asarray(zip_code, dtype=int) // 100, side="right") - 1]


def synthetic_frame(n: int = 20000, seed: int = 0) -> pd.DataFrame:
    """Schema-identical fake data with spatially smooth price levels (for smoke tests)."""
    rng = np.random.default_rng(seed)
    n_zip = min(max(50, n // 20), 30_000)  # the real dataset has ~30k zip codes; more would run out of 5-digit zips
    zips = np.sort(rng.choice(np.arange(1000, 99950), n_zip, replace=False))
    # smooth regional price level along the zip axis (+ small per-zip noise)
    level = np.cumsum(rng.normal(0, 0.08, n_zip))
    level = 0.2 * (level - level.mean()) / (level.std() + 1e-9) + rng.normal(0, 0.1, n_zip)  # local ups and downs
    zip_state = zip_to_state(zips)  # the real state of each zip code, with that state's typical price level
    level += np.array([STATE_LEVEL.get(st, 0.0) for st in zip_state])
    busy = rng.lognormal(0, 1.5, n_zip)  # uneven listings per zip: a few busy zips, many with only a handful
    zi = rng.choice(n_zip, n, p=busy / busy.sum())
    bed = rng.integers(1, 7, n).astype(float)
    bath = np.clip(bed - rng.integers(0, 3, n), 1, None).astype(float)
    size = np.clip(rng.normal(300 * bed + 600, 300), 400, None)
    acre = np.exp(rng.normal(-1.5, 1.0, n))
    logp = 12.6 + level[zi] + 0.25 * np.log(size / 1500) + 0.05 * bed + 0.02 * np.log(acre) + rng.normal(0, 0.25, n)
    df = pd.DataFrame({
        "brokered_by": rng.integers(0, 5000, n).astype(float),
        "status": rng.choice(["for_sale", "sold", "ready_to_build"], n, p=[.7, .25, .05]),
        "price": np.exp(logp).round(),
        "bed": bed, "bath": bath, "acre_lot": acre,
        "street": rng.integers(0, 10**6, n).astype(float),
        "city": [CITY_NAMES[(z // 3) % len(CITY_NAMES)] for z in zi],
        "state": zip_state[zi],
        "zip_code": zips[zi].astype(float),
        "house_size": size,
        "prev_sold_date": pd.to_datetime("2000-01-01") + pd.to_timedelta(rng.integers(0, 8000, n), unit="D"),
    })
    for c, p in [("bed", .15), ("bath", .15), ("acre_lot", .2), ("house_size", .25), ("prev_sold_date", .3)]:
        df.loc[rng.random(n) < p, c] = np.nan
    return df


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
    # Impossible dates (the Kaggle file has one "3019-04-02") are missing. pandas 2 already drops them as out of
    # range but pandas 3 keeps them, so without this the features would differ between Colab and a newer install.
    df.loc[df["prev_sold_date"] > pd.Timestamp("2100-01-01"), "prev_sold_date"] = pd.NaT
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


def _assemble(df, feats, miss, years, fill):
    feats = feats.fillna(fill[NUMERIC])
    for c in NUMERIC:
        feats[f"{c}_missing"] = miss[c].astype(float)
    feats["years_since_sold"] = years.fillna(fill["years_since_sold"])
    feats["never_sold_known"] = years.isna().astype(float)
    return pd.concat([
        feats,
        pd.get_dummies(df["status"], prefix="status", dtype=float),
        pd.get_dummies(df["state"], prefix="state", dtype=float),
    ], axis=1)


def make_features(df: pd.DataFrame, train_idx: np.ndarray | None = None) -> Tabular:
    """Build the node-feature matrix. The price is never used as a feature."""
    feats, miss, years = _numeric_block(df)
    tr = np.arange(len(df)) if train_idx is None else train_idx
    fill = feats.iloc[tr].median()
    fill["years_since_sold"] = years.iloc[tr].median()
    feats = _assemble(df, feats, miss, years, fill)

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
    return Tabular(x, y, zip_rank.astype(np.float32), meta, list(feats.columns),
                   columns=list(feats.columns), mu=mu, sd=sd, fill=fill, zips=zips)


def encode_new(tab: Tabular, df_new: pd.DataFrame):
    """Encode unseen listings exactly like the training nodes. Returns (x, zip_rank)."""
    feats, miss, years = _numeric_block(df_new)
    feats = _assemble(df_new, feats, miss, years, tab.fill).reindex(columns=tab.columns, fill_value=0.0)
    x = ((feats - tab.mu) / tab.sd).to_numpy(dtype=np.float32)
    rank = np.searchsorted(tab.zips, df_new["zip_code"].to_numpy()).astype(np.float32)
    return x, rank


def split_indices(n: int, val: float = 0.15, test: float = 0.15, seed: int = 0):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_te, n_va = int(n * test), int(n * val)
    return perm[n_te + n_va:], perm[n_te:n_te + n_va], perm[:n_te]  # train, val, test
