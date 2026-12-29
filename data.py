import io
import os
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from models import HOME, context_ids

DATA = Path(os.environ.get("SPN_DATA", HOME.parents[1] / "chapter5/Chapter5_BRSC_H100/data"))

CONTEXT = {
    "adult": (25000, .25, .51),
    "census": (1024, .40, .30),
    "credit": (8192, 0, .03),
    "german": (600, 0, .05),
    "spam": (1024, 0, .24),
    "diabetes": (2048, .25, .06),
    "synthetic": (2048, .03, 1.0),
}
FIGURE2 = {
    "adult": (2048, .30, .255),
    "census": (1536, .30, .30),
    "diabetes": (2048, .20, .09),
    "synthetic": (2048, .03, 1.0),
}
FIGURE5 = {
    "adult": (2048, .33, .51),
    "census": (1536, .30, .30),
    "diabetes": (2048, .20, .045),
    "synthetic": (2048, .05, .75),
}


def sample(rows, y, limit, seed):
    if len(rows) <= limit:
        return rows
    return train_test_split(rows, train_size=limit, stratify=y[rows], random_state=seed)[0]


def preprocess(df, y, tr, te, regular=None):
    if np.intersect1d(tr, te).size or np.unique(te).size != len(te):
        raise ValueError("Invalid split")
    if regular is None:
        regular = len(tr)
    num = df.select_dtypes(include="number").columns.tolist()
    cat = [c for c in df if c not in num]
    imp = SimpleImputer(strategy="median", keep_empty_features=True)
    raw = imp.fit_transform(df.iloc[tr[:regular]][num])
    sc = StandardScaler().fit(raw)
    if cat:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        enc.fit(df.iloc[tr][cat].astype("string").fillna("__NA__"))

    def encode(rows):
        a = sc.transform(imp.transform(df.iloc[rows][num]))
        if cat:
            b = enc.transform(df.iloc[rows][cat].astype("string").fillna("__NA__"))
            a = np.column_stack((a, b))
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite features")
        return a.astype(np.float32)

    return dict(x=encode(tr), y=y[tr], t=encode(te), yt=y[te], tr=tr, te=te,
                regular=regular, cols=np.array(num + cat), cat=np.arange(len(num), len(df.columns)),
                scale=sc.scale_, center=sc.mean_, action=np.array([i for i in range(len(num))
                if np.unique(raw[:, i]).size > 2], dtype=int))


def read_strategic(ds):
    if ds == "adult":
        names = ("age workclass fnlwgt education education_num marital_status occupation "
                 "relationship race sex capital_gain capital_loss hours_per_week native_country income").split()
        with zipfile.ZipFile(DATA / "Adult/adult.zip") as src:
            df = pd.concat([pd.read_csv(src.open("adult." + part), header=None, names=names,
                                        skipinitialspace=True, comment="|") for part in ("data", "test")],
                           ignore_index=True)
        for col in df.select_dtypes(include="object"):
            df[col] = df[col].astype(str).str.strip().str.rstrip(".")
        y = df.pop("income").eq(">50K")
        df = df.replace("?", np.nan)
    elif ds == "census":
        with zipfile.ZipFile(HOME / "inputs/census.zip") as src, tarfile.open(fileobj=io.BytesIO(src.read("census.tar.gz"))) as tar:
            df = pd.concat([pd.read_csv(tar.extractfile("census-income." + k), header=None,
                                        na_values="?", skipinitialspace=True) for k in ("data", "test")], ignore_index=True)
        y = df.pop(41).str.strip().str.rstrip(".").eq("50000+")
        df.columns = df.columns.astype(str)
    elif ds == "credit":
        df = pd.read_excel(DATA / "Credit/default of credit card clients.xls", header=1, engine="xlrd")
        df.columns = df.columns.str.strip()
        y = df.pop("default payment next month").eq(0)
        df = df.drop(columns="ID")
    elif ds == "german":
        df = pd.read_csv(DATA / "German/german.data", sep=r"\s+", header=None)
        df.columns = [f"attr_{i}" for i in range(1, 22)]
        y = df.pop("attr_21").eq(1)
    elif ds == "spam":
        df = pd.read_csv(DATA / "Spam/spambase.data", header=None)
        y = df.pop(57).eq(0)
        df.columns = [f"f_{i}" for i in range(57)]
    elif ds == "diabetes":
        df = pd.read_csv(DATA / "Diabetes/diabetes_binary_health_indicators_BRFSS2015.csv", low_memory=False)
        y = df.pop("Diabetes_binary").eq(0)
    elif ds == "synthetic":
        df = pd.read_csv(DATA / "Synthetic/PS_20174392719_1491204439457_log.csv",
                         dtype={"type": "category", "nameOrig": "string", "nameDest": "string"})
        y = df.pop("isFraud").eq(0)
    else:
        raise KeyError(ds)
    return df, y.to_numpy(dtype=np.int64)


def strategic_data(ds):
    df, y = read_strategic(ds)
    ids = np.arange(len(y))
    boundary = {"adult": 32561, "census": 199523}.get(ds)
    if boundary:
        pool = ids[:boundary]
    else:
        pool, _ = train_test_split(ids, test_size=.2, stratify=y, random_state=41173)
    tr, queries = train_test_split(pool, test_size=.2 if boundary else .25,
                                   stratify=y[pool], random_state=41174)
    te = sample(queries, y, 4096 if ds == "synthetic" else 1536, 41175)
    if ds == "german":
        parts = StratifiedKFold(3, shuffle=True, random_state=7161)
        tr = np.concatenate([tr[fold] for _, fold in parts.split(tr, y[tr])])
    elif ds in {"census", "spam", "diabetes"}:
        tr = sample(tr, y, 16384, 41177)
    regular = len(tr)
    if ds == "synthetic":
        initial = sample(tr, y, 32768, 41177)
        regular = len(initial)
        tr = np.r_[initial, np.setdiff1d(tr[y[tr] == 0], initial)]
        extra = sample(np.setdiff1d(queries, te), y, 8192, 7312)
        avail = np.setdiff1d(queries, np.r_[te, extra])
        rng = np.random.default_rng(8631)
        te = rng.permutation(np.concatenate([rng.choice(avail[y[avail] == i], 1000, replace=False) for i in (0, 1)]))
    return dict(ds=ds, **preprocess(df, y, tr, te, regular))


def support(d, seed, size, share):
    y = d["y"]
    n = d["regular"]
    rng = np.random.default_rng(seed + 91)
    if share:
        minority = y == np.bincount(y[:n]).argmin()
        count = round(size * share)
        first = rng.choice(np.flatnonzero(minority), count, replace=False)
        other = rng.choice(np.flatnonzero(~minority), size - count, replace=False)
        return rng.permutation(np.r_[first, other])
    ids = np.arange(n) if size == n else context_ids(y[:n], seed, size)
    if d["ds"] in {"credit", "german"}:
        freq = np.bincount(y[ids])
        minority = ids[y[ids] == freq.argmin()]
        extra = rng.choice(minority, np.ptp(freq), replace=True)
        ids = np.random.default_rng(seed).permutation(np.r_[ids, extra])
    return ids

