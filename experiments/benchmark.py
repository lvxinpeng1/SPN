import io
import zipfile

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from data.datasets import context_ids, preprocess, sample
from models.predictors import drift_predict, fit, probability, spn
from settings import HOME

DATASETS = ("bank", "blood", "phishing", "heart", "car", "pima", "coil", "tic")
RATES = {"blood": .95, "heart": .85, "coil": .60, "pima": .60}


def load_frame(ds):
    with zipfile.ZipFile(HOME / "standard/raw" / f"{ds}.zip") as src:
        def read(name, **kwargs):
            return pd.read_csv(io.BytesIO(src.read(name)), **kwargs)

        if ds == "bank":
            with zipfile.ZipFile(io.BytesIO(src.read("bank.zip"))) as bank:
                df = pd.read_csv(bank.open("bank-full.csv"), sep=";")
            y = df.pop("y").eq("yes")
        elif ds == "blood":
            df = read("transfusion.data")
            y = df.pop(df.columns[-1])
        elif ds == "phishing":
            text = src.read("Training Dataset.arff").decode("utf-8-sig")
            cols = [line.split()[1] for line in text.splitlines() if line.lower().startswith("@attribute")]
            df = pd.read_csv(io.StringIO(text.split("@data")[-1]), header=None, names=cols)
            y = df.pop("Result").eq(1)
        elif ds == "heart":
            cols = "age sex cp trestbps chol fbs restecg thalach exang oldpeak slope ca thal num".split()
            df = read("processed.cleveland.data", header=None, names=cols, na_values="?")
            y = df.pop("num").eq(0)
            for col in ("cp", "restecg", "slope", "thal"):
                df[col] = df[col].astype("string")
        elif ds == "car":
            df = read("car.data", header=None)
            y = df.pop(6).ne("unacc")
            levels = ["low med high vhigh", "low med high vhigh", "2 3 4 5more",
                      "2 4 more", "small med big", "low med high"]
            for col, values in enumerate(levels):
                df[col] = df[col].astype(str).map({s: i for i, s in enumerate(values.split())})
        elif ds == "tic":
            df = read("tic-tac-toe.data", header=None)
            y = df.pop(9).eq("positive")
            df = df.apply(lambda c: c.map({"o": -1, "b": 0, "x": 1}))
        elif ds == "coil":
            train = read("ticdata2000.txt", header=None, sep=r"\s+")
            test = read("ticeval2000.txt", header=None, sep=r"\s+")
            target = read("tictgts2000.txt", header=None, sep=r"\s+")
            y = pd.concat([train.pop(85), target[0]], ignore_index=True)
            df = pd.concat([train, test], ignore_index=True)
        else:
            raise KeyError(ds)
    df.columns = df.columns.astype(str)
    return df, y.to_numpy(dtype=np.int64)


def pima(seed):
    def read(name):
        text = (HOME / "joint_v2/pima_check/raw" / name).read_text()
        body = text[text.lower().index("@data") + 5:]
        return pd.read_csv(io.StringIO(body), header=None, float_precision="round_trip")

    df, split = read("pima.arff"), read("split.arff")
    rep, fold = divmod(seed - 2026, 3)
    split = split[(split[2] == rep) & (split[3] == fold)]
    tr, te = (split.loc[split[0] == group, 1].to_numpy(dtype=int) for group in ("TRAIN", "TEST"))
    y = df.pop(8).map({"Yes": 1, "No": 0}).to_numpy(dtype=int)
    raw = df.to_numpy(dtype=np.float64)
    values = raw.copy()
    for col in range(1, 6):
        train = raw[tr, col]
        values[values[:, col] == 0, col] = np.median(train[train > 0])
    return dict(x=values[tr].astype("f"), t=values[te].astype("f"), y=y[tr], yt=y[te],
                tr=tr, te=te, cat=[], raw=raw[tr])


def split_data(ds, seed):
    if ds == "pima":
        return pima(seed)
    df, y = load_frame(ds)
    ids = np.arange(len(y))
    if ds == "coil":
        tr, te = ids[:5822], ids[5822:]
    else:
        pool, hold = train_test_split(ids, test_size=.2, stratify=y, random_state=seed)
        tr = sample(pool, y, 16384, seed + 57)
        te = sample(hold, y, 1024, seed + 42)
    return preprocess(df, y, tr, te)


def raw(d, x):
    return x[:, :len(d["scale"])].astype(float) * d["scale"] + d["center"]


def features(ds, d, x):
    if ds == "pima":
        return x[:, [1, 5, 7]]
    if ds == "blood":
        recent, freq, _, time = np.rint(raw(d, x)).T
        values = [recent, freq / (time + 6), np.log1p(freq),
                  np.log1p((freq + 1) / (time + 6)) - np.log1p(recent / 6)]
    elif ds == "heart":
        age, sex, bp, chol, fbs, peak, ex, z, count = raw(d, x).T
        cp, ecg, slope, thal = x[:, 9:].T
        values = [age, sex, cp == 3, bp, chol, fbs, ecg, peak, ex, z, slope == 0,
                  count > 0, count, thal == 0]
    elif ds == "coil":
        a = np.rint(raw(d, x)).astype(np.int64)
        car = (a[:, 46] >= 6).astype(int)
        liability = (a[:, 43] == 2).astype(int)
        home = np.isin(a[:, 58], [3, 4]).astype(int)
        district = a[:, 30] + a[:, 15] + a[:, 41] - a[:, 17] - a[:, 36] - a[:, 33]
        area = np.digitize(district, [-8, -4, 0, 4, 8, 12])
        values = [2 * car + (a[:, 67] >= 2), liability + home, a[:, 60] > 0,
                  np.digitize(a[:, 42], [3, 5, 7]), area // 2, np.minimum(3, a[:, 64:].sum(1))]
    else:
        return x
    return np.column_stack(values).astype(np.float32)


def costs(options, reference, cols):
    metric = LedoitWolf().fit(reference[:, cols].astype(float)).covariance_
    prec = np.linalg.inv(metric + 1e-6 * np.eye(len(cols)))
    delta = options[:, :, cols].astype(float) - options[0][:, cols][None]
    return np.sqrt(np.maximum(0, (delta @ prec * delta).sum(-1)))


def pima_actions(d, x):
    cols = [1, 2, 5]
    raw_train = d["raw"][:, cols]
    minimum = np.where(raw_train > 0, raw_train, np.inf).min(axis=0)
    options = [x]
    for step in [(5, 0, 0), (0, 3, 0), (0, 0, 1), (5, 3, 1), (10, 6, 2), (15, 9, 3)]:
        step = np.array(step)
        valid = np.all((step == 0) | (raw_train - step >= minimum), axis=1)
        a = x.copy()
        a[:, cols] = np.where(valid[:, None], x[:, cols] - step, x[:, cols])
        options.append(a)
    options = np.stack(options)
    cost = costs(options, x, cols)
    projected = options[:, :, [1, 5, 7]]
    cost[(projected == projected[0]).all(-1)] = 0
    return projected, cost


def actions(ds, d, x):
    if ds == "pima":
        return pima_actions(d, x)
    current, ref = raw(d, x), raw(d, d["x"])
    if ds != "heart":
        current, ref = np.rint(current), np.rint(ref)
    low, high = ref.min(0), ref.max(0)
    options = [x]
    cols = set()

    def change(parts, eligible=None):
        a = x.copy()
        ok = np.ones(len(x), bool) if eligible is None else eligible.copy()
        if ds in {"blood", "heart"}:
            for j, v in parts.items():
                ok &= (v >= low[j] - 1e-5) & (v <= high[j] + 1e-5)
        for j, v in parts.items():
            value = np.clip(v, low[j], high[j]) if ds in {"bank", "coil"} else v
            changed = ok & (np.abs(value - current[:, j]) > 1e-5)
            if changed.any():
                cols.add(j)
                a[changed, j] = (value[changed] - d["center"][j]) / d["scale"][j]
        if np.any(a != x):
            options.append(a)

    if ds == "bank":
        for col, step in [(1, 100), (1, 500), (3, 30), (3, 60), (4, 1)]:
            change({col: current[:, col] + step})
    elif ds == "coil":
        for j in [43, 46, 58]:
            k = j + 21
            valid = (ref[:, j] > 0) & (ref[:, k] == 1)
            freq = np.bincount(ref[valid, j].astype(int))
            price = np.argmax(freq)
            premium, count = current[:, j], current[:, k]
            start = (premium == 0) & (count == 0)
            change({j: np.where(start, price, premium), k: np.where(start, 1, count)})
            for step in [-1, 1]:
                switch = (premium > 0) & (count == 1) & np.isin(premium + step, np.flatnonzero(freq))
                change({j: premium + switch * step})
    elif ds == "blood":
        recent, freq, volume, _ = current.T
        for months in [0, 1, 2, 4, 6]:
            change({0: np.full_like(recent, months), 1: freq + 1, 2: volume + 250}, recent >= months + 2)
        cols = {0, 1}
    elif ds == "heart":
        for step in [1, 2, 3, 5]:
            pressure = {2: current[:, 2] - 4 * step, 3: current[:, 3] - 8 * step}
            exercise = {5: current[:, 5] + 3 * step, 7: current[:, 7] - .2 * step}
            change({**pressure, **exercise})
            change(pressure)
            change(exercise)
    options = np.stack(options)
    cost = costs(options, d["x"], sorted(cols))
    return np.stack([features(ds, d, a) for a in options]), cost


def proposals(d, x):
    cols = d["action"]
    train = d["x"][:, cols].astype(float)
    metric = LedoitWolf().fit(train).covariance_ + 1e-6 * np.eye(len(cols))
    weight = LogisticRegression(max_iter=500, C=1.).fit(d["x"], d["y"]).coef_[0, cols]
    direction = metric @ weight / max(np.sqrt(weight @ metric @ weight), 1e-12)
    z = np.vstack([x, d["t"]])
    lo = np.minimum(z[:, cols], train.min(0))
    hi = np.maximum(z[:, cols], train.max(0))
    options = [z]
    for radius in (.25, .5, 1., 1.5, 2., 3.):
        a = z.copy()
        a[:, cols] = np.clip(z[:, cols] + radius * direction, lo, hi)
        options.append(a)
    options = np.stack(options)
    delta = options[:, :, cols] - z[:, cols]
    sq = np.einsum("rni,ij,rnj->rn", delta, np.linalg.inv(metric), delta, optimize=True)
    return options, np.sqrt(np.maximum(0, sq))


def response(scores, cost, rate):
    margin = np.divide(scores - scores[0], cost, out=np.zeros_like(cost), where=cost > 0)
    best = margin.max(0)
    rank = np.sort(best[best > 1e-9])[::-1]
    if len(rank) < 2:
        return np.zeros(scores.shape[1], dtype=int)
    k = min(int(rate * len(best)), int(.96 * len(rank)))
    price = (rank[k - 1] + rank[k]) / 2
    if price == rank[0]:
        price *= .995
    return (scores - price * cost).argmax(0)


def context(ds, d, seed):
    if ds == "pima":
        return np.arange(len(d["y"]))
    size = {"bank": 8192, "car": 1024, "tic": 1024, "phishing": 1024}.get(ds, len(d["y"]))
    return context_ids(d["y"], seed, size)


def evaluate(ds, seed):
    d = split_data(ds, seed)
    ix = context(ds, d, seed)
    x, y = d["x"][ix], d["y"][ix]
    train, query = features(ds, d, x), features(ds, d, d["t"])
    cat = [] if ds in RATES else d["cat"]
    batch = 4096 if ds in RATES else 2048
    model = fit(train, y, cat, seed, ds)
    if ds in RATES:
        opts, cost = actions(ds, d, x)
        base = probability(model, query, batch)
        scores = np.empty_like(cost)
        scores[:] = probability(model, train, batch)
        i, j = np.where(cost > 0)
        scores[i, j] = probability(model, opts[i, j], batch)
        if ds == "pima":
            scores = 1. - scores
        chosen = response(scores, cost, RATES[ds])
    else:
        if ds == "bank":
            opts, cost = actions(ds, d, x)
            base = probability(model, query, batch)
            price = .025
        else:
            opts, cost = proposals(d, x)
            price = .05
        scores = probability(model, opts.reshape(-1, opts.shape[-1]), batch).reshape(cost.shape)
        if ds != "bank":
            base = scores[0, len(x):]
        chosen = (scores - price * cost).argmax(0)[:len(x)]
    del model
    post = opts[chosen, np.arange(len(y))]
    paired = spn(train, post, y, cat, seed, ds, query, batch)
    drift = drift_predict(train, y, query, seed)
    return {name: 100 * roc_auc_score(d["yt"], p)
            for name, p in [("SPN", paired), ("TabPFN", base), ("DR-TabPFN", drift)]}

