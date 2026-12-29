import gc
import io
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

HOME = Path(os.environ.get("SPN_HOME", Path(__file__).resolve().parents[1] / "spn")).resolve()


def context_ids(y, seed, size):
    ids = np.arange(len(y))
    if size >= len(y):
        return np.random.default_rng(seed).permutation(ids)
    return train_test_split(ids, train_size=size, stratify=y, random_state=seed + 91)[0]


@lru_cache(maxsize=1)
def backbone(checkpoint):
    from tabpfn import TabPFNClassifier
    from tabpfn.base import ClassifierModelSpecs

    model = TabPFNClassifier(
        model_path=str(checkpoint), device="cuda", random_state=0, n_estimators=4,
        n_preprocessing_jobs=1,
    )
    model._initialize_model_variables()
    return ClassifierModelSpecs(model.models_[0], model.configs_[0], model.inference_config_)


def fit(x, y, cat, seed, dataset):
    import torch
    from tabpfn import TabPFNClassifier

    torch.set_num_threads(2)
    torch.manual_seed(seed)
    np.random.seed(seed)
    variant = {"blood": "variant", "heart": "default-2"}.get(dataset, "default")
    folder = HOME / ("weights" if variant == "default" else "joint_v2/models")
    checkpoint = folder / f"tabpfn-v2.5-classifier-v2.5_{variant}.ckpt"
    config = {}
    if dataset in {"blood", "heart", "coil", "pima"}:
        config["FINGERPRINT_FEATURE"] = False
    return TabPFNClassifier(
        model_path=backbone(checkpoint),
        device="cuda",
        n_estimators=4,
        categorical_features_indices=list(map(int, cat)),
        random_state=int(seed),
        n_preprocessing_jobs=1,
        fit_mode="fit_preprocessors",
        inference_config=config,
    ).fit(x, y)


def probability(model, x, batch):
    values = np.concatenate([
        model.predict_proba(x[i:i + batch])[:, 1] for i in range(0, len(x), batch)
    ])
    if not ((values >= 0) & (values <= 1)).all():
        raise ValueError("Invalid probabilities")
    return values


def paired_model(x, response, y, cat, seed, dataset):
    pairs = np.stack((x, response), axis=1).reshape(2 * len(x), -1)
    return fit(pairs, np.repeat(y, 2), cat, seed, dataset)


def spn(x, response, y, cat, seed, dataset, query, batch):
    model = paired_model(x, response, y, cat, seed, dataset)
    return probability(model, query, batch)


def catboost_predict(x, y, query, cat, seed):
    import pandas as pd

    deps = str(HOME / "classic/deps")
    if deps not in sys.path:
        sys.path.insert(0, deps)
    from catboost import CatBoostClassifier

    cols = [f"c{i}" for i in range(x.shape[1])]
    train = pd.DataFrame(x.copy(), columns=cols)
    test = pd.DataFrame(query.copy(), columns=cols)
    for j in cat:
        values = np.unique(x[:, j])
        ix = np.searchsorted(values, query[:, j])
        known = values[ix.clip(max=len(values) - 1)] == query[:, j]
        train[cols[j]] = np.searchsorted(values, x[:, j]).astype("int32")
        test[cols[j]] = np.where(known, ix, -1).astype("int32")
    model = CatBoostClassifier(
        iterations=200,
        depth=6,
        learning_rate=0.1,
        loss_function="Logloss",
        cat_features=list(map(int, cat)),
        thread_count=1,
        random_seed=seed,
        task_type="CPU",
        allow_writing_files=False,
        verbose=False,
    )
    return model.fit(train, y).predict_proba(test)[:, 1]


def drift_predict(x, y, query, seed, strategic=False):
    import torch

    gc.collect()
    torch.cuda.empty_cache()
    if strategic and len(y) > 2048:
        rows = context_ids(y, seed, 2048)
        x, y = x[rows], y[rows]
    stream = io.BytesIO()
    for array in (x, y, query):
        np.save(stream, array, allow_pickle=False)
    drift = HOME / "drift"
    paths = [drift / name for name in ("version", "repo", "deps")]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)))
    python = os.environ.get("DR_PYTHON", sys.executable)
    script = Path(__file__).with_name("drift.py")
    process = subprocess.run(
        [python, "-B", str(script), str(drift), str(seed), "4" if strategic else "32"],
        input=stream.getvalue(), stdout=subprocess.PIPE, env=env, check=True,
    )
    return np.load(io.BytesIO(process.stdout), allow_pickle=False)

