import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

from models.predictors import spn

SIZES = (10, 20, 35, 50, 70, 80)


def representative_order(x, y, cat, pool, rng):
    categorical = np.isin(np.arange(x.shape[1]), cat)
    values = x[pool].astype(float)
    numeric = values[:, ~categorical]
    scale = np.maximum(numeric.std(0), 1e-8)
    z = np.clip((numeric - numeric.mean(0)) / scale, -4, 4)
    if categorical.any():
        hot = OneHotEncoder(sparse_output=False).fit_transform(values[:, categorical])
        z = np.column_stack((z, hot))
    left, right = rng.integers(len(pool), size=(2, 2048))
    bandwidth = max(np.median(np.linalg.norm(z[left] - z[right], axis=1)), 1e-8)
    projection = rng.normal(size=(z.shape[1], 160))
    offset = rng.uniform(0, 2 * np.pi, size=160)
    phi = np.cos(z @ projection / bandwidth + offset).astype(np.float32)
    groups = []
    for label in (0, 1):
        positions = np.flatnonzero(y[pool] == label)
        a = phi[positions]
        centered = a - a.mean(0)
        norm = (centered ** 2).sum(1)
        total = np.zeros(phi.shape[1], dtype=np.float32)
        chosen = []
        for _ in range(min(len(positions), SIZES[-1])):
            i = np.argmin(norm + 2 * (centered @ total))
            total += centered[i]
            norm[i] = np.inf
            chosen.append(pool[positions[i]])
        groups.append(np.asarray(chosen, dtype=int))
    return groups


def extend_context(x, y, cat, pool, prior, loss, seed):
    rng = np.random.default_rng(seed + 1)
    ranked = representative_order(x, y, cat, pool, rng)
    groups = [pool[y[pool] == label] for label in (0, 1)]
    prefix = np.empty(0, dtype=int)
    for k in SIZES:
        count = k - len(prefix)
        available = [np.setdiff1d(g, prefix) for g in groups]
        ordered = [g[~np.isin(g, prefix)] for g in ranked]
        minimum = int(len(prefix) == 0)
        lower = max(minimum, count - len(available[0]))
        upper = min(count - minimum, len(available[1]))
        candidates = {}
        for share in (y.mean(), prior, .5):
            positive = int(np.clip(round(share * k) - y[prefix].sum(), lower, upper))
            for draw in range(3):
                source = ordered if draw == 0 else [rng.permutation(g) for g in available]
                block = np.concatenate((source[0][:count - positive], source[1][:positive]))
                sequence = np.concatenate((prefix, rng.permutation(block)))
                candidates.setdefault(tuple(np.sort(sequence)), sequence)
        prefix = min(candidates.values(), key=loss)
    return prefix


def continue_order(initial, groups, y, prior, rng):
    rest = [rng.permutation(np.setdiff1d(g, initial)) for g in groups]
    counts = (0, 0)
    order = initial.copy()
    for k in SIZES[1:]:
        positive = int(round(prior * k) - y[order].sum())
        add = (k - len(order) - positive, positive)
        block = np.concatenate([g[a:a + n] for g, a, n in zip(rest, counts, add)])
        counts = tuple(a + n for a, n in zip(counts, add))
        order = np.concatenate((order, rng.permutation(block)))
    return order


def select_order(x, y, cat, pool, prior, loss, seed):
    rng = np.random.default_rng(seed + 83)
    groups = [pool[y[pool] == label] for label in (0, 1)]
    starts = []
    for i in range(24):
        if i % 4 == 0:
            source = representative_order(x, y, cat, pool, rng)
        else:
            source = [rng.permutation(g) for g in groups]
        share = prior if (i // 4) % 2 == 0 else .5
        positive = round(share * SIZES[0])
        block = np.concatenate((source[0][:SIZES[0] - positive], source[1][:positive]))
        starts.append(rng.permutation(block))
    initial = min(starts, key=loss)
    paths = [continue_order(initial, groups, y, prior, rng)]
    rng = np.random.default_rng(seed + 433)
    paths.extend(continue_order(initial, groups, y, prior, rng) for _ in range(3))
    return min(paths, key=lambda order: np.mean([loss(order[:k]) for k in SIZES[1:]]))


def context_orders(x, post, y, ids, cat, dataset, seed, batch, prior):
    rows = np.sort(np.unique(ids, return_index=True)[1])
    repeats = 10 if dataset == "spam" else 3
    select = select_order if dataset == "spam" else extend_context
    orders = []
    for repeat in range(repeats):
        split_seed = seed + 14913 + repeat * 3521
        pool, panel = train_test_split(
            rows,
            test_size=min(1024, round(.25 * len(rows))),
            stratify=y[rows],
            random_state=split_seed,
        )
        query = np.vstack((x[panel], post[panel]))
        target = y[panel].astype(float)
        weights = np.where(target == 1, prior / target.sum(), (1 - prior) / (len(panel) - target.sum()))

        def loss(index):
            p = spn(x[index], post[index], y[index], cat, seed, dataset, query, batch).reshape(2, -1)
            error = (((p > .5) != target) * weights).sum(1)
            brier = ((p - target) ** 2 * weights).sum(1)
            return float(np.dot([.2, .8], .5 * error + .5 * brier))

        order = select(x, y, cat, pool, prior, loss, split_seed)
        if len(np.unique(ids[order])) != SIZES[-1] or not np.isin(order, pool).all():
            raise ValueError("Invalid training context")
        orders.append(order)
    return orders

