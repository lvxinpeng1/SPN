import numpy as np

from data.datasets import support
from data.features import Features
from models.predictors import fit, probability, spn
from settings import CONTEXT, FIGURE2, FIGURE5
from strategy.actions import Actions


def unique_actions(options, cost):
    count, n = cost.shape
    index = np.tile(np.arange(n), (count, 1))
    unique = cost > 0
    unique[0] = True
    offset = n
    for i in range(1, count):
        for j in range(1, i):
            rows = np.flatnonzero(unique[i] & (cost[j] > 0) & (np.abs(cost[j] - cost[i]) < 1e-8))
            same = rows[(options[i, rows] == options[j, rows]).all(1)]
            index[i, same] = index[j, same]
            unique[i, same] = False
        end = offset + unique[i].sum()
        index[i, unique[i]] = np.arange(offset, end)
        offset = end
    return unique, index


def euclidean(data, options):
    names = data["cols"]
    ref = data["x"][:data["regular"]].astype(float)
    cols = np.flatnonzero((options != options[0]).any(axis=(0, 1)))
    square = np.zeros(options.shape[:2])
    for j in cols:
        name = names[j]
        if (data["ds"] == "adult" and name == "education") or name == "newbalanceOrig":
            continue
        if data["ds"] == "adult" and name in {"occupation", "workclass"}:
            for v in np.unique(ref[:, j]):
                scale = np.std(ref[:, j] == v)
                square += ((options[:, :, j] == v) != (options[0, :, j] == v)) / scale**2
        else:
            delta = options[:, :, j].astype(float) - options[0, :, j]
            square += (delta / ref[:, j].std())**2
    return np.sqrt(square)


def utility(dataset, scores):
    if dataset == "adult":
        p = np.clip(scores.astype(float), 1e-6, 1 - 1e-6)
        return np.log(p) - np.log1p(-p)
    if dataset == "diabetes":
        return 1. - scores
    return scores


class Simulation:
    def __init__(self, data, seed, experiment):
        self.ds = data["ds"]
        self.seed = seed
        self.batch = 2048 if self.ds == "census" else 16384
        settings = {"figure2": FIGURE2, "figure5": FIGURE5}.get(experiment, CONTEXT)
        size, share, self.price = settings[self.ds]
        self.ids = support(data, seed, size, share)
        self.y = data["y"][self.ids]
        self.yt = data["yt"]
        self.k, self.n = len(self.y), len(self.yt)
        self.rank = np.argsort(np.random.default_rng(seed + 11).permutation(self.n))
        train = data["x"][self.ids]
        self.rows = np.vstack((train, data["t"]))
        self.encode = Features(data, train)
        self.cat = self.encode.cat
        self.x, self.t = self.encode(train), self.encode(data["t"])
        options, costs, allowed = Actions(data, self.rows).build()
        self.options = options[allowed]
        self.cost = costs[allowed]
        unique, index = unique_actions(options, costs)
        batch = self.encode(options[unique])
        del options, costs
        model = fit(self.x, self.y, self.cat, seed, self.ds)
        self.scores = probability(model, batch, self.batch)[index[allowed]]
        del model, batch
        self.values = utility(self.ds, self.scores)
        self.choice = {"mah": (self.values - self.price * self.cost).argmax(0)}
        if experiment in {"table3", "figure6", "figure7"}:
            eu = euclidean(data, self.options)
            if experiment == "table3":
                self.choice["approx"] = (self.values - self.price * eu**2).argmax(0)
            else:
                self.choice["euc"] = (self.values - self.price * eu).argmax(0)
                self.variable_costs(experiment == "figure7")

    def variable_costs(self, scaled):
        values = self.values.astype(float) * 1.25 / self.price if scaled else self.values
        price = 1.25 if scaled else self.price
        distinct, _ = unique_actions(self.options, self.cost)
        noise = np.random.default_rng(self.seed + 703).normal(size=self.cost.shape)
        personal = np.random.default_rng(self.seed + 702).uniform(.5, 2., self.n + self.k)
        noisy = values + .1 * noise - price * self.cost
        self.choice["noisy"] = np.where(distinct, noisy, -np.inf).argmax(0)
        self.choice["hete"] = (values - personal * self.cost).argmax(0)

    def mask(self, fraction):
        return self.rank < round(self.n * fraction)

    def response(self, key):
        return self.options[self.choice[key], np.arange(len(self.rows))]

    def base(self, key):
        if key == "clean":
            return self.scores[0, self.k:]
        return self.scores[self.choice[key], np.arange(len(self.rows))][self.k:]

    def paired(self, post, query, subset=None):
        rows = slice(None) if subset is None else subset
        return spn(self.x[rows], post[rows], self.y[rows], self.cat, self.seed, self.ds, query, self.batch)

