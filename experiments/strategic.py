import numpy as np

from models.predictors import catboost_predict, drift_predict, paired_model, probability
from strategy.contexts import SIZES, context_orders
from strategy.simulation import Simulation

MODES = ("mah", "euc", "noisy", "hete")


def metrics(y, scores, errors=False):
    pred = scores > .5
    output = {"ACC": 100 * np.mean(pred == y)}
    if errors:
        fp = np.sum(pred & (y == 0))
        output["FPE"] = 100 * fp / len(y)
        output["FPR"] = 100 * fp / np.sum(y == 0)
    return output


def main_predictions(sim, x_post, t_post):
    mask = sim.mask(.8)
    mixed = np.where(mask[:, None], t_post, sim.t)
    model = paired_model(sim.x, x_post, sim.y, sim.cat, sim.seed, sim.ds)
    if sim.ds == "census":
        shifted = probability(model, mixed, sim.batch)
        clean = probability(model, sim.t, sim.batch)
    else:
        shifted, clean = probability(model, np.vstack((mixed, sim.t)), sim.batch).reshape(2, sim.n)
    return clean, shifted


def comparison(sim, experiment):
    post = sim.encode(sim.response("mah"))
    x_post, t_post = post[:sim.k], post[sim.k:]
    queries = np.vstack((sim.t, t_post))
    if experiment == "table4":
        clean, mixed = main_predictions(sim, x_post, t_post)
        spn = np.stack((clean, mixed))
        fractions = (0., .8)
    else:
        spn = sim.paired(x_post, queries).reshape(2, sim.n)
        fractions = (0., .25, .5, .75, 1.) if experiment == "figure2" else (0., .2, .5, .8, 1.)
    predictions = {
        "SPN": spn,
        "TabPFN": np.stack((sim.base("clean"), sim.base("mah"))),
    }
    if experiment != "figure2":
        cat = catboost_predict(sim.x, sim.y, queries, sim.cat, sim.seed)
        predictions["CatBoost"] = cat.reshape(2, sim.n)
    if experiment == "table4":
        dr = drift_predict(sim.x, sim.y, queries, sim.seed, strategic=True)
        predictions["DR-TabPFN"] = dr.reshape(2, sim.n)
    for fraction in fractions:
        mask = sim.mask(fraction)
        for name, (before, after) in predictions.items():
            output = np.where(mask, after, before)
            yield dict(model=name, fraction=fraction, **metrics(sim.yt, output, experiment == "figure2"))


def observations(sim):
    raw = sim.rows[:sim.k]
    post = sim.response("mah")
    observed = post[:sim.k]
    x_post = sim.encode(observed)
    t_post = sim.encode(post[sim.k:])
    mixed = np.where(sim.mask(.8)[:, None], t_post, sim.t)
    _, pred = main_predictions(sim, x_post, t_post)
    yield dict(setting="default", **metrics(sim.yt, pred))
    scale = sim.x.std(0).astype(float)
    scale[sim.cat] = 0
    values = {"inaccurate": [], "incomplete": []}
    for repeat in range(3):
        seed = sim.seed + 10007 * repeat
        noise = np.random.default_rng(seed + 713).normal(size=x_post.shape)
        noisy = (x_post + .01 * noise * scale).astype(np.float32)
        visible = np.random.default_rng(seed + 714).uniform(size=raw.shape) < .5
        if sim.ds == "adult":
            visible[:, 7] = visible[:, 2]
        if sim.ds == "synthetic":
            visible[:, 3] = visible[:, 2]
        partial = sim.encode(np.where(visible, observed, raw))
        for key, context in [("inaccurate", noisy), ("incomplete", partial)]:
            pred = sim.paired(context, mixed)
            values[key].append(metrics(sim.yt, pred)["ACC"])
    for key, scores in values.items():
        yield dict(setting=key, ACC=np.mean(scores))
    approximate = sim.encode(sim.response("approx")[:sim.k])
    pred = sim.paired(approximate, mixed)
    yield dict(setting="approximate", **metrics(sim.yt, pred))


def context_size(sim, prior):
    response = sim.encode(sim.response("mah")[:sim.k])
    orders = context_orders(
        sim.x, response, sim.y, sim.ids, sim.cat, sim.ds, sim.seed, sim.batch, prior
    )
    for key in MODES:
        post = sim.encode(sim.response(key))
        queries = np.vstack((sim.t, post[sim.k:]))
        for k in SIZES:
            values = {fraction: [] for fraction in (.5, .8, 1.)}
            for order in orders:
                subset = np.asarray(order[:k])
                pred = sim.paired(post[:sim.k], queries, subset).reshape(2, sim.n)
                for fraction in values:
                    output = np.where(sim.mask(fraction), pred[1], pred[0])
                    values[fraction].append(metrics(sim.yt, output)["ACC"])
            for fraction, scores in values.items():
                yield dict(context=key, k=k, fraction=fraction, ACC=np.mean(scores))


def transfer(sim):
    post = {key: sim.encode(sim.response(key)) for key in MODES}
    queries = np.vstack([sim.t] + [post[key][sim.k:] for key in MODES])
    bounds = [round(sim.n * f) for f in (.2, .4, .6, .8)]
    group = np.searchsorted(bounds, sim.rank, side="right")
    baseline = np.stack([sim.base(key) for key in ("clean", *MODES)])

    def scenario(probabilities, index):
        if index == 5:
            return probabilities[(group + 1) % 5, np.arange(sim.n)]
        return np.where(sim.mask(.8), probabilities[index], probabilities[0])

    for key in MODES:
        paired = sim.paired(post[key][:sim.k], queries).reshape(5, sim.n)
        for i, query in enumerate((*MODES, "mix"), start=1):
            for name, pred in [("SPN", paired), ("TabPFN", baseline)]:
                output = scenario(pred, i)
                yield dict(context=key, query=query, model=name, **metrics(sim.yt, output))


def evaluate(data, seed, experiment):
    sim = Simulation(data, seed, experiment)
    if experiment == "table3":
        return observations(sim)
    if experiment == "figure6":
        prior = .5 if sim.ds == "synthetic" else data["y"][:data["regular"]].mean()
        return context_size(sim, prior)
    if experiment == "figure7":
        return transfer(sim)
    return comparison(sim, experiment)

