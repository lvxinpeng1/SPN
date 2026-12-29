import numpy as np


def original(d, rows):
    raw = rows.astype(np.float64)
    num = len(d["scale"])
    raw[:, :num] = raw[:, :num] * d["scale"] + d["center"]
    if d["ds"] not in {"synthetic", "spam"}:
        raw[:, :num] = np.rint(raw[:, :num])
    return raw


def encode(d, raw):
    a = raw.copy()
    num = len(d["scale"])
    a[:, :num] = (a[:, :num] - d["center"]) / d["scale"]
    return a.astype(np.float32)


def balance(raw):
    return raw[:, 3].astype(np.int64) - raw[:, 4].astype(np.int64)


class Features:
    def __init__(self, data, context):
        self.data = data
        dataset = data["ds"]
        drop = {
            "adult": {"education", "fnlwgt"},
            "synthetic": {"nameOrig", "nameDest", "isFlaggedFraud", "newbalanceOrig", "newbalanceDest"},
        }.get(dataset, set())
        self.indices = [i for i, col in enumerate(data["cols"]) if col not in drop]
        self.cat = [self.indices.index(i) for i in data["cat"] if i in self.indices]
        if dataset == "credit":
            self.cat = [1, 2, 3]
        elif dataset == "adult":
            net = balance(original(data, context))
            self.net, self.count = np.unique(net, return_counts=True)

    def __call__(self, a):
        x = a[:, self.indices]
        if self.data["ds"] == "adult":
            raw = original(self.data, a)
            age, _, edu, gain, loss, hours = raw.T[:6]
            married = np.isin(raw[:, 8], [1, 2])
            experience = age - edu - 6
            net = balance(raw)
            i = np.searchsorted(self.net, net)
            clipped = np.minimum(i, len(self.net) - 1)
            freq = np.where(self.net[clipped] == net, self.count[clipped], 0)
            x = np.column_stack((
                x, gain > 0, loss > 0, np.log1p(gain), np.log1p(loss), hours == 40,
                hours >= 50, experience, edu >= 13, edu >= 14, hours < 35,
                hours * edu, married, married * edu, married * gain, married * loss,
                gain - loss, (gain > 0) & (gain <= 5000), (loss > 0) & (loss <= 1800),
                np.maximum(0, experience) * hours, np.sign(net) * np.log1p(freq), i,
                np.sign(net), np.log1p(np.abs(net)),
            ))
        elif self.data["ds"] == "credit":
            raw = original(self.data, a)
            status, bills, paid = raw[:, 5:11], raw[:, 11:17], raw[:, 17:23]
            x = np.column_stack((
                x, bills.mean(1) / np.maximum(raw[:, 0], 1), status.max(1),
                (status > 0).sum(1), (paid > 0).sum(1), np.log1p(paid.sum(1)),
            ))
        return x.astype(np.float32, copy=False)

