import numpy as np
from sklearn.covariance import LedoitWolf

from data.features import encode, original


def precision(reference):
    scale = reference.std(axis=0)
    standardized = (reference - reference.mean(0)) / scale
    cov = LedoitWolf().fit(standardized).covariance_
    return scale, np.linalg.inv(cov + 1e-6 * np.eye(len(scale)))


def distance(delta, inverse):
    return np.sqrt(np.maximum(0, (delta @ inverse * delta).sum(-1)))


class Actions:
    def __init__(self, data, rows):
        self.data = data
        self.rows = rows
        self.raw = original(data, rows)
        self.training = original(data, data["x"][:data["regular"]])
        self.options = [rows]
        self.costs = [np.zeros(len(rows))]
        self.allowed = [True]

    def append(self, option, cost, allowed):
        changed = (option != self.rows).any(1)
        if changed.any():
            self.options.append(option)
            self.costs.append(np.where(changed, cost, 0.0))
            self.allowed.append(allowed)

    def coordinates(self, names):
        self.columns = [list(self.data["cols"]).index(name) for name in names]
        self.start = self.raw[:, self.columns]
        reference = self.training[:, self.columns]
        self.scale, self.inverse = precision(reference)
        self.low = np.minimum(self.start, reference.min(0))
        self.high = np.maximum(self.start, reference.max(0))

    def move(self, changes, radius, allowed):
        target = self.start.copy()
        for j, value in changes.items():
            target[:, j] = value
        target = np.clip(target, self.low, self.high)
        diff = target - self.start
        cost = distance(diff / self.scale, self.inverse)
        market = self.data["ds"] in {"census", "spam"}
        threshold = 1e-8 if market else 1e-9
        live = (cost > threshold) & (cost <= radius + 1e-8)
        if not live.any():
            return
        option = self.rows.copy()
        for j in changes:
            col = self.columns[j]
            active = live & (np.abs(diff[:, j]) > (1e-8 if market else 0))
            value = target[active, j]
            if col < len(self.data["scale"]):
                value = (value - self.data["center"][col]) / self.data["scale"][col]
            option[active, col] = value
        if self.data["ds"] == "synthetic":
            balance, closing = 2, 3
            scale, center = self.data["scale"], self.data["center"]
            delta = (option[:, balance].astype(float) - self.rows[:, balance]) * scale[balance]
            changed = delta != 0
            new = np.maximum(0, self.raw[changed, closing] + delta[changed])
            option[changed, closing] = (new - center[closing]) / scale[closing]
        self.append(option, cost, allowed)

    def adult(self):
        age, _, edu, gain, loss, hours, work, _, _, occupation = self.raw.T[:10]
        paid = ~np.isin(work, [2, 7, 8])
        levels = np.unique(self.training[:, [2, 7]], axis=0)
        jobs = np.unique(self.training[:, 9])
        classes = np.unique(self.training[:, 6])

        def fields(a):
            return np.column_stack((a[:, [5, 2, 3, 4]], a[:, 9, None] == jobs, a[:, 6, None] == classes))

        scale, inverse = precision(fields(self.training))
        start = fields(self.raw)

        def offer(changes, gate, radius, allowed=True):
            raw = self.raw.copy()
            for j, value in changes.items():
                raw[:, j] = value
            if 2 in changes:
                raw[:, 7] = levels[raw[:, 2].astype(int) - 1, 1]
            cost = distance((fields(raw) - start) / scale, inverse)
            live = gate & (cost > 1e-9) & (cost <= radius)
            if live.any():
                option = self.rows.copy()
                changed = live[:, None] & (raw != self.raw)
                option[changed] = encode(self.data, raw)[changed]
                self.append(option, cost, allowed)

        def shift(delta):
            return np.where(hours >= 60, hours, np.clip(hours + delta, 1, 60))

        def study(delta):
            return np.maximum(edu, np.minimum(np.minimum(16, age - 5), edu + delta))

        for delta, radius in [(1, .95), (-1, .95), (4, .95), (-4, .95), (8, 1.65), (16, 2.7)]:
            offer({5: shift(delta)}, paid, radius, delta in {-1, 8, 16})
        offer({2: study(1)}, edu < 16, .95, False)
        offer({2: study(2)}, edu < 16, 1.65)
        for hours_step, level, radius in [(4, 1, .95), (8, 2, 1.65), (16, 2, 2.7)]:
            offer({5: shift(hours_step), 2: study(level)}, paid & (edu < 16), radius, level == 2)
        for rate, g, l, radius in [(.1, 500, 100, .95), (.25, 1500, 250, 1.65)]:
            for sign in [1, -1]:
                new_gain = np.minimum(self.training[:, 3].max(), gain + sign * np.minimum(g, np.rint(gain * rate)))
                new_loss = np.minimum(self.training[:, 4].max(), loss + sign * np.minimum(l, np.rint(loss * rate)))
                offer({3: new_gain, 4: new_loss}, (gain > 0) | (loss > 0), radius)
        exp = age - edu - 6
        skilled = paid & (hours >= 30) & (exp >= 3) & (edu >= 9)
        lead = skilled & (np.isin(occupation, [0, 11]) | (np.isin(occupation, [2, 6]) & (edu >= 10) & (exp >= 5)))
        tech = skilled & (occupation == 12) & (edu >= 11)
        title = np.select([lead, tech], [3., 9.], default=occupation)
        freelance = skilled & (work == 3) & np.isin(occupation, [2, 3, 4, 9, 11, 12, 13]) & (exp >= 5)
        status = np.select([freelance, skilled & (work == 5)], [5., 4.], default=work)
        offer({9: title}, title != occupation, 8)
        offer({6: status}, status != work, 8)
        offer({6: np.where(skilled, 3, work)}, skilled & np.isin(work, [4, 5]), 8)

    def german(self):
        self.coordinates(["attr_2", "attr_5", "attr_8", "attr_1", "attr_6"])
        _, amount, _, bank, savings = self.start.T
        masks = [(0,), (1,), (2,), (3,), (4,), (0, 1), (0, 1, 2), (3, 4),
                 (1, 3), (1, 4), (1, 3, 4), (0, 1, 2, 3, 4)]
        for term, fraction, step, radius in [(3, .1, 1, .95), (6, .2, 1, 1.6), (12, .4, 2, 2.6)]:
            delta = (-term, -np.rint(amount * fraction), -step,
                     np.clip(2 - bank, 0, step), np.clip(3 - savings, 0, step))
            for mask in masks:
                if step == 2 and len(mask) == 5:
                    continue
                target = self.start.copy()
                for j in mask:
                    target[:, j] += delta[j]
                target = np.clip(target, self.low, self.high)
                cost = distance((target - self.start) / self.scale, self.inverse)
                live = (cost > 1e-9) & (cost <= radius + 1e-9)
                if live.any():
                    raw = self.raw[live].copy()
                    raw[:, self.columns] = target[live]
                    option = self.rows.copy()
                    option[np.ix_(live, self.columns)] = encode(self.data, raw)[:, self.columns]
                    self.append(option, cost, set(mask) <= {3, 4})

    def census(self):
        self.coordinates(["5", "39", "16", "17", "18"])
        wage, hours, gain, loss, dividend = self.start.T
        masks = [(0,), (1,), (2,), (3,), (4,), (0, 1), (0, 2), (2, 4), (2, 3, 4),
                 (0, 1, 2), (0, 1, 2, 3, 4)]
        steps = [(50, 4, 600, 75, 200, .8), (150, 8, 2000, 200, 600, 1.5),
                 (400, 16, 6000, 400, 2000, 2.7), (1000, 30, 15000, 1000, 5000, 4.5)]
        for w, h, g, l, div, radius in steps:
            values = [wage + w, np.minimum(52, hours + h), gain + g * (loss == 0),
                      np.maximum(0, loss - l), dividend + div]
            for mask in masks:
                self.move({j: values[j] for j in mask}, radius, radius <= 1.5 and min(mask) >= 2)

    def credit(self):
        self.coordinates(["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6", "BILL_AMT1", "PAY_AMT1"])
        delays = self.start[:, :6]
        bill, paid = self.start.T[6:]
        eligible = delays[:, 0] >= 2
        for months, cash, radius in [(1, 1500, 1.6), (2, 5000, 2.7), (3, 15000, 4.4), (6, 45000, 6.5)]:
            adjusted = np.where((delays >= 2) & eligible[:, None], np.maximum(0, delays - months), delays)
            amount = np.minimum(cash, np.minimum(np.maximum(bill, 0), np.maximum(0, self.high[:, 7] - paid))) * eligible
            for width in (1, 3, 6):
                changes = {j: adjusted[:, j] for j in range(width)}
                self.move(changes, radius, width == 1)
                self.move({**changes, 6: bill - amount, 7: paid + amount}, radius, False)

    def diabetes(self):
        self.coordinates(["GenHlth", "MentHlth", "PhysHlth", "DiffWalk", "BMI", "PhysActivity"])
        general, mental, physical, _, bmi, _ = self.start.T
        for rank, days, units, radius in [(1, 3, 1, 1.), (1, 7, 2, 2.), (2, 14, 4, 3.5), (3, 30, 6, 5.5)]:
            values = (np.minimum(general + rank, 5), np.minimum(mental + days, 30),
                      np.minimum(physical + days, 30), 1, np.maximum(bmi, np.minimum(bmi + units, 50)), 0)
            masks = [(0,), (1,), (2,), (0, 2), (1, 2), (0, 1, 2), (4,), (0, 4), (0, 1, 2, 4)]
            if days >= 7:
                masks += [(3,), (0, 3), (0, 1, 2, 3), (3, 5), (5,), (0, 1, 2, 3, 4, 5)]
            for mask in masks:
                self.move({j: values[j] for j in mask}, radius, days <= 7)

    def spam(self):
        ids = [0, 1, 2, 4, 6, 7, 15, 16, 17, 18, 19, 20, 22, 23, 48, 49, 50, 51, 52, 53, 54, 55, 56]
        self.coordinates([f"f_{i}" for i in ids])
        masks = [range(14), (2, 3, 4, 5), (6, 7, 8, 9, 10), (17, 18), (20, 21, 22),
                 range(14, 20), range(14, 23), range(23)]
        for fraction, radius in [(.1, .75), (.25, 1.5), (.5, 3.), (.9, 6.)]:
            values = np.maximum(0, self.start.T * (1 - fraction))
            values[21] = np.maximum(1, np.rint(values[21]))
            values[22] = np.maximum(values[21], np.rint(values[22]))
            values[20] = np.minimum(values[21], np.maximum(1, values[20]))
            for mask in masks:
                self.move({j: values[j] for j in mask}, radius, fraction <= .5)

    def synthetic(self):
        self.coordinates(["amount", "oldbalanceOrg"])
        amount, balance = self.start.T
        for funds in [5000, 15000, 25000, 35000, 45000, 55000, 75000]:
            radius = .5 if funds == 5000 else 1.2
            self.move({1: balance + funds}, radius, True)
            self.move({1: balance + np.minimum(funds, np.maximum(0, amount * 1.1 - balance))}, radius, True)

    def build(self):
        getattr(self, self.data["ds"])()
        return np.stack(self.options), np.stack(self.costs), np.array(self.allowed)

