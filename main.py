import argparse
import os
import sys

sys.dont_write_bytecode = True
os.environ.update(
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="2",
    MKL_NUM_THREADS="1",
    NUMEXPR_NUM_THREADS="1",
    TABPFN_DISABLE_TELEMETRY="1",
    TABPFN_DISABLE_VERSION_CHECK="1",
    HF_HUB_OFFLINE="1",
)

import numpy as np

from data.datasets import strategic_data
from experiments import benchmark, strategic
from settings import CONTEXT, FIGURE2, FIGURE5

TASKS = {
    "table1": benchmark.DATASETS,
    "table3": tuple(CONTEXT),
    "table4": tuple(CONTEXT),
    "figure2": tuple(FIGURE2),
    "figure5": tuple(FIGURE5),
    "figure6": tuple(CONTEXT),
    "figure7": tuple(CONTEXT),
}


def run(task, ds):
    if task == "table1":
        seeds = range(2026, 2056 if ds == "pima" else 2031)
        scores = [benchmark.evaluate(ds, seed) for seed in seeds]
        for name in scores[0]:
            yield dict(model=name, AUC=np.mean([row[name] for row in scores]))
    else:
        data = strategic_data(ds)
        seeds = (9461, 9462, 9463) if ds == "german" else (9310,)
        runs = [strategic.evaluate(data, seed, task) for seed in seeds]
        for rows in zip(*runs, strict=True):
            row = rows[0].copy()
            for metric in ("ACC", "FPE", "FPR"):
                if metric in row:
                    row[metric] = np.mean([r[metric] for r in rows])
            yield row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("dataset", nargs="*")
    args = parser.parse_args()
    datasets = [("synthetic" if name.lower() == "paysim" else name.lower()) for name in args.dataset]
    names = TASKS[args.task]
    if set(datasets) - set(names):
        parser.error(", ".join(names))
    for ds in datasets or names:
        for row in run(args.task, ds):
            label = "PaySim" if ds == "synthetic" else ds
            fields = [f"{k}={v:.4f}" if k in {"ACC", "FPE", "FPR", "AUC"} else f"{k}={v}"
                      for k, v in row.items()]
            print(args.task, label, *fields, flush=True)


if __name__ == "__main__":
    main()

