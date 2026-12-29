import io
import random
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np


def predict(folder, seed, ensemble, x, y, query):
    import torch
    from tabpfn.best_models import TabPFNModelPathsConfig, get_best_tabpfn

    torch.set_num_threads(2)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    task = "dist_shift_multiclass"
    paths = TabPFNModelPathsConfig(paths=[str(folder / "stable.cpkt")], task_type=task)
    model = get_best_tabpfn(
        task_type=task,
        model_type="best_dist",
        paths_config=paths,
        debug=False,
        device="cuda:0",
        inference_config_overwrite={"N_ensemble_configurations": ensemble},
    )
    model.show_progress = False
    model.seed = seed
    model.fit(x, y, additional_x={"dist_shift_domain": torch.zeros(len(y))})
    if ensemble == 4:
        batches = np.array_split(query, (len(query) + 255) // 256)
    else:
        batches = (query[i:i + 512].copy() for i in range(0, len(query), 512))
    predictions = []
    for batch in batches:
        domain = {"dist_shift_domain": torch.ones(len(batch))}
        predictions.append(np.asarray(model.predict_proba(batch, additional_x=domain))[:, 1])
    return np.concatenate(predictions)


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        stream = io.BytesIO(sys.stdin.buffer.read())
        arrays = [np.load(stream, allow_pickle=False) for _ in range(3)]
        values = predict(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), *arrays)
    output = io.BytesIO()
    np.save(output, values, allow_pickle=False)
    sys.stdout.buffer.write(output.getbuffer())

