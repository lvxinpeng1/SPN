import numpy as np

from .context import paired_context


def fit_spn(x, y, response, *, checkpoint, categorical_features=(), device="cuda", random_state=0):
    from tabpfn import TabPFNClassifier

    pairs, labels = paired_context(x, y, response)
    return TabPFNClassifier(
        model_path=str(checkpoint),
        device=device,
        n_estimators=4,
        categorical_features_indices=list(map(int, categorical_features)),
        random_state=random_state,
        n_preprocessing_jobs=1,
        fit_mode="fit_preprocessors",
    ).fit(pairs, labels)


def probability(model, query, batch_size=2048):
    query = np.asarray(query)
    if query.ndim != 2 or not query.size or batch_size < 1:
        raise ValueError("Expected a nonempty query matrix and a positive batch size")
    if len(model.classes_) != 2:
        raise ValueError("Use model.predict_proba for multiclass predictions")
    values = np.concatenate([
        model.predict_proba(query[i:i + batch_size])[:, 1]
        for i in range(0, len(query), batch_size)
    ])
    if not ((values >= 0) & (values <= 1)).all():
        raise ValueError("Invalid probabilities")
    return values
