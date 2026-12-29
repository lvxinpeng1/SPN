import numpy as np
from sklearn.covariance import LedoitWolf


def mahalanobis_cost(reference, options):
    reference = np.asarray(reference, dtype=float)
    options = np.asarray(options, dtype=float)
    if reference.ndim != 2 or len(reference) < 2 or not reference.shape[1]:
        raise ValueError("Expected a reference matrix with at least two rows")
    if options.ndim != 3 or not options.size or options.shape[2] != reference.shape[1]:
        raise ValueError("Expected options with shape (actions, rows, features)")
    if not np.isfinite(reference).all() or not np.isfinite(options).all():
        raise ValueError("Mahalanobis costs require finite numeric features")

    scale = reference.std(axis=0)
    scale[scale == 0] = 1.0
    standardized = (reference - reference.mean(0)) / scale
    cov = LedoitWolf().fit(standardized).covariance_
    inverse = np.linalg.inv(cov + 1e-6 * np.eye(len(scale)))
    delta = (options - options[0]) / scale
    return np.sqrt(np.maximum(0, (delta @ inverse * delta).sum(-1)))


def best_response(options, scores, costs, price):
    options = np.asarray(options)
    scores = np.asarray(scores, dtype=float)
    costs = np.asarray(costs, dtype=float)
    price = np.asarray(price, dtype=float)
    if options.ndim != 3 or not options.size:
        raise ValueError("Expected options with shape (actions, rows, features)")
    if scores.shape != options.shape[:2] or costs.shape != scores.shape:
        raise ValueError("Scores and costs must have shape (actions, rows)")
    if price.shape not in ((), (options.shape[1],)) or not np.isfinite(price).all() or (price <= 0).any():
        raise ValueError("Expected a positive price or one positive price per row")
    if not np.isfinite(scores).all() or not np.isfinite(costs).all() or (costs < 0).any():
        raise ValueError("Scores and costs must be finite and costs must be nonnegative")
    if np.any(costs[0] != 0):
        raise ValueError("The first option must be the unchanged row with zero cost")

    choice = (scores - price * costs).argmax(axis=0)
    return options[choice, np.arange(options.shape[1])]
