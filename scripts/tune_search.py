"""Brute-force vs adaptive hyperparameter search, on the Dask cluster.

A random forest classifies these stars at ~96% out of the box and barely
needs tuning, so it is the wrong thing to study a search method on. The
interesting model here is a plain SGD logistic classifier: it learns
incrementally (one partial_fit pass at a time), it genuinely needs its
regularisation tuned, and because it is incremental we can stop bad
configurations early. That is exactly what Hyperband does.

Three things get measured, all on the same 16 features (12 from the light
curves plus the 4 catalogue colours):

  1. the random-forest baseline, for reference
  2. brute force: sample N configs, train every one to the full epoch
     budget, keep the best (run in parallel with dask.delayed)
  3. Hyperband (dask-ml): explore configs and kill the losers early

Then a worker sweep (1/2/4/8) on the Hyperband run, and a colour ablation.

    PYTHONPATH=. python scripts/tune_search.py
"""

import os
import json
import time

import numpy as np
from scipy.stats import loguniform, uniform
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import dask
from dask.distributed import Client, LocalCluster
from dask_ml.model_selection import HyperbandSearchCV

from lightcurves.classify import load_features, ALL_FEATURES
from lightcurves.features import FEATURE_NAMES

MAX_ITER = 81          # max partial_fit passes Hyperband gives any one model
SEED = 42


def _to_py(o):
    """numpy -> json-serialisable."""
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(repr(o))


def sgd():
    return SGDClassifier(loss="log", penalty="elasticnet",
                         random_state=SEED, tol=1e-3)


def param_space():
    return {"alpha": loguniform(1e-6, 1e-1), "l1_ratio": uniform(0, 1)}


def sample_configs(n, seed):
    rng = np.random.RandomState(seed)
    sp = param_space()
    return [{k: v.rvs(random_state=rng) for k, v in sp.items()} for _ in range(n)]


def train_one(Xfit, yfit, Xval, yval, params, classes, max_iter):
    """Train one SGD config to the full budget, return its val accuracy."""
    clf = SGDClassifier(loss="log", penalty="elasticnet",
                        random_state=SEED, tol=1e-3, **params)
    for _ in range(max_iter):
        clf.partial_fit(Xfit, yfit, classes=classes)
    return accuracy_score(yval, clf.predict(Xval)), params


def brute_force(Xtr, ytr, classes, n_configs, max_iter):
    """Sample n_configs, train each fully, in parallel on the cluster."""
    Xfit, Xval, yfit, yval = train_test_split(Xtr, ytr, test_size=0.2,
                                              random_state=SEED, stratify=ytr)
    configs = sample_configs(n_configs, seed=SEED + 1)
    tasks = [dask.delayed(train_one)(Xfit, yfit, Xval, yval, c, classes, max_iter)
             for c in configs]
    t0 = time.perf_counter()
    results = dask.compute(*tasks)
    wall = time.perf_counter() - t0
    best_score, best_params = max(results, key=lambda r: r[0])
    return {
        "n_configs": n_configs,
        "partial_fit_calls": n_configs * max_iter,
        "wall_sec": round(wall, 1),
        "best_val": round(float(best_score), 4),
        "best_params": {k: round(float(v), 6) for k, v in best_params.items()},
    }


def hyperband(Xtr, ytr, classes, max_iter):
    search = HyperbandSearchCV(sgd(), param_space(), max_iter=max_iter,
                               aggressiveness=3, random_state=SEED)
    t0 = time.perf_counter()
    search.fit(Xtr, ytr, classes=classes)
    wall = time.perf_counter() - t0
    return search, {
        "n_models": search.metadata["n_models"],
        "partial_fit_calls": search.metadata["partial_fit_calls"],
        "wall_sec": round(wall, 1),
        "best_val": round(float(search.best_score_), 4),
        "best_params": {k: round(float(v), 6) for k, v in search.best_params_.items()},
    }


def main():
    os.makedirs("results", exist_ok=True)
    X, y, df = load_features("data/features.csv", features=ALL_FEATURES)
    classes = np.unique(y)
    Xtr_raw, Xte_raw, ytr, yte = train_test_split(
        X, y, test_size=0.25, random_state=SEED, stratify=y)
    scaler = StandardScaler().fit(Xtr_raw)
    Xtr, Xte = scaler.transform(Xtr_raw), scaler.transform(Xte_raw)
    print("train %d test %d  features %d" % (len(ytr), len(yte), X.shape[1]))

    # random-forest baseline (the foil) on the same 16 features
    rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED)
    rf.fit(Xtr_raw, ytr)
    rf_acc = accuracy_score(yte, rf.predict(Xte_raw))

    # colour ablation: random forest with and without the 4 colours
    Xlc, _, _ = load_features("data/features.csv", features=FEATURE_NAMES)
    Xlc_tr, Xlc_te, _, _ = train_test_split(Xlc, y, test_size=0.25,
                                            random_state=SEED, stratify=y)
    rf_lc = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED)
    rf_lc.fit(Xlc_tr, ytr)
    rf_lc_acc = accuracy_score(yte, rf_lc.predict(Xlc_te))

    cluster = LocalCluster(n_workers=8, threads_per_worker=1,
                           dashboard_address=":8787")
    client = Client(cluster)
    print("dashboard:", client.dashboard_link)

    search, hb = hyperband(Xtr, ytr, classes, MAX_ITER)
    hb_test = accuracy_score(yte, search.best_estimator_.predict(Xte))
    bf = brute_force(Xtr, ytr, classes, n_configs=hb["n_models"], max_iter=MAX_ITER)
    # brute-force best on the held-out test set
    bf_clf = SGDClassifier(loss="log", penalty="elasticnet", random_state=SEED,
                           tol=1e-3, **{k: bf["best_params"][k] for k in bf["best_params"]})
    for _ in range(MAX_ITER):
        bf_clf.partial_fit(Xtr, ytr, classes=classes)
    bf_test = accuracy_score(yte, bf_clf.predict(Xte))

    # worker sweep on the Hyperband search
    sweep = {}
    for nw in [1, 2, 4, 8]:
        c2 = LocalCluster(n_workers=nw, threads_per_worker=1, dashboard_address=None)
        cl2 = Client(c2)
        _, m = hyperband(Xtr, ytr, classes, MAX_ITER)
        sweep[nw] = m["wall_sec"]
        cl2.close(); c2.close()
        print("  workers=%d  %.1fs" % (nw, m["wall_sec"]))

    client.close(); cluster.close()

    metrics = {
        "n_train": len(ytr), "n_test": len(yte), "n_features": X.shape[1],
        "max_iter": MAX_ITER,
        "rf_baseline_acc": round(float(rf_acc), 4),
        "rf_lightcurve_only_acc": round(float(rf_lc_acc), 4),
        "colour_gain": round(float(rf_acc - rf_lc_acc), 4),
        "brute_force": {**bf, "test_acc": round(float(bf_test), 4)},
        "hyperband": {**hb, "test_acc": round(float(hb_test), 4)},
        "compute_ratio": round(bf["partial_fit_calls"] / hb["partial_fit_calls"], 2),
        "worker_sweep_sec": sweep,
    }
    with open("results/search_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=_to_py)
    # the full tournament, for the culling figure
    with open("results/hyperband_history.json", "w") as f:
        json.dump(search.history_, f, default=_to_py)
    print(json.dumps({k: metrics[k] for k in
                     ["rf_baseline_acc", "colour_gain", "compute_ratio"]}, indent=2))
    print("brute force:", bf["partial_fit_calls"], "epochs", bf["wall_sec"], "s")
    print("hyperband:  ", hb["partial_fit_calls"], "epochs", hb["wall_sec"], "s",
          "->", hb["n_models"], "models")
    print("wrote results/search_metrics.json")


if __name__ == "__main__":
    main()
