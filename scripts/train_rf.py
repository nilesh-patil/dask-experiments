"""Train and tune the random forest, and time where Dask actually helps.

The single fit is small and fast - distributing it would only add
overhead. The grid search is 24 parameter points by 5 folds = 120
independent fits, and that is the part worth fanning out. We time the
search both ways: a plain serial sweep, and the same sweep handed to the
Dask joblib backend on an 8-worker LocalCluster.

    PYTHONPATH=. python scripts/train_rf.py
"""

import os
import json
import time

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from dask.distributed import Client, LocalCluster

from lightcurves.classify import load_features, split, param_grid
from lightcurves.features import FEATURE_NAMES

N_WORKERS = 8


def main():
    os.makedirs("results", exist_ok=True)
    X, y, _ = load_features("data/features.csv")
    Xtr, Xte, ytr, yte = split(X, y)
    labels = sorted(np.unique(y))
    print("train %d  test %d  classes %s" % (len(ytr), len(yte), labels))

    # one ordinary fit - the baseline the search is built on
    rf = RandomForestClassifier(n_estimators=300, n_jobs=1, random_state=42)
    t0 = time.perf_counter()
    rf.fit(Xtr, ytr)
    single_fit = time.perf_counter() - t0
    base_acc = accuracy_score(yte, rf.predict(Xte))
    print("single fit (1 core)  %.2fs   test acc %.3f" % (single_fit, base_acc))

    grid = param_grid()
    n_fits = 5 * int(np.prod([len(v) for v in grid.values()]))

    # serial grid search
    gs = GridSearchCV(
        RandomForestClassifier(n_jobs=1, random_state=42),
        grid, cv=5, n_jobs=1,
    )
    t0 = time.perf_counter()
    gs.fit(Xtr, ytr)
    serial_search = time.perf_counter() - t0
    print("serial search   %.1fs  (%d fits)" % (serial_search, n_fits))

    # same search on the Dask cluster
    cluster = LocalCluster(n_workers=N_WORKERS, threads_per_worker=1,
                           dashboard_address=":8787")
    client = Client(cluster)
    print("dashboard:", client.dashboard_link)
    gs_dask = GridSearchCV(
        RandomForestClassifier(n_jobs=1, random_state=42),
        grid, cv=5, n_jobs=-1,
    )
    t0 = time.perf_counter()
    with joblib.parallel_backend("dask"):
        gs_dask.fit(Xtr, ytr)
    dask_search = time.perf_counter() - t0
    print("dask search     %.1fs" % dask_search)
    client.close()
    cluster.close()

    best = gs.best_estimator_
    yhat = best.predict(Xte)
    test_acc = accuracy_score(yte, yhat)
    cm = confusion_matrix(yte, yhat, labels=labels)
    report = classification_report(yte, yhat, labels=labels, output_dict=True)
    imp = dict(zip(FEATURE_NAMES, best.feature_importances_.round(4).tolist()))

    metrics = {
        "n_train": len(ytr),
        "n_test": len(yte),
        "labels": labels,
        "n_fits": n_fits,
        "single_fit_sec": round(single_fit, 2),
        "serial_search_sec": round(serial_search, 1),
        "dask_search_sec": round(dask_search, 1),
        "search_speedup": round(serial_search / dask_search, 2),
        "best_params": gs.best_params_,
        "cv_best_score": round(gs.best_score_, 4),
        "test_accuracy": round(test_acc, 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "feature_importances": imp,
    }
    with open("results/rf_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("\ntest accuracy %.3f   search speedup %.2fx"
          % (test_acc, metrics["search_speedup"]))
    print("wrote results/rf_metrics.json")


if __name__ == "__main__":
    main()
