"""Assemble the two notebooks from source here, so they stay in version
control as plain Python instead of giant json blobs I have to hand-edit.

    PYTHONPATH=. python scripts/build_notebooks.py

Then I run them in Jupyter to fill in the dashboard screenshots.
"""

import os
import nbformat as nbf


def md(text):
    return nbf.v4.new_markdown_cell(text.strip("\n"))


def code(text):
    return nbf.v4.new_code_cell(text.strip("\n"))


def notebook_01():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("""
# Getting the feature loop off one core

I have about 5,200 real LINEAR light curves sitting in `data/lightcurves/`,
one csv per star. Every star needs the same thing done to it: read the
file, run a Lomb-Scargle periodogram, pull out a dozen features. The stars
do not talk to each other, so this is about as parallel as work gets - and
yet the obvious `for` loop does it one at a time on one core.

This notebook is me working out how to hand that loop to Dask.
"""),
        code("""
import time
import dask
from dask.distributed import Client, LocalCluster

from lightcurves.io import list_light_curves
from lightcurves.pipeline import features_for_file

paths = list_light_curves("data/lightcurves")
len(paths)
"""),
        md("""
`features_for_file` is the unit of work. It takes a path and gives back a
dict of features. Nothing about it knows or cares about parallelism.
"""),
        code("""
features_for_file(paths[0])
"""),
        md("""
Here is the baseline: the plain loop, on a slice so the notebook stays
quick. On my machine this is about 60 ms per star, all on one core.
"""),
        code("""
subset = paths[:1500]
t0 = time.perf_counter()
rows = [features_for_file(p) for p in subset]
serial = time.perf_counter() - t0
print("serial: %.1fs for %d stars (%.0f ms/star)"
      % (serial, len(subset), serial / len(subset) * 1000))
"""),
        md("""
## dask.delayed

`dask.delayed` wraps the *same* function and, instead of running it,
records that it should be run. Build one per file and you have a graph of
1,500 independent tasks that nothing has computed yet.
"""),
        code("""
tasks = [dask.delayed(features_for_file)(p) for p in subset]
tasks[0]
"""),
        code("""
# the graph for a handful of files - just independent leaves
dask.visualize(*tasks[:6])
"""),
        md("""
## A local cluster and its dashboard

`LocalCluster` starts a few worker processes on this machine. The Client
hands the graph to the scheduler, which keeps the workers fed. The
dashboard link below is the thing worth watching - the task stream lights
up as the workers chew through the leaves.
"""),
        code("""
cluster = LocalCluster(n_workers=8, threads_per_worker=1)
client = Client(cluster)
client.dashboard_link
"""),
        code("""
t0 = time.perf_counter()
results = dask.compute(*tasks)
parallel = time.perf_counter() - t0
print("distributed: %.1fs   speedup over serial: %.1fx"
      % (parallel, serial / parallel))
"""),
        md("""
![dask dashboard task stream](../figures/dashboard.png)

The task stream above is from the full 5,200-star run. Eight workers,
each bar a `features_for_file` call, the whole thing packed solid with
almost no gaps - which is what you want to see.

Over the full set the numbers were:
"""),
        code("""
import json
json.load(open("results/timings.json"))
"""),
        md("""
The threaded scheduler barely helped: most of the per-star cost is in
the pandas read and the Python glue, which hold the GIL. Switching to
worker *processes* is what actually freed it up. Same graph, different
scheduler, and that one change is the whole speedup.
"""),
        code("""
client.close()
cluster.close()
"""),
    ]
    return nb


def notebook_02():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("""
# A random forest on the light-curve features

Notebook 1 turned about 5,200 light curves into a feature table. Now the
question is whether those features actually separate the star types, and
where Dask fits once the data is this small.
"""),
        code("""
import json
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, confusion_matrix
from dask.distributed import Client, LocalCluster

from lightcurves.classify import load_features, split, param_grid

X, y, df = load_features("data/features.csv")
Xtr, Xte, ytr, yte = split(X, y)
Xtr.shape, Xte.shape
"""),
        md("""
## One fit

The training set is a few thousand rows by 12 features. A random forest
trains on it in a second or two on one core. This is not big data and
pretending otherwise would be silly.
"""),
        code("""
rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)
rf.fit(Xtr, ytr)
print("test accuracy:", round(accuracy_score(yte, rf.predict(Xte)), 3))
"""),
        code("""
import pandas as pd
from lightcurves.features import FEATURE_NAMES
pd.Series(rf.feature_importances_, index=FEATURE_NAMES).sort_values(ascending=False)
"""),
        md("""
Period and amplitude do most of the work, which matches the physics: the
classes were built around their period ranges and how much they vary.

## Where Dask earns its place

The single fit is fast. The grid search is not - 24 parameter points by 5
folds is 120 independent fits, and that pile is the embarrassingly
parallel part. Same `joblib.parallel_backend("dask")` line scales it from
this laptop to a real cluster without touching the sklearn code.
"""),
        code("""
cluster = LocalCluster(n_workers=8, threads_per_worker=1)
client = Client(cluster)

gs = GridSearchCV(RandomForestClassifier(n_jobs=1, random_state=42),
                  param_grid(), cv=5, n_jobs=-1)
with joblib.parallel_backend("dask"):
    gs.fit(Xtr, ytr)
print("best:", gs.best_params_)
print("cv score:", round(gs.best_score_, 3))
"""),
        code("""
client.close()
cluster.close()
"""),
        md("""
The full timings, serial search vs the cluster:
"""),
        code("""
json.load(open("results/rf_metrics.json"))
"""),
        md("""
The forest itself never outgrew one core here. What scaled was the search
around it. The next step - when the *model* stops fitting on one machine
and the fit itself has to be distributed - is a different problem, and the
one I wrote about separately for k-means.
"""),
    ]
    return nb


def main():
    os.makedirs("notebooks", exist_ok=True)
    nbf.write(notebook_01(), "notebooks/01-parallel-feature-extraction.ipynb")
    nbf.write(notebook_02(), "notebooks/02-random-forest-variable-stars.ipynb")
    print("wrote notebooks")


if __name__ == "__main__":
    main()
