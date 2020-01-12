"""Run the feature extraction three ways and record how long each took.

    serial        plain for-loop, one core
    threads       dask threaded scheduler, 8 workers
    distributed   LocalCluster, 8 single-thread worker processes

Writes data/features.csv (features + label, for the classifier later),
results/timings.json, and a small task-graph picture to figures/.

Run from the repo root so the worker processes can import lightcurves:

    PYTHONPATH=. python scripts/run_extraction.py
"""

import os
import json
import time

import pandas as pd
import dask
from dask.distributed import Client, LocalCluster

from lightcurves.pipeline import features_for_file
from lightcurves.io import list_light_curves

DATA = "data/lightcurves"
N_WORKERS = 8


def build_tasks(paths):
    return [dask.delayed(features_for_file)(p) for p in paths]


def main():
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    paths = list_light_curves(DATA)
    print("%d light curves" % len(paths))

    # serial
    t0 = time.perf_counter()
    rows = [features_for_file(p) for p in paths]
    serial = time.perf_counter() - t0
    print("serial      %6.1fs" % serial)
    feat = pd.DataFrame(rows).set_index("star_id")

    # threaded scheduler
    tasks = build_tasks(paths)
    t0 = time.perf_counter()
    dask.compute(*tasks, scheduler="threads", num_workers=N_WORKERS)
    threads = time.perf_counter() - t0
    print("threads     %6.1fs" % threads)

    # distributed: 8 worker processes
    cluster = LocalCluster(n_workers=N_WORKERS, threads_per_worker=1,
                           dashboard_address=":8787")
    client = Client(cluster)
    print("dashboard:", client.dashboard_link)
    tasks = build_tasks(paths)
    t0 = time.perf_counter()
    dask.compute(*tasks)
    distributed = time.perf_counter() - t0
    print("distributed %6.1fs" % distributed)
    client.close()
    cluster.close()

    # join labels and save the feature table for the classifier
    labels = pd.read_csv(os.path.join(DATA, "labels.csv")).set_index("star_id")
    feat.join(labels).to_csv("data/features.csv")

    timings = {
        "n_stars": len(paths),
        "n_workers": N_WORKERS,
        "serial_sec": round(serial, 2),
        "threads_sec": round(threads, 2),
        "distributed_sec": round(distributed, 2),
        "speedup_threads": round(serial / threads, 2),
        "speedup_distributed": round(serial / distributed, 2),
    }
    with open("results/timings.json", "w") as f:
        json.dump(timings, f, indent=2)
    print(json.dumps(timings, indent=2))

    # a picture of the graph for a handful of files (needs graphviz on PATH)
    try:
        dask.visualize(*build_tasks(paths[:6]),
                       filename="figures/task_graph", format="png")
        print("wrote figures/task_graph.png")
    except Exception as exc:
        print("skipped task graph render:", exc)


if __name__ == "__main__":
    main()
