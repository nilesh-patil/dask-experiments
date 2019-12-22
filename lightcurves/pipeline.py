"""Feature extraction over a whole directory of light curves.

Two ways to run the same work:

    extract_serial   plain for-loop, one star at a time, one core
    extract_dask     the identical per-star function wrapped in
                     dask.delayed so the scheduler can fan it out

The per-star function is the same in both. That is the whole trick - you
do not rewrite the science to parallelise it, you just stop calling it in
a loop yourself and let Dask build the graph.
"""

import time as _time

import pandas as pd
import dask

from .features import extract_features
from .io import read_light_curve, list_light_curves, star_id_from_path


def features_for_file(path):
    """Read one light-curve file and return its features as a dict.
    This is the unit of work - everything else just schedules it."""
    t, m, e = read_light_curve(path)
    row = {"star_id": star_id_from_path(path)}
    row.update(extract_features(t, m, e))
    return row


def extract_serial(data_dir):
    """Loop over every file on one core."""
    paths = list_light_curves(data_dir)
    rows = [features_for_file(p) for p in paths]
    return pd.DataFrame(rows).set_index("star_id")


def extract_dask(data_dir, scheduler=None):
    """Same work, built as a graph of independent delayed tasks.

    Pass scheduler=None to use whatever Client is connected (the
    distributed scheduler), or "threads"/"processes" for the local
    schedulers without a cluster.
    """
    paths = list_light_curves(data_dir)
    tasks = [dask.delayed(features_for_file)(p) for p in paths]
    rows = dask.compute(*tasks, scheduler=scheduler)
    return pd.DataFrame(rows).set_index("star_id")


def timed(fn, *args, **kwargs):
    """Run fn, return (result, wall_seconds)."""
    start = _time.perf_counter()
    out = fn(*args, **kwargs)
    return out, _time.perf_counter() - start
