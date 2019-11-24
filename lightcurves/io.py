"""Read and write the per-star light-curve files.

One CSV per star, three columns: time, mag, mag_err. Boring on purpose -
the files are just there so the feature step has something on disk to glob
and chew through in parallel.
"""

import os
import glob

import pandas as pd


def write_light_curve(path, time, mag, mag_err):
    df = pd.DataFrame({"time": time, "mag": mag, "mag_err": mag_err})
    df.to_csv(path, index=False)


def read_light_curve(path):
    df = pd.read_csv(path)
    return df["time"].values, df["mag"].values, df["mag_err"].values


def star_id_from_path(path):
    """star_000123.csv -> 'star_000123'"""
    return os.path.splitext(os.path.basename(path))[0]


def list_light_curves(data_dir):
    return sorted(glob.glob(os.path.join(data_dir, "star_*.csv")))
