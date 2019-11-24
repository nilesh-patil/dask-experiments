"""Pull the real LINEAR variable-star light curves and write them out
one file per star, the same layout the rest of the code expects.

The light curves and the labels come from astroML, which packages the
LINEAR sample from Sesar et al. (2011) and the manual classifications
from Palaversa et al. (2013):

    fetch_LINEAR_sample   raw light curves, [MJD, mag, mag_err] per star
    fetch_LINEAR_geneva   periods, colours and a hand-checked class label

I keep only the labelled stars, join them by LINEAR object id, and write
data/lightcurves/star_<id>.csv plus labels.csv. The class label is the
only thing I take from the catalogue; every feature gets recomputed from
the raw light curve.

    python scripts/fetch_data.py --out data/lightcurves
"""

import os
import argparse

import pandas as pd
from astroML.datasets import fetch_LINEAR_sample, fetch_LINEAR_geneva

from lightcurves.io import write_light_curve

# LINEAR LCtype codes -> readable class names (Palaversa et al. 2013)
LCTYPE = {
    1: "rr_lyrae_ab",
    2: "rr_lyrae_c",
    4: "eclipsing_algol",
    5: "eclipsing_contact",
    6: "delta_scuti",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/lightcurves")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    sample = fetch_LINEAR_sample()
    geneva = fetch_LINEAR_geneva()
    have = set(int(i) for i in sample.ids)

    labels = []
    for row in geneva:
        lid = int(row["LINEARobjectID"])
        code = int(row["LCtype"])
        if lid not in have or code not in LCTYPE:
            continue
        lc = sample[lid]                       # (n_obs, 3): MJD, mag, mag_err
        star_id = "star_%d" % lid
        write_light_curve(os.path.join(args.out, star_id + ".csv"),
                          lc[:, 0], lc[:, 1], lc[:, 2])
        # keep the catalogue period (to check my own recovery) and the
        # catalogue colours (extra features for the classifier later)
        labels.append((star_id, LCTYPE[code], 10.0 ** float(row["logP"]),
                       float(row["ug"]), float(row["gi"]),
                       float(row["iK"]), float(row["JK"])))

    cols = ["star_id", "label", "catalog_period", "ug", "gi", "iK", "JK"]
    pd.DataFrame(labels, columns=cols).to_csv(
        os.path.join(args.out, "labels.csv"), index=False)
    counts = pd.Series([row[1] for row in labels]).value_counts()
    print("wrote %d light curves to %s" % (len(labels), args.out))
    print(counts.to_string())


if __name__ == "__main__":
    main()
