# dask-experiments

Me learning Dask, with real variable-star light curves as the excuse.

I kept hitting the same wall in my own work: a slow `for` loop over a few
thousand files, every iteration independent, and one core doing all of it
while the other seven sat there. So I picked a self-contained problem with
that exact shape and used it to actually learn how Dask schedules work,
instead of skimming the docs and forgetting them.

The problem: take a pile of light curves, extract the usual features from
each one (period, amplitude, a few shape statistics), then train a
classifier to tell the star types apart. The feature step is the part that
loops, and it is embarrassingly parallel - each star is on its own.

## The data

Real light curves from the LINEAR survey, pulled through
[astroML](https://www.astroml.org/), which packages the sample from Sesar
et al. (2011) with the hand-checked classifications from Palaversa et al.
(2013). That gives about 5,200 stars across five classes: RR Lyrae (both
ab and c types), the two flavours of eclipsing binary (contact and Algol),
and a small pile of Delta Scuti. The only thing I take from the catalogue
is the class label and, to check my own work, its period. Every feature is
recomputed from the raw light curve.

## What's here

    lightcurves/        the actual code
      features.py       one light curve -> a feature vector (the slow bit)
      pipeline.py       run the feature step serial vs with dask.delayed
      classify.py       feature loaders + the random-forest baseline
      io.py             read/write the per-star csv files
    scripts/
      fetch_data.py     download LINEAR, write one csv per star + the colours
      run_extraction.py  time the feature step three ways
      train_rf.py       random forest + a plain grid search, timed
      tune_search.py    brute-force vs Hyperband adaptive search on the cluster
    notebooks/          the two writeups, with the dashboard screenshots
    notes.md            what I figured out as I went

## Running it

```
conda env create -f environment.yml
conda activate dask-experiments

python scripts/fetch_data.py --out data/lightcurves
PYTHONPATH=. python scripts/run_extraction.py
PYTHONPATH=. python scripts/train_rf.py
PYTHONPATH=. python scripts/tune_search.py
```

The science is real but deliberately small: a dozen hand-picked features
and an off-the-shelf forest, not a research pipeline. The Dask is the point
- the schedulers, the graph, the dashboard and the timings are all the real
thing, which is what I wanted to learn.

## Writeups

I turned the two notebooks into blog posts:

- One core, seven idle - https://www.nilesh42.science/posts/dask-parallel-light-curves/
- Most of a hyperparameter search is wasted - https://www.nilesh42.science/posts/dask-hyperband-variable-stars/
