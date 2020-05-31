# notes

Running notes to myself while learning Dask. Not polished.

## 2019-11

Starting this because I am tired of watching one core do all the work. The
thing that finally pushed me was a feature-extraction script over a few
thousand light-curve files, every file independent, and `htop` showing one
core pinned and the rest asleep. That is the dumbest possible reason to be
slow.

Read through the Dask docs. Three pieces: dask.array, dask.dataframe, and
dask.delayed. The arrays and dataframes are for when the data does not fit
in memory, which is not my problem - my problem is a slow loop over things
that do fit. That is exactly what delayed is for. Going to use the LINEAR
variable-star set from astroML as the toy problem; it is real data, comes
with labels, and has the right shape (lots of independent files).

## 2019-12

delayed finally clicked. It does not run your function, it records that
the function *should* run, and gives you back a placeholder. Build a list
of those and you have described a graph without computing anything. Then
`compute()` runs it. The mental shift is: stop writing the loop, describe
the work and hand it over.

`x.visualize()` draws the graph. For my case it is just a row of
unconnected nodes, which makes sense - no file depends on another. Boring
graph, but boring is what parallelises.

## 2020-01

The dashboard is the thing nobody tells you to look at first. The task
stream view, with one row per worker, made Dask stop feeling like magic.
You can literally see whether the workers are busy or starving.

Surprise of the week: I expected the threaded scheduler to be useless
because of the GIL. It was not. It got most of the speedup. Took me a while
to understand why - the Lomb-Scargle periodogram is astropy/numpy under the
hood, compiled code that releases the GIL while it runs. So threads really
do compute periodograms in parallel. The only part that stays stuck behind
the GIL is the pandas read and my own Python glue. Worker processes did not
even edge ahead - they tied, 81s vs 82s, because the GIL-bound part was too
small for them to win anything back.
Lesson: do not assume the GIL ruins threading until you have checked how
much of your work is actually Python.

Also: do not expect 8 workers to give 8x. I did not get close to that. A
lot of small file reads and the per-task overhead eat into it. Still a big
win, just not a clean multiple.

## 2020-02

Wrote up the feature-extraction half as a blog post. Trying to be honest
about the part where it is only a few times faster, not the order of
magnitude people imply.

## 2020-03

On to the classifier. Random forest on the 12 features. First thing I
noticed: the fit is tiny. A few thousand rows, twelve columns, trains in a
second or two. So my plan of "use Dask to scale the model" makes no sense -
there is nothing to scale. For a moment I thought Dask had no place here.

## 2020-04

It does have a place, just not where I expected. The grid search is the
expensive part: every parameter combo times every CV fold is a separate
fit, and that is a pile of independent work. Same shape as the feature
loop. `joblib.parallel_backend("dask")` wraps the GridSearchCV and sends
all those fits to the cluster. Nice that it is the same sklearn code, one
extra `with` block.

Honest caveat I keep reminding myself of: on one machine the dask backend
is not beating the default loky backend by much. Both use the local cores.
The real reason to use it is that the identical code scales out to many
machines. On this laptop it is a wash, plus the dashboard.

## 2020-05

Wrote up the classifier post. The rule I landed on is boring: distribute
the search, not the fit, until the fit itself stops fitting on one machine.
For this problem that day never comes. Good enough.

Confusion matrix is mostly the diagonal, about 96%. The mistakes are the
two eclipsing-binary types swapping into each other, which makes sense, and
the 70 Delta Scuti being too few to ever learn well. RR Lyrae ab vs c held
up better than I expected. The Delta Scuti are the realistic-data tax.

Two loose ends though. One: I never used the colours the catalogue ships
(ug, gi, iK, JK). Bolted them on and the forest went from 95.7 to 96.8. A
free point of accuracy I left on the floor for weeks.

Two, the bigger one: the grid search itself is dumb. It trains every
configuration to the end, including the ones that are clearly hopeless after
a couple of epochs. The forest hides this because it trains in one shot.
Swap in a model that learns incrementally (SGD logistic) and the waste is
right there in front of you.

## 2020-05 (later)

Found Hyperband in dask-ml. Give every config one epoch, keep the top third,
give the survivors three times the budget, repeat. The bad ones die after a
rung or two. On my run it explored the same 143 configs random search did,
but in 1581 training passes instead of 11583, roughly 7x less, for the same
accuracy within noise (91.6 vs 92.5 on test). It even won on the validation
score it was actually optimising.

Honest catch: the forest still beats the tuned SGD, 96.8 vs 91.6, so for
this table the forest is just the better model and none of the search
cleverness changes that. Hyperband only pays off when an epoch is expensive,
and an SGD epoch on 4000 rows is not. The place to use it is a model where a
single bad config trained to the end costs real minutes. Filing that away.

Rewrote the second post around this instead of the plain grid search. Much
better post for it.
