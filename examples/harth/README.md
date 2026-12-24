# Does each activity represent more than one wearer?

We want to estimate how well an activity classifier works on a new person.
In [HARTH](https://archive.ics.uci.edu/dataset/779/harth), one long recording
can supply many examples. Checking validation window counts alone can miss
a fold where a single wearer determines an activity’s recall.

## Reproduce the comparison

Run from the project root with the `all` extra installed. The default run
uses [22 rows of activity counts](counts.csv), needs no network access and
writes no files. It audits both scikit-learn defaults and solves for a
five-fold assignment, then repeats the comparison with two folds.

```sh
python examples/harth/study.py
```

For exact replay, use a fresh CPython 3.13 environment. The reference run
used Python 3.13.1 on Windows x64 and scikit-learn 1.10.0. The pins in
[requirements.txt](requirements.txt) are shared with the [coverage comparison](../coverage/README.md).

```sh
python -m pip install -r examples/harth/requirements.txt ".[all]"
python examples/harth/study.py --check --seeds --out outputs/harth
```

`--check` compares all 66 five-fold assignments with [folds.csv](folds.csv).
Each column identifies one method’s validation fold for each wearer.
`--seeds` repeats the five-fold baselines with shuffling and seeds 0–99.
Versions can change assignments. Without `--check`, the script still audits
the actual splits and recounts contributors independently.

## What the five-fold audit found

We kept all 12 activity labels and used all 24,717 windows. Every wearer
appeared in exactly one validation fold. Each training set was its complement.

- Each fold needed four or five wearers and a window count within 10% of
  the target of 24,717 / 5.
- We required at least two contributing wearers per activity in training
  and validation. A single window counts as a contribution.
- Only five wearers contributed standing, inactive cycling (140). The
  original requirement is infeasible because five folds need ten people.
  We **explicitly lowered only the validation minimum for 140 to one**.
  This was an exploratory choice after inspecting the data.

For seated, inactive cycling (130), each entry below gives **wearers / windows**.
Fold numbers follow each method’s own assignment.

| Method | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GroupKFold | 5 / 72 | 2 / 62 | 2 / 2 | **1 / 2** | **1 / 4** |
| StratifiedGroupKFold | **1 / 22** | 2 / 5 | 3 / 27 | 2 / 41 | 3 / 47 |
| FoldPlanner | 3 / 27 | 2 / 7 | 2 / 46 | 2 / 42 | 2 / 20 |

In the first stratified fold, the classifier recognized 6 of 22 examples of
activity 130. That 27% recall describes one wearer. FoldPlanner held out at
least two contributors in every fold, even in the fold with seven windows.

| Method | Folds meeting all validation minima | Missing activity–fold pairs | Largest size deviation | Pooled macro F1 |
| --- | ---: | ---: | ---: | ---: |
| GroupKFold | 2/5 | 2/60 | 5.70% | 0.562 |
| StratifiedGroupKFold | 3/5 | 2/60 | 7.40% | 0.581 |
| FoldPlanner | 5/5 | 0/60 | 6.00% | 0.593 |

Both defaults left activity 140 absent from two folds. FoldPlanner placed
1, 3, 1, 11 and 15 of its windows in the five folds. The tree missed all
31 under every method. The distinction is between **undefined recall** in
an empty fold and **zero recall** in a fold containing examples. Two estimates
still depend on a single prediction.

### Would another seed work?

| Shuffled baseline | Distinct partitions | Runs covering all activities | Runs meeting the full policy |
| --- | ---: | ---: | ---: |
| GroupKFold | 100 | 5/100 | 0/100 |
| StratifiedGroupKFold | 1 | 0/100 | 0/100 |

We ignored fold numbering when counting partitions. The stratified runs
repeated one partition. The search cannot rule out a passing seed.

### Could an existing tool or a short repair do as well?

We also tested two competing strategies on the same count table after the
initial study. One is a custom repair that swaps two wearers between folds.
The other uses [Splitkit 0.1.0](https://pypi.org/project/splitkit/0.1.0/)
to balance class counts in five equally targeted partitions.

| Method | Activity–fold pairs below minimum | Missing pairs | Largest fold size gap | Mean class count gap |
| --- | ---: | ---: | ---: | ---: |
| GroupKFold | 5 | 2 | 5.70% | 53.43% |
| StratifiedGroupKFold | 3 | 2 | 7.40% | 36.80% |
| GroupKFold + swaps | 0 | 0 | 9.05% | 51.99% |
| StratifiedGroupKFold + swaps | 0 | 0 | 8.71% | 39.91% |
| Splitkit, annealing | 3 | 1 | 18.11% | 33.60% |
| Splitkit, exact | 5 | 1 | 8.04% | 32.75% |
| FoldPlanner | 0 | 0 | 6.00% | 38.92% |

The last column averages the absolute relative gap from each activity’s
target count across all 60 activity–fold pairs. Lower is better. Splitkit’s
exact run reported an optimum for its own objective and the smallest mean
class count gap here. It missed five contributor minima. FoldPlanner and
both repaired assignments met every hard rule. These objectives differ.

Each repair tried every cross-fold pair in wearer-ID order and chose the
first swap with the largest strict reduction in unmet validation minima,
preserving the size and training limits. Both took three swaps. This is a
post-hoc alternative. A stalled repair would leave feasibility unresolved.

We also ran [foldaudit 0.2.6](https://pypi.org/project/foldaudit/0.2.6/)
on the three original assignments. All received warnings. For FoldPlanner,
the warnings concerned the rates of running and walking. Meeting contributor
minima does not remove class-rate differences.

Run [alternatives.py](alternatives.py) without flags for the swaps. To add
the third-party tools in the pinned study environment, use the following
optional commands. These packages are not runtime dependencies.

```sh
python -m pip install foldaudit==0.2.6 splitkit==0.1.0
python examples/harth/alternatives.py --packages
```

The script requests Splitkit’s default objective and weights, seed 0,
100,000 evaluations for annealing and a 60-second limit for exact search.
It checks the resulting indices against the same rules as the saved
assignments. These single runs illustrate trade-offs. Other settings or
versions can give different results. We did not train classifiers on these
additional partitions.


### When a default is enough

With **two folds**, GroupKFold and FoldPlanner met the original two-wearer
rule for every activity, at the cost of smaller training sets. With five
folds and **one combined cycling label**, both baselines met the activity
minima. GroupKFold also met the size and wearer limits. Its nine-class
macro F1 was 0.695 compared with FoldPlanner’s 0.609.

The methods change which people train each model. The scores cannot
establish a predictive advantage. Distinct IDs alone do not establish
independence or guarantee a precise estimate. Audit an existing split first.
Keep it when it satisfies the study requirements.

## Rebuild from the sensor recordings

The optional full experiment uses the same pinned environment. It downloads
the [original ZIP](https://archive.ics.uci.edu/static/public/779/harth.zip)
(about 311 MB) into `outputs/harth/` if absent. To use your own local copy,
replace `--download` with `--archive path/to/harth.zip`.

```sh
python examples/harth/study.py --download --check --seeds --out outputs/harth
```

1. [prepare.py](prepare.py) checks the archive SHA-256 and reads each
   participant separately. UCI describes a 50 Hz dataset. The observed
   median timestamp spacing was 10 ms for S006 and 20 ms for the others.
   We used 500 or 250 consecutive samples per nominal five-second window.
   A deviation greater than half a sample interval starts a new run.
   We dropped incomplete tails and never overlapped windows.
2. Of 6,461,328 samples, 81,828 fell in incomplete tails. The most frequent
   label won each window, with the lowest code breaking 12 ties. For the
   nine-class task, we mapped 13, 14, 130 and 140 to 13 **before** voting.
   The script verifies the window table digest and the included counts.
3. [study.py](study.py) fits a decision tree separately on each training
   fold. Inputs are the means and population standard deviations of the
   six acceleration axes rounded to six decimals. Maximum depth is 8,
   minimum leaf size is 20 and the seed is 0. We pool out-of-fold predictions
   and average F1 across labels. Model scores never select a split.
4. Inspect the `*_summary.csv`, `*_folds.csv` and `*_cells.csv` outputs.
   `native5` and `native2` keep all labels. `activity5` pools cycling.
   The full run adds support and recall evidence, `processing.csv` and
   model scores. Empty recall fields mean there were no validation examples.
   `seeds.csv` records every shuffled partition when requested.

The offline shortcut expands counts in wearer and activity order. It
preserves class frequencies within wearers but changes the time order.
To reuse a split on the recordings, join by wearer and audit again. Never
use the expanded row indices to index sensor features.

## Data credit

Logacjov, A., Kongsvold, A., Bach, K., Bårdstu, H., & Mork, P.
[HARTH](https://doi.org/10.24432/C5NC90), UCI Machine Learning Repository.
The source data and derived tables are credited under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We aggregated
recordings into labeled windows, counted them by wearer and assigned
validation folds. The FoldPlanner code is licensed under Apache-2.0.
