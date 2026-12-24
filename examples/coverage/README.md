# When does a simple grouped split suffice?

We checked two five-fold policies on seven public classification datasets.
A short NumPy check and default StratifiedGroupKFold matched all **14**
FoldPlanner decisions. The second exercise below illustrates the limit
of that shortcut when several class-count constraints interact.

## Reproduce offline

Use the project root and an activated environment. For the recorded versions
use CPython 3.13 and the shared [study pins](../harth/requirements.txt).

```sh
python -m pip install -r examples/harth/requirements.txt ".[all]"
python examples/coverage/compare.py --check
python examples/coverage/balance.py
```

After installation the scripts run offline on the bundled counts. They do
not download data, fit models or write results. The code reconstructs group and label frequencies.
The expanded row indices are unsuitable for indexing original feature tables.

## Seven datasets, two policies

Each group belongs to one validation fold. Training is the complement.
The strict policy requires at least two contributing groups per class
on both sides and validation sizes within 20% of one fifth of all rows.
The relaxed policy requires one per class on both sides, without a size limit.

For each policy, the [simple baseline](compare.py) counts contributors per
class. Fewer groups than five times the validation minimum proves
infeasibility. If the count passes, the baseline checks the default
StratifiedGroupKFold assignment. If that assignment fails, it returns
`UNRESOLVED`. FoldPlanner independently solves the policy with a 60-second
search limit and one worker. Every returned FoldPlanner split is audited.

| UCI dataset | Rows | Groups | Fewest groups for a class | Strict, both methods | Relaxed, both methods |
| --- | ---: | ---: | ---: | --- | --- |
| [152 · Vowels](https://doi.org/10.24432/C58P4S) | 990 | 15 | 15 | Pass | Pass |
| [174 · Parkinsons](https://doi.org/10.24432/C59C74) | 195 | 32 | 8 | Impossible | Pass |
| [240 · Smartphone HAR](https://doi.org/10.24432/C54S4K) | 10,299 | 30 | 30 | Pass | Pass |
| [342 · Mice](https://doi.org/10.24432/C50S3Z) | 1,080 | 72 | 7 | Impossible | Pass |
| [406 · Anuran calls](https://doi.org/10.24432/C5CC9H) | 7,195 | 60 | 3 | Impossible | Impossible |
| [427 · Older adult activity](https://doi.org/10.24432/C5GG6B) | 75,128 | 87 | 73 | Pass | Pass |
| [470 · PD speech](https://doi.org/10.24432/C5MS4X) | 756 | 252 | 64 | Pass | Pass |

In the ten feasible cases, the default stratified split passed without a
seed search. A count alone proved the other four impossible. We simplified
the baseline after observing this pattern, then reran it. The datasets were
selected for this comparison. They cannot establish how often a custom
solver will be useful.

## When counts alone leave the answer open

This is a separate exploratory example. Use **only the official training
partition** of smartphone HAR, with 7,352 windows from 21 participants.
All participants performed every activity. Suppose we need four or five
people per fold and want similar numbers of observations for each activity
in all five validation folds.

[balance.py](balance.py) sets integer bounds on each activity count around
its total divided by five. It also tests two unshuffled scikit-learn
splitters and a greedy repair. The repair exchanges two people from
different folds to reduce the sum of count shortfalls and excesses, taking
the first best improving pair in participant order. It stops when no strict
improvement is available.

| Relative tolerance | Eligible five-person subsets | GroupKFold | StratifiedGroupKFold | After swaps from either | FoldPlanner |
| --- | ---: | --- | --- | --- | --- |
| 5% | 0 | Fails | Fails | Stalls | Infeasible |
| 10% | 18 | Fails | Fails | Passes | Passes |
| 15% | 504 | Fails | Passes | Passes | Passes |
| 25% | 7,717 | Passes | Passes | Passes | Passes |

**Why 5% is impossible.** With 21 people and five folds, four folds must
have four people and one must have five. Of the 20,349 ways to choose five
people, none meet all six activity bounds. This independent enumeration
agrees with the solver. No number of seed retries can meet that policy.

At 10%, an eligible subset alone does not guarantee a complete partition.
The verified assignments establish that at least one exists. If 15% is
scientifically acceptable, default StratifiedGroupKFold already works.
Choose tolerances to fit the study design. These values are illustrative.

## Source data and attribution

The linked datasets are distributed by the UCI Machine Learning Repository
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The
[counts](counts.csv) replace IDs and labels with sorted zero-based codes
within each dataset and record frequencies for nonempty cells. We retained
the full labeled classification tables, pooling released partitions for
152 and 240 in the first comparison. The separate [training counts](train.csv)
use one row per participant in increasing subject-ID order. No raw features
are included.

- **152** · Deterding, Niranjan & Robinson. Speaker ID in the contextual vowel file.
- **174** · Little. Recording-name prefixes in the classification file. The
  file has 32 prefixes although UCI describes 31 people. Treat these as proxy IDs.
- **240** · Reyes-Ortiz, Anguita, Ghio, Oneto & Parra. Participant ID and six activities.
- **342** · Higuera, Gardiner & Cios. Mouse ID without the final measurement suffix.
- **406** · Colonna, Nakamura, Cristo & Gordo. Species label and recording ID, one frog per recording.
- **427** · Torres, Visvanathan & Ranasinghe. Each recording is a trial.
  The 87 files cannot reliably link the 14 participants across trials.
  This result applies to held-out trials only.
- **470** · Sakar, Serbes, Gunduz, Nizam & Sakar. Subject ID and original binary class.

To verify the counts against the original archives, run the optional
[rebuild script](rebuild.py). It downloads checksum-verified UCI ZIPs to
`outputs/coverage/cache/` if missing and writes a separate table under
`outputs/coverage/`. Dataset 470 requires a RAR-capable libarchive tar
(Windows tar or Linux bsdtar from libarchive-tools).

```sh
python -m pip install xlrd==2.0.2
python examples/coverage/rebuild.py
```
