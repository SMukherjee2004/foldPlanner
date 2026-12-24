# Choosing a grouped cross-validation method

The first question is what you want the validation score to describe.
A new window from a familiar wearer, a new wearer and a new recording
session are different evaluation targets. Start by choosing the group ID
that matches the intended target.

## Who needs these checks?

These are potential users and decisions. The public reports document the
problem. They do not establish adoption of FoldPlanner.

| Role and task | What to check | What to do next |
| --- | --- | --- |
| An activity-recognition researcher reporting recall on unseen wearers | Count distinct wearers per activity and inspect the windows they supplied. | If a fold depends on one wearer, report that limitation or require a higher minimum before fitting. See [HARTH](../examples/harth/README.md). |
| An ML engineer maintaining a grouped classification pipeline | Check whether training and validation include every class and whether whole subjects stayed together. | Audit the exact indices from the existing splitter. Reuse the checked pairs on success. On failure, distinguish a failed assignment from an impossible request. See [audits](audit.md). |
| A research team comparing experiments on refreshed tables | Check whether the same observations are held out after a row reorder and whether the selected policy still passes. | Save a reviewed assignment with stable IDs. Verify against the current inputs before scoring. See [replay](saved_evaluations.md). |

Developers have described these problems independently. A
[scikit-learn issue](https://github.com/scikit-learn/scikit-learn/issues/28218)
asks for class presence on both sides of a grouped split in an automated
pipeline. A [separate practitioner question](https://stackoverflow.com/questions/56795148/how-to-do-groupkfold-validation-and-have-balanced-data)
describes 57 subjects contributing unequal numbers of samples, sometimes
with different labels. These are historical use cases. Neither report
establishes the right minimum for a new study or a defect in current software.

## Try the simplest adequate approach

1. **Keep groups separate.** Start with [GroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html).
   If class proportions matter, try [StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html).
   [LeaveOneGroupOut](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.LeaveOneGroupOut.html)
   is useful when testing one group at a time matches the question. It
   cannot provide two validation groups for any class in an individual fold.
2. **Check a necessary condition.** For five folds with two contributing
   groups per class in each validation fold, each class needs at least ten
   groups overall. A short count and the default stratified split were enough
   for [all 14 cases in the seven-dataset check](../examples/coverage/README.md).
3. **Audit a proposed assignment.** [foldaudit](https://pypi.org/project/foldaudit/)
   is an option for general fold diagnostics. FoldPlanner lets you express
   separate hard minimums by class and partition, then use the same rules
   for a new assignment. A warning about class rates can remain valid even
   when every contributor rule passes.
4. **Decide whether a target is a preference or a requirement.**
   [Splitkit](https://pypi.org/project/splitkit/) offers optimization of
   group-disjoint splits for class and size balance. In our
   [HARTH comparison](../examples/harth/README.md), Splitkit balanced class
   counts more closely. FoldPlanner satisfied a specified set of hard
   contributor requirements. A custom swap procedure also succeeded.
5. **Escalate only if needed.** A failed heuristic leaves feasibility open.
   When requirements interact, use [exact search](feasibility.md) or
   [diagnosis](conflict_diagnosis.md). A proof applies to the specified
   model. A timeout or an exhausted list of seeds is inconclusive.

## Apply a rule to an existing pipeline

Here the group ID represents a person and the positive class is `1`.
The study owner decides how many people must contribute. This example
requires two positive contributors in validation and three in training,
plus at least one negative contributor on each side.

```python
import foldplanner as fp
from sklearn.model_selection import StratifiedGroupKFold

def reviewed_folds(y, people):
    requirements = dict(
        min_groups_per_class={0: 1, 1: 2},
        training_groups={0: 1, 1: 3},
        size_tolerance=0.20,
    )
    existing = fp.audit(StratifiedGroupKFold(5), y, people, **requirements)
    if existing.valid:
        return list(existing.split())

    plan = fp.plan(y, people, 5, **requirements)
    result = plan.solve()
    if result.assignment and result.audit.valid:
        return list(result.split())
    raise RuntimeError((result.status, result.prechecks, result.limit))
```

Install the `all` extra. Use the returned list as the `cv` argument in
scikit-learn, keeping row order fixed and fitting preprocessing within each
training fold. If the request is impossible, review any change to the study
design before training. Do not choose a split by the score it produces.

## What would justify adoption?

Try this on one previously unseen dataset with requirements written down
before checking the split. Compare the existing approach and FoldPlanner
under the same rules. Record any unresolved checks, time spent preparing
and reviewing the split, and whether a collaborator can reproduce the
assignment. If the current code is shorter, clear and correct, keep it.
A stronger reason to adopt is a recurring decision that currently requires
custom search, an explanation of infeasibility or a verified handoff.
