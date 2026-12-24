# Grouped classification as a finite assignment problem

Let N observations have G original group IDs, C binary label columns and K ≥ 2 folds.
Single labels are one-hot. For group g, n_g counts rows, n_gc counts positive rows and
a_gc = 1[n_gc > 0]. Totals N_c and G_c sum the last two columns over groups.

Group identity, explicit must-links and same-recording overlaps induce connected
components u. A sweep in start order connects a new interval if its start is strictly
below the running maximum end. Touching intervals [0,2), [2,3) stay separate unless
connected elsewhere. A chain forces the endpoints together even if disjoint.
Use distinct recording keys across subjects. Sum each column **after** computing a_gc.
Two linked positive patients still count twice, although their placement is coupled.

For each component choose binary x_uk with sum_k x_uk = 1. This equals the group
model x_gk with equalities on each link. Fold column totals are dot products with x:

- S_k = sum n_g x_gk and H_k = sum x_gk over original groups.
- V_ck = sum n_gc x_gk and P_ck = sum a_gc x_gk.
- S_k ≥ 1 suffices for nonempty train and validation because K ≥ 2 and groups are whole.
  Training always uses the exact complement.
- m_val,c ≤ V_ck ≤ N_c − m_train,c. Replace V,N with P,G for independent coverage.
  Twenty recordings from one subject add at most one to P.
- Inclusive absolute bounds can restrict S,H,V separately. For a relative size
  tolerance e use ceil((1−e)N/K) through floor((1+e)N/K). At 100 and 10% this
  gives 90 through 110. A nonintegral target with zero tolerance can be impossible.
- For absolute proportion bounds p/q ≤ V_ck/S_k ≤ r/t enforce
  q V_ck ≥ p S_k and t V_ck ≤ r S_k. Decimal inputs use rational conversion
  through their printed decimal representation. No division by a decision variable.
  A count of 5 in a fold of 10 is 50%, in a fold of 100 it is 5%.

## Balance objective

Minimize the sum over folds of nonnegative integer weights times each penalty below,
rounding each term up separately to a thousandth before weighting (integer score).

|Term|Unrounded penalty|
|---|---|
|size|abs(K S_k − N)/(K N)|
|groups|abs(K H_k − G)/(K G)|
|counts, per positive class|abs(K V_ck − N_c)/(K N_c)|
|proportions, per positive class|abs(N V_ck − N_c S_k)/N²|

The last is the absolute prevalence error weighted by fold population. Each class
receives its own weight contribution, so many labels increase collective influence.
For numerator d and denominator b impose b z ≥ ±1000 d, integer 0 ≤ z ≤ 1000.
At optimum the positive weights force ceilings. Recompute on actual rows for
incumbents. Quantization permits ties. Zero weights omit terms. Reject unsafe
integer ranges and use CP-SAT validation. No balance term weakens a hard bound.

## Proof boundaries

Every solution induces a partition and every allowed partition induces a solution.
Fixing component zero to fold zero is valid by permuting interchangeable folds.
For U components, raw search has K^U assignments. Equal size at K=2 includes
integer partition. Prechecks only establish contradictions. Solver exhaustion
can prove infeasibility, time limits alone cannot. Audit witnesses on original rows.

With fixed linkage, K and nonemptiness, deletion tests shrink a sufficient
infeasible set of user constraints. Verify each deletion before claiming
inclusion minimality. This does not minimize cardinality over all conflicts.
For finite allowed replacements, enumerate the Cartesian product including
unchanged values. Minimize changed count, weighted L1 change or their lexicographic
pair followed by the balance score. Rebuild at each K. Proof requires exclusion
of every improving candidate, including tied cheaper stages in lexicographic mode.
Retain unresolved cases as limitations. An edit to K can tighten training bounds.
