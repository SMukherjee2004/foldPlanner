from hypothesis import given, settings
from hypothesis import strategies as st

from foldplanner import EvaluationPlan, audit_splits


@settings(max_examples=60, deadline=None, derandomize=True)
@given(
    st.lists(st.tuples(st.integers(0, 2), st.integers(0, 6)), min_size=3, max_size=18),
    st.integers(2, 4),
    st.integers(0, 2),
)
def test_metamorphic(rows, k, m):
    def plan(data, minimum):
        y, g = zip(*data)
        return EvaluationPlan.from_arrays(y, g, k).require_min_samples(minimum=minimum)

    p = plan(rows, m)
    r = p.solve()
    renamed = [(str(a + 3), str(99 - b)) for a, b in rows]
    for variant in (rows[::-1], renamed):
        assert plan(variant, m).solve().status == r.status
    if r.assignment:
        assert plan(rows, max(0, m - 1)).solve().assignment
        assert audit_splits(r.split(), *zip(*rows), p).valid
        assert sorted(int(i) for _, v in r.split() for i in v) == list(range(len(rows)))
    else:
        assert r.status == "INFEASIBLE" and plan(rows, m + 1).solve().status == "INFEASIBLE"
