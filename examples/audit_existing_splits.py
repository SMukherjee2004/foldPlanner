from foldplanner import audit_splits

pairs = [([2, 3], [0, 1]), ([0, 1], [2, 3])]
for groups in ([1, 1, 2, 2], [1, 2, 1, 2]):
    a = audit_splits(pairs, [0, 1, 0, 1], groups)
    print(a.valid, a.violations)
