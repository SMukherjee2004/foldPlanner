from foldplanner import analyze_split

analyze_split([10] * 6 + [50] * 6, range(12), 3, min_groups_per_class=2).show()
