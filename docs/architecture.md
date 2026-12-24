# Architecture

EvaluationPlan collects immutable Rule objects by stable identifier. Dataset.make
normalizes row columns, codes original IDs and uses union-find on groups. Sorted
windows add edges per recording. The dense component table has 2 + 2C columns.

workflow.audit materializes checked index pairs once. artifacts.verify validates a
trusted bundle, reconstructs identity and reuses the same row auditor. Neither
path requires a CP-SAT import. solver.run performs prechecks, tries cyclic and
greedy candidates and loads CP-SAT on demand for proof or optimization. The witness
returns through audit.measure on raw rows. Diagnosis uses the same dataset,
varying only the tuple of rules or K. Reports are frozen dataclasses with mutable
nested mappings for serialization. Use fresh plans for unrelated experiments.

The audit and solver share input validation and rational parsing. They compute
statistics independently. The [eight-subject example](../examples/subject_support_tradeoff.py)
enumerates all equal-size partitions to check the trade-off between row and group counts.

NumPy supplies positional indexing. OR-Tools supplies integer search, including
proof statuses, and brings pandas transitively. No scipy solver or remote service
is required. The DataFrame interface uses column selection and to_numpy.
The sklearn adapter imports lazily. The CLI uses argparse, csv and json.
There are no import-time downloads or background jobs.
