# Reuse the same observations

Save a successful result or a checked external split with `result.save(path, sample_ids=ids)` using a .json path. Review an artifact with `fp.load_evaluation(path)`. Loading checks file consistency only. Call `fp.verify(path, y, groups, sample_ids=ids)` to verify current inputs and remeasure hard requirements. Use the returned split iterator against those same rows. Verification never invokes a solver.

- Stable mode requires exactly the original unique row IDs. IDs move with their observations. Rerun with reordered rows to obtain remapped train/test positions. Use require_full=True for this assurance. A correct ID assignment remains the caller's responsibility.
- Positional mode binds ordered metadata. Rows identical in every declared field cannot be distinguished. Assurance is partial even if metadata happens to look unique today.
- Pass identity_fields as a mapping of named columns and dataset_version as a nonempty string or integer at save and verification. Resupply every linkage, interval and relevant identity input. Positional links must reference the current indices for the same samples. For named multilabel targets resupply classes in their original column order. The command line remembers column names.

`verification.valid` requires full stable identity and a passing selected policy.
For positional replay, inspect `verification.policy_valid` and `verification.assurance`.
A positional match permits `split()` with partial assurance. Legacy files cannot be reused directly.
The raw structural and rule checks are available in `verification.audit`.

`original_passes` reports whether the same assignment meets the original request,
including K. For a selected repair it should be false. Verification checks the
original and effective rules against the recorded edits, permissions and costs.
It does not rerun the historical search or independently prove optimality.
An optional alternative plan is evaluated separately. Review `differences` and
`alternative.valid`, even when the saved plan passed. Changed structural linkage
requires a new evaluation. By default saving refuses to overwrite an existing bundle.

Treat every bundle as private. Labels, assignments, per-column hashes, group statistics and repeated ID fingerprints can reveal information, especially in small cohorts. Checksums detect accidental changes with a trusted artifact. An author who can replace both payload and checksum can forge a different record. Store the original in trusted storage. No raw features are included unless their fingerprints are explicitly requested.

[Schema](artifact_schema.md) · [Legacy migration](migration_v0.1_to_v0.2.md)
