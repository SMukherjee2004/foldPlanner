# Moving from 0.1 to 0.2

Install the solver or all extra to retain exact solving. A core install supports audit, prechecks, verification and construction. Explicit strategy="exact" requests the earlier feasibility-only search. The new default prefers audited practical candidates.

The v1 report stores positions. The old CLI reconstructed them against the current order and current config. This could pass after records changed folds or mandatory rules were omitted. A v1 file now has unverified identity and unknown historical policy. Its audit is a limited structural check. Verification.valid remains false, and the CLI returns 5. Identity and missing requirements cannot be inferred.

To re-attest a historical assignment, recover the exact original rows and complete policy, build the plan including links, and call `fp.migrate(old_path, new_path, plan, sample_ids=ids)`. First confirm row order from an independent trusted record. Migration rejects invalid assignments and records the historical uncertainty in the new bundle. It establishes a new verified starting point. See [core_audit.py](../examples/core_audit.py).

Use result.save for replay JSON, and rendering for diagnostic reports. CLI solutions written to JSON files now use the replay schema. The config schema is unchanged. Set explicit output names to preserve previous runs.
