# Replay contract for foldplanner/evaluation/2

JSON uses UTF-8, sorted object keys, no insignificant whitespace and finite values. SHA-256 covers the canonical object excluding the sha256 field. Duplicate JSON keys and unsupported schema tags are rejected. There is no executable serialization. The report schema foldplanner/report/2 is diagnostic output. A CSV vector alone carries no identity.

| Fields | Meaning |
|---|---|
| schema, package, type, encoding | Format version, writer version, complementary grouped K-fold and one zero-based validation fold per saved row |
| samples, groups, classes, multilabel, columns | Declared dimensions, typed class order, target representation and optional CSV field bindings |
| identity | Mode, assurance, optional ordered sample digests, dataset version digest, labels, groups, row links, group links, intervals and named field fingerprints |
| original_k, original_rules, protected | Original request and fixed structural or noneditable constraints |
| history | For a selected repair, original status, evidence, explicit menu, priorities, cost, minimum flag and edits including reason and magnitude |
| n_splits, requirements, assignment | Selected K, normalized complete rules and validation ownership. Every row appears once. Training is the complement. |
| settings, backend, objective, weights, status, verified | Solver settings including seed, provenance and reported outcome. Verification measures the assignment again. |

Strings, integers and booleans are distinct stable row keys. Blank strings, float keys, missing values and duplicate keys are rejected. Subject IDs, recordings and labels accept nonblank strings and integers, excluding booleans. CSV identifiers remain strings. Additional identity fields support scalar strings, booleans and finite numbers. Avoid dtype coercion before calling the library.

Every sample ID is hashed separately. Stable mode sorts rows by the digests for metadata hashing and retains the ordered digest vector to map assignment positions. Positional mode hashes in input order. Each metadata stream contains canonical JSON values terminated by LF. Labels are binary row vectors in saved class order. Group values are the original identifiers. Recording, start and end triples are hashed together. Edge lists are sorted pairs of endpoint fingerprints with direction ignored. For sample links the endpoints in stable mode are themselves the sample digests. For group links they are original group IDs. No other feature columns participate automatically. Equivalent numeric spellings can have different serialized types. Use consistent input types across machines.
