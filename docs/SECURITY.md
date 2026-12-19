# Security and evidence handling

## Reporting a vulnerability

Report suspected vulnerabilities privately to the repository maintainer. Do not open a public issue containing credentials, tokens, private addresses, customer identifiers, or exploitable host details. Include the recipe ID, revision, affected files, and a minimal reproduction that uses dummy values.

## Scanning

Run the working-tree scan:

```bash
python shared/scripts/scan_repository.py --root . --skip-history
```

Run the working tree and full git history scan before publication:

```bash
python shared/scripts/scan_repository.py --root .
```

The scanner reports file, line, commit, and finding shape without reproducing sensitive values. It covers compound credential keys, common token formats, IP addresses, colon, hyphen, and dotted MAC addresses, GPU UUIDs, Unix paths, alternate-drive Windows paths, and an optional literal denylist. Worktree traversal rejects symlinks before reading targets. History scanning covers blobs across all refs and fails closed on binary, large, invalid-UTF-8, or unreadable content. Evidence JSON rejects NaN and infinity during parsing and serialization.

Use `shared/scripts/sanitize_evidence.py` for individual evidence files. Do not use it on credential-bearing files. Keep raw logs and denylists outside the public repository.

## Publication gate

A public push requires a clean working-tree and history scan, licence and fixture review, and maintainer approval of the final diff. If a draft commit contains sensitive material, stop and request approval before creating a clean or squashed history. Never rewrite shared history without approval.

## Scope

Recipes are experimental until their own validation evidence says otherwise. CPU-only CI does not prove GPU compatibility, performance, or model accuracy.
