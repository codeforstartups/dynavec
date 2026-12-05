# Dependency audit

The [Dependency audit](../.github/workflows/dependency-audit.yml) workflow checks every
installed dependency against the PyPI advisory database with
[pip-audit](https://github.com/pypa/pip-audit). It installs the same extras as the test job
and runs when `pyproject.toml` changes, every Monday, and on demand.

## Run it locally

```bash
make install        # or any `uv pip install -e ".[...]"` you want to check
make audit
```

`make audit` checks the packages installed in your current environment, so the result
depends on which extras you installed. It does not need pip: it audits the output of
`uv pip freeze` and skips dynavec itself.

## When the audit fails

1. **Look up the advisory.** pip-audit prints the package, the advisory ID and the fixed
   version.
2. **Upgrade if you can.** If dynavec declares the package directly, raise its lower bound in
   `pyproject.toml`. If it comes from another package, upgrade that package, or exclude the
   vulnerable versions if nothing else works.
3. **Ignore only after triage.** If there is no fix, or dynavec cannot reach the vulnerable
   code, add the ID to `AUDIT_IGNORE` in the `Makefile` and a row to the table below that
   says why. Review the table when dependencies change, and remove rows that no longer apply.

Report vulnerabilities in dynavec itself privately, as described in
[SECURITY.md](../SECURITY.md), not in a public issue.

## Ignored advisories

| ID | Package | Reached through | Why it is ignored | Review again |
|---|---|---|---|---|
| PYSEC-2026-2447 (CVE-2025-69872) | `diskcache` 5.6.3 | `dspy` extra | No fixed release exists. Exploiting it needs write access to DSPy's local cache directory, which already gives code execution as the same user. dynavec does not use `diskcache`. | When `diskcache` releases a fix, or `dspy` drops it |
