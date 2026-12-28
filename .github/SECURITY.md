# Security policy

## What this code does and does not do

This is research code that runs on your own machine. The commands read a CSV file you point them
to, train models, and write result files to a folder you choose. They make no network
connections, collect nothing, and send nothing anywhere.

Two things to keep in mind when you use it with real reader data:

- `perspect-diagnostics` writes files that contain reader identifiers. See
  [docs/data_format.md](../docs/data_format.md#privacy).
- The code is not hardened for untrusted input. Run it on data you trust.

## Supported versions

Fixes are made on the `main` branch only.

## Reporting a vulnerability

Please do not open a public issue for a security problem. Report it privately instead:

1. Use **Report a vulnerability** on the repository's Security tab, if it is shown.
2. Otherwise, email the corresponding author named in the paper.

Say what you found, how to reproduce it, and what it could affect. The maintainers will look into
it and reply.
