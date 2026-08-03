# Reference data

This directory is the canonical location for paper-aligned ground-truth data.

Every MATLAB file must contain:

- `x`: one-dimensional spatial grid;
- `t`: one-dimensional time grid;
- `solution`: an `length(x) x length(t)` array for a scalar PDE, or
  `length(x) x length(t) x components` for a system;
- `metadata`: parameters and generator information sufficient to verify the file
  against the published experiment.

No binary data are committed here. Run `matlab/generate_reference/generate_all.m`
to populate this directory locally; `.gitignore` keeps those generated files out
of source control.
