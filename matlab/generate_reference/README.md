# Paper-aligned reference generators

Run `generate_all` from MATLAB with Chebfun available on the MATLAB path.

The generators write canonical files to `data/reference/` and include a metadata
struct with the paper section and PDE parameters. Generated files are ignored by
Git; no reference arrays are distributed in the repository.

The nonlinear Schrodinger generator uses a Fourier pseudo-spectral spatial
discretization and MATLAB's `ode113`; the other generators use Chebfun `spin`.
The BZ generator is an additional three-component extension with `T=2`, not a
main paper benchmark. Reference files should still be independently
convergence-checked before publishing numerical claims.
