# Changelog

Versions before the first public release were development milestones
(`-dev`).

## 0.7.0 — first public release (December 2026)

### Added
- Axion–electron coupling: `AxionElectronBremsstrahlung` (electron–nucleus
  bremsstrahlung in the crust) with Sedrakian's (2019) correlation fits or a
  relativistic Born rate derived for the code; `axion_electron_G`,
  `axion_electron_F`, `axion_electron_F_sedrakian`,
  `gnedin_structure_parameters`; included by `axion_emissivities` and
  `standard_physics(axion = …)` whenever C_e ≠ 0.
- `sedrakian_dfsz_couplings`; `dfsz_couplings(fa; tanβ, model = :I / :II)`.
- Documenter set-up (`docs/make.jl`, API reference from the docstrings),
  GitHub Actions CI (tests on Julia 1.10 and the current release, docs build),
  `CITATION.cff`, this changelog; docstrings for every exported name.
- `present_species(eos::EOSTable)`.
- Regression tests of the pre-release review (`test/test_regressions.jl`).

### Changed
- DFSZ C_e is sin²β/3 (DFSZ-I, tan β = ⟨H_u⟩/⟨H_d⟩) or −cos²β/3 (DFSZ-II);
  up to 0.6.0 it was cos²β/3 (and unused).
- One Gauss–Legendre routine, `NSTherm.gauss_legendre` (Newton iteration),
  replaces three copies (results change at the 10⁻¹⁵ level).
- Benchmarks with open questions moved out of the release (README, "Withheld").

### Fixed
- The package version written in run provenance was the one at the last
  precompilation: a change of `Project.toml` did not invalidate the cache
  (now `include_dependency`).
- `hmc_sample`: a non-finite gradient with a finite log density at the last
  leapfrog step gave ΔH = NaN, which made the adapted step size NaN for the
  rest of the run; non-finite gradients and ΔH now count as divergences, and
  the initial point must have a finite gradient.
- `DirectUrca`: `Base.@kwdef` with an inner constructor defined a broken
  parametric keyword constructor; replaced by an explicit keyword constructor.
- `Ts_inf_at`: ages before `t0_yr`, or a failed integration, gave a
  `MethodError`; now an `ArgumentError` or an error with the solver's return
  code. `evolve_isothermal` checks the ages as well.
- `energy_violation` was NaN (0/0) when no energy flows; now 0.
- Provenance files: nested dual numbers and non-float reals (`1//2`, `π`)
  could not be written to TOML.
- Missing compat entry for the test dependency `Test`.

## 0.6.0-dev — Milestone 6 (inference)
Gradients verified through full runs (with the heat-capacity ramp at T_c when
pairing is on); threaded batched runs (`batch_map`, `batch_evolve`);
tabulated isothermal model with a stationary outer layer, interpolated in
mass (`isothermal_table`, `IsothermalTableSet`); observational data of
Table 2.3 of Yanagi's dissertation with age marginalisation
(`thesis_sources`, `source_loglike`); HMC and affine-invariant ensemble
samplers; example posterior for f_a from 15 stars (`examples/axion_fit`).

## 0.5.0-dev — Milestone 5 (CompOSE, BSk, general compositions)
Species registry (hyperons, Δ isobars, quarks); CompOSE reader with crust
composition and effective masses; BSk19–26 analytic equations of state with
crust composition; hyperon direct Urca; heat capacity of all baryons;
NSCool's direct Urca and crust nn factor as options. Benchmarks B5, B6.

## 0.4.0-dev — Milestone 4 (axions)
Axion couplings (KSVZ, DFSZ, custom); nucleon bremsstrahlung and Cooper-pair
emission in the thesis (Hamaguchi et al. 2018, Sedrakian 2016) and Buschmann
et al. (2022) prescriptions with exact phase-space integrals; the nucleon
neutrino rates of Buschmann et al.; luminosity per module. Benchmarks B3, B4,
emissivity part of B5.

## 0.3.0-dev — Milestone 3 (superfluidity)
Gap library, reduction factors, Cooper-pair neutrino emission, superfluid
conduction; review Table 1 rate updates; BPY16 envelopes; benchmark B0 with
pairing and the matrix of 26 models against NSCool. Last version under the
working name NewNSCool.

## 0.2.0-dev — Milestone 2 (minimal cooling)
Modified and direct Urca, nucleon bremsstrahlung, plasmon decay and
electron–ion bremsstrahlung in the crust; npeμ and ion heat capacities; core
lepton and neutron conductivities; crust electron conductivity; PCY97
envelope; NSCool profile reader; `standard_physics`; benchmark against NSCool
without pairing.

## 0.1.0-dev — Milestone 1 (solver core)
Enthalpy-form TOV with baryon number and proper volume; NSCool-format EOS
reader; Lagrangian grid; physics interface and registry; degenerate-fermion
heat capacity, GPE83 envelope, placeholder power laws; implicit adaptive
integration with exact tridiagonal Jacobian; isothermal reduced model;
provenance.
