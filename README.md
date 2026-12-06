# NSTherm

Thermal evolution of isolated neutron stars in Julia: general-relativistic heat
transport on a static TOV background, modular microphysics including axion
emission, error-controlled implicit time integration, and gradients of whole
cooling curves by automatic differentiation.

- Written from the published physics; it is not derived from the NSCool
  source. NSCool (and CoolAxions, NSCool with an axion module) are used only
  as numerical references in the benchmarks.
- Every run records its full provenance (code version, EOS checksum, all
  module parameters and literature references) and a `run_hash`.
- MIT licence.

Version 0.7.0. The API reference is built from the docstrings
([Documentation](#documentation)).

## Contents

- [Features](#features)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Documentation](#documentation)
- [Benchmarks](#benchmarks)
- [Conventions](#conventions)
- [Adding a physics module](#adding-a-physics-module)
- [Numerical method](#numerical-method)
- [Tests](#tests)
- [Notes on the physics](#notes-on-the-physics)
- [Tools](#tools)
- [Repository layout](#repository-layout)
- [Citing](#citing)
- [History](#history)

## Features

### Solver and structure

| Block | File | Notes |
|---|---|---|
| Constants (cgs) | `src/constants.jl` | CODATA 2018, IAU 2015 M☉ |
| Monotone / Hermite cubic interpolation, Gauss–Legendre quadrature | `src/interpolation.jl` | Steffen 1990; Hermite with Fritsch–Carlson limiter |
| EOS table and readers | `src/eos/` | NSCool format, CompOSE, analytic BSk19–26; composition as `NamedTuple`; pseudo-enthalpy h(P) |
| TOV structure | `src/structure/tov.jl` | enthalpy form (Lindblom 1992); enclosed baryon number and proper volume; mass targeting |
| NSCool profile reader | `src/structure/nscool_profile.jl` | run on exactly NSCool's structure (benchmarks) |
| Lagrangian grid | `src/grid.jl` | cells in baryon number; a face snapped onto the crust–core transition |
| Physics interface | `src/physics/interface.jl` | abstract types, `Restricted`, `Physics` bundle, registry, provenance |
| Heat-equation solver | `src/solver/` | ln T̃ vs ln t; tridiagonal Jacobian by 3-colour ForwardDiff; Rodas5P; boundary T_b from flux continuity; global energy-balance check |
| Isothermal reduced model | `src/solver/isothermal.jl`, `src/inference/isothermal_table.jl` | after thermal relaxation; tabulated version for inference |
| Results and provenance | `src/output.jl` | TSV + TOML with `run_hash` |

### Microphysics (normal matter)

| Module | Source |
|---|---|
| `ModifiedUrca(:n / :p)` | Yakovlev et al. 2001 / thesis Eqs. 2.75–2.76, proton branch corrected for 3k_Fp − k_Fn > k_Fℓ (Gusakov 2002, Eq. 15); or NSCool's form (`prescription = :nscool`) |
| `NucleonBremsstrahlung(:nn / :np / :pp)` | Friman & Maxwell 1979; Yakovlev et al. 2001 Eqs. 165–167; nn also for the unbound crust neutrons |
| `DirectUrca` | Lattimer et al. 1991; thesis Eq. 2.70; e and μ; optional smoothed threshold; NSCool's `nudurca_h` with `prescription = :nscool` |
| `HyperonDirectUrca(process)` | Yakovlev et al. 2001 Eqs. 123–124, Table 4 (Prakash et al. 1992; SU(3) couplings): Λp, Σ⁻n, Σ⁻Λ, Σ⁻Σ⁰, Σ⁰Σ⁺, Ξ⁻Λ, Ξ⁻Σ⁰, Ξ⁰Σ⁺, Ξ⁻Ξ⁰ |
| `PlasmonDecay` | Kantor & Gusakov 2007, Eqs. 15–32 (default); Yakovlev et al. 2001 Eqs. 38, 42 (`fit = :yakovlev2001`) |
| `ElectronIonBremsstrahlung` | Ofengeim, Kaminker & Yakovlev 2014, Eqs. 2–6, 14–21 (default); Kaminker et al. 1999 / Yakovlev et al. 2001 Eq. 76 (`fit = :kaminker1999`) |
| `DegenerateFermionHeatCapacity` | review Eqs. 8, 10; Pastore et al. 2015 interpolation for neutrons; hyperons and Δ isobars with their degeneracy |
| `IonHeatCapacity` | bcc Coulomb crystal: harmonic part computed here (`tools/coulomb_crystal_phonons.jl`) + anharmonic correction (Potekhin & Chabrier 2010, Eqs. 7–8); OCP liquid: Potekhin & Chabrier 2000 fit (own Monte Carlo as option `liquid = :ocp_mc`) + quantum correction −η²/12; electron polarization in liquid and crystal (Potekhin & Chabrier 2000, Eqs. 19–21 and 42, quantum suppression Q(η) of Potekhin & Chabrier 2010); Debye and ideal-gas options |
| `CoreLeptonConductivity` | Shternin & Yakovlev 2007, full collision frequencies (Eqs. 4–7, 16–17, 33–37); `full = false`: review Eq. 17; `nscool = true`: NSCool's variant |
| `CoreNeutronConductivity` | Baiko, Haensel & Yakovlev 2001 (nn and np collisions, in-medium cross sections, C = 1.2) |
| `CrustElectronConductivity` | Gnedin, Yakovlev & Potekhin 2001 App. A (electron–ion/phonon, finite nuclear size, optional umklapp freezing) + Shternin & Yakovlev 2006 (electron–electron) + impurities |
| `PCY97Envelope(eta)` | Potekhin, Chabrier & Yakovlev 1997 (thesis Eqs. 2.46–2.49) |
| `BPY16Envelope(mixture, rho_star, rho_b)` | Beznogov, Potekhin & Yakovlev 2016, App. A: H–He, He–C, C–Fe diffusive mixtures |
| `standard_physics()` | all of the above, with switches for every choice (`prescription`, `crust_neutrinos`, `hyperons`, `durca_prescription`, …) |

### Superfluidity

| Module / function | Source |
|---|---|
| `Superfluidity(n1S0, n3P2, p1S0, n3P2_type)` | gap models: `GaussianGap` (thesis Eq. 2.34; presets AO, CCDK, a, b, c, a2 of Table 2.2), `KaminkerGap` (Kaminker et al. 2001 shape; `ho15_gap(channel, model)` gives the 26 parameter sets of Ho et al. 2015, PRC 91, 015806, Table II, e.g. `ho15_gap(:ns, :SFB)`, `ho15_gap(:ps, :CCDK)`, `ho15_gap(:nt, :SYHHP)`), `TabulatedGap`; neutron pairing = channel with the larger T_c; ³P₂ type B (m_J = 0) or C |
| `gap_v` | Δ(T)/T for types A, B, C, Yakovlev et al. 2001 Eq. 188 |
| heat capacity | `DegenerateFermionHeatCapacity(; superfluidity, smoothing)`: Levenfish & Yakovlev 1994 control functions (checked against their defining integral within 5 %) |
| modified Urca | combined n + p reduction factors of Gusakov 2002 (Appendix, all regions, A, B, C); `:nscool`: single-species factors of Yakovlev et al. Eqs. 211–216 with min rule |
| bremsstrahlung, direct Urca | Yakovlev et al. 2001 Eqs. 199, 204, 220–222, 228–229; Gusakov 2002 Eqs. 54, 60 |
| `CooperPairEmission` | Yakovlev et al. 2001 Eqs. 236–241 with the in-medium couplings of Leinson 2009/2010 (default), or those of Yakovlev et al. / NSCool |
| `SpinWaveDecay` | Leinson, spin waves in the ³P₂ superfluid, Eq. 33 (optional) |
| `CoreNeutronConductivity(; superfluidity)` | Baiko et al. 2001 Eqs. 45–51 |
| `CoreLeptonConductivity(; superfluidity)` | Shternin & Yakovlev 2007 Eqs. 57–61, 84–92 (proton superconductivity; Eq. 92 with the correction noted in the review) |

### Axions

Axion–nucleon couplings L = Σ_N C_N/(2f_a) N̄γ^μγ₅N ∂_μa and the axion–electron
coupling C_e. Every axion module has `channel = :axion`, so `res.L[:axion]` is
tallied apart from the neutrinos, and `module_luminosities(model, res)` gives
the luminosity of each module.

| Module / function | Source |
|---|---|
| `AxionCouplings(; Cn, Cp, Ce, fa)`, `ksvz_couplings(fa)`, `dfsz_couplings(fa; tanβ, model = :I)`, `sedrakian_dfsz_couplings(fa; cos2β)`, `axion_fa(m_a)`, `axion_mass_meV(fa)` | KSVZ C_p = −0.47, C_n = −0.02; DFSZ C_p = −0.182 − 0.435 sin²β, C_n = −0.160 + 0.414 sin²β, C_e = sin²β/3 (DFSZ-I) or −cos²β/3 (II), tan β = ⟨H_u⟩/⟨H_d⟩; Sedrakian (2019) Eqs. 4–6 (his Table I); m_a = 5.70 meV (10⁹ GeV/f_a) |
| `AxionBremsstrahlung(pair, c; prescription)` | nn, np, pp in the core. `:thesis`: Iwamoto (2001) one-pion exchange as in Yanagi's thesis Eqs. 3.11–3.16 (m_π⁰, f = 1); `:b22`: Buschmann et al. (2022) SM Eqs. S1–S6 (m_π±, vacuum masses, β = 0.56/0.7/0.66, two-pion factor 0.838, in-medium γ⁶). Superfluid reduction: the neutrino bremsstrahlung factors (`brems_superfluid_factor`) |
| `AxionPBF(pairing, c, sf; prescription)` | n¹S₀ (crust and core), n³P₂ (m_J = 0, or type C), p¹S₀. `:thesis`: Sedrakian (2016) = Hamaguchi, Nagata & Zheng (2025) Eq. 24, with the exact phase-space integrals (`axion_pbf_integral`; Sedrakian's fits in `axion_pbf_integral_fit`); `:b22`: SM Eqs. S7–S10 (1.5 × the thesis rate × γ²); `gamma = :species` builds γ from the emitting species, as HNZ25 Fig. 5b requires |
| `AxionElectronBremsstrahlung(c; F)` | electron–nucleus bremsstrahlung in the crust, Q = (π²/15) α² α_ae Z² n_i T⁴ F / m_e² with g_ae = C_e m_e/f_a (Sedrakian 2019, Eq. 9); `F = :sedrakian2019` (his fits A1–A6 to the Nakagawa et al. 1987, 1988 correlation functions), `:born` (relativistic Born rate derived here, with the crust conductivity's screened, correlated interaction) or a number |
| `B22NeutrinoRate(process)`, `B22MediumFactor` | Buschmann et al. nucleon neutrino rates, SM Eqs. S11–S23 (Murca n/p, nn/np/pp bremsstrahlung, γ⁶) and γ² on the neutrino PBF |
| `axion_emissivities(c; prescription, superfluidity)`; `standard_physics(axion = c, axion_prescription = :thesis / :b22, nucleon_rates = :standard / :b22)` | the full set of axion modules; the electron channel is included whenever C_e ≠ 0 (`axion_options = (; electrons = false)` turns it off) |

### Equations of state and compositions

| Block | Source |
|---|---|
| species registry (`SPECIES`, `GENERAL_COMP_KEYS`, `fraction`, `mstar_ratio`, `general_composition`, `present_species`) | e, μ, n, p, Λ, Σ⁻⁰⁺, Ξ⁻⁰, Δ⁻⁰⁺⁺ (g = 4), u, d, s quarks with CompOSE indices; absent species have Y = 0, m*/m = 1; k_F = (6π²n/g)^{1/3} |
| `read_nscool_eos`, `read_nscool_crust`, `splice_eos` | NSCool-format tables (comments after numbers, Fortran `D` exponents) |
| `read_compose(dir; mass, micro_dir, crust_mstn, low_density)` | CompOSE tables (Typel et al. 2022): eos.t/nb/yq/thermo/compo/micro, cold β-equilibrated; crust from the nuclei of eos.compo (A_cell, A, Z, free neutrons), Landau masses (J = 40) or from the Dirac masses (J = 41) |
| `BSkEOS(K)`, `eos_table`, `bsk_*` | BSk19–21: Potekhin et al. 2013; BSk22–26: Pearson et al. 2018 App. C (+ erratum); effective masses Chamel, Goriely & Pearson 2009 Eq. A10; checked against the authors' Fortran routines (≤ 10⁻⁶) and the published radii, maximum masses and direct-Urca thresholds |

### Inference

| Block | |
|---|---|
| gradients through full runs | ForwardDiff through microphysics, boundary iteration and integrator, checked against finite differences for η, f_a, gap T_c,max and k_F0, modified Urca β (`benchmarks/gradients`). With pairing, use `cv_smoothing ≥ 0.05` (the heat-capacity jump at T_c otherwise makes the derivatives wrong) |
| `batch_map`, `batch_evolve` | runs on all Julia threads, ordered results, `BatchError` for failed items |
| `isothermal_table`, `isothermal_curve`, `Ts_inf_isothermal`, `IsothermalTableSet`, `table_at`, `layer_lhat_range` | reduced model: C_tot, L_ν, L_a tabulated against T̃, the outer crust as a stationary layer with the full model's conduction; ages by quadrature in ln T̃_b; ~1 ms per curve, differentiable in the envelope, the axion scale (f_a,ref/f_a)² and the mass |
| `thesis_sources`, `CoolingSource`, `AgePrior`, `source_loglike` | the 15 stars of Yanagi's Table 2.3; likelihood with the age marginalised by quadrature and a systematic error |
| `hmc_sample`, `ensemble_sample`, `autocorr_time`, `split_rhat` | HMC with dual-averaging step size and diagonal mass adaptation (Hoffman & Gelman 2014); affine-invariant ensemble (Goodman & Weare 2010) |

## Installation

Requires Julia ≥ 1.10 (tested with 1.13.4; CI runs 1.10 and the current
release). NSTherm is not registered; from a clone of this repository:

```julia
julia> cd("path/to/NSTherm")
julia> ] activate .
(NSTherm) pkg> instantiate
(NSTherm) pkg> test
```

To use it from another environment: `] dev path/to/NSTherm`.

To also run the APR tests, set `NSTHERM_APR_EOS` to the path of NSCool's
`EOS/APR_EOS_Cat.dat` before `test`; with `NSTHERM_APR_PROFILE` set to
`TOV/Profile/Prof_APR_Cat_1.4.dat` as well, the NSCool benchmark is also
checked (this needs the local benchmark data, which is not distributed). NSCool's tables are not distributed with NSTherm.

## Quick start

```julia
using NSTherm

eos   = read_nscool_eos("NSCool/EOS/APR_EOS_Cat.dat"; name = "APR_Cat")
star  = tov_for_mass(eos, 1.4)                 # M = 1.4 Msun, R = 11.60 km
grid  = make_grid(star; ncell = 150, rho_b = 1e10)

sf = Superfluidity(n1S0 = GaussianGap(1e10, 0.8, 0.4),   # or ho15_gap(:ns, :SFB), TabulatedGap, KaminkerGap
                   n3P2 = :a, p1S0 = :CCDK)              # thesis Table 2.2 presets
physics = standard_physics(prescription = :yakovlev2001,          # or :nscool
                           superfluidity = sf,                    # omit for normal matter
                           envelope = PCY97Envelope(eta = 0.0))     # η = g₁₄² ΔM/M
model = ThermalModel(grid, physics)
res   = evolve(model; ages_yr = 10 .^ range(0, 6.5, length = 27))

res.Ts_inf, res.L_photon, res.L[:neutrino]     # time series
res.energy_violation                            # global energy balance check
write_result("run", res)                        # run.tsv + run.toml (provenance)

# axions: KSVZ with f_a = 3e8 GeV (thesis prescription), or Buschmann et al.
ax = standard_physics(superfluidity = sf, envelope = PCY97Envelope(eta = 0.0),
                      axion = ksvz_couplings(3e8), axion_prescription = :thesis)
# standard_physics(...; axion = dfsz_couplings(3e8; tanβ = 10), axion_prescription = :b22, nucleon_rates = :b22)
rax = evolve(ThermalModel(grid, ax); ages_yr = 10 .^ range(0, 6, length = 25))
rax.L[:axion]                                   # axion luminosity at infinity
module_luminosities(ThermalModel(grid, ax), rax) # per module, e.g. "AxionPBF(p1S0)"

# other equations of state
eos_bsk = eos_table(BSkEOS(24))                 # analytic BSk24
# eos_cmf = read_compose("path/to/CompOSE/DS_CMF1/with_crust")

# run on NSCool's own structure instead of the TOV solution
star_nscool = read_nscool_profile("NSCool/TOV/Profile/Prof_APR_Cat_1.4.dat", eos)

# gradient of T_s^∞(10⁴ yr) with respect to the Murca β parameter
import ForwardDiff
f(b) = Ts_inf_at(ThermalModel(grid, Physics(heat_capacity = physics.heat_capacity,
        conductivity = physics.conductivity, envelope = physics.envelope,
        emissivity = (ModifiedUrca(:n; beta = b), ModifiedUrca(:p; beta = b),
                      physics.emissivity[3:end]...))), [1e4])[1]
ForwardDiff.derivative(f, 0.68)
```

Complete scripts: `examples/apr_minimal_cooling.jl` (standard physics),
`examples/apr_toy_cooling.jl` (placeholder power laws) and
`examples/axion_fit/` (HMC posterior of the KSVZ f_a from 15 stars, with
η and M per star as nuisance parameters; a demonstration, not a limit — see
its README).

## Documentation

- Docstrings: every exported name has one (`?evolve` in the REPL).
- API reference (Documenter): build it with
  ```
  julia --project=docs -e 'using Pkg; Pkg.develop(path = "."); Pkg.instantiate()'
  julia --project=docs docs/make.jl            # → docs/build/index.html
  ```
  The CI workflow builds it on every push and deploys it to the `gh-pages`
  branch on pushes to `main` (enable GitHub Pages for that branch to publish it).
- Benchmarks: the result plots are in `benchmarks/<name>/` ([Benchmarks](#benchmarks)).
- Changes: [`CHANGELOG.md`](CHANGELOG.md).

## Benchmarks

The result plot of each benchmark is in its folder of `benchmarks/`; the
inputs, scripts and reference data (NSCool and CoolAxions outputs, digitized
published curves) are not distributed. "NSCool's choices" means NSTherm run with the rate fits, reduction
factors, couplings and transport terms that NSCool uses, on NSCool's TOV
profile.

**Against NSCool**

- `benchmarks/nscool_minimal_nopairing/`: APR 1.4 M☉ without pairing. T_s^∞
  within 1.7 % of converged NSCool from 0.01 to 3 × 10⁶ yr, except crust
  relaxation (+4.6 % at 100 yr; inner-crust conductivity, nuclear-size
  model). The literature rates give ≈ 1 % lower T_s^∞ late. NSCool's default
  time steps are themselves 1–5 % off (16 % at 3 × 10⁶ yr).
- `benchmarks/nscool_minimal_pairing/` (B0): NSCool's example pairing model.
  Within 1.8 % from 0.01 to 3 × 10⁵ yr, except relaxation (+3.9 % at 42 yr).
  The literature PBF couplings move T_s^∞ by +12 % (Leinson 2010) or −7 to
  −9 % (Yakovlev et al. 2001) after the onset of ³P₂ pairing.
- `benchmarks/nscool_matrix/`: 26 models, APR / IOF_BSk21 / DD2 EOS,
  1.0–2.1 M☉ (three with direct Urca), three pairing sets, iron and accreted
  envelopes. Before 10 yr −1.2 to −2.1 % in all cases; during relaxation
  2–9 % warmer (same origin as above); in the neutrino era within 2.3 % in 23
  of 26; late times within 0.5–2.7 % (closest distance). The exceptions are a
  star just above the direct-Urca threshold (NSCool's single direct-Urca zone
  holds twice the converged volume) and a model in which the crust-bottom
  neutron PBF dominates (NSCool's interface half-cell). The matrix also showed
  where NSCool departs from the published formulas or from its own inputs:
  core conductivity without the neutron term, the form of its lepton
  conductivity, the η rescaling of its envelope, and its crust–core
  composition recipe; NSTherm reproduces each with the NSCool choices
  (`neutron_conductivity = false`, `lepton_conductivity = :nscool`,
  `nscool_eta`, `merge_crust.py`).

**Axions** (CoolAxions = NSCool with an axion module, same formulas)

- `benchmarks/axion_hamaguchi2018/` (B3, set-up of Hamaguchi et al. 2018
  Fig. 1, thesis prescription, APR 1.4 M☉, KSVZ and DFSZ; code-to-code against
  CoolAxions): on CoolAxions' own zones and temperatures the axion channels
  agree within 0.7 % (n¹S₀ 2.4 %, n³P₂ 2.3 % at its onset). In the full
  evolution against a CoolAxions run with converged time steps, T_c agrees
  within 0.8 % and the np, nn, p¹S₀ and n³P₂ luminosities within 7 % (pp, the
  smallest channel, 15 %), the T⁶ effect of those temperature differences. The
  n¹S₀ PBF from the crust bottom is 1.3–3.8 times larger in NSTherm (NSCool's
  interface half-cell).
- `benchmarks/axion_buschmann2022/` (B4, Buschmann et al. 2022 Fig. 2, B22
  axion and neutrino rates, BSk22 1.0 M☉): NSTherm run with NSCool's default
  time-step control falls on the published curves (L_a within 0.07 dex, L_ν
  and L_γ within 0.03 dex up to 10⁴ yr). The converged solution is 0.15 dex
  lower in L_a: NSCool's steps (×1.4–1.5 each) keep the core 2–6 % too hot,
  i.e. L_a 20–40 % and L_ν 30–55 % too high, and the published figure carries
  this error.
- `benchmarks/axion_hnz2025/` (B5, emissivity part; Hamaguchi, Nagata & Zheng
  2025 Figs. 3–4, proton PBF at fixed T): APR and BSk21 within the
  digitization of the paper, ∫4πr²ε_a dr +3.4 % and +3.7 %; on BSk21, BSk24,
  BSk25 stars from `BSkEOS`, at the same p_F,p the emissivity agrees with the
  paper within 1–2 %.

**Equations of state**

- `benchmarks/bsk_eos/` (B5, EoS part): `BSkEOS` against bskfit18.f (P, ρ(n),
  Y_e, Y_μ, m* ≤ 10⁻⁶; inner-crust A_cell ≤ 10⁻⁷), the published R(1.4)
  (within 0.016 km), M_max (0.005 M☉) and direct-Urca thresholds, and the
  CompOSE PCP(BSk22/24/25) tables (Y within 5×10⁻⁴, P rms 1–1.4 %). Two
  printed coefficients are corrected (BSk21 Y_e q₄, BSk25 p₈).
- `benchmarks/compose_cmf/` (B6, DS(CMF) 1, 2, 7, 8 from CompOSE): radii
  within 0.04 km of CompOSE's eos.mr; the onset masses of μ, Λ, Σ⁻, Δ⁻ and of
  direct Urca as found with NSCool. Cooling with the B22 axion and neutrino
  rates against converged CoolAxions, on NSCool's tables and profiles:
  emissivities on CoolAxions' zones within 0.4 % (hyperon direct Urca
  included); T_s^∞ within 1.6 % from 10³ yr on for all five stars (1.4 M☉
  and DS(CMF)-7 at 2.0 M☉ with Λ and Σ⁻), within 0.6 % before 30 yr, +9 to
  +15 % during crust relaxation.

**Inference**

- `benchmarks/gradients/`: without pairing AD = FD within 6×10⁻⁶ in
  d ln T_s/d ln p; with pairing and the default heat-capacity jump the
  derivatives are wrong (errors up to 590 %); with `cv_smoothing = 0.05` they
  agree within 10⁻³ (the FD noise).
- `benchmarks/isothermal_reduced/`: the reduced model against the full solver
  (APR 1.0/1.4/1.8 M☉, with and without pairing and axions, η = 10⁻¹³ and
  10⁻⁸): T_s^∞ within 0.12 % from 10⁴ yr on, −0.2 to −1.3 % at 10³ yr; before
  ~3×10³ yr (star not yet relaxed) use the full solver.

**Withheld.** Benchmarks with open questions (Yanagi's thesis Fig. 3.1, the
comparison of B3 with the published Hamaguchi et al. figure, Sedrakian 2019
for the axion–electron coupling, and the CoolAxions version of B4) are kept
outside the release until clarified.

## Conventions

- cgs units everywhere; temperatures in K; ages in yr at the interface, s inside.
- `ρ` is the mass-energy density ε/c²; `nb` in cm⁻³ (NSCool tables are converted from fm⁻³).
- T̃ = T e^Φ and L̃ = L e^{2Φ} are redshifted quantities; physics modules always
  receive the **local** temperature T.
- The envelope bottom ρ_b is a physics choice. An envelope model that defines
  T_b at a given density (GPE83: 10¹⁰ g cm⁻³) refuses a grid with another ρ_b.
- `η` and all other parameters mean exactly what their docstrings say: there are
  no hidden conversion factors.

## Adding a physics module

A module is a struct with its parameters and one method:

```julia
struct MyEmissivity{T} <: AbstractEmissivity
    Q0::T
end
NSTherm.emissivity(m::MyEmissivity, T, z::ZoneProps) = m.Q0 * (T / 1e9)^6 * z.comp.Yp
NSTherm.channel(::MyEmissivity) = :axion          # bookkeeping of luminosities
NSTherm.references(::MyEmissivity) = ["Author et al., Journal (year)"]
register!(:emissivity, "my_emissivity", MyEmissivity)   # optional: build by name
```

Keep methods generic in the type of `T` and of the parameters (no `Float64`
annotations), so that Jacobians and parameter gradients work through them.
The solver is not modified.

## Numerical method

Finite volumes in enclosed baryon number `a` on a staggered grid; state
u = ln T̃ evolved in x = ln t with the L-stable Rosenbrock method Rodas5P and
error control (default relative tolerance 10⁻⁶ on T̃). The Jacobian is
tridiagonal and is obtained from one evaluation of the right-hand side with
3-partial dual numbers. The outer boundary temperature T_b at ρ_b solves flux
continuity across the outermost half cell with the envelope luminosity.

Measured on APR 1.4 M☉ with the placeholder physics: 150 cells agree with
1200 cells to ≤ 0.15 % in T_s^∞ at all ages; a run takes ~0.05 s after
compilation (~0.4 s with the energy-balance check, which is on by default);
the global energy balance closes to ~10⁻⁵.

## Tests

`test/` (1087 tests in a clone of the repository with NSCool's APR files set, fewer without; about 4 min; tests that need the local benchmark data are skipped when it is absent)
contains:

- solver and structure: Schwarzschild constant-density star (R, M, proper
  volume, baryon number, metric, r(P)); analytic isothermal cooling; exact
  energy conservation of pure diffusion; global energy balance; agreement with
  the isothermal reduced model; spatial and temporal convergence; gradients
  (ForwardDiff vs finite differences, including through the boundary
  iteration); NSCool-format reader; NSCool-profile round trip; provenance;
- normal-matter microphysics: every rate against its source equation; Debye
  function; PCY97; BPY16 inversion and derivatives; exponential integral;
  Gnedin et al. Coulomb logarithm against quadrature and against their
  Fig. A1; Shternin & Yakovlev asymptotic regimes; crust neutrino fits and
  their continuation; Kantor–Gusakov plasma frequency limits; Ofengeim et al.
  Fig. 1; Coulomb-crystal heat capacity (moments, sum rule, joins, published
  curve, Potekhin & Chabrier 2000 Table II), anharmonic correction, OCP liquid
  (Debye–Hückel limit, own Monte Carlo against Potekhin & Chabrier 2000),
  electron polarization (their Figs. 3 and 6, classical and quantum limits of
  the crystal); neutron conductivity against the numbers quoted by Baiko et al.;
- superfluidity: gap shapes and Eq. 188 limits, heat-capacity control
  functions against their defining integral, Gusakov's Murca fits against the
  single-species factors on the axes and across their region boundaries, all
  reduction factors at v = 0, PBF limits, Shternin–Yakovlev asymptotes,
  derivatives through all superfluid modules;
- axions: couplings, exact PBF integrals against quadrature and their limits,
  HNZ25 Eq. 24, the B22 rates against their printed prefactors and against
  Iwamoto's formula, the 1.5 γ² relation, superfluid reduction, np sign
  dependence, registry and luminosity bookkeeping (L_a ∝ f_a⁻²); axion–electron
  coupling: the bremsstrahlung matrix element against an explicit Dirac-matrix
  evaluation, the angular factor against a direct quadrature and its limits, F
  against the closed-form Coulomb logarithm (non-relativistic) and the ln γ
  slope of Iwamoto's limit, Sedrakian's fits and Eqs. 8–10 (prefactor 10.85
  vs the printed 1.08), Table I couplings, DFSZ-I/II C_e, scalings, AD, wiring;
- equations of state: species registry and degeneracy, the CompOSE reader on a
  synthetic five-point folder (units, crust composition, Landau/Dirac masses,
  splicing with NSCool's crust), `BSkEOS` against bskfit18.f and the published
  BSk24 star, hyperon direct Urca against Table 4 and Eq. 124, NSCool's direct
  Urca and ion-volume factor;
- inference: gradients with pairing and axions against finite differences,
  batched runs and error capture, isothermal tables against the full solver
  and their mass interpolation and gradients, the observational data and
  likelihood (normalisation, split normal, age convolution), HMC and ensemble
  samplers on Gaussian targets, autocorrelation time of an AR(1) process;
- regressions of the pre-release review (`test/test_regressions.jl`);
- NSCool benchmarks with and without pairing (optional, need NSCool's APR files and the local benchmark data).

## Notes on the physics

**Crust transport.**

- In Eq. A9 of Gnedin et al. the factor of G_σ is typeset with t_p², which would
  remove the quantum suppression it is meant to describe; the code uses t_p⁻².
  With this choice the conductivities of their Fig. A1 are reproduced within
  0.15 dex (tested), and the conductivity inferred from NSCool's temperature
  and luminosity profiles agrees within 5–15 % in the outer crust.
- Finite nuclear size uses a uniform proton core of radius 1.6 Z^{1/3} fm
  (`proton_radius`); NSCool's choice is not documented. This parameter moves
  T_s^∞ at the crust-relaxation epoch (≈ 100 yr) by a few per cent.
- Umklapp freezing (Gnedin et al. Eqs. A17–A19) is off by default, following
  Chugunov (2012) as summarized in the review (App. A.2.1); NSCool includes it
  (it matters only below ≈ 3 × 10⁷ K).

**Ion heat capacity.** The fit of the harmonic crystal (Baiko, Potekhin &
Yakovlev 2001) is not in the project papers, so the crystal was computed from
first principles; the OCP liquid was computed the same way before Potekhin &
Chabrier (2000) was added and is kept as an independent check. Both are
reproducible with the scripts in `tools/`:

- crystal: Ewald dynamical matrix of the bcc lattice with a uniform
  background, Brillouin-zone quadrature on a 128³ grid. Checks: Madelung
  constant −0.895929256, Kohn sum rule ⟨ω²⟩ = ω_p²/3 to 10⁻¹⁶, acoustic and
  plasma modes at k → 0, ⟨ω⟩/ω_p = 0.5113875, ⟨ω⁻¹⟩ω_p → 2.7985 and
  ⟨ω⁻²⟩ω_p² → 12.97 (Gnedin et al. quote ≈ 3 and ≈ 13), low-T law equivalent
  to Debye with Θ_D = 0.4532 T_p (review: ≈ 0.45 T_p). Relative to the Debye
  model the heat capacity is 30 % lower at T = 0.1 T_p;
- liquid: Metropolis Monte Carlo of the classical OCP (Ewald, N = 250,
  Γ = 0.5–200), fitted with a form that has the Debye–Hückel limit; the
  derived excess heat capacity agrees with the independent fluctuation
  estimate within the statistical error for Γ ≥ 2 (1.9–3.4 per ion in total
  for Γ = 5–175, instead of 3/2). The default is the Potekhin & Chabrier
  (2000) fit (Eqs. 15–16, the set fitted to Caillol's 1999 Monte Carlo); the
  two excess heat capacities agree within 1.1 % for Γ = 5–175, and the bcc
  moments and Madelung constant above match their Table II;
- cross-check: the harmonic heat capacity agrees within 3 % with the Baiko et
  al. (2001) curve shown in Fig. 2 of Potekhin & Chabrier (2010), from
  T = T_p down to T = 0.01 T_p;
- from Potekhin & Chabrier (2010): the anharmonic correction of the crystal
  (+0.28 per ion at Γ = 175, suppressed for T ≪ T_p; their Eq. 8 is printed
  without the minus sign of f_ah⁽⁰⁾, which their Figs. 1–2 require — the
  implementation reproduces Fig. 2 within 4 %) and the lowest-order quantum
  correction of the liquid;
- from Potekhin & Chabrier (2000): electron polarization (ion–electron
  interaction). Liquid: Eqs. 19–21; crystal: Eq. 42, multiplied by the
  quantum suppression factor Q(η) of Potekhin & Chabrier (2010, Eqs. 9–10)
  so that it vanishes for T ≪ T_p. The free energies reproduce Figs. 3 and 6
  of the 2000 paper; heat capacities follow by automatic differentiation
  (C/Nk = −(F′ + F″) in y = ln T at fixed density). Size: −0.03 to −0.15 per
  ion in the liquid; in the crystal −0.02 classically, up to +0.3 per ion
  (≈ 30 % of the harmonic value) near T ≈ T_p/8 for Z = 40.

In the benchmark the anharmonic and quantum corrections change T_s^∞ by
< 0.05 %, electron polarization by ≤ 0.2 %.

**Axion–electron coupling.** The published prescription (Sedrakian 2019) has
three issues, kept as options:

- Eq. 10 prints the coefficient 1.08, 10 times below Eq. 9 (`prefactor = :eq10`).
- His solid-phase fit makes F vanish for Γ ≳ 2000 (`gamma_cap`).
- The inner-crust density may be read as nuclei only or total (`density`).

The rate is checked by the tests: matrix element against an explicit
Dirac-matrix evaluation, normalization against Sedrakian's Eq. 9 and
Nakagawa et al. (1987). In our runs the channel changes T_s by ≤ 1.2 % and is
≤ 0.8 % of the total luminosity for cos²β ≤ 1, f_a ≥ 5×10⁷ GeV. Up to v0.6.0
the DFSZ C_e was cos²β/3 (then unused); it is now sin²β/3 (DFSZ-I) with
tan β = ⟨H_u⟩/⟨H_d⟩.

**Findings on NSCool** (from the benchmarks).

- NSCool's TOV solver uses G M☉/c² = 1.484 km (+0.5 %) and c² = 9×10²⁰; its
  stars are 0.3 % smaller at 1.4 M☉ (1 % at 2.0 M☉ near M_max) and denser,
  which moves direct-Urca volumes (T_s^∞ +16 % for DS(CMF)-2 at 10³ yr with
  NSTherm's TOV). This is the origin of the 30–40 m radius offsets in the
  benchmarks.
- NSCool's hyperon direct Urca uses m*/m ratios instead of the effective
  masses of Yakovlev et al. Eq. 124 (factor m₁m₂/m_n² = 1.51 for Σ⁻ → Λ), the
  coefficient 4.24×10²⁷ and (n_ℓ/n₀)^{1/3} for the leptons; it multiplies the
  crust nn bremsstrahlung by 1 − v_ion with v_ion from the total density.
- The direct-Urca luminosity of a star with a small direct-Urca core converges
  irregularly with the grid (DS(CMF)-2: +15 % at 150 cells, ±5 % at 300–2400);
  NSCool's own zoning is 2–3 % off. A sub-cell threshold treatment is open.

**Not included.** Latent heat of melting; entrainment of dripped neutrons by
the nuclei; e⁺e⁻ pair annihilation (negligible for ρ_b ≥ 10¹⁰ g cm⁻³ at
T ≲ 10¹⁰ K); modified Urca and bremsstrahlung with hyperons, Δ direct Urca,
quark-matter processes (the registry has the quark species);
finite-temperature CompOSE tables; the finite-temperature modified Urca rates
of Suleiman, Oertel & Mancini (2023) (numerical phase-space integrals without
a fit for T ≲ 10¹⁰ K); axion–photon (Primakoff) coupling; electron processes
in the core (e–p, e–e) for axions.

## Tools

`tools/` has its own environment (`julia --project=tools`, adds SpecialFunctions)
and the scripts that produce the generated files in `src/physics/`:

| Script | Output | Run time |
|---|---|---|
| `coulomb_crystal_phonons.jl` | `src/physics/coulomb_crystal_table.jl` (harmonic bcc Coulomb crystal) | ≈ 1 min |
| `ocp_liquid_mc.jl` | `tools/data/ocp_mc_N250_*.tsv` (OCP Monte Carlo) | ≈ 2 min per Γ |
| `fit_ocp_liquid.jl` | `src/physics/ocp_liquid_fit.jl` (fit of the MC data) | seconds |

The package itself does not depend on `tools/`.

## Repository layout

```
src/            package source (eos/, structure/, physics/, solver/, inference/)
test/           test suite (Pkg.test)
benchmarks/     result plots of the benchmarks against NSCool, CoolAxions and published results
examples/       example scripts and the axion fit
docs/           Documenter set-up of the API reference
tools/          scripts that generate tables in src/physics/
```

## Citing

If you use NSTherm in published work, please cite it as described in
[`CITATION.cff`](CITATION.cff), together with the papers of the physics modules
you use (each module lists them: `references(m)`, and every run records them
in its provenance file).

## History

Developed in milestones: 1 solver core, 2 normal-matter microphysics, 3
superfluidity, 4 axions, 5 CompOSE / BSk equations of state and general
compositions, 6 inference; then the axion–electron coupling and the first
public release (0.7.0). Up
to version 0.3.0-dev the package was developed under the working name
NewNSCool. See [`CHANGELOG.md`](CHANGELOG.md).

## License

MIT, see [`LICENSE`](LICENSE).
