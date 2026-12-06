# Example: f_a from several cooling neutron stars (Milestone 6)

A worked example of inference with NSTherm: the posterior of the KSVZ axion
decay constant f_a from the isolated neutron stars of Table 2.3 of
K. Yanagi's dissertation (arXiv:2003.08199), with the envelope composition η
and the mass of every star as nuisance parameters, sampled by Hamiltonian
Monte Carlo with gradients from ForwardDiff. **It demonstrates the machinery;
the numbers below are not an axion limit** (see "Reading the result").

```
julia --project=. -t 2 examples/axion_fit/run_fit.jl 0.05 1500          # 15 stars, sigma_sys = 0.05 dex (~25 min)
julia --project=. -t 2 examples/axion_fit/run_fit.jl 0.10 1500          # sigma_sys = 0.10 dex
julia --project=. -t 2 examples/axion_fit/run_fit.jl 0.05 1500 young    # the 8 stars with ages < 1e5 yr
julia --project=. examples/axion_fit/run_fit.jl curves 8.42 9.29 11.0   # curves.tsv
python3 examples/axion_fit/plot.py 0.05                                  # fit_0.05.png (also 0.10, 0.05_young)
```
Figures `fit_<tag>.png`: posterior of log₁₀ f_a by chain, and the data with
reduced-model curves for log₁₀ f_a = 8.42, 9.29, 11, M = 1.0, 1.4, 1.8 M☉
and η = 10⁻¹⁸, 10⁻⁷.
(`NSTHERM_APR_EOS` = path of NSCool's `APR_EOS_Cat.dat`.)

## Model

- APR, NSTherm TOV, 150 cells, ρ_b = 10¹⁰ g cm⁻³; `standard_physics` (literature
  rates) with the pairing of the dissertation's Chap. 3: SFB n¹S₀, Gaussian
  n³P₂ (T_c,max = 5.5×10⁸ K, k_F0 = 2.3, Δk_F = 0.58 fm⁻¹), CCDK p¹S₀; KSVZ
  axions in the thesis prescription; PCY97 envelope.
- Reduced model: `isothermal_table` for M = 1.0 … 1.8 M☉ (step 0.1; APR has no
  direct Urca below 1.97 M☉), `IsothermalTableSet` interpolation in M,
  L_a ∝ f_a⁻² (`axion_scale`). Building the 9 tables takes 26 s; one curve
  ~1 ms; one gradient of the full posterior (31 parameters) 18–28 ms on 2
  threads.
- Data (`thesis_sources()`): kinematic ages where available (split normal,
  or uniform over a quoted range), otherwise the spin-down age within a
  factor 3 (uniform in log age), as in the dissertation; log T_s^∞ with its
  quoted (asymmetric) errors plus `sigma_sys` in quadrature. Ages are
  marginalised inside the likelihood by quadrature.
- Priors, all uniform: log₁₀(f_a/GeV) ∈ [7, 11]; per star log₁₀ η ∈ [−18, −7],
  M ∈ [1.0, 1.8] M☉. Sampled in unconstrained (logit) coordinates.
- HMC: 2 chains × 1500 draws after 750 adaptation draws, 8–24 leapfrog steps.

## Results (`summary_*.tsv`)

| data | σ_sys | 5 % quantile of log₁₀ f_a | median | P(log₁₀ f_a < 9) | R̂ (f_a) | divergences |
|---|---|---|---|---|---|---|
| 15 stars | 0.05 dex | 9.29 | 10.18 | 0.011 | 1.001 | 0 |
| 15 stars | 0.10 dex | 9.15 | 10.12 | 0.021 | 1.000 | 0 |
| 8 stars < 10⁵ yr | 0.05 dex | 8.42 | 9.64 | 0.27 | 1.002 | 0 |

All R̂ ≤ 1.005; integrated autocorrelation times are 1–3 draws except, in
the 15-star run with σ_sys = 0.05, the mass of PSR J2043+2740 (21) and η of
PSR J1740+1000 (11). Acceptance 0.81–0.91.

**Reduced model vs full solver** (`checks_*.tsv`): at nine posterior draws the
full solver (same physics, the star's mass and η, NSTherm TOV, 150 cells)
gives T_s^∞ within 0.3 % of the tables at the ages of B0656+14, J0538+2817 and
Vela.

## Reading the result

- With all 15 stars, log₁₀ f_a < 9.3 (m_a > 2.9 meV) is disfavoured. This
  comes from a tension, not from the axions: the hot middle-aged pulsars
  (J1740+1000, J1741−2054, B1055−52, Geminga, B0656+14) lie above the
  minimal-cooling band at their spin-down ages (right panel of the figure) and
  are fitted only at the young end of their age range, with light-element
  envelopes, on the steep photon-era drop. Any extra cooling worsens them. The
  dissertation (Chap. 4) attributes such stars to internal heating.
  XMMU J1732−344 (T_s^∞ = 1.8 MK at 1–4×10⁴ yr) lies above all curves even
  with η = 10⁻⁷; its posterior sits at the largest η.
- Without the seven stars older than 10⁵ yr the 5 % quantile moves to 8.42
  (f_a > 2.6×10⁸ GeV, m_a < 22 meV), the range of the published limits from
  Cas A (f_a ≳ (5–7)×10⁸ GeV, dissertation Chap. 3) and from isolated stars
  (m_a < 16 meV, Buschmann et al. 2022), which use other data, gaps and
  statistics.
- The lower tail depends on the fixed gap model (strong ³P₂ and CCDK pairing
  suppress the neutrino emission and leave the axion PBF and bremsstrahlung
  relatively larger), on the stars and their errors, and on the prior range;
  the median reflects the flat prior up to 10¹¹ GeV.
- Not included: heating, uncertain gaps as parameters, direct Urca (APR has none
  in the mass range), distance and atmosphere systematics beyond `sigma_sys`.
