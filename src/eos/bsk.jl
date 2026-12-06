# Analytic representations of the unified Brussels-Montreal equations of state
# BSk19, 20, 21 (Potekhin, Fantina, Chamel, Pearson & Goriely, A&A 560, A48,
# 2013) and BSk22, 24, 25, 26 (Pearson, Chamel, Potekhin, Fantina, Ducoin,
# Dutta & Goriely, MNRAS 481, 2994, 2018, Appendix C; erratum MNRAS 486, 768,
# 2019), with the nucleon effective masses of the underlying Skyrme
# functionals (Chamel, Goriely & Pearson, PRC 80, 065804, 2009, Eq. A10).
#
# Densities n in fm⁻³ unless stated otherwise; ρ in g cm⁻³; P in dyn cm⁻².

const BSK_MODELS = (19, 20, 21, 22, 24, 25, 26)

"""
    BSkEOS(model)

Analytic unified equation of state BSk`model` (19, 20, 21, 22, 24, 25 or 26):
P(ρ), ρ(n_b), core lepton fractions, inner- and outer-crust composition and
nucleon effective masses from the published fits. Use [`eos_table`](@ref)
to sample it into an [`EOSTable`](@ref) for the structure and the grid.

Sources:
- BSk19–21: Potekhin et al. (2013): P(ρ) Eq. 3 (Table 2), ρ(n) Eq. 6
  (Table 3), Y_e and Y_μ Eq. 9 (Table 6), inner crust A′, A, Z Eqs. 14–16
  (Table 7). Their outer crust (Pearson et al. 2011, not tabulated in that
  paper) is replaced by the HFB-24 sequence of Pearson et al. (2018), Table 4.
- BSk22–26: Pearson et al. (2018), App. C: energy per nucleon Eqs. C1–C2
  (Table C1), P(ρ) Eq. C4 (Table C2), inner crust Z_eq, Y_p, Z_cl, Y_nf
  Eqs. C5–C12 (Tables C3–C6, 8–11 with the proton-drip densities of the
  erratum), core Y_e Eq. C17 (Table C7) and Y_μ Eq. C16, outer crust
  Tables 3–6.
- Effective masses: Eq. A10 of Chamel et al. (2009) with the Skyrme
  parameters of Goriely, Chamel & Pearson (PRC 82, 035804, 2010, Table IV;
  PRC 88, 024308, 2013, Table II), as also used in the authors' Fortran
  routines (bskfit18.f, Ioffe Institute).
- Below proton drip the complete Z_eq sequences of the authors' routines are
  used (Tables 8–11 list the principal values).
- Two printed coefficients are replaced by the values of the authors'
  routines: q₄⁽ᵉ⁾ = 16.31 for BSk21 (Table 6 of Potekhin et al. reads 6.31;
  16.31 reproduces their direct-Urca threshold n = 0.45 fm⁻³, 6.31 gives
  0.30) and p₈ = 2.31 for BSk25 in Table C1 (printed 2.54; 2.31 is closer to
  the CompOSE PCP(BSk25) energy density).
"""
struct BSkEOS
    model::Int
    function BSkEOS(model::Integer)
        model in BSK_MODELS || throw(ArgumentError("BSk$model: available models are $(BSK_MODELS)"))
        new(Int(model))
    end
end
Base.show(io::IO, m::BSkEOS) = print(io, "BSkEOS(", m.model, ")")

_bsk_index(m::BSkEOS) = something(findfirst(==(m.model), BSK_MODELS))   # model checked by the constructor

# ---------------------------------------------------------------------------
# P(ρ): Potekhin et al. (2013) Eq. 3 and Pearson et al. (2018) Eq. C4.
# Parameters in the order of Pearson et al. Table C2 (centre before width in
# the two Lorentzian terms; Potekhin et al. Table 2 lists a19, a20 and a22,
# a23 the other way round).
const _BSK_P = (
    (3.916, 7.701, 0.00858, 0.22114, 3.269, 11.964, 13.349, 1.3683, 3.254, -12.953, 0.9237, 6.20, 14.383,
     16.693, -1.0514, 2.486, 15.362, 0.085, 11.68, 6.23, -0.029, 14.19, 20.1),                    # BSk19
    (4.078, 7.587, 0.00839, 0.21695, 3.614, 11.942, 13.751, 1.3373, 3.606, -22.996, 1.6229, 4.88, 14.274,
     23.560, -1.5564, 2.095, 15.294, 0.084, 11.67, 6.36, -0.042, 14.18, 14.8),                     # BSk20
    (4.857, 6.981, 0.00706, 0.19351, 4.085, 12.065, 10.521, 1.5905, 4.104, -28.726, 2.0845, 4.89, 14.302,
     22.881, -1.7690, 0.989, 15.313, 0.091, 11.65, 4.68, -0.086, 14.15, 10.0),                     # BSk21
    (6.682, 5.651, 0.00459, 0.14359, 2.681, 11.972, 13.993, 1.2904, 2.665, -27.787, 2.0140, 4.09, 14.135,
     28.03, -1.921, 1.08, 14.89, 0.098, 11.67, 4.75, -0.037, 14.10, 11.9),                         # BSk22
    (6.795, 5.552, 0.00435, 0.13963, 3.636, 11.943, 13.848, 1.3031, 3.644, -30.840, 2.2322, 4.65, 14.290,
     30.08, -2.080, 1.10, 14.71, 0.099, 11.66, 5.00, -0.095, 14.15, 9.1),                          # BSk24
    (7.210, 5.196, 0.00328, 0.12516, 4.624, 12.16, 9.348, 1.6624, 4.660, -28.232, 2.0638, 5.27, 14.365,
     29.10, -2.130, 0.865, 14.66, 0.069, 11.65, 6.30, -0.172, 14.18, 8.6),                         # BSk25
    (3.672, 7.844, 0.00876, 0.22604, 3.129, 11.939, 13.738, 1.3389, 3.112, -23.031, 1.6264, 4.83, 14.272,
     23.28, -1.542, 2.10, 15.31, 0.083, 11.66, 6.16, -0.042, 14.18, 14.8))                         # BSk26

_fermi_fn(x) = 1 / (exp(x) + 1)

"""
    bsk_pressure(m::BSkEOS, rho) -> P [dyn cm⁻²]

P(ρ) fit (Potekhin et al. 2013 Eq. 3; Pearson et al. 2018 Eq. C4), for
ρ ≳ 10⁶ g cm⁻³.
"""
function bsk_pressure(m::BSkEOS, rho)
    a = _BSK_P[_bsk_index(m)]
    x = log10(rho)
    z = (a[1] + a[2] * x + a[3] * x^3) / (1 + a[4] * x) * _fermi_fn(a[5] * (x - a[6])) +
        (a[7] + a[8] * x) * _fermi_fn(a[9] * (a[6] - x)) +
        (a[10] + a[11] * x) * _fermi_fn(a[12] * (a[13] - x)) +
        (a[14] + a[15] * x) * _fermi_fn(a[16] * (a[17] - x)) +
        a[18] / (1 + (a[20] * (x - a[19]))^2) + a[21] / (1 + (a[23] * (x - a[22]))^2)
    return exp10(z)
end

# ---------------------------------------------------------------------------
# ρ(n): BSk19-21, Potekhin et al. (2013) Eq. 6, Table 3 (ρ = n m_u (1 + Δρ),
# m_u = 1.66×10⁻²⁴ g); BSk22-26, Pearson et al. (2018) Eqs. C1-C2, Table C1
# (ρ = n (e_eq + M_n c²)/c², e_gr = −9.1536 MeV, M_n c² = 939.5654 MeV).
const _BSK_RHO_1921 = ((0.259, 2.30, 0.0339, 0.1527, 1.085e-5, 3.50, 0.6165, 3.487),
                       (0.632, 2.71, 0.0352, 0.383, 1.087e-5, 3.51, 0.6167, 3.4815),
                       (3.85, 3.19, 0.0436, 1.99, 1.075e-5, 3.44, 0.6154, 3.531))
const _BSK_E_2226 = ((7.02e8, 1.133e11, 6.19e7, 4.54e6, 5.46e5, 15.24, 0.0683, 8.86, 4611.0, 48.07, 2.697, 81.7, 7.05, 1.50),
                     (6.59e8, 9.49e10, 6.95e7, 5.63e6, 6.51e5, 19.37, 0.1028, 4.09, 6726.0, 29.57, 2.6728, 19.51, 4.39, 1.75),
                     (6.411e8, 8.76e10, 7.40e7, 6.31e6, 7.13e5, 22.11, 0.1217, 2.31, 8317.0, 25.63, 2.507, 7.92, 3.92, 2.06),
                     (1.3995e8, 1.066e9, 7.472e8, 3.599e7, 2.906e6, 0.3051, -0.54068, 388.5, 776.5, 15.435, 2.2483, 0.3029, 18.66, 0.569))
const BSK_EGR = -9.1536                 # MeV, m(⁵⁶Fe)/56 − M_n c²
const BSK_MNC2 = 939.5654               # MeV
const BSK_MU_G = 1.66e-24               # g (Potekhin et al. 2013, Eq. 4)

"""
    bsk_energy_per_nucleon(m::BSkEOS, n) -> e_eq [MeV]

Energy per nucleon minus the neutron rest energy (Pearson et al. 2018,
Eq. C1), BSk22–26 only.
"""
function bsk_energy_per_nucleon(m::BSkEOS, n)
    m.model >= 22 || throw(ArgumentError("Eq. C1 is for BSk22-26"))
    p = _BSK_E_2226[_bsk_index(m)-3]
    w1 = 1 / (1 + p[9] * n)
    w2 = 1 / (1 + (p[13] * n)^p[14])
    eL = (p[1] * n)^(7 / 6) / (1 + sqrt(p[2] * n)) * (1 + sqrt(p[4] * n)) /
         ((1 + sqrt(p[3] * n)) * (1 + sqrt(p[5] * n)))
    eM = p[6] * n^p[7] * (1 + p[8] * n)
    eH = (p[10] * n)^p[11] / (1 + p[12] * n)
    return BSK_EGR + eL * w1 + eM * (1 - w1) * w2 + eH * (1 - w2)
end

"""
    bsk_rho(m::BSkEOS, n) -> ρ [g cm⁻³]

Mass-energy density at baryon density n [fm⁻³].
"""
function bsk_rho(m::BSkEOS, n)
    if m.model <= 21
        b = _BSK_RHO_1921[_bsk_index(m)]
        f1 = _fermi_fn(1.1 * log10(n) + b[8])
        D = (1 - f1) * (b[1] * n^b[2] + b[3] * sqrt(n)) / (1 + b[4] * n)^2 + f1 * n / (b[5] + b[6] * n^b[7])
        return n * 1e39 * BSK_MU_G * (1 + D)
    end
    return n * (bsk_energy_per_nucleon(m, n) + BSK_MNC2) * MEV_FM3_TO_GCM3
end

"""
    bsk_nb(m::BSkEOS, rho) -> n_b [fm⁻³]

Inverse of [`bsk_rho`](@ref) (secant iterations in ln n, as Pearson et al.
Eq. C3).
"""
function bsk_nb(m::BSkEOS, rho)
    n0 = rho / ((BSK_EGR + BSK_MNC2) * MEV_FM3_TO_GCM3)
    r0 = bsk_rho(m, n0)
    n1 = n0 * rho / r0
    for _ in 1:50
        r1 = bsk_rho(m, n1)
        abs(r1 / rho - 1) < 1e-13 && return n1
        s = log(n1 / n0) / log(r1 / r0)
        n0, r0 = n1, r1
        n1 = n1 * exp(s * log(rho / r1))
    end
    return n1
end

# ---------------------------------------------------------------------------
# Neutron drip and crust-core densities (fm⁻³): Potekhin et al. (2013)
# Table 7; Pearson et al. (2018) Tables 7 and 14 (n_cc).
const _BSK_ND = (2.63464e-4, 2.62873e-4, 2.57541e-4, 2.69e-4, 2.56e-4, 2.50e-4, 2.61e-4)
const _BSK_NCC = (0.0885, 0.0854, 0.0809, 0.0716068, 0.0807555, 0.0855534, 0.0849477)
"""Baryon density [fm⁻³] at neutron drip (outer/inner crust interface)."""
bsk_neutron_drip(m::BSkEOS) = _BSK_ND[_bsk_index(m)]
"""Baryon density [fm⁻³] at the crust-core interface."""
bsk_crust_core(m::BSkEOS) = _BSK_NCC[_bsk_index(m)]

# ---------------------------------------------------------------------------
# Core: lepton fractions
const _BSK_YE_1921 = ((-0.0157, 0.9063, 0.0, 26.97, 106.5, 4.82), (-0.0078, 0.745, 0.508, 22.888, 0.449, 0.00323),
                      (0.00575, 0.4983, 9.673, 16.31, 38.364, 0.0))
const _BSK_YMU_1921 = ((-0.0315, 0.25, 0.0, 12.42, 72.4, 19.5), (-0.0364, 0.2748, 0.2603, 12.99, 0.0767, 0.00413),
                       (-0.0365, 0.247, 11.49, 24.55, 48.544, 0.0))
const _BSK_YE_2226 = ((-0.0024, 0.456, 12.349, 16.15, 48.72, 0.311, 3.674), (0.0021, 0.581, 9.874, 16.20, 39.20, -0.148, 4.0),
                      (0.0164, 0.410, 4.471, 3.89, 17.64, -0.517, 4.0), (-0.0064, 0.690, 0.6074, 28.11, 2.455, 0.344, 4.6))

"""
    bsk_core_fractions(m::BSkEOS, n) -> (Ye, Ymu)

Electron and muon fractions per baryon in the core: Potekhin et al. (2013)
Eq. 9 (BSk19–21); Pearson et al. (2018) Eq. C17 for Y_e and Eq. C16 (μ_e =
μ_μ) for Y_μ (BSk22–26). Y_p = Y_e + Y_μ.
"""
function bsk_core_fractions(m::BSkEOS, n)
    k = _bsk_index(m)
    if m.model <= 21
        f(q) = max((q[1] + q[2] * n + q[3] * n^4) / (1 + q[4] * n^1.5 + q[5] * n^4) * exp(-q[6] * n^5), zero(n))
        return f(_BSK_YE_1921[k]), f(_BSK_YMU_1921[k])
    end
    p = _BSK_YE_2226[k-3]
    Ye = max((p[1] + p[2] * n + p[6] * n^1.5 + p[3] * n^p[7]) / (1 + p[4] * n^1.5 + p[5] * n^p[7]), zero(n))
    xe = cbrt(3π^2 * Ye * n) / MEC_FM                 # p_Fe/(m_e c)
    r = (SPECIES.mu.mass_MeV / SPECIES.e.mass_MeV)^2
    s = 1 + xe^2 - r
    Ymu = s > 0 ? MEC_FM^3 * s^1.5 / (3π^2 * n) : zero(n)
    return Ye, Ymu
end

# ---------------------------------------------------------------------------
# Effective masses: Chamel, Goriely & Pearson (2009) Eq. A10,
#   ħ²/2M*_q = ħ²/2M_q + ¼t₁[(1 + x₁/2)n − (½ + x₁)n_q] + ¼t₂[(1 + x₂/2)n + (½ + x₂)n_q]
#            + ¼t₄[(1 + x₄/2)n − (½ + x₄)n_q]n^β + ¼t₅[(1 + x₅/2)n + (½ + x₅)n_q]n^γ,
# with t₂ = 0, t₂x₂ finite for the BSk functionals.
# (t₁ [MeV fm⁵], t₂x₂ [MeV fm⁵], t₄, t₅, x₁, x₄, x₅, β); γ = 1/12. Goriely et
# al. (2010) Table IV and (2013) Table II, as in the Ioffe routine EFFMBSk.
const _BSK_SKYRME = ((403.072, -1055.55, -60.0, -90.0, -0.137960, -6.0, -13.0, 1 / 3),      # BSk19
                     (438.219, -1147.64, -100.0, -120.0, -0.392047, -3.0, -11.0, 1 / 6),    # BSk20
                     (396.131, -1390.38, -100.0, -150.0, 0.0648452, 2.0, -11.0, 1 / 2),     # BSk21
                     (404.461, -1396.13, -100.0, -150.0, 0.0627540, 2.0, -11.0, 1 / 2),     # BSk22
                     (395.766, -1389.61, -100.0, -150.0, 0.0563535, 2.0, -11.0, 1 / 2),     # BSk24
                     (431.093, -1387.47, -200.0, -150.0, 0.111366, 2.0, -11.0, 1 / 2),      # BSk25
                     (439.536, -1147.70, -100.0, -120.0, -0.404961, -3.0, -11.0, 1 / 6))    # BSk26

"""
    bsk_effective_masses(m::BSkEOS, n, Yp) -> (mstp, mstn)

Landau effective-mass ratios M*/M of protons and neutrons in homogeneous
matter of baryon density n [fm⁻³] and proton fraction Y_p (Chamel et al.
2009, Eq. A10). For the unbound neutrons of the inner crust use n = n_nf,
Y_p = 0.
"""
function bsk_effective_masses(m::BSkEOS, n, Yp)
    t1, t2x2, t4, t5, x1, x4, x5, β = _BSK_SKYRME[_bsk_index(m)]
    γ = 1 / 12
    D(Yq) = t1 * ((1 + x1 / 2) - (0.5 + x1) * Yq) + t2x2 * (0.5 + Yq) +
            t4 * ((1 + x4 / 2) - (0.5 + x4) * Yq) * n^β + t5 * ((1 + x5 / 2) + (0.5 + x5) * Yq) * n^γ
    Yn = max(1 - Yp, zero(Yp))
    hc2 = HBARC_MEV^2
    mstp = 1 / (1 + 0.5 * D(Yp) * n * SPECIES.p.mass_MeV / hc2)
    mstn = 1 / (1 + 0.5 * D(Yn) * n * SPECIES.n.mass_MeV / hc2)
    return mstp, mstn
end

# ---------------------------------------------------------------------------
# Inner crust
const _BSK_IC_1921 = (  # (p0..p5 of Eq. 14), (p'1..p'6 of Eq. 16), (p''0, p''1 of Eq. 15)
    ((8.40, 93.0, 11.90, 1.490, 0.334, 5.05), (134.7, 183.7, 308.7, 0.3814, -5.8e-4, 4.9e-4), (16, 19)),
    ((9.30, 92.8, 12.95, 1.493, 0.354, 7.57), (134.7, 188.2, 275.6, 0.4346, 0.00163, 0.00149), (20, 19)),
    ((10.8, 92.3, 13.80, 1.625, 0.3874, 13.8), (132.6, 187.6, 229.2, 0.5202, 0.00637, 0.00151), (27, 17)))
# BSk22-26: Yp (C6, Table C4), Z_eq beyond proton drip (C5, Table C3), Z_cl
# (C7-C8, Table C5), Y_nf (C11, Table C6), proton drip (Table 12 with the
# erratum for BSk24, BSk25)
const _BSK_YP = ((6.08e-4, 3.42e-3, 133.6, 15.89), (5.91e-4, 2.88e-3, 196.3, 12.14),
                 (5.82e-4, 2.67e-3, 247.2, 10.15), (5.99e-4, 1.66e-3, 137.5, 8.91))
const _BSK_ZEQ = ((14.5, 220.0, 6e4, 0.066), (-68.0, 1770.0, 8e5, 0.075), (-445.0, 7380.0, 4e6, 0.0806),
                  (-40.7, 1237.0, 0.0, 0.0))
const _BSK_ZCL = ((0.057, 18.0, -0.97), (0.069, 15.5, -0.80), (0.089, 7.3, -0.59), (0.060, 28.7, -0.88))
const _BSK_YNF = ((173.2, 204.8, 57.3, 61.4, 1.86, 0.080, 18.0), (195.2, 233.8, 96.8, 86.8, 2.41, 0.116, 29.0),
                  (203.7, 251.1, 132.2, 107.7, 3.37, 0.154, 56.0), (216.4, 323.0, 1.482e4, 1.241e4, 1.99, 0.062, 10.4))
const _BSK_NPD = (0.0592, 0.073, 0.081, 0.0741)
# Z_eq below proton drip: (upper density, Z) pieces
const _BSK_ZSTEPS = (((0.0345, 40.0), (0.0533, 20.0), (0.05435, 21.0), (Inf, 40.0)),
                     ((0.072, 40.0), (0.0725, 41.0), (Inf, 58.0)),
                     ((0.01386, 50.0), (0.0476, 58.0), (0.0765, 92.0), (Inf, 138.0)),
                     ((0.07305, 40.0), (0.0732, 41.0), (0.07327, 42.0), (0.0735, 43.0), (0.07358, 44.0), (Inf, 58.0)))

"""
    bsk_inner_crust(m::BSkEOS, n) -> (; A_cell, A_ion, Z, Ye, Ynf, Ypf)

Inner-crust composition at baryon density n [fm⁻³] (n_drip ≤ n < n_cc):
baryons per Wigner-Seitz cell `A_cell` (A′), nucleons bound in the cluster
`A_ion` (A), cluster charge `Z`, electron fraction `Ye`, and the fractions of
free neutrons and protons per baryon.
"""
function bsk_inner_crust(m::BSkEOS, n)
    k = _bsk_index(m)
    nd, ncc = bsk_neutron_drip(m), bsk_crust_core(m)
    if m.model <= 21
        p, q, (l0, l1) = _BSK_IC_1921[k]
        x = n / nd
        lx = max(log10(x), zero(x))
        xd = n / ncc
        Zcell = 40.0
        Z = Zcell * exp(-xd^l1) * max(1 - xd^l0, zero(xd))
        N = (p[2] + p[3] * lx + (p[4] * lx)^3.5) / (1 + (p[5] * lx)^p[6]) * max(1 - xd^p[1], zero(xd))
        Acell = (q[1] + q[2] * lx + q[3] * lx^2) / (1 + (q[4] * lx)^4) * (1 + q[5] * x) * max(1 - (q[6] * x)^2, zero(x))
        Aion = Z + N
        Ye = Zcell / Acell
        return (; A_cell = Acell, A_ion = Aion, Z, Ye, Ynf = (Acell - Aion - (Zcell - Z)) / Acell,
                Ypf = (Zcell - Z) / Acell)
    end
    j = k - 3
    a = _BSK_YP[j]
    Yp = (a[1] / n^0.75 - a[2]) * (1 + a[3] * n) * (1 + (a[4] * n)^4)
    npd = _BSK_NPD[j]
    if n < npd
        Zeq = last(first(s for s in _BSK_ZSTEPS[j] if n < s[1]))
    else
        z = _BSK_ZEQ[j]
        Zeq = z[1] + z[2] * n - z[3] * max(n - z[4], zero(n))^2
    end
    Acell = Zeq / Yp
    u = clamp((n - nd) / (ncc - nd), zero(n), one(n))
    if n < npd
        Zf = zero(n)
    else
        c = _BSK_ZCL[j]
        Zt = (c[1] / (1 - u))^2 * (sqrt(u) + c[2] * u^4)
        Zf = (Zt^c[3] + Zeq^c[3])^(1 / c[3])
    end
    b = _BSK_YNF[j]
    Ynf = (b[1] * u + b[4] * u^b[5]) / (1 + b[2] * u + b[3] * u^2) + b[6] * u * exp(b[7] * (u - 1))
    Z = Zeq - Zf
    Aion = Acell * (1 - Ynf) - Zf
    return (; A_cell = Acell, A_ion = Aion, Z, Ye = Yp, Ynf, Ypf = Zf / Acell)
end

# ---------------------------------------------------------------------------
# Outer crust: (n_max [fm⁻³], Z, A) layers of Pearson et al. (2018) Tables 3-6
const _BSK_OC_22 = ((4.93e-9, 26, 56), (1.63e-7, 28, 62), (8.01e-7, 28, 64), (8.79e-7, 28, 66), (1.87e-6, 36, 86),
                    (6.83e-6, 34, 84), (1.67e-5, 32, 82), (2.97e-5, 30, 80), (3.72e-5, 28, 76), (4.55e-5, 28, 78),
                    (7.79e-5, 28, 80), (1.12e-4, 42, 124), (1.34e-4, 40, 122), (1.59e-4, 39, 121), (2.16e-4, 38, 122),
                    (2.25e-4, 38, 124), (2.59e-4, 38, 126), (Inf, 38, 128))
const _BSK_OC_24 = ((4.93e-9, 26, 56), (1.63e-7, 28, 62), (8.01e-7, 28, 64), (8.79e-7, 28, 66), (1.87e-6, 36, 86),
                    (6.83e-6, 34, 84), (1.67e-5, 32, 82), (3.47e-5, 30, 80), (6.63e-5, 28, 78), (7.54e-5, 28, 80),
                    (1.22e-4, 42, 124), (1.58e-4, 40, 122), (1.64e-4, 39, 121), (1.95e-4, 38, 120), (2.39e-4, 38, 122),
                    (Inf, 38, 124))
const _BSK_OC_25 = ((4.93e-9, 26, 56), (1.63e-7, 28, 62), (8.01e-7, 28, 64), (8.79e-7, 28, 66), (1.87e-6, 36, 86),
                    (6.83e-6, 34, 84), (1.67e-5, 32, 82), (3.28e-5, 30, 80), (7.46e-5, 28, 78), (7.84e-5, 44, 126),
                    (1.29e-4, 42, 124), (1.68e-4, 40, 122), (1.71e-4, 39, 121), (2.12e-4, 38, 120), (Inf, 38, 122))
const _BSK_OC_26 = ((4.93e-9, 26, 56), (1.63e-7, 28, 62), (8.01e-7, 28, 64), (8.79e-7, 28, 66), (1.87e-6, 36, 86),
                    (6.83e-6, 34, 84), (1.67e-5, 32, 82), (3.56e-5, 30, 80), (5.91e-5, 28, 78), (7.55e-5, 28, 80),
                    (1.21e-4, 42, 124), (1.51e-4, 40, 122), (1.72e-4, 40, 124), (1.79e-4, 38, 120), (2.28e-4, 38, 122),
                    (2.51e-4, 38, 124), (Inf, 38, 126))

"""
    bsk_outer_crust(m::BSkEOS, n) -> (Z, A)

Nucleus of the outer crust at baryon density n [fm⁻³] (Pearson et al. 2018,
Tables 3–6; for BSk19–21 the HFB-24 sequence of Table 4).
"""
function bsk_outer_crust(m::BSkEOS, n)
    tab = m.model == 22 ? _BSK_OC_22 : m.model == 25 ? _BSK_OC_25 : m.model == 26 ? _BSK_OC_26 : _BSK_OC_24
    for (nmax, Z, A) in tab
        n <= nmax && return (Float64(Z), Float64(A))
    end
    return (Float64(tab[end][2]), Float64(tab[end][3]))
end

# ---------------------------------------------------------------------------
"""
    bsk_composition(m::BSkEOS, n) -> (region, composition::NamedTuple)

Region and general composition ([`GENERAL_COMP_KEYS`](@ref)) at baryon
density n [fm⁻³], with nucleon effective masses (in the inner crust, those
of the unbound neutron gas).
"""
function bsk_composition(m::BSkEOS, n)
    nd, ncc = bsk_neutron_drip(m), bsk_crust_core(m)
    if n >= ncc
        Ye, Ymu = bsk_core_fractions(m, n)
        Yp = Ye + Ymu
        mstp, mstn = bsk_effective_masses(m, n, Yp)
        return CORE, general_composition((Ye = Ye, Ymu = Ymu, Yn = 1 - Yp, Yp = Yp, mstp = mstp, mstn = mstn))
    elseif n >= nd
        c = bsk_inner_crust(m, n)
        _, mstn = bsk_effective_masses(m, c.Ynf * n, 0.0)
        return INNER_CRUST, general_composition((Ye = c.Ye, Yn = c.Ynf, Yp = c.Ypf, mstn = mstn,
                                                 A_cell = c.A_cell, A_ion = c.A_ion, Z = c.Z))
    end
    Z, A = bsk_outer_crust(m, n)
    return OUTER_CRUST, general_composition((Ye = Z / A, A_cell = A, A_ion = A, Z = Z))
end

"""
    eos_table(m::BSkEOS; rho_min = 1e6, n_max = 1.6, npts = 1200) -> EOSTable

Sample the analytic EoS on a logarithmic grid in n_b from ρ = `rho_min` to
n_b = `n_max` fm⁻³ (with rows at both sides of the neutron-drip and
crust-core densities): ρ(n), P(ρ(n)), region and composition.
"""
function eos_table(m::BSkEOS; rho_min::Real = 1e6, n_max::Real = 1.6, npts::Integer = 1200)
    nmin = bsk_nb(m, rho_min)
    nd, ncc = bsk_neutron_drip(m), bsk_crust_core(m)
    ns = collect(exp.(range(log(nmin), log(n_max); length = npts)))
    append!(ns, (nd * (1 - 1e-6), nd, ncc * (1 - 1e-6), ncc))
    sort!(ns)
    rho = [bsk_rho(m, n) for n in ns]
    P = [bsk_pressure(m, r) for r in rho]
    rc = [bsk_composition(m, n) for n in ns]
    return EOSTable(rho, P, per_fm3_to_per_cm3.(ns); region = first.(rc), comp = last.(rc),
                    name = "BSk$(m.model)", source = "analytic fits (NSTherm BSkEOS($(m.model)))")
end
