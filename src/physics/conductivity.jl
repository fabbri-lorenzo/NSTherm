# Thermal conductivity of the core (crust: crust_conductivity.jl).

"""
    CoreLeptonConductivity(; full = true, superfluidity = nothing, nscool = false)

Electron + muon thermal conductivity in the core (Shternin & Yakovlev 2007).

`full = true`: the weak-screening collision frequencies of electrons and muons
with e, μ, p via transverse (Landau-damped) and longitudinal plasmons and the
mixed terms, Eqs. 4-7, 16-17, 33-37, with the muon-electron coupling of Eq. 5.
With a [`Superfluidity`](@ref) model and superconducting protons (gap
parameter y = v_A(T/Tcp)), the frequencies are multiplied by the factors of
their Eqs. 57-61, 84-92: R⊥_tot(y, r) for the transverse part (Eq. 88),
R∥⊥_ℓ(y, r) for the mixed part (Eq. 61) and R∥_p(y) for longitudinal collisions
with protons (Eq. 92, with the correction noted in Table 2 of the review);
r = (p²_Fe + p²_Fμ)/p²_Fp.

`nscool = true` (with `full = true`) reproduces NSCool's `con_core_lep`, which
differs from Eqs. 5, 34-36 in three places: the muon conductivity uses
m*_μ = p_Fμ/c instead of μ/c² (κ_μ larger by k_Fe/k_Fμ ≈ 1.1-1.25); the
longitudinal electron–proton and muon–proton frequencies have
(1.68 fm⁻¹/k_Fe)² where Eq. 35 gives (1.68 fm⁻¹/k_Fe)³; ν'_μμ scales as
(k_Fμ/k_Fe)³ instead of k_Fμ/k_Fe. Altogether NSCool's κ is 5-15 % higher in
normal matter. The other frequencies agree with NSCool's within 0.1 %.

`full = false`: the strongly degenerate, normal-matter limit (review Eq. 17)

    κ_ℓ ≈ 20.8 k_B c (p_F,ℓ/ħ)²,   ℓ = e, μ   [erg s⁻¹ cm⁻¹ K⁻¹],

independent of temperature. Zero outside the core.
"""
struct CoreLeptonConductivity{S} <: AbstractConductivity
    full::Bool
    superfluidity::S
    nscool::Bool
end
CoreLeptonConductivity(full::Bool, superfluidity) = CoreLeptonConductivity(full, superfluidity, false)
CoreLeptonConductivity(; full::Bool = true, superfluidity = nothing, nscool::Bool = false) =
    CoreLeptonConductivity(full, superfluidity, nscool)
references(::CoreLeptonConductivity) =
    ["Shternin & Yakovlev, PRD 75, 103004 (2007), Eqs. 4-7, 16-17, 33-37, 57-61, 84-92",
     "Potekhin, Pons & Page, Space Sci. Rev. 191, 239 (2015), Eq. 17 and Table 2"]

const XI_SY07 = 18.52      # Eq. 37

function conductivity(m::CoreLeptonConductivity, T, z)
    iscore(z) || return zero(T)
    ke, kmu, kp = kF_cm(z, :e), kF_cm(z, :mu), kF_cm(z, :p)
    m.full || return 20.8 * Const.kB * Const.c * (ke^2 + kmu^2) + zero(T)
    ħ, c, α, kB = Const.hbar, Const.c, ALPHA_F, Const.kB
    mstl = sqrt(Const.me^2 + (ħ * ke / c)^2)                 # m*_e = m*_μ = μ_e/c²
    mstp = z.comp.mstp * Const.mp
    ks = (ke, kmu, kp)
    ms = (mstl, mstl, mstp)
    ql2 = 4α / π * c / ħ * sum(ms[i] * ks[i] for i in 1:3)  # Eq. 16
    qt2 = 4α / π * sum(k^2 for k in ks)                     # Eq. 17
    ql, qt = sqrt(ql2), sqrt(qt2)
    y = zero(T)
    if m.superfluidity !== nothing && kp > 0
        Tcp = critical_temperature(m.superfluidity.p1S0, kp * 1e-13)
        Tcp > 0 && (y = gap_v(T / Tcp, :A))
    end
    r = (ke^2 + kmu^2) / kp^2
    Rperp = y > 0 ? sy07_Rperp_tot(y, r) : one(T)
    Rmix = y > 0 ? sy07_Rmix(y, r) : one(T)
    Rparp = y > 0 ? sy07_Rpar_p(y) : one(T)
    kT = kB * T
    # collision frequencies of carrier c (index 1: e, 2: μ) with particle i
    nuperp(c_, i) = 24 * ZETA3 / π^3 * α^2 * kT * ks[i]^2 * ks[c_] / (c * mstl * qt2)           # Eq. 34
    nupar(c_, i) = 4π^2 / 5 * α^2 * kT^2 * c^2 * mstl * ms[i]^2 / (ħ^5 * ks[c_] * ql^3)       # Eq. 35
    nuprime(c_, i) = 12 * XI_SY07 / π^3 * α^2 * kT^(5 / 3) * c * mstl * ks[i]^2 /
                     (ħ * cbrt(ħ * c * qt)^2 * ħ * ks[c_] * ql2)                              # Eq. 36
    # NSCool's con_core_lep: ν_ep∥, ν_μp∥ smaller by k_Fe/1.68 fm⁻¹, ν'_μμ by
    # (k_Fμ/k_Fe)², and m*_μ = ħk_Fμ/c in the muon conductivity
    fep = m.nscool ? ke * 1e-13 / K0_FM : one(ke)
    fmm = m.nscool && kmu > 0 ? (kmu / ke)^2 : one(ke)
    function nutot(c_)
        perp = sum(nuperp(c_, i) for i in 1:3) * Rperp
        par = nupar(c_, 1) + nupar(c_, 2) + nupar(c_, 3) * Rparp * fep
        return perp + par + nuprime(c_, c_) * Rmix * (c_ == 2 ? fmm : one(fmm))   # ν_cc includes ν'_cc (Eq. 7)
    end
    nl(k) = k^3 / (3π^2)
    pref = π^2 * kB^2 * T / (3 * mstl)
    if kmu > 0
        ne_, nm_ = nutot(1), nutot(2)
        pem, pme = nuprime(1, 2) * Rmix, nuprime(2, 1) * Rmix
        det = ne_ * nm_ - pem * pme
        taue = (nm_ - pem) / det                             # Eq. 5
        taum = (ne_ - pme) / det
        prefmu = m.nscool ? π^2 * kB^2 * T / (3 * ħ * kmu / c) : pref
        return pref * nl(ke) * taue + prefmu * nl(kmu) * taum
    end
    return pref * nl(ke) / nutot(1)                          # Eq. 10
end

register!(:conductivity, "core_leptons", CoreLeptonConductivity)

# ---------------------------------------------------------------------------
# Neutron conductivity in the core: Baiko, Haensel & Yakovlev, A&A 374, 151
# (2001). Fits of the transport cross sections S_α (in mb; k_F in fm⁻¹), valid
# for 1.1 ≤ k_Fn ≤ 2.6 fm⁻¹, 0.3 ≤ k_Fp ≤ 1.2 fm⁻¹, k_Fp/k_Fn ≤ 0.7.

# in vacuum, Eq. 29
nn_cross_section_n1(kn) = 14.57 / kn^1.5 * (1 - 0.0788kn + 0.0883kn^2) / (1 - 0.1114kn)
nn_cross_section_n2(kn) = 7.880 / kn^2 * (1 - 0.2241kn + 0.2006kn^2) / (1 - 0.1742kn)
np_cross_section_p1(kn, kp) = 0.8007kp / kn^2 *
    (1 + 31.28kp - 0.0004285kp^2 + 26.85kn + 0.08012kn^2) /
    (1 - 0.5898kn + 0.2368kn^2 + 0.5838kp^2 + 0.884kn * kp)
np_cross_section_p2(kn, kp) = 0.3830kp^4 / kn^5.5 * (1 + 102.0kp + 53.91kn) /
    (1 - 0.7087kn + 0.2537kn^2 + 9.404kp^2 - 1.589kn * kp)

# in-medium correction factors, Eq. 30 (mst = m*/m_N of the collision partner)
function in_medium_factor(α::Symbol, kn, kp, mst)
    if α === :n1
        u = kn - 1.665
        p = 0.4583 + 0.892u^2 - 0.5497u^3 - 0.06205kp + 0.04022kp^2 + 0.2122u * kp
    elseif α === :n2
        u = kn - 1.556
        p = 0.4891 + 1.111u^2 - 0.2283u^3 + 0.01589kp - 0.02099kp^2 + 0.2773u * kp
    elseif α === :p1
        u = kn - 2.126
        p = 0.04377 + 1.100u^2 + 0.1180u^3 + 0.1626kp + 0.3871u * kp - 0.2990u^4
    elseif α === :p2
        u = kn - 2.116
        p = 0.0001313 + 1.248u^2 + 0.2403u^3 + 0.3257kp + 0.5536u * kp - 0.3237u^4 +
            0.09786u^2 * kp
    else
        throw(ArgumentError("unknown cross section $α"))
    end
    return p / mst^2
end

"""
    CoreNeutronConductivity(; in_medium = true, correction = 1.2)

Thermal conductivity of neutrons in the core of non-superfluid npeμ matter
(Baiko, Haensel & Yakovlev 2001, Eqs. 7, 21, 28–30, 52):

    κ_n = C π² k_B² T n_n / (3 m*_n (ν_nn + ν_np)),
    ν_12 = 64 m*_1 m*_2² k_B² T² S_12 / (5 m_N² ħ³),
    S_nn = S⁽⁰⁾_n2 K_n2,   S_np = S⁽⁰⁾_p1 K_p1 + S⁽⁰⁾_p2 K_p2,

with the in-vacuum cross sections S⁽⁰⁾ (Bonn potential) and the in-medium
factors K (Dirac–Brueckner; set `in_medium = false` for bare nucleons).
C = 1.2 converts the variational result to the exact solution of the kinetic
equation (their Sect. 2.7). Effective masses from `mstn`, `mstp`; zero outside
the core. The K fits assume m*_n = m*_p = 0.8 m_N inside the collision energy
(see the paper). The review of Potekhin, Pons & Page (2015, Sect. 2.7.3)
suggests multiplying by ≈ 0.6 to reproduce Brueckner–Hartree–Fock results;
use `correction = 0.72` for that.

With a [`Superfluidity`](@ref) model the collision frequencies and the heat
flux are reduced by the factors of Baiko et al. Eqs. 45-51 (Eq. 50):

    κ_n = C π² k_B² T n_n R_C²(y_n) / (3 m*_n (ν_nn + ν_np)),
    S_nn = S_n2 K_n2 R_n2 + 3 S_n1 K_n1 (R_n1 − R_n2),
    S_np = S_p2 K_p2 R_p2 + ½ S_p1 K_p1 (3R_p1 − R_p2),

with y_n = v_A or v_B (minimum gap, their Eq. 39) and y_p = v_A. For triplet
pairing of type C (gap with nodes) y_n = 0.
"""
Base.@kwdef struct CoreNeutronConductivity{T,S} <: AbstractConductivity
    in_medium::Bool = true
    correction::T = 1.2
    superfluidity::S = nothing
end
references(::CoreNeutronConductivity) =
    ["Baiko, Haensel & Yakovlev, A&A 374, 151 (2001), Eqs. 7, 21, 28-30, 45-52"]

const _MB = 1e-27       # millibarn in cm²

"""
    neutron_collision_frequencies(T, z; in_medium = true) -> (ν_nn, ν_np)

Effective nn and np collision frequencies [s⁻¹] of Baiko, Haensel & Yakovlev
(2001), Eq. 21, for non-superfluid nucleons.
"""
function neutron_collision_frequencies(T, z; in_medium::Bool = true, R = (1.0, 1.0, 1.0, 1.0))
    kn, kp = kF_fm(z, :n), kF_fm(z, :p)
    mn, mp = z.comp.mstn, z.comp.mstp
    Rn1, Rn2, Rp1, Rp2 = R
    Snn1, Snn2 = nn_cross_section_n1(kn), nn_cross_section_n2(kn)
    Snp1, Snp2 = np_cross_section_p1(kn, kp), np_cross_section_p2(kn, kp)
    if in_medium
        Snn1 *= in_medium_factor(:n1, kn, kp, mn)
        Snn2 *= in_medium_factor(:n2, kn, kp, mn)
        Snp1 *= in_medium_factor(:p1, kn, kp, mp)
        Snp2 *= in_medium_factor(:p2, kn, kp, mp)
    end
    Snn = Snn2 * Rn2 + 3Snn1 * (Rn1 - Rn2)                  # Eq. 50
    Snp = Snp2 * Rp2 + Snp1 * (3Rp1 - Rp2) / 2
    pref = 64 * Const.kB^2 * T^2 * Const.mn / (5 * Const.hbar^3) * _MB   # × m*₁m*₂²/m_N² = mstₙ mst₂² m_N
    return pref * mn^3 * Snn, pref * mn * mp^2 * Snp
end

function conductivity(m::CoreNeutronConductivity, T, z)
    iscore(z) || return zero(T)
    nn = number_density(z, :n)
    (nn > 0 && number_density(z, :p) > 0) || return zero(T)
    RC = one(T)
    R = (one(T), one(T), one(T), one(T))
    if m.superfluidity !== nothing
        st = pairing_state(m.superfluidity, T, z)
        # (gap parameters capped at 50: beyond, numerator and denominator of κ_n
        # underflow together; the fits are validated up to y = 30)
        yn = st.ntype === :C ? zero(st.vn) : min(st.vn, 50.0)
        yp = min(st.vp, 50.0)
        if yn > 0 || yp > 0
            Rn1, Rn2 = baiko_Rn(yn)
            Rp1, Rp2 = baiko_Rp(yn, yp)
            R = (Rn1, Rn2, Rp1, Rp2)
            RC = baiko_RC(yn)
        end
    end
    νnn, νnp = neutron_collision_frequencies(T, z; in_medium = m.in_medium, R = R)
    return m.correction * π^2 * Const.kB^2 * T * nn * RC^2 / (3 * z.comp.mstn * Const.mn * (νnn + νnp))
end

register!(:conductivity, "core_neutrons", CoreNeutronConductivity)
