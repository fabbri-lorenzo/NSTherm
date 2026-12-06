# Neutrino emission in the core of non-superfluid npeμ matter.
#
# Two prescriptions are provided where the literature and NSCool differ:
#
#   :yakovlev2001  Yakovlev, Kaminker, Gnedin & Haensel, Phys. Rep. 354, 1
#                  (2001), in the form written in the doctoral thesis in the
#                  project (Eqs. 2.70, 2.75, 2.76): modified Urca with the
#                  proton Fermi momentum and a lepton-velocity factor.
#   :nscool        The expressions used in the public NSCool, as quoted in
#                  "Neutrino emission in cold neutron stars: bremsstrahlung and
#                  modified Urca rates reexamined" (Eqs. 3.12, 3.18, 3.38 and
#                  the Murca_n expression before Eq. 3.35): Friman & Maxwell
#                  (1979) Eqs. 65a,b with electron + muon Fermi momenta.
#
# With `superfluidity = Superfluidity(...)` the rates are multiplied by the
# superfluid reduction factors (superfluidity.jl): Gusakov (2002) for modified
# Urca, Yakovlev et al. (2001) and Gusakov (2002) for bremsstrahlung, Eq. 204 of
# Yakovlev et al. for direct Urca; with `prescription = :nscool` the reduction
# factors are combined as in NSCool (single-species factors, minimum of the
# neutron and proton ones). Effective masses are the Landau ratios m*/m in the
# composition (`mstn`, `mstp`). T₉ = T / 10⁹ K. All modules return zero outside
# the core (except nn bremsstrahlung and Cooper pairing of dripped neutrons).

const _N0_FM3 = 0.16      # fm⁻³

# ---------------------------------------------------------------------------
"""
    ModifiedUrca(branch; prescription = :yakovlev2001, beta = 0.68,
                 gusakov_correction = true, superfluidity = nothing)

Modified Urca emissivity, neutron (`:n`) or proton (`:p`) branch.

`:yakovlev2001` (per lepton ℓ = e, μ):

    Q_n,ℓ = 8.05×10²¹ v_F,ℓ (m*_n/m_n)³ (m*_p/m_p) (k_F,p/k₀) T₉⁸ α_n β
    Q_p,ℓ = Q_n,ℓ (m*_p/m*_n)² (k_F,ℓ + 3k_F,p − k_F,n)² / (8 k_F,ℓ k_F,p) Θ(k_F,ℓ + 3k_F,p − k_F,n)

`:nscool`:

    Q_n = 8.55×10²¹ (m*_n)³ m*_p ((k_F,e + k_F,μ)/1.68) α_n β T₉⁸
    Q_p = 8.55×10²¹ m*_n (m*_p)³ (k_F,e/1.68) (k_F,e + 3k_F,p − k_F,n)² / (8 k_F,e k_F,p) α_n β T₉⁸ Θ(…)

with α_n = 1.76 − 0.63 (k₀/k_F,n)², β = 0.68, k₀ = 1.68 fm⁻¹ [erg cm⁻³ s⁻¹].

With `gusakov_correction` (`:yakovlev2001` only) the proton branch uses the
phase-space factor of Gusakov (2002, Eq. 15) where 3k_F,p − k_F,n > k_F,ℓ, i.e.
multiplies the expression above by 4k_F,ℓ(3k_F,p − k_F,n)/(k_F,ℓ + 3k_F,p − k_F,n)²
(continuous at the boundary; review Table 1).
"""
struct ModifiedUrca{T,S} <: AbstractEmissivity
    branch::Symbol
    prescription::Symbol
    beta::T
    gusakov_correction::Bool
    superfluidity::S
    function ModifiedUrca(branch::Symbol, prescription::Symbol, beta::T,
                          gusakov_correction::Bool = true, sf::S = nothing) where {T,S}
        branch in (:n, :p) || throw(ArgumentError("branch must be :n or :p"))
        prescription in (:yakovlev2001, :nscool) ||
            throw(ArgumentError("prescription must be :yakovlev2001 or :nscool"))
        new{T,S}(branch, prescription, beta, gusakov_correction, sf)
    end
end
ModifiedUrca(branch::Symbol; prescription::Symbol = :yakovlev2001, beta = 0.68,
             gusakov_correction::Bool = true, superfluidity = nothing) =
    ModifiedUrca(branch, prescription, beta, gusakov_correction, superfluidity)
ModifiedUrca(; branch::Symbol, kw...) = ModifiedUrca(branch; kw...)

references(m::ModifiedUrca) = vcat(_murca_refs(m), m.superfluidity === nothing ? String[] :
    ["Gusakov, A&A 389, 702 (2002), Appendix", "Yakovlev, Kaminker, Gnedin & Haensel, Phys. Rep. 354, 1 (2001), Eqs. 211-216"],
    m.prescription === :yakovlev2001 && m.gusakov_correction ? ["Gusakov, A&A 389, 702 (2002), Eqs. 14-15"] : String[])
_murca_refs(m::ModifiedUrca) = m.prescription === :yakovlev2001 ?
    ["Yakovlev, Kaminker, Gnedin & Haensel, Phys. Rep. 354, 1 (2001), Eqs. 140, 142",
     "Friman & Maxwell, ApJ 232, 541 (1979)"] :
    ["Friman & Maxwell, ApJ 232, 541 (1979), Eq. 65b, as implemented in NSCool (Page 2016)",
     "Quoted in 'Neutrino emission in cold neutron stars: bremsstrahlung and modified urca rates reexamined', Eqs. 3.38 and before 3.35"]

function emissivity(m::ModifiedUrca, T, z)
    iscore(z) || return zero(T)
    kn, kp = kF_fm(z, :n), kF_fm(z, :p)
    (kn > 0 && kp > 0) || return zero(T)
    mn, mp = z.comp.mstn, z.comp.mstp
    T9_8 = (T / 1e9)^8
    # Friman-Maxwell α_n (Yakovlev et al. 2001, Eq. 140) is fitted for nuclear
    # densities; it would turn negative below k_F,n ≈ 1.0 fm⁻¹ (n_n ≈ 0.04 fm⁻³),
    # which only uniform matter far below n₀ (CompOSE tables) reaches.
    alpha = max(1.76 - 0.63 * (K0_FM / kn)^2, zero(kn))
    if m.prescription === :yakovlev2001
        Q = zero(T)
        for l in (:e, :mu)
            kl = kF_fm(z, l)
            kl > 0 || continue
            Qn = 8.05e21 * lepton_fermi_velocity(z, l) * mn^3 * mp * (kp / K0_FM) * alpha * m.beta * T9_8
            if m.branch === :n
                Q += Qn
            else
                x = kl + 3kp - kn
                x > 0 || continue
                fac = x^2 / (8 * kl * kp)
                if m.gusakov_correction && 3kp - kn > kl
                    fac *= 4kl * (3kp - kn) / x^2
                end
                Q += Qn * (mp / mn)^2 * fac
            end
        end
        return Q * _murca_sf_factor(m, T, z)
    else
        ke, kmu = kF_fm(z, :e), kF_fm(z, :mu)
        if m.branch === :n
            Q = 8.55e21 * mn^3 * mp * ((ke + kmu) / 1.68) * alpha * m.beta * T9_8
        else
            x = ke + 3kp - kn
            (x > 0 && ke > 0) || return zero(T)
            Q = 8.55e21 * mn * mp^3 * (ke / 1.68) * x^2 / (8 * ke * kp) * alpha * m.beta * T9_8
        end
        return Q * _murca_sf_factor(m, T, z)
    end
end

_murca_sf_factor(m::ModifiedUrca, T, z) =
    murca_superfluid_factor(m.superfluidity, m.branch, T, z, m.prescription === :nscool)

"""
    murca_superfluid_factor(sf, branch, T, z, nscool::Bool)

Superfluid reduction of the modified Urca `branch` (`:n`, `:p`) in cell `z` at
local temperature `T`: Gusakov (2002) combined factors, or with `nscool` the
single-species factors of Yakovlev et al. (2001), minimum of n and p (NSCool).
"""
function murca_superfluid_factor(sf, branch::Symbol, T, z, nscool::Bool)
    sf === nothing && return one(T)
    st = pairing_state(sf, T, z)
    (st.vn > 0 || st.vp > 0) || return one(T)
    nscool || return murca_reduction_gusakov(branch, st.ntype, st.vn, st.vp)
    # NSCool: single-species factors (Yakovlev et al. 2001, Eqs. 211-216), minimum of n and p
    vn, vp = st.vn, st.vp
    if branch === :n
        Rn = vn == 0 ? one(T) : st.ntype === :A ? murca_Rp_pA(vn) :
             (tau = T / st.Tcn; 39.1 * tau * exp(-1.188 / tau) * murca_Rp_nB(vn))
        Rp = vp == 0 ? one(T) : murca_Rn_pA(vp)
    else
        Rn = vn == 0 ? one(T) : st.ntype === :A ? murca_Rn_pA(vn) : murca_Rp_nB(vn)
        Rp = vp == 0 ? one(T) : murca_Rp_pA(vp)
    end
    return min(Rn, Rp)
end

# ---------------------------------------------------------------------------
"""
    NucleonBremsstrahlung(pair; prescription = :yakovlev2001, nflavors = 3, crust = (pair == :nn),
                          superfluidity = nothing)

Neutrino-pair bremsstrahlung in nucleon-nucleon collisions, `pair` ∈
(`:nn`, `:np`, `:pp`) (Friman & Maxwell 1979, Eqs. 65a,b):

    Q_nn = N_ν C_nn (m*_n)⁴ (k_F,n/1.68) α_nn β_nn T₉⁸,   α_nn = 0.59, β_nn = 0.56
    Q_np = N_ν 1.5×10²⁰ (m*_n m*_p)² (k_F,p/1.68) α_np β_np T₉⁸, α_np = 1.06, β_np = 0.66
    Q_pp = N_ν C_pp (m*_p)⁴ (k_F,p/1.68) α_pp β_pp T₉⁸,   α_pp = 0.11, β_pp = 0.7

C_nn = C_pp = 7.4×10¹⁹ (`:nscool`, as quoted in the reexamination paper,
Eqs. 3.12, 3.18) or 7.5×10¹⁹ (`:yakovlev2001`, Eqs. 165–167 of Yakovlev et al.).

With `crust = true` (`:nn` only, the default for `:nn`), the nn rate is also
applied in the crust wherever there are unbound neutrons (`Yn > 0`, `mstn` from the
composition). The NSCool benchmark (no pairing) shows that NSCool includes this
process; it is suppressed by neutron ¹S₀ pairing once superfluidity is on.
`ion_volume = true` multiplies the crust rate by NSCool's 1 − v_ion
([`nscool_ion_volume_fraction`](@ref); 0.66 at 10¹⁴ g cm⁻³, 0.46 at 1.6×10¹⁴).

The `:yakovlev2001` coefficients are those of Yakovlev et al. (2001),
Eqs. 165–167 (with (n/n₀)^{1/3} = k_F/1.68 fm⁻¹ for n₀ = 0.16 fm⁻³).

Superfluid reduction (`:yakovlev2001`): nn by neutron pairing A or B,
R^{pp}_{pA}(v_n) (Yakovlev et al. Eqs. 221, 222, 228), C: Gusakov Eq. 60; pp:
R^{pp}_{pA}(v_p); np: min of R^{np}_{pA}(v_n), R^{np}_{pA}(v_p) for singlet neutrons,
and Eq. 229 / Gusakov Eq. 54 for triplet neutrons with the direct-Urca factors
combined by Eq. 204. `:nscool`: NSCool's transcription of Eqs. 220-221 and the
minimum of the single-species factors.
"""
struct NucleonBremsstrahlung{S} <: AbstractEmissivity
    pair::Symbol
    prescription::Symbol
    nflavors::Int
    crust::Bool
    superfluidity::S
    ion_volume::Bool
    function NucleonBremsstrahlung(pair::Symbol, prescription::Symbol, nflavors::Int, crust::Bool,
                                   sf::S = nothing, ion_volume::Bool = false) where {S}
        pair in (:nn, :np, :pp) || throw(ArgumentError("pair must be :nn, :np or :pp"))
        prescription in (:yakovlev2001, :nscool) ||
            throw(ArgumentError("prescription must be :yakovlev2001 or :nscool"))
        crust && pair != :nn && throw(ArgumentError("crust = true is only meaningful for :nn"))
        ion_volume && !crust && throw(ArgumentError("ion_volume needs crust = true"))
        new{S}(pair, prescription, nflavors, crust, sf, ion_volume)
    end
end
NucleonBremsstrahlung(pair::Symbol; prescription::Symbol = :yakovlev2001, nflavors::Int = 3,
                      crust::Bool = (pair == :nn), superfluidity = nothing, ion_volume::Bool = false) =
    NucleonBremsstrahlung(pair, prescription, nflavors, crust, superfluidity, ion_volume)

"""
    nscool_ion_volume_fraction(rho)

NSCool's ion volume fraction v_ion in the crust (`precool.f`): ions of radius
1.1 A_ion^{1/3} fm at the number density ρ/(1.66×10⁻²⁴ g · A_ion), i.e.
v_ion = min(1, ρ (4π/3)(1.1 fm)³/1.66×10⁻²⁴ g) — the volume of all nucleons,
bound or not. NSCool multiplies the crust nn bremsstrahlung by 1 − v_ion.
"""
nscool_ion_volume_fraction(rho) = min(one(rho), rho * (4 / 3 * 3.14159 * (1.1e-13)^3 / 1.66e-24))
NucleonBremsstrahlung(; pair::Symbol, kw...) = NucleonBremsstrahlung(pair; kw...)

references(::NucleonBremsstrahlung) =
    ["Friman & Maxwell, ApJ 232, 541 (1979), Eqs. 65a,b",
     "Yakovlev, Kaminker, Gnedin & Haensel, Phys. Rep. 354, 1 (2001), Eqs. 165-167"]

function emissivity(m::NucleonBremsstrahlung, T, z)
    (iscore(z) || (m.crust && z.comp.Yn > 0)) || return zero(T)
    mn, mp = z.comp.mstn, z.comp.mstp
    T9_8 = (T / 1e9)^8
    Cid = m.prescription === :nscool ? 7.4e19 : 7.5e19
    if m.pair === :nn
        kn = kF_fm(z, :n)
        Q = m.nflavors * Cid * mn^4 * (kn / 1.68) * 0.59 * 0.56 * T9_8
        (m.ion_volume && !iscore(z)) && (Q *= 1 - nscool_ion_volume_fraction(z.rho))
    elseif m.pair === :np
        kp = kF_fm(z, :p)
        Q = m.nflavors * 1.5e20 * mn^2 * mp^2 * (kp / 1.68) * 1.06 * 0.66 * T9_8
    else
        kp = kF_fm(z, :p)
        Q = m.nflavors * Cid * mp^4 * (kp / 1.68) * 0.11 * 0.7 * T9_8
    end
    return Q * _brems_sf_factor(m, T, z)
end

_brems_sf_factor(m::NucleonBremsstrahlung, T, z) =
    brems_superfluid_factor(m.superfluidity, m.pair, T, z, m.prescription === :nscool)

"""
    brems_superfluid_factor(sf, pair, T, z, nscool::Bool)

Superfluid reduction of nucleon-nucleon bremsstrahlung (`pair` = `:nn`, `:np`,
`:pp`) in cell `z` at local temperature `T` (Yakovlev et al. 2001, Gusakov
2002; with `nscool`, NSCool's transcription and minimum rule). Also used for
axion bremsstrahlung.
"""
function brems_superfluid_factor(sf, pair::Symbol, T, z, ns::Bool)
    sf === nothing && return one(T)
    st = pairing_state(sf, T, z)
    vn, vp = st.vn, st.vp
    if pair === :nn
        vn > 0 || return one(T)
        return (st.ntype === :C && !ns) ? brems_Rnn_nC(vn) : brems_Rpp_pA(vn; nscool = ns)
    elseif pair === :pp
        return vp > 0 ? brems_Rpp_pA(vp; nscool = ns) : one(T)
    end
    (vn > 0 || vp > 0) || return one(T)
    if ns || st.ntype === :A
        Rn = vn > 0 ? brems_Rnp_pA(vn; nscool = ns) : one(T)
        Rp = vp > 0 ? brems_Rnp_pA(vp; nscool = ns) : one(T)
        return min(Rn, Rp)
    end
    RA = durca_reduction(vp, :A)
    return durca_reduction(vn, st.ntype, vp) / RA * brems_Rnp_pA(vp)
end

# ---------------------------------------------------------------------------
"""
    DirectUrca(; width = 0.0, superfluidity = nothing, prescription = :yakovlev2001)

Nucleon direct Urca emissivity with electrons and muons (Lattimer et al. 1991;
Yakovlev et al. 2001, Eqs. 120–121; thesis Eq. 2.70):

    Q_ℓ = 4.001×10²⁷ (m*_n/m_n)(m*_p/m_p)(μ_ℓ/(ħc k₀)) T₉⁶ Θ(k_F,p + k_F,ℓ − k_F,n)

summed over ℓ = e, μ. With `width > 0` (fm⁻¹) the step function is replaced by
a logistic of that width, so that results are differentiable with respect to
the stellar mass across the threshold (off by default).

`prescription = :nscool` reproduces NSCool's `nudurca_h`: coefficient
4.24×10²⁷ (Levenfish & Yakovlev 1994), lepton factor k_F,ℓ/(3π² n₀)^{1/3}
(= (n_ℓ/n₀)^{1/3}) instead of μ_ℓ/(ħc k₀), and the muon branch only where the
electron branch is open.
"""
struct DirectUrca{T,S} <: AbstractEmissivity
    width::T
    superfluidity::S
    prescription::Symbol
    function DirectUrca(width::T, superfluidity::S, prescription::Symbol) where {T,S}
        prescription in (:yakovlev2001, :nscool) ||
            throw(ArgumentError("prescription must be :yakovlev2001 or :nscool"))
        new{T,S}(width, superfluidity, prescription)
    end
end
DirectUrca(; width = 0.0, superfluidity = nothing, prescription::Symbol = :yakovlev2001) =
    DirectUrca(width, superfluidity, prescription)
references(::DirectUrca) =
    ["Lattimer, Pethick, Prakash & Haensel, PRL 66, 2701 (1991)",
     "Yakovlev, Kaminker, Gnedin & Haensel, Phys. Rep. 354, 1 (2001), Eq. 120"]

const _KF_N0 = cbrt(3π^2 * 0.16)          # fm⁻¹, NSCool's (n/0.16 fm⁻³)^{1/3} normalisation

"""Lepton sum of a direct Urca process with baryon Fermi momenta k1, k2 [fm⁻¹]."""
function _durca_lepton_sum(k1, k2, z, width, nscool::Bool)
    if nscool
        ke = kF_fm(z, :e)
        ke > 0 || return zero(k1)
        the = step_function(k2 + ke - k1, width) * step_function(k1 + ke - k2, width) *
              step_function(k1 + k2 - ke, width)
        km = kF_fm(z, :mu)
        thm = km > 0 ? step_function(k2 + km - k1, width) * step_function(k1 + km - k2, width) *
                       step_function(k1 + k2 - km, width) : zero(the)
        return the * (ke + km * thm) / _KF_N0
    end
    S = zero(k1)
    for l in (:e, :mu)
        kl = kF_fm(z, l)
        kl > 0 || continue
        theta = step_function(k2 + kl - k1, width) * step_function(k1 + kl - k2, width) *
                step_function(k1 + k2 - kl, width)
        S += (lepton_chemical_potential_fm(z, l) / K0_FM) * theta
    end
    return S
end

function emissivity(m::DirectUrca, T, z)
    iscore(z) || return zero(T)
    kn, kp = kF_fm(z, :n), kF_fm(z, :p)
    (kn > 0 && kp > 0) || return zero(T)
    ns = m.prescription === :nscool
    pref = (ns ? 4.24e27 : 4.001e27) * z.comp.mstn * z.comp.mstp * (T / 1e9)^6
    Q = pref * _durca_lepton_sum(kn, kp, z, m.width, ns)
    m.superfluidity === nothing && return Q
    st = pairing_state(m.superfluidity, T, z)
    return Q * durca_reduction(st.vn, st.ntype, st.vp)
end

# ---------------------------------------------------------------------------
"""
    CooperPairEmission(superfluidity; prescription = :leinson, nflavors = 3)

Neutrino emission from the breaking and formation of Cooper pairs of neutrons
(singlet in the inner crust and core, triplet in the core) and protons
(Yakovlev et al. 2001, Eq. 236):

    Q = 1.170×10²¹ (m*/m_N)(p_F/m_N c) T₉⁷ N_ν a F(v)   [erg cm⁻³ s⁻¹]

with F_A, F_B, F_C of Eq. 241. The coupling factor `a`:

- `:leinson` (default; review Sect. 3.3): the vector part of the singlet
  emission is suppressed by current conservation (Leinson 2009), leaving the
  axial relativistic term a = g_A² v_F²[(m*/m)² + 11/42] (g_A² = 1.59, Eq. 238)
  for singlet neutrons and protons; triplet a = g_A²/2 = 0.794 (Leinson 2010,
  Eqs. 97-98: 0.19 × the value 4.17 of Yakovlev et al.);
- `:yakovlev2001`: a = 1 (singlet n), 0.0064 + 1.59 v_F²[(m*/m)² + 11/42] (p),
  4.17 (triplet);
- `:nscool`: a = 1.60 v_F²[(m*/m)² + 11/42] (singlet n and p), 2g_A² = 3.18
  (triplet), and for the triplet the gap parameter √(1−τ)(0.7893 + 1.764/τ)
  as in NSCool's subroutine (Eq. 188 has 1.188/τ).

v_F = p_F/(m* c). Neutron pairing in the crust uses the dripped neutrons.
"""
struct CooperPairEmission{S} <: AbstractEmissivity
    superfluidity::S
    prescription::Symbol
    nflavors::Int
    function CooperPairEmission(sf::S, prescription::Symbol, nflavors::Int) where {S<:Superfluidity}
        prescription in (:leinson, :yakovlev2001, :nscool) ||
            throw(ArgumentError("prescription must be :leinson, :yakovlev2001 or :nscool"))
        new{S}(sf, prescription, nflavors)
    end
end
CooperPairEmission(sf::Superfluidity; prescription::Symbol = :leinson, nflavors::Int = 3) =
    CooperPairEmission(sf, prescription, nflavors)
CooperPairEmission(; superfluidity, kw...) = CooperPairEmission(superfluidity; kw...)
references(m::CooperPairEmission) =
    ["Yakovlev, Kaminker, Gnedin & Haensel, Phys. Rep. 354, 1 (2001), Eqs. 236-241",
     "Leinson, PRC 79, 045502 (2009); Leinson, PRC 81, 025501 (2010), Eqs. 97-98"]

const _GA2_PBF = 1.59

function _pbf_one(m::CooperPairEmission, T, kF_fm_, mst, mbare, v, type, species)
    pFmc = Const.hbar * kF_fm_ * 1e13 / (mbare * Const.c)     # p_F/(m c)
    vF = pFmc / mst
    if type === :A
        rel = vF^2 * (mst^2 + 11 / 42)
        a = m.prescription === :nscool ? 1.60rel :
            m.prescription === :yakovlev2001 ? (species === :n ? 1.0 : 0.0064 + _GA2_PBF * rel) :
            _GA2_PBF * rel
    else
        a = m.prescription === :nscool ? 2 * 1.26^2 : m.prescription === :yakovlev2001 ? 4.17 : 1.26^2 / 2
    end
    return 1.170e21 * mst * pFmc * (T / 1e9)^7 * m.nflavors * a * pbf_F(v, type)
end

function emissivity(m::CooperPairEmission, T, z)
    st = pairing_state(m.superfluidity, T, z)
    Q = zero(T)
    if st.vn > 0
        v = st.vn
        if st.ntype !== :A && m.prescription === :nscool && st.ntype === :B
            tau = T / st.Tcn
            v = sqrt(1 - tau) * (0.7893 + 1.764 / tau)
        end
        Q += _pbf_one(m, T, kF_fm(z, :n), z.comp.mstn, Const.mn, v, st.ntype, :n)
    end
    if st.vp > 0
        Q += _pbf_one(m, T, kF_fm(z, :p), z.comp.mstp, Const.mp, st.vp, :A, :p)
    end
    return Q
end

"""
    SpinWaveDecay(superfluidity)

Neutrino emission from the decay of spin waves in the triplet (m_J = 0)
neutron superfluid of the core (Leinson, Eq. 33):

    ε = 6.3×10²⁰ (m*_n/m_n)(p_F/m_n c) T₉⁷ C_A² F(y),  y = √2 v_B(τ),
    F(y) = y⁷ Λ(y) Ω_s⁷(y) / (e^{2yΩ_s(y)} − 1),

with the fits of Ω_s(y) and Λ(y) given in the paper; C_A = 1.26. Off by default
in `standard_physics` (not in NSCool nor in the review's Table 1).
"""
struct SpinWaveDecay{S} <: AbstractEmissivity
    superfluidity::S
end
SpinWaveDecay(; superfluidity) = SpinWaveDecay(superfluidity)
references(::SpinWaveDecay) =
    ["Leinson, neutrino emission from spin waves in neutron spin-triplet superfluid, Eq. 33"]

function emissivity(m::SpinWaveDecay, T, z)
    iscore(z) || return zero(T)
    st = pairing_state(m.superfluidity, T, z)
    (st.vn > 0 && st.ntype === :B) || return zero(T)
    pFmc = Const.hbar * kF_fm(z, :n) * 1e13 / (Const.mn * Const.c)
    return 6.3e20 * z.comp.mstn * pFmc * (T / 1e9)^7 * 1.26^2 * spin_wave_F(sqrt(2) * st.vn)
end

"""
    durca_allowed(z) -> Bool

Whether the electron direct Urca triangle condition k_F,n < k_F,p + k_F,e holds.
"""
durca_allowed(z) = iscore(z) && kF_fm(z, :n) < kF_fm(z, :p) + kF_fm(z, :e)

# ---------------------------------------------------------------------------
# Direct Urca processes with hyperons, B₁ → B₂ + ℓ + ν̄ℓ and inverse

# SU(3) weak couplings (Cabibbo theory) with F = 0.477, D = 0.756 and
# sin θ_C = 0.231 (the values of Prakash et al. 1992; they reproduce Table 4
# of Yakovlev et al. 2001): (initial, final, |f₁|, |g₁|, strangeness-changing)
const _HYPERON_DURCA = (
    lam_p     = (:lam,  :p,    sqrt(1.5), sqrt(1.5) * (0.477 + 0.756 / 3), true),   # Λ → p
    sigm_n    = (:sigm, :n,    1.0,       0.756 - 0.477,                    true),   # Σ⁻ → n
    sigm_lam  = (:sigm, :lam,  0.0,       sqrt(2 / 3) * 0.756,              false),  # Σ⁻ → Λ
    sigm_sig0 = (:sigm, :sig0, sqrt(2.0), sqrt(2.0) * 0.477,                false),  # Σ⁻ → Σ⁰
    sig0_sigp = (:sig0, :sigp, sqrt(2.0), sqrt(2.0) * 0.477,                false),  # Σ⁰ → Σ⁺
    xim_lam   = (:xim,  :lam,  sqrt(1.5), sqrt(1.5) * (0.477 - 0.756 / 3), true),   # Ξ⁻ → Λ
    xim_sig0  = (:xim,  :sig0, sqrt(0.5), sqrt(0.5) * (0.477 + 0.756),     true),   # Ξ⁻ → Σ⁰
    xi0_sigp  = (:xi0,  :sigp, 1.0,       0.477 + 0.756,                    true),   # Ξ⁰ → Σ⁺
    xim_xi0   = (:xim,  :xi0,  1.0,       0.756 - 0.477,                    false))  # Ξ⁻ → Ξ⁰
const _SIN_THETA_C = 0.231

"""
    hyperon_durca_ratio(process) -> r

Ratio r of Yakovlev et al. (2001), Eq. 123, of the squared weak matrix
element of `process` to that of n → p ℓ ν̄: (G/G_F cos θ_C)² (f₁² + 3g₁²)/(1 +
3g_A²), with g_A = F + D = 1.233. Table 4: Λ → p 0.039, Σ⁻ → n 0.012, Σ⁻ → Λ
0.206.
"""
function hyperon_durca_ratio(process::Symbol)
    hasproperty(_HYPERON_DURCA, process) || throw(ArgumentError("unknown hyperon direct Urca process $process; " *
                                                               "available: $(keys(_HYPERON_DURCA))"))
    _, _, f1, g1, dS = getproperty(_HYPERON_DURCA, process)
    gA = 0.477 + 0.756
    G2 = dS ? (_SIN_THETA_C^2 / (1 - _SIN_THETA_C^2)) : 1.0
    return G2 * (f1^2 + 3g1^2) / (1 + 3gA^2)
end

"""
    HyperonDirectUrca(process; width = 0.0, superfluidity = nothing, prescription = :yakovlev2001)

Direct Urca emissivity of a process with hyperons, B₁ → B₂ + ℓ + ν̄ℓ and
B₂ + ℓ → B₁ + νℓ (ℓ = e, μ), from the nucleon rate by the rescaling rule of
Yakovlev et al. (2001), Eqs. 123–124 (Prakash et al. 1992):

    Q = 4.00×10²⁷ (m*₁ m*₂/m_n²)(μ_ℓ/(ħc k₀)) T₉⁶ r Θ,

with m*ᵢ the effective masses (not ratios) and Θ the triangle condition on
the Fermi momenta of B₁, B₂ and ℓ. `process` ∈ `:lam_p` (Λ → p), `:sigm_n`,
`:sigm_lam`, `:sigm_sig0`, `:sig0_sigp`, `:xim_lam`, `:xim_sig0`, `:xi0_sigp`,
`:xim_xi0`; r from [`hyperon_durca_ratio`](@ref) (SU(3) couplings). Hyperons
are taken as normal; with a [`Superfluidity`](@ref), a participating nucleon
reduces the rate by the single-species factor of Eq. 199 (type A for protons,
the local neutron type for neutrons). `width > 0` smooths the threshold as in
[`DirectUrca`](@ref).

`prescription = :nscool` reproduces NSCool's `nudurca_h`: only Λ → p, Σ⁻ → n,
Σ⁻ → Λ, Σ⁻ → Σ⁰ (other processes give 0) with its tabulated r (0.0394,
0.0125, 0.2055, 0.6052), coefficient 4.24×10²⁷, the product of the m*/m
ratios of the two baryons in place of m*₁m*₂/m_n² (smaller by m₁m₂/m_n², e.g.
1.51 for Σ⁻ → Λ), and the lepton factor of `DirectUrca(prescription = :nscool)`.
"""
struct HyperonDirectUrca{T,S} <: AbstractEmissivity
    process::Symbol
    r::Float64
    width::T
    superfluidity::S
    prescription::Symbol
    function HyperonDirectUrca(process::Symbol, width::T, sf::S, prescription::Symbol = :yakovlev2001) where {T,S}
        prescription in (:yakovlev2001, :nscool) ||
            throw(ArgumentError("prescription must be :yakovlev2001 or :nscool"))
        r = hyperon_durca_ratio(process)
        prescription === :nscool && (r = get(_NSCOOL_HYPERON_R, process, 0.0))
        new{T,S}(process, r, width, sf, prescription)
    end
end
HyperonDirectUrca(process::Symbol; width = 0.0, superfluidity = nothing, prescription::Symbol = :yakovlev2001) =
    HyperonDirectUrca(process, width, superfluidity, prescription)
HyperonDirectUrca(; process::Symbol, kw...) = HyperonDirectUrca(process; kw...)
label(m::HyperonDirectUrca) = "HyperonDirectUrca(" * string(m.process) * ")"
references(::HyperonDirectUrca) =
    ["Prakash, Prakash, Lattimer & Pethick, ApJ 390, L77 (1992)",
     "Yakovlev, Kaminker, Gnedin & Haensel, Phys. Rep. 354, 1 (2001), Eqs. 123-124, Table 4"]

const _NSCOOL_HYPERON_R = Dict(:lam_p => 0.0394, :sigm_n => 0.0125, :sigm_lam => 0.2055, :sigm_sig0 => 0.6052)

"""All hyperon direct Urca processes of [`HyperonDirectUrca`](@ref)."""
const HYPERON_DURCA_PROCESSES = keys(_HYPERON_DURCA)

function emissivity(m::HyperonDirectUrca, T, z)
    iscore(z) || return zero(T)
    m.r > 0 || return zero(T)
    b1, b2, _, _, _ = getproperty(_HYPERON_DURCA, m.process)
    k1, k2 = kF_fm(z, b1), kF_fm(z, b2)
    (k1 > 0 && k2 > 0) || return zero(T)
    ns = m.prescription === :nscool
    mm = mstar_ratio(z.comp, b1) * mstar_ratio(z.comp, b2)
    ns || (mm *= species_info(b1).mass_MeV * species_info(b2).mass_MeV / SPECIES.n.mass_MeV^2)
    Q = (ns ? 4.24e27 : 4.00e27) * mm * m.r * (T / 1e9)^6 * _durca_lepton_sum(k1, k2, z, m.width, ns)
    m.superfluidity === nothing && return Q
    st = pairing_state(m.superfluidity, T, z)
    R = one(T)
    (b1 === :p || b2 === :p) && st.vp > 0 && (R = min(R, durca_reduction(st.vp, :A)))
    (b1 === :n || b2 === :n) && st.vn > 0 && (R = min(R, durca_reduction(st.vn, st.ntype)))
    return Q * R
end

register!(:emissivity, "murca", ModifiedUrca)
register!(:emissivity, "nn_bremsstrahlung", NucleonBremsstrahlung)
register!(:emissivity, "durca", DirectUrca)
register!(:emissivity, "hyperon_durca", HyperonDirectUrca)
register!(:emissivity, "cooper_pairs", CooperPairEmission)
register!(:emissivity, "spin_wave_decay", SpinWaveDecay)
