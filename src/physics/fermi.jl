# Fermi-surface quantities of the particle species in a cell.
#
# Number densities come from the composition fractions (per baryon):
#   electrons  Ye, muons Ymu, unbound neutrons Yn, protons Yp.
# Wave numbers k_F = (3π² n)^{1/3} are returned in fm⁻¹ (the unit used by the
# neutrino fitting formulae, with k₀ = 1.68 fm⁻¹ the Fermi wave number of
# symmetric matter at n₀ = 0.16 fm⁻³).

const K0_FM = 1.68                          # fm⁻¹
const MEC_FM = Const.me * Const.c / Const.hbar * Const.fm     # electron mc/ħ in fm⁻¹
const MMUC_FM = Const.mmu * Const.c / Const.hbar * Const.fm   # muon mc/ħ in fm⁻¹

"""
    number_density(z, s)

Number density [cm⁻³] of species `s` in cell `z` (see [`SPECIES`](@ref):
`:e`, `:mu`, `:n`, `:p`, hyperons, Δ isobars, quarks); 0 if the cell's
composition has no such species. In the crust `:n` are the unbound neutrons.
"""
@inline number_density(z, s::Symbol) = fraction(z.comp, s) * z.nb

"""Fermi wave number [fm⁻¹] of species `s` in cell `z` (0 if absent), (6π² n/g)^{1/3} with spin degeneracy g."""
@inline function kF_fm(z, s::Symbol)
    g = species_info(s).g
    return (g == 2 ? cbrt(3π^2 * number_density(z, s)) : cbrt(6π^2 * number_density(z, s) / g)) * Const.fm
end

"""Fermi wave number [cm⁻¹] of species `s` in cell `z`."""
@inline kF_cm(z, s::Symbol) = kF_fm(z, s) / Const.fm

"""
    lepton_chemical_potential_fm(z, s)

Lepton chemical potential μ/(ħc) in fm⁻¹ (including rest mass) for `:e` or `:mu`.
"""
@inline function lepton_chemical_potential_fm(z, s::Symbol)
    k = kF_fm(z, s)
    m = s === :e ? MEC_FM : MMUC_FM
    return sqrt(k^2 + m^2)
end

"""Fermi velocity v_F/c of lepton `s` (`:e` or `:mu`)."""
@inline function lepton_fermi_velocity(z, s::Symbol)
    k = kF_fm(z, s)
    k > 0 || return zero(k)
    return k / lepton_chemical_potential_fm(z, s)
end

"""Step function, or a logistic of width `w` if `w > 0` (for differentiability)."""
@inline step_function(x, w) = w > 0 ? 1 / (1 + exp(-x / w)) : (x > 0 ? one(x) : zero(x))
