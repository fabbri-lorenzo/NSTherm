# Particle species and the general composition of a table row or grid cell.
#
# A composition is a NamedTuple of number fractions per baryon `Y*`, Landau
# effective-mass ratios `mst*` (m*/m of the particle's own vacuum mass) and
# the nucleus properties of the crust (`A_cell` baryons per Wigner-Seitz cell,
# `A_ion` nucleons bound in the nucleus, `Z` its charge). Readers of NSCool
# tables give the 17 keys of NSCool's format; the CompOSE reader and the BSk
# fits give the full key set `GENERAL_COMP_KEYS`. Physics modules read a key
# through `fraction(c, s)` and `mstar_ratio(c, s)`, which return 0 and 1 for
# keys a composition does not have.

"""
    SpeciesInfo

Properties of a particle species: composition keys (`Ykey`, `mstkey`), vacuum
mass [MeV], charge [e], strangeness, spin degeneracy `g`, baryon number and
CompOSE particle index.
"""
struct SpeciesInfo
    sym::Symbol
    Ykey::Symbol
    mstkey::Symbol            # :none for leptons and quarks
    mass_MeV::Float64
    charge::Float64
    strangeness::Int
    g::Int
    baryon::Float64
    compose::Int
end

# PDG masses; CompOSE particle indices (CompOSE manual, Table 3.2)
"""
    SPECIES

`NamedTuple` of the [`SpeciesInfo`](@ref) of every particle species known to
the code, keyed by symbol: leptons `e`, `mu`; nucleons `n`, `p`; hyperons
(see [`HYPERONS`](@ref)); Δ isobars ([`DELTAS`](@ref)); quarks `qu`, `qd`,
`qs`. Its order is the order of [`present_species`](@ref) and of the
fraction keys in [`GENERAL_COMP_KEYS`](@ref).
"""
const SPECIES = (
    e    = SpeciesInfo(:e,    :Ye,   :none,   0.51099895,  -1.0, 0, 2, 0.0, 0),
    mu   = SpeciesInfo(:mu,   :Ymu,  :none,   105.6583755, -1.0, 0, 2, 0.0, 1),
    n    = SpeciesInfo(:n,    :Yn,   :mstn,   939.56542052, 0.0, 0, 2, 1.0, 10),
    p    = SpeciesInfo(:p,    :Yp,   :mstp,   938.27208816, 1.0, 0, 2, 1.0, 11),
    lam  = SpeciesInfo(:lam,  :Ylam, :mstlam, 1115.683,     0.0, -1, 2, 1.0, 100),
    sigm = SpeciesInfo(:sigm, :Ysm,  :mstsm,  1197.449,    -1.0, -1, 2, 1.0, 110),
    sig0 = SpeciesInfo(:sig0, :Ys0,  :msts0,  1192.642,     0.0, -1, 2, 1.0, 111),
    sigp = SpeciesInfo(:sigp, :Ysp,  :mstsp,  1189.37,      1.0, -1, 2, 1.0, 112),
    xim  = SpeciesInfo(:xim,  :Yxim, :mstxim, 1321.71,     -1.0, -2, 2, 1.0, 120),
    xi0  = SpeciesInfo(:xi0,  :Yxi0, :mstxi0, 1314.86,      0.0, -2, 2, 1.0, 121),
    dm   = SpeciesInfo(:dm,   :Ydm,  :mstdm,  1232.0,      -1.0, 0, 4, 1.0, 20),
    d0   = SpeciesInfo(:d0,   :Yd0,  :mstd0,  1232.0,       0.0, 0, 4, 1.0, 21),
    dp   = SpeciesInfo(:dp,   :Ydp,  :mstdp,  1232.0,       1.0, 0, 4, 1.0, 22),
    dpp  = SpeciesInfo(:dpp,  :Ydpp, :mstdpp, 1232.0,       2.0, 0, 4, 1.0, 23),
    qu   = SpeciesInfo(:qu,   :Yqu,  :none,   2.16,      2 / 3, 0, 6, 1 / 3, 500),
    qd   = SpeciesInfo(:qd,   :Yqd,  :none,   4.67,     -1 / 3, 0, 6, 1 / 3, 501),
    qs   = SpeciesInfo(:qs,   :Yqs,  :none,   93.4,     -1 / 3, -1, 6, 1 / 3, 502))

"""Hyperons of the baryon octet (Λ, Σ, Ξ)."""
const HYPERONS = (:lam, :sigm, :sig0, :sigp, :xim, :xi0)
"""Δ(1232) isobars."""
const DELTAS = (:dm, :d0, :dp, :dpp)
"""All baryon species (nucleons, hyperons, Δ)."""
const BARYONS = (:n, :p, HYPERONS..., DELTAS...)
const QUARKS = (:qu, :qd, :qs)

"""
Keys of the general composition: fractions of all species, Landau
effective-mass ratios of all baryons, and the crust nucleus (`A_cell`,
`A_ion`, `Z`).
"""
const GENERAL_COMP_KEYS = (map(s -> getfield(SPECIES, s).Ykey, keys(SPECIES))...,
                           map(s -> getfield(SPECIES, s).mstkey, BARYONS)...,
                           :A_cell, :A_ion, :Z)

"""
    species_info(s) -> SpeciesInfo

Properties of species `s` (`:e`, `:mu`, `:n`, `:p`, `:lam`, `:sigm`, `:sig0`,
`:sigp`, `:xim`, `:xi0`, `:dm`, `:d0`, `:dp`, `:dpp`, `:qu`, `:qd`, `:qs`).
"""
@inline function species_info(s::Symbol)
    hasproperty(SPECIES, s) || throw(ArgumentError("unknown species $s"))
    return getproperty(SPECIES, s)
end

"""Number fraction per baryon of species `s` in composition `c` (0 if `c` has no such key)."""
@inline fraction(c::NamedTuple, s::Symbol) = get(c, species_info(s).Ykey, 0.0)

"""Landau effective-mass ratio m*/m of baryon `s` in composition `c` (1 if `c` has no such key)."""
@inline function mstar_ratio(c::NamedTuple, s::Symbol)
    k = species_info(s).mstkey
    k === :none && return 1.0
    return get(c, k, 1.0)
end

"""
    general_composition(c::NamedTuple) -> NamedTuple

The composition `c` with the full key set [`GENERAL_COMP_KEYS`](@ref):
missing fractions are 0, missing effective-mass ratios 1, missing nucleus
properties 0.
"""
function general_composition(c::NamedTuple)
    vals = map(GENERAL_COMP_KEYS) do k
        haskey(c, k) && return Float64(getfield(c, k))
        startswith(String(k), "mst") ? 1.0 : 0.0
    end
    return NamedTuple{GENERAL_COMP_KEYS}(vals)
end

"""
    present_species(comps) -> Tuple
    present_species(eos::EOSTable) -> Tuple

Species (keys of [`SPECIES`](@ref), in that order) with a non-zero fraction in
at least one of the compositions `comps` (a vector of composition
`NamedTuple`s) or one row of `eos`.
"""
function present_species(comps::AbstractVector{<:NamedTuple})
    return Tuple(s for s in keys(SPECIES) if any(c -> fraction(c, s) > 0, comps))
end
present_species(eos::EOSTable) = present_species(eos.comp)
