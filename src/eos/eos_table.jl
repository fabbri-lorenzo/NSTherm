# Cold, barotropic equation of state used for the background structure.

"""
Region of the star a table row or a grid cell belongs to.
"""
@enum Region CORE = 1 INNER_CRUST = 2 OUTER_CRUST = 3

@doc "[`Region`](@ref) of uniform matter (nucleons, leptons, possibly hyperons) above the crust–core transition." CORE
@doc "[`Region`](@ref) of the inner crust: nuclei, electrons and unbound (dripped) neutrons." INNER_CRUST
@doc "[`Region`](@ref) of the outer crust: nuclei and electrons, below neutron drip." OUTER_CRUST

"""
    EOSTable

Barotropic equation of state P(ρ) with composition, sorted by increasing
pressure. Fields:

- `rho`  : mass-energy density [g cm⁻³] (ε/c²)
- `P`    : pressure [dyn cm⁻²]
- `nb`   : baryon number density [cm⁻³]
- `region` : `CORE`, `INNER_CRUST` or `OUTER_CRUST` for each row
- `comp` : composition of each row, a `NamedTuple` with the same keys for all
  rows (number fractions per baryon `Y*`, Landau effective-mass ratios `mst*`,
  nucleus properties `A_cell`, `A_ion`, `Z`; keys depend on the source)
- `h`    : pseudo-enthalpy h = ∫₀ᴾ dP′/(ρc² + P′), zero at the first row
- `name`, `source` : label and file path (or description) for provenance
"""
struct EOSTable{C<:NamedTuple}
    name::String
    source::String
    rho::Vector{Float64}
    P::Vector{Float64}
    nb::Vector{Float64}
    region::Vector{Region}
    comp::Vector{C}
    h::Vector{Float64}
end

"""
    EOSTable(rho, P, nb; region, comp, name, source)

Build a table from columns in any order of density. Rows are sorted by
pressure; rows that are not strictly increasing in both P and ρ are dropped
(with a warning), and the pseudo-enthalpy is computed.
"""
function EOSTable(rho::AbstractVector, P::AbstractVector, nb::AbstractVector;
                  region::AbstractVector{Region} = fill(CORE, length(rho)),
                  comp::AbstractVector = fill(NamedTuple(), length(rho)),
                  name::AbstractString = "unnamed", source::AbstractString = "")
    n = length(rho)
    (length(P) == n && length(nb) == n && length(region) == n && length(comp) == n) ||
        throw(ArgumentError("all EOS columns must have the same length"))
    perm = sortperm(collect(P))
    rho, P, nb = Float64.(rho[perm]), Float64.(P[perm]), Float64.(nb[perm])
    region, comp = collect(region[perm]), collect(comp[perm])
    keep = trues(n)
    lastP, lastrho = -Inf, -Inf
    for i in 1:n
        if P[i] > lastP && rho[i] > lastrho && P[i] > 0 && rho[i] > 0 && nb[i] > 0
            lastP, lastrho = P[i], rho[i]
        else
            keep[i] = false
        end
    end
    ndrop = count(!, keep)
    ndrop > 0 && @warn "EOS $(name): dropped $ndrop non-monotonic or non-positive rows"
    rho, P, nb, region, comp = rho[keep], P[keep], nb[keep], region[keep], comp[keep]
    h = _pseudo_enthalpy(rho, P)
    return EOSTable(String(name), String(source), rho, P, nb, region, comp, h)
end

# h_j = ∫_{P_1}^{P_j} dP/(ρc²+P) = ∫ P/(ρc²+P) d ln P, with ρ interpolated as
# a power law of P inside each interval and 6-point Gauss-Legendre quadrature.
function _pseudo_enthalpy(rho, P)
    c2 = Const.c^2
    xg, wg = gauss_legendre(6)
    h = zeros(length(P))
    for j in 2:length(P)
        l1, l2 = log(P[j-1]), log(P[j])
        g = log(rho[j] / rho[j-1]) / (l2 - l1)
        s = 0.0
        for k in eachindex(xg)
            lp = 0.5 * (l1 + l2) + 0.5 * (l2 - l1) * xg[k]
            p = exp(lp)
            r = rho[j-1] * exp(g * (lp - l1))
            s += wg[k] * p / (r * c2 + p)
        end
        h[j] = h[j-1] + 0.5 * (l2 - l1) * s
    end
    return h
end

Base.length(eos::EOSTable) = length(eos.P)

function Base.show(io::IO, eos::EOSTable)
    ncore = count(==(CORE), eos.region)
    @printf(io, "EOSTable \"%s\": %d rows (%d core), ρ = %.3g–%.3g g/cm³",
            eos.name, length(eos), ncore, eos.rho[1], eos.rho[end])
end

"""
    crust_core_pressure(eos)

Pressure at the crust-core transition: geometric mean of the highest-pressure
crust row and the lowest-pressure core row. `nothing` if the table has no
core or no crust.
"""
function crust_core_pressure(eos::EOSTable)
    icore = findfirst(==(CORE), eos.region)
    (icore === nothing || icore == 1) && return nothing
    return sqrt(eos.P[icore-1] * eos.P[icore])
end

"""
    composition_at(eos, P) -> (comp, region)

Composition and region at pressure `P`, interpolated linearly in ln P between
table rows. Across the crust-core transition no interpolation is done: the
side is chosen by comparing `P` with [`crust_core_pressure`](@ref).
"""
function composition_at(eos::EOSTable, P::Real)
    lP = log(P)
    n = length(eos)
    j = clamp(searchsortedlast(eos.P, P), 1, n - 1)
    rj, rj1 = eos.region[j], eos.region[j+1]
    if (rj == CORE) != (rj1 == CORE)
        Pcc = crust_core_pressure(eos)
        return P > Pcc ? (eos.comp[j+1], rj1) : (eos.comp[j], rj)
    end
    w = clamp((lP - log(eos.P[j])) / (log(eos.P[j+1]) - log(eos.P[j])), 0.0, 1.0)
    comp = map((x, y) -> x + w * (y - x), eos.comp[j], eos.comp[j+1])
    return comp, (w < 0.5 ? rj : rj1)
end
