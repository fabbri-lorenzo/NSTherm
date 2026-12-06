# Lagrangian finite-volume grid in enclosed baryon number a.
#
# Faces are placed by equidistributing a monitor variable that combines the
# baryon number and ln P, with extra resolution at the crust-core boundary and
# near the outer boundary ρ_b. One face is snapped exactly onto the crust-core
# transition so that no cell straddles it.

"""
    ZoneProps

Temperature-independent properties of one grid cell, passed to every
microphysics module together with the local temperature: `rho` [g cm⁻³],
`P` [dyn cm⁻²], `nb` [cm⁻³], `r` [cm], `ephi` (e^Φ), `region`, `comp`
(composition `NamedTuple`, keys as in the EOS table).
"""
struct ZoneProps{C<:NamedTuple}
    rho::Float64
    P::Float64
    nb::Float64
    r::Float64
    ephi::Float64
    region::Region
    comp::C
end

"""
    iscore(z::ZoneProps) -> Bool

Whether cell `z` is in the core (`z.region == CORE`).
"""
iscore(z::ZoneProps) = z.region == CORE

"""
    iscrust(z::ZoneProps) -> Bool

Whether cell `z` is in the crust (inner or outer); `!iscore(z)`.
"""
iscrust(z::ZoneProps) = z.region != CORE

"""
    Grid

Finite-volume grid from the centre to the envelope bottom ρ_b, with `N` cells
and `N+1` faces (face 1 at the centre). Main fields:

- `a_face`, `r_face`, `V_face`, `ephi_face`, `nb_face` (N+1)
- `a_cell`, `dV` (proper cell volumes [cm³]), `ephi`, `e2phi`, `zones` (N)
- `gface`, `wL`, `wR` (N−1 interior faces): geometric flux factor
  (4πr²)² n_b e^Φ / (a_{i+1} − a_i) and weights for the harmonic mean of K
- `gsurf`, `ephi_b`: geometric flux factor (4πr²)² n_b e^Φ / (a_b − a_N) of
  the outer half cell, and e^Φ at the outer face ρ_b
- `R`, `M`, `gs` (surface gravity), `ephi_R` (e^{Φ(R)}), `rho_b`
"""
struct Grid{C<:NamedTuple}
    structure::Structure{C}
    rho_b::Float64
    a_face::Vector{Float64}
    r_face::Vector{Float64}
    V_face::Vector{Float64}
    ephi_face::Vector{Float64}
    nb_face::Vector{Float64}
    a_cell::Vector{Float64}
    dV::Vector{Float64}
    ephi::Vector{Float64}
    e2phi::Vector{Float64}
    zones::Vector{ZoneProps{C}}
    gface::Vector{Float64}
    wL::Vector{Float64}
    wR::Vector{Float64}
    gsurf::Float64
    ephi_b::Float64
    R::Float64
    M::Float64
    gs::Float64
    ephi_R::Float64
end

"""
    ncells(grid) -> Int
    ncells(model::ThermalModel) -> Int

Number of cells of the grid (of the model's grid).
"""
ncells(g::Grid) = length(g.dV)

"""
    make_grid(s::Structure; ncell = 150, rho_b = 1e10,
              refine_cc = 2.0, refine_b = 4.0) -> Grid

Build the thermal grid from the centre to the envelope bottom at density
`rho_b` [g cm⁻³]. `refine_cc` and `refine_b` are the peak relative increases
of resolution at the crust-core boundary and at ρ_b (0 disables them).
"""
function make_grid(s::Structure{C}; ncell::Integer = 150, rho_b::Real = 1e10,
                   refine_cc::Real = 2.0, refine_b::Real = 4.0) where {C}
    ncell >= 3 || throw(ArgumentError("ncell must be at least 3"))
    n = length(s.r)
    lnP = log.(s.P)
    lnrho = log.(s.rho)
    rho_b < s.rho[1] || throw(ArgumentError("rho_b is above the central density"))
    rho_b > s.rho[end] || throw(ArgumentError("rho_b is below the surface density of the table"))

    # ln P at ρ_b and at the crust-core transition
    lnP_of_mlnrho = SteffenInterpolant(-lnrho, lnP)
    lnP_b = lnP_of_mlnrho(-log(rho_b))
    Pcc = crust_core_pressure(s.eos)
    lnP_cc = Pcc === nothing ? nothing : log(Pcc)

    # Monitor variable along the structure points
    Λ = lnP[1] - lnP_b
    weight(l) = 1 + (lnP_cc === nothing ? 0.0 : refine_cc * exp(-(l - lnP_cc)^2 / (2 * 0.3^2))) +
                refine_b * exp(-(l - lnP_b)^2 / (2 * 0.6^2))
    S = zeros(n)
    for j in 2:n
        ds = sqrt(((s.a[j] - s.a[j-1]) / s.A)^2 + ((lnP[j] - lnP[j-1]) / Λ)^2)
        S[j] = S[j-1] + ds * 0.5 * (weight(lnP[j]) + weight(lnP[j-1]))
    end
    S_of_mlnP = SteffenInterpolant(-lnP, S)
    S_b = S_of_mlnP(-lnP_b)

    # Faces: uniform in S, one face snapped onto the crust-core transition
    Sf = collect(range(0.0, S_b; length = ncell + 1))
    if lnP_cc !== nothing && lnP_cc > lnP_b
        S_cc = S_of_mlnP(-lnP_cc)
        k = argmin(abs.(Sf[2:end-1] .- S_cc)) + 1
        Sf[k] = S_cc
        issorted(Sf) && allunique(Sf) || error("grid construction failed near the crust-core boundary")
    end
    Sc = 0.5 .* (Sf[1:end-1] .+ Sf[2:end])

    itp(y) = SteffenInterpolant(S, y)
    r_i, a_i, V_i, phi_i = itp(s.r), itp(s.a), itp(s.V), itp(s.phi)
    lnP_i, lnrho_i, lnnb_i = itp(lnP), itp(lnrho), itp(log.(s.nb))

    a_face = a_i.(Sf);  a_face[1] = 0.0
    r_face = r_i.(Sf);  r_face[1] = 0.0
    V_face = V_i.(Sf);  V_face[1] = 0.0
    ephi_face = exp.(phi_i.(Sf))
    nb_face = exp.(lnnb_i.(Sf))
    a_cell = a_i.(Sc)
    dV = diff(V_face)
    all(dV .> 0) && all(diff(a_face) .> 0) || error("non-monotonic grid: increase the structure resolution")

    zones = Vector{ZoneProps{C}}(undef, ncell)
    for i in 1:ncell
        Si = Sc[i]
        lP = lnP_i(Si)
        j = clamp(searchsortedlast(S, Si), 1, n - 1)
        incore = lnP_cc === nothing ? s.region[j] == CORE : lP > lnP_cc
        cj, cj1 = s.comp[j], s.comp[j+1]
        rj, rj1 = s.region[j], s.region[j+1]
        if (rj == CORE) != (rj1 == CORE)          # bracket straddles the boundary
            comp = (rj == CORE) == incore ? cj : cj1
            reg = (rj == CORE) == incore ? rj : rj1
        else
            w = (Si - S[j]) / (S[j+1] - S[j])
            comp = map((x, y) -> x + w * (y - x), cj, cj1)
            reg = w < 0.5 ? rj : rj1
        end
        zones[i] = ZoneProps{C}(exp(lnrho_i(Si)), exp(lP), exp(lnnb_i(Si)), r_i(Si),
                                exp(phi_i(Si)), reg, comp)
    end
    ephi = [z.ephi for z in zones]

    gface = zeros(ncell - 1); wL = zeros(ncell - 1); wR = zeros(ncell - 1)
    for i in 1:ncell-1
        f = i + 1
        gface[i] = (4π * r_face[f]^2)^2 * nb_face[f] * ephi_face[f] / (a_cell[i+1] - a_cell[i])
        wL[i] = a_face[f] - a_cell[i]
        wR[i] = a_cell[i+1] - a_face[f]
    end

    gsurf = (4π * r_face[end]^2)^2 * nb_face[end] * ephi_face[end] / (a_face[end] - a_cell[end])

    M, R = s.M, s.R
    x = 1 - 2Const.G * M / (R * Const.c^2)
    gs = Const.G * M / (R^2 * sqrt(x))
    return Grid{C}(s, Float64(rho_b), a_face, r_face, V_face, ephi_face, nb_face,
                   a_cell, dV, ephi, ephi .^ 2, zones, gface, wL, wR,
                   gsurf, ephi_face[end], R, M, gs, sqrt(x))
end

function Base.show(io::IO, g::Grid)
    ncore = count(iscore, g.zones)
    @printf(io, "Grid: %d cells (%d core, %d crust), ρ_b = %.3g g/cm³, M = %.4f Msun, R = %.3f km",
            ncells(g), ncore, ncells(g) - ncore, g.rho_b, g.M / Const.Msun, g.R / 1e5)
end
