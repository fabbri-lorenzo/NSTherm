# Hydrostatic structure: TOV equations in pseudo-enthalpy form.
#
# With h = ∫ dP/(ρc² + P) (L. Lindblom, ApJ 398, 569 (1992)), the TOV
# equations become
#   dr/dh = − r (r − 2Gm/c²) / (Gm/c² + 4πG r³ P/c⁴)
#   dm/dh = 4π r² ρ dr/dh
#   dV/dh = 4π r² e^Λ dr/dh,   e^Λ = (1 − 2Gm/(rc²))^(−1/2)   (proper volume)
#   da/dh = n_b dV/dh                                           (baryon number)
# integrated from the centre (h = h_c) to the surface (h = 0, the lowest
# pressure in the table). The metric function is Φ(h) = Φ(R) − h with
# e^{2Φ(R)} = 1 − 2GM/(Rc²). The surface is reached at a fixed value of the
# independent variable, so no root-finding is needed.

# Scales used inside the integrator (state variables of order unity).
const _RS = 1e5          # cm (km)
const _MS = Const.Msun   # g
const _AS = 1e57         # baryons
const _VS = 1e15         # cm^3 (km^3)

# ln P(h) and h(ln P) use the exact derivative dP/dh = ρc² + P at the table
# rows (cubic Hermite, 4th order); ρ(h) and n_b(h) use monotone Steffen
# interpolation of the tabulated values.
struct _EOSInterp
    lnP::CubicHermiteInterpolant{Float64}    # ln P (h)
    lnrho::CubicHermiteInterpolant{Float64}  # ln ρ (h)
    lnnb::CubicHermiteInterpolant{Float64}   # ln n_b (h)
    h_of_lnP::CubicHermiteInterpolant{Float64}
end

function _EOSInterp(eos::EOSTable)
    lP = log.(eos.P)
    dlnP_dh = (eos.rho .* Const.c^2 .+ eos.P) ./ eos.P
    return _EOSInterp(HermiteInterpolant(eos.h, lP, dlnP_dh),
                      SteffenInterpolant(eos.h, log.(eos.rho)),
                      SteffenInterpolant(eos.h, log.(eos.nb)),
                      HermiteInterpolant(lP, eos.h, 1 ./ dlnP_dh))
end

function _tov_rhs!(dy, y, ip::_EOSInterp, h)
    r = y[1] * _RS
    m = y[2] * _MS
    P = exp(ip.lnP(h))
    rho = exp(ip.lnrho(h))
    nb = exp(ip.lnnb(h))
    Gc2 = Const.G / Const.c^2
    drdh = -r * (r - 2Gc2 * m) / (Gc2 * m + 4π * Gc2 * r^3 * P / Const.c^2)
    elam = 1 / sqrt(1 - 2Gc2 * m / r)
    dVdh = 4π * r^2 * elam * drdh
    dy[1] = drdh / _RS
    dy[2] = 4π * r^2 * rho * drdh / _MS
    dy[3] = nb * dVdh / _AS
    dy[4] = dVdh / _VS
    return nothing
end

# Start slightly off the centre with the leading-order series solution.
function _tov_start(ip::_EOSInterp, hc, δh)
    Pc, rhoc, nbc = exp(ip.lnP(hc)), exp(ip.lnrho(hc)), exp(ip.lnnb(hc))
    Gc2 = Const.G / Const.c^2
    r0 = sqrt(δh / (2π * Gc2 * (rhoc / 3 + Pc / Const.c^2)))
    V0 = 4π / 3 * r0^3
    return [r0 / _RS, rhoc * V0 / _MS, nbc * V0 / _AS, V0 / _VS]
end

function _tov_solve(ip::_EOSInterp, hc; saveat = Float64[], reltol = 1e-10)
    δh = 1e-7 * hc
    y0 = _tov_start(ip, hc, δh)
    prob = ODEProblem(_tov_rhs!, y0, (hc - δh, 0.0), ip)
    if isempty(saveat)
        sol = solve(prob, Vern7(); reltol = reltol, abstol = 1e-14,
                    save_everystep = false, save_start = false)
    else
        sol = solve(prob, Vern7(); reltol = reltol, abstol = 1e-14, saveat = saveat)
    end
    SciMLBase.successful_retcode(sol) || error("TOV integration failed: $(sol.retcode)")
    return sol
end

"""
    Structure

Hydrostatic background of a star, on points ordered from the centre (index 1,
r = 0) to the surface (last index, lowest table pressure). Arrays: `h`, `P`,
`rho`, `nb`, `r`, `m` (gravitational mass), `a` (enclosed baryon number),
`V` (enclosed proper volume), `phi` (metric function Φ), `region`, `comp`.
Scalars: `M`, `R`, `A` (total baryon number), `Pc`.
"""
struct Structure{C<:NamedTuple}
    eos::EOSTable{C}
    h::Vector{Float64}
    P::Vector{Float64}
    rho::Vector{Float64}
    nb::Vector{Float64}
    r::Vector{Float64}
    m::Vector{Float64}
    a::Vector{Float64}
    V::Vector{Float64}
    phi::Vector{Float64}
    region::Vector{Region}
    comp::Vector{C}
    M::Float64
    R::Float64
    A::Float64
    Pc::Float64
end

"""
    solve_tov(eos, Pc; nsub = 4) -> Structure

Integrate the structure for central pressure `Pc` [dyn cm⁻²]. Profiles are
saved at every table row below `Pc` and at `nsub − 1` extra points between
consecutive rows of the same region.
"""
function solve_tov(eos::EOSTable, Pc::Real; nsub::Integer = 4)
    ip = _EOSInterp(eos)
    Pc <= eos.P[end] || throw(ArgumentError("Pc = $Pc exceeds the table maximum $(eos.P[end])"))
    lnPc = log(Pc)
    hc = ip.h_of_lnP(lnPc)

    # Save points in ln P (descending from the centre), with their composition.
    lP = log.(eos.P)
    jtop = searchsortedlast(lP, lnPc)          # last table row below the centre
    lnP_pts = Float64[]
    comp_pts = eltype(eos.comp)[]
    reg_pts = Region[]
    for j in jtop:-1:1
        if j < jtop && eos.region[j] == eos.region[j+1] && nsub > 1
            for k in nsub-1:-1:1      # points between rows j and j+1
                w = k / nsub
                push!(lnP_pts, lP[j] + w * (lP[j+1] - lP[j]))
                push!(comp_pts, map((x, y) -> x + w * (y - x), eos.comp[j], eos.comp[j+1]))
                push!(reg_pts, eos.region[j])
            end
        end
        push!(lnP_pts, lP[j])
        push!(comp_pts, eos.comp[j])
        push!(reg_pts, eos.region[j])
    end
    h_pts = [ip.h_of_lnP(l) for l in lnP_pts]
    h_pts[end] = 0.0
    keep = h_pts .< hc * (1 - 1e-7)
    lnP_pts, comp_pts, reg_pts, h_pts = lnP_pts[keep], comp_pts[keep], reg_pts[keep], h_pts[keep]

    sol = _tov_solve(ip, hc; saveat = h_pts)
    # sol.t is in integration order (decreasing h), the same order as h_pts.
    (length(sol.t) == length(h_pts) && maximum(abs.(sol.t .- h_pts)) <= 1e-12 * hc) ||
        error("TOV save points do not match the requested points")
    ys = sol.u

    # Centre composition: the table row nearest to Pc in ln P.
    jc = (jtop < length(eos) && abs(lP[jtop+1] - lnPc) < abs(lP[jtop] - lnPc)) ? jtop + 1 : jtop
    comp_c = eos.comp[jc]
    reg_c = eos.region[jc]

    h = vcat(hc, h_pts)
    P = exp.(vcat(lnPc, lnP_pts))
    rho = exp.([ip.lnrho(x) for x in h])
    nb = exp.([ip.lnnb(x) for x in h])
    r = vcat(0.0, [y[1] * _RS for y in ys])
    m = vcat(0.0, [y[2] * _MS for y in ys])
    a = vcat(0.0, [y[3] * _AS for y in ys])
    V = vcat(0.0, [y[4] * _VS for y in ys])
    M, R = m[end], r[end]
    phiR = 0.5 * log(1 - 2Const.G * M / (R * Const.c^2))
    phi = phiR .- h
    return Structure(eos, h, P, rho, nb, r, m, a, V, phi,
                     vcat(reg_c, reg_pts), vcat(comp_c, comp_pts),
                     M, R, a[end], Float64(Pc))
end

"""
    mass_radius(eos, Pc) -> (M [g], R [cm])

Gravitational mass and radius for central pressure `Pc`, without profiles.
"""
function mass_radius(eos::EOSTable, Pc::Real; _ip = _EOSInterp(eos))
    hc = _ip.h_of_lnP(log(Pc))
    sol = _tov_solve(_ip, hc)
    y = sol.u[end]
    return y[2] * _MS, y[1] * _RS
end

"""
    tov_for_mass(eos, M_msun; rtol = 1e-10, nsub = 4) -> Structure

Structure of the star with gravitational mass `M_msun` (solar masses) on the
stable branch (central pressure below that of the maximum mass).
"""
function tov_for_mass(eos::EOSTable, M_msun::Real; rtol::Real = 1e-10, nsub::Integer = 4)
    ip = _EOSInterp(eos)
    target = M_msun * Const.Msun
    icore = findfirst(==(CORE), eos.region)
    lo = log(eos.P[icore === nothing ? max(1, length(eos) ÷ 2) : icore])
    hi = log(eos.P[end])
    grid = range(lo, hi; length = 48)
    masses = [mass_radius(eos, exp(l); _ip = ip)[1] for l in grid]
    imax = argmax(masses)
    masses[imax] >= target ||
        error(@sprintf("M = %.4f Msun exceeds the maximum mass %.4f Msun of %s",
                       M_msun, masses[imax] / Const.Msun, eos.name))
    ib = findfirst(i -> masses[i] <= target <= masses[i+1], 1:imax-1)
    ib === nothing && error("target mass $(M_msun) Msun is below the scanned range")
    a, b = grid[ib], grid[ib+1]
    fa, fb = masses[ib] - target, masses[ib+1] - target
    # Illinois (modified regula falsi) on ln Pc
    side = 0
    x = a
    for _ in 1:200
        x = (a * fb - b * fa) / (fb - fa)
        fx = mass_radius(eos, exp(x); _ip = ip)[1] - target
        abs(fx) <= rtol * target && break
        if sign(fx) == sign(fb)
            b, fb = x, fx
            side == -1 && (fa /= 2)
            side = -1
        else
            a, fa = x, fx
            side == +1 && (fb /= 2)
            side = +1
        end
    end
    return solve_tov(eos, exp(x); nsub = nsub)
end

"""Gravitational mass of the star [M☉]."""
mass_msun(s::Structure) = s.M / Const.Msun
"""Circumferential radius of the star [km]."""
radius_km(s::Structure) = s.R / 1e5

function Base.show(io::IO, s::Structure)
    @printf(io, "Structure (%s): M = %.5f Msun, R = %.4f km, A = %.5e baryons, Pc = %.4e dyn/cm², %d points",
            s.eos.name, mass_msun(s), radius_km(s), s.A, s.Pc, length(s.r))
end
