# Reduced model for an isothermal interior (T̃ uniform):
#   C_tot dT̃/dt = −(L_γ + Σ L_channels − H),   C_tot = Σ ΔV_i C_i,
# with all quantities at infinity and C_i, Q_i evaluated at the local
# temperature T̃ e^{−Φ_i}. Valid after thermal relaxation; also used to check
# the full solver.

function _isothermal_rate(u, model::ThermalModel, x)
    g, p = model.grid, model.physics
    t = exp(x)
    Tt = exp(u)
    Ctot = zero(Tt)
    Lnet = zero(Tt) * zero(t)
    for i in 1:ncells(g)
        z = g.zones[i]
        T = Tt / g.ephi[i]
        Ctot += g.dV[i] * total_heat_capacity(p, T, z)
        Lnet += g.dV[i] * g.e2phi[i] * (total_emissivity(p, T, z) - total_heating(p, T, z, t))
    end
    Lnet += surface_luminosity(p.envelope, Tt / g.ephi_b, g)
    return -t * Lnet / (Ctot * Tt)
end

"""
    evolve_isothermal(model; ages_yr, T0 = 1e10, t0_yr = 1e-10,
                      reltol = 1e-8, abstol = 1e-8, alg = Rodas5P())

Evolve the isothermal reduced model. Returns a NamedTuple with `t_yr`,
`Ttilde` (redshifted interior temperature), `Ts_inf` and `L_photon`.
"""
function evolve_isothermal(model::ThermalModel; ages_yr, T0::Real = 1e10, t0_yr::Real = 1e-10,
                           reltol::Real = 1e-8, abstol::Real = 1e-8, alg = Rodas5P())
    ages = sort!(collect(Float64, ages_yr))
    ages[1] > t0_yr || throw(ArgumentError("all output ages must be later than t0_yr"))
    x0, x1 = log(yr_to_s(t0_yr)), log(yr_to_s(ages[end]))
    f(u, m, x) = [_isothermal_rate(u[1], m, x)]
    prob = ODEProblem(f, [log(T0)], (x0, x1), model)
    xs = log.(yr_to_s.(ages))
    sol = solve(prob, alg; reltol = reltol, abstol = abstol, saveat = xs)
    g = model.grid
    Tt = [exp(u[1]) for u in sol.u]
    Ts = [surface_temperature(model.physics.envelope, T / g.ephi_b, g.gs) for T in Tt]
    Lph = [surface_luminosity(model.physics.envelope, T / g.ephi_b, g) for T in Tt]
    return (t_yr = s_to_yr.(exp.(sol.t)), Ttilde = Tt, Ts_inf = Ts .* g.ephi_R, L_photon = Lph)
end
