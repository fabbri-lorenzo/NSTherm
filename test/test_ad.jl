@testset "gradients through the solver (ForwardDiff)" begin
    ages = [1e4]

    # emissivity normalisation
    f(q) = Ts_inf_at(ThermalModel(GRID, toy_physics(Q0 = q)), ages)[1]
    q0 = 1e21
    d = ForwardDiff.derivative(f, q0)
    h = 1e-4 * q0
    fd = (f(q0 + h) - f(q0 - h)) / 2h
    @test d < 0
    @test isapprox(d, fd; rtol = 1e-5)

    # envelope parameter (exercises the boundary Newton iteration)
    g(ts) = Ts_inf_at(ThermalModel(GRID, toy_physics(envelope = PowerLawEnvelope(Ts0 = ts, alpha = 0.55))),
                      ages)[1]
    t0 = 1e6
    d2 = ForwardDiff.derivative(g, t0)
    h2 = 1e-4 * t0
    fd2 = (g(t0 + h2) - g(t0 - h2)) / 2h2
    @test isapprox(d2, fd2; rtol = 1e-5)
end
