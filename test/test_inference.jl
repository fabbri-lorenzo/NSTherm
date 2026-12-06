# Milestone 6: gradients through physical runs, batched runs, isothermal
# tables, observations and likelihoods, samplers.

using Random

@testset "gradients with pairing and axions" begin
    g40 = make_grid(STAR; ncell = 24)
    sfm(Tc) = Superfluidity(n1S0 = ho15_gap(:ns, :SFB), n3P2 = GaussianGap(Tc, 2.0, 0.5), p1S0 = :CCDK)
    ph(; eta = 1e-12, fa = 3e8, Tc = 4e8, sm = 0.1, sf = true) =
        standard_physics(superfluidity = sf ? sfm(Tc) : nothing, cv_smoothing = (n = sm, p = sm),
                         envelope = PCY97Envelope(eta = eta), axion = ksvz_couplings(fa))
    ages = [3e3]
    f(p) = Ts_inf_at(ThermalModel(g40, p), ages)
    lnd(g, x0, h) = (ForwardDiff.derivative(g, x0) .* x0 ./ g(x0),
                     (g(x0 * (1 + h)) .- g(x0 * (1 - h))) ./ (2h) ./ g(x0))
    # no pairing: exact up to the solver tolerance
    ad, fd = lnd(e -> f(ph(eta = e, sf = false)), 1e-12, 1e-3)
    @test all(isapprox.(ad, fd; rtol = 1e-4, atol = 1e-7))
    # pairing with the heat-capacity jump ramped: the gradient of the gap is
    # the derivative of the discretised solution (finite differences agree to
    # their own noise, a few per cent)
    ad, fd = lnd(T -> f(ph(Tc = T)), 4e8, 1e-3)
    @test all(isapprox.(ad, fd; rtol = 0.05, atol = 2e-3))
end

@testset "batched runs" begin
    xs = collect(1:20)
    r = batch_map(x -> x == 7 ? error("boom") : x^2, xs)
    @test r[7] isa BatchError && r[7].index == 7
    @test all(r[i] == i^2 for i in xs if i != 7)
    @test_throws Exception batch_map(x -> error("boom"), [1, 2]; catch_errors = false, threads = false)
    models = [ThermalModel(GRID, toy_physics(Q0 = q)) for q in (5e20, 1e21, 2e21)]
    res = batch_evolve(models; ages_yr = [1e3, 1e4], energy_check = false)
    @test length(res) == 3 && all(r -> r isa NSTherm.CoolingResult, res)
    @test res[1].Ts_inf[end] > res[2].Ts_inf[end] > res[3].Ts_inf[end]
    @test res[2].Ts_inf ≈ evolve(models[2]; ages_yr = [1e3, 1e4], energy_check = false).Ts_inf
end

@testset "isothermal tables" begin
    env = PCY97Envelope(eta = 1e-12)
    sf = Superfluidity(n1S0 = ho15_gap(:ns, :SFB), n3P2 = GaussianGap(4e8, 2.0, 0.5), p1S0 = :CCDK)
    phys(e) = standard_physics(superfluidity = sf, envelope = e, axion = ksvz_couplings(5e8))
    g40 = make_grid(STAR; ncell = 40)
    model = ThermalModel(g40, phys(env))
    envs = (PCY97Envelope(eta = 0.0), PCY97Envelope(eta = 1e-7))
    tab = isothermal_table(model; n = 121, nu = 81, flux_envelopes = envs)
    @test length(tab.lnT) == 121 && size(tab.G) == (81, 13) && isapprox(tab.M, 1.0; rtol = 1e-6)
    @test all(tab.G .>= 0)                    # the interior is hotter than the boundary
    ages = [1e4, 3e4, 1e5]
    for e in envs
        c = isothermal_curve(tab, e)
        full = evolve(ThermalModel(g40, phys(e)); ages_yr = ages, energy_check = false)
        @test all(isapprox.([Ts_inf_isothermal(c, a) for a in ages], full.Ts_inf; rtol = 5e-3))
        @test all(isapprox.([Ttilde_isothermal(c, a) for a in ages], full.Ttilde[1, :]; rtol = 2e-2))
    end
    c = isothermal_curve(tab, env)
    # monotone, and extrapolated beyond the coldest node
    Ts = [Ts_inf_isothermal(c, a) for a in 10 .^ range(1, 8; length = 40)]
    @test all(diff(Ts) .< 0)
    # axion scale: more axion emission cools faster
    @test Ts_inf_isothermal(isothermal_curve(tab, env; axion_scale = 2.0), 1e4) < Ts_inf_isothermal(c, 1e4)
    @test isothermal_curve(tab, env; axion_scale = 0.0).lnt[1] > c.lnt[1]
    # mass interpolation: exact at the nodes, gradients by AD agree with finite differences
    grids = [make_grid(tov_for_mass(EOS, M); ncell = 40) for M in (0.85, 0.95, 1.05, 1.15)]
    lr = layer_lhat_range(grids, envs)
    tabs = [isothermal_table(ThermalModel(g, phys(env)); n = 61, nu = 61, lhat_range = lr) for g in grids]
    set = IsothermalTableSet(tabs)
    t10 = table_at(set, 0.95)
    @test isapprox(t10.lnC, tabs[2].lnC; rtol = 1e-8) && isapprox(t10.R, tabs[2].R; rtol = 1e-8) && isapprox(t10.G, tabs[2].G; atol = 1e-7)
    @test_throws DomainError table_at(set, 1.3)
    @test_throws ArgumentError IsothermalTableSet([tabs[1], isothermal_table(ThermalModel(grids[2], phys(env)); n = 61, nu = 61)])
    f(p) = log(Ts_inf_isothermal(isothermal_curve(table_at(set, p[3]), PCY97Envelope(eta = exp(p[1]));
                                                  axion_scale = exp(p[2])), 3e4))
    p0 = [log(1e-12), 0.3, 1.05]
    g = ForwardDiff.gradient(f, p0)
    fd = [(f(p0 .+ h .* (1:3 .== i)) - f(p0 .- h .* (1:3 .== i))) / 2h for (i, h) in enumerate((1e-4, 1e-4, 1e-5))]
    @test all(isapprox.(g, fd; rtol = 1e-4, atol = 1e-8))
    @test g[2] < 0
    @test_throws ArgumentError isothermal_table(ThermalModel(GRID, Physics(heat_capacity = toy_physics().heat_capacity,
        conductivity = toy_physics().conductivity, emissivity = toy_physics().emissivity,
        heating = ConstantHeating(H0 = 1.0), envelope = IronEnvelopeGPE83())))
end

@testset "observations and likelihood" begin
    src = thesis_sources()
    @test length(src) == 15
    @test count(s -> s.age.kind === :splitnormal, src) == 2
    vela = src[findfirst(s -> occursin("Vela", s.name), src)]
    @test vela.age.center == 3.97 && vela.log_Ts == 5.83
    # age weights integrate the prior to one
    for s in src
        @test sum(last.(NSTherm._age_nodes(s.age))) ≈ 1 rtol = 1e-6
    end
    # model passing through the measurement: log L = log of the peak density
    s = CoolingSource("test"; age = uniform_age(4.0, 5.0), log_Ts = 6.0, sigma_minus = 0.1, sigma_plus = 0.2)
    @test source_loglike(_ -> 6.0, s) ≈ log(2 / (sqrt(2π) * 0.3)) rtol = 1e-10
    # split normal: the upper error applies above the measurement
    @test source_loglike(_ -> 6.2, s) ≈ log(2 / (sqrt(2π) * 0.3)) - 0.5 rtol = 1e-10
    @test source_loglike(_ -> 5.9, s) ≈ log(2 / (sqrt(2π) * 0.3)) - 0.5 rtol = 1e-10
    # systematic error widens the likelihood
    @test source_loglike(_ -> 5.5, s; sigma_sys = 0.1) > source_loglike(_ -> 5.5, s)
    # marginalisation over a Gaussian age: linear model in log t → convolution
    g = CoolingSource("g"; age = splitnormal_age(4.0, 0.1, 0.1), log_Ts = 6.0, sigma_minus = 0.05)
    σ = sqrt(0.05^2 + (0.2 * 0.1)^2)
    @test source_loglike(la -> 6.0 - 0.2 * (la - 4.0), g) ≈ -log(sqrt(2π) * σ) rtol = 1e-4
end

@testset "samplers" begin
    Σ = [1.0 0.6; 0.6 2.0]
    Si = inv(Σ)
    lp(x) = -0.5 * x' * Si * x
    r = hmc_sample(x -> (lp(x), -Si * x), [1.0, -1.0]; nsamples = 6000, nadapt = 1000, rng = MersenneTwister(3))
    s = r.samples
    m = vec(sum(s, dims = 1)) ./ size(s, 1)
    C = (s .- m')' * (s .- m') ./ (size(s, 1) - 1)
    @test all(abs.(m) .< 0.1) && isapprox(C, Σ; rtol = 0.1) && 0.6 < r.accept_rate <= 1 && r.divergences == 0
    e = ensemble_sample(lp, [randn(MersenneTwister(k), 2) for k in 1:8]; nsteps = 4000, rng = MersenneTwister(4))
    ss = reshape(e.chain[1001:end, :, :], :, 2)
    m2 = vec(sum(ss, dims = 1)) ./ size(ss, 1)
    C2 = (ss .- m2')' * (ss .- m2') ./ (size(ss, 1) - 1)
    @test all(abs.(m2) .< 0.15) && isapprox(C2, Σ; rtol = 0.15) && 0.3 < e.acceptance < 0.9
    @test split_rhat(e.chain[1001:end, :, 1]) < 1.05
    # autocorrelation time of an AR(1) process: (1 + φ)/(1 − φ)
    rng = MersenneTwister(5); φ = 0.8
    x = zeros(200_000)
    for i in 2:length(x)
        x[i] = φ * x[i-1] + randn(rng)
    end
    @test autocorr_time(x) ≈ (1 + φ) / (1 - φ) rtol = 0.1
    @test_throws ArgumentError ensemble_sample(lp, [randn(2) for _ in 1:3]; nsteps = 10)
end
