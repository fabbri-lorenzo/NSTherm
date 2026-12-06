# Regression tests for the problems found in the pre-release code review
# (v0.7.0). Each testset names the problem it guards against.

@testset "regressions: pre-release review" begin
    # The version in the provenance is read at precompilation; without
    # include_dependency(Project.toml) a version bump left the old value cached.
    @testset "package version in provenance = Project.toml" begin
        proj = NSTherm.TOML.parsefile(joinpath(pkgdir(NSTherm), "Project.toml"))
        @test NSTherm.PACKAGE_VERSION == proj["version"]
    end

    # _plain made TOML-printable values: nested duals and non-float reals failed.
    @testset "provenance values are TOML-printable" begin
        d = ForwardDiff.Dual(ForwardDiff.Dual(1.5, 1.0), 2.0)
        @test NSTherm._plain(d) === 1.5
        @test NSTherm._plain(1 // 4) === 0.25
        @test NSTherm._plain(π) isa Float64
        @test NSTherm._plain(true) === true && NSTherm._plain(3) === 3
        io = IOBuffer()
        NSTherm.TOML.print(io, NSTherm._plain(Dict(:a => 1 // 2, :b => [d, π], :c => Inf)))
        @test occursin("a = 0.5", String(take!(io)))
    end

    # The relative energy-balance violation was 0/0 = NaN when no energy flows.
    @testset "energy violation without any energy flow" begin
        phys = Physics(heat_capacity = PowerLawHeatCapacity(C0 = 1e19, alpha = 0.0),
                       conductivity = PowerLawConductivity(K0 = 1e20, alpha = 0.0),
                       envelope = Insulating())
        res = evolve(ThermalModel(make_grid(STAR; ncell = 30), phys); ages_yr = [1.0, 10.0], T0 = 1e9)
        @test res.energy_violation == 0
        @test all(res.Ttilde .≈ 1e9)
    end

    # Ts_inf_at gave a MethodError (index `nothing`) for an age before t0_yr.
    @testset "argument checks of Ts_inf_at and evolve_isothermal" begin
        model = ThermalModel(GRID, toy_physics())
        @test_throws ArgumentError Ts_inf_at(model, [1e-12, 1.0])
        @test_throws ArgumentError evolve_isothermal(model; ages_yr = [1e-12])
    end

    # HMC: a NaN gradient with a finite log density at the last leapfrog step
    # gave ΔH = NaN, which reached the dual averaging and made the step size NaN.
    @testset "HMC with non-finite gradients" begin
        lpg(x) = (-sum(abs2, x) / 2, abs(x[1]) > 1.5 ? [NaN] : -x)
        r = hmc_sample(lpg, [0.0]; nsamples = 400, nadapt = 200, nleap = 1, eps0 = 1.0,
                       rng = NSTherm.Random.MersenneTwister(7))
        @test isfinite(r.eps) && r.eps > 0
        @test all(isfinite, r.samples) && all(abs.(r.samples) .<= 1.5)
        @test_throws ArgumentError hmc_sample(x -> (0.0, [NaN]), [0.0]; nsamples = 10)
    end

    # Base.@kwdef with an inner constructor defined a broken parametric keyword
    # constructor DirectUrca{T,S}(; ...); now a plain keyword constructor.
    @testset "DirectUrca constructors" begin
        @test DirectUrca().width == 0 && DirectUrca(width = 0.05).width == 0.05
        @test DirectUrca(prescription = :nscool).prescription === :nscool
        @test_throws ArgumentError DirectUrca(prescription = :other)
        @test !hasmethod(DirectUrca{Float64,Nothing}, Tuple{}, (:width,))
    end

    # One Gauss–Legendre implementation (three copies before).
    @testset "gauss_legendre" begin
        for n in (1, 4, 16, 200)
            x, w = NSTherm.gauss_legendre(n)
            @test sum(w) ≈ 2 rtol = 1e-14
            @test issorted(x; rev = true) && all(-1 .< x .< 1)
            @test sum(w .* x .^ (2n - 2)) ≈ 2 / (2n - 1) rtol = 1e-12    # exact up to degree 2n − 1
            @test abs(sum(w .* x .^ (2n - 1))) < 1e-14
        end
        @test_throws ArgumentError NSTherm.gauss_legendre(0)
    end

    @testset "present_species of an EOS table" begin
        @test present_species(EOS) == present_species(EOS.comp)
        @test (:e, :n, :p) ⊆ present_species(EOS)
    end
end
