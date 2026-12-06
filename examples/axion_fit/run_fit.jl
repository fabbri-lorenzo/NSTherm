# Example fit: lower bound on the KSVZ axion decay constant f_a from the 15
# isolated neutron stars of Table 2.3 of K. Yanagi's dissertation
# (arXiv:2003.08199), with the envelope composition η and the mass of every
# star as nuisance parameters, sampled with Hamiltonian Monte Carlo
# (gradients by ForwardDiff through the isothermal cooling model).
#
# Model: APR EOS, minimal cooling (standard_physics, literature rates), the
# pairing of the dissertation's Chap. 3 (SFB n¹S₀, Gaussian n³P₂ with
# T_c,max = 5.5e8 K, k_F0 = 2.3, Δk_F = 0.58 fm⁻¹, CCDK p¹S₀), KSVZ axions in
# the thesis prescription. Isothermal tables for M = 1.0 … 1.8 M☉ (no direct
# Urca for APR), interpolated in M; L_a ∝ f_a⁻².
#
# Parameters: log10(f_a/GeV) ∈ [7, 11]; per star log10 η ∈ [−18, −7] and
# M ∈ [1.0, 1.8] M☉; all priors uniform. Ages are marginalised inside the
# likelihood (see thesis_sources and source_loglike); a systematic error
# sigma_sys (dex) is added to every temperature.
#
# usage (from the package folder; NSTHERM_APR_EOS = path of APR_EOS_Cat.dat):
#   julia --project=. -t 2 examples/axion_fit/run_fit.jl [sigma_sys] [nsamples] [all|young]
#   julia --project=. examples/axion_fit/run_fit.jl curves 8.5 11.0   # curves.tsv for the figure
#   python3 examples/axion_fit/plot.py
# Writes samples_<sigma>.tsv, summary_<sigma>.tsv,
# checks_<sigma>.tsv (reduced model vs full solver at posterior draws).

using NSTherm, ForwardDiff, Random, Printf

const HERE_F = @__DIR__
const FA_REF = 1e9
const MASSES = collect(1.0:0.1:1.8)
const LOGFA = (7.0, 11.0)
const LOGETA = (-18.0, -7.0)
const MRANGE = (1.0, 1.8)

const SF_F = Superfluidity(n1S0 = ho15_gap(:ns, :SFB), n3P2 = GaussianGap(5.5e8, 2.3, 0.58), p1S0 = :CCDK)
physics_f(; eta = 0.0, fa = FA_REF) = standard_physics(superfluidity = SF_F, envelope = PCY97Envelope(eta = eta),
                                                        axion = ksvz_couplings(fa))

function build_tables(eos)
    grids = [make_grid(tov_for_mass(eos, M); ncell = 150, rho_b = 1e10) for M in MASSES]
    lr = layer_lhat_range(grids, (PCY97Envelope(eta = 0.0), PCY97Envelope(eta = 10.0^LOGETA[2])))
    tabs = batch_map(grids) do g
        isothermal_table(ThermalModel(g, physics_f()); lhat_range = lr, label = @sprintf("APR %.1f", g.M / Const.Msun))
    end
    return IsothermalTableSet(tabs)
end

# bounded parameter from an unconstrained one (logistic), with log Jacobian
bounded(u, (lo, hi)) = lo + (hi - lo) / (1 + exp(-u))
logjac(u) = -log1p(exp(-u)) - log1p(exp(u))        # log of σ(u)(1-σ(u))
unbound(x, (lo, hi)) = log((x - lo) / (hi - x))

"""log posterior of one star given (u_fa, u_eta, u_M) (unconstrained), without the f_a Jacobian."""
function star_logpost(set, src, u; sigma_sys)
    lfa = bounded(u[1], LOGFA); leta = bounded(u[2], LOGETA); M = bounded(u[3], MRANGE)
    tab = table_at(set, M)
    curve = isothermal_curve(tab, PCY97Envelope(eta = 10^leta); axion_scale = (FA_REF / 10^lfa)^2)
    ll = source_loglike(la -> log10(Ts_inf_isothermal(curve, 10^la)), src; sigma_sys)
    return ll + logjac(u[2]) + logjac(u[3])
end

function make_logpost(set, srcs; sigma_sys)
    n = length(srcs)
    function lpg(θ)
        lp = logjac(θ[1]); g = zeros(length(θ))
        g[1] = -tanh(θ[1] / 2)                              # d logjac / du
        parts = batch_map(1:n) do i
            u = [θ[1], θ[2i], θ[2i+1]]
            r = ForwardDiff.gradient(v -> star_logpost(set, srcs[i], v; sigma_sys), u)
            (star_logpost(set, srcs[i], u; sigma_sys), r)
        end
        for (i, p) in enumerate(parts)
            p isa BatchError && return (-Inf, g)
            v, r = p
            isfinite(v) || return (-Inf, g)
            lp += v
            g[1] += r[1]; g[2i] += r[2]; g[2i+1] += r[3]
        end
        return (lp, g)
    end
    return lpg
end

function main_fit(; sigma_sys = 0.05, nsamples = 1500, nadapt = 750, nchains = 2, subset = "all")
    eos = read_nscool_eos(ENV["NSTHERM_APR_EOS"]; name = "APR")
    t = @elapsed set = build_tables(eos)
    @printf("tables: %d masses in %.0f s\n", length(MASSES), t)
    srcs = thesis_sources()
    # "young": drop the seven stars whose (spin-down) age prior is centred at ≥ 1e5 yr
    subset == "young" && (srcs = filter(s -> s.age.center < 5.0, srcs))
    @printf("%d sources (%s)\n", length(srcs), subset)
    n = length(srcs)
    lpg = make_logpost(set, srcs; sigma_sys)
    # start: f_a = 1e9.5, η = 1e-12, M = 1.4
    θ0 = vcat([unbound(9.5, LOGFA)], repeat([unbound(-12.0, LOGETA), unbound(1.4, MRANGE)], n))
    t = @elapsed lpg(θ0)
    t = @elapsed (lp0, _) = lpg(θ0)
    @printf("log posterior at start %.2f, one gradient %.1f ms\n", lp0, 1e3t)
    chains = map(1:nchains) do c
        rng = MersenneTwister(100 + c)
        x0 = θ0 .+ 0.3 .* randn(rng, length(θ0))
        t = @elapsed r = hmc_sample(lpg, x0; nsamples, nadapt, nleap = 16, rng)
        @printf("chain %d: %.0f s, acceptance %.2f, step %.3f, divergences %d\n", c, t, r.accept_rate, r.eps, r.divergences)
        r
    end
    tag = @sprintf("%.2f", sigma_sys) * (subset == "all" ? "" : "_" * subset)
    names = vcat(["log10_fa"], vcat([["log10_eta_$i", "M_$i"] for i in 1:n]...))
    phys(θ) = vcat([bounded(θ[1], LOGFA)], vcat([[bounded(θ[2i], LOGETA), bounded(θ[2i+1], MRANGE)] for i in 1:n]...))
    open(joinpath(HERE_F, "samples_$tag.tsv"), "w") do io
        println(io, "# HMC draws, sigma_sys = $tag dex; chain, log posterior, parameters")
        println(io, join(vcat(["chain", "logp"], names), '\t'))
        for (c, r) in enumerate(chains), k in 1:size(r.samples, 1)
            println(io, join(vcat([string(c), @sprintf("%.4f", r.logp[k])],
                                  [@sprintf("%.5f", x) for x in phys(r.samples[k, :])]), '\t'))
        end
    end
    # summary: quantiles, R̂, autocorrelation times
    P = [reduce(vcat, [permutedims(phys(r.samples[k, :])) for k in 1:size(r.samples, 1)]) for r in chains]
    q(v, p) = sort(v)[clamp(round(Int, p * length(v)), 1, length(v))]
    open(joinpath(HERE_F, "summary_$tag.tsv"), "w") do io
        println(io, "# posterior summary, sigma_sys = $sigma_sys dex, sources: $subset ($(length(srcs))) ($nchains chains × $nsamples HMC draws after $nadapt adaptation)")
        println(io, "parameter\tsource\tq05\tq50\tq95\trhat\ttau")
        for (j, nm) in enumerate(names)
            v = vcat([p[:, j] for p in P]...)
            rh = split_rhat(reduce(hcat, [p[:, j] for p in P]))
            τ = sum(autocorr_time(p[:, j]) for p in P) / length(P)
            s = j == 1 ? "all" : srcs[(j - 2) ÷ 2 + 1].name
            println(io, @sprintf("%s\t%s\t%.3f\t%.3f\t%.3f\t%.3f\t%.1f", nm, s, q(v, 0.05), q(v, 0.5), q(v, 0.95), rh, τ))
        end
    end
    # check of the reduced model at three posterior draws: full solver on the star's mass
    rng = MersenneTwister(7)
    open(joinpath(HERE_F, "checks_$tag.tsv"), "w") do io
        println(io, "# full solver (150 cells, NSTherm TOV) vs isothermal tables at posterior draws: T_s at the star's prior-centre age")
        println(io, "source\tlog10_fa\tlog10_eta\tM\tlog10_age\tTs_iso\tTs_full\tratio")
        for _ in 1:3
            r = chains[rand(rng, 1:nchains)]; θ = r.samples[rand(rng, 1:size(r.samples, 1)), :]
            for i in [findfirst(s -> occursin(nm, s.name), srcs) for nm in ("B0656", "J0538", "Vela")]
                i === nothing && continue
                lfa = bounded(θ[1], LOGFA); leta = bounded(θ[2i], LOGETA); M = bounded(θ[2i+1], MRANGE)
                la = srcs[i].age.center
                Ti = Ts_inf_isothermal(isothermal_curve(table_at(set, M), PCY97Envelope(eta = 10^leta);
                                                        axion_scale = (FA_REF / 10^lfa)^2), 10^la)
                grid = make_grid(tov_for_mass(eos, M); ncell = 150, rho_b = 1e10)
                Tf = Ts_inf_at(ThermalModel(grid, physics_f(eta = 10^leta, fa = 10^lfa)), [10^la])[1]
                println(io, @sprintf("%s\t%.3f\t%.2f\t%.3f\t%.2f\t%.4e\t%.4e\t%.4f", srcs[i].name, lfa, leta, M, la, Ti, Tf, Ti / Tf))
            end
        end
    end
    v = vcat([p[:, 1] for p in P]...)
    @printf("log10 f_a: 5%% %.2f, median %.2f (sigma_sys = %s)\n", q(v, 0.05), q(v, 0.5), tag)
end

"""Reduced-model curves for the figure: M = 1.0, 1.4, 1.8; η = 1e-18, 1e-7; the given log10 f_a values."""
function write_curves(lfas; file = joinpath(HERE_F, "curves.tsv"))
    eos = read_nscool_eos(ENV["NSTHERM_APR_EOS"]; name = "APR")
    set = build_tables(eos)
    ages = 10 .^ range(2.5, 6.8; length = 120)
    cols = Pair{String,Vector{Float64}}[]
    for lfa in lfas, M in (1.0, 1.4, 1.8), leta in (-18.0, -7.0)
        c = isothermal_curve(table_at(set, M), PCY97Envelope(eta = 10^leta); axion_scale = (FA_REF / 10^lfa)^2)
        push!(cols, @sprintf("lfa=%.2f|M=%.1f|leta=%.0f", lfa, M, leta) => [log10(Ts_inf_isothermal(c, a)) for a in ages])
    end
    open(file, "w") do io
        println(io, join(vcat(["log10_age"], first.(cols)), '\t'))
        for (k, a) in enumerate(ages)
            println(io, join(vcat([@sprintf("%.4f", log10(a))], [@sprintf("%.5f", c[2][k]) for c in cols]), '\t'))
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) >= 1 && ARGS[1] == "curves"
        write_curves(parse.(Float64, ARGS[2:end]))
    else
        main_fit(; sigma_sys = length(ARGS) >= 1 ? parse(Float64, ARGS[1]) : 0.05,
                 nsamples = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 1500,
                 subset = length(ARGS) >= 3 ? ARGS[3] : "all")
    end
end
