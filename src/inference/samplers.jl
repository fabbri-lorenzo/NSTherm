# Samplers for posterior distributions: affine-invariant ensemble (no
# gradients) and Hamiltonian Monte Carlo with step-size and diagonal-mass
# adaptation (gradients, e.g. by ForwardDiff through the cooling model).

"""
    ensemble_sample(logp, x0s; nsteps, a = 2.0, threads = true, rng = Random.default_rng())

Affine-invariant ensemble sampler with the stretch move (Goodman & Weare,
CAMCoS 5, 65 (2010); Foreman-Mackey et al., PASP 125, 306 (2013)).
`x0s` is a vector of initial walker positions (≥ 2 × dimension, even
number). The two halves of the ensemble are updated in turn; the log
densities of a half are evaluated in parallel threads. Returns a NamedTuple
`(chain, logp, acceptance)` with `chain[step, walker, dim]`.
"""
function ensemble_sample(logp, x0s::AbstractVector; nsteps::Integer, a::Real = 2.0, threads::Bool = true,
                         rng = Random.default_rng())
    W = length(x0s); D = length(x0s[1])
    (iseven(W) && W >= 2D) || throw(ArgumentError("need an even number of walkers, at least 2 × dimension"))
    X = [collect(Float64, x) for x in x0s]
    L = Float64.(batch_map(logp, X; threads, catch_errors = false))
    all(isfinite, L) || throw(ArgumentError("initial walkers must have finite log density"))
    chain = zeros(nsteps, W, D); lp = zeros(nsteps, W)
    nacc = 0
    halves = (1:W÷2, W÷2+1:W)
    for s in 1:nsteps
        for (h, other) in ((halves[1], halves[2]), (halves[2], halves[1]))
            z = [((a - 1) * rand(rng) + 1)^2 / a for _ in h]
            partners = [other[rand(rng, 1:length(other))] for _ in h]
            Y = [X[partners[k]] .+ z[k] .* (X[i] .- X[partners[k]]) for (k, i) in enumerate(h)]
            LY = batch_map(y -> (v = logp(y); isnan(v) ? -Inf : Float64(v)), Y; threads, catch_errors = false)
            for (k, i) in enumerate(h)
                q = (D - 1) * log(z[k]) + LY[k] - L[i]
                if log(rand(rng)) < q
                    X[i] = Y[k]; L[i] = LY[k]; nacc += 1
                end
            end
        end
        for w in 1:W
            chain[s, w, :] .= X[w]; lp[s, w] = L[w]
        end
    end
    return (chain = chain, logp = lp, acceptance = nacc / (nsteps * W))
end

"""
    hmc_sample(logp_grad, x0; nsamples, nadapt = nsamples ÷ 2, nleap = 20,
               target_accept = 0.8, eps0 = 0.1, rng = Random.default_rng())

Hamiltonian Monte Carlo on ℝᵈ. `logp_grad(x)` returns `(log p, ∇ log p)`.
The number of leapfrog steps is drawn uniformly from ⌈nleap/2⌉…⌊3nleap/2⌋.
During the first `nadapt` iterations the step size follows the dual
averaging of Hoffman & Gelman (JMLR 15, 1593 (2014), Alg. 5) and a diagonal
inverse mass matrix is set from the sample variance at 40 % and 70 % of the
adaptation (with dual averaging restarted). Adaptation draws are discarded.
Returns `(samples, logp, accept_rate, eps, inv_mass, divergences)` (divergences after adaptation) with
`samples[i, :]` the i-th draw.
"""
function hmc_sample(logp_grad, x0::AbstractVector; nsamples::Integer, nadapt::Integer = nsamples ÷ 2,
                    nleap::Integer = 20, target_accept::Real = 0.8, eps0::Real = 0.1,
                    rng = Random.default_rng())
    D = length(x0)
    x = collect(Float64, x0)
    lp, g = logp_grad(x)
    (isfinite(lp) && all(isfinite, g)) ||
        throw(ArgumentError("initial point must have finite log density and gradient"))
    minv = ones(D)
    ε = Float64(eps0)
    # dual averaging state
    μ = log(10ε); Hbar = 0.0; logεbar = 0.0; γ, t0, κ = 0.05, 10.0, 0.75; m = 0
    windows = (round(Int, 0.15nadapt), round(Int, 0.4nadapt), round(Int, 0.7nadapt))
    hist = Vector{Vector{Float64}}()
    samples = zeros(nsamples, D); lps = zeros(nsamples)
    nacc = 0; ndiv = 0
    for it in 1:(nadapt + nsamples)
        p0 = randn(rng, D) ./ sqrt.(minv)
        xn, gn, lpn = copy(x), copy(g), lp
        p = p0 .+ (ε / 2) .* gn
        nl = rand(rng, cld(nleap, 2):max(cld(nleap, 2), fld(3nleap, 2)))
        ok = true
        for l in 1:nl
            xn .+= ε .* minv .* p
            lpn, gn = logp_grad(xn)
            # a non-finite log density or gradient ends the trajectory (divergence)
            if !(isfinite(lpn) && all(isfinite, gn))
                ok = false; break
            end
            l < nl && (p .+= ε .* gn)
        end
        H0 = -lp + 0.5 * sum(p0 .^ 2 .* minv)
        ΔH = Inf
        if ok
            p .+= (ε / 2) .* gn
            H1 = -lpn + 0.5 * sum(p .^ 2 .* minv)
            ΔH = H1 - H0
            # (a NaN here would otherwise reach the step-size adaptation and make ε NaN)
            (isfinite(ΔH) && ΔH <= 1000) || (ok = false)
        end
        α = ok ? min(1.0, exp(-ΔH)) : 0.0
        (!ok && it > nadapt) && (ndiv += 1)
        if ok && rand(rng) < α
            x, g, lp = xn, gn, lpn
            it > nadapt && (nacc += 1)
        end
        if it <= nadapt
            m += 1
            Hbar = (1 - 1 / (m + t0)) * Hbar + (target_accept - α) / (m + t0)
            logε = μ - sqrt(m) / γ * Hbar
            w = m^(-κ)
            logεbar = w * logε + (1 - w) * logεbar
            ε = exp(logε)
            it > windows[1] && push!(hist, copy(x))
            if it in windows[2:3] && length(hist) > 10
                n = length(hist)
                v = [sum((h[d] - sum(hh[d] for hh in hist) / n)^2 for h in hist) / (n - 1) for d in 1:D]
                minv .= (n / (n + 5)) .* v .+ 1e-3 * (5 / (n + 5))
                empty!(hist)
                μ = log(10ε); Hbar = 0.0; logεbar = 0.0; m = 0
            end
            it == nadapt && (ε = exp(logεbar))
        else
            samples[it-nadapt, :] .= x; lps[it-nadapt] = lp
        end
    end
    return (samples = samples, logp = lps, accept_rate = nacc / nsamples, eps = ε, inv_mass = minv,
            divergences = ndiv)
end

"""
    autocorr_time(x; c = 5) -> τ

Integrated autocorrelation time τ = 1 + 2 Σ_{t=1}^{M} ρ(t) of the series `x`
with Sokal's automatic window (smallest M with M ≥ c τ(M)). τ < 1 means
anticorrelated draws (common with HMC); the estimate is unreliable for
series shorter than ~50 τ and can then even be ≤ 0.
"""
function autocorr_time(x::AbstractVector; c::Real = 5)
    n = length(x)
    μ = sum(x) / n
    y = x .- μ
    v = sum(abs2, y) / n
    v > 0 || return NaN
    τ = 1.0
    for M in 1:n-1
        ρ = sum(y[i] * y[i+M] for i in 1:n-M) / (n * v)
        τ += 2ρ
        M >= c * τ && return τ
    end
    return τ
end

"""
    split_rhat(chains) -> R̂

Split-R̂ (Gelman et al. 2013) of a matrix `chains[draw, chain]` of one
parameter.
"""
function split_rhat(ch::AbstractMatrix)
    n, m = size(ch)
    h = n ÷ 2
    parts = [ch[1:h, j] for j in 1:m]
    append!(parts, [ch[h+1:2h, j] for j in 1:m])
    means = [sum(p) / h for p in parts]
    vars = [sum(abs2, p .- mu) / (h - 1) for (p, mu) in zip(parts, means)]
    k = length(parts)
    W = sum(vars) / k
    B = h * sum(abs2, means .- sum(means) / k) / (k - 1)
    return sqrt(((h - 1) / h * W + B / h) / W)
end
