# Metropolis Monte Carlo of the classical one-component plasma (OCP): point
# ions of charge Ze in a uniform neutralizing background, Ewald summation,
# periodic cubic box. Produces the excess internal energy u = U_ex/(N k_B T)
# and the excess heat capacity c = C_V,ex/(N k_B) (from energy fluctuations)
# as functions of Γ = Z²e²/(a k_B T), a = ion-sphere radius.
#
# Units: lengths in a, energies in Z²e²/a, so that β = Γ.
#
# Usage (from the package folder):
#   julia --project=tools tools/ocp_liquid_mc.jl [N=250] [sweeps=20000] > ocp_mc.tsv
#
# The Ewald code is validated on the perfect bcc lattice (Madelung energy).

using SpecialFunctions: erfc
using Random, Printf

struct OCPBox
    N::Int
    L::Float64
    V::Float64
    alpha::Float64
    rc::Float64
    nmax::Int
    kn::Matrix{Int}            # 3 × M integer wave vectors (half space)
    Ak::Vector{Float64}        # 4π e^{-k²/4α²} / (V k²)
    Econst::Float64            # self + background terms
end

function OCPBox(N; real_cut = 3.6, k_tol = 1e-6)
    V = 4π / 3 * N
    L = cbrt(V)
    rc = L / 2
    alpha = real_cut / rc
    kmax = 2alpha * sqrt(-log(k_tol))
    nmax = ceil(Int, kmax * L / (2π))
    kn = Int[]
    Ak = Float64[]
    for nx in 0:nmax, ny in -nmax:nmax, nz in -nmax:nmax
        (nx > 0 || (nx == 0 && ny > 0) || (nx == 0 && ny == 0 && nz > 0)) || continue
        n2 = nx^2 + ny^2 + nz^2
        n2 <= nmax^2 || continue
        k2 = (2π / L)^2 * n2
        push!(kn, nx, ny, nz)
        push!(Ak, 4π * exp(-k2 / (4alpha^2)) / (V * k2))
    end
    Econst = -N * alpha / sqrt(π) - π * N^2 / (2V * alpha^2)
    return OCPBox(N, L, V, alpha, rc, nmax, reshape(kn, 3, :), Ak, Econst)
end

# e^{i 2π n x / L} for n = -nmax..nmax, stored at index n + nmax + 1
function phase_table!(t, x, L, nmax)
    e1 = cis(2π * x / L)
    t[nmax+1] = 1
    for n in 1:nmax
        t[nmax+1+n] = t[nmax+n] * e1
        t[nmax+1-n] = conj(t[nmax+1+n])
    end
    return t
end

mutable struct OCPState
    box::OCPBox
    r::Matrix{Float64}             # 3 × N
    eik::Matrix{ComplexF64}        # M × N, e^{ik·r_i}
    rho::Vector{ComplexF64}        # M
    E::Float64
    tx::Vector{ComplexF64}; ty::Vector{ComplexF64}; tz::Vector{ComplexF64}
    newe::Vector{ComplexF64}
end

function particle_phases!(out, b::OCPBox, x, y, z, tx, ty, tz)
    phase_table!(tx, x, b.L, b.nmax); phase_table!(ty, y, b.L, b.nmax); phase_table!(tz, z, b.L, b.nmax)
    o = b.nmax + 1
    @inbounds for m in axes(b.kn, 2)
        out[m] = tx[o+b.kn[1, m]] * ty[o+b.kn[2, m]] * tz[o+b.kn[3, m]]
    end
    return out
end

@inline function minimg(d, L)
    d -= L * round(d / L)
    return d
end

function pair_real(b::OCPBox, r, i, x, y, z)
    s = 0.0
    @inbounds for j in axes(r, 2)
        j == i && continue
        dx = minimg(x - r[1, j], b.L); dy = minimg(y - r[2, j], b.L); dz = minimg(z - r[3, j], b.L)
        d = sqrt(dx^2 + dy^2 + dz^2)
        d < b.rc && (s += erfc(b.alpha * d) / d)
    end
    return s
end

function total_energy(b::OCPBox, r, rho)
    Er = 0.0
    for i in axes(r, 2)
        Er += pair_real(b, r, i, r[1, i], r[2, i], r[3, i])
    end
    Ek = sum(b.Ak[m] * abs2(rho[m]) for m in eachindex(rho))
    return Er / 2 + Ek + b.Econst
end

function OCPState(b::OCPBox, r)
    M = size(b.kn, 2)
    eik = zeros(ComplexF64, M, b.N)
    tx = zeros(ComplexF64, 2b.nmax + 1); ty = similar(tx); tz = similar(tx)
    for i in 1:b.N
        particle_phases!(view(eik, :, i), b, r[1, i], r[2, i], r[3, i], tx, ty, tz)
    end
    rho = vec(sum(eik; dims = 2))
    return OCPState(b, copy(r), eik, rho, total_energy(b, r, rho), tx, ty, tz, zeros(ComplexF64, M))
end

function try_move!(s::OCPState, i, delta, Gamma, rng)
    b = s.box
    x0, y0, z0 = s.r[1, i], s.r[2, i], s.r[3, i]
    x = mod(x0 + delta * (rand(rng) - 0.5), b.L)
    y = mod(y0 + delta * (rand(rng) - 0.5), b.L)
    z = mod(z0 + delta * (rand(rng) - 0.5), b.L)
    dE = pair_real(b, s.r, i, x, y, z) - pair_real(b, s.r, i, x0, y0, z0)
    particle_phases!(s.newe, b, x, y, z, s.tx, s.ty, s.tz)
    @inbounds for m in eachindex(s.rho)
        d = s.newe[m] - s.eik[m, i]
        dE += b.Ak[m] * (2 * real(conj(s.rho[m]) * d) + abs2(d))
    end
    if dE <= 0 || rand(rng) < exp(-Gamma * dE)
        @inbounds for m in eachindex(s.rho)
            s.rho[m] += s.newe[m] - s.eik[m, i]
            s.eik[m, i] = s.newe[m]
        end
        s.r[1, i] = x; s.r[2, i] = y; s.r[3, i] = z
        s.E += dE
        return true
    end
    return false
end

function bcc_positions(N, L)
    m = round(Int, cbrt(N / 2))
    2m^3 == N || error("N = $N is not 2m³")
    c = L / m
    r = zeros(3, N); k = 0
    for i in 0:m-1, j in 0:m-1, l in 0:m-1, s in 0:1
        k += 1
        r[:, k] .= c .* (i + s / 2, j + s / 2, l + s / 2)
    end
    return r
end

"""Run one Γ; returns (u, σ_u, c, σ_c, acceptance, delta)."""
function run_gamma(Gamma; N = 250, sweeps = 20000, equil = 3000, seed = 1, block = 500)
    rng = MersenneTwister(seed)
    b = OCPBox(N)
    s = OCPState(b, b.L .* rand(rng, 3, N))
    delta = min(b.L, 2.0 / sqrt(Gamma))
    acc = 0
    for sw in 1:equil
        acc = 0
        for i in 1:N
            acc += try_move!(s, rand(rng, 1:N), delta, Gamma, rng)
        end
        f = acc / N
        delta = clamp(delta * (f > 0.4 ? 1.05 : 0.95), 1e-3, b.L)
    end
    s.E = total_energy(b, s.r, s.rho)      # remove accumulated round-off
    Es = Vector{Float64}(undef, sweeps)
    acc = 0
    for sw in 1:sweeps
        for i in 1:N
            acc += try_move!(s, rand(rng, 1:N), delta, Gamma, rng)
        end
        Es[sw] = s.E
    end
    drift = abs(total_energy(b, s.r, s.rho) - s.E)
    drift > 1e-6 * abs(s.E) && @warn "energy drift $drift at Γ = $Gamma"
    # blocks: means of u and of (βE - <βE>)² for the fluctuation formula
    nb = sweeps ÷ block
    bu = [Gamma * sum(Es[(k-1)*block+1:k*block]) / block / N for k in 1:nb]
    mE = sum(Es) / sweeps
    bc = [Gamma^2 * sum((Es[(k-1)*block+1:k*block] .- mE) .^ 2) / block / N for k in 1:nb]
    mean(v) = sum(v) / length(v)
    sem(v) = sqrt(sum((v .- mean(v)) .^ 2) / (length(v) - 1) / length(v))
    return mean(bu), sem(bu), mean(bc), sem(bc), acc / (sweeps * N), delta
end

function madelung_check(N = 250)
    b = OCPBox(N)
    s = OCPState(b, bcc_positions(N, b.L))
    return s.E / N
end

if abspath(PROGRAM_FILE) == @__FILE__
    N = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 250
    sweeps = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 20000
    gammas = length(ARGS) >= 3 ? parse.(Float64, split(ARGS[3], ',')) :
             [0.5, 1, 2, 5, 10, 20, 40, 70, 100, 140, 175, 200]
    @printf("# bcc Madelung check (N = %d): E/N = %.9f (exact -0.895929256)\n", N, madelung_check(N))
    println("# Gamma\tu_ex\tsigma_u\tc_ex\tsigma_c\tacceptance\tdelta")
    for (k, G) in enumerate(gammas)
        t = @elapsed res = run_gamma(G; N, sweeps, seed = 1000 + k)
        @printf("%g\t%.6f\t%.6f\t%.5f\t%.5f\t%.3f\t%.4f\n", G, res...)
        @printf(stderr, "Γ = %g done in %.0f s\n", G, t)
        flush(stdout)
    end
end
