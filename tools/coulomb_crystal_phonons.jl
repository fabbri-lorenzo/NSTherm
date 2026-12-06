# Phonons of the body-centred-cubic one-component Coulomb crystal (point ions
# of charge Ze and mass M in a rigid uniform neutralizing background) in the
# harmonic approximation, and the resulting heat capacity per ion
#
#     C_V/(N k_B) = 3 ⟨ (x/2)² / sinh²(x/2) ⟩,   x = ħω/(k_B T) = (ω/ω_p)/t,
#
# averaged over the Brillouin zone and the three branches, t = T/T_p,
# T_p = ħω_p/k_B, ω_p² = 4π n Z²e²/M.
#
# Dynamical matrix (units ω_p = 1, ion-sphere radius a = 1):
#     D(k) = (1/3) I − S(k),   S(k) = Σ_{l≠0} ∂∂φ(R_l) cos(k·R_l),
# where (1/3) I is the on-site force constant (ions plus background at a site,
# trace = ω_p²) and S is evaluated by Ewald summation (φ = Z²e²/r split into
# erfc and erf parts; the k + G = 0 term is the macroscopic field). Checks:
# Kohn sum rule tr D(k) = 1 for every k, D(k → 0) = k̂k̂ (plasma mode and two
# acoustic modes), Madelung constant.
#
# Usage (from the package folder):
#   julia --project=tools tools/coulomb_crystal_phonons.jl
# writes src/physics/coulomb_crystal_table.jl.

using SpecialFunctions: erfc
using LinearAlgebra, Printf

const NION = 3 / (4π)                     # ion density, a = 1
const CUBE = cbrt(2 / NION)               # conventional bcc cube side
const Q2 = 1 / (4π * NION)                # Z²e²/M with ω_p = 1, M = 1
const ETA = 1.0                           # Ewald splitting parameter [1/a]

const A_PRIM = CUBE / 2 .* [-1 1 1; 1 -1 1; 1 1 -1]'      # columns: primitive vectors
const B_PRIM = 2π / CUBE .* [0 1 1; 1 0 1; 1 1 0]'        # columns: reciprocal vectors

function lattice_vectors(Rmax)
    m = ceil(Int, Rmax / (CUBE / 2)) + 1
    v = Vector{SVector3}()
    for i in -m:m, j in -m:m, l in -m:m
        R = A_PRIM * [i, j, l]
        r = norm(R)
        0 < r <= Rmax && push!(v, (R[1], R[2], R[3]))
    end
    return v
end
function recip_vectors(Gmax)
    m = ceil(Int, Gmax / (2π / CUBE)) + 2
    v = Vector{SVector3}()
    for i in -m:m, j in -m:m, l in -m:m
        G = B_PRIM * [i, j, l]
        norm(G) <= Gmax && push!(v, (G[1], G[2], G[3]))
    end
    return v
end
const SVector3 = NTuple{3,Float64}

# ∂α∂β [Q2 erfc(ηr)/r] at R
function tensor_short(R)
    r = sqrt(R[1]^2 + R[2]^2 + R[3]^2)
    g = 2ETA / sqrt(π) * exp(-(ETA * r)^2)
    ec = erfc(ETA * r)
    f1 = Q2 * (-g / r - ec / r^2)                       # f'
    f2 = Q2 * (g * (2ETA^2 + 2 / r^2) + 2ec / r^3)      # f''
    T = zeros(3, 3)
    for a in 1:3, b in 1:3
        u = R[a] * R[b] / r^2
        T[a, b] = f2 * u + f1 / r * ((a == b) - u)
    end
    return T
end

const RVEC = lattice_vectors(7.0 / ETA)
const TSHORT = [tensor_short(R) for R in RVEC]
const GVEC = recip_vectors(14.0 * ETA + 6.0)      # |k| ≤ 5.4 on the centred grid
const DPHI_L0 = -Q2 * 4ETA^3 / (3 * sqrt(π))           # ∂α∂β[Q2 erf(ηr)/r] at r = 0 (× δ)

"""S(k) by Ewald summation; `k = (0,0,0)` omits the G = 0 term."""
function S_ewald(k)
    S = zeros(3, 3)
    for (R, T) in zip(RVEC, TSHORT)
        S .+= T .* cos(k[1] * R[1] + k[2] * R[2] + k[3] * R[3])
    end
    for G in GVEC
        Q = (k[1] + G[1], k[2] + G[2], k[3] + G[3])
        q2 = Q[1]^2 + Q[2]^2 + Q[3]^2
        q2 == 0 && continue
        w = exp(-q2 / (4ETA^2)) / q2           # × 4π n Q2 = ω_p² = 1
        for a in 1:3, b in 1:3
            S[a, b] -= Q[a] * Q[b] * w
        end
    end
    S .-= DPHI_L0 .* I(3)
    return S
end

dynmat(k) = Matrix(I(3)) ./ 3 .- S_ewald(k)

function madelung()
    # E/N in units Z²e²/a: Ewald energy of the lattice with background
    V = 1 / NION
    e = 0.0
    for R in RVEC
        r = sqrt(R[1]^2 + R[2]^2 + R[3]^2)
        e += erfc(ETA * r) / r / 2
    end
    for G in GVEC
        g2 = G[1]^2 + G[2]^2 + G[3]^2
        g2 == 0 && continue
        e += 2π / V * exp(-g2 / (4ETA^2)) / g2
    end
    return e - ETA / sqrt(π) - π / (V * ETA^2) / 2
end

"""ω/ω_p of the three branches on an Nk³ Monkhorst-Pack grid of the reciprocal cell."""
function frequencies(Nk)
    w = Vector{Float64}(undef, 3Nk^3)
    idx = Iterators.product(0:Nk-1, 0:Nk-1, 0:Nk-1) |> collect
    Threads.@threads for p in eachindex(idx)
        i, j, l = idx[p]
        k = B_PRIM * (([i, j, l] .+ 0.5) ./ Nk .- 0.5)        # centred cell, |k| ≤ |b₁+b₂+b₃|/2
        ev = eigvals(Symmetric(dynmat(k)))
        minimum(ev) > 0 || error("unstable mode at k = $k")
        w[3p-2:3p] .= sqrt.(ev)
    end
    return w
end

# transverse sound speeds c_s(k̂)/(ω_p a), s = 1, 2, for a unit vector n
function sound_speeds(n; eps = 1e-4)
    k = eps .* n
    ev = sort(eigvals(Symmetric(dynmat(k))))
    return sqrt(ev[1]) / eps, sqrt(ev[2]) / eps
end

# Σ_s ⟨c_s⁻³⟩ over directions (Fibonacci sphere, cubic symmetry)
function inv_cube_speed_average(npts = 4000)
    s = 0.0
    for i in 0:npts-1
        z = 1 - (2i + 1) / npts
        φ = i * π * (3 - sqrt(5))
        n = (sqrt(1 - z^2) * cos(φ), sqrt(1 - z^2) * sin(φ), z)
        c1, c2 = sound_speeds(n)
        s += c1^-3 + c2^-3
    end
    return s / npts
end

cv_quad(w, t) = 3 * sum(x -> (y = x / (2t); y < 300 ? (y / sinh(y))^2 : 0.0), w) / length(w)


# d c/d t = -(3/t) ⟨ y g'(y) ⟩, g(y) = (y/sinh y)², y = ω/(2t)
function dcv_quad(w, t)
    s = 0.0
    for x in w
        y = x / (2t)
        y < 300 || continue
        sh = sinh(y)
        gp = 2 * (y / sh) * (sh - y * cosh(y)) / sh^2
        s += y * gp
    end
    return -3 / t * s / length(w)
end

function write_table(path, w, low_coef, umom; t_lo = 0.01, t_hi = 5.0, n = 70)
    # low-T: c = A t³ (1 + B t² + C t⁴), B and C from the grid value and slope at t_lo
    r = cv_quad(w, t_lo) / (low_coef * t_lo^3) - 1
    sl0 = t_lo * dcv_quad(w, t_lo) / cv_quad(w, t_lo)
    Ct4 = ((sl0 - 3) * (1 + r) - 2r) / 2
    B = (r - Ct4) / t_lo^2
    C = Ct4 / t_lo^4
    lt = range(log(t_lo), log(t_hi); length = n)
    lc = [log(cv_quad(w, exp(x))) for x in lt]
    sl = [exp(x) * dcv_quad(w, exp(x)) / cv_quad(w, exp(x)) for x in lt]
    open(path, "w") do io
        println(io, "# GENERATED by tools/coulomb_crystal_phonons.jl — do not edit by hand.")
        println(io, "# Harmonic heat capacity of the bcc one-component Coulomb crystal,")
        println(io, "# C_V/(N k_B) as a function of t = T/T_p, from the Ewald dynamical matrix")
        println(io, "# on a $(round(Int, cbrt(length(w) ÷ 3)))³ Monkhorst-Pack grid.")
        println(io)
        @printf(io, "const BCC_U1 = %.9f      # ⟨ω⟩/ω_p\n", umom[1])
        @printf(io, "const BCC_U2 = %.9f      # ⟨ω²⟩/ω_p² (= 1/3, Kohn sum rule)\n", umom[2])
        @printf(io, "const BCC_U4 = %.9f      # ⟨ω⁴⟩/ω_p⁴\n", umom[3])
        @printf(io, "const BCC_UM1 = %.6f       # ⟨ω⁻¹⟩ω_p (grid value; converged ≈ 2.7986)\n", umom[4])
        @printf(io, "const BCC_UM2 = %.5f       # ⟨ω⁻²⟩ω_p² (grid value; converged ≈ 12.97)\n", umom[5])
        @printf(io, "const BCC_CV_LOW_A = %.8f  # C/(N k_B) → A t³ (transverse sound speeds)\n", low_coef)
        @printf(io, "const BCC_CV_LOW_B = %.6f    # A t³ (1 + B t² + C t⁴) below t_lo,\n", B)
        @printf(io, "const BCC_CV_LOW_C = %.6e    # value and slope matched at t_lo\n", C)
        @printf(io, "const BCC_CV_TLO = %.6g\n", t_lo)
        @printf(io, "const BCC_CV_THI = %.6g\n", t_hi)
        println(io, "# ln t, ln(C/N k_B), d ln C / d ln t on [ln t_lo, ln t_hi]")
        println(io, "const BCC_CV_LNT = [", join((@sprintf("%.12f", x) for x in lt), ", "), "]")
        println(io, "const BCC_CV_LNC = [", join((@sprintf("%.12e", x) for x in lc), ", "), "]")
        println(io, "const BCC_CV_DLNC = [", join((@sprintf("%.12e", x) for x in sl), ", "), "]")
    end
    return B, C
end

if abspath(PROGRAM_FILE) == @__FILE__
    @printf("Madelung constant: %.9f\n", madelung())
    S0 = S_ewald((0.0, 0.0, 0.0))
    @printf("S(0) (Ewald, G=0 omitted) = %.12f I, off-diag max %.1e\n", S0[1, 1], maximum(abs.(S0 - S0[1, 1] * I)))
    for k in ([0.3, 0.1, 0.05], [1.0, 0.7, -0.2], [2.0, 0.0, 0.0])
        Dk = dynmat(Tuple(k))
        @printf("tr D(k=%s) - 1 = %.2e\n", k, tr(Dk) - 1)
    end
    kk = (1e-4, 2e-4, 3e-4); D0 = dynmat(kk); kh = collect(kk) ./ norm(collect(kk))
    @printf("D(k→0) - k̂k̂: max %.2e\n", maximum(abs.(D0 - kh * kh')))
    G1 = Tuple(B_PRIM * [1, 1, 1])
    @printf("periodicity: max |D(k+G) - D(k)| = %.1e\n", maximum(abs.(dynmat((0.3 + G1[1], 0.1 + G1[2], 0.05 + G1[3])) - dynmat((0.3, 0.1, 0.05)))))

    Σc3 = inv_cube_speed_average()
    low_coef = 8π^3 / 45 * Σc3                     # C/(N k) → low_coef t³
    @printf("Σ_s<c_s^-3> = %.6f, low-T: C/Nk = %.6f t^3, Debye-equivalent Θ_D/T_p = %.5f\n",
            Σc3, low_coef, cbrt(12π^4 / 5 / low_coef))

    res = Dict{Int,Vector{Float64}}()
    for Nk in (24, 48, 96, 128)
        t = @elapsed w = frequencies(Nk)
        res[Nk] = w
        u(n) = sum(w .^ n) / length(w)
        @printf("Nk=%3d (%.1f s): u1=%.7f u2=%.7f u-1=%.5f u-2=%.4f umin=%.4f umax=%.4f\n",
                Nk, t, u(1), u(2), u(-1), u(-2), minimum(w), maximum(w))
    end
    println("t      cv(24)      cv(48)       cv(128)     T^3 law")
    for t in (1e-3, 2e-3, 5e-3, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 3.0, 10.0)
        @printf("%-6g %.7e %.7e %.7e %.7e\n", t, cv_quad(res[24], t), cv_quad(res[48], t), cv_quad(res[128], t), low_coef * t^3)
    end
    w = res[128]
    um(n) = sum(w .^ n) / length(w)
    out = joinpath(@__DIR__, "..", "src", "physics", "coulomb_crystal_table.jl")
    B, C = write_table(out, w, low_coef, (um(1), um(2), um(4), um(-1), um(-2)))
    @printf("wrote %s (B = %.3f, C = %.4e)\n", out, B, C)
end
