# Piecewise-cubic Hermite interpolation, and Gauss–Legendre quadrature (end of
# file).
#
# Two ways of choosing the node derivatives:
# - SteffenInterpolant: M. Steffen, "A simple method for monotonic
#   interpolation in one dimension", A&A 239, 443 (1990). C¹, preserves
#   monotonicity, no overshoot.
# - HermiteInterpolant: derivatives supplied by the caller (e.g. known exactly
#   from thermodynamics), optionally limited with the Fritsch-Carlson
#   condition to preserve monotonicity.
# Evaluation is generic in the number type of the query point, so ForwardDiff
# dual numbers pass through.

"""
    CubicHermiteInterpolant

Piecewise-cubic Hermite interpolant with node values `y` and derivatives `d`.
Call it as `itp(xq)`. Outside `[x[1], x[end]]` it extrapolates linearly with
the end slopes. Build it with [`SteffenInterpolant`](@ref) or
[`HermiteInterpolant`](@ref).
"""
struct CubicHermiteInterpolant{T}
    x::Vector{T}
    y::Vector{T}
    d::Vector{T}   # derivatives at the nodes
end

"""
    HermiteInterpolant(x, y, d; monotone = true)

Cubic Hermite interpolant with given node derivatives `d`. With
`monotone = true`, derivatives are limited where needed (Fritsch & Carlson,
SIAM J. Numer. Anal. 17, 238 (1980)) so that monotone data give a monotone
interpolant; elsewhere the supplied derivatives are used unchanged.
"""
function HermiteInterpolant(x::AbstractVector, y::AbstractVector, d::AbstractVector;
                            monotone::Bool = true)
    n = length(x)
    (length(y) == n && length(d) == n) || throw(ArgumentError("x, y, d must have the same length"))
    T = promote_type(float(eltype(x)), float(eltype(y)), float(eltype(d)))
    xv, yv, dv = collect(T, x), collect(T, y), collect(T, d)
    all(diff(xv) .> 0) || throw(ArgumentError("x must be strictly increasing"))
    if monotone
        for i in 1:n-1
            s = (yv[i+1] - yv[i]) / (xv[i+1] - xv[i])
            if s == 0
                dv[i] = zero(T); dv[i+1] = zero(T)
                continue
            end
            sign(dv[i]) == -sign(s) && (dv[i] = zero(T))
            sign(dv[i+1]) == -sign(s) && (dv[i+1] = zero(T))
            α, β = dv[i] / s, dv[i+1] / s
            r = α^2 + β^2
            if r > 9
                τ = 3 / sqrt(r)
                dv[i] = τ * α * s
                dv[i+1] = τ * β * s
            end
        end
    end
    return CubicHermiteInterpolant{T}(xv, yv, dv)
end

"""
    SteffenInterpolant(x, y)

Monotone C¹ cubic interpolant of the data `(x, y)` (Steffen 1990), with `x`
strictly increasing.
"""
function SteffenInterpolant end

function SteffenInterpolant(x::AbstractVector, y::AbstractVector)
    n = length(x)
    n == length(y) || throw(ArgumentError("x and y must have the same length"))
    n >= 2 || throw(ArgumentError("need at least two points"))
    T = promote_type(float(eltype(x)), float(eltype(y)))
    xv = collect(T, x)
    yv = collect(T, y)
    all(diff(xv) .> 0) || throw(ArgumentError("x must be strictly increasing"))
    h = diff(xv)
    s = diff(yv) ./ h
    d = similar(yv)
    if n == 2
        d .= s[1]
        return CubicHermiteInterpolant{T}(xv, yv, d)
    end
    for i in 2:n-1
        p = (s[i-1] * h[i] + s[i] * h[i-1]) / (h[i-1] + h[i])
        d[i] = (sign(s[i-1]) + sign(s[i])) * min(abs(s[i-1]), abs(s[i]), abs(p) / 2)
    end
    # End points (Steffen eqs. 26-27)
    p1 = s[1] * (1 + h[1] / (h[1] + h[2])) - s[2] * h[1] / (h[1] + h[2])
    d[1] = sign(p1) != sign(s[1]) ? zero(T) : (abs(p1) > 2abs(s[1]) ? 2s[1] : p1)
    pn = s[n-1] * (1 + h[n-1] / (h[n-1] + h[n-2])) - s[n-2] * h[n-1] / (h[n-1] + h[n-2])
    d[n] = sign(pn) != sign(s[n-1]) ? zero(T) : (abs(pn) > 2abs(s[n-1]) ? 2s[n-1] : pn)
    return CubicHermiteInterpolant{T}(xv, yv, d)
end

@inline function _bracket(x::AbstractVector, xq)
    # index i such that x[i] <= xq < x[i+1], clamped to 1:n-1
    n = length(x)
    i = searchsortedlast(x, xq)
    return clamp(i, 1, n - 1)
end

function (itp::CubicHermiteInterpolant)(xq)
    x, y, d = itp.x, itp.y, itp.d
    n = length(x)
    if xq <= x[1]
        return y[1] + d[1] * (xq - x[1])
    elseif xq >= x[n]
        return y[n] + d[n] * (xq - x[n])
    end
    i = _bracket(x, xq)
    h = x[i+1] - x[i]
    s = (y[i+1] - y[i]) / h
    t = xq - x[i]
    a = (d[i] + d[i+1] - 2s) / h^2
    b = (3s - 2d[i] - d[i+1]) / h
    return y[i] + t * (d[i] + t * (b + t * a))
end

"""
    derivative(itp::CubicHermiteInterpolant, xq)

First derivative of the interpolant at `xq`.
"""
function derivative(itp::CubicHermiteInterpolant, xq)
    x, y, d = itp.x, itp.y, itp.d
    n = length(x)
    xq <= x[1] && return d[1] + zero(xq)
    xq >= x[n] && return d[n] + zero(xq)
    i = _bracket(x, xq)
    h = x[i+1] - x[i]
    s = (y[i+1] - y[i]) / h
    t = xq - x[i]
    a = (d[i] + d[i+1] - 2s) / h^2
    b = (3s - 2d[i] - d[i+1]) / h
    return d[i] + t * (2b + 3a * t)
end

"""
    gauss_legendre(n) -> (x, w)

Nodes `x` (in decreasing order) and weights `w` of the `n`-point
Gauss–Legendre rule on [−1, 1], by Newton iteration on the Legendre
polynomial P_n from the asymptotic initial guesses (accurate to rounding for
any n). The one quadrature rule of the package.
"""
function gauss_legendre(n::Integer)
    n >= 1 || throw(ArgumentError("n must be at least 1"))
    x = zeros(n); w = zeros(n)
    for i in 1:n
        t = cos(π * (i - 0.25) / (n + 0.5))
        for _ in 1:100
            p0, p1 = 1.0, t
            for k in 2:n
                p0, p1 = p1, ((2k - 1) * t * p1 - (k - 1) * p0) / k
            end
            dp = n * (t * p1 - p0) / (t^2 - 1)
            dt = p1 / dp
            t -= dt
            abs(dt) < 1e-15 && break
        end
        p0, p1 = 1.0, t
        for k in 2:n
            p0, p1 = p1, ((2k - 1) * t * p1 - (k - 1) * p0) / k
        end
        dp = n * (t * p1 - p0) / (t^2 - 1)
        x[i] = t
        w[i] = 2 / ((1 - t^2) * dp^2)
    end
    return x, w
end
