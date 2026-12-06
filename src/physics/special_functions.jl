# Special functions used by the microphysics fits. Generic in the number type
# (ForwardDiff dual numbers pass through).

const EULER_GAMMA = 0.5772156649015329

"""
    expint_e1_scaled(x)

Scaled exponential integral eˣ E₁(x) for x > 0, where
E₁(x) = ∫ₓ^∞ e^{-y}/y dy. Power series for x ≤ 1, continued fraction
(modified Lentz) for x > 1; relative accuracy ≈ 1e-15.
"""
function expint_e1_scaled(x)
    isnan(x) && return x      # let the step controller reject trial steps with NaN
    x > 0 || throw(DomainError(x, "expint_e1_scaled requires x > 0"))
    if x <= 1
        # E₁(x) = -γ - ln x - Σ_{k≥1} (-x)^k / (k k!)
        s = zero(x)
        term = one(x)            # (-x)^k / k!
        for k in 1:40
            term *= -x / k
            dk = term / k
            s += dk
            abs(dk) < 1e-17 * abs(s) && break
        end
        return exp(x) * (-EULER_GAMMA - log(x) - s)
    else
        # eˣE₁(x) = 1/(x+1- 1²/(x+3- 2²/(x+5- ...)))
        tiny = 1e-300
        b = x + 1
        c = one(x) / tiny
        d = 1 / b
        h = d
        for i in 1:500
            an = -i^2
            b += 2
            d = 1 / (an * d + b)
            c = b + an / c
            del = c * d
            h *= del
            abs(del - 1) < 1e-16 && break
        end
        return h
    end
end

"""Riemann ζ(3)."""
const ZETA3 = 1.2020569031595942
"""Riemann ζ(5)."""
const ZETA5 = 1.0369277551433699
