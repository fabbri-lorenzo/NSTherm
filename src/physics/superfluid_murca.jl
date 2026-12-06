# Reduction factors of the modified Urca process by proton superfluidity A
# combined with neutron superfluidity A, B or C: Gusakov, A&A 389, 702 (2002),
# Appendix, Eqs. A1-A20 and Eq. 51; coefficients in superfluid_murca_tables.jl.
#
# Arguments: v1 = v_n, v2 = v_p (gap parameters of Yakovlev et al. 2001,
# Eq. 186/188: v_B is the minimum, v_C the maximum of the anisotropic gap).
# Polar coordinates v1 = v sin φ, v2 = v cos φ. Regions (Gusakov Fig. 1):
#   IV: v < 5;  I: v1 > v2;  II: v2/3 ≤ v1 ≤ v2;  III: v1 < v2/3.
# I-III: R = exp(−A v²/(1 + B v²)^C) (A1);  IV: R = C exp(−A/B) (A2).
# Beyond the largest v of the fits (Gusakov Table 6) ln R is continued
# linearly in v with slope −2 (the fits are not reliable there and R is
# negligible; Gusakov recommends setting it to zero).

include("superfluid_murca_tables.jl")

const PHI3 = 0.321750554            # atan(1/3), boundary between regions II and III

@inline _gus_polar(v1, v2) = (sqrt(v1^2 + v2^2), atan(v1, v2))
@inline function _gus_region(v, φ)
    v < 5 && return 4
    φ > π / 4 && return 1
    φ >= PHI3 && return 2
    return 3
end
@inline _gus_R123(A, B, C, v) = exp(-A * v^2 / (1 + B * v^2)^C)

# common form of region III (Eq. A9)
@inline function _gus_A9(p, φ)
    A = p[12] * (1 + p[15] * φ^2 + p[16] * φ^3 + p[17] * φ^4) / (1 + p[13] * φ^2 + p[14] * φ^3)
    B = p[11] + p[7] / (1 + p[8] * φ^2 + p[9] * φ^3 + p[10] * φ^4)
    C = p[1] * (1 + p[4] * φ^2 + p[5] * φ^3 + p[6] * φ^4) / (1 + p[2] * φ^2 + p[3] * φ^3)
    return A, B, C
end

# --- R^n_AA (Table 1, Eqs. A3-A6) -------------------------------------------
function _gus_AA_n(v1, v2)
    v, φ = _gus_polar(v1, v2)
    reg = _gus_region(v, φ)
    p = GUS_AA_N[reg]
    if reg == 1
        t = cos(φ)^2; y = sin(φ + p[15])^2; z = cos(φ + p[14])^2
        A = p[1] + p[2] * t^2 + p[4] / (1 + p[3] * t) - p[5] * t
        B = p[6] + p[7] * t^2 + p[9] / (1 + p[8] * t) - p[10] * t
        C = p[11] - p[12] / (y * (1 + p[13] * z^2)^3)
    elseif reg == 2
        z = cos(φ)^2; t = cos(φ + p[8])^2; q = sin(p[9] * φ + p[10])^2; y = sin(φ + 3π / 4)^2
        A = p[1] + p[2] * z^2 + p[4] / (1 + p[3] * z) + p[5] * z
        B = p[6] - p[7] * q / (1 + p[11] * t^2) + p[12] * q * t^2
        C = p[13] + p[14] * y^3 + p[16] * y^3 / (1 + p[15] * z^2) - p[17] * y^2
    elseif reg == 3
        t = sin(2π * φ / PHI3)^2; y = sin(φ)^2
        A = p[4] + p[1] * y / (1 + p[2] * y + p[3] * y^2) + p[5] * y + p[6] * y * t
        B = p[10] + p[7] * y / (1 + p[8] * y + p[9] * y^2) + p[11] * y + p[12] * y * t
        C = p[16] + p[13] * y / (1 + p[14] * y + p[15] * y^2) + p[17] * y + p[18] * y * t
    else
        A = p[1] * v1^2 + p[2] * v2^2 + p[3] * v1^2 * v2^2 + p[4] * v1^6 + p[5] * v2^6
        B = 1 + p[6] * v1^2 + p[7] * v2^2 + p[8] * v1^4
        C = 1 + p[9] * v2^4
        return C * exp(-A / B)
    end
    return _gus_R123(A, B, C, v)
end

# --- R^n_AB (Table 2, Eqs. A7-A10) -------------------------------------------
function _gus_AB_n(v1, v2)
    v, φ = _gus_polar(v1, v2)
    reg = _gus_region(v, φ)
    p = GUS_AB_N[reg]
    if reg == 1
        y = sin(φ + p[15])^2; t = cos(φ)^2; z = cos(φ + p[14])^2
        A = p[1] + p[2] * t^2 + p[4] / (1 + p[3] * t) - p[5] * t
        B = p[6] + p[7] * t^2 + p[9] * t / (1 + p[8] * t^2) - p[10] * t
        C = p[11] - p[12] / (y * (1 + p[13] * z^2)^3)
    elseif reg == 2
        z = cos(φ)^2
        A = p[1] + p[2] * z^2 + p[4] / (1 + p[3] * z) + p[5] * z
        B = 0.035 + zero(z)
        C = p[6] + p[7] * z^2 + p[9] / (1 + p[8] * z) + p[10] * z
    elseif reg == 3
        A, B, C = _gus_A9(p, φ)
    else
        A = p[1] * v1^2 + p[2] * v2^2 + p[3] * v1^2 * v2^2 + p[4] * v1^6
        B = sqrt(1 + p[6] * v1^2 + p[7] * v2^2 + p[5] * v1^8 + p[8] * v1^6)
        C = 1 + p[9] * v2^4
        return C * exp(-A / B)
    end
    return _gus_R123(A, B, C, v)
end

# --- R^p_AB (Table 3, Eqs. A11-A13) ------------------------------------------
function _gus_AB_p(v1, v2)
    v, φ = _gus_polar(v1, v2)
    reg = _gus_region(v, φ)
    p = GUS_AB_P[reg]
    if reg == 1
        y = sin(φ + p[15])^2; t = cos(φ)^2
        A = p[1] + p[2] * φ + p[4] * φ / (1 + p[3] * t * φ)^2 + p[5] * t * φ^2
        B = p[6] + p[7] * φ + p[9] * φ / (1 + p[8] * t * φ + p[10] * y * t)^2 + p[11] * φ^2
        C = p[12] - p[13] * t + p[16] / (1 + p[14] * t^2)^2 + p[17] * t * φ
    elseif reg == 2
        z = cos(φ)^2
        A = p[1] + p[2] * z^2 + p[4] / (1 + p[3] * z) + p[5] * φ
        B = p[6] + p[7] * z^2 + p[8] / (1 + p[9] * z) + p[10] * φ
        C = p[11] - p[12] * φ^2 + p[13] * φ^2 / (1 + p[14] * z) + p[15] * φ
    elseif reg == 3
        A, B, C = _gus_A9(p, φ)
    else
        A = p[1] * v2^2 + p[2] * v1^2 + p[3] * v1^2 * v2^2 + p[4] * v2^6 + p[5] * v1^6
        B = 1 + p[6] * v2^2 + p[7] * v1^2 + p[8] * v2^4
        C = 1 + p[9] * v1^4
        return C * exp(-A / B)
    end
    return _gus_R123(A, B, C, v)
end

# --- R^n_AC (Table 4, Eqs. A14-A16) ------------------------------------------
function _gus_AC_n(v1, v2)
    v, φ = _gus_polar(v1, v2)
    reg = _gus_region(v, φ)
    p = GUS_AC_N[reg]
    if reg == 1
        t = cos(φ)^2; z = cos(φ + p[14])^2; q = sin(φ + p[16])^2; s = sin(φ + p[15])^2
        A = p[1] + p[2] * t^2 + p[4] / (1 + p[3] * t) - p[5] * t
        B = p[6] + p[7] * t^2 + p[9] * t / (1 + p[8] * t * q)^2 - p[10] * t
        C = p[11] - p[12] / (s * (1 + p[13] * z^2)^3) + p[17] * s^2
    elseif reg == 2
        z = cos(φ)^2; tb = cos(φ + p[8])^2; qb = sin(p[9] * φ + p[10])^2
        tc = cos(φ + p[15])^2; qc = sin(p[16] * φ + p[17])^2
        A = p[1] + p[2] * z^2 + p[4] / (1 + p[3] * z) + p[5] * z
        B = p[6] - p[7] * qb / (1 + p[11] * tb^2) + p[12] * qb * tb^2
        C = p[13] - p[14] * qc / (1 + p[18] * tc^2) + p[19] * qc * tc^2
    elseif reg == 3
        A, B, C = _gus_A9(p, φ)
    else
        A = p[1] * v1^2 + p[2] * v2^2 + p[3] * v1^2 * v2^2 + p[4] * v1^6
        B = sqrt(1 + p[6] * v1^2 + p[7] * v2^2 + p[5] * v1^8 + p[8] * v1^6)
        C = 1 + p[9] * v2^4 + p[10] * v2^2 + p[11] * v1^2 * v2^2
        return C * exp(-A / B)
    end
    return _gus_R123(A, B, C, v)
end

# --- R^p_AC (Table 5, Eqs. A17-A20; Eq. 51 for v1 ≥ 25) ----------------------
function _gus_AC_p(v1, v2)
    if v1 >= 25
        q1, q2, q3, q4, q5 = 0.289297, 0.152895, 0.228536, 2.250496, 3.885153e-3
        return exp(q4 - q1 * v2^2 / (1 + q2 * v2^2 + q5 * v2^4)^q3) / v1^2
    end
    v, φ = _gus_polar(v1, v2)
    reg = _gus_region(v, φ)
    p = GUS_AC_P[reg]
    if reg == 1
        q = sin(φ + p[15])^2; s = sin(φ + p[16])^2; t = cos(φ)^2; z = cos(φ + p[14])^2
        A = p[1] + p[2] * t^2 + p[4] * t / (1 + p[3] * t^2) - p[5] * t
        B = p[6] + p[7] * t * q + p[9] * t / (1 + p[8] * t * q)^2 - p[10] * t
        C = p[11] - p[12] * t / (s * (1 + p[13] * z^2)^3) + p[17] * s * t
    elseif reg == 2
        z = cos(φ)^2
        A = p[1] + p[2] * z^2 + p[4] / (1 + p[3] * z) + p[5] * φ
        B = p[6] + p[7] * z^2 + p[8] / (1 + p[9] * z) + p[10] * φ
        C = p[11] + p[12] * z^2 + p[13] / (1 + p[14] * z) + p[15] * φ
    elseif reg == 3
        t = sin(2π * φ / PHI3)^2; z = cos(φ)^2
        A = p[1] + p[2] * φ * z + p[4] / (1 + p[3] * z) + p[5] * φ
        B = p[6] + p[7] * φ * t + p[8] * z / (1 + p[9] * z^2) + p[10] * φ
        C = p[11] + p[12] * φ * z + p[14] / (1 + p[13] * z) + p[15] * φ
    else
        A = p[1] * v2^2 + p[2] * v1^2 + p[3] * v2^2 * v1^2 + p[4] * v2^6
        B = sqrt(1 + p[6] * v2^2 + p[7] * v1^2 + p[5] * v2^8 + p[8] * v2^6)
        C = 1 + p[9] * v1^4 + p[10] * v1^2 + p[11] * v2^2 * v1^2
        return C * exp(-A / B)
    end
    return _gus_R123(A, B, C, v)
end

# maximum v of the fits per region I, II, III (Gusakov Table 6)
const _GUS_VMAX = (AA_n = (20.0, 23.0, 25.0), AB_n = (15.0, 15.0, 25.0), AC_n = (19.0, 21.0, 26.0),
                   AB_p = (22.0, 13.0, 13.0), AC_p = (23.0, 16.0, 13.0))

function _gus_clamped(f, vmax3, v1, v2)
    v, φ = _gus_polar(v1, v2)
    reg = _gus_region(v, φ)
    reg == 4 && return f(v1, v2)
    vmax = vmax3[reg]
    v <= vmax && return f(v1, v2)
    s = vmax / v
    return f(v1 * s, v2 * s) * exp(-2 * (v - vmax))
end

"""
    murca_reduction_gusakov(branch, ntype, vn, vp) -> R

Superfluid reduction factor of the neutron (`branch = :n`) or proton (`:p`)
branch of the modified Urca process for neutron pairing of type `ntype`
(`:A` singlet, `:B` or `:C` triplet with m_J = 0 or |m_J| = 2) and proton
singlet pairing, gap parameters `vn`, `vp` (Gusakov 2002, Appendix; R^p_AA from
R^n_AA by symmetry, his Eq. 25).
"""
function murca_reduction_gusakov(branch::Symbol, ntype::Symbol, vn, vp)
    (vn > 0 || vp > 0) || return one(promote_type(typeof(vn), typeof(vp)))
    if branch === :n
        ntype === :A && return _gus_clamped(_gus_AA_n, _GUS_VMAX.AA_n, vn, vp)
        ntype === :B && return _gus_clamped(_gus_AB_n, _GUS_VMAX.AB_n, vn, vp)
        return _gus_clamped(_gus_AC_n, _GUS_VMAX.AC_n, vn, vp)
    else
        ntype === :A && return _gus_clamped(_gus_AA_n, _GUS_VMAX.AA_n, vp, vn)
        ntype === :B && return _gus_clamped(_gus_AB_p, _GUS_VMAX.AB_p, vn, vp)
        return _gus_clamped(_gus_AC_p, _GUS_VMAX.AC_p, vn, vp)
    end
end
