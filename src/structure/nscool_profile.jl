# Reader for the stellar-structure profiles written by NSCool's TOV program
# (e.g. TOV/Profile/Prof_APR_Cat_1.4.dat). Used to run on exactly the same
# background as NSCool in benchmarks. Only the file format is reproduced.
#
# Columns: step, radius [m], n_b [fm⁻³], ρ [g cm⁻³], P [dyn cm⁻²],
#          enclosed mass [M☉], Φ, enclosed baryon mass [M☉]
# from the centre outwards.

"""
    read_nscool_profile(path, eos; name = basename(path)) -> Structure

Build a [`Structure`](@ref) from an NSCool TOV profile. `eos` supplies the
composition and regions (interpolated in ln P with [`composition_at`](@ref)).
The proper volume and the enclosed baryon number are integrated from the
profile (r, m, n_b) with cubic interpolation; Φ is taken from the file.
"""
function read_nscool_profile(path::AbstractString, eos::EOSTable; name::AbstractString = basename(path))
    rows = Vector{Vector{Float64}}()
    for ln in readlines(path)
        toks = split(ln)
        length(toks) == 8 || continue
        vals = map(t -> tryparse(Float64, replace(t, r"[dD]" => "e")), toks)
        any(isnothing, vals) && continue
        push!(rows, Float64.(vals))
    end
    isempty(rows) && error("no profile rows found in $path")
    # Pressures and densities are printed with 5-6 significant digits: near the
    # centre several rows have the same P or ρ. Keep only rows with strictly
    # decreasing P and ρ.
    keepP = trues(length(rows))
    lastP, lastrho = Inf, Inf
    for i in eachindex(rows)
        if rows[i][5] < lastP && rows[i][4] < lastrho
            lastP, lastrho = rows[i][5], rows[i][4]
        else
            keepP[i] = false
        end
    end
    rows = rows[keepP]
    r = [x[2] * 100 for x in rows]
    nb = [per_fm3_to_per_cm3(x[3]) for x in rows]
    rho = [x[4] for x in rows]
    P = [x[5] for x in rows]
    m = [x[6] * Const.Msun for x in rows]
    phi = [x[7] for x in rows]
    issorted(r) || error("profile radii are not increasing in $path")

    # Proper volume and baryon number: ∫ 4πr² e^Λ (1, n_b) dr with Steffen
    # interpolation of the integrands in r and 4-point Gauss-Legendre per interval.
    Gc2 = Const.G / Const.c^2
    elam = [i == 1 ? 1.0 : 1 / sqrt(1 - 2Gc2 * m[i] / r[i]) for i in eachindex(r)]
    fV = 4π .* r .^ 2 .* elam
    fA = fV .* nb
    keep = vcat(true, diff(r) .> 0)          # drop repeated radii at the surface
    itV = SteffenInterpolant(r[keep], fV[keep])
    itA = SteffenInterpolant(r[keep], fA[keep])
    xg, wg = gauss_legendre(4)
    V = zeros(length(r))
    a = zeros(length(r))
    for i in 2:length(r)
        h = r[i] - r[i-1]
        sV = 0.0; sA = 0.0
        if h > 0
            for k in eachindex(xg)
                x = r[i-1] + 0.5h * (xg[k] + 1)
                sV += wg[k] * itV(x)
                sA += wg[k] * itA(x)
            end
        end
        V[i] = V[i-1] + 0.5h * sV
        a[i] = a[i-1] + 0.5h * sA
    end

    C = eltype(eos.comp)
    comp = Vector{C}(undef, length(r))
    region = Vector{Region}(undef, length(r))
    for i in eachindex(r)
        comp[i], region[i] = composition_at(eos, P[i])
    end
    ip = _EOSInterp(eos)
    h = [ip.h_of_lnP(log(p)) for p in P]
    return Structure(eos, h, P, rho, nb, r, m, a, V, phi, region, comp,
                     m[end], r[end], a[end], P[1])
end
