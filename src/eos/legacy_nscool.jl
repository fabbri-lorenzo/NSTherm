# Reader for the EOS tables distributed with NSCool (D. Page).
#
# Format (e.g. EOS/APR_EOS_Cat.dat): first line "Itext Imax Icore", then text
# lines, then Imax numeric rows ordered by decreasing density. The first Icore
# rows are core rows with 17 columns
#   Rho Press nbar Ye Ymu Yn Yp Yla Ysm Ys0 Ysp mstp mstn mstla mstsm msts0 mstsp
# and the remaining rows are crust rows with 6 columns
#   Rho Press nbar A_cell A_ion Z
# Units: g/cm^3, dyn/cm^2, fm^-3. Fortran "D" exponents are accepted.
#
# Only the file format is reproduced here; no NSCool code is used.

const LEGACY_CORE_KEYS = (:Ye, :Ymu, :Yn, :Yp, :Ylam, :Ysm, :Ys0, :Ysp,
                          :mstp, :mstn, :mstlam, :mstsm, :msts0, :mstsp)

"""
    read_nscool_eos(path; name = basename(path), crust_mstn = nothing) -> EOSTable

Read an NSCool-format EOS table (core and crust in one file).

Composition keys of the returned table:
`Ye, Ymu, Yn, Yp, Ylam, Ysm, Ys0, Ysp` (number per baryon),
`mstp, mstn, mstlam, mstsm, msts0, mstsp` (Landau effective-mass ratios),
`A_cell, A_ion, Z` (zero in the core).

In crust rows: `Ye = Z/A_cell`, `Yn = (A_cell − A_ion)/A_cell` is the fraction
of baryons in unbound (dripped) neutrons, `Yp = 0`, and effective-mass ratios
are set to 1, except the dripped-neutron one if `crust_mstn` is given: a
function of the dripped-neutron Fermi wave number k_Fn = (3π² Yn n_b)^{1/3}
(fm⁻¹), e.g. [`nscool_crust_mstn`](@ref) for NSCool's default (`EMNCR = 5`).
Rows with `A_cell > A_ion` are `INNER_CRUST`, the others `OUTER_CRUST`.
"""
function read_nscool_eos(path::AbstractString; name::AbstractString = basename(path),
                         crust_mstn = nothing)
    lines = readlines(path)
    isempty(lines) && error("empty EOS file: $path")
    hdr = split(lines[1])
    length(hdr) >= 3 || error("cannot read 'Itext Imax Icore' header in $path")
    itext = parse(Int, hdr[1])
    imax = parse(Int, hdr[2])
    icore = parse(Int, hdr[3])
    # As a Fortran list-directed read: data start after the header line and
    # Itext text lines; each record supplies its leading numbers, and anything
    # after them on the line (comments) is ignored.
    first = 2 + itext
    length(lines) >= first + imax - 1 || error("$path ends before its $imax data rows")
    rows = Vector{Vector{Float64}}(undef, imax)
    for i in 1:imax
        lineno = first + i - 1
        vals = Float64[]
        for t in split(lines[lineno])
            v = tryparse(Float64, replace(t, r"[dD]" => "e"))
            v === nothing && break
            push!(vals, v)
        end
        need = i <= icore ? 17 : 6
        length(vals) >= need ||
            error("line $lineno of $path has $(length(vals)) leading numbers, expected $need")
        rows[i] = vals
    end

    n = imax
    rho = [r[1] for r in rows]
    P = [r[2] for r in rows]
    nb = [per_fm3_to_per_cm3(r[3]) for r in rows]
    region = Vector{Region}(undef, n)
    comp = Vector{NamedTuple{(LEGACY_CORE_KEYS..., :A_cell, :A_ion, :Z),NTuple{17,Float64}}}(undef, n)
    for i in 1:n
        r = rows[i]
        if i <= icore
            region[i] = CORE
            comp[i] = NamedTuple{(LEGACY_CORE_KEYS..., :A_cell, :A_ion, :Z)}(
                (r[4:17]..., 0.0, 0.0, 0.0))
        else
            Acell, Aion, Z = r[4], r[5], r[6]
            region[i] = Acell > Aion * (1 + 1e-6) ? INNER_CRUST : OUTER_CRUST
            Yn = (Acell - Aion) / Acell
            mn = (crust_mstn === nothing || Yn <= 0) ? 1.0 :
                 Float64(crust_mstn(cbrt(3π^2 * Yn * r[3])))
            comp[i] = NamedTuple{(LEGACY_CORE_KEYS..., :A_cell, :A_ion, :Z)}(
                (Z / Acell, 0.0, Yn, 0.0, 0.0, 0.0, 0.0, 0.0,
                 1.0, mn, 1.0, 1.0, 1.0, 1.0, Acell, Aion, Z))
        end
    end
    return EOSTable(rho, P, nb; region = region, comp = comp, name = name,
                    source = abspath(path))
end

"""
    nscool_crust_mstn(kFn) = min(1, 1.09 − 0.11 k_Fn)

Effective-mass ratio of the dripped neutrons used by NSCool by default
(`EMNCR = 5`, function `mstn_pref`), k_Fn in fm⁻¹.
"""
nscool_crust_mstn(kFn) = min(1.0, 1.09 - 0.11 * kFn)
