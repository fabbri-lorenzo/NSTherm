# Reader for CompOSE equation-of-state tables (https://compose.obspm.fr),
# cold (T = 0) neutron-star matter in beta equilibrium (one-dimensional tables).
#
# File formats (CompOSE manual, Typel et al., arXiv:1307.5715 and later
# versions):
#   eos.t, eos.nb, eos.yq : first index, last index, then one value per index
#                           (T [MeV], n_b [fm⁻³], Y_q)
#   eos.thermo : line 1: m_n, m_p [MeV], lepton flag; then per point
#                i_T i_nb i_Yq Q1..Q7 N_add [add...], with Q1 = P/n_b [MeV],
#                Q7 = e/(n_b m_n) − 1 (e = total energy density)
#   eos.compo  : i_T i_nb i_Yq I_phase N_pairs (I_i Y_i)×N_pairs
#                N_quad (I_j A_j Z_j Y_j)×N_quad
#   eos.micro  : i_T i_nb i_Yq N_qty (K value)×N_qty, K = 1000 I + J with
#                J = 40 Landau effective-mass ratio, 41 Dirac mass ratio
# Particle indices I: 0 e, 1 μ, 10 n, 11 p, 100 Λ, 110–112 Σ⁻⁰⁺, 120–121
# Ξ⁻⁰, 20–23 Δ⁻⁰⁺⁺⁺, 500–502 u d s (see `SPECIES`).

const MEV_FM3_TO_GCM3 = Const.MeV / Const.fm^3 / Const.c^2   # (MeV/c²)/fm³ → g/cm³
const MEV_FM3_TO_DYN = Const.MeV / Const.fm^3                # MeV/fm³ → dyn/cm²

const _COMPOSE_INDEX = Dict(getfield(SPECIES, s).compose => s for s in keys(SPECIES))

function _compose_grid(path)
    v = [parse(Float64, replace(t, r"[dD]" => "e")) for t in split(read(path, String))]
    imin, imax = Int(v[1]), Int(v[2])
    vals = v[3:end]
    length(vals) == imax - imin + 1 || error("$path: expected $(imax - imin + 1) values, found $(length(vals))")
    return imin, vals
end

_compose_tokens(line) = split(replace(line, r"[dD]([+-]?\d)" => s"e\1"))

"""
    read_compose(dir; name = basename(dir), mass = :landau, micro_dir = nothing,
                 crust_mstn = nothing, low_density = nothing) -> EOSTable

Read a cold, beta-equilibrated CompOSE table from the folder `dir` (files
`eos.t`, `eos.nb`, `eos.yq`, `eos.thermo`, `eos.compo`, optional `eos.micro`).

- ρ = e/c² and P from `eos.thermo` (Q7 and Q1 with the table's own m_n);
- fractions of every species of [`SPECIES`](@ref) from `eos.compo` (general
  composition keys, [`GENERAL_COMP_KEYS`](@ref)); points with a heavy nucleus
  (quadruple with A, Z > 0) are crust: `A_ion = A`, `Z = Z`, `A_cell` = baryons
  per nucleus from baryon-number conservation, inner crust if there are free
  neutrons; the core starts above the densest point with a nucleus;
- effective masses from `eos.micro`: `mass = :landau` (default) takes the
  Landau ratio (J = 40) for the octet baryons and computes it from the Dirac
  mass for the Δ isobars, m^L = (p_F² + m_D²)^{1/2}; `:landau_from_dirac`
  computes all baryons that way (as CoolAxions' `make_cmf_eos.py`); `:dirac`
  uses the Dirac ratio (J = 41). Ratios are 1 where the table has none.
- `micro_dir`: a second CompOSE folder (e.g. the `no_crust` version of the
  same model) from which effective masses are interpolated in n_b for core
  points of a table without `eos.micro`;
- `crust_mstn(kFn)`: effective-mass ratio of the free neutrons in the inner
  crust when the table gives none (e.g. [`nscool_crust_mstn`](@ref));
- `low_density`: an `EOSTable` used below the lowest density of the CompOSE
  table (e.g. [`read_nscool_crust`](@ref) for tables that stop at 10⁸ g cm⁻³),
  joined with [`splice_eos`](@ref).

Only one temperature (T = 0) and one Y_q (beta equilibrium) are supported.
"""
function read_compose(dir::AbstractString; name::AbstractString = basename(rstrip(dir, '/')),
                      mass::Symbol = :landau, micro_dir = nothing, crust_mstn = nothing,
                      low_density = nothing)
    mass in (:landau, :landau_from_dirac, :dirac) ||
        throw(ArgumentError("mass must be :landau, :landau_from_dirac or :dirac"))
    f(x) = joinpath(dir, x)
    iT0, Ts = _compose_grid(f("eos.t"))
    inb0, nbs = _compose_grid(f("eos.nb"))
    iY0, Yqs = _compose_grid(f("eos.yq"))
    length(Ts) == 1 && Ts[1] == 0 || error("$dir: only cold tables (T = 0) are supported, eos.t has $(length(Ts)) temperatures")
    length(Yqs) == 1 || error("$dir: only beta-equilibrium tables (one Y_q) are supported")

    # thermodynamics
    lines = filter(!isempty ∘ strip, readlines(f("eos.thermo")))
    hdr = _compose_tokens(lines[1])
    mn_ref = parse(Float64, hdr[1])
    thermo = Dict{Int,Tuple{Float64,Float64}}()        # i_nb => (Q1, Q7)
    for ln in lines[2:end]
        t = _compose_tokens(ln)
        parse(Int, t[1]) == iT0 && parse(Int, t[3]) == iY0 || continue
        thermo[parse(Int, t[2])] = (parse(Float64, t[4]), parse(Float64, t[10]))
    end

    # composition
    pairs = Dict{Int,Dict{Int,Float64}}()
    quads = Dict{Int,Vector{NTuple{3,Float64}}}()
    unknown = Set{Int}()
    for ln in eachline(f("eos.compo"))
        t = _compose_tokens(ln)
        isempty(t) && continue
        parse(Int, t[1]) == iT0 && parse(Int, t[3]) == iY0 || continue
        i = parse(Int, t[2])
        np = parse(Int, t[5])
        d = Dict{Int,Float64}()
        for j in 1:np
            I = parse(Int, t[4+2j]); Y = parse(Float64, t[5+2j])
            haskey(_COMPOSE_INDEX, I) ? (d[I] = Y) : (Y > 0 && push!(unknown, I))
        end
        pairs[i] = d
        k = 6 + 2np
        nq = length(t) >= k ? parse(Int, t[k]) : 0
        q = NTuple{3,Float64}[]
        for j in 1:nq
            A = parse(Float64, t[k+4j-2]); Z = parse(Float64, t[k+4j-1]); Y = parse(Float64, t[k+4j])
            (A > 0 && Z > 0) && push!(q, (A, Z, Y))
        end
        quads[i] = q
    end
    isempty(unknown) || @warn "CompOSE $(name): particle indices $(sort(collect(unknown))) are not known and were ignored"

    micro = isfile(f("eos.micro")) ? _compose_micro(f("eos.micro"), iT0, iY0) : nothing
    micro2 = micro_dir === nothing ? nothing : _compose_micro_table(micro_dir)

    idx = sort(collect(keys(thermo)))
    nb_fm = [nbs[i-inb0+1] for i in idx]
    rho = [(thermo[i][2] + 1) * nb_fm[j] * mn_ref * MEV_FM3_TO_GCM3 for (j, i) in enumerate(idx)]
    P = [thermo[i][1] * nb_fm[j] * MEV_FM3_TO_DYN for (j, i) in enumerate(idx)]
    hasnuc = [!isempty(get(quads, i, NTuple{3,Float64}[])) for i in idx]
    jlast = findlast(hasnuc)                  # densest point with a nucleus
    comps = Vector{NamedTuple{GENERAL_COMP_KEYS,NTuple{length(GENERAL_COMP_KEYS),Float64}}}(undef, length(idx))
    region = Vector{Region}(undef, length(idx))
    for (j, i) in enumerate(idx)
        d = get(pairs, i, Dict{Int,Float64}())
        Y = Dict(s => get(d, getfield(SPECIES, s).compose, 0.0) for s in keys(SPECIES))
        A_cell = A_ion = Z = 0.0
        if hasnuc[j]
            A, Zn, _ = quads[i][1]
            free = sum(Y[s] * getfield(SPECIES, s).baryon for s in keys(SPECIES))
            YA = (1 - free) / A
            YA > 0 || error("CompOSE $(name): no baryons left for the nucleus at n_b = $(nb_fm[j])")
            A_cell, A_ion, Z = 1 / YA, A, Zn
        end
        region[j] = (jlast !== nothing && j <= jlast) ? (Y[:n] > 0 ? INNER_CRUST : OUTER_CRUST) : CORE
        mst = Dict{Symbol,Float64}()
        for s in BARYONS
            info = getfield(SPECIES, s)
            kF = (6π^2 * Y[s] * nb_fm[j] / info.g)^(1 / 3) * HBARC_MEV   # MeV
            r = _mstar_from_micro(micro, i, info, kF, mass)
            if r === nothing && micro2 !== nothing && region[j] == CORE
                r = _mstar_interp(micro2, nb_fm[j], info, kF, mass)
            end
            if r === nothing && s === :n && region[j] != CORE && crust_mstn !== nothing && Y[:n] > 0
                r = Float64(crust_mstn(cbrt(3π^2 * Y[:n] * nb_fm[j])))
            end
            mst[s] = r === nothing ? 1.0 : r
        end
        vals = map(GENERAL_COMP_KEYS) do key
            key === :A_cell ? A_cell : key === :A_ion ? A_ion : key === :Z ? Z :
            startswith(String(key), "mst") ? mst[_species_of_mstkey(key)] : Y[_species_of_Ykey(key)]
        end
        comps[j] = NamedTuple{GENERAL_COMP_KEYS}(vals)
    end
    eos = EOSTable(rho, P, per_fm3_to_per_cm3.(nb_fm); region = region, comp = comps, name = name,
                   source = abspath(dir))
    _check_compose_balance(eos)
    low_density === nothing && return eos
    return splice_eos(eos, low_density)
end

const HBARC_MEV = 197.3269804

_species_of_Ykey(k::Symbol) = first(s for s in keys(SPECIES) if getfield(SPECIES, s).Ykey === k)
_species_of_mstkey(k::Symbol) = first(s for s in BARYONS if getfield(SPECIES, s).mstkey === k)

function _compose_micro(path, iT0, iY0)
    out = Dict{Int,Dict{Int,Float64}}()        # i_nb => K => value
    for ln in eachline(path)
        t = _compose_tokens(ln)
        isempty(t) && continue
        parse(Int, t[1]) == iT0 && parse(Int, t[3]) == iY0 || continue
        n = parse(Int, t[4])
        out[parse(Int, t[2])] = Dict(parse(Int, t[3+2k]) => parse(Float64, t[4+2k]) for k in 1:n)
    end
    return out
end

# effective-mass ratio of baryon `info` at point i from the micro data, or nothing
function _mstar_from_micro(micro, i, info, kF, mass)
    micro === nothing && return nothing
    d = get(micro, i, nothing)
    d === nothing && return nothing
    KL, KD = 1000 * info.compose + 40, 1000 * info.compose + 41
    m = info.mass_MeV
    if mass === :dirac
        return get(d, KD, nothing)
    elseif mass === :landau && info.g == 2 && haskey(d, KL)
        return d[KL]
    elseif haskey(d, KD)
        return sqrt(kF^2 + (d[KD] * m)^2) / m
    end
    return get(d, KL, nothing)
end

# micro data of another CompOSE folder, for interpolation in n_b
function _compose_micro_table(dir)
    iT0, _ = _compose_grid(joinpath(dir, "eos.t"))
    inb0, nbs = _compose_grid(joinpath(dir, "eos.nb"))
    iY0, _ = _compose_grid(joinpath(dir, "eos.yq"))
    micro = _compose_micro(joinpath(dir, "eos.micro"), iT0, iY0)
    idx = sort(collect(keys(micro)))
    return (nb = [nbs[i-inb0+1] for i in idx], data = [micro[i] for i in idx])
end

function _mstar_interp(tab, nb, info, kF, mass)
    (nb < tab.nb[1] || nb > tab.nb[end]) && return nothing
    j = clamp(searchsortedlast(tab.nb, nb), 1, length(tab.nb) - 1)
    w = (nb - tab.nb[j]) / (tab.nb[j+1] - tab.nb[j])
    a = _mstar_from_micro(Dict(1 => tab.data[j]), 1, info, kF, mass)
    b = _mstar_from_micro(Dict(1 => tab.data[j+1]), 1, info, kF, mass)
    (a === nothing || b === nothing) && return nothing
    return (1 - w) * a + w * b
end

# baryon number and charge of every core row
function _check_compose_balance(eos::EOSTable)
    worst_b = worst_q = 0.0
    for (c, r) in zip(eos.comp, eos.region)
        r == CORE || continue
        B = sum(fraction(c, s) * getfield(SPECIES, s).baryon for s in keys(SPECIES))
        Q = sum(fraction(c, s) * getfield(SPECIES, s).charge for s in keys(SPECIES))
        worst_b = max(worst_b, abs(B - 1)); worst_q = max(worst_q, abs(Q))
    end
    (worst_b > 1e-3 || worst_q > 1e-3) &&
        @warn "EOS $(eos.name): core baryon number or charge off by up to $(max(worst_b, worst_q))"
    return nothing
end

"""
    read_nscool_crust(path; crust_mstn = nothing) -> EOSTable

NSCool crust table (e.g. `Crust_EOS_Cat_HZD-NV.dat`: ρ, P, n_b, A_cell,
A_ion, Z after a header of `itext` lines), with the general composition
keys: Y_e = Z/A_cell, free neutrons Y_n = (A_cell − A_ion)/A_cell.
"""
function read_nscool_crust(path::AbstractString; crust_mstn = nothing, name = basename(path))
    lines = readlines(path)
    itext = parse(Int, split(lines[1])[1])
    rho = Float64[]; P = Float64[]; nb = Float64[]; reg = Region[]
    comps = NamedTuple{GENERAL_COMP_KEYS,NTuple{length(GENERAL_COMP_KEYS),Float64}}[]
    for ln in lines[itext+2:end]
        t = _compose_tokens(ln)
        length(t) >= 6 || continue
        v = tryparse.(Float64, t[1:6])
        any(isnothing, v) && continue
        r, p, n, Ac, Ai, Z = something.(v)
        push!(rho, r); push!(P, p); push!(nb, per_fm3_to_per_cm3(n))
        Yn = (Ac - Ai) / Ac
        push!(reg, Ac > Ai * (1 + 1e-6) ? INNER_CRUST : OUTER_CRUST)
        mstn = (crust_mstn === nothing || Yn <= 0) ? 1.0 : Float64(crust_mstn(cbrt(3π^2 * Yn * n)))
        push!(comps, general_composition((Ye = Z / Ac, Yn = Yn, mstn = mstn, A_cell = Ac, A_ion = Ai, Z = Z)))
    end
    return EOSTable(rho, P, nb; region = reg, comp = comps, name = name, source = abspath(path))
end

"""
    splice_eos(upper, lower; rho_join = minimum(upper.rho)) -> EOSTable

Table made of the rows of `lower` below `rho_join` (and below the lowest
pressure of `upper` kept) and the rows of `upper` from `rho_join` up.
Compositions are converted to the general key set.
"""
function splice_eos(upper::EOSTable, lower::EOSTable; rho_join::Real = minimum(upper.rho))
    iu = findall(>=(rho_join), upper.rho)
    Pmin = minimum(upper.P[iu])
    il = findall(i -> lower.rho[i] < rho_join && lower.P[i] < Pmin, eachindex(lower.rho))
    rho = vcat(lower.rho[il], upper.rho[iu])
    P = vcat(lower.P[il], upper.P[iu])
    nb = vcat(lower.nb[il], upper.nb[iu])
    reg = vcat(lower.region[il], upper.region[iu])
    comp = vcat(general_composition.(lower.comp[il]), general_composition.(upper.comp[iu]))
    return EOSTable(rho, P, nb; region = reg, comp = comp, name = upper.name,
                    source = upper.source * " + below " * @sprintf("%.3g", rho_join) * " g/cm3: " * lower.source)
end
