# Provenance and output files.

# The version is read when the package is precompiled; include_dependency makes
# a change of Project.toml (a version bump) trigger recompilation, otherwise the
# cached value would be reported in the provenance of later runs.
const _PROJECT_TOML = joinpath(@__DIR__, "..", "Project.toml")
include_dependency(_PROJECT_TOML)
const PACKAGE_VERSION = TOML.parsefile(_PROJECT_TOML)["version"]

_sha256_file(path) = isfile(path) ? bytes2hex(open(sha256, path)) : ""

"""
    provenance(model; solver = Dict()) -> Dict

Complete description of a run: code and Julia versions, EOS (with file
checksum), structure, grid, physics modules with parameters and references,
solver settings, and `run_hash`, a SHA-256 of all of these (time stamp
excluded). Two runs with the same `run_hash` used the same inputs.
"""
function provenance(model::ThermalModel; solver = Dict{String,Any}())
    g = model.grid
    s = g.structure
    d = Dict{String,Any}(
        "code" => Dict{String,Any}("name" => "NSTherm", "version" => PACKAGE_VERSION,
                                   "julia" => string(VERSION)),
        "eos" => Dict{String,Any}("name" => s.eos.name, "source" => s.eos.source,
                                  "sha256" => _sha256_file(s.eos.source),
                                  "rows" => length(s.eos)),
        "structure" => Dict{String,Any}("M_msun" => mass_msun(s), "R_km" => radius_km(s),
                                        "Pc" => s.Pc, "A" => s.A),
        "grid" => Dict{String,Any}("ncell" => ncells(g), "rho_b" => g.rho_b,
                                   "ncore" => count(iscore, g.zones)),
        "physics" => _plain(describe(model.physics)),
        "solver" => _plain(solver))
    io = IOBuffer()
    TOML.print(io, d; sorted = true)
    d["run_hash"] = bytes2hex(sha256(take!(io)))
    d["created"] = string(Dates.now())
    return d
end

# Make values TOML-printable (no dual numbers, no symbols; TOML has only
# integers, floats, booleans and strings, so other reals become Float64).
_plain(x::Dict) = Dict{String,Any}(string(k) => _plain(v) for (k, v) in x)
_plain(x::AbstractVector) = [_plain(v) for v in x]
_plain(x::ForwardDiff.Dual) = _plain(ForwardDiff.value(x))      # also nested duals
_plain(x::Union{Bool,Integer,AbstractFloat}) = x
_plain(x::Real) = Float64(x)                                     # Rational, Irrational, ...
_plain(x::AbstractString) = x
_plain(x) = string(x)

"""
    write_result(prefix, res::CoolingResult)

Write `prefix.tsv` (time series: age, T_b, T_s, T_s^∞, L_γ^∞, channel
luminosities, heating) and `prefix.toml` (provenance, energy-balance
violation, integrator statistics).
"""
function write_result(prefix::AbstractString, res::CoolingResult)
    chans = sort!(collect(keys(res.L)))
    open(prefix * ".tsv", "w") do io
        println(io, "# NSTherm ", PACKAGE_VERSION, "  run_hash = ", res.provenance["run_hash"])
        println(io, "# times in yr, temperatures in K, luminosities at infinity in erg/s")
        println(io, join(vcat(["t_yr", "Tb", "Ts", "Ts_inf", "L_photon"],
                              ["L_" * string(c) for c in chans], ["L_heating"]), '\t'))
        for j in eachindex(res.t_yr)
            vals = vcat([res.t_yr[j], res.Tb[j], res.Ts[j], res.Ts_inf[j], res.L_photon[j]],
                        [res.L[c][j] for c in chans], [res.L_heating[j]])
            println(io, join((@sprintf("%.8e", ForwardDiff.value(v)) for v in vals), '\t'))
        end
    end
    meta = copy(res.provenance)
    meta["result"] = Dict{String,Any}("energy_violation" => res.energy_violation,
                                      "retcode" => res.retcode, "stats" => res.stats)
    open(prefix * ".toml", "w") do io
        TOML.print(io, _plain(meta); sorted = true)
    end
    return prefix
end
