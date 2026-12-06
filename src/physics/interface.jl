# Interface for microphysics modules.
#
# A module is a small struct holding its parameters. Its physics is a method
# of one of the functions below, called cell by cell with the LOCAL
# temperature T [K] and the static ZoneProps z of the cell:
#
#   heat_capacity(m, T, z)        -> erg cm⁻³ K⁻¹
#   conductivity(m, T, z)         -> erg s⁻¹ cm⁻¹ K⁻¹
#   emissivity(m, T, z)           -> erg cm⁻³ s⁻¹ (energy lost, local frame)
#   heating_rate(m, T, z, t)      -> erg cm⁻³ s⁻¹ (t: time since birth [s])
#   surface_temperature(e, Tb, gs) -> K (envelope models)
#
# Methods must be generic in the type of T (ForwardDiff dual numbers are
# passed through for Jacobians and parameter gradients): avoid Float64
# annotations on T and on parameters that may be differentiated.
#
# Contributions of the same family are summed. Adding a process means adding
# one struct and one method; the solver is not touched.

abstract type AbstractPhysicsModule end

"""
    AbstractHeatCapacity

Supertype of heat-capacity modules. A subtype implements
`heat_capacity(m, T, z)` [erg cm⁻³ K⁻¹] for the local temperature `T` [K] in
cell `z` ([`ZoneProps`](@ref)); the contributions of all modules in
`Physics.heat_capacity` are summed.
"""
abstract type AbstractHeatCapacity <: AbstractPhysicsModule end

"""
    AbstractConductivity

Supertype of thermal-conductivity modules. A subtype implements
`conductivity(m, T, z)` [erg s⁻¹ cm⁻¹ K⁻¹]; contributions are summed (each
module returns zero where its carriers are absent, e.g. in the crust for a
core module).
"""
abstract type AbstractConductivity <: AbstractPhysicsModule end

"""
    AbstractEmissivity

Supertype of energy-loss modules (neutrinos, axions). A subtype implements
`emissivity(m, T, z)` [erg cm⁻³ s⁻¹, local frame] and may define
`channel(m)` (default `:neutrino`) for the luminosity bookkeeping and
`label(m)` for [`module_luminosities`](@ref). Wrap a module in
[`Restricted`](@ref) to apply it in some regions only.
"""
abstract type AbstractEmissivity <: AbstractPhysicsModule end

"""
    AbstractHeating

Supertype of heating sources. A subtype implements
`heating_rate(m, T, z, t)` [erg cm⁻³ s⁻¹] with `t` the time since birth [s].
"""
abstract type AbstractHeating <: AbstractPhysicsModule end

"""
    AbstractEnvelope

Supertype of envelope models (the T_b–T_s relation of the heat-blanketing
layer above the grid). A subtype implements
`surface_temperature(e, Tb, gs)` [K] for the local temperature `Tb` at the
outer boundary and surface gravity `gs` [cm s⁻²]; it may define
`envelope_density(e)` (the ρ_b at which its T_b is defined, checked against
the grid) and `surface_luminosity(e, Tb, grid)`.
"""
abstract type AbstractEnvelope <: AbstractPhysicsModule end

"""Heat capacity per unit volume [erg cm⁻³ K⁻¹] at local temperature `T`."""
function heat_capacity end
"""Thermal conductivity [erg s⁻¹ cm⁻¹ K⁻¹] at local temperature `T`."""
function conductivity end
"""Emissivity [erg cm⁻³ s⁻¹] at local temperature `T` (local frame)."""
function emissivity end
"""Heating rate [erg cm⁻³ s⁻¹] at local temperature `T` and time `t` [s]."""
function heating_rate end
"""Surface (effective) temperature [K] for envelope-bottom temperature `Tb` and surface gravity `gs`."""
function surface_temperature end

"""
    channel(m::AbstractEmissivity) -> Symbol

Energy-loss channel used for bookkeeping of luminosities (`:neutrino` by
default; e.g. `:axion` for axion emission).
"""
channel(::AbstractEmissivity) = :neutrino

"""
    references(m) -> Vector{String}

Literature references of a module, reported in run provenance.
"""
references(::AbstractPhysicsModule) = String[]

"""
    envelope_density(e::AbstractEnvelope)

Density [g cm⁻³] at which the envelope model defines T_b, or `nothing` if the
model has no fixed reference density. Checked against the grid's ρ_b.
"""
envelope_density(::AbstractEnvelope) = nothing

"""Family of a module: `:heat_capacity`, `:conductivity`, `:emissivity`, `:heating` or `:envelope`."""
family(::AbstractHeatCapacity) = :heat_capacity
family(::AbstractConductivity) = :conductivity
family(::AbstractEmissivity) = :emissivity
family(::AbstractHeating) = :heating
family(::AbstractEnvelope) = :envelope

label(m::AbstractPhysicsModule) = string(nameof(typeof(m)))

"""
    numtype(x) -> Type

Number type carried by the parameters of a module or physics bundle
(`Float64`, or a dual-number type when parameters are being differentiated).
The solver allocates its work arrays with this type.
"""
numtype(::T) where {T<:Real} = T
numtype(x::Tuple) = promote_type(Float64, map(numtype, x)...)
numtype(m::AbstractPhysicsModule) =
    promote_type(Float64, (numtype(getfield(m, f)) for f in fieldnames(typeof(m)))...)
numtype(x) = Float64

"""
    describe(m) -> Dict

Name, parameters and references of a module, for provenance.
"""
function describe(m::AbstractPhysicsModule)
    params = Dict{String,Any}()
    for f in fieldnames(typeof(m))
        v = getfield(m, f)
        params[string(f)] = v isa AbstractPhysicsModule ? describe(v) :
                            v isa Union{Real,AbstractString} ? v : string(v)
    end
    return Dict{String,Any}("module" => label(m), "family" => string(family(m)),
                            "params" => params, "references" => references(m))
end

# ---------------------------------------------------------------------------
# Restricting a module to regions of the star

"""
    Restricted(module, regions...)

Apply `module` only in cells whose region is in `regions` (e.g.
`Restricted(m, CORE)` or `Restricted(m, INNER_CRUST, OUTER_CRUST)`); zero
elsewhere.
"""
struct Restricted{M<:AbstractPhysicsModule} <: AbstractPhysicsModule
    inner::M
    regions::Tuple{Vararg{Region}}
end
Restricted(m::AbstractPhysicsModule, regions::Region...) = Restricted(m, regions)

family(w::Restricted) = family(w.inner)
channel(w::Restricted) = channel(w.inner)
references(w::Restricted) = references(w.inner)
label(w::Restricted) = label(w.inner) * "[" * join(string.(w.regions), ",") * "]"
_active(w::Restricted, z) = z.region in w.regions

heat_capacity(w::Restricted, T, z) = _active(w, z) ? heat_capacity(w.inner, T, z) : zero(T)
conductivity(w::Restricted, T, z) = _active(w, z) ? conductivity(w.inner, T, z) : zero(T)
emissivity(w::Restricted, T, z) = _active(w, z) ? emissivity(w.inner, T, z) : zero(T)
heating_rate(w::Restricted, T, z, t) = _active(w, z) ? heating_rate(w.inner, T, z, t) : zero(T) * zero(t)

# ---------------------------------------------------------------------------
# Bundle of all physics of a run

"""
    Physics(; heat_capacity, conductivity, envelope, emissivity = (), heating = ())

All microphysics of a run. Each family except `envelope` is a tuple (or a
single module) whose contributions are summed.
"""
struct Physics{C<:Tuple,K<:Tuple,Q<:Tuple,H<:Tuple,E<:AbstractPhysicsModule}
    heat_capacity::C
    conductivity::K
    emissivity::Q
    heating::H
    envelope::E
end

_tuple(x::Tuple) = x
_tuple(x) = (x,)

function Physics(; heat_capacity, conductivity, envelope, emissivity = (), heating = ())
    C, K, Q, H = _tuple(heat_capacity), _tuple(conductivity), _tuple(emissivity), _tuple(heating)
    for (fam, mods) in ((:heat_capacity, C), (:conductivity, K), (:emissivity, Q), (:heating, H))
        for m in mods
            family(m) == fam || throw(ArgumentError("$(label(m)) is a $(family(m)) module, given as $fam"))
        end
    end
    family(envelope) == :envelope || throw(ArgumentError("$(label(envelope)) is not an envelope model"))
    isempty(C) && throw(ArgumentError("at least one heat-capacity module is required"))
    isempty(K) && throw(ArgumentError("at least one conductivity module is required"))
    return Physics(C, K, Q, H, envelope)
end

total_heat_capacity(p::Physics, T, z) = sum(m -> heat_capacity(m, T, z), p.heat_capacity)
total_conductivity(p::Physics, T, z) = sum(m -> conductivity(m, T, z), p.conductivity)
total_emissivity(p::Physics, T, z) =
    isempty(p.emissivity) ? zero(T) : sum(m -> emissivity(m, T, z), p.emissivity)
total_heating(p::Physics, T, z, t) =
    isempty(p.heating) ? zero(T) * zero(t) : sum(m -> heating_rate(m, T, z, t), p.heating)

numtype(p::Physics) = promote_type(numtype(p.heat_capacity), numtype(p.conductivity),
                                   numtype(p.emissivity), numtype(p.heating), numtype(p.envelope))

"""Loss channels present in a physics bundle (sorted, unique)."""
channels(p::Physics) = sort!(unique!([channel(m) for m in p.emissivity]))

function describe(p::Physics)
    return Dict{String,Any}(
        "heat_capacity" => [describe(m) for m in p.heat_capacity],
        "conductivity" => [describe(m) for m in p.conductivity],
        "emissivity" => [describe(m) for m in p.emissivity],
        "heating" => [describe(m) for m in p.heating],
        "envelope" => describe(p.envelope))
end

# ---------------------------------------------------------------------------
# Registry: build modules by name (used by configuration files)

const REGISTRY = Dict{Tuple{Symbol,String},Any}()

"""
    register!(family::Symbol, name::AbstractString, constructor)

Make `constructor` (called with keyword arguments) available as
`build_module(family, name; kwargs...)`.
"""
function register!(fam::Symbol, name::AbstractString, ctor)
    fam in (:heat_capacity, :conductivity, :emissivity, :heating, :envelope) ||
        throw(ArgumentError("unknown family $fam"))
    REGISTRY[(fam, String(name))] = ctor
    return nothing
end

"""
    build_module(family, name; kwargs...)

Construct a registered module by family and name.
"""
function build_module(fam::Symbol, name::AbstractString; kwargs...)
    key = (fam, String(name))
    haskey(REGISTRY, key) ||
        throw(ArgumentError("no $fam module \"$name\"; available: $(join(registered(fam), ", "))"))
    return REGISTRY[key](; kwargs...)
end

"""List registered module names, optionally for one family."""
registered(fam::Symbol) = sort!([k[2] for k in keys(REGISTRY) if k[1] == fam])
registered() = sort!(collect(keys(REGISTRY)))
