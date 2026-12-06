# NSTherm

Thermal evolution of isolated neutron stars: general-relativistic heat
transport on a static TOV background, modular microphysics (neutrino and axion
emission, superfluidity, transport, envelopes), error-controlled implicit time
integration and gradients by automatic differentiation.

These pages are the API reference, generated from the docstrings. The
README of the repository summarises the physics, the numerical method and the
benchmarks against NSCool, CoolAxions and published results.

```@docs
NSTherm
```

## Installation

NSTherm needs Julia ≥ 1.10. From a clone of the repository:

```julia
julia> ] activate path/to/NSTherm
(NSTherm) pkg> instantiate
(NSTherm) pkg> test
```

or add it to another environment with `] dev path/to/NSTherm`.

## A cooling curve

```julia
using NSTherm

eos   = read_nscool_eos("NSCool/EOS/APR_EOS_Cat.dat"; name = "APR_Cat")
star  = tov_for_mass(eos, 1.4)
grid  = make_grid(star; ncell = 150, rho_b = 1e10)

sf = Superfluidity(n1S0 = ho15_gap(:ns, :SFB), n3P2 = :a, p1S0 = :CCDK)
physics = standard_physics(superfluidity = sf, envelope = PCY97Envelope(eta = 0.0))
res = evolve(ThermalModel(grid, physics); ages_yr = 10 .^ range(0, 6.5, length = 27))

res.Ts_inf          # redshifted surface temperature [K]
res.L[:neutrino]    # luminosity at infinity per channel [erg/s]
write_result("run", res)   # run.tsv and run.toml (provenance, run_hash)
```

Axions are added with `standard_physics(...; axion = ksvz_couplings(3e8))`
(or [`dfsz_couplings`](@ref), [`AxionCouplings`](@ref)); see
[Axions](@ref "Axion emission").

## Conventions

- cgs units; temperatures in K; ages in yr at the interface, s inside.
- `rho` is the mass-energy density ε/c²; `nb` the baryon density in cm⁻³.
- T̃ = T e^Φ and L̃ = L e^{2Φ} are redshifted quantities. Physics modules
  receive the **local** temperature T and the cell's [`ZoneProps`](@ref).
- The envelope boundary ρ_b is part of the model: an envelope that defines
  T_b at a given density refuses a grid with another ρ_b.
- Parameters mean what their docstrings say; there are no hidden rescalings.

## Adding a physics module

A module is a struct holding its parameters, a subtype of one of
[`AbstractHeatCapacity`](@ref), [`AbstractConductivity`](@ref),
[`AbstractEmissivity`](@ref), [`AbstractHeating`](@ref) or
[`AbstractEnvelope`](@ref), with one method:

```julia
struct MyEmissivity{T} <: AbstractEmissivity
    Q0::T
end
NSTherm.emissivity(m::MyEmissivity, T, z::ZoneProps) = m.Q0 * (T / 1e9)^6 * z.comp.Yp
NSTherm.channel(::MyEmissivity) = :axion                 # luminosity bookkeeping
NSTherm.references(::MyEmissivity) = ["Author et al., Journal (year)"]
register!(:emissivity, "my_emissivity", MyEmissivity)    # optional: build by name
```

Keep the methods generic in the type of `T` and of the parameters (no
`Float64` annotations), so that the Jacobian and parameter gradients, which
use ForwardDiff dual numbers, pass through them. The solver is not modified.
