# Axion emission

Axion–nucleon couplings L = Σ_N C_N/(2f_a) N̄γ^μγ₅N ∂_μa and the
axion–electron coupling C_e. Every axion module has `channel = :axion`, so
`res.L[:axion]` is tallied apart from the neutrinos, and
[`module_luminosities`](@ref) gives the luminosity of each module.

```@autodocs
Modules = [NSTherm]
Pages = ["physics/axion.jl", "physics/axion_electron.jl"]
Private = false
```
