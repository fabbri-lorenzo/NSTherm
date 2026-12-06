"""
    NSTherm

Thermal evolution of neutron stars: general-relativistic heat transport on a
static background (finite volumes in enclosed baryon number, implicit
Rosenbrock integration in ln t), with modular microphysics including axion
emission.

Typical use:

```julia
using NSTherm
eos   = read_nscool_eos("APR_EOS_Cat.dat")       # or eos_table(BSkEOS(24)), read_compose(dir)
star  = tov_for_mass(eos, 1.4)                    # M in M☉
grid  = make_grid(star; ncell = 150, rho_b = 1e10)
model = ThermalModel(grid, standard_physics())    # or Physics(heat_capacity = ..., ...)
res   = evolve(model; ages_yr = 10 .^ range(0, 6; length = 25))
res.Ts_inf, res.L[:neutrino]
```

Main entry points: EOS [`read_nscool_eos`](@ref), [`read_compose`](@ref),
[`BSkEOS`](@ref); structure [`tov_for_mass`](@ref), [`make_grid`](@ref);
physics [`standard_physics`](@ref), [`Physics`](@ref), [`Superfluidity`](@ref),
[`axion_emissivities`](@ref); evolution [`ThermalModel`](@ref),
[`evolve`](@ref), [`evolve_isothermal`](@ref), [`isothermal_table`](@ref);
output [`write_result`](@ref), [`provenance`](@ref). See README.md.
"""
module NSTherm

using LinearAlgebra
using Random
using Printf
using Dates
using TOML
using SHA
import ForwardDiff
using SpecialFunctions: erf
using SciMLBase: ODEProblem, ODEFunction, solve
import SciMLBase
using OrdinaryDiffEqRosenbrock: Rodas5P
using OrdinaryDiffEqVerner: Vern7

include("constants.jl")
include("interpolation.jl")
include("eos/eos_table.jl")
include("eos/species.jl")
include("eos/compose.jl")
include("eos/bsk.jl")
include("eos/legacy_nscool.jl")
include("structure/tov.jl")
include("structure/nscool_profile.jl")
include("grid.jl")
include("physics/interface.jl")
include("physics/fermi.jl")
include("physics/special_functions.jl")
include("physics/superfluidity.jl")
include("physics/superfluid_murca.jl")
include("physics/placeholder.jl")
include("physics/heat_capacity.jl")
include("physics/conductivity.jl")
include("physics/crust_conductivity.jl")
include("physics/neutrino_core.jl")
include("physics/neutrino_crust.jl")
include("physics/axion.jl")
include("physics/axion_electron.jl")
include("physics/envelope.jl")
include("physics/standard.jl")
include("solver/model.jl")
include("solver/jacobian.jl")
include("solver/evolve.jl")
include("solver/isothermal.jl")
include("output.jl")
include("inference/batch.jl")
include("inference/isothermal_table.jl")
include("inference/observations.jl")
include("inference/samplers.jl")

# constants and utilities
export Const, yr_to_s, s_to_yr, CubicHermiteInterpolant, SteffenInterpolant,
       HermiteInterpolant, derivative
# equation of state and structure
export Region, CORE, INNER_CRUST, OUTER_CRUST
export EOSTable, read_nscool_eos, nscool_crust_mstn, crust_core_pressure, composition_at
export SPECIES, SpeciesInfo, species_info, fraction, mstar_ratio, general_composition, GENERAL_COMP_KEYS,
       HYPERONS, DELTAS, BARYONS, present_species
export read_compose, read_nscool_crust, splice_eos
export BSkEOS, eos_table, bsk_pressure, bsk_rho, bsk_nb, bsk_energy_per_nucleon, bsk_core_fractions,
       bsk_effective_masses, bsk_inner_crust, bsk_outer_crust, bsk_composition, bsk_neutron_drip, bsk_crust_core
export Structure, solve_tov, tov_for_mass, mass_radius, mass_msun, radius_km,
       read_nscool_profile
# grid
export ZoneProps, Grid, make_grid, ncells, iscore, iscrust
# physics interface
export AbstractHeatCapacity, AbstractConductivity, AbstractEmissivity,
       AbstractHeating, AbstractEnvelope
export heat_capacity, conductivity, emissivity, heating_rate, surface_temperature,
       surface_luminosity, channel, references, envelope_density, describe
export Physics, Restricted, register!, build_module, registered
# modules
export PowerLawHeatCapacity, PowerLawConductivity, PowerLawEmissivity,
       RedshiftedPowerLawEmissivity, ConstantHeating, DegenerateFermionHeatCapacity
export IonHeatCapacity, CoreLeptonConductivity, CrustElectronConductivity, CoreNeutronConductivity,
       neutron_collision_frequencies
export ModifiedUrca, NucleonBremsstrahlung, DirectUrca, durca_allowed, CooperPairEmission, SpinWaveDecay
export HyperonDirectUrca, hyperon_durca_ratio, HYPERON_DURCA_PROCESSES, nscool_ion_volume_fraction
export PlasmonDecay, ElectronIonBremsstrahlung, ofengeim_coulomb_logarithm
export Superfluidity, NoGap, GaussianGap, KaminkerGap, TabulatedGap, GAP_PRESETS, ho15_gap,
       critical_temperature, neutron_pairing, gap_v, pairing_state, cv_reduction,
       murca_reduction_gusakov
export gnedin_coulomb_logarithms, gnedin_structure_parameters, coulomb_lambda0, coulomb_lambda0_inf,
       crust_plasma_parameters, ee_collision_frequency, shternin_yakovlev_I,
       expint_e1_scaled
export kF_fm, number_density
export AxionCouplings, ksvz_couplings, dfsz_couplings, sedrakian_dfsz_couplings, axion_fa, axion_mass_meV,
       AxionBremsstrahlung, AxionPBF, axion_emissivities, axion_pbf_integral, axion_pbf_integral_fit,
       AxionElectronBremsstrahlung, axion_electron_G, axion_electron_F, axion_electron_F_sedrakian,
       B22NeutrinoRate, B22MediumFactor, b22_gamma, ope_F, ope_G,
       brems_superfluid_factor, murca_superfluid_factor
export Blackbody, Insulating, PowerLawEnvelope, IronEnvelopeGPE83, PCY97Envelope, BPY16Envelope
export standard_physics
export batch_map, batch_evolve, BatchError
export IsothermalTable, isothermal_table, IsothermalCurve, isothermal_curve, Ttilde_isothermal, Ts_inf_isothermal,
       IsothermalTableSet, table_at, layer_lhat_range
export AgePrior, uniform_age, splitnormal_age, CoolingSource, thesis_sources, source_loglike
export ensemble_sample, hmc_sample, autocorr_time, split_rhat
# solver
export ThermalModel, initial_state, evolve, evolve_isothermal, Ts_inf_at,
       CoolingResult, luminosities, module_luminosities, provenance, write_result, Rodas5P

end # module
