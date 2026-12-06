# Ready-made physics bundles.

"""
    standard_physics(; prescription = :yakovlev2001, durca = true,
                       crust_neutrinos = true, envelope = PCY97Envelope(),
                       Qimp = 0.0, extra_emissivity = (), heating = (),
                       crust_conductivity = CrustElectronConductivity(Qimp = Qimp),
                       superfluidity = nothing, pbf = :leinson, spin_waves = false,
                       plasmon = :kantor_gusakov2007, eion_brems = :ofengeim2014,
                       gusakov_correction = true, cv_smoothing = (n = 0.0, p = 0.0),
                       lepton_conductivity = :full, neutron_conductivity = true,
                       nucleon_rates = :standard, axion = nothing,
                       axion_prescription = :thesis, axion_options = (;),
                       hyperons = false, durca_prescription = :yakovlev2001,
                       crust_nn_ion_volume = false)

Minimal-cooling physics for npeμ matter:

- heat capacity: e, μ, p (degenerate), n (Pastore interpolation, also for the
  dripped neutrons), ions in the crust (Coulomb crystal and liquid); nucleons
  reduced by pairing if `superfluidity` is given (`cv_smoothing` ramps the
  jump at Tc, see [`DegenerateFermionHeatCapacity`](@ref));
- conductivity: core leptons (Shternin & Yakovlev 2007; `lepton_conductivity`
  `:full` with proton superconductivity, `:simple` (review Eq. 17), or
  `:nscool`, the full form with NSCool's electron–proton longitudinal
  frequency, see [`CoreLeptonConductivity`](@ref)), core
  neutrons if `neutron_conductivity` (Baiko, Haensel & Yakovlev 2001, with
  superfluid factors; NSCool computes but does not add this term with its
  `ICON_CORE = 2`, so its benchmarks set `neutron_conductivity = false`), crust
  electrons (Gnedin et al. 2001 with finite nuclear size, Shternin & Yakovlev
  2006, impurities with `Qimp`; see [`CrustElectronConductivity`](@ref));
- neutrino emission: modified Urca n and p branches (`gusakov_correction` of
  the proton branch), nn/np/pp bremsstrahlung (`prescription` `:yakovlev2001`
  or `:nscool`; nn also for dripped neutrons), direct Urca if `durca`, all with
  superfluid reduction factors; Cooper pairing if `superfluidity` is given and
  `pbf` is `:leinson`, `:yakovlev2001` or `:nscool` (`nothing` to omit);
  spin-wave decay if `spin_waves`; in the crust, if `crust_neutrinos`, plasmon
  decay (`plasmon` `:kantor_gusakov2007` or `:yakovlev2001`) and
  electron-nucleus bremsstrahlung (`eion_brems` `:ofengeim2014` or
  `:kaminker1999`);
- `nucleon_rates = :b22`: the core modified Urca and nucleon bremsstrahlung
  neutrino rates of Buschmann et al. (2022) ([`B22NeutrinoRate`](@ref), vacuum
  masses with the in-medium factor γ⁶) replace the ones above (nn
  bremsstrahlung of the dripped neutrons in the crust is kept), and the
  Cooper-pair neutrino emission is multiplied by γ² ([`B22MediumFactor`](@ref));
- axions, if `axion` is an [`AxionCouplings`](@ref): bremsstrahlung (nn, np,
  pp) and, with `superfluidity`, Cooper pair breaking and formation (n ¹S₀,
  n ³P₂, p ¹S₀), with `axion_prescription` `:thesis` (Sedrakian 2016 /
  Iwamoto 2001 as in the thesis) or `:b22` (Buschmann et al. 2022); if
  C_e ≠ 0 (e.g. [`dfsz_couplings`](@ref)), also electron–nucleus
  bremsstrahlung in the crust ([`AxionElectronBremsstrahlung`](@ref); omit it
  with `axion_options = (; electrons = false)`); further keywords of
  [`axion_emissivities`](@ref) in `axion_options` (the superfluid reduction
  of the axion bremsstrahlung follows `prescription` unless given);
- `hyperons = true` (for compositions with hyperons or Δ isobars, e.g. from
  [`read_compose`](@ref)): heat capacity of the hyperons and Δ isobars
  (normal degenerate gases) and the hyperon direct Urca processes
  ([`HyperonDirectUrca`](@ref), all of `HYPERON_DURCA_PROCESSES`, if `durca`);
  modified Urca and bremsstrahlung with hyperons are not included;
- `durca_prescription = :nscool`: NSCool's direct Urca rates (`nudurca_h`, see
  [`DirectUrca`](@ref) and [`HyperonDirectUrca`](@ref));
- `crust_nn_ion_volume = true`: NSCool's factor 1 − v_ion on the nn
  bremsstrahlung of the dripped neutrons ([`nscool_ion_volume_fraction`](@ref));
- envelope: `envelope` (default PCY97 iron, η = 0).

Other channels are appended with `extra_emissivity`.
"""
function standard_physics(; prescription::Symbol = :yakovlev2001, durca::Bool = true,
                          crust_neutrinos::Bool = true, envelope = PCY97Envelope(),
                          Qimp = 0.0, extra_emissivity = (), heating = (),
                          crust_conductivity = CrustElectronConductivity(Qimp = Qimp),
                          superfluidity = nothing, pbf = :leinson, spin_waves::Bool = false,
                          plasmon::Symbol = :kantor_gusakov2007, eion_brems::Symbol = :ofengeim2014,
                          gusakov_correction::Bool = true, cv_smoothing = (n = 0.0, p = 0.0),
                          lepton_conductivity::Symbol = :full, neutron_conductivity::Bool = true,
                          nucleon_rates::Symbol = :standard, axion = nothing,
                          axion_prescription::Symbol = :thesis, axion_options = (;),
                          hyperons::Bool = false, durca_prescription::Symbol = :yakovlev2001,
                          crust_nn_ion_volume::Bool = false)
    lepton_conductivity in (:full, :simple, :nscool) ||
        throw(ArgumentError("lepton_conductivity must be :full, :simple or :nscool"))
    nucleon_rates in (:standard, :b22) || throw(ArgumentError("nucleon_rates must be :standard or :b22"))
    sf = superfluidity
    C = (DegenerateFermionHeatCapacity(:e), DegenerateFermionHeatCapacity(:mu),
         DegenerateFermionHeatCapacity(:n; pastore = true, superfluidity = sf,
                                       smoothing = cv_smoothing.n),
         DegenerateFermionHeatCapacity(:p; superfluidity = sf, smoothing = cv_smoothing.p),
         IonHeatCapacity())
    hyperons && (C = (C..., (DegenerateFermionHeatCapacity(s) for s in (HYPERONS..., DELTAS...))...))
    K = (CoreLeptonConductivity(full = lepton_conductivity !== :simple, superfluidity = sf,
                                nscool = lepton_conductivity === :nscool),
         crust_conductivity)
    neutron_conductivity && (K = (K..., CoreNeutronConductivity(superfluidity = sf)))
    red = prescription === :nscool ? :nscool : :yakovlev2001
    if nucleon_rates === :standard
        Q = (ModifiedUrca(:n; prescription = prescription, superfluidity = sf),
             ModifiedUrca(:p; prescription = prescription, superfluidity = sf,
                          gusakov_correction = gusakov_correction),
             NucleonBremsstrahlung(:nn; prescription = prescription, superfluidity = sf,
                                   ion_volume = crust_nn_ion_volume),
             NucleonBremsstrahlung(:np; prescription = prescription, superfluidity = sf),
             NucleonBremsstrahlung(:pp; prescription = prescription, superfluidity = sf))
    else
        Q = (Tuple(B22NeutrinoRate(p; superfluidity = sf, reduction = red)
                   for p in (:murca_n, :murca_p, :nn, :np, :pp))...,
             Restricted(NucleonBremsstrahlung(:nn; prescription = prescription, superfluidity = sf,
                                              ion_volume = crust_nn_ion_volume), INNER_CRUST))
    end
    dp = durca_prescription
    durca && (Q = (Q..., DirectUrca(; superfluidity = sf, prescription = dp)))
    durca && hyperons &&
        (Q = (Q..., (HyperonDirectUrca(p; superfluidity = sf, prescription = dp)
                     for p in HYPERON_DURCA_PROCESSES
                     if dp !== :nscool || haskey(_NSCOOL_HYPERON_R, p))...))
    if sf !== nothing
        if pbf !== nothing
            P = CooperPairEmission(sf; prescription = pbf)
            Q = (Q..., nucleon_rates === :b22 ? B22MediumFactor(P; power = 2) : P)
        end
        spin_waves && (Q = (Q..., SpinWaveDecay(sf)))
    end
    if axion !== nothing
        axion isa AxionCouplings || throw(ArgumentError("axion must be an AxionCouplings"))
        opts = merge((; reduction = red), axion_options)
        Q = (Q..., axion_emissivities(axion; prescription = axion_prescription, superfluidity = sf,
                                      opts...)...)
    end
    crust_neutrinos &&
        (Q = (Q..., PlasmonDecay(fit = plasmon), ElectronIonBremsstrahlung(fit = eion_brems)))
    Q = (Q..., _tuple(extra_emissivity)...)
    return Physics(heat_capacity = C, conductivity = K, emissivity = Q,
                   heating = heating, envelope = envelope)
end
