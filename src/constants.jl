# Physical constants in cgs units (CODATA 2018 exact/recommended values,
# IAU 2015 nominal solar mass parameter). All internal quantities of the code
# are in cgs; temperatures in K, times in s unless a name says otherwise.

"""Physical constants (cgs). Access as `Const.G`, `Const.c`, ..."""
module Const

const c      = 2.99792458e10          # speed of light [cm/s]
const G      = 6.67430e-8             # gravitational constant [cm^3 g^-1 s^-2]
const kB     = 1.380649e-16           # Boltzmann constant [erg/K]
const hbar   = 1.054571817e-27        # reduced Planck constant [erg s]
const sigmaSB = 5.670374419e-5        # Stefan-Boltzmann [erg cm^-2 s^-1 K^-4]
const me     = 9.1093837015e-28       # electron mass [g]
const mmu    = 1.883531627e-25        # muon mass [g]
const mn     = 1.67492749804e-24      # neutron mass [g]
const mp     = 1.67262192369e-24      # proton mass [g]
const mu     = 1.66053906660e-24      # atomic mass unit [g]
const e      = 4.80320471e-10         # elementary charge [statC]
const MeV    = 1.602176634e-6         # [erg]
const fm     = 1.0e-13                # [cm]
const GMsun  = 1.3271244e26           # IAU 2015 nominal [cm^3 s^-2]
const Msun   = GMsun / G              # solar mass [g]
const yr     = 3.15576e7              # Julian year [s]
const n0     = 0.16 / fm^3            # reference nuclear saturation density [cm^-3]

end # module Const

"""Convert a baryon number density from fm^-3 to cm^-3."""
per_fm3_to_per_cm3(n) = n / Const.fm^3

"""Convert years to seconds."""
yr_to_s(t) = t * Const.yr

"""Convert seconds to years."""
s_to_yr(t) = t / Const.yr
