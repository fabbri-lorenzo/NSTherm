# Synthetic EOS for tests: Γ = 2 polytrope P = K ρ² with an artificial
# composition (core / inner crust / outer crust). Not a physical EOS.

const KPOLY = 6.1e4          # cgs
const CORE_RHO = 1.5e14
const DRIP_RHO = 4e11

function synthetic_comp(rho)
    if rho > CORE_RHO
        return (Ye = 0.05, Ymu = 0.0, Yn = 0.95, Yp = 0.05, mstn = 0.8, mstp = 0.8,
                A_cell = 0.0, A_ion = 0.0, Z = 0.0)
    elseif rho > DRIP_RHO
        return (Ye = 40 / 400, Ymu = 0.0, Yn = 280 / 400, Yp = 0.0, mstn = 1.0, mstp = 1.0,
                A_cell = 400.0, A_ion = 120.0, Z = 40.0)
    else
        return (Ye = 26 / 56, Ymu = 0.0, Yn = 0.0, Yp = 0.0, mstn = 1.0, mstp = 1.0,
                A_cell = 56.0, A_ion = 56.0, Z = 26.0)
    end
end

synthetic_region(rho) = rho > CORE_RHO ? CORE : rho > DRIP_RHO ? INNER_CRUST : OUTER_CRUST

function synthetic_eos(; n = 300)
    rho = 10 .^ range(4, log10(3e15); length = n)
    return EOSTable(rho, KPOLY .* rho .^ 2, rho ./ Const.mu;
                    region = synthetic_region.(rho), comp = synthetic_comp.(rho),
                    name = "synthetic_polytrope")
end
