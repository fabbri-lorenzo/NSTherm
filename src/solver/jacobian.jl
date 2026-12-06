# Tridiagonal Jacobian by forward-mode AD with three colours.
#
# Row i of the Jacobian depends only on u[i−1], u[i], u[i+1]. Seeding all
# cells with i ≡ k (mod 3) in the same partial k gives the full tridiagonal
# Jacobian from one evaluation of the right-hand side with 3-partial dual
# numbers, whatever the microphysics.

struct _JacTagFn end
struct _TgradTagFn end

"""
    tridiagonal_jacobian!(J::Tridiagonal, u, model, x)

Fill `J` with ∂(du/dx)/∂u.
"""
function tridiagonal_jacobian!(J::Tridiagonal, u, model::ThermalModel, x)
    N = length(u)
    T = eltype(u)
    tag = typeof(ForwardDiff.Tag(_JacTagFn(), T))
    D = ForwardDiff.Dual{tag,T,3}
    ud = Vector{D}(undef, N)
    @inbounds for i in 1:N
        k = mod1(i, 3)
        ud[i] = D(u[i], ForwardDiff.Partials(ntuple(j -> j == k ? one(T) : zero(T), 3)))
    end
    dd = Vector{D}(undef, N)
    cell_rates!(dd, ud, model, x)
    @inbounds for i in 1:N
        p = ForwardDiff.partials(dd[i])
        J.d[i] = p[mod1(i, 3)]
        i > 1 && (J.dl[i-1] = p[mod1(i - 1, 3)])
        i < N && (J.du[i] = p[mod1(i + 1, 3)])
    end
    return J
end

"""
    time_derivative!(dT, u, model, x)

∂(du/dx)/∂x at fixed u (needed by Rosenbrock methods).
"""
function time_derivative!(dT, u, model::ThermalModel, x)
    V = promote_type(eltype(u), typeof(x))
    tag = typeof(ForwardDiff.Tag(_TgradTagFn(), V))   # tag depends on V: safe under nested AD
    xd = ForwardDiff.Dual{tag}(convert(V, x), one(V))
    dd = Vector{typeof(xd)}(undef, length(u))
    cell_rates!(dd, u, model, xd)
    @inbounds for i in eachindex(dT)
        dT[i] = ForwardDiff.partials(dd[i], 1)
    end
    return dT
end
