_vector_field_prm(sh::Shooting, x, p) = vector_field(sh.flow, x, p)
_vector_field_prm(coll::Collocation, x, p) = residual(coll.prob_vf, x, p)
_dF_vector_field(sh::Shooting, x, p, dx) = dvector_field(sh.flow, x, p, dx)
_dF_vector_field(coll::Collocation, x, p, dx) = dF(coll.prob_vf, x, p, dx)
_d2F_vector_field(sh::Shooting, x, p, dx1, dx2) = d2vector_field(sh.flow, x, p, dx1, dx2)
_d2F_vector_field(coll::Collocation, x, p, dx1, dx2) = d2F(coll.prob_vf, x, p, dx1, dx2)

@inline _set_poincare_constraint!(x::AbstractVector, val) = (x[end] = val; x)
@inline _set_poincare_constraint!(x::BorderedArray, val) = (x.p = val; x)

@inline function _poincare_scalartype(sh, x, x₁, par)
    return promote_type(VI.scalartype(x), VI.scalartype(x₁), typeof(_get(par, getlens(sh))))
end

"""
$(TYPEDEF)

Construct a Poincaré return map `Π` to an hyperplane `Σ` from an `AbstractBoundaryValueDiscretization`.
If the state space is of size `Nₓ x N𝕪`, then we can evaluate the map as `Π(xₛ, par)` where `xₛ ∈ Σ` is of size `Nₓ x N𝕪`.

# Internal fields
$(TYPEDFIELDS)
"""
struct PoincaréMap{Tp, Tpo, Ts <: AbstractSection, To, Tj}
    "Periodic orbit problem."
    probpo::Tp
    "Periodic orbit."
    po::Tpo
    "section."
    Σ::Ts
    "Newton options."
    options::To
    "Jacobian"
    jacobian::Tj
end

@inline get_mesh_size(Π::PoincaréMap{ <: PeriodicOrbitFunctionalSh}) = get_mesh_size(get_discretization(Π.probpo)) - 1

@views function get_time_slices(Π::PoincaréMap{ <: PeriodicOrbitFunctionalSh}, x::AbstractVector)
    M = get_mesh_size(Π)
    if M == 0
        return x
    end
    N = div(length(x) - 1, M)
    return reshape(x[begin:end-1], N, M)
end

get_time_slices(Π::PoincaréMap{ <: PeriodicOrbitFunctionalSh}, x::BorderedArray) = get_time_slices(get_discretization(Π.probpo), x)

function (Π::PoincaréMap)(xₛ, par)
    solΠ = _solve(Π, xₛ, par)
    _extend(Π, solΠ, par, xₛ)
end

"""
$(TYPEDSIGNATURES)

Constructor for the Poincaré return map from a shooting-based periodic orbit problem. The Poincaré section `Σ` is initialized by deep-copying the section from the discretization, then updated so that its center is the first point of the orbit `po` and its normal is the vector field at that point (subsequently normalized). Returns a `PoincaréMap`.
"""
function PoincareMap(wrap::PeriodicOrbitFunctionalSh, po, par, newton_options; jacobian = AutoDiffDense())
    sh = get_discretization(wrap)
    jacobian = isnothing(jacobian) ? AutoDiffDense() : jacobian
    Π = PoincaréMap(wrap, _copy(po), deepcopy(sh.section), newton_options, jacobian)
    po1 = get_time_slice(sh, po, 1)
    @views update!(Π.Σ, _vector_field_prm(sh, _copy(po1), par), _copy(po1))
    VI.scale!(Π.Σ.normal, 1 / norm(sh.section.normal))
    return Π
end

"""
$(TYPEDSIGNATURES)

Constructor for the Poincaré return map. Return a `PoincaréMap`.
"""
function PoincareMap(wrap::PeriodicOrbitFunctionalColl, po, par, newton_options; jacobian = AutoDiffDense())
    coll = get_discretization(wrap)
    N, _, _ = size(coll)
    Σ = SectionSS(rand(N), rand(N))
    update!(Σ, residual(coll.prob_vf, po[1:N], par), po[1:N]) # do not put @views to prevent shadowing
    Σ.normal ./= norm(Σ.normal)
    jacobian = isnothing(jacobian) ? AutoDiffDense() : jacobian
    return PoincaréMap(wrap, _copy(po), Σ, newton_options, jacobian)
end

"""
$(TYPEDSIGNATURES)

Evaluate the Poincaré return map functional for a shooting-based periodic orbit discretization.

Given a point `x₁` on the Poincaré section `Σ` and a guess `x` for the return segment, this returns the residual used by Newton's method to solve the return map. With `T⁰` the period of the reference orbit `Π.po` and `M` the number of intermediate time slices, the unknowns are the slices `x₂, …, x_M` together with the return-time fraction `tₘ`. The residual is composed of

- the shooting equations ``φ(x₁, ds₁ T⁰) - x₂`` and ``φ(x_i, ds_i T⁰) - x_{i+1}`` between consecutive time slices, where ``φ`` is the flow,
- the section condition ``Σ(φ(x_M, tₘ T⁰), T⁰)`` at the final point.

The unknown `x` can be passed in two equivalent forms:

- `x::AbstractVector`: a flat vector `[x₂, …, x_M, tₘ]`; the result is a vector of the same size whose last component holds the section condition.
- `x::BorderedArray`: `x.u` holds the intermediate slices `x₂, …, x_M` and `x.p` holds `tₘ`; the result is a `BorderedArray` with the slice residuals in `u` and the section condition in `p`.

When `M == 0` (simple shooting), the functional reduces to the scalar section equation ``Σ(φ(x₁, tₘ T⁰), T⁰) = 0``. In parallel mode, the intermediate slices must be stored in an `AbstractMatrix`.
"""
function poincaré_functional(Π::PoincaréMap{ <: PeriodicOrbitFunctionalSh },
                             x::Union{AbstractVector, BorderedArray}, par, x₁)
    sh = get_discretization(Π.probpo)

    M = get_mesh_size(Π)
    T⁰ = getperiod(sh, Π.po)  # period of the reference periodic orbit
    tₘ = _extract_period(x)   # estimate of the last bit for the return time

    po_m = get_time_slices(sh, Π.po)
    N = length(_getindex(po_m, 1))
    po_m isa AbstractMatrix && @assert size(po_m) == (N, M+1)

    xm = get_time_slices(Π, x)

    𝒯 = _poincare_scalartype(sh, x, x₁, par)
    out = VI.zerovector(x, 𝒯)
    outm = get_time_slices(Π, out)

    if M == 0
        _set_poincare_constraint!(out,  Π.Σ(_evolve_flow_prm(Π, x₁, par, tₘ * T⁰).u, T⁰))
        return out
    end

    if ~isparallel(sh)
        _copyto_slice!(_getindex(outm, 1), _evolve_flow_prm(Π, x₁, par, sh.ds[1] * T⁰).u .- _getindex(xm, 1))
        for ii in 1:M-1
            _copyto_slice!(_getindex(outm, ii+1), _evolve_flow_prm(Π, _getindex(xm, ii), par, sh.ds[ii] * T⁰).u .- _getindex(xm, ii+1))
        end
        _set_poincare_constraint!(out, Π.Σ(_evolve_flow_prm(Π, _getindex(xm, M), par, tₘ * T⁰).u, T⁰))
    else
        xm isa AbstractMatrix || error("Not implemented yet. Try to use an AbstractVector instead")
        solOde = _evolve_flow_prm(Π, hcat(x₁, xm), par, sh.ds .* T⁰)
        for ii in 1:M
            _copyto_slice!(_getindex(outm, ii), @views(solOde[ii][2] .- _getindex(xm, ii)))
        end
        _set_poincare_constraint!(out, Π.Σ(_evolve_flow_prm(Π, _getindex(xm, M), par, tₘ * T⁰)[1].u, T⁰))
    end
    return out
end

function poincaré_jvp(Π::PoincaréMap{ <: PeriodicOrbitFunctionalSh},
                      x::BorderedArray, par, dx::BorderedArray, x₁)
    sh = get_discretization(Π.probpo)
    M = get_mesh_size(Π)
    T⁰ = getperiod(sh, Π.po)
    tₘ = _extract_period(x)
    dt = _extract_period(dx)

    xm = get_time_slices(Π, x)
    dxm = get_time_slices(Π, dx)

    𝒯 = promote_type(_poincare_scalartype(sh, x, x₁, par), VI.scalartype(dx))
    out = VI.zerovector(dx, 𝒯)
    outm = get_time_slices(Π, out)

    if M == 0
        u = _evolve_flow_prm(Π, x₁, par, tₘ * T⁰).u
        du = _vector_field_prm(sh, u, par) .* (dt * T⁰)
        _set_poincare_constraint!(out, Π.Σ(u, T⁰, du, zero(T⁰)))
        return out
    end

    if ~isparallel(sh)
        # derivative of φ(x₁, ds₁T⁰) - x₂ is -dx₂ (x₁ is fixed)
        tmp = _copy(_getindex(dxm, 1))
        VI.scale!(tmp, -1)
        _copyto_slice!(_getindex(outm, 1), tmp)

        for ii in 1:M-1
            tmp = jvp(sh.flow, _getindex(xm, ii), par, _getindex(dxm, ii), sh.ds[ii] * T⁰)
            _copyto_slice!(_getindex(outm, ii+1), tmp.du .- _getindex(dxm, ii+1))
        end

        # derivative of Σ(φ(x_M, tₘT⁰), T⁰)
        tmp = jvp(sh.flow, _getindex(xm, M), par, _getindex(dxm, M), tₘ * T⁰)
        du_end = tmp.du .+ _vector_field_prm(sh, tmp.u, par) .* (dt * T⁰)
        _set_poincare_constraint!(out, Π.Σ(tmp.u, T⁰, du_end, zero(T⁰)))
    else
        error("Not implemented yet. Try to use an AbstractVector instead")
    end
    return out
end

"""
$(TYPEDSIGNATURES)

Solve the Poincaré return map for a shooting-based periodic orbit. Given a point `xₛ` on the section Σ, find the return point after flow integration by solving `poincaré_functional` with Newton's method.
"""
function _solve(Π::PoincaréMap{ <: PeriodicOrbitFunctionalSh}, xₛ, par)
    # xₛ is close to / belongs to the hyperplane Σ
    # for x near po, this computes the poincare return map
    sh = get_discretization(Π.probpo)
    M = get_mesh_size(sh)

    mapΠ(x, p) = poincaré_functional(Π, x, p, xₛ)

    if Π.po isa AbstractVector
        N = div(length(Π.po) - 1, M)
        # we construct the initial guess
        x₀ = Π.po[N+1:end] # careful! Don't use views otherwise Π.po is overwritten
        x₀[end] = sh.ds[end]
        probΠ = BifurcationProblem(mapΠ, x₀, par)
    elseif Π.po isa BorderedArray || Π.jacobian isa MatrixFree
        po_m = get_time_slices(sh, Π.po)
        x₀ = BorderedArray([_copy(_getindex(po_m, ii)) for ii in 2:M], sh.ds[end]) # TODO: we dont respect the type passed in po.u
        @assert typeof(x₀) == typeof(Π.po)
        JΠ = (x, p) -> dx -> poincaré_jvp(Π, x, p, dx, xₛ)
        probΠ = BifurcationProblem(mapΠ, x₀, par; J = JΠ)
    else
        error("The case of a general AbstractArray for the state space is not handled yet.")
    end

    solΠ = solve(probΠ, Newton(), Π.options)
    ~solΠ.converged && @error "Newton failed!! We did not succeed in computing the Poincaré return map."
    return solΠ.u
end

"""
    _extend(Π::PoincaréMap{<:PeriodicOrbitFunctionalSh}, solΠ, par, xₛ) -> (u, t)

Extract the return point and return time from the Newton solution `solΠ` of the Poincaré return map. It returns the flow `xₛ` stopped at the section.

- For simple shooting (`sh.M == 1`), the return point is obtained by evolving `xₛ` for `tₘ * T⁰`.
- For multiple shooting (`sh.M > 1`), the return point is obtained by evolving the last intermediate
  mesh point of `solΠ` for `tₘ * T⁰`.
- The return time is `T⁰ + (tₘ - sh.ds[end]) * T⁰`.
"""
function _extend(Π::PoincaréMap{ <: PeriodicOrbitFunctionalSh }, solΠ, par, xₛ)
    sh = get_discretization(Π.probpo)
    T⁰ = getperiod(sh, Π.po)
    tₘ = _extract_period(solΠ)
    tᵣ = T⁰ + (tₘ - sh.ds[end]) * T⁰
    M = get_mesh_size(sh)
    if M == 1
        # xs = copy(get_time_slices(sh, Π.po)[:, 1])
        # xᵣ = _evolve_flow_prm(sh, xs, par, tₘ * T⁰).u
        xᵣ = _evolve_flow_prm(Π, xₛ, par, tₘ * T⁰).u
    elseif ~isparallel(sh)
        xᵣ = _evolve_flow_prm(Π, _last_poincare_slice(Π, solΠ), par, tₘ * T⁰).u
    else
        xᵣ = _evolve_flow_prm(Π, _last_poincare_slice(Π, solΠ), par, tₘ * T⁰)[1].u
    end
    return (u = xᵣ, t = tᵣ)
end

_last_poincare_slice(Π::PoincaréMap{ <: PeriodicOrbitFunctionalSh }, x::BorderedArray) = _getindex(get_time_slices(Π, x), get_mesh_size(Π))
_last_poincare_slice(Π::PoincaréMap{ <: PeriodicOrbitFunctionalSh }, x::AbstractVector) = _getindex(get_time_slices(Π, x), get_mesh_size(Π))

"""
$(TYPEDSIGNATURES)

Evaluate the Poincaré return map functional for a collocation-based periodic orbit discretization.
The unknown `u = (u₁, …, u_{m⋅Ntst+1}, T)` contains the time slices `uᵢ ∈ ℝᴺ` of the orbit and the return time `T` as its last entry. Given a starting point `x₁` on the section `Σ`, the functional returns the residual of the system:

- the collocation residual of the vector field on the interior mesh points (computed with `po_residual_bare!`), so the orbit satisfies `ẋ = F(x)`;
- the section condition `x₁ - u[:, 1] = 0` at the first time slice, so the orbit starts at `x₁`;
- the section condition `Σ(u[end-N:end-1], T) = 0` at the last time slice, so the return point lies on the hyperplane `Σ`.

The periodicity condition of the bare collocation problem is replaced by these section conditions.
"""
function poincaré_functional(Π::PoincaréMap{ <: PeriodicOrbitFunctionalColl }, u::AbstractVector, par, x₁)
    coll = get_discretization(Π.probpo)
    um = get_time_slices(coll, u)
    T = getperiod(coll, u, nothing) # we know that it hits the section after time T
    𝒯 = promote_type(VI.scalartype(u), VI.scalartype(x₁))
    result = similar(u, 𝒯)
    resultm = get_time_slices(coll, result)
    po_residual_bare!(coll, resultm, um, T, get_Ls(coll.mesh_cache), par)
    resultm[:, end] .= x₁ .- (@views um[:, 1])
    return vcat(vec(resultm), Π.Σ(um[:, end], T))
end

function _solve(Π::PoincaréMap{ <: PeriodicOrbitFunctionalColl }, xₛ, par)
    # xₛ is close to / belongs to the hyperplane Σ
    # for x near po, this function computes the poincare return map
    # we construct the initial guess
    x₀ = _copy(Π.po)
    mapΠ(x, p) = poincaré_functional(Π, x, p, xₛ)
    probΠ = BifurcationProblem(mapΠ, x₀, par)
    solΠ = solve(probΠ, Newton(), __poincare_solve_options(Π.options))
    ~solΠ.converged && @error "Newton failed!! We did not succeed in computing the Poincaré return map. Residuals = $(solΠ.residuals)"
    return solΠ.u
end

"""
    _extend(Π::PoincaréMap{<:PeriodicOrbitFunctionalColl}, solΠ, par, xₛ) -> (u, t)

Extract the return point and return time from the Newton solution `solΠ` of the Poincaré return map computed by collocation.

- The return point is the last time slice of the orbit: `solΠ[end-N:end-1]` where `N` is the state space dimension.
- The return time is the last entry `tₘ = solΠ[end]` of the solution, which is the period of the collocation solution (the time needed to go from `xₛ` back to the section `Σ`).
"""
function _extend(Π::PoincaréMap{ <: PeriodicOrbitFunctionalColl }, solΠ::AbstractVector, par, xₛ)
    coll = get_discretization(Π.probpo)
    N, _, _ = size(coll)
    T⁰ = getperiod(coll, Π.po)
    tₘ = _extract_period(solΠ)
    tᵣ = tₘ
    return (u = solΠ[end-N:end-1], t = tᵣ)
end

#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Collocation version
#
# The generic derivatives of a `PoincaréMap` (`d1F`, `R01`, `R11`, `d2F`, `d3F`)
# only need evaluations of the flow and of its jets. For a collocation
# discretization, the flow from `x` over a fixed time `T` is the collocation
# solution of
#
#     ẋ = F(x, p),   x(0) = x,
#
# i.e. the Poincaré functional without the section condition and with `T` fixed.
# The methods below implement this so that the shooting formulas can be reused verbatim.
function _evolve_functional_coll(Π::PoincaréMap{ <: PeriodicOrbitFunctionalColl},
                                          u::AbstractVector,
                                          par,
                                          x,
                                          T)
    coll = get_discretization(Π.probpo)
    N, m, Ntst = size(coll)
    um = get_time_slices(u, N, m, Ntst)
    𝒯 = promote_type(VI.scalartype(u), VI.scalartype(x))
    result = similar(u, 𝒯)
    resultm = get_time_slices(result, N, m, Ntst)
    po_residual_bare!(coll, resultm, um, T, get_Ls(coll.mesh_cache), par; compute_phase = Val(false))
    resultm[:, end] .= x .- (@views um[:, 1])
    return result
end

# jacobian associated the the functional (previous function _evolve_functional_coll)
function _evolve_flow_jacobian_coll(Π::PoincaréMap{ <: PeriodicOrbitFunctionalColl},
                                        u::AbstractVector,
                                        par,
                                        T)
    coll = get_discretization(Π.probpo)
    N, m, Ntst = size(coll)
    nJ = N * n_mesh_pts(m, Ntst)
    𝒯 = promote_type(VI.scalartype(u), typeof(T))
    A = zeros(𝒯, nJ + 1, nJ + 1) #TODO: super bad but that's a starter
    po_analytical_jacobian!(A, coll, vcat(u, T), par; _compute_borders = Val(false))
    J =  @views A[1:nJ, 1:nJ]
    # replace the periodicity condition by the initial condition x - u₁
    J[nJ-N+1:nJ, :] .= 0
    for i in 1:N
        J[nJ-N+i, i] = -one(𝒯)
    end
    return J
end

# The linear/eigen solvers stored in `Π.options` may be tailored to another
# problem (e.g. a minimally augmented codim 2 formulation). The collocation
# flow and return map are small dense problems, hence we use the default direct
# solver while keeping the tolerances.
function __poincare_solve_options(optn::NewtonPar)
    return NewtonPar(; tol = optn.tol,
                       max_iterations = optn.max_iterations,
                       verbose = optn.verbose,)# TODO: improve this hack
end

function _evolve_flow_coll(Π::PoincaréMap{ <: PeriodicOrbitFunctionalColl}, x, par, T; u0 = nothing)
    coll = get_discretization(Π.probpo)
    N, m, Ntst = size(coll)
    u0 = isnothing(u0) ? vec(copy(get_time_slices(coll, Π.po))) : copy(u0)
    u0[1:N] .= x
    R(u, p) = _evolve_functional_coll(Π, u, p, x, T)
    J(u, p) = _evolve_flow_jacobian_coll(Π, u, p, T)
    probΠ = BifurcationProblem(R, u0, par; J)
    solΠ = solve(probΠ, Newton(), __poincare_solve_options(Π.options))
    ~solΠ.converged && @error "Newton failed while computing the collocation flow. Residuals = $(solΠ.residuals)"
    return solΠ.u
end

function __sensitivity_coll(A::AbstractMatrix, N::Int, h)
    nJ = size(A, 1)
    𝒯 = promote_type(VI.scalartype(h), eltype(A))
    rhs = zeros(𝒯, nJ)
    rhs[nJ-N+1:nJ] .= h
    return -(A \ rhs)
end

function _evolve_flow_prm(Π::PoincaréMap{ <: PeriodicOrbitFunctionalColl}, ::Val{:SerialdFlow}, x, par, dx, T)
    coll = get_discretization(Π.probpo)
    N, _, _ = size(coll)
    u = _evolve_flow_coll(Π, x, par, T)
    dΠ = _evolve_flow_jacobian_coll(Π, u, par, T)
    dU = __sensitivity_coll(dΠ, N, dx)
    nJ = length(u)
    return (; u = u[nJ-N+1:nJ], du = dU[nJ-N+1:nJ], t = T)
end

function _R01_evolve_flow_prm(Π::PoincaréMap{ <: PeriodicOrbitFunctionalColl}, x, pars, T, lens, p₀)
    coll = get_discretization(Π.probpo)
    N, m, Ntst = size(coll)
    u = _evolve_flow_coll(Π, x, pars, T)
    A = _evolve_flow_jacobian_coll(Π, u, pars, T)
    nJ = length(u)
    um = get_time_slices(u, N, m, Ntst)
    L, _ = get_Ls(coll.mesh_cache)
    pj = get_tmp(coll.cache.gi, u)
    mesh = getmesh(coll)
    # we change the lens of the vector field
    VF = re_make(coll.prob_vf; lens)
    𝒯 = promote_type(eltype(A), VI.scalartype(u))
    rhs = zeros(𝒯, nJ)
    rg = UnitRange(1, m+1)
    irow = 1
    for j in 1:Ntst
        dt = (mesh[j+1] - mesh[j]) / 2
        α = T * dt
        LA.mul!(pj, um[:, rg], L)
        for l in 1:m
            dp = R01(VF, pj[:, l], pars)
            rhs[irow:irow+N-1] .= -α .* dp
            irow += N
        end
        rg = rg .+ m
    end
    dU = -(A \ rhs)
    return dU[nJ-N+1:nJ]
end

function _R11_evolve_flow_prm(Π::PoincaréMap{ <: PeriodicOrbitFunctionalColl}, x, pars, dx, T, lens, p₀) # can we do better?
    δ = getdelta(get_discretization(Π.probpo))
    yp = _evolve_flow_prm(Π, Val(:SerialdFlow), x, set(pars, lens, p₀ + δ), dx, T).du
    ym = _evolve_flow_prm(Π, Val(:SerialdFlow), x, set(pars, lens, p₀ - δ), dx, T).du
    return (yp .- ym) ./ (2δ)
end

function _R20_evolve_flow_prm(Π::PoincaréMap{ <: PeriodicOrbitFunctionalColl}, x, pars, h1, h2, T)
    coll = get_discretization(Π.probpo)
    N, _, _ = size(coll)
    u = _evolve_flow_coll(Π, x, pars, T)
    dΠ = _evolve_flow_jacobian_coll(Π, u, pars, T)
    nJ = length(u)
    U1 = __sensitivity_coll(dΠ, N, h1)
    U2 = __sensitivity_coll(dΠ, N, h2)
    f(z) = _evolve_functional_coll(Π, z, pars, x, T)
    U12 = -(dΠ \ d2PO(f, u, U1, U2))
    return U12[nJ-N+1:nJ]
end

function _R30_evolve_flow_prm(Π::PoincaréMap{ <: PeriodicOrbitFunctionalColl}, x, pars, h1, h2, h3, T)
    coll = get_discretization(Π.probpo)
    N, _, _ = size(coll)
    u = _evolve_flow_coll(Π, x, pars, T)
    A = _evolve_flow_jacobian_coll(Π, u, pars, T)
    nJ = length(u)
    U1 = __sensitivity_coll(A, N, h1)
    U2 = __sensitivity_coll(A, N, h2)
    U3 = __sensitivity_coll(A, N, h3)
    f(z) = _evolve_functional_coll(Π, z, pars, x, T)
    U12 = -(A \ d2PO(f, u, U1, U2))
    U13 = -(A \ d2PO(f, u, U1, U3))
    U23 = -(A \ d2PO(f, u, U2, U3))
    B = d2PO(f, u, U1, U23) .+ d2PO(f, u, U2, U13) .+ d2PO(f, u, U12, U3) .+ d3PO(f, u, U1, U2, U3)
    U123 = -(A \ B)
    return U123[nJ-N+1:nJ]
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
_evolve_flow_prm(Π::PoincaréMap{ <: PeriodicOrbitFunctionalSh}, args...) = evolve(get_discretization(Π.probpo).flow, args...)
_R01_evolve_flow_prm(Π::PoincaréMap{ <: PeriodicOrbitFunctionalSh}, x, pars, t, lens, p₀)      = R01(get_discretization(Π.probpo).flow, x, pars, t, lens, p₀)
_R11_evolve_flow_prm(Π::PoincaréMap{ <: PeriodicOrbitFunctionalSh}, x, pars, dx, t, lens, p₀)  = R11(get_discretization(Π.probpo).flow, x, pars, dx, t, lens, p₀)
_R20_evolve_flow_prm(Π::PoincaréMap{ <: PeriodicOrbitFunctionalSh}, x, pars, dx1, dx2, t)      = R20(get_discretization(Π.probpo).flow, x, pars, dx1, dx2, t)
_R30_evolve_flow_prm(Π::PoincaréMap{ <: PeriodicOrbitFunctionalSh}, x, pars, dx1, dx2, dx3, t) = R30(get_discretization(Π.probpo).flow, x, pars, dx1, dx2, dx3, t)

# JVP of ::PoincaréMap
function d1F(Π::PoincaréMap, x, pars, h)
    @assert length(x) == length(h)
    disc = get_discretization(Π.probpo)
    normal = Π.Σ.normal
    Πx, tΣ = Π(x, pars)
    Fx = _vector_field_prm(disc, Πx, pars)
    y = _evolve_flow_prm(Π, Val(:SerialdFlow), x, pars, h, tΣ).du
    # differential of return time
    ∂th = - VI.inner(normal, y) / VI.inner(normal, Fx)
    out = @. y + ∂th * Fx
    return (u = out, t = ∂th)
end

function d1F_adjoint(Π::PoincaréMap, x, pars, w, σ = zero(VI.scalartype(w)))
    disc = get_discretization(Π.probpo)
    normal = Π.Σ.normal

    Πx, tΣ = Π(x, pars)
    Fx = _vector_field_prm(disc, Πx, pars)

    α = VI.inner(normal, Fx)
    ŵ = VI.add(w, normal, -(VI.inner(w, Fx) + σ) / α)

    return vjp(get_discretization(Π.probpo).flow, x, pars, ŵ, tΣ).du
end

"""
$(TYPEDSIGNATURES)

Derivative ``\\frac{\\partial}{\\partial p}`` of the Poincaré return map ``\\Pi`` and return time `t_\\Sigma`.
The parameter axis is specified by `lens`, which defaults to `getlens(disc)`.

Returns `(∂Π/∂p, ∂t/∂p)`.
"""
function R01(Π::PoincaréMap, x, pars, lens = getlens(get_discretization(Π.probpo)))
    disc = get_discretization(Π.probpo)
    normal = Π.Σ.normal
    p₀ = _get(pars, lens)

    Πx, tΣ = Π(x, pars)
    Fx₀ = _vector_field_prm(disc, Πx, pars)

    ∂ϕ_∂p = _R01_evolve_flow_prm(Π, x, pars, tΣ, lens, p₀)
    ∂t_∂p = -LA.dot(normal, ∂ϕ_∂p) / LA.dot(normal, Fx₀)
    ∂Π_∂p = @. ∂ϕ_∂p + Fx₀ * ∂t_∂p
    return (u = ∂Π_∂p, t = ∂t_∂p)
end

"""
$(TYPEDSIGNATURES)

Mixed partial derivative ``\\frac{\\partial}{\\partial p} [\\frac{\\partial \\Pi}{\\partial x} \\cdot h_1]`` of the Poincaré return map.
The parameter axis is specified by `lens`, which defaults to `getlens(disc)`.
"""
function R11(Π::PoincaréMap, x, pars, h₁, lens = getlens(get_discretization(Π.probpo)))
    disc = get_discretization(Π.probpo)
    normal = Π.Σ.normal
    p₀ = _get(pars, lens)

    Πx, tΣ = Π(x, pars)
    Fx₀ = _vector_field_prm(disc, Πx, pars)
    VF(z) = _vector_field_prm(disc, z, pars)
    dvf(z,h) = _dF_vector_field(disc, z, pars, h)

    # ∂Π/∂p and ∂t/∂p
    r01 = R01(Π, x, pars, lens)
    ∂Π_∂p = r01.u; ∂t_∂p = r01.t

    # d1F at the base point
    y₀ = _evolve_flow_prm(Π, Val(:SerialdFlow), x, pars, h₁, tΣ).du
    ∂th₀ = -VI.inner(normal, y₀) / VI.inner(normal, Fx₀)

    # ∂y/∂p = ∂²ϕ/∂x∂p·h₁ + dvf(Πx, y₀) * ∂t/∂p
    ∂²ϕ_∂x∂p_h₁ = _R11_evolve_flow_prm(Π, x, pars, h₁, tΣ, lens, p₀)
    ∂y_∂p = ∂²ϕ_∂x∂p_h₁ .+ dvf(Πx, y₀) .* ∂t_∂p

    # ∂Fx/∂p = dvf(Πx, ∂Π_∂p) + ∂VF/∂p
    # ∂VF_∂p = ForwardDiff.derivative(p -> _vector_field_prm(disc, Πx, set(pars, lens, p)), p₀)
    δ = getdelta(disc)
    ∂VF_∂p = (_vector_field_prm(disc, Πx, set(pars, lens, p₀ + δ)) .- 
              _vector_field_prm(disc, Πx, set(pars, lens, p₀ - δ))) ./ (2δ)
    ∂Fx_∂p = dvf(Πx, ∂Π_∂p) .+ ∂VF_∂p

    # ∂(∂th)/∂p = -(n·∂y/∂p * n·Fx₀ - n·y₀ * n·∂Fx_∂p) / (n·Fx₀)²
    n_Fx₀ = VI.inner(normal, Fx₀)
    ∂∂th_∂p = -(VI.inner(normal, ∂y_∂p) * n_Fx₀ - VI.inner(normal, y₀) * VI.inner(normal, ∂Fx_∂p)) / n_Fx₀^2

    return (u = (@. ∂y_∂p + ∂∂th_∂p * Fx₀ + ∂th₀ * ∂Fx_∂p), t = nothing)
end

"""
$(TYPEDSIGNATURES)

Compute the monodromy matrix of the Poincaré Return Map. It returns a dense matrix `Matrix{𝒯p}` where `𝒯p` is the promotion of the type `𝒯` of `x` with the type of the parameter value.
"""
function jacobian(Π::PoincaréMap{ <: PeriodicOrbitFunctionalSh}, x::AbstractVector{𝒯}, pars) where {𝒯}
    jacobian = Π.jacobian
    if jacobian == MatrixFree()
        return dx -> d1F(Π, x, pars, dx).u
    end
    return jacobian_poincarémap(Π, x, pars)
end

function jacobian(Π::PoincaréMap{ <: PeriodicOrbitFunctionalColl}, x, pars)
    return jacobian_poincarémap(Π, x, pars)
end

function jacobian_poincarémap(Π::PoincaréMap, x::AbstractVector{𝒯}, pars) where {𝒯}
    disc = get_discretization(Π.probpo)
    normal = Π.Σ.normal

    Πx, tΣ = Π(x, pars)
    Fx = _vector_field_prm(disc, Πx, pars)

    N = length(x)
    𝒯p = promote_type(𝒯, typeof(_get(pars, getlens(disc))))
    Mono = zeros(𝒯p, N, N)
    h = VI.zerovector(x, 𝒯p)
    for i in eachindex(h)
        h[i] += 1
        y = _evolve_flow_prm(Π, Val(:SerialdFlow), x, pars, h, tΣ).du
        # differential of return time
        ∂th = - VI.inner(normal, y) / VI.inner(normal, Fx)
        out = @. y + ∂th * Fx
        Mono[:, i] .= out
        h[i] -= 1
    end
    return Mono
end

function d2F(Π::PoincaréMap, x, pars, h₁, h₂)
    @assert length(x) == length(h₁) == length(h₂)
    disc = get_discretization(Π.probpo)
    normal = Π.Σ.normal
    VF(z) = _vector_field_prm(disc, z, pars)
    dvf(z,h) = _dF_vector_field(disc, z, pars, h)

    Πx, tΣ = Π(x, pars)
    Fx = _vector_field_prm(disc, Πx, pars)
    ∂Πh2, ∂th2 = d1F(Π, x, pars, h₂) # TODO: not good, we recompute this a lot

    ∂ϕ(z,h) = _evolve_flow_prm(Π, Val(:SerialdFlow), z, pars, h, tΣ).du
    ∂2ϕ(z,h1,h2) = _R20_evolve_flow_prm(Π, z, pars, h1, h2, tΣ)

    ∂ϕh1 = ∂ϕ(x, h₁)
    ∂2ϕh12 = ∂2ϕ(x, h₁, h₂)

    # differentials of return times
    ∂th1 = -VI.inner(normal, ∂ϕh1) / VI.inner(normal, Fx)
    y = dvf(Πx, ∂Πh2) .* ∂th1 .+ ∂2ϕh12 .+ dvf(Πx, ∂ϕh1) .* ∂th2
    ∂2t = -VI.inner(normal, y) / VI.inner(normal, Fx)
    y .+= ∂2t .* Fx

    abs(VI.inner(normal, y)) > 1e-10 && @error "[d2F-PoincaréMap] This dot product <normal, y> is not zero, $(abs(VI.inner(normal, y)))"

    return (u = y, t = ∂2t)
end

function d3F(Π::PoincaréMap, x, pars, h₁, h₂, h₃)
    @assert length(x) == length(h₁) == length(h₂) == length(h₃)
    disc = get_discretization(Π.probpo)
    normal = Π.Σ.normal
    Πx, tΣ = Π(x, pars)

    VF(z) = _vector_field_prm(disc, z, pars)
    dvf(z,h) = _dF_vector_field(disc, z, pars, h)
    d2vf(z,h1,h2) = _d2F_vector_field(disc, z, pars, h1, h2)

    ∂ϕ(z,h) = _evolve_flow_prm(Π, Val(:SerialdFlow), z, pars, h, tΣ).du
    ∂2ϕ(z,h1,h2) = _R20_evolve_flow_prm(Π, z, pars, h1, h2, tΣ)
    ∂3ϕ(z,h1,h2,h3) = _R30_evolve_flow_prm(Π, z, pars, h1, h2, h3, tΣ)

    _, ∂th1 = d1F(Π, x, pars, h₁)
    ∂Πh2, ∂th2 = d1F(Π, x, pars, h₂)
    ∂Πh3, ∂th3 = d1F(Π, x, pars, h₃)

    ∂2Πh23, ∂2t23 = d2F(Π, x, pars, h₂, h₃)
    ∂2t12  = d2F(Π, x, pars, h₁, h₂).t
    ∂2t13  = d2F(Π, x, pars, h₁, h₃).t

    Fx = VF(Πx)
    ∂2FΠh23 = d2vf(Πx, ∂Πh2, ∂Πh3)

    ∂ϕh1 = ∂ϕ(x, h₁)
    ∂ϕh2 = ∂ϕ(x, h₂)

    ∂2ϕ12  = ∂2ϕ(x, h₁, h₂)
    ∂3ϕ123 = ∂3ϕ(x, h₁, h₂, h₃)

    ∂2ϕt13 = ∂2ϕ(x, h₁, h₃) .+ dvf(Πx, ∂ϕh1) .* ∂th3

    y = ∂2FΠh23 .* ∂th1 .+
            dvf(Πx, ∂2Πh23) .* ∂th1 .+
            dvf(Πx, ∂Πh2) .* ∂2t13

    y .+= dvf(Πx, ∂Πh3) .* ∂2t12

    # differential ∂(d2ϕ)|t=t(x)
    y .+= ∂3ϕ123 .+ (d2vf(Πx, ∂ϕh1, ∂ϕh2) .+ dvf(Πx, ∂2ϕ12)) .* ∂th3

    # last bit
    y .+= d2vf(Πx, ∂ϕh1, ∂Πh3) .* ∂th2 .+
           dvf(Πx, ∂2ϕt13) .* ∂th2 .+
           dvf(Πx, ∂ϕh1) .* ∂2t23

    # we compute dτ(x)[h₁, h₂, h₃]
    ∂3t = -VI.inner(normal, y) / VI.inner(normal, Fx)
    out = y .+ ∂3t .* Fx

    abs(VI.inner(normal, out)) > 1e-10 && @error "This product <normal, out> is not zero $(abs(VI.inner(normal, out))) > 1e-10"
    return (u = out, t = ∂3t)
end
