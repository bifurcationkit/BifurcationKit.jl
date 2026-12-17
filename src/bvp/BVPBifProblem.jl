# BVP Bifurcation Problem
#
# This file defines the BVPBifProblem struct which wraps a DiscretizedBVP
# for use with BifurcationKit's continuation and bifurcation algorithms.

import BifurcationKit: AbstractBifurcationProblem, 
                       save_solution_default,
                       plot_solution, record_from_solution, save_solution, update!,
                       _getvectortype, getu0, getparams, getlens, getparam, setparam, _get,
                       is_symmetric, re_make, set,
                       residual, residual!, jacobian, isinplace
"""
$(TYPEDEF)

Structure to hold a BVP bifurcation problem for computing periodic orbits.

## Fields

$(TYPEDFIELDS)

## Methods

- `re_make(pb; kwargs...)` modify a bifurcation problem
- `getu0(pb)` calls `pb.u0`
- `getparams(pb)` calls `pb.params`
- `getlens(pb)` calls `pb.lens`
- `getparam(pb)` calls `get(pb.params, pb.lens)`
- `setparam(pb, p0)` calls `set(pb.params, pb.lens, p0)`
- `record_from_solution(pb)` calls `pb.recordFromSolution`
- `plot_solution(pb)` calls `pb.plotSolution`
- `residual(pb, x, p)` computes the BVP residual
- `residual!(pb, o, x, p)` computes the BVP residual in-place
- `jacobian(pb, x, p)` computes the BVP jacobian

## Constructors

- `BVPBifProblem(d_bvp, u0, params, lens; kwargs...)` where `d_bvp` is a `DiscretizedBVP`
"""
struct BVPBifProblem{Tbvp <: AbstractDiscretizedBVP, Tjac, Tu, Tp, Tl, Tplot, Trec, Tupdate} <: AbstractBVPBifProblem
    "The discretized BVP"
    d_bvp::Tbvp
    "The jacobian (type or function)"
    jacobian::Tjac
    "Initial guess"
    u0::Tu
    "Parameters"
    params::Tp
    "Lens for continuation parameter"
    lens::Tl
    "Function to plot solutions"
    plotSolution::Tplot
    "Function to record from solution"
    recordFromSolution::Trec
    "Function to update the problem"
    update!::Tupdate
end

"""
$(TYPEDSIGNATURES)

Create a `BVPBifProblem` from a discretized BVP.

## Arguments
- `d_bvp::DiscretizedBVP`: The discretized BVP
- `u0`: Initial guess for the solution
- `params`: [Optional] Parameters for the problem 
- `lens`: [Optional] Optic for the continuation parameter (e.g., `@optic _.μ`)

## Keyword Arguments
- `jacobian`: Jacobian type (default: `AutoDiffDense()`)
- `record_from_solution`: Function to record from solution (default: `nothing`, falls back to recording the norm)
- `plot_solution`: Function to plot solution (default: Nothing)
- `update!`: Function to update the problem (default: `update_default`)

## Example
```julia
model = BVPModel(F, g; n=2)
disc = Trapeze(M=100)
d_bvp = discretize(model, disc)

x0 = generate_solution(d_bvp, t -> [cos(t), sin(t)])
prob = BVPBifProblem(d_bvp, x0, (μ=1.0,), (@optic _.μ))

# Now use with newton/continuation
sol = newton(prob, NewtonPar())
br = continuation(prob, PALC(), ContinuationPar())
```
"""
function BVPBifProblem(
    d_bvp::AbstractDiscretizedBVP,
    u0,
    params,
    lens;
    jacobian = AutoDiffDense(),
    record_from_solution = BK.record_sol_default, # default value used for dispatch
    plot_solution = BK.plot_default,
    update! = BK.update_default
)
    return BVPBifProblem(
        d_bvp,
        jacobian,
        u0,
        params,
        lens,
        plot_solution,
        record_from_solution,
        update!
    )
end

#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Interface methods required by BifurcationKit
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# Get the vector type
_getvectortype(::BVPBifProblem{Tbvp, Tjac, Tu}) where {Tbvp, Tjac, Tu} = Tu
# Accessor methods
getu0(prob::BVPBifProblem) = prob.u0
getparams(prob::BVPBifProblem{Tbvp, Tjac, Tu}) where {Tbvp, Tjac, Tu} = prob.params # Careful: specific type definition suggested by Aqua.jl to avoid ambiguities
getparams(prob::BVPBifProblem{Tbvp, Tjac, Tu, Nothing}) where {Tbvp, Tjac, Tu} = getparams(get_bvp(prob))
getlens(prob::BVPBifProblem{Tbvp, Tjac, Tu, Tp}) where {Tbvp, Tjac, Tu, Tp} = prob.lens # Careful: specific type definition suggested by Aqua.jl to avoid ambiguities
getlens(prob::BVPBifProblem{Tbvp, Tjac, Tu, Tp, Nothing}) where {Tbvp, Tjac, Tu, Tp} = getlens(get_bvp(prob))
getparam(prob::BVPBifProblem) = _get(getparams(prob), getlens(prob))
setparam(prob::BVPBifProblem, p0) = set(getparams(prob), getlens(prob), p0)
isinplace(::BVPBifProblem) = false

# Recording and plotting, based on dispatch
BK.plot_solution(prob::BVPBifProblem{Tbvp, Tjac, Tu, Tp, Tl, Tplot}) where {Tbvp, Tjac, Tu, Tp, Tl, Tplot} = prob.plotSolution
BK.plot_solution(prob::BVPBifProblem{Tbvp, Tjac, Tu, Tp, Tl, Nothing}) where {Tbvp, Tjac, Tu, Tp, Tl} = BK.plot_solution(get_bvp(prob))

BK.record_from_solution(prob::BVPBifProblem, x, p; k...) = prob.recordFromSolution(x, p; k...)
BK.record_from_solution(prob::BVPBifProblem{Tbvp, Tjac, Tu, Tp, Tl, Tplot, Nothing}) where {Tbvp, Tjac, Tu, Tp, Tl, Tplot} = BK.record_from_solution(get_bvp(prob))
@inline BK.update!(prob::BVPBifProblem, args...; kwargs...) = prob.update!(prob, args...; kwargs...)

# Residual - delegate to the DiscretizedBVP
residual(prob::BVPBifProblem, x, p) = bvp_residual(get_bvp(prob), x, p)

function residual!(prob::BVPBifProblem, o, x, p)
    BK._copyto!(o, bvp_residual(get_bvp(prob), x, p))
    return o
end

# Adjoint Support (required for branch switching and normal forms)
# For now, we assume no easy adjoint is available for arbitrary BVPs
import ..BifurcationKit: has_adjoint, getdelta, BifFunction, dF, d2F, d3F, R01, R02, R11
has_adjoint(::BVPBifProblem) = false
getdelta(::BVPBifProblem) = 1e-8 # TODO remove this hack

# Differentials (required for normal forms)
function dF(prob::BVPBifProblem, x, p, dx)
    FD.derivative(t -> residual(prob, x .+ t .* dx, p), zero(eltype(x)))
end

function d2F(prob::BVPBifProblem, x, p, dx1, dx2)
    FD.derivative(t -> dF(prob, x .+ t .* dx2, p, dx1), zero(eltype(x)))
end

function d3F(prob::BVPBifProblem, x, p, dx1, dx2, dx3)
    FD.derivative(t -> d2F(prob, x .+ t .* dx3, p, dx1, dx2), zero(eltype(x)))
end
# Jacobian - dispatch on AutoDiffDense (default behavior)
jacobian(prob::BVPBifProblem, x, p) = bvp_jacobian(get_bvp(prob), prob.jacobian, x, p)

R01(prob::BVPBifProblem, x, p; δ = getdelta(prob)) = R01(BK.FiniteDifferences(), prob, x, p; δ)
R02(prob::BVPBifProblem, x, p; δ = getdelta(prob)) = R02(BK.FiniteDifferences(), prob, x, p; δ)
R11(prob::BVPBifProblem, x, p, dx; δ = getdelta(prob)) = R11(BK.FiniteDifferences(), prob, x, p, dx; δ)

# is_symmetric defaults to false
is_symmetric(::BVPBifProblem) = false

# re_make for modifying the problem
function re_make(prob::BVPBifProblem; 
    d_bvp = prob.d_bvp,
    jacobian = prob.jacobian,
    u0 = getu0(prob),
    params = getparams(prob),
    lens = getlens(prob),
    plot_solution = plot_solution(prob),
    record_from_solution = record_from_solution(prob),
    update! = prob.update!
)
    return BVPBifProblem(
        d_bvp,
        jacobian,
        u0,
        params,
        lens,
        plot_solution,
        record_from_solution,
        update!
    )
end

#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Helper functions specific to BVP problems
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

"""
$(TYPEDSIGNATURES)

Get the underlying DiscretizedBVP from a BVPBifProblem.
"""
get_bvp(prob::BVPBifProblem) = prob.d_bvp
get_solution_bvp(br::BK.AbstractBranchResult, ind::Int) = get_solution_bvp(BK.getprob(br), br.sol[ind].x, BK.setparam(br, br.sol[ind].p))
get_solution_bvp(prob::BVPBifProblem, x, p) = get_solution_bvp(get_bvp(prob), x, p)
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# save_solution functions specific to BVP problems
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
save_solution(prob::BVPBifProblem, x, p) = save_solution(prob.d_bvp, x, p)
save_solution(::DiscretizedBVP, x, _) = x

function save_solution(bvp::DiscretizedBVP{<: BVPModel, <: Collocation}, x, pars) # TODO: duplicate of existing function
    disc = get_discretizer(bvp)
    mesh_cache = get_mesh_cache(bvp)
    if meshadapt(disc)
        return BK.BVPSavedSolutionAndState(copy(get_times(mesh_cache)),
                x,
                copy(getmesh(mesh_cache)),
                nothing,  # pure BVP has no phase condition section
                )
    else
        return x
    end
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
function (sol::BVPInterpolation{ <: DiscretizedBVP{ Tmodel, <: Collocation}})(t0) where {Tmodel}
    d_bvp = sol.pb
    model = get_model(d_bvp)
    mesh_cache = get_mesh_cache(d_bvp)
    interval = get_time_interval(model)
    δT = interval[2] - interval[1]
    xm = get_time_slices(d_bvp, getx(sol))
    __interpolate_posolution(mesh_cache, t0, xm, δT)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
function BK.update!(prob::BVPBifProblem{ <: DiscretizedBVP{ Tmodel, <: Collocation}}, 
                    x::BVPSavedSolutionAndState) where {Tmodel <: BVPModel}
    d_bvp = get_bvp(prob)
    mesh_cache = get_mesh_cache(d_bvp)
    BK.update_mesh!(mesh_cache, x._mesh)
    return true
end

BK.updatesection!(prob::BVPBifProblem, x, par) = BK.updatesection!(get_bvp(prob), x, par)
BK.updatesection!(::DiscretizedBVP, x, par) = nothing
# For DiscretizedPO: the concrete updatesection!(::DiscretizedPO{<:POModel,<:Collocation}, ...)
# defined in bvp/collocation/section.jl will be found by dispatch automatically.

function __update_bvp_coll!(d_bvp::DiscretizedPO{<:BVPModel, <:Collocation}, bvpsol, params,
                            iter::BK.AbstractContinuationIterable, state::BK.ContState,
                            update_pred = true)
    disc = get_discretizer(d_bvp)
    if meshadapt(disc) == false
        return true
    end

    model = get_model(d_bvp)
    interval = get_time_interval(model)
    δT = interval[2] - interval[1]
    mesh_cache = get_mesh_cache(d_bvp)
    n = state_dimension(d_bvp)
    has_mesh_been_updated = false
    update_every_step = disc.update_every_step
    step = state.step
    if BK.converged(state) &&
            BK.in_bisection(state) == false &&
            BK.mod_counter(step, update_every_step) &&
            step > 2
        @debug "[Collocation] update mesh"
        has_mesh_been_updated = true
        # we keep a copy of the old mesh so that the tangent
        # can be re-interpolated onto the new mesh after the adaptation.
        mesh_cache_old = deepcopy(mesh_cache)
        old_bvp = BK._copy(bvpsol) # avoid possible overwrite in compute_error!
        ####################################
        # get solution, we copy x because it is overwritten at the end of this function
        sol = BVPInterpolation(deepcopy(d_bvp), copy(old_bvp), nothing)
        adapt = _compute_error!(mesh_cache, n, sol, old_bvp, δT;
                            verbosity = disc.verbose_mesh_adapt,
                            K = disc.K)
        if ~adapt.success # stop continuation if mesh adaptation fails
            # don't worry: in this case, mesh_cache was not touched.
            return false
        end
        # update solution
        newsol = generate_solution(d_bvp, sol)
        old_bvp .= newsol
    end
    if BK.converged(state) &&
            BK.in_bisection(state) == false &&
            BK.mod_counter(step, update_every_step)
        @debug "[Collocation] update section"
        BK.updatesection!(d_bvp, bvpsol, params)
    end
    if has_mesh_been_updated && update_pred
        # we re-interpolate the tangent onto the new mesh and update the predictor
        # without recomputing the tangent (which would mix different meshes).
        # The last component of the tangent (period) is not affected by the mesh.
        @debug "[collocation] update predictor"
        τu = BK._copy(state.τ.u)
        τm = get_time_slices(d_bvp, τu) # time slices on the old mesh
        τinterp = t -> __interpolate_posolution(mesh_cache_old, t, τm, δT)
        τnew = generate_solution(d_bvp, τinterp, δT)
        state.τ.u[1:end-1] .= τnew[1:end-1]
        BK.update_predictor!(state, iter)
    end
    return true
end

struct UpdateFunctionForPOFunctional end

function (::UpdateFunctionForPOFunctional)(
        prob::BVPBifProblem{<:DiscretizedPO{<:BVPModel, <:Collocation}},
        iter::BK.ContIterable,
        state::BK.ContState;
        update_pred = true)
    d_po  = get_bvp(prob)
    po    = BK._copy(BK.getx(state))
    params = BK.getparams(iter, state)
    __update_bvp_coll!(d_po, po, params, iter, state, update_pred)
end

function (::UpdateFunctionForPOFunctional)(
        prob::BVPBifProblem{<:DiscretizedPO{<:BVPModel, <:Collocation}},
        iter::BK.ContIterable{Tkind},
        state::BK.ContState;
        update_pred = true) where {Tkind <: BK.AbstractTwoParamCont}
    d_po = get_bvp(prob)
    Z    = BK.getsolution(state)
    𝐌𝐚   = BK.get_formulation(BK.getprob(iter))
    po   = BK.getvec(Z.u, 𝐌𝐚)
    params = BK.getparams(iter, state)
    __update_bvp_coll!(d_po, po, params, iter, state, false)
end

"""
    POBifProblem(d_po, u0, params, lens; kwargs...)

Constructeur de confort pour les orbites périodiques. Équivalent à
`BVPBifProblem` avec `update! = UpdateFunctionForPOFunctional()`.
"""
function POBifProblem(
        d_po::AbstractDiscretizedPO,
        u0,
        params,
        lens;
        jacobian = BK.AutoDiffDense(),
        kwargs...)
    BVPBifProblem(
        d_po, u0, params, lens;
        update! = UpdateFunctionForPOFunctional(),
        jacobian = jacobian,
        kwargs...)
end