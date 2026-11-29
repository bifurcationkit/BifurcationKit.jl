abstract type AbstractBranchResult end
abstract type AbstractResult{Tkind, Tprob} <: AbstractBranchResult end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# functions used in record_from_solution
"""
[Internal] Transform the result of `record_from_solution` into a named tuple.
"""
_namedrecordfromsol(x) = (x = x,)
_namedrecordfromsol(x::Real) = (x = x,)
_namedrecordfromsol(x::NamedTuple) = x
_namedrecordfromsol(x::Tuple) = (;zip((Symbol("x$i") for i in eachindex(x)), x)...)

"""
[Internal] Merge the result of `record_from_solution` with a named tuple.
"""
_mergewithrecordfromuser(x, a::NamedTuple) = merge(_namedrecordfromsol(x), a)
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
`BifurcationKit.ReturnCode` is the standard return code enum interface for the BifurcationKit interface.
Return codes are notes given by the solvers to indicate the state of the solution, for example whether it successfully solved the equations, whether it failed to solve the equations, and importantly, why it exited.

## Using `BifurcationKit.ReturnCode`

`BifurcationKit.ReturnCode` uses the interface of [EnumX.jl](https://github.com/fredrikekre/EnumX.jl) and thus inherits all of the behaviors of being an EnumX. This includes the Enum type itself being referred to as `BifurcationKit.ReturnCode.T`, and each constituent enum state being accessed as a module property, for example BifurcationKit.ReturnCode.EmptyReturnCode`.

## Properties
- `successful_retcode(retcode::ReturnCode.T)`: Determines whether the output enum is considered a success state of the solver, i.e. the solver successfully solved the equations. `ReturnCode.EmptyReturnCode` is the most basic form, simply declaring that it was successful, but many more informative success return codes exist as well.

When two branches are concatenated, their retcodes are combined with [`_RETCODE_CONCAT_MATRIX`](@ref): `ReturnCode.DsLessThanMin` is absorbing and, between successful retcodes, the most informative one is kept.
"""
EnumX.@enumx ReturnCode begin
    EmptyReturnCode
    "Stopped by a finalizer."
    Finalized
    "Reached continuation max steps."
    MaxSteps
    "Stopped by ds smaller than ContinuationPar.dsmin"
    DsLessThanMin
    "Parameter boundary hit."
    BoundaryHit
end

"""
$(TYPEDSIGNATURES)

Return `true` when `retcode` corresponds to a successful termination.
"""
function successful_retcode(retcode::ReturnCode.T)
    return  retcode == ReturnCode.EmptyReturnCode ||
            retcode == ReturnCode.Finalized ||
            retcode == ReturnCode.MaxSteps ||
            retcode == ReturnCode.BoundaryHit
end

"""
Matrix giving the plausible combination of two [`ReturnCode`](@ref)s when concatenating branches. The combination is symmetric.
"""
const _RETCODE_CONCAT_MATRIX = ReturnCode.T[
    ReturnCode.EmptyReturnCode   ReturnCode.Finalized     ReturnCode.MaxSteps      ReturnCode.DsLessThanMin  ReturnCode.BoundaryHit;
    ReturnCode.Finalized         ReturnCode.Finalized     ReturnCode.MaxSteps      ReturnCode.DsLessThanMin  ReturnCode.BoundaryHit;
    ReturnCode.MaxSteps          ReturnCode.MaxSteps      ReturnCode.MaxSteps      ReturnCode.DsLessThanMin  ReturnCode.BoundaryHit;
    ReturnCode.DsLessThanMin     ReturnCode.DsLessThanMin ReturnCode.DsLessThanMin ReturnCode.DsLessThanMin  ReturnCode.DsLessThanMin;
    ReturnCode.BoundaryHit       ReturnCode.BoundaryHit   ReturnCode.BoundaryHit   ReturnCode.DsLessThanMin  ReturnCode.BoundaryHit
]

"""
$(TYPEDSIGNATURES)

Combine the retcodes `rc1` and `rc2` of two concatenated branches. See [`_RETCODE_CONCAT_MATRIX`](@ref) for the combination rule.
"""
@inline _combine_retcodes(rc1::ReturnCode.T, rc2::ReturnCode.T) = _RETCODE_CONCAT_MATRIX[Int(rc1) + 1, Int(rc2) + 1]
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDEF)

Structure which holds the results after a call to [`continuation`](@ref).

You can see the propertynames of a result `br` by using `propertynames(br)` or `propertynames(br.branch)`.

# Internal fields

$(TYPEDFIELDS)

# Associated methods
- `length(br)` number of the continuation steps.
- `show(br)` display information about the branch.
- `propertynames(br)` give the propertynames of a result.
- `eigenvals(br, ind)` returns the eigenvalues for the ind-th continuation step.
- `eigenvec(br, ind, indev)` returns the indev-th eigenvector for the ind-th continuation step.
- `get_normal_form(br, ind)` compute the normal form of the ind-th points in `br.specialpoint`.
- `getlens(br)` return the parameter axis used for the branch.
- `get_lenses(br)` return the parameter two axis used for the branch when 2 parameters continuation is used (Fold, Hopf, NS, PD).
- `get_solx(br, k)` returns the k-th solution on the branch.
- `get_solp(br, k)` returns the parameter  value associated with k-th solution on the branch.
- `getparams(br)` Parameters passed to continuation and used in the equation `F(x, par) = 0`.
- `getparams(br, ind)` Parameters passed to continuation and used in the equation `F(x, par) = 0` for the ind-th continuation step.
- `setparam(br, p0)` set the parameter value `p0` according to `::Lens` for the parameters of the problem `getprob(br)`.
- `getlens(br)` get the lens used for the computation of the branch.
- `eigenvals(br, ind)` give the eigenvalues at continuation step `ind`.
- `eigenvalsfrombif(br, ind)` give the eigenvalues at bifurcation point index `ind`.
- `BifurcationKit._merge(br1, br2)` merge twos branches into a single `ContResult`.
- `type(br, ind)` returns the type of the ind-th bifurcation point.
- `br[k+1]` gives information about the k-th step. A typical run yields the following.
- `get_solution(br, ind)` returns the ind-th solution.
- `getcontparams(br)` return the continuation parameters.
```
julia> br[1]
(x = 0.0, param = 0.1, itnewton = 0, itlinear = 0, ds = -0.01, n_unstable = 2, n_imag = 2, stable = false, step = 0, eigenvals = ComplexF64[0.1 - 1.0im, 0.1 + 1.0im], eigenvecs = ComplexF64[0.7071067811865475 - 0.0im 0.7071067811865475 + 0.0im; 0.0 + 0.7071067811865475im 0.0 - 0.7071067811865475im])
```
which provides the value `param` of the parameter of the current point, its stability, information on the newton iterations, etc. The fields can be retrieved using `propertynames(br.branch)`. This information is stored in `br.branch` which is a `StructArray`. You can thus extract the vector of parameters along the branch as
```
julia> br.param
10-element Vector{Float64}:
 0.1
 0.08585786437626905
 0.06464466094067263
 0.03282485578727799
-1.2623798512809007e-5
-0.07160718539365075
-0.17899902778635765
-0.3204203840236672
-0.4618417402609767
-0.5
```
- `continuation(br, ind)` performs automatic branch switching (aBS) from ind-th bifurcation point. Typically branching from equilibrium to equilibrium, or periodic orbit to periodic orbit.
- `continuation(br, ind, lens2)` performs two parameters `(getlens(br), lens2)` continuation of the  ind-th bifurcation point.
- `continuation(br, ind, probPO::AbstractBoundaryValueDiscretization)` performs aBS from ind-th bifurcation point (which must be a Hopf bifurcation point) to branch of periodic orbits.
"""
@with_kw_noshow struct ContResult{Tkind <: AbstractContinuationKind,
                                    Tbr,
                                    Teigvals,
                                    Teigvec,
                                    Biftype,
                                    Tsol,
                                    Tparc,
                                    Tprob,
                                    Talg} <: AbstractResult{Tkind, Tprob}
    "holds the low-dimensional information about the branch. More precisely, `branch[i+1]` contains the following information `(record_from_solution(u, param), param, itnewton, itlinear, ds, n_unstable, n_imag, stable, step)` for each continuation step `i`.\n
  - `itnewton` number of Newton iterations.
  - `itlinear` total number of linear iterations during newton (corrector).
  - `n_unstable` number of eigenvalues with positive real part for each continuation step (to detect stationary bifurcation).
  - `n_imag` number of eigenvalues with positive real part and non zero imaginary part at current continuation step (useful to detect Hopf bifurcation).
  - `stable` stability of the computed solution for each continuation step. Hence, `stable` should match `eig[step]` which corresponds to `branch[k]` for a given `k`.
  - `step` continuation step (here equal `i`)."
    branch::StructArrays.StructArray{Tbr}

    "A vector with eigen-elements at each continuation step."
    eig::Vector{NamedTuple{(:eigenvals, :eigenvecs, :converged, :step), Tuple{Teigvals, Teigvec, Bool, Int64}}}

    "Vector of solutions sampled along the branch. This is set by the argument `save_sol_every_step::Int64` (default 1) in [`ContinuationPar`](@ref)."
    sol::Tsol

    "The parameters used for the call to `continuation` which produced this branch. Must be a [`ContinuationPar`](@ref)."
    contparams::Tparc

    "Type of solutions computed in this branch."
    kind::Tkind = EquilibriumCont()

    "Bifurcation problem used to compute the branch, useful for branch switching. For example, when computing periodic orbits, the functional `Trapeze`, `Shooting`... will be saved here."
    prob::Tprob = nothing

    "A vector holding the list of detected bifurcation points. See [`SpecialPoint`](@ref) for a list of special points."
    specialpoint::Vector{Biftype}

    "Continuation algorithm used for the computation of the branch"
    alg::Talg

    "Return code. See [`ReturnCode`](@ref)"
    retcode::ReturnCode.T = ReturnCode.EmptyReturnCode

    @assert contparams isa ContinuationPar "Only `::ContinuationPar` parameters are allowed"
end

# returns the number of steps in a branch
Base.length(br::AbstractBranchResult) = length(br.branch)
getalg(br::AbstractBranchResult) = getfield(br, :alg)
get_solution(br::ContResult, i) = getfield(br, :sol)[i]
@inline getcontparams(br::ContResult) = getfield(br, :contparams)
@inline get_newton_options(br::ContResult) = get_newton_options(getcontparams(br))
getkind(br::ContResult) = getfield(br, :kind)
getkind(br::AbstractVector{ <: ContResult}) = getkind(first(br))

"""
$(TYPEDSIGNATURES)

Return the [`ReturnCode`](@ref) of a continuation result.
"""
@inline return_code(br::ContResult) = getfield(br, :retcode)

"""
$(TYPEDSIGNATURES)

Return the parameters of the bifurcation problem of the branch.
"""
getparams(br::AbstractBranchResult) = getparams(getprob(br))

"""
$(TYPEDSIGNATURES)

Return the parameters corresponding to the ind-th step in the branch.

"""
getparams(br::AbstractBranchResult, ind::Int) = setparam(br, get_solp(br, ind))
"""
$(TYPEDSIGNATURES)

Return `true` when the continuation result terminated successfully.
"""
successful_retcode(br::ContResult) = successful_retcode(return_code(br))

getlens(br::AbstractBranchResult) = getlens(getprob(br))
@inline getprob(br::AbstractBranchResult) = getfield(br, :prob)
@inline type(br::AbstractBranchResult, ind) = type(br.specialpoint[ind])

# check whether the eigenvalues are saved in the branch
@inline haseigenvalues(br::ContResult) = _hasstability(br)
# this is a good test because we always fill br.eig with at least one empty vector :(
@inline haseigenvalues(br::AbstractBranchResult) = haseigenvalues(br.γ)

# check whether the solution are saved in the branch
# c'est faux ca! a tester
@inline hassolution(br::ContResult) = getcontparams(br).save_sol_every_step > 0
@inline hassolution(br::AbstractBranchResult) = hassolution(br.γ)

# check whether the eigenvectors are saved in the branch
# c'est faux ca, a tester
@inline haseigenvector(br::ContResult) = getcontparams(br).save_eigenvectors && haseigenvalues(br)
@inline haseigenvector(br::AbstractBranchResult) = haseigenvector(br.γ)

@inline _hasstability(br::AbstractBranchResult) = _hasstability(br.branch)
@inline _hasstability(::StructArrays.StructArray{T,N,C,I}) where {T,N,C,I} = fieldtype(T, fieldcount(T) - 1) == Bool

_getfirstusertype(br::AbstractBranchResult) = keys(br.branch[1])[1]
@inline _getvectortype(br::AbstractBranchResult) = _getvectortype(br.specialpoint)
@inline _getvectoreltype(br::AbstractBranchResult) = eltype(_getvectortype(br))

# get the bordered linear solver used for the branch
get_bordered_linsolver(br::AbstractBranchResult) = get_bordered_linsolver(getalg(br))
geteigensolver(br::ContResult) = geteigensolver(getcontparams(br))

@inline _firstbranch(γ::ContResult) = γ
@inline _firstbranch(γ::Vector{ <: ContResult}) = first(γ)

"""
$(TYPEDSIGNATURES)

Set the parameter value `p0` according to the `::Lens` stored in `br` for the parameters of the problem `getprob(br)`.
"""
setparam(br::AbstractBranchResult, p0) = setparam(getprob(br), p0)
Base.lastindex(br::ContResult) = length(br)
Base.firstindex(br::ContResult) = firstindex(br.branch)

function Base.getindex(br::ContResult, k::Int)
    idx = isnothing(br.eig) ? nothing : findfirst(x -> x.step == br.branch[k].step, br.eig)
    eigenvals = haseigenvalues(br) && !isnothing(idx) ? br.eig[idx].eigenvals : nothing
    eigenvecs = haseigenvector(br) && !isnothing(idx) ? br.eig[idx].eigenvecs : nothing
    return (; br.branch[k]..., eigenvals, eigenvecs)
end

function Base.getindex(br0::ContResult, k::UnitRange{ <: Integer})
    br = deepcopy(br0)
    if ~isnothing(br.branch)
        @reset br.branch = br.branch[k]
    end
    if ~isnothing(br.eig)
        @reset br.eig = [pt for pt in br.eig if pt.step in br.branch.step]
    end
    if ~isnothing(br.sol)
        @reset br.sol = [pt for pt in br.sol if pt.step in br.branch.step]
    end
    if ~isnothing(br.specialpoint)
        @reset br.specialpoint = [setproperties(pt; idx = pt.idx + 1 - k[1]) for pt in br.specialpoint if pt.idx in k]
    end
    return br
end

"""
$(TYPEDSIGNATURES)

Return the solution for the ind-th point stored in br.sol
"""
@inline function get_solx(br::ContResult, ind::Int)
    if ~hassolution(br) 
        error("You did not record the solution in the branch. Please set `save_sol_every_step` in `ContinuationPar`")
    end
    return br.sol[ind].x
end

"""
$(TYPEDSIGNATURES)

Return the parameter for the ind-th point stored in br.sol
"""
@inline function get_solp(br::ContResult, ind::Int)
    if ~hassolution(br)
        error("You did not record the solution in the branch. Please set `save_sol_every_step` in `ContinuationPar`")
    end
    return br.sol[ind].p
end

function Base.getproperty(br::ContResult, s::Symbol)
    if s in (:specialpoint, :contparams, :sol, :kind, :branch, :eig, :prob, :alg, :retcode)
        getfield(br, s)
    else
        getproperty(br.branch, s)
    end
end

@inline kernel_dimension(br::ContResult, ind) = kernel_dimension(br.specialpoint[ind])

"""
$(TYPEDSIGNATURES)

Return the eigenvalues of the ind-th continuation step. `verbose` is used to tell the number of unstable eigen elements.

Note that `ind = 0` is allowed.
"""
function eigenvals(br::AbstractBranchResult, ind::Int, verbose::Bool = false)
    if br.eig[ind+1].step != ind
        error("Error in indexing eigenvalues. Please open an issue on the website.")
    end
    if verbose
        println("──▶ For ", get_lens_symbol(br), " = ", br.branch[ind].param)
        println("──▶ There are ", br.branch[ind].n_unstable, " unstable eigenvalues")
        println("──▶ Eigenvalues for continuation step ", br.eig[ind+1].step)
    end
    ~br.eig[ind+1].converged && @error "Eigen solver did not converged on the step!!"
    br.eig[ind+1].eigenvals
end

"""
$(TYPEDSIGNATURES)

Return the eigenvalues of the ind-th bifurcation point.
"""
eigenvalsfrombif(br::AbstractBranchResult, ind::Int) = br.eig[br.specialpoint[ind].idx].eigenvals

"""
$(TYPEDSIGNATURES)

Return the indev-th eigenvectors of the ind-th continuation step.
"""
function eigenvec(br::AbstractBranchResult, ind::Int, indev::Int)
    if br.eig[ind+1].step != ind
        error("Error in indexing eigenvalues. Please open an issue on the website.")
    end
    return geteigenvector(geteigensolver(br), br.eig[ind+1].eigenvecs, indev)
end

@inline get_lens_symbol(br::AbstractBranchResult) = get_lens_symbol(getlens(br))
__get_curve_type_for_show(br::ContResult) = typeof(getkind(br)).name.name

function Base.show(io::IO, br::ContResult{Kind}; comment = "", prefix = " ") where {Kind}
    print(io, prefix * "┌─ Curve type: ")
    printstyled(io, __get_curve_type_for_show(br), comment, "\n", color=:cyan, bold = true)
    println(io, prefix * "├─ Number of points: ", length(br.branch))
    print(io, prefix * "├─ Type of vectors: ")
    printstyled(io, _getvectortype(br), color=:cyan, bold = true)
    if Kind <: AbstractTwoParamCont
        print(io, "\n" * prefix * "├─ Parameters ", map(get_lens_symbol, get_lenses(br)))
    end
    print(io, "\n" * prefix * "├─ Parameter ")
    printstyled(io, get_lens_symbol(br), color=:cyan, bold = true)
    println(io, " starts at ", br.branch[1].param, ", ends at ", br.branch[end].param,)
    print(io, prefix * "├─ Algo: ")
    printstyled(io, _shortname(getalg(br)), "\n", color=:cyan, bold = true)
    print(io, prefix * "├─ Return code: ")
    printstyled(io, return_code(br), "\n", color=:cyan, bold = true)
    if length(br.specialpoint) > 0
        println(io, prefix * "└─ Special points:")
        print_specialpoints(io, br)
    end
end

# This function is important because it provides the eigenelements corresponding to bp stored in br. 
# We do not check that bp ∈ br for speed reasons.
get_eigenelements(br::ContResult{Tkind, Tbr, Teigvals, Teigvec, Biftype}, bp::Biftype) where {Tkind, Tbr, Teigvals, Teigvec, Biftype} = br.eig[bp.idx]

"""
$(TYPEDSIGNATURES)
[Internal] Function is used to initialize the composite type `ContResult` according to the options contained in `contParams`

# Arguments
- `iter` continuation iterator
- `state` continuation state, used to get the initial eigen-elements
- `printsol` value returned by `record_from_solution`
- `br` result from `get_state_summary`
- `x0` initial solution
- `contparams::ContinuationPar` parameters of the continuation
"""
function _contresult(iter,
                     state,
                     printsol,
                     br,
                     x0,
                     contparams::ContinuationPar{T, S, E}) where {T, S, E}
    # example of bifurcation / special point
    bif0 = SpecialPoint(x0, state.τ, T, _namedrecordfromsol(printsol))
    # save full solution? At least, we keep the first one
    sol = [(x = x0, p = getparam(getprob(iter)), step = 0)]
    eigvecs = contparams.save_eigenvectors ? _copy(state.eigvecs) : _empty(state.eigvecs)
    _evvectors = (eigenvals = state.eigvals, eigenvecs = eigvecs, converged = true, step = 0)
    return ContResult(
                    branch = StructArrays.StructArray([br]),
                    specialpoint = Vector{typeof(bif0)}(undef, 0),
                    eig = compute_eigenelements(iter) ? [_evvectors] : empty([_evvectors]),
                    sol = sol,
                    contparams = contparams,
                    alg = iter.alg,
                    kind = iter.kind,
                    prob = getprob(iter)
                    )
end

"""
$(TYPEDSIGNATURES)

Return the list of bifurcation points on a branch. It essentially filters the field `specialpoint`.
"""
function bifurcation_points(br::AbstractBranchResult)
    [sp for sp in br.specialpoint if is_bifurcation(sp)]
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDEF)

A Branch is a structure which encapsulates the result of the computation of a branch bifurcating from a bifurcation point.

$(TYPEDFIELDS)
"""
struct Branch{Tkind, Tprob, T <: Union{ContResult, Vector{ <: ContResult}}, Tbp} <: AbstractResult{Tkind, Tprob}
    "Set of branche(s) branching off the bifurcation point `bp`."
    γ::T
    "Bifurcation point. It is thought as the root of the branche(s) in γ."
    bp::Tbp
    function Branch(γ::Tγ, bp) where {Tkind, Tprob, Tγ <: Union{ AbstractResult{Tkind, Tprob}, Vector{ <: AbstractResult{Tkind, Tprob}} }}
        return new{Tkind, Tprob, typeof(γ), typeof(bp)}(γ, bp)
    end
end

"""
$(TYPEDSIGNATURES)

Return the branche(s) held in a `Branch`. It is either a single [`ContResult`](@ref) or a vector of branches when the `Branch` was obtained by branching from an Nd bifurcation point using [`continuation`](@ref) / `multicontinuation`.
"""
@inline getbranches(br::Branch) = getfield(br, :γ)

# iterate the branches held in a Branch. Returns the vector of branches for a Branch holding
# a vector, and an iterator with a single element otherwise
@inline _branches_iter(br::Branch{Tk, Tp, <: Vector{ <: ContResult}}) where {Tk, Tp} = getbranches(br)
@inline _branches_iter(br) = (br,)

Base.length(br::Branch) = length(getbranches(br))
@inline kernel_dimension(br::Branch, ind) = kernel_dimension(_firstbranch(getbranches(br)), ind)
get_solution(br::Branch, ind) = get_solution(_firstbranch(getbranches(br)), ind)
get_solx(br::Branch, ind::Int) = get_solx(_firstbranch(getbranches(br)), ind)
get_solp(br::Branch, ind::Int) = get_solp(_firstbranch(getbranches(br)), ind)
getprob(br::Branch) = getprob(_firstbranch(getbranches(br)))
getalg(br::Branch) = getalg(_firstbranch(getbranches(br)))
getkind(br::Branch) = getkind(getbranches(br))
getcontparams(br::Branch) = getcontparams(_firstbranch(getbranches(br)))
@inline get_newton_options(br::Branch) = get_newton_options(getcontparams(br))
geteigensolver(br::Branch) = geteigensolver(getcontparams(br))

"""
$(TYPEDSIGNATURES)

Return the [`ReturnCode`](@ref) of a `Branch`. When the branch holds several
continuation results, a failure on any of them is propagated.
"""
return_code(br::Branch{Tk, Tp, <: ContResult}) where {Tk, Tp} = return_code(getbranches(br))

function return_code(br::Branch{Tk, Tp, <: Vector{ <: ContResult}}) where {Tk, Tp}
    codes = map(return_code, getbranches(br))
    for code in codes
        ~successful_retcode(code) && return code
    end
    return isempty(codes) ? ReturnCode.EmptyReturnCode : first(codes)
end

"""
$(TYPEDSIGNATURES)

Return `true` when the `Branch` terminated successfully.
"""
successful_retcode(br::Branch) = successful_retcode(return_code(br))

haseigenvalues(br::Branch{Tk, Tp, <: Vector{ <: ContResult}}) where {Tk, Tp} = all(haseigenvalues, getbranches(br))
hassolution(br::Branch{Tk, Tp, <: Vector{ <: ContResult}}) where {Tk, Tp} = all(hassolution, getbranches(br))
haseigenvector(br::Branch{Tk, Tp, <: Vector{ <: ContResult}}) where {Tk, Tp} = all(haseigenvector, getbranches(br))
_hasstability(br::Branch{Tk, Tp, <: Vector{ <: ContResult}}) where {Tk, Tp} = all(_hasstability, getbranches(br))

kernel_dimension(::Vector{ <: ContResult}, ind) = error("`kernel_dimension` is not implemented for a `Branch` holding a vector of branches. Apply it to a single branch instead.")
get_solution(::Vector{ <: ContResult}, ind) = error("`get_solution` is not implemented for a vector of branches. Apply it to a single branch instead.")
getprob(::Vector{ <: ContResult}) = error("`getprob` is not implemented for a vector of branches. Apply it to a single branch instead.")
getalg(::Vector{ <: ContResult}) = error("`getalg` is not implemented for a vector of branches. Apply it to a single branch instead.")
getcontparams(::Vector{ <: ContResult}) = error("`getcontparams` is not implemented for a vector of branches. Apply it to a single branch instead.")

"""
$(TYPEDSIGNATURES)

Return the bifurcation point of a `::Branch`.
"""
from(br::Branch) = getfield(br, :bp)
from(br::Vector{ <: Branch}) = length(br) > 0 ? from(first(br)) : nothing
from(::ContResult) = nothing
_getfirstusertype(br::Branch{Tk, Tp, <:ContResult}; k...) where {Tk, Tp} = _getfirstusertype(getbranches(br))
_getfirstusertype(br::Branch{Tk, Tp, <: Vector{ <: ContResult}}; k...) where {Tk, Tp} = _getfirstusertype(first(getbranches(br)))
Base.firstindex(br::Branch) = firstindex(getbranches(br))
Base.lastindex(br::Branch) = lastindex(getbranches(br))
@inline getparams(br::Branch{Tkind, Tprob, <: ContResult}) where {Tkind, Tprob} = getparams(getbranches(br))

# extend the getproperty for easy manipulation of a Branch
# for example, it allows to use the plot recipe for ContResult as is
Base.getproperty(br::Branch{Tk, Tp, <: ContResult}, s::Symbol) where {Tk, Tp} = s in (:γ, :bp) ? getfield(br, s) : getproperty(getbranches(br), s)
Base.getindex(br::Branch, k::Int) = getindex(getbranches(br), k)
# for a Branch holding a vector of branches, br[k] is the k-th branch as a Branch
Base.getindex(br::Branch{Tk, Tp, <: Vector{ <: ContResult}}, k::Int) where {Tk, Tp} = Branch(getbranches(br)[k], getfield(br, :bp))
Base.getindex(br::Branch, k::UnitRange{ <: Integer}) = setproperties(br; γ = getindex(getbranches(br), k))

Base.show(io::IO, br::Branch{Tk, Tp, <:ContResult}; k...) where {Tk, Tp} = show(io, getbranches(br); comment = " from $(type(br.bp)) bifurcation point.", k...)

function Base.show(io::IO, br::Branch{Tk, Tp, T}; k...) where {Tk, Tp, T <: Vector{ <: ContResult}}
    for contresult in getbranches(br)
        show(io, contresult; comment = " from $(type(br.bp)) bifurcation point.", k...)
    end
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
_reverse!(x) = reverse!(x)
_reverse!(::Nothing) = nothing
function _reverse(br0::ContResult)
    br = deepcopy(br0)
    nb = length(br.branch)
    if ~isnothing(br.branch)
        @reset br.branch = StructArrays.StructArray([setproperties(pt; step = nb - pt.step - 1) for pt in Iterators.reverse(br.branch)])
    end
    if ~isnothing(br.specialpoint)
        @reset br.specialpoint = [setproperties(pt;
                                    step = nb - pt.step - 1,
                                    idx  = nb - pt.idx + 1,
                                    δ = (-pt.δ[1], -pt.δ[2])) for pt in Iterators.reverse(br.specialpoint)]
    end
    if ~isnothing(br.eig)
        @reset br.eig = [setproperties(pt; step = nb - pt.step - 1) for pt in Iterators.reverse(br.eig)]
    end
    if ~isnothing(br.sol)
        @reset br.sol = [setproperties(pt; step = nb - pt.step - 1) for pt in Iterators.reverse(br.sol)]
    end
    return br
end

_append!(x, y) = append!(x, y)
_append!(x, ::Nothing) = nothing

"""
$(TYPEDSIGNATURES)

Merge two `ContResult`s and put the result in `br`. This is a barbone cat, in a way `br <- cat(br, br1)`. Nothing is tested to see if this is valid.
"""
function _cat!(br::ContResult, br1::ContResult)
    nb = length(br.branch)
    if ~isnothing(br.branch)
        append!(br.branch, [setproperties(pt; step = nb + pt.step) for pt in br1.branch])
    end
    if ~isnothing(br.specialpoint)
        append!(br.specialpoint, [setproperties(pt;
                                    step = nb + pt.step,
                                    idx = nb + pt.idx) for pt in br1.specialpoint])
    end
    if ~isnothing(br.eig)
        append!(br.eig, [setproperties(pt; step = nb + pt.step) for pt in br1.eig])
    end
    if ~isnothing(br.sol)
        append!(br.sol, [setproperties(pt; step = nb + pt.step) for pt in br1.sol])
    end
    @reset br.retcode = _combine_retcodes(br.retcode, br1.retcode)
    return br
end

"""
Same as `_cat!` but determine the ordering so that the branches merge properly. The retcodes of the two branches are combined with [`_RETCODE_CONCAT_MATRIX`](@ref), which is symmetric so that the result does not depend on the ordering of `br1` and `br2`.
"""
function _merge(br1::ContResult, br2::ContResult; tol = 1e-6)
    # find the intersection point
    dst(x1, p1, x2, p2) = max(norminf(x1 - x2), abs(p1 - p2))
    dst(i, j) = dst(br1.branch[i][1], br1.branch[i].param, br2.branch[j][1], br2.branch[j].param)
    ind = (1, 1)
    for i in [1, length(br1)], j in [1, length(br2)]
        if dst(i, j) < tol
            ind = (i, j)
            break
        end
    end

    if ind[1] == 1
        if ind[2] == 1
            return _cat!(_reverse(br2), br1)
        else
            return _cat!((br2), br1)
        end
    else
        if ind[2] == 1
            return _cat!(br1, br2)
        else
            return _cat!(br1, _reverse(br2))
        end

    end

    if minimum(br1.branch.param) < minimum(br2.branch.param)
        @debug "b1-b2"
        # br1 is the first branch and then br2
        # we need to look at the indexing
        return _cat!(_reverse(br1), br2)
    else
        @debug "b2-b1"
        return _cat!(_reverse(br1), br2)
    end
end

function print_specialpoints(io::IO, br)
    p = String(get_lens_symbol(br))
    rows = NamedTuple[]
    for ii in eachindex(br.specialpoint)
        bp = br.specialpoint[ii]
        type(bp) == :none && continue
        if type(bp) == :endpoint
            push!(rows, (
                ii        = string(ii),
                type      = string(type(bp)),
                param     = @sprintf("%+.8f", bp.param),
                interval  = "",
                precision = "",
                status    = "",
                δ         = "",
                step      = string(bp.step),
            ))
        else
            push!(rows, (
                ii        = string(ii),
                type      = string(type(bp)),
                param     = @sprintf("%+.8f", bp.param),
                interval  = @sprintf("(%+.8f, %+.8f)", bp.interval...),
                precision = @sprintf("%1.0e", bp.precision),
                status    = string(bp.status),
                δ         = @sprintf("(%2d, %2d)", bp.δ...),
                step      = string(bp.step),
            ))
        end
    end
    isempty(rows) && return

    headers = (
        ii        = "Nb",
        type      = "type",
        param     = p,
        interval  = "interval",
        precision = "precision",
        status    = "status",
        δ         = "δ",
        step      = "step",
    )

    widths = (
        ii        = max(textwidth(headers.ii), maximum(textwidth(r.ii) for r in rows), 2),
        type      = max(textwidth(headers.type), maximum(textwidth(r.type) for r in rows), 10),
        param     = max(textwidth(headers.param), maximum(textwidth(r.param) for r in rows), 10),
        interval  = max(textwidth(headers.interval), maximum(textwidth(r.interval) for r in rows), 26),
        precision = max(textwidth(headers.precision), maximum(textwidth(r.precision) for r in rows), 9),
        status    = max(textwidth(headers.status), maximum(textwidth(r.status) for r in rows), 11),
        δ         = max(textwidth(headers.δ), maximum(textwidth(r.δ) for r in rows), 8),
        step      = max(textwidth(headers.step), maximum(textwidth(r.step) for r in rows), 4),
    )

    center(s, w) = begin
        s = string(s)
        n = textwidth(s)

        if n >= w
            s
        else
            left  = fld(w - n, 2)
            right = w - n - left
            " "^left * s * " "^right
        end
    end

    border(left, middle, right) = begin
        println(
            io,
            left,
            "─"^(widths.ii + 2),        middle,
            "─"^(widths.type + 2),      middle,
            "─"^(widths.param + 2),     middle,
            "─"^(widths.interval + 2),  middle,
            "─"^(widths.precision + 2), middle,
            "─"^(widths.status + 2),    middle,
            "─"^(widths.δ + 2),         middle,
            "─"^(widths.step + 2),
            right,
        )
    end
    println(io)
    border("┌", "┬", "┐")
    println(
        io,
        "│ ", center(headers.ii,        widths.ii),
        " │ ", center(headers.type,      widths.type),
        " │ ", center(headers.param,     widths.param),
        " │ ", center(headers.interval,  widths.interval),
        " │ ", center(headers.precision, widths.precision),
        " │ ", center(headers.status,    widths.status),
        " │ ", center(headers.δ,         widths.δ),
        " │ ", center(headers.step,      widths.step),
        " │",
    )
    border("├", "┼", "┤")

    for r in rows
        print(io, "│ ", lpad(r.ii, widths.ii), " │ ")
        if r.type == "endpoint"
            printstyled(
                io,
                lpad(r.type, widths.type);
                bold = true,
            )
        else
            printstyled(
                io,
                lpad(r.type, widths.type);
                bold = true,
                color = :blue,
            )
        end
        print(io, " │ ")
        print(io, lpad(r.param, widths.param), " │ ")
        print(io, lpad(r.interval, widths.interval), " │ ")
        print(io, lpad(r.precision, widths.precision), " │ ")
        if isempty(r.status)
            print(io, " "^widths.status)
        else
            printstyled(
                io,
                lpad(r.status, widths.status);
                bold = true,
                color = (r.status == "converged") ? :green : :red,
            )
        end
        print(io, " │ ")
        print(io, lpad(r.δ, widths.δ), " │ ")
        print(io, lpad(r.step, widths.step), " │")
        println(io)
    end

    # ------------------------------------------------------------------
    # Bottom
    # ------------------------------------------------------------------
    border("└", "┴", "┘")
end