abstract type AbstractCodim2Formulation{Tprob} end
abstract type AbstractMinimallyAugmentedFormulation{Tprob} <: AbstractCodim2Formulation{Tprob} end
abstract type AbstractMinimallyAugmentedFormulation_Fold_PD{Tprob} <: AbstractMinimallyAugmentedFormulation{Tprob} end
abstract type AbstractMinimallyAugmentedFormulation_Hopf_NS{Tprob} <: AbstractMinimallyAugmentedFormulation{Tprob} end
abstract type AbstractCodim2EigenSolver <: AbstractEigenSolver end
abstract type AbstractMASolution end

struct MAJacobian{Tx, Tp, Tprob}
    x::Tx
    params::Tp
    prob::Tprob
end

getsolver(eig::AbstractCodim2EigenSolver) = eig.eigsolver
getparams(ma::AbstractMinimallyAugmentedFormulation) = getparams(ma.prob_vf)

for (op, at) in (
            (:FoldMinimallyAugmentedFormulation, AbstractMinimallyAugmentedFormulation_Fold_PD),
            (:HopfMinimallyAugmentedFormulation, AbstractMinimallyAugmentedFormulation_Hopf_NS),
            )
    @eval begin
    """
    $(TYPEDEF)

    Structure to encode Fold / Hopf functional based on a Minimally Augmented formulation.

    # Internal fields

    $(FIELDS)

    # Update
    The internal (bifurcation) problem is updated with call `update!(MAProb.prob_vf, iter, state)`
    """
    mutable struct $op{Tprob <: AbstractBifurcationProblem,
                       vectype,
                       𝒯 <: Real,
                       S <: AbstractLinearSolver,
                       Sa <: AbstractLinearSolver,
                       Sbd <: AbstractBorderedLinearSolver,
                       Sbda <: AbstractBorderedLinearSolver,
                       Tn} <: $at{Tprob}
        "Functional F(x, p) - vector field - with all derivatives."
        prob_vf::Tprob
        "close to null vector of Jᵗ."
        a::vectype
        "close to null vector of J."
        b::vectype
        "vector zero, to avoid allocating it many times."
        zero::vectype
        "Lyapunov coefficient."
        l1::Complex{𝒯}
        "Cusp test value."
        CP::𝒯
        "Bogdanov-Takens test value."
        BT::𝒯
        "Bautin test values."
        GH::𝒯
        "Zero-Hopf test values."
        ZH::Int
        "linear solver. Used to invert the jacobian of MA functional."
        linsolver::S
        "linear solver for the jacobian adjoint."
        linsolverAdjoint::Sa
        "bordered linear solver."
        linbdsolver::Sbd
        "linear bordered solver for the jacobian adjoint."
        linbdsolverAdjoint::Sbda
        "whether to use the hessian of `prob_vf`."
        usehessian::Bool
        "norm to normalize vector in update or test"
        norm::Tn
        "Update the problem every such step"
        update_minaug_every_step::Int
    end

    @inline Base.eltype(::$op{Tprob, vectype, 𝒯}) where {Tprob, vectype, 𝒯} = 𝒯
    @inline getdelta(𝐌𝐚::$op) = getdelta(𝐌𝐚.prob_vf)
    @inline has_hessian(𝐌𝐚::$op) = has_hessian(𝐌𝐚.prob_vf)
    @inline is_symmetric(𝐌𝐚::$op) = is_symmetric(𝐌𝐚.prob_vf)
    @inline has_adjoint(𝐌𝐚::$op) = has_adjoint(𝐌𝐚.prob_vf)
    @inline has_adjoint_MF(𝐌𝐚::$op) = has_adjoint_MF(𝐌𝐚.prob_vf)
    @inline isinplace(𝐌𝐚::$op) = isinplace(𝐌𝐚.prob_vf)
    @inline getlens(𝐌𝐚::$op) = getlens(𝐌𝐚.prob_vf)
    jacobian_adjoint(𝐌𝐚::$op, args...) = jacobian_adjoint(𝐌𝐚.prob_vf, args...)

    # constructor
    function $op(prob, a, b,
                    linsolve::AbstractLinearSolver,
                    linbdsolver = MatrixBLS();
                    linsolve_adjoint = linsolve,
                    usehessian = true,
                    linbdsolve_adjoint = linbdsolver,
                    _norm = norm,
                    update_minaug_every_step = 1)
        # determine scalar type associated to vectors a and b
        𝒯 = typeof(norm(a)) # this is valid, see https://jutho.github.io/KrylovKit.jl/stable/#Package-features-and-alternatives-1
        if ~(𝒯  <: Number)
            error("This norm must return a `Number`, returned $𝒯")
        end
        return $op(prob, a, b, VI.zerovector(a),
                    complex(zero(𝒯)), # l1
                    real(one(𝒯)),     # cp
                    real(one(𝒯)),     # bt
                    real(one(𝒯)),     # gh
                    1,                # zh
                    linsolve, linsolve_adjoint, linbdsolver, linbdsolve_adjoint, usehessian,
                    _norm, update_minaug_every_step)
    end

    # empty constructor, mainly used for dispatch
    function $op(prob; linsolve = DefaultLS(),
                    linbdsolver = MatrixBLS(),
                    usehessian = true,
                    _norm = norm,
                    update_minaug_every_step = 1)
        a = b = 0.0
        𝒯 = typeof(norm(a))
        if ~(𝒯  <: Number)
            error("This norm must return a `Number`, returned $𝒯")
        end
        return $op(prob, a, b, VI.zerovector(a),
                    complex(zero(𝒯)), # l1
                    real(one(𝒯)),     # cp
                    real(one(𝒯)),     # bt
                    real(one(𝒯)),     # gh
                    1,                # zh
                    linsolve, linsolve, linbdsolver, linbdsolver, usehessian, _norm, update_minaug_every_step)
    end

    end
end

function re_make(𝐌𝐚::AbstractMinimallyAugmentedFormulation;
                 params = getparams(𝐌𝐚))
    new_prob = re_make(𝐌𝐚.prob_vf; params)
    return (@set 𝐌𝐚.prob_vf = new_prob)
end

update!(𝐌𝐚::AbstractMinimallyAugmentedFormulation, iter, state) = update!(𝐌𝐚.prob_vf, iter, state)

@inline getvec(x, ::AbstractMinimallyAugmentedFormulation_Fold_PD) = get_vec_bls(x)
@inline getvec(x, ::AbstractMinimallyAugmentedFormulation_Hopf_NS) = get_vec_bls(x, 2)

@inline getp(x, ::AbstractMinimallyAugmentedFormulation_Fold_PD) = get_par_bls(x)
@inline getp(x, ::AbstractMinimallyAugmentedFormulation_Hopf_NS) = get_par_bls(x, 2)
@inline get_frequency(x, 𝐇::AbstractMinimallyAugmentedFormulation_Hopf_NS) = getp(x, 𝐇)[2]

@inline get_parameter(x, 𝐌𝐚::AbstractMinimallyAugmentedFormulation_Fold_PD) = getp(x, 𝐌𝐚)
@inline get_parameter(x, 𝐌𝐚::AbstractMinimallyAugmentedFormulation_Hopf_NS) = getp(x, 𝐌𝐚)[1]

@inline getdelta(𝐏𝐛::AbstractMABifurcationProblem) = getdelta(get_formulation(𝐏𝐛))

"""
$(TYPEDEF)

Structure holding the solution of a minimally augmented Fold / Pitchfork / transcritical problem. It is returned by [`save_solution`](@ref) and used, for example, for mesh adaptation in codim 2 continuation.

# Fields
$(TYPEDFIELDS)
"""
struct MASolution{𝒯1, 𝒯2} <: AbstractMASolution
    "Solution of the underlying vector field problem, as returned by `save_solution(𝐌𝐚.prob_vf, ...)`."
    x::𝒯1
    "Value of the first parameter of the minimally augmented problem."
    p1::𝒯2
end

"""
$(TYPEDEF)

Structure holding the solution of a minimally augmented Hopf / Neimark-Sacker problem. It is similar to [`MASolution`](@ref) but also stores the frequency `ω` of the bifurcating periodic orbit.

# Fields
$(TYPEDFIELDS)
"""
struct MASolutionFreq{𝒯1, 𝒯2} <: AbstractMASolution
    "Solution of the underlying vector field problem, as returned by `save_solution(𝐌𝐚.prob_vf, ...)`."
    x::𝒯1
    "Value of the first parameter of the minimally augmented problem."
    p1::𝒯2
    "Frequency `ω` of the bifurcating periodic orbit."
    ω::𝒯2
end

save_solution(𝐏𝐛::AbstractMABifurcationProblem, x, p) = save_solution(get_formulation(𝐏𝐛), x, p)
get_frequency(sol::MASolutionFreq) = sol.ω
get_frequency(sol::MASolutionFreq, ::AbstractMinimallyAugmentedFormulation_Hopf_NS) = get_frequency(sol)
@inline getvec(sol::AbstractMASolution, 𝐌𝐚::AbstractMinimallyAugmentedFormulation_Fold_PD) = getvec(sol.x, 𝐌𝐚)
@inline getvec(sol::AbstractMASolution, 𝐌𝐚::AbstractMinimallyAugmentedFormulation_Hopf_NS) = getvec(sol.x, 𝐌𝐚)
@inline get_solution(sol::AbstractMASolution) = sol.x

function save_solution(𝐌𝐚::AbstractMinimallyAugmentedFormulation, x, p2)
    p1 = get_parameter(x, 𝐌𝐚)
    x_ma = save_solution(𝐌𝐚.prob_vf, getvec(x, 𝐌𝐚), p2)
    if 𝐌𝐚 isa AbstractMinimallyAugmentedFormulation_Hopf_NS
        return MASolutionFreq(x_ma, p1, get_frequency(x, 𝐌𝐚))
    end
    return MASolution(x_ma, p1)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
Return scalar <ζ★, M⋅ζ>_ℂ ≡ <conj(ζ★), M⋅ζ>
"""
_normalize_for_hopf(ζ★, Mass, ζ) = conj(dot_with_mass(ζ★, Mass, ζ))
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
test_ma(::AbstractMinimallyAugmentedFormulation_Fold_PD ,Jac, v, w, J22, _zero, n, lsbd) = lsbd(Jac, v, w, J22, _zero, n)
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
residual(𝐏𝐛::AbstractMABifurcationProblem, x, p) = 𝐏𝐛.prob(x, p)
residual!(𝐏𝐛::AbstractMABifurcationProblem, out, x, p) = (_copyto!(out, 𝐏𝐛.prob(x, p)); out)
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
jacobian(𝐏𝐛::AbstractMABifurcationProblem{Tprob, AutoDiff}, x, p) where {Tprob} = ForwardDiff.jacobian(z -> residual(𝐏𝐛, z, p), x)
jacobian(𝐏𝐛::AbstractMABifurcationProblem{Tprob, FiniteDifferences}, x, p; δ = getdelta(𝐏𝐛)) where {Tprob} = finite_differences(z -> residual(𝐏𝐛, z, p), x)
jacobian(𝐏𝐛::AbstractMABifurcationProblem{Tprob, FiniteDifferencesMF}, x, p) where {Tprob} = dx -> (residual(𝐏𝐛, x .+ 1e-8 .* dx, p) .- residual(𝐏𝐛, x .- 1e-8 .* dx, p)) ./ (2e-8)
jacobian(𝐏𝐛::AbstractMABifurcationProblem{Tprob, Nothing}, x, p) where {Tprob} = MAJacobian(x, p, 𝐏𝐛.prob)
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# build a minimally augmented problem from a BorderedArray guess
const _MAJacobianTypes = Union{AutoDiff, FiniteDifferencesMF, FiniteDifferences, MinAugMatrixBased}

@inline _flatten_ma_guess(guess::BorderedArray) = vcat(guess.u, guess.p)
@inline _flatten_ma_guess(guess::BorderedArray{𝒯1, 𝒯2}) where {𝒯1, 𝒯2 <: Tuple} = vcat(guess.u, guess.p...)

_prepare_MA_options(options::ContinuationPar, ::Val{:matrix}) = deepcopy(options)
_prepare_MA_options(options::ContinuationPar, linsolver) = @set options.newton_options.linsolver = linsolver
_prepare_MA_options(options::NewtonPar, ::Val{:matrix}) = options
_prepare_MA_options(options::NewtonPar, linsolver) = @set options.linsolver = linsolver

function _build_ma_problem(MAProb, formulation, jacobian_ma::_MAJacobianTypes,
                           guess, lens, plotsol, record, options, linsolver)
    return MAProb(formulation, jacobian_ma, _flatten_ma_guess(guess), lens, plotsol, record),
           _prepare_MA_options(options, Val(:matrix))
end

function _build_ma_problem(MAProb, formulation, jacobian_ma,
                           guess, lens, plotsol, record, options, linsolver)
    return MAProb(formulation, nothing, guess, lens, plotsol, record),
           _prepare_MA_options(options, linsolver)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# this function encodes the functional for Fold/PD
function (𝐌𝐚::AbstractMinimallyAugmentedFormulation_Fold_PD)(x::BorderedArray, params)
    res = 𝐌𝐚(x.u, x.p, params)
    return BorderedArray(res[1], res[2])
end

@views function (𝐌𝐚::AbstractMinimallyAugmentedFormulation_Fold_PD)(x::AbstractVector, params)
    res = 𝐌𝐚(x[begin:end-1], x[end], params)
    return vcat(res[1], res[2])
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# this function encodes the functional for Hopf/NS
function (𝐌𝐚::AbstractMinimallyAugmentedFormulation_Hopf_NS)(x::BorderedArray, params)
    res = 𝐌𝐚(x.u, x.p[1], x.p[2], params)
    return BorderedArray(res[1], [res[2], res[3]])
end

@views function (𝐌𝐚::AbstractMinimallyAugmentedFormulation_Hopf_NS)(x::AbstractVector, params)
    res = 𝐌𝐚(x[begin:end-2], x[end-1], x[end], params)
    return vcat(res[1], res[2], res[3])
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# methods to get the two lenses associated to a 2-param continuation
@inline function get_lenses(𝐏𝐛::AbstractMABifurcationProblem)
    𝐌𝐚 = get_formulation(𝐏𝐛)
    return getlens(𝐌𝐚), getlens(𝐏𝐛)
end

@inline function get_lenses(br::AbstractResult{Tkind}) where Tkind <: AbstractTwoParamCont
    return get_lenses(getprob(br))
end

function _getparams(u, p2, 𝐏𝐛::AbstractMABifurcationProblem)
    p1 = get_parameter(u, get_formulation(𝐏𝐛))
    return _set(getparams(𝐏𝐛), get_lenses(𝐏𝐛), (p1, p2))
end

getparams(u, p2, 𝐏𝐛::AbstractMABifurcationProblem) = _getparams(u, p2, 𝐏𝐛)

getparams(z::BorderedArray, 𝐏𝐛::AbstractMABifurcationProblem) = _getparams(z.u, z.p, 𝐏𝐛)

"""
For two-parameter continuation, retrieve the current full parameters set. Can be used in a `record_from_solution` for example:

```
function myrecord(x,p; iter, state, k...)
    @error p k getparams(iter, state)
    return (E = x[1], x = x[2], u = x[3])
end
```
"""
function getparams(iter::AbstractContinuationIterable{ <: AbstractTwoParamCont}, state::AbstractContinuationState)
    return _getparams(getx(state), getp(state), getprob(iter))
end

"""
$(TYPEDSIGNATURES)

Returns the parameters corresponding to the ind-th solution in `br.sol[ind]` where `br` is a two parameters branch of bifurcation points.
"""
function getparams(br::AbstractResult{Tkind}, ind::Int) where Tkind <: AbstractTwoParamCont
    p1 = br.sol[ind].x.p1
    p2 = br.sol[ind].p
    return _set(getparams(br), get_lenses(br), (p1, p2))
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDSIGNATURES)

Modify the continuation parameters so that codim 2 bifurcations are detected during the continuation.

# Arguments
- `detect_codim2_bifurcation::Int` ∈ {0, 1, 2}: 0 = no detection, 1 = detect without precise location, 2 = locate the codim 2 points with bisection.
- `options_cont` current continuation parameters.

# Return
When `detect_codim2_bifurcation > 0`, a `ContinuationPar` with `detect_bifurcation = 0`, `detect_event = detect_codim2_bifurcation` and `detect_fold = false`. Otherwise `options_cont` is returned unchanged.

!!! warn
    If `update_minaug_every_step = 0`, the detection may not be faithful: a warning is issued.
"""
function modify_contparams_for_codim2(detect_codim2_bifurcation, options_cont; 
                                      update_minaug_every_step = 1, 
                                         kwargs...)
    if detect_codim2_bifurcation > 0
        if update_minaug_every_step == 0
            @warn "You asked for detection of codim 2 bifurcations but passed the option `update_minaug_every_step = 0`.\n The bifurcation detection algorithm may not work faithfully.\n Please use `update_minaug_every_step > 0`."
        end
        return ContinuationPar(options_cont; 
                    detect_bifurcation = 0,
                    detect_event = detect_codim2_bifurcation,
                    detect_fold = false)
    else
        return ContinuationPar(options_cont;
                                detect_event = 0
                                )
    end
end

function Base.show(io::IO, 𝐏𝐛::AbstractMABifurcationProblem; prefix = "")
    color = :cyan; bold = true
    print(io, prefix * "┌─ MA Problem for bif. points continuation with uType ")
    printstyled(io, _getvectortype(𝐏𝐛); color, bold)
    print(io, "\n" * prefix * "├─ Inplace:  ")
    printstyled(io, isinplace(𝐏𝐛); color, bold)
    print(io, "\n" * prefix * "├─ Dimension:  ")
    printstyled(io, length(getu0(𝐏𝐛)); color, bold)
    print(io, "\n" * prefix * "├─ Jacobian: ")
    printstyled(io, 𝐏𝐛.jacobian; color, bold)
    print(io, "\n" * prefix * "└─ Parameter: ")
    printstyled(io, get_lens_symbol(getlens(𝐏𝐛)); color, bold)
end

function Base.show(io::IO, 𝐌𝐚::AbstractMinimallyAugmentedFormulation{Tprob}; prefix = "") where {Tprob}
    color = :cyan; bold = true
    print(io, prefix * "┌─ Minimally Augmented formulation")
    print(io, "\n" * prefix * "├─ update formulation every step:  ", 𝐌𝐚.update_minaug_every_step)
    print(io, "\n" * prefix * "├─ use hessian:  ")
    printstyled(io, 𝐌𝐚.usehessian; color, bold)
    print(io, "\n" * prefix * "├─ linear solver:  ")
    printstyled(io, 𝐌𝐚.linsolver; color, bold)
    print(io, "\n" * prefix * "├─ linear solver for adjoint:  ")
    printstyled(io, 𝐌𝐚.linsolverAdjoint; color, bold)
    print(io, "\n" * prefix * "├─ linear bordered solver for the jacobian:  ")
    printstyled(io, 𝐌𝐚.linbdsolver; color, bold)
    print(io, "\n" * prefix * "└─ linear bordered solver for the jacobian adjoint:  ")
    printstyled(io, 𝐌𝐚.linbdsolverAdjoint; color, bold)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
function get_bif_point_codim2(br::AbstractResult{Tkind, Tprob}, ind::Int) where {Tkind, Tprob <: Union{FoldMAProblem, HopfMAProblem, PDMAProblem, NSMAProblem}}
    𝒯 = _getvectortype(br)
    bifpt = br.specialpoint[ind]
    saved = bifpt.x.x
    # get the biurcation point. We perform a conversion in case GPU is used
    x0 = if 𝒯 <: BorderedArray
        convert(𝒯.parameters[1], saved_solution(saved))
    else
        convert(𝒯, saved_solution(saved))
    end
    # parameters for vector field
    p1 = bifpt.x.p1
    p2 = bifpt.param
    parbif = _set(getparams(br), get_lenses(br), (p1, p2))
    return (;x0 , parbif, saved)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDSIGNATURES)

This function turns an initial guess for a Fold / Hopf point into a solution to the Fold / Hopf problem based on a Minimally Augmented formulation.

## Arguments
- `br` results returned after a call to [continuation](@ref Library-Continuation)
- `ind_bif` bifurcation index in `br`

# Optional arguments:
- `options::NewtonPar`, default value `get_newton_options(br)`
- `normN = norm`
- `options` You can pass newton parameters different from the ones stored in `br` by using this argument `options`.
- `bdlinsolver` bordered linear solver for the constraint equation
- `start_with_eigen = false` whether to start the Minimally Augmented problem with information from eigen elements.
- `kwargs` keywords arguments to be passed to the regular Newton-Krylov solver

!!! tip "ODE problems"
    For ODE problems, it is more efficient to use the Matrix based Bordered Linear Solver passing the option `bdlinsolver = MatrixBLS()`

!!! tip "start_with_eigen"
    It is recommended that you use the option `start_with_eigen=true`
"""
function newton(br::AbstractBranchResult,
                ind_bif::Int64; 
                normN = norm,
                options = get_newton_options(br),
                start_with_eigen = false,
                lens2::AllOpticTypes = (@optic _),
                kwargs...)
    if isempty(br.specialpoint)
        error("The branch does not contain bifurcation points")
    end
    if br.specialpoint[ind_bif].type == :hopf
        return newton_hopf(br, ind_bif; normN, options, start_with_eigen, kwargs...)
    elseif br.specialpoint[ind_bif].type == :bt
        return newton_bt(br, ind_bif; lens2, normN, options, start_with_eigen, kwargs...)
    else
        return newton_fold(br, ind_bif; normN, options, start_with_eigen, kwargs...)
    end
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDSIGNATURES)

Codimension 2 continuation of Fold / Hopf points. This function turns an initial guess for a Fold / Hopf point into a curve of Fold / Hopf points based on a Minimally Augmented formulation. The arguments are as follows
- `br` results returned after a call to [continuation](@ref Library-Continuation)
- `ind_bif` bifurcation index in `br`
- `lens2` second parameter used for the continuation, the first one is the one used to compute `br`, e.g. `getlens(br)`
- `options_cont = getcontparams(br)` arguments to be passed to the regular [continuation](@ref Library-Continuation)

# Optional arguments:
- `linsolve_adjoint` solver for (J+iω⋅M)˟ ⋅sol = rhs or Jᵗ⋅sol = rhs where J is the jacobian and M the mass matrix.
- `bdlinsolver` bordered linear solver for the constraint equation
- `bdlinsolver_adjoint` bordered linear solver for the constraint equation with top-left block (J-iω⋅M)˟ or Jᵗ. Required in the linear solver for the Minimally Augmented Fold/Hopf functional. This option can be used to pass a dedicated linear solver for example with specific preconditioner.
- `update_minaug_every_step` update vectors `a, b` in Minimally Formulation every `update_minaug_every_step` steps
- `detect_codim2_bifurcation ∈ {0,1,2}` whether to detect Bogdanov-Takens, Bautin and Cusp. If equals `1` non precise detection is used. If equals `2`, a bisection method is used to locate the bifurcations. Default value = 2.
- `start_with_eigen = false` whether to start the Minimally Augmented problem with information from eigen elements. If `start_with_eigen = false`, then:

    - `a::Nothing` estimate of null vector of J (resp. J-iω⋅M) for Fold (resp. Hopf). If nothing is passed, a random vector is used. In case you do not rely on `AbstractArray`, you should probably pass this.
    - `b::Nothing` estimate of null vector of Jᵗ (resp. (J-iω⋅M)˟) for Fold (resp. Hopf). If nothing is passed, a random vector is used. In case you do not rely on `AbstractArray`, you should probably pass this.

- `kwargs` keywords arguments to be passed to the regular [continuation](@ref Library-Continuation)

where the parameters are as above except that you have to pass the branch `br` from the result of a call to `continuation` with detection of bifurcations enabled and `index` is the index of Hopf point in `br` you want to refine.

!!! tip "ODE problems"
    For ODE problems, it is more efficient to use the Matrix based Bordered Linear Solver passing the option `bdlinsolver = MatrixBLS()`

!!! tip "start_with_eigen"
    It is recommended that you use the option `start_with_eigen = false`
"""
function continuation(br::AbstractBranchResult,
                        ind_bif,
                        lens2::AllOpticTypes,
                        options_cont::ContinuationPar = getcontparams(br) ;
                        prob = getprob(br),
                        start_with_eigen = false,
                        detect_codim2_bifurcation = 2,
                        update_minaug_every_step = 1,
                        kwargs...)
    if isempty(br.specialpoint)
        error("The branch does not contain bifurcation points")
    end
    # options to detect codim2 bifurcations
    compute_eigen_elements = options_cont.detect_bifurcation > 0
    _options_cont = modify_contparams_for_codim2(detect_codim2_bifurcation, options_cont; update_minaug_every_step, kwargs...)
    my_args = (; start_with_eigen, compute_eigen_elements, update_minaug_every_step)

    if br.specialpoint[ind_bif].type == :hopf
        return continuation_hopf(prob, br, ind_bif, lens2, _options_cont; my_args..., kwargs...)
    else
        return continuation_fold(prob, br, ind_bif, lens2, _options_cont; my_args..., kwargs...)
    end
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# branch switching at BT / ZH / HH bifurcation point
"""
$(TYPEDSIGNATURES)

Automatic branch switching at a codim 2 bifurcation point (Bogdanov-Takens `:bt`, Zero-Hopf `:zh` or Hopf-Hopf `:hh`) detected on a curve of Fold / Hopf points. This call switches to the curve of Hopf / Fold points emanating from the bifurcation point.

# Arguments
- `br` branch of Fold or Hopf points computed with [`continuation`](@ref)
- `ind_bif` index of the bifurcation point in `br`
- `options_cont` continuation parameters for the bifurcated curve

# Optional arguments
- `alg = getalg(br)` continuation algorithm to be used for the bifurcated curve
- `δp` used to specify a particular guess for the parameter on the bifurcated curve, otherwise determined by `options_cont.ds`
- `detect_codim2_bifurcation::Int = 0` whether to detect codim 2 bifurcation points on the bifurcated curve, see [`continuation`](@ref)
- `update_minaug_every_step = 1` update frequency of the vectors `a, b` of the Minimally Augmented formulation
- `normal_form_kwargs = ()` `NamedTuple` of keyword arguments passed to [`get_normal_form`](@ref). For example, use `normal_form_kwargs = (detailed = Val(false),)` to skip the computation of the normal form coefficients.
- `kwargs` optional arguments passed to [`continuation`](@ref)
"""
function continuation(br::AbstractResult{Tkind, Tprob}, ind_bif::Int,
                        options_cont::ContinuationPar = getcontparams(br);
                        alg = getalg(br),
                        δp = nothing,
                        detect_codim2_bifurcation::Int = 0,
                        update_minaug_every_step = 1,
                        normal_form_kwargs = (),
                        kwargs...) where {Tkind <: AbstractTwoParamCont, Tprob <: Union{FoldMAProblem, HopfMAProblem}}

    verbose = get(kwargs, :verbosity, 0) > 0 ? true : false
    verbose && println("--> Considering bifurcation point:"); _show(stdout, br.specialpoint[ind_bif], ind_bif)

    bif_type = br.specialpoint[ind_bif].type
    if !(bif_type in (:bt, :zh, :hh))
        error("Only branching from Bogdanov-Takens, Zero-Hopf and Hopf-Hopf is allowed.")
    end

    if bif_type == :hh
        @assert Tkind <: HopfCont
    end

    # functional
    prob_ma = get_formulation(getprob(br))
    prob_vf = prob_ma.prob_vf

    # continuation parameters
    compute_eigen_elements = options_cont.detect_bifurcation > 0
    optionsCont = modify_contparams_for_codim2(detect_codim2_bifurcation, options_cont; update_minaug_every_step, kwargs...)

    # compute the normal form of the bifurcation point
    nf = get_normal_form(getprob(br), br, ind_bif; 
                            nev = options_cont.nev,
                            Teigvec = _getvectortype(br),
                            verbose,
                            bls = get_formulation(getprob(br)).linbdsolver,
                            bls_adjoint = get_formulation(getprob(br)).linbdsolver,
                            normal_form_kwargs...,
                            )

    # compute predictor for point on new branch
    ds = isnothing(δp) ? optionsCont.ds : δp

    if prob_ma isa FoldMinimallyAugmentedFormulation || bif_type == :hh
        # define guess for the first Hopf point on the branch
        pred = predictor(nf, Val(:HopfCurve), ds)
        # new continuation parameters
        parcont = pred.hopf(ds)
        # new full parameters
        params = set(set(nf.params, nf.lens[2], parcont[2]), nf.lens[1], parcont[1])
        # guess for the Hopf point
        hopfpt = BorderedArray(nf.x0 .+ pred.x0(ds), [parcont[1], pred.ω(ds)])
        # estimates for eigenvectors for ±iω
        ζ = pred.EigenVec(ds)
        ζstar = pred.EigenVecAd(ds)
        # put back original options
        @reset optionsCont.newton_options.eigsolver =
                getsolver(geteigensolver(optionsCont))
        @reset optionsCont.newton_options.linsolver = prob_ma.linsolver

        branch = continuation_hopf(prob_vf, alg,
            hopfpt, params,
            nf.lens...,
            ζ, ζstar,
            optionsCont;
            bdlinsolver = prob_ma.linbdsolver,
            compute_eigen_elements,
            update_minaug_every_step,
            kwargs...
            )
        return Branch(branch, nf)

    else
        @assert prob_ma isa HopfMinimallyAugmentedFormulation
        pred = predictor(nf, Val(:FoldCurve), 0.)
        # new continuation parameters
        parcont = pred.fold(ds)
        # new full parameters
        params = set(set(nf.params, nf.lens[2], parcont[2]), nf.lens[1], parcont[1])
        # guess for the fold point
        foldpt = BorderedArray(nf.x0 .+ 0 .* pred.x0(ds), parcont[1])
        # estimates for null eigenvectors
        ζ = pred.EigenVec(ds) |> real
        ζstar = pred.EigenVecAd(ds) |> real
        # put back original options
        @reset optionsCont.newton_options.eigsolver =
                getsolver(geteigensolver(optionsCont))
        @reset optionsCont.newton_options.linsolver = prob_ma.linsolver

        branch = continuation_fold(prob_vf, alg,
            foldpt, params,
            nf.lens...,
            ζ, ζstar,
            optionsCont;
            bdlinsolver = prob_ma.linbdsolver,
            compute_eigen_elements,
            update_minaug_every_step,
            kwargs...
            )
        return Branch(branch, nf)
    end
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDSIGNATURES)

This function uses information in the branch to detect codim 2 bifurcations like BT, ZH and Cusp.
"""
_correct_event_labels(contres::ContResult) = contres # TODO: find a way to remove this function
_correct_event_labels(::DCResult) = error("`_correct_event_labels` is not implemented for a deflated continuation result (::DCResult).")

function _correct_event_labels(contres::ContResult{Tkind}) where {Tkind <: Union{FoldCont, HopfCont}}
    conversion = if Tkind == FoldCont
        Dict(:bp => :bt, :hopf => :zh, :fold => :cusp, :nd => :nd, :btbp => :bt)
    elseif Tkind == HopfCont
        Dict(:bp => :zh, :hopf => :hh, :fold => :nd, :nd => :nd, :ghbt => :bt, :btgh => :bt, :btbp => :bt)
    end
    for (ind, bp) in pairs(contres.specialpoint)
        if bp.type in keys(conversion)
            @reset contres.specialpoint[ind].type = conversion[bp.type]
        end
    end
    return contres
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
is_supercritical(br::AbstractResult{<:HopfCont}, ind::Int) = real(br.l1[ind]) < 0
