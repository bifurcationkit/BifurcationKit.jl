abstract type AbstractBoundaryValueDiscretization end
# You must implement getparams(::AbstractBoundaryValueDiscretization)

# Periodic orbit computations by discretizing the time derivative (collocation, trapezoid)
abstract type AbstractDifferentialDiscretization <: AbstractBoundaryValueDiscretization end
# finite differences is a sub-case of Differential discretization
abstract type AbstractFiniteDifferencesDiscretization <: AbstractDifferentialDiscretization end

# Periodic orbit computations by shooting method
abstract type AbstractShootingDiscretization <: AbstractBoundaryValueDiscretization end
abstract type AbstractPoincareShootingDiscretization <: AbstractShootingDiscretization end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
function __get_curve_type_for_show(br::ContResult{ <: PeriodicOrbitCont })
    if getprob(br) isa PeriodicOrbitFunctionalColl
        return "PeriodicOrbitCont [Collocation]"
    elseif getprob(br) isa PeriodicOrbitFunctionalSh
        return "PeriodicOrbitCont [Collocation]"
    elseif getprob(br) isa PeriodicOrbitFunctionalTrap
        return "PeriodicOrbitCont [Trapeze]"
    end
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
function re_make(prob::AbstractDifferentialDiscretization;
                params = getparams(prob)
                )
    @set prob.prob_vf = re_make(prob.prob_vf; params)
end

# Shooting and PoincareShooting store params directly in the corresponding struct
function re_make(prob::AbstractShootingDiscretization;
                params = getparams(prob)
                )
    @set prob.par = params
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# get the number of time slices
@inline get_mesh_size(pb::AbstractBoundaryValueDiscretization) = pb.M
isinplace(::AbstractShootingDiscretization) = false

residual!(pb::PeriodicOrbit, out, x, pars) = po_residual!(get_discretization(pb), out, x, pars)
residual(pb::PeriodicOrbit, x, pars) = po_residual!(get_discretization(pb), VI.zerovector(x), x, pars)
get_discretization(disc::AbstractBoundaryValueDiscretization) = disc

"""
$(TYPEDSIGNATURES)

Compute the period of the periodic orbit associated to `x`.
"""
@inline getperiod(::AbstractBoundaryValueDiscretization, x, par = nothing) = _extract_period(x)
@inline getperiod(prob::AbstractWrapperPeriodicOrbitProblem, u, p) = getperiod(get_discretization(prob), u, p)

@inline _extract_period(x::AbstractVector) = x[end]
@inline _extract_period(x::BorderedArray)  = x.p

# The next method only used just in the current file. Allows to set the parameters, like during aBS
_set_params_in_po(pb::AbstractDifferentialDiscretization, pars) = (@set pb.prob_vf = re_make(pb.prob_vf; params = pars))
_set_params_in_po(pb::AbstractShootingDiscretization, pars) = (@set pb.par = pars)

# function to extract trajectories from branch
get_periodic_orbit(prob::AbstractWrapperPeriodicOrbitProblem, u, p) = get_periodic_orbit(get_discretization(prob), u, p)

# unwrap the saved periodic orbit solution for minimally augmented problems
_unwrap_po_from_ma(::AbstractBifurcationProblem, sol) = sol
_unwrap_po_from_ma(::AbstractMABifurcationProblem, sol) = get_solution(sol)

function get_periodic_orbit(br::AbstractBranchResult, ind::Int)
    prob = deepcopy(get_wrap_po(getprob(br)))
    sol  = _unwrap_po_from_ma(getprob(br), get_solx(br, ind))
    pars = getparams(br, ind)
    restore_problem!(prob, sol, pars)
    return get_periodic_orbit(prob, saved_solution(sol), pars)
end

# current periodic orbit vector, used to compute the period and the orbit
_po_current_x(::AbstractBifurcationProblem, iter, state) = getx(state)
_po_current_x(::AbstractMABifurcationProblem, iter, state) = getvec(getx(state), get_formulation(getprob(iter)))

const _POContKind = Union{PeriodicOrbitCont, AbstractTwoParamPeriodicOrbitCont}

"""
$(TYPEDSIGNATURES)

Compute the periodic orbit at the current continuation `state`, using the current mesh.
"""
get_periodic_orbit(iter::ContIterable{ <: _POContKind}, state::AbstractContinuationState) = get_periodic_orbit(getprob(iter), _po_current_x(getprob(iter), iter, state), getparams(iter, state))

"""
$(TYPEDSIGNATURES)

Return the period of the periodic orbit at the current continuation `state`.
"""
getperiod(iter::ContIterable{ <: _POContKind}, state::AbstractContinuationState) = getperiod(getprob(iter), _po_current_x(getprob(iter), iter, state), getparams(iter, state))

@inline has_hessian(::PeriodicOrbitFunctionalSh) = true

Base.size(pb::AbstractFiniteDifferencesDiscretization) = (pb.M, pb.N)
on_gpu(pb::AbstractFiniteDifferencesDiscretization) = pb.ongpu
has_hessian(pb::AbstractFiniteDifferencesDiscretization) = pb.d2F === nothing
isinplace(pb::AbstractFiniteDifferencesDiscretization) = isinplace(pb.prob_vf)

function applyJ!(pb, dest, x, p, dx) #TODO REMOVE?
    prob_vf = pb.prob_vf isa DAEMassBifProblem ? pb.prob_vf.prob_vf : pb.prob_vf
    if isinplace(pb)
        prob_vf.VF.J(dest, x, p, dx)
    else
        dest .= apply(jacobian(prob_vf, x, p), dx)
    end
    dest
end

"""
$(TYPEDSIGNATURES)

This function generates an initial guess for the solution of the problem `pb` based on the orbit `t -> orbit(t)` for t ∈ [0, 2π] and the period `period`. Used also in `generate_ci_problem`. Note that `period` is only appended at the end of the guess for non-`PoincareShooting` discretizations.
"""
function generate_solution(pb::AbstractBoundaryValueDiscretization, orbit, period)
    M = get_mesh_size(pb)
    orbitguess_a = [orbit(t) for t in LinRange(0, 2pi, M + 1)[1:M]]
    # append period at the end of the initial guess
    orbitguess_v = reduce(vcat, orbitguess_a)
    if pb  isa PoincareShooting
        return vec(orbitguess_v)
    else
        return vcat(vec(orbitguess_v), period) |> vec
    end
end

for PoType in (:POInterpolation, :BVPInterpolation)
    @eval begin
        @doc """
        $(TYPEDEF)

        Structure to encode the solution associated to a functional like `::Collocation` or `::Shooting`. In the particular case of `::Collocation`, this allows to use the collocation polynomials to interpolate the solution. Hence, for a solution `sol` of this type, one can call

            sol(t)

        on any time `t`.

        ## Fields
        $(TYPEDFIELDS)

        ## Methods
        - `getx(interp)`, getter: return `x``
        - `getprob(interp)`, getter: return `pb`
        """ struct $PoType{Tpb, Tx, Tp}
            "Problem."
            pb::Tpb
            "Solution."
            x::Tx
            "Parameters"
            pars::Tp
        end
        $PoType(prob::AbstractBoundaryValueDiscretization, x) = $PoType(prob, x, nothing)
        getx(interp::$PoType) = interp.x
        getprob(interp::$PoType) = interp.pb
    end
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# method to save solution on the branch
save_solution(::PeriodicOrbitFunctionalSh, x, p) = x

for PSType in (:POSavedSolutionAndState, 
               :BVPSavedSolutionAndState)
    @eval begin
        @doc """
        $(TYPEDEF)

        Structure to save a solution from a PO/BVP functional on the branch. This is useful for branching in case mesh adaptation is used or when the phase condition is adapted. This is for example returned by `save_solution(::PeriodicOrbitFunctionalColl, ...)`

        # Internal fields
        $(TYPEDFIELDS)

        # Methods
        - `saved_solution`
        """ struct $PSType{T1, T2, T3, T4}
            "Initial mesh."
            mesh::T1
            "Solution on time mesh."
            sol::T2
            "Adapted mesh."
            _mesh::T3
            "Phase condition."
            ϕ::T4
        end
        @inline saved_solution(saved_sol::$PSType) = saved_sol.sol
        minus(x::$PSType, y::$PSType) = minus(saved_solution(x), saved_solution(y))
    end
end
@inline saved_solution(x) = x
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDEF)

This struct allows to have a unified interface for periodic orbits methods to record solutions and for plotting for example. This is returned by `get_periodic_orbit`.

# Internal fields
$(TYPEDFIELDS)
"""
@with_kw_noshow struct BVPSolution{𝒯s, 𝒯u}
    "Time mesh."
    t::𝒯s
    "Solution discretized on time mesh."
    u::𝒯u
end
Base.getindex(sol::BVPSolution, i...) = getindex(sol.u, i...)
Base.axes(sol::BVPSolution, i) = axes(sol.u, i)
saved_solution(sol::BVPSolution) = sol.u # used for codim 2 NF (R1, R2, ...)
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
function restore_problem!(wrap::PeriodicOrbitFunctionalSh, x, pars)
    sh = get_discretization(wrap)
    updatesection!(sh, saved_solution(x), pars)
    return true
end

function update!(wrap::Union{PeriodicOrbitFunctionalSh, PeriodicOrbitFunctionalTrap}, iter, state::ContState)
    prob = get_discretization(wrap)
    success = converged(state)
    bisection = in_bisection(state)
    update_section_every_step = prob.update_section_every_step
    step = state.step
    z = getsolution(state)
    if success && mod_counter(step, update_section_every_step) && bisection == false
        @debug "[Periodic orbit] update section"
        # Trapeze and Shooting need the parameters for section update:
        updatesection!(prob, z.u, getparams(iter, state))
    end
    return true
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
const _po_sh_jacobian_types = (AutoDiffMF(),
                                MatrixFree(),
                                AutoDiffDense(),
                                AutoDiffDenseAnalytical(),
                                FiniteDifferences(),
                                FiniteDifferencesMF())

const DocStringJacobianPOSh = """
`jacobian` Specify the choice of the linear algorithm, which must belong to `$_po_sh_jacobian_types`. This is used to select a way of inverting the jacobian dG\n
    1. For `MatrixFree()`, matrix free jacobian, the jacobian is specified by the user in `prob`. This is to be used with an iterative solver (e.g. GMRES) to solve the linear system
    2. For `AutoDiffMF()`, we use Automatic Differentiation (AD) to compute the (matrix-free) derivative of `x -> prob(x, p)` using a directional derivative, also called JVP product. This is to be used with an iterative solver (e.g. GMRES) to solve the linear system
    3. For `AutodiffDense()`. Same as for `AutoDiffMF` but the jacobian is formed as a dense Matrix. You can use a direct solver or an iterative one.
    4. For `FiniteDifferences()`, same as for `AutoDiffDense` but we use Finite Differences to compute the jacobian of `x -> prob(x, p)` using the `δ = 1e-8` which can be passed as an argument.
    5. For `AutoDiffDenseAnalytical()`. Same as for `AutoDiffDense` but the jacobian is formed using a mix of AD and analytical formula.
    6. For `FiniteDifferencesMF()`, use Finite Differences to compute the matrix-free jacobian of `x -> prob(x, p)` using the `δ = 1e-8` which can be passed as an argument.
"""
##########################
@inline is_symmetric(prob::PeriodicOrbitFunctionalSh) = false
jacobian(prob::AbstractWrapperPeriodicOrbitProblem, x, p) = _jacobian_po(prob, prob.jacobian, x, p)

########
"""
$(TYPEDSIGNATURES)

Return the wrapped periodic orbit problem associated with `pb`.

For an `AbstractWrapperPeriodicOrbitProblem`, return `pb` itself. For a
`ContIterable`, unwrap `getprob(pb)`. For minimally augmented problems and
formulations, climb through `get_formulation` / `prob_vf`; for `FoldMAProblem`,
climb through `.prob`.

The result is the periodic orbit wrapper (`PeriodicOrbitFunctionalColl`,
`Shooting`, `Trapeze`, ...), not the underlying discretization. Use
`get_discretization` to obtain the latter.
"""
get_wrap_po(iter::ContIterable) = get_wrap_po(getprob(iter)) # useful getters for FloquetColl
get_wrap_po(pb::AbstractWrapperPeriodicOrbitProblem) = pb

_generate_jacobian(::AbstractBoundaryValueDiscretization, J::Union{AutoDiffDense,
                                                                FiniteDifferences,
                                                                AutoDiffMF,
                                                                MatrixFree,
                                                                FullLU,
                                                                FullMatrixFree,
                                                                FullSparse,
                                                                DenseAnalytical}, o, pars; k...) = J

_generate_jacobian(::AbstractBoundaryValueDiscretization, ::FiniteDifferencesMF, orbitguess, pars; δ = convert(VI.scalartype(orbitguess), 1e-8)) = (FiniteDifferencesMF(), δ)

function _generate_jacobian(disc::AbstractShootingDiscretization, ::AutoDiffDenseAnalytical, orbitguess, pars; k...)
    _J = po_jacobian(disc, orbitguess, pars)
    return (AutoDiffDenseAnalytical(), _J)
end
########
function _jacobian_po(wrap_po::AbstractWrapperPeriodicOrbitProblem, ::AutoDiffDense, x, p)
    ForwardDiff.jacobian(z -> residual(wrap_po, z, p), x)
end

function _jacobian_po(wrap_po::AbstractWrapperPeriodicOrbitProblem, ::FiniteDifferences, x, p)
    return finite_differences(z -> residual(wrap_po, z, p), x)
end

function _jacobian_po(wrap::AbstractWrapperPOShootingProblem, J::Tuple{AutoDiffDenseAnalytical, Tj}, x, p) where {Tj}
    sh = get_discretization(wrap)
    po_jacobian!(sh, J[2], x, p)
    return J[2]
end

function _jacobian_po(wrap_po::AbstractWrapperPeriodicOrbitProblem, J::Tuple{FiniteDifferencesMF, Tj}, x, p) where {Tj}
    δ = J[2]
    c = inv(2δ)
    return dx -> begin
        xp = VI.add(x, dx, δ, VI.One())    # x + δ*dx
        xm = VI.add(x, dx, -δ, VI.One())   # x - δ*dx
        yp = residual(wrap_po, xp, p)
        ym = residual(wrap_po, xm, p)
        return VI.add(yp, ym, -c, c)       # (yp - ym)/(2δ)
    end
end

function _jacobian_po(wrap_po::AbstractWrapperPeriodicOrbitProblem, ::AutoDiffMF, x, p)
    return dx -> ForwardDiff.derivative(z -> residual(wrap_po, x .+ z .* dx, p), 0)
end

_jacobian_po(wrap_po::AbstractWrapperPeriodicOrbitProblem, ::Union{MatrixFree, FullMatrixFree}, x, p) = dx -> po_jvp(get_discretization(wrap_po), x, p, dx)


"""
$(TYPEDSIGNATURES)

This is the Newton-Krylov Solver for computing a periodic orbit using the (Standard / Poincaré) Shooting method.
Note that the linear solver has to be appropriately set up in `options`.

# Arguments

Similar to [`newton`](@ref) except that `prob` is either a [`Shooting`](@ref) or a [`PoincareShooting`](@ref). These two problems have specific options to be tuned, we refer to their link for more information and to the tutorials.

- `disc` a problem of type `<: AbstractShootingDiscretization` encoding the shooting functional G.
- `orbitguess` a guess for the periodic orbit. See [`Shooting`](@ref) and See [`PoincareShooting`](@ref) for information regarding the shape of `orbitguess`.
- `options` same as for the regular [`newton`](@ref) method.

# Optional argument
$DocStringJacobianPOSh
""" # TODO This is a bit of a hack. It should be a Functional not a discretization like Collocation
function newton(disc::AbstractShootingDiscretization,
                orbitguess,
                options::NewtonPar;
                lens::OpticType = nothing,
                δ = getdelta(disc),
                kwargs...)
    jac = _generate_jacobian(disc, disc.jacobian, orbitguess, getparams(disc); δ)
    probw = PeriodicOrbitFunctionalSh(disc, jac, orbitguess, nothing, nothing)
    return solve(probw, Newton(), options; kwargs...)
end

"""
$(TYPEDSIGNATURES)

This is the deflated Newton-Krylov Solver for computing a periodic orbit using a (Standard / Poincaré) Shooting method.

# Arguments

Similar to [`newton`](@ref) except that `prob` is either a [`Shooting`](@ref) or a [`PoincareShooting`](@ref).

# Optional argument
$DocStringJacobianPOSh

# Output:
- solution::NonLinearSolution, see [`NonLinearSolution`](@ref)
"""
function newton(disc::AbstractShootingDiscretization,
                orbitguess::vectype,
                defOp::DeflationOperator{Tp, Tdot, T, vectype},
                options::NewtonPar{T, S, E};
                lens::OpticType = nothing,
                kwargs...,
            ) where {T, Tp, Tdot, vectype, S, E}
    jac = _generate_jacobian(disc, disc.jacobian, orbitguess, getparams(disc))
    probw = PeriodicOrbitFunctionalSh(disc, jac, orbitguess, nothing, nothing)
    return solve(probw, defOp, options; kwargs...)
end

#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Continuation for shooting problems
"""
$(TYPEDSIGNATURES)

This is the continuation method for computing a periodic orbit using a (Standard / Poincaré) Shooting method.

# Arguments

Similar to [`continuation`](@ref) except that `probPO` is either a [`Shooting`](@ref) or a [`PoincareShooting`](@ref). By default, it prints the period of the periodic orbit.

# Optional arguments
- `eigsolver` specify an eigen solver for the computation of the Floquet exponents, defaults to `FloquetQaD`
$DocStringJacobianPOSh
""" # TODO This is a bit of a hack. It should be a Functional not a discretization like Collocation
function continuation(discPO::AbstractShootingDiscretization,
                        orbitguess,
                        alg::AbstractContinuationAlgorithm,
                        contParams::ContinuationPar,
                        linear_algo::AbstractBorderedLinearSolver;
                        δ = convert(VI.scalartype(orbitguess), getdelta(discPO)),
                        eigsolver = FloquetQaD(geteigensolver(contParams)),
                        record_from_solution = nothing,
                        plot_solution = nothing,
                        kwargs...)
    if isnothing(getlens(discPO))
        error("You need to provide a lens for your periodic orbit problem.")
    end
    jacobianPO = discPO.jacobian
    jac = _generate_jacobian(discPO, jacobianPO, orbitguess, getparams(discPO); δ)
    if compute_eigenelements(contParams)
        contParams = @set contParams.newton_options.eigsolver = eigsolver
    end

    _plotsol  = modify_po_plot(discPO, getparams(discPO), getlens(discPO); plot_solution)
    record_po = RecordForPeriodicOrbits(record_from_solution, nothing)
    wrap = PeriodicOrbitFunctionalSh(discPO, jac, orbitguess, _plotsol, record_po)

    br = continuation(
        wrap, alg,
        contParams;
        kwargs...,
        linear_algo,
        kind = PeriodicOrbitCont(),
        )
    return br
end

"""
$(TYPEDSIGNATURES)

This is the continuation routine for computing a periodic orbit.

# Arguments

Similar to [`continuation`](@ref) except that `prob::AbstractBoundaryValueDiscretization`.

# Optional argument
- `linear_algo::AbstractBorderedLinearSolver`
$DocStringJacobianPOSh

"""
function continuation(disc::AbstractBoundaryValueDiscretization,
                    orbitguess,
                    alg::AbstractContinuationAlgorithm,
                    _contParams::ContinuationPar;
                    linear_algo::Ty = nothing,
                    kwargs...) where {Ty}
    _linear_algo = (Ty == Nothing) ?  MatrixBLS() : linear_algo
    return continuation(disc, orbitguess, alg, _contParams, _linear_algo; kwargs...)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDSIGNATURES)

Perform automatic branch switching from a Hopf bifurcation point labelled `ind_bif` in the list of the bifurcated points of a previously computed branch `br::ContResult`. It first computes a Hopf normal form.

# Arguments

- `br` branch result from a call to `continuation`
- `ind_hopf` index of the bifurcation point in `br`
- `contParams` parameters for the call to `continuation`
- `disc` discretization used to specify the way toc compute the periodic orbit. It can be [`Trapeze`](@ref), [`Collocation`](@ref), [`Shooting`](@ref) or [`PoincareShooting`](@ref) .

# Optional arguments

- `alg = getalg(br)` continuation algorithm used for the bifurcated branch. It is inherited from the branch `br`.
- `δp` used to specify the guess for the parameter on the bifurcated branch which otherwise defaults to `contParams.ds`. This allows to use an initial step larger than `contParams.dsmax`.
- `ampfactor = 1` multiplicative factor to alter the amplitude of the bifurcated solution. Useful to magnify the bifurcated solution when the bifurcated branch is very steep.
- `bif_prob = getprob(br)` bifurcation problem used both for the Hopf normal form and for building the periodic orbit problem. It must correspond to `br` (same equations, `lens` and parameters).
- `normal_form_kwargs = ()` `NamedTuple` of keyword arguments passed to [`hopf_normal_form`](@ref). For example, use `normal_form_kwargs = (detailed = Val(false),)` or `normal_form_kwargs = (start_with_eigen = Val(false),)`.
- `usedeflation = false` whether to use nonlinear deflation (see [Deflated problems](@ref)) to help finding the guess on the bifurcated branch
- all `kwargs` from [`continuation`](@ref)

A modified version of `prob` is passed to `plot_solution` and `finalise_solution`.

!!! note "Linear solver"
    You have to be careful about the options `contParams.newton_options.linsolver`. In the case of Matrix-Free solver, you have to pass the right number of unknowns `N * M + 1`. Note that the options for the preconditioner are not accessible yet.
"""
function continuation(br::AbstractBranchResult, 
                      ind_bif::Int,
                      _contParams::ContinuationPar,
                      disc::AbstractBoundaryValueDiscretization ;
                      bif_prob = getprob(br),
                      normal_form_kwargs = (),
                      kwargs...)
    verbose = get(kwargs, :verbosity, 0) > 1
    verbose && (println("──▶ Considering bifurcation point:"); _show(stdout, br.specialpoint[ind_bif], ind_bif))
    hopfpt = hopf_normal_form(bif_prob, br, ind_bif; nev = length(eigenvalsfrombif(br, ind_bif)), verbose, normal_form_kwargs...)
    return _continuation(hopfpt, bif_prob, _contParams, disc; verbose, alg = getalg(br), kwargs...)
end

function _continuation(hopfpt::Hopf,
                      bif_prob::AbstractBifurcationProblem,
                      _contParams::ContinuationPar,
                      disc::AbstractBoundaryValueDiscretization;
                      verbose = false,
                      alg = PALC(),
                      δp = nothing,
                      ampfactor = 1,
                      usedeflation = false,
                      kwargs...)
    # compute predictor for point on new branch
    ds = isnothing(δp) ? _contParams.ds : δp
    𝒯 = typeof(ds)
    pred = predictor(hopfpt, ds; ampfactor = 𝒯(ampfactor))

    # we compute a phase so that the constraint equation
    # < u(0) − u_hopf, ψ > = 0 is satisfied.
    ζr = real.(hopfpt.ζ)
    ζi = imag.(hopfpt.ζ)
    # this phase is for POTrap problem constraint to be satisfied
    ϕ = atan(VI.inner(ζr, ζr), VI.inner(ζi, ζr))

    verbose && printstyled(color = :green, "━"^55*
            "\n┌─ Start branching from Hopf bif. point to periodic orbits.",
            "\n├─ Bifurcation type = ", hopfpt.type,
            "\n├─── Hopf param  p0 = ", hopfpt.p,
            "\n├─── new param    p = ", pred.p, ", p - p0 = ", pred.p - hopfpt.p,
            "\n├─── amplitude p.o. = ", pred.amp,
            "\n├─── period       T = ", pred.period,
            "\n├─── phase        ϕ = ", ϕ / pi, "⋅π",
            "\n├─ Method = \n", disc, "\n")

    if pred.amp > 0.1
        @debug "The guess for the amplitude of the first periodic orbit on the bifurcated branch obtained by the predictor is not small: $(pred.amp). This may lead to convergence failure of the first newton step or select a branch far from the Hopf point.\nYou can either decrease `ds` or `δp` (which is  how far from the bifurcation point you want the branch of periodic orbits to start). Alternatively, you can specify a multiplicative factor `ampfactor` to be applied to the predictor amplitude."
    end

    # extract the vector field and use it possibly to affect the PO functional
    bif_prob_rm = re_make(bif_prob; params = setparam(bif_prob, pred.p)) # TODO Not good: we cannot change lens

    # build the initial guess
    M = get_mesh_size(disc)
    orbitguess_a = [pred.orbit(t - ϕ) for t in LinRange(0, 2pi, M + 1)[1:M]] # GIVES RUNTIME DISPATCH
    probPO, orbitguess = re_make(disc, bif_prob_rm, hopfpt, ζr, orbitguess_a, abs(2pi/pred.ω); orbit = pred.orbit)

    if get_newton_options(_contParams).linsolver isa GMRESIterativeSolvers
        _contParams = @set _contParams.newton_options.linsolver.N = length(orbitguess)
    end

    if usedeflation # TODO: this is a bit of a hack
        verbose &&
            println("\n├─ Attempt branch switching\n──> Compute point on the current branch...")
        probPO isa PoincareShooting &&
            @warn "Poincaré Shooting does not work very well with stationary states."
        optn = get_newton_options(_contParams)

        # we start with the case of zero amplitude
        orbitzeroamp_a = [hopfpt.x0 for _ = 1:M]
        # this factor prevent shooting jacobian from being singular at fixed points
        if probPO isa PoincareShooting
            Tfactor = 0
        elseif probPO isa AbstractFiniteDifferencesDiscretization
            Tfactor = 100 / abs(2pi / pred.ω)
        else
            Tfactor = 0.001
        end
        cb = get(kwargs, :callback_newton, cb_default)
        # TODO should only update guess here, cf Poincaré
        probPO0, orbitzeroamp = re_make(probPO, bif_prob, hopfpt, ζr, orbitzeroamp_a, 𝒯(Tfactor * abs(2pi / pred.ω)))
        sol0 = newton(probPO0, orbitzeroamp, optn; callback = cb, kwargs...)

        # find the bifurcated branch using deflation
        if ~(probPO isa PoincareShooting)
            deflationOp = DeflationOperator(2, (x, y) -> VI.inner(x[begin:end-1], y[begin:end-1]), one(𝒯), [sol0.u]; autodiff = true)
        else
            deflationOp = DeflationOperator(2, (x, y) -> VI.inner(x, y) / M, one(𝒯), [sol0.u]; autodiff = true)
        end

        verbose && println("\n──▶ Compute point on bifurcated branch...")
        solbif = newton(probPO, orbitguess, deflationOp, (@set optn.max_iterations = 10 * optn.max_iterations); callback = cb, kwargs...)
        if converged(solbif) == false
            error("Deflated newton did not converge")
        end
        orbitguess .= solbif.u

        branch = continuation(
            probPO, orbitguess, alg,
            _contParams;
            kwargs...,
        )

        return Branch(branch, hopfpt)
    end

    # perform continuation
    branch = continuation(
        probPO, orbitguess, alg,
        _contParams;
        kwargs...
    )
    return Branch(branch, hopfpt)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDSIGNATURES)

Branch switching from the curve of Hopf bifurcation points to the curve of periodic orbits emanating from it.

# Arguments
- `br_hopf` curve of kind `HopfCont` that is a curve of Hopf bifurcation points.
- `ind_pt::Int` index of Hopf points from `br_hopf`.
- `disc` discretization for computing periodic orbits.

# Keyword arguments
- `lens` parameter axis to be used for the continuation
"""
function continuation_from_hopf_point(br_hopf::AbstractResult{HopfCont, Tprob},
                      ind_pt::Int,
                      options_cont::ContinuationPar,
                      disc::AbstractBoundaryValueDiscretization;
                      lens = getlens(br_hopf),
                      nev::Int = length(eigenvals(br_hopf, ind_pt)),
                      scaleζ = norm,
                      kwargs...) where {Tprob <: HopfMAProblem}
    verbose = get(kwargs, :verbosity, 0) > 1 ? true : false
    hopt_point = br_hopf.sol[ind_pt]
    𝐇 = get_formulation(getprob(br_hopf))
    vector_field = 𝐇.prob_vf

    ω = get_frequency(hopt_point.x, 𝐇) |> abs
    x0 = get_solution(hopt_point.x)
    params = getparams(br_hopf, ind_pt)

    L = jacobian(vector_field, x0, params)
    L★ = has_adjoint(vector_field) ? jacobian_adjoint(vector_field, x0, params) : adjoint(L)
    Mass = getmassmatrix(vector_field, x0, params)
    Mass★ = has_massmatrix_adjoint(vector_field) ? getmassmatrix_adjoint(vector_field, x0, params) : adjoint(Mass)

    _tmp_vector_complex =  VI.scale(_copy(x0), one(Complex{VI.scalartype(x0)}))
    a = _randn(_tmp_vector_complex); VI.scale!(a, 1 / scaleζ(a))
    b = _randn(_tmp_vector_complex); VI.scale!(b, 1 / scaleζ(b))

    (; v, w) = __compute_bordered_vectors_hopf(𝐇.linbdsolver, 𝐇.linbdsolverAdjoint, Mass, Mass★, L, L★, ω, a, b, VI.zerovector(a))
    ζ = v; ζ★ = w; VI.scale!(ζ, 1 / scaleζ(ζ))

    # normalise left eigenvector
    ζ★ ./= conj(dot_with_mass(ζ★, Mass, ζ))
    @assert dot_with_mass(ζ★, Mass, ζ) ≈ 1

    hopfpt = Hopf(x0, nothing, _get(params, lens),
                ω,
                params, lens,
                ζ, ζ★,
                HopfNormalForm(a = missing, 
                               b = missing,
                               Ψ110 = missing,
                               Ψ001 = missing,
                               Ψ200 = missing
                        ),
                Symbol("?")
                )

    # we compute the Hopf normal form
    nf = __hopf_normal_form(vector_field, hopfpt, 𝐇.linsolver ; verbose, L, Mass)
    @debug "[PO from Hopf curve]" nf params nf.nf.b/br_hopf[ind_pt].l1
    if ~(nf.nf.b ≈ br_hopf[ind_pt].l1)
        @warn("The computation of the Lyapunov exponent for the Hopf normal form differs from the one recorded in the Hopf curve. If you used a a different norm or automatic differentiation, nevermind this warning.")
    end
    bifprob = re_make(vector_field; lens, params)
    return _continuation(nf, bifprob, options_cont, disc; kwargs...)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Branch switching from bifurcations of periodic orbits
"""
$(TYPEDSIGNATURES)

Branch switching at a bifurcation point of periodic orbits (PO) specified by a `br::AbstractBranchResult`. The functional for computing the PO is `getprob(br)`. A deflated Newton-Krylov solver can be used to improve the branch switching capabilities.

# Arguments
- `br` branch of periodic orbits
- `ind_bif` index of the bifurcation point (BP/PD)
- `_contParams` continuation parameters, see [`continuation`](@ref)

# Optional arguments
- `δp = _contParams.ds` used to specify a particular guess for the parameter in the branch which is otherwise determined by `contParams.ds`. This allows to use a step larger than `contParams.dsmax`.
- `ampfactor = 1` factor which alters the amplitude of the bifurcated solution. Useful to magnify the bifurcated solution when the bifurcated branch is very steep.
- `usedeflation = false` whether to use nonlinear deflation (see [Deflated problems](@ref)) to help finding the guess on the bifurcated branch
- `normal_form_kwargs = ()` `NamedTuple` of keyword arguments passed to [`get_normal_form`](@ref). For example, use `normal_form_kwargs = (prm = Val(true),)` to compute the period-doubling normal form with the Poincaré return map.

## For continuation
- `linear_algo = nothing`, same as for [`continuation`](@ref); when `nothing`, a `BorderingBLS` is built from `_contParams.newton_options.linsolver`.
- `kwargs` keywords arguments used for a call to the regular [`continuation`](@ref) and the ones specific to periodic orbits (POs).
"""
function continuation(br::AbstractResult{PeriodicOrbitCont, Tprob},
                      ind_bif::Int,
                      _contParams::ContinuationPar = getcontparams(br);
                      alg = getalg(br),
                      δp = _contParams.ds, 
                      ampfactor = 1,
                      usedeflation = false,
                      linear_algo = nothing,
                      normal_form_kwargs = (),
                      kwargs...) where {Tprob <: AbstractWrapperPeriodicOrbitProblem}
    bifpt = br.specialpoint[ind_bif]
    bptype = bifpt.type
    if ~(bptype in (:pd, :bp, :nd))
        error("Branching from $(bptype) not possible yet.")
    end
    if abs(bifpt.δ[1]) != 1
        error("Only simple bifurcation points are handled properly.")
    end
    nf = get_normal_form(br, ind_bif; 
                            detailed = Val(true),
                            autodiff = true,
                            normal_form_kwargs...
                            )
    pred = predictor(nf, δp, ampfactor)
    if pred isa EmptyPredictor
        @debug "[aBS] The predictor is empty. Probably a Fold point. See\n $nf"
        return nothing #TODO: EmptyBranch
    end
    orbitguess = pred.orbitguess
    newp = get_predicted_param(pred)  # new parameter value
    new_disc = get_discretization(pred.prob) # modified discretization

    verbose = get(kwargs, :verbosity, 0) > 0
    verbose && printstyled(color = :green, "━"^55*
            "\n┌─ Start branching from $(bptype) point to periodic orbits.",
            "\n├─ Bifurcation type = ", bifpt.type,
            "\n├─── normal form    = ", true ? "based on $(nf.prm ? "Poincaré" : "Iooss") formulation" : "none",
            "\n├─── bif. param  p0 = ", bifpt.param,
            "\n├─── period at bif. = ", getperiod(getprob(br), bifpt.x, setparam(br, bifpt.param)),
            "\n├─── new param    p = ", newp, 
            "\n├─── p - p0         = ", newp - bifpt.param,
            "\n├─── amplitude p.o. = ", pred.ampfactor,
            "\n")

    if pred.ampfactor > 0.1
        @warn "The amplitude of the first periodic orbit on the bifurcated branch\nobtained by the predictor is not small, it is = $(pred.ampfactor).\nYou can either decrease the step size `ds` or specify the distance `δp`\nfrom the bifurcation point where the branch of periodic orbits originates.\nYou can also decrease `ampfactor`"
    end

    # a priori, the following do not overwrite the options in br
    # hence the results / parameters in br are kept intact)
    _contParams = _update_cont_params(_contParams, new_disc, orbitguess)
    new_disc = _set_params_in_po(new_disc, setparam(br, newp))

    if usedeflation
        verbose && println("\n├─ Attempt branch switching\n──> Compute point on the current branch...")
        optn = get_newton_options(_contParams)
        # find point on the first branch
        # TODO! This should not be! Call it po_from_disc_newton ?
        sol0 = newton(new_disc, pred.po, optn; kwargs...)
        if converged(sol0) == false
            error("The first guess did not converge")
        end

        # find the bifurcated branch using deflation
        deflationOp = DeflationOperator(2, (x, y) -> VI.inner(x[begin:end-1], y[begin:end-1]), one(VI.scalartype(orbitguess)), [sol0.u]; autodiff = true)
        verbose && println("\n──> Compute point on the bifurcated branch...")
        solbif = newton(new_disc, orbitguess, deflationOp, (@set optn.max_iterations = 10 * optn.max_iterations) ; kwargs...,)
        if converged(solbif) == false
            error("Deflated newton did not converge")
        end
        orbitguess .= solbif.u
    end

    # _linear_algo = isnothing(linear_algo) ? BorderingBLS(_contParams.newton_options.linsolver) : linear_algo

    branch = continuation( new_disc, orbitguess, alg, _contParams;
        linear_algo = linear_algo,
        kwargs..., # put this first to be overwritten by the following
        kind = getkind(br),
        record_from_solution = record_from_solution(getprob(br)),
    )

    return Branch(branch, nf)
end
