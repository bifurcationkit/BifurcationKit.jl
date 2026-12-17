"""
$(TYPEDSIGNATURES)

[Internal] This function is not meant to be called directly.

This function is the analog of [`continuation`](@ref) when the first two points on the branch are passed (instead of a single one). Hence `x0` is the first point on the branch (with pseudo arc length `s=0`) with parameter `par0` and `x1` is the second point with parameter `set(par0, lens, p1)`.
"""
function continuation(prob::AbstractBifurcationProblem,
                      x0::Tv, par0,     # first point on the branch
                      x1::Tv, p1::Real, # second point on the branch
                      alg, lens::AllOpticTypes,
                      contParams::ContinuationPar;
                      bothside::Val{bs} = Val(false),
                      kwargs...) where {Tv, bs}
    # update alg linear solver with contParams.newton_options.linsolver
    alg = update(alg, contParams, nothing)
    # check the sign of ds
    dsfactor = sign(p1 - _get(par0, lens))
    # create an iterable
    _contParams = @set contParams.ds = abs(contParams.ds) * dsfactor
    prob2 = re_make(prob; lens, params = par0)
    p0 = _get(par0, lens)
    itfw = ContIterable(prob2, alg, _contParams; kwargs...)
    if ~bs
        return continuation(itfw, x0, p0, x1, p1)
    else
        # initial state shared by both sides
        initial_cont_state = iterate_from_two_points(itfw, x0, p0, x1, p1)
        # save the problem state before the forward continuation
        initial_parameters = setparam(getprob(itfw), getp(initial_cont_state))
        initial_solution = save_solution(getprob(itfw), _copy(getx(initial_cont_state)), initial_parameters)
        # forward side
        resfw = continuation(itfw, copy(initial_cont_state))
        # backward side: reverse ds, use a fresh iterator and restore the problem
        # (important for stateful problems)
        initial_cont_state.ds *= -1
        itbw = ContIterable(prob2, alg, _contParams; kwargs...)
        restore_problem!(getprob(itbw), initial_solution, initial_parameters)
        update_predictor!(initial_cont_state, itbw)
        resbw = continuation(itbw, initial_cont_state)
        return _merge(resfw, resbw)
    end
end

function continuation(it::ContIterable, x0, p0::Real, x1, p1::Real)
    # We compute the cache for the continuation, i.e. state::ContState.
    # In this call, we also compute the initial point on the branch (and its stability) and the initial tangent.
    state = iterate_from_two_points(it, x0, p0, x1, p1)
    contres = ContResult(it, state)
    return continuation!(it, state, contres)
end

"""
$(TYPEDSIGNATURES)

Automatic branch switching at branch points based on a computation of the normal form. More information is provided in [Branch switching](@ref Branch-switching-page). An example of use is provided in [2d generalized Bratu–Gelfand problem](@ref).

# Arguments
- `br`: branch result from a call to [`continuation`](@ref) containing the bifurcation point
- `ind_bif`: index of the bifurcation point in `br` from which to branch
- `options_cont`: continuation parameters for the new branch

# Optional arguments
- `alg = getalg(br)` continuation algorithm to be used, default value: `getalg(br)`
- `δp` used to specify a specific value for the parameter on the bifurcated branch which is otherwise determined by `options_cont.ds`. This allows to use a step larger than `options_cont.dsmax`.
- `ampfactor = 1` factor to alter the amplitude of the bifurcated solution. Useful to magnify the bifurcated solution when the bifurcated branch is very steep. Can also be used to select the upper/lower branch in Pitchfork bifurcations. See also `use_normal_form` below.
- `use_normal_form = true`. If `use_normal_form = true`, the normal form is computed as well as its predictor and a guess is automatically formed. If `use_normal_form = false`, the parameter value `p = p₀ + δp` and the guess `x = x₀ + ampfactor .* e` (where `e` is a vector of the kernel) are used as initial guess. This is useful in case automatic branch switching does not work.
- `normal_form_kwargs = ()` `NamedTuple` of keyword arguments passed to [`get_normal_form`](@ref). For example, use `normal_form_kwargs = (detailed = Val(false),)` to skip the computation of the normal form coefficients.
- `plot_solution` change plot solution method in the problem `getprob(br)`
- `usedeflation = false` whether to use nonlinear deflation (see [Deflated problems](@ref Deflated-problems)) to help finding the guess on the bifurcated
- `deflated_newton_kwargs = ()` `NamedTuple` of keyword arguments controlling the deflated newton used when `usedeflation = true`. Available keys: `max_iter_deflation` (number of newton steps in the deflated newton), `verbosedeflation` (whether to print the deflated newton iterations), `perturb_guess = identity` (perturbation function applied to the guess from the predictor just before the deflated-newton correction) and `linsolver` (linear solver used for the deflated newton).
- `Teigvec = _getvectortype(br)` type of the eigenvector. Useful when `br` was loaded from a file and this information was lost
- `kwargs` optional arguments to be passed to [`continuation`](@ref), the regular `continuation` one.

!!! tip "Advanced use"
    In the case of a very large model and use of special hardware (GPU, cluster), we suggest to decouple the computation of the reduced equation, the predictor and the bifurcated branches. Have a look at `methods(BifurcationKit.multicontinuation)` to see how to call these versions. These methods has been tested on GPU with very high memory pressure.
"""
function continuation(br::AbstractResult{Tkind, Tprob}, 
                      ind_bif::Int, 
                      options_cont::ContinuationPar = getcontparams(br);

                      alg = getalg(br),

                      δp = nothing, 
                      ampfactor::Real = 1,
                      Teigvec::𝒯eigvec = _getvectortype(br), # used in deflation, not just for normal form
                      normal_form_kwargs = (),

                      usedeflation::Bool = false,
                      deflated_newton_kwargs = (
                            max_iter_deflation = min(50, 15 * get_newton_options(options_cont).max_iterations),
                            perturb_guess = identity,
                      ),

                      kwargs...) where {Tprob, 𝒯eigvec, Tkind <: AbstractOneParamContEquilibrium}
    # The usual branch switching algorithm is described in the work of Keller. 
    # "Numerical solution of bifurcation and nonlinear eigenvalue problems."
    # We do not use this algorithm but instead compute the Lyapunov-Schmidt decomposition and solve the polynomial equation.

    if (br.specialpoint[ind_bif].type in (:bp, :nd)) == false 
        error("You cannot branch from a :$(br.specialpoint[ind_bif].type) point using these arguments.\n")
    end

    verbose = get(kwargs, :verbosity, 0) > 0
    verbose && println("──▶ Considering bifurcation point:")
    verbose && _show(stdout, br.specialpoint[ind_bif], ind_bif)

    if kernel_dimension(br, ind_bif) > 1
        return multicontinuation(br,
                                ind_bif,
                                options_cont;
                                alg,

                                δp,
                                ampfactor,
                                normal_form_kwargs,

                                deflated_newton_kwargs,
                                kwargs...)
    end

    # compute predictor for point on new branch
    ds = isnothing(δp) ? options_cont.ds : δp
    Ty = typeof(ds)

    # compute the normal form of the bifurcation point
    bp = get_normal_form1d(getprob(br), br, ind_bif; 
                            verbose,
                            Teigvec,
                            nev = options_cont.nev,
                            scaleζ = norm,
                            start_with_eigen = Val(true),
                            normal_form_kwargs...,
                            )

    # compute predictor for a point on new branch
    pred = predictor(bp, ds; verbose, ampfactor = Ty(ampfactor))

    if pred isa EmptyPredictor
        @debug "[aBS] The predictor is empty. Probably a Fold point. See\n $bp"
        return nothing
    end

    verbose && printstyled(color = :green,  "\n──▶ Start branch switching. 
                                             \n──▶ Bifurcation type = ", type(bp), 
                                            "\n────▶ newp      = ", get_predicted_param(pred), ", δp = ", get_predicted_param(pred) - br.specialpoint[ind_bif].param, 
                                            "\n────▶ amplitude = ", pred.amp,
                                            "\n")

    if pred.amp > 1//10
        @debug "The guess for the amplitude of the first periodic orbit on the bifurcated branch obtained by the predictor is not small: $(pred.amp). This may lead to convergence failure of the first newton step or select a branch far from the bifurcation point.\nYou can either decrease `ds` or `δp` (which is how far from the bifurcation point you want the branch of equilibria to start). Alternatively, you can specify a multiplicative factor `ampfactor` to be applied to the predictor amplitude."
    end

    if usedeflation
        verbose && println("\n────▶ Compute point on the current branch with nonlinear deflation...")
        optn = get_newton_options(options_cont)
        max_iter_deflation = get(deflated_newton_kwargs, :max_iter_deflation, min(50, 15 * get_newton_options(options_cont).max_iterations))
        verbosedeflation = get(deflated_newton_kwargs, :verbosedeflation, false)
        optnDf = setproperties(optn; max_iterations = max_iter_deflation, verbose = verbosedeflation)

        perturb_guess = get(deflated_newton_kwargs, :perturb_guess, identity)
        lsdefop = get(deflated_newton_kwargs, :linsolver, DeflatedProblemCustomLS())
        x0def = convert(Teigvec, pred.x0)
        # find the bifurcated branch using nonlinear deflation
        solbif = newton(getprob(br), 
                        x0def, 
                        perturb_guess(pred.x1), 
                        setparam(br, get_predicted_param(pred)), 
                        optnDf,
                        DeflationOperator(2, one(VI.scalartype(x0def)), Vector{typeof(x0def)}(), _copy(x0def); autodiff = true),
                        lsdefop)
        if ~converged(solbif[1])
            @warn "Deflated newton did not converge for the first guess on the bifurcated branch."
        end
        _copyto!(pred.x1, solbif[1].u)
    end

    # perform continuation
    kwargs_cont = _keep_continuation_options(values(kwargs))
    branch = continuation(getprob(br),
                            bp.x0, bp.params, # first point on the branch
                            pred.x1, get_predicted_param(pred),  # second point on the branch
                            alg, getlens(br),
                            options_cont; 
                            kind = getkind(br),
                            kwargs_cont...)
    return Branch(branch, bp)
end

# same but for a Branch
continuation(br::AbstractBranchResult, 
            ind_bif::Int, 
            options_cont::ContinuationPar = getcontparams(br) ; 
            kwargs...) = continuation(get_contresult(br), 
                                      ind_bif, 
                                      options_cont; 
                                      kwargs...)

"""
$(TYPEDSIGNATURES)

Automatic branch switching at branch points based on a computation of the normal form. More information is provided in [Branch switching](@ref). An example of use is provided in [2d generalized Bratu–Gelfand problem](@ref).

# Arguments
- `br` branch result from a call to [`continuation`](@ref)
- `ind_bif` index of the bifurcation point in `br` from which you want to branch from
- `options_cont` options for the call to [`continuation`](@ref)

# Optional arguments
- `alg = getalg(br)` continuation algorithm to be used, default value: `getalg(br)`
- `δp` used to specify a particular guess for the parameter on the bifurcated branch which is otherwise determined by `options_cont.ds`. This allows to use a step larger than `options_cont.dsmax`.
- `ampfactor = 1` factor which alters the amplitude of the bifurcated solution. Useful to magnify the bifurcated solution when the bifurcated branch is very steep.
- `normal_form_kwargs = ()` `NamedTuple` of keyword arguments passed to [`get_normal_form`](@ref).
- `deflated_newton_kwargs = ()` `NamedTuple` of keyword arguments controlling the deflated newton. Available keys: `max_iter_deflation` (number of newton steps in the deflated newton), `verbosedeflation` (whether to print the deflated newton iterations), `perturb_guess = identity` (perturbation function applied to the guess from the predictor just before the deflated-newton correction) and `linsolver` (linear solver used for the deflated newton).
- `scaleζ` norm used to normalize eigenbasis when computing the reduced equation
- `Teigvec` type of the eigenvector. Useful when `br` was loaded from a file and this information was lost
- `ζs` basis of the kernel
- `kwargs` optional arguments to be passed to [`continuation`](@ref), the regular `continuation` one.

!!! tip "Advanced use"
    In the case of a very large model and use of special hardware (GPU, cluster), we suggest to discouple the computation of the reduced equation, the predictor and the bifurcated branches. Have a look at `methods(BifurcationKit.multicontinuation)` to see how to call these versions. These methods has been tested on GPU with very high memory pressure.
"""
function multicontinuation(br::AbstractBranchResult,
                            ind_bif::Int, 
                            options_cont::ContinuationPar = getcontparams(br);
                            normal_form_kwargs = (),
                            deflated_newton_kwargs = (),
                            kwargs...)

    verbose = get(kwargs, :verbosity, 0) > 0 ? true : false
    # TODO: the following makes the function type unstable. Calling directly get_normal_formNd impeds logic because of L270 multicontinuation(...) = nothing
    bpnf = get_normal_form(getprob(br), br, ind_bif; Teigvec = _getvectortype(br), nev = options_cont.nev, verbose, normal_form_kwargs...)

    return multicontinuation(br,
                            bpnf,
                            options_cont;
                            deflated_newton_kwargs,
                            kind = getkind(br),
                            kwargs...)
end

# for AbstractBifurcationPoint (like Hopf, BT, ...), it must return nothing to prevent from calling the function
multicontinuation(::AbstractBranchResult, ::AbstractBifurcationPoint, ::ContinuationPar; kwargs...) = nothing

# general function for branching from Nd bifurcation points
function multicontinuation(br::AbstractBranchResult,
                           bp::NdBranchPoint,
                           options_cont::ContinuationPar = getcontparams(br);
                           δp = nothing,
                           ampfactor::Real = 1,
                           perturb = identity,
                           kwargs...)
    deflated_newton_kwargs = get(kwargs, :deflated_newton_kwargs, ())
    verbose = get(kwargs, :verbosity, 0) > 0 ? true & get(deflated_newton_kwargs, :verbosedeflation, true) : false
    ds = abs(isnothing(δp) ? options_cont.ds : δp)
    # get prediction from solving the reduced equation
    rootsNFm, rootsNFp = predictor(bp, ds;  verbose, perturb, ampfactor)
    return multicontinuation(br, bp, (before = rootsNFm, after = rootsNFp), options_cont; δp, kwargs...)
end

"""
$(TYPEDSIGNATURES)

Function to transform predictors `solfromRE` in the normal form coordinates of `bpnf` into solutions. Note that `solfromRE = (before = Vector{vectype}, after = Vector{vectype})`.
"""
function get_first_points_on_branch(br::AbstractBranchResult,
                                    bpnf::NdBranchPoint, solfromRE,
                                    options_cont::ContinuationPar = getcontparams(br) ;
                                    δp = nothing,
                                    usedeflation = true,
                                    deflated_newton_kwargs = (;),
                                    kwargs...)
    # compute predictor for point on new branch
    ds = isnothing(δp) ? options_cont.ds : δp |> abs

    rootsNFm = solfromRE.before
    rootsNFp = solfromRE.after

    𝒯 = VI.scalartype(bpnf.x0)

    # attempting now to convert the guesses from the normal form into true zeros of F
    optn = get_newton_options(options_cont)
    max_iter_deflation = get(deflated_newton_kwargs, :max_iter_deflation, min(50, 15 * get_newton_options(options_cont).max_iterations))
    verbosedeflation = get(deflated_newton_kwargs, :verbosedeflation, false)
    perturb_guess = get(deflated_newton_kwargs, :perturb_guess, identity)
    lsdefop = get(deflated_newton_kwargs, :linsolver, DeflatedProblemCustomLS())
    optnDf = setproperties(optn; max_iterations = max_iter_deflation, verbose = verbosedeflation)

    # options for newton
    cbnewton = get(kwargs, :callback_newton, cb_default)
    normn = get(kwargs, :normC, norm)

    printstyled(color = :magenta, "──▶ Looking for solutions after the bifurcation point...\n")
    defOpp = DeflationOperator(2, one(𝒯), Vector{typeof(bpnf.x0)}(), _copy(bpnf.x0); autodiff = true)

    for xsol in rootsNFp
        probp = re_make(getprob(br); u0 = perturb_guess(bpnf(xsol, ds)),
                                params = setparam(br, bpnf.p + ds))
        if usedeflation
            solbif = solve(probp, defOpp, optnDf, lsdefop; callback = cbnewton, normN = normn)
        else
            solbif = solve(probp, Newton(), optnDf; callback = cbnewton, normN = normn)
        end
        converged(solbif) && push!(defOpp, solbif.u)
    end

    printstyled(color = :magenta, "──▶ Looking for solutions before the bifurcation point...\n")
    defOpm = DeflationOperator(2, one(𝒯), Vector{typeof(bpnf.x0)}(), _copy(bpnf.x0); autodiff = true)
    for xsol in rootsNFm
        probm = re_make(getprob(br); u0 = perturb_guess(bpnf(xsol, ds)),
                                params = setparam(br, bpnf.p - ds))
        if usedeflation
            solbif = solve(probm, defOpm, optnDf, lsdefop; callback = cbnewton, normN = normn)
        else
            solbif = solve(probm, Newton(), optnDf; callback = cbnewton, normN = normn)
        end
        converged(solbif) && push!(defOpm, solbif.u)
    end
    printstyled(color=:magenta, "──▶ we find $(length(defOpp)) (resp. $(length(defOpm))) roots after (resp. before) the bifurcation point.\n")
    return (before = defOpm, after = defOpp, bpm = bpnf.p - ds, bpp = bpnf.p + ds)
end

# In this function, I keep usedeflation although it is not used to simplify the calls
function multicontinuation(br::AbstractBranchResult,
                            bpnf::NdBranchPoint, 
                            solfromRE,
                            options_cont::ContinuationPar = getcontparams(br) ;
                            δp = nothing,
                            Teigvec = _getvectortype(br),
                            deflated_newton_kwargs = (),
                            kwargs...)
    # lsdefop = DeflatedProblemCustomLS()
    defOpm, defOpp, _, _ = get_first_points_on_branch(br,
                                            bpnf,
                                            solfromRE,
                                            options_cont;
                                            δp,
                                            deflated_newton_kwargs,
                                            kwargs...)

    multicontinuation(br,
                    bpnf, defOpm, defOpp, 
                    options_cont;
                    δp,
                    Teigvec,
                    kwargs...)
end

"""
$(TYPEDSIGNATURES)

Automatic branch switching at branch points based on a computation of the normal form. More information is provided in [Branch switching](@ref). An example of use is provided in [2d generalized Bratu–Gelfand problem](@ref).

# Arguments
- `br` branch result from a call to [`continuation`](@ref)
- `bpnf` normal form
- `defOpm::DeflationOperator, defOpp::DeflationOperator` to specify converged points on non-trivial branches before/after the bifurcation points. The points are located in `defOpm.roots` and `defOpp.roots`. Note that we only continue from the second points in the roots vectors, the first one is meant to be the trivial branch.

# Return
- a `Branch` holding a vector of branches, one for each non-trivial branch found before/after the bifurcation point. Use [`getbranches`](@ref) to access the vector of branches, `br[k]` to get the k-th branch as a `Branch`, and [`from`](@ref) to get the bifurcation point.

The rest is as the regular `multicontinuation` function.
"""
function multicontinuation(br::Tbr0,
                           bpnf::NdBranchPoint,
                           defOpm::DeflationOperator,
                           defOpp::DeflationOperator,
                           options_cont::ContinuationPar = getcontparams(br) ;
                           alg = getalg(br),
                           δp = nothing,
                           Teigvec::Type{𝒯eigvec} = _getvectortype(br),
                           kwargs...) where {𝒯eigvec, Tbr0 <: AbstractBranchResult}

    ds = isnothing(δp) ? options_cont.ds : δp |> abs
    dscont = abs(options_cont.ds)
    par = bpnf.params
    x0 = convert(𝒯eigvec, bpnf.x0)
    prob = getprob(br)

    # compute the different branches
    # one cannot ::Tbr0 because alg can be passed by the user to multicontinuation
    function _continue(_sol, _dp, _ds)
        # needed to reset the tangent algorithm in case fields are used
        println("━"^50)
        continuation(prob,
            x0, par,            # first point on the branch
            _sol, bpnf.p + _dp, # second point on the branch
            empty(alg), getlens(br),
            (@set options_cont.ds = _ds); kwargs...)
    end

    # points from which to compute the branches before and after the bifurcation point
    seeds = [(_sol, -ds, -dscont) for _sol in defOpm[2:end]]
    append!(seeds, [(_sol, ds, dscont) for _sol in defOpp[2:end]])
    isempty(seeds) && return nothing #TODO: should be EmptyBranch?
    branches = [_continue(_sol, _dp, _ds) for (_sol, _dp, _ds) in seeds]
    return Branch(convert(Vector{typeof(first(branches))}, branches), bpnf)
end
