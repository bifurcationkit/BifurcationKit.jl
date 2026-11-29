function __shift_state(x::BorderedArray, dx, α)
    y = _copy(x)
    VI.add!(y.u, dx, α)
    return y
end

__shift_state(x::AbstractVector, dx, α) = x .+ α .* vcat(dx, zero(VI.scalartype(dx)))

function __shift_period(x::BorderedArray, α)
    y = _copy(x)
    y.p += α
    return y
end

function __shift_period(x::AbstractVector, α)
    y = copy(x)
    y[end] += α
    return y
end

function compute_eigenvalues(eig::FoldEig,
                            iter::ContIterable{FoldPeriodicOrbitCont},
                            state,
                            u0,
                            par,
                            nev = getcontparams(iter).nev;
                            k...)
    z = state.z
    x = getvec(z.u) # fold point
    compute_eigenvalues(eig.eigsolver, iter, state, x, par, nev; k...)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
function modify_po_plot(::Union{BK_NoPlot, BK_Plots}, 
                    probPO::Union{PDMAProblem, NSMAProblem, FoldMAProblem}, 
                    pars, 
                    lens; 
                    kwargs...)
    _plotsol = get(kwargs, :plot_solution, nothing)
    _plotsol2 = isnothing(_plotsol) ? plot_default : (x, p; k...) -> _plotsol(getvec(x, probPO.prob), (prob = probPO, p = p); k...)
    return _plotsol2
end

function modify_po_plot(::BK_Makie, 
                        probPO::Union{PDMAProblem, NSMAProblem, FoldMAProblem},
                        pars,
                        lens; 
                        kwargs...)
    _plotsol = get(kwargs, :plot_solution, nothing)
    _plotsol2 = isnothing(_plotsol) ? plot_default : (ax, x, p; k...) -> _plotsol(ax, getvec(x, probPO.prob), (prob = probPO, p = p); k...)
    return _plotsol2
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
__get_discretization(pb::AbstractWrapperPeriodicOrbitProblem) = get_discretization(pb)
__get_discretization(𝐌𝐚::AbstractMinimallyAugmentedFormulation) = __get_discretization(𝐌𝐚.prob_vf)
__get_discretization(disc::AbstractBoundaryValueDiscretization) = disc

function __update_codim1_po!(𝐌𝐚, 
                            iter, 
                            state::ContState)
    disc_po = __get_discretization(𝐌𝐚)
    # we first check that the continuation step was successful
    # if not, we do not update the problem with bad information
    if converged(state) && mod_counter(state.step, disc_po.update_section_every_step) && in_bisection(state) == false
        # state vector at bifurcation point
        x = getvec(getx(state), 𝐌𝐚)
        pars = getparams(iter, state)
        @debug "[Periodic orbit] update section"
        updatesection!(disc_po, x, pars)
    end
    return true
end

function update!(𝐌𝐚::AbstractMinimallyAugmentedFormulation, 
                 iter::ContIterable{ <: AbstractTwoParamPeriodicOrbitCont},
                 state)
    return __update_codim1_po!(𝐌𝐚, iter, state)
end

function update!(𝐌𝐚::AbstractMinimallyAugmentedFormulation{ <: PeriodicOrbitFunctionalColl},
                iter::ContIterable{ <: AbstractTwoParamPeriodicOrbitCont},
                state)
    coll = get_discretization(𝐌𝐚.prob_vf)
    # state vector at bifurcation point
    Z = getsolution(state)
    po = getvec(Z.u, 𝐌𝐚)
    params = getparams(iter, state)
    # TODO: improve the following
    # we do not update the predictor in the following call. 
    return update_po_coll!(coll, po, params, iter, state, false)
end
