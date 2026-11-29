function d2PO(f, x, dx1, dx2)
   return ForwardDiff.derivative(t2 -> ForwardDiff.derivative( t1 -> f(x .+ t1 .* dx1 .+ t2 .* dx2,), 0), 0)
end

d3PO(f, x, dx1, dx2, dx3) = ForwardDiff.derivative(t -> d2PO(f, x .+ t .* dx3, dx1, dx2), 0)

for (op, at) in (
           (:NeimarkSackerMinimallyAugmentedFormulation, AbstractMinimallyAugmentedFormulation_Hopf_NS),
           (:PeriodDoublingMinimallyAugmentedFormulation, AbstractMinimallyAugmentedFormulation_Fold_PD)
           )
    @eval begin
        """
        $(TYPEDEF)

        Structure to encode PD / NS functional based on a Minimally Augmented formulation.

        # Fields

        $(FIELDS)
        """
        mutable struct $op{Tprob <: AbstractBifurcationProblem,
                           vectype,
                           𝒯 <: Real,
                           S <: AbstractLinearSolver,
                           Sa <: AbstractLinearSolver,
                           Sbd <: AbstractBorderedLinearSolver,
                           Sbda <: AbstractBorderedLinearSolver,
                           Tnorm,
                           Tnewton} <: $at{Tprob}
            "Functional F(x, p) - vector field - with all derivatives"
            prob_vf::Tprob
            "close to null vector of Jᵗ"
            a::vectype
            "close to null vector of J"
            b::vectype
            "vector zero, to avoid allocating it many times"
            zero::vectype
            "Lyapunov coefficient"
            l1::Complex{𝒯}
            "Cusp test value"
            CP::𝒯
            "Fold-Neimark Sacker test value"
            FOLDNS::𝒯
            "Generalized period doubling test value"
            GPD::𝒯
            "Fold-NS test values"
            FLIPNS::Int
            "Resonance 1"
            R1::𝒯
            "Resonance 2"
            R2::𝒯
            "Resonance 3"
            R3::𝒯
            "Resonance 4"
            R4::𝒯
            "linear solver. Used to invert the jacobian of MA functional"
            linsolver::S
            "linear solver for the jacobian adjoint"
            linsolverAdjoint::Sa
            "bordered linear solver"
            linbdsolver::Sbd
            "linear bordered solver for the jacobian adjoint"
            linbdsolverAdjoint::Sbda
            "wether to use the hessian of prob_vf"
            usehessian::Bool
            "norm to normalize vector in update or test"
            norm::Tnorm
            "Update the problem every such step"
            update_minaug_every_step::Int
            "Compute the PO normal forms with Poincaré Return Map?"
            prm::Bool # TODO: Val{prm_type}
            "Newton options for normal form based on Poincaré Return Map"
            newton_options::Tnewton
        end

        @inline getdelta(pb::$op) = getdelta(pb.prob_vf)
        @inline Base.eltype(pb::$op{Tprob, vectype, 𝒯}) where {Tprob, vectype, 𝒯} = 𝒯
        @inline has_hessian(pb::$op) = has_hessian(pb.prob_vf)
        @inline is_symmetric(pb::$op) = is_symmetric(pb.prob_vf)
        @inline has_adjoint(pb::$op) = has_adjoint(pb.prob_vf)
        @inline has_adjoint_MF(pb::$op) = has_adjoint_MF(pb.prob_vf)
        @inline isinplace(pb::$op) = isinplace(pb.prob_vf)
        @inline getlens(pb::$op) = getlens(pb.prob_vf)
        jacobian_adjoint(pb::$op, args...) = jacobian_adjoint(pb.prob_vf, args...)

        # constructors
        function $op(prob, a, b, 
                        linsolve::AbstractLinearSolver, 
                        linbdsolver = MatrixBLS(); 
                        linsolve_adjoint = linsolve,
                        usehessian = true, 
                        linbdsolve_adjoint = linbdsolver,
                        _norm = norm,
                        update_minaug_every_step = 1,
                        newton_options = nothing,
                        prm = false)
            # determine scalar type associated to vectors a and b
            α = norm(a) # this is valid, see https://jutho.github.io/KrylovKit.jl/stable/#Package-features-and-alternatives-1
            𝒯 = eltype(α)
            return $op(prob, a, b, 0*a,
                        complex(zero(𝒯)), # l1
                        real(one(𝒯)),     # cp
                        real(one(𝒯)),     # fold-ns
                        real(one(𝒯)),     # gpd
                        1,                 # flip-ns
                        real(one(𝒯)),     # R1
                        real(one(𝒯)),     # R2
                        real(one(𝒯)),     # R3
                        real(one(𝒯)),     # R4
                        linsolve, linsolve_adjoint, linbdsolver, linbdsolve_adjoint, usehessian, _norm, update_minaug_every_step, prm, newton_options)
        end

        # empty constructor, mainly used for dispatch
        function $op(prob ;linsolve = DefaultLS(), 
                    linbdsolver = MatrixBLS(), 
                    usehessian = true, 
                    _norm = norm,
                    update_minaug_every_step = 1,
                    newton_options = nothing,
                    prm = false)
            a = b = 0.
            α = norm(a) 
            𝒯 = eltype(α)
            return $op(prob, a, b, 0*a,
                        complex(zero(𝒯)), # l1
                        real(one(𝒯)),     # cp
                        real(one(𝒯)),     # fold-ns
                        real(one(𝒯)),     # gpd
                        1,                # flip-ns
                        real(one(𝒯)),     # R1
                        real(one(𝒯)),     # R2
                        real(one(𝒯)),     # R3
                        real(one(𝒯)),     # R4
                        linsolve, linsolve, linbdsolver, linbdsolver, usehessian, _norm, update_minaug_every_step, prm, newton_options)
        end
    end
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
for fn in (:get_periodic_orbit, :getperiod)
    @eval begin
        $fn(ns::NSMAProblem,u, p) = $fn(get_wrap_po(ns), u, p)
        $fn(pd::PDMAProblem,u, p) = $fn(get_wrap_po(pd), u, p)
        $fn(lpc::FoldMAProblem{ <: FoldMinimallyAugmentedFormulation{Tprob}}, u, p) where {Tprob <: AbstractPeriodicOrbitProblem} = $fn(get_wrap_po(lpc), u, p)
    end
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
get_wrap_po(𝐏𝐛::FoldMAProblem) = get_wrap_po(𝐏𝐛.prob)
get_wrap_po(𝐌𝐚::FoldMinimallyAugmentedFormulation) = get_wrap_po(𝐌𝐚.prob_vf)
get_wrap_po(𝐌𝐚::PeriodDoublingMinimallyAugmentedFormulation) = get_wrap_po(𝐌𝐚.prob_vf)
get_wrap_po(𝐌𝐚::NeimarkSackerMinimallyAugmentedFormulation) = get_wrap_po(𝐌𝐚.prob_vf)
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
function __get_curve_type_for_show(br::ContResult{ <: AbstractTwoParamPeriodicOrbitCont })
    name = string(typeof(getkind(br)).name.name)
    if get_wrap_po(getprob(br)) isa PeriodicOrbitFunctionalColl
        return name * " [Collocation]"
    elseif get_wrap_po(getprob(br)) isa PeriodicOrbitFunctionalSh
        return name * " [Collocation]"
    elseif get_wrap_po(getprob(br)) isa PeriodicOrbitFunctionalTrap
        return name * " [Trapeze]"
    end
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
__wrap_po(prob::Collocation, args...) = PeriodicOrbitFunctionalColl(prob, args...)
__wrap_po(prob::Shooting, args...) = PeriodicOrbitFunctionalSh(prob, args...)
__wrap_po(prob::Trapeze, args...) = PeriodicOrbitFunctionalTrap(prob, args...)
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
jacobian_period_doubling(::PeriodicOrbitFunctionalTrap, x, par) = error("Period-doubling jacobian not implemented for the Trapeze discretization. Use Shooting or Collocation.")
jacobian_neimark_sacker(::PeriodicOrbitFunctionalTrap, x, par, ω) = error("Neimark-Sacker jacobian not implemented for the Trapeze discretization. Use Shooting or Collocation.")
jacobian_adjoint_period_doubling(::PeriodicOrbitFunctionalTrap, x, par) = error("Adjoint period-doubling jacobian not implemented for the Trapeze discretization. Use Shooting or Collocation.")
jacobian_adjoint_neimark_sacker(::PeriodicOrbitFunctionalTrap, x, par, ω) = error("Adjoint Neimark-Sacker jacobian not implemented for the Trapeze discretization. Use Shooting or Collocation.")
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
is_supercritical(br::AbstractResult{<: NSPeriodicOrbitCont}, ind::Int) = real(br.CH[ind]) < 0
is_supercritical(br::AbstractResult{<: PDPeriodicOrbitCont}, ind::Int) = real(br.GPD[ind]) < 0
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
function test_discrete_event_from_fold(::ContIterable{ <: AbstractTwoParamPeriodicOrbitCont}, state) #TODO: really necessary?
    return 1 # this disable ZH detection and labelling from Fold-PO continuation
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
function _correct_event_labels(contres::ContResult{<: Union{FoldPeriodicOrbitCont, PDPeriodicOrbitCont, NSPeriodicOrbitCont}})
    conversion = if get_formulation(getprob(contres)) isa FoldMinimallyAugmentedFormulation
        Dict(:bp => :R1, :ns => :foldNS, :fold => :cusp, :nd => :nd, :pd => :foldpd, :bt => :R1, :btcusp => :R1)
    elseif get_formulation(getprob(contres)) isa PeriodDoublingMinimallyAugmentedFormulation
        Dict(:bp => :foldpd, :ns => :pdNS, :pd => :R2)
    elseif get_formulation(getprob(contres)) isa NeimarkSackerMinimallyAugmentedFormulation
        Dict(:bp => :foldNS, :ns => :nsns, :pd => :pdNS, :R1ch => :R1, :fold => :R1)
    end
    for (ind, bp) in pairs(contres.specialpoint)
        if bp.type in keys(conversion)
            @reset contres.specialpoint[ind].type = conversion[bp.type]
        end
    end
    return contres
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# the following resolves method ambiguity
for at in (:AbstractWrapperPeriodicOrbitProblem, :AbstractWrapperPODifferentialProblem)
    @eval begin
        function __user_record_solution_periodic_orbit(pbwrap::$at, ::NoUserPassedFunction, iter::ContIterable{ <: AbstractTwoParamPeriodicOrbitCont}, state)
            po = getvec(getx(state), get_formulation(getprob(iter)))
            period = getperiod(get_discretization(pbwrap), po, nothing)
            return (; period)
        end
    end
end

function __user_record_solution_periodic_orbit(pbwrap::AbstractWrapperPOFiniteDifferencesProblem, ::UserPassedFunction, iter::ContIterable{ <: AbstractTwoParamPeriodicOrbitCont}, state)
    𝐌𝐚 = get_formulation(getprob(iter))
    u = getx(state)
    p = getp(state)
    po = getvec(u, 𝐌𝐚)
    return pbwrap.recordFromSolution(po, (prob = get_discretization(pbwrap), p = p); iter, state)
end

function __user_record_solution_periodic_orbit(pbwrap, ::UserPassedFunction, iter::ContIterable{ <: AbstractTwoParamPeriodicOrbitCont}, state)
    𝐌𝐚 = get_formulation(getprob(iter))
    u = getx(state)
    newpar = getparams(iter, state)
    po = getvec(u, 𝐌𝐚) # periodic orbit
    return pbwrap.recordFromSolution(po, (prob = get_discretization(pbwrap), p = newpar); iter, state)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDSIGNATURES)

Automatic branch switching at a codim 2 bifurcation point (Bautin, Zero-Hopf or Hopf-Hopf) detected on a curve of Fold / Hopf points, to a curve of Fold / Neimark-Sacker bifurcation points of periodic orbits.

# Arguments
- `br` branch of Fold or Hopf points computed with [`continuation`](@ref)
- `ind_bif` index of the codim 2 bifurcation point in `br`
- `options_cont` continuation parameters for the bifurcated curve of periodic orbits
- `disc` discretization used to compute periodic orbits, see [Periodic orbits based on orthogonal collocation](@ref) or [Periodic orbits based on the shooting method](@ref)

# Optional arguments
- `detect_codim2_bifurcation::Int = 0` whether to detect codim 2 bifurcation points on the bifurcated curve, see [`continuation`](@ref)
- `normal_form_kwargs = ()` `NamedTuple` of keyword arguments passed to [`get_normal_form`](@ref). For example, use `normal_form_kwargs = (detailed = Val(false),)` to skip the computation of the normal form coefficients.
- `kwargs` optional arguments passed to [`continuation`](@ref), e.g. `δp` and `ampfactor` used to build the initial guess on the bifurcated curve
"""
function continuation(br::AbstractResult{Tkind, Tprob},
                      ind_bif::Int,
                      options_cont::ContinuationPar,
                      disc::AbstractBoundaryValueDiscretization;
                      detect_codim2_bifurcation::Int = 0,
                      normal_form_kwargs = (),
                      kwargs...) where {Tkind, Tprob <: Union{FoldMAProblem, HopfMAProblem}}
    verbose = get(kwargs, :verbosity, 0) > 1 ? true : false
    verbose && (println("──▶ Considering bifurcation point:"); _show(stdout, br.specialpoint[ind_bif], ind_bif))
    nf = get_normal_form(getprob(br), br, ind_bif; 
                nev = options_cont.nev,
                normal_form_kwargs...)
    cont_params = modify_contparams_for_codim2(detect_codim2_bifurcation, options_cont; kwargs...)
    @reset cont_params.newton_options.eigsolver = getsolver(geteigensolver(cont_params))
    return _continuation(nf, br, cont_params, disc; kwargs...)
end

function _continuation(gh::Bautin, 
                        br::AbstractResult{Tkind, Tprob},
                        _contParams::ContinuationPar,
                        discPO::AbstractBoundaryValueDiscretization;
                        alg = getalg(br),
                        δp = nothing, ampfactor::Real = 1,
                        Teigvec = _getvectortype(br),
                        normC = norm,
                        bdlinsolver::AbstractBorderedLinearSolver = get_formulation(getprob(br)).linbdsolver,
                        record_from_solution = nothing,
                        plot_solution = nothing,
                        kwargs...) where {Tkind, Tprob <: HopfMAProblem}
    verbose = get(kwargs, :verbosity, 0) > 1 ? true : false
    # compute predictor for point on new branch
    ds = isnothing(δp) ? _contParams.ds : δp |> abs
    𝒯 = typeof(ds)
    pred  = predictor(gh, Val(:FoldPeriodicOrbitCont), ds; verbose, ampfactor = 𝒯(ampfactor))
    pred0 = predictor(gh, Val(:FoldPeriodicOrbitCont),  0; verbose, ampfactor = 𝒯(ampfactor))

    M = get_mesh_size(discPO)
    ϕ = 0
    orbitguess_a = [pred.orbit(t - ϕ) for t in LinRange(0, 2pi, M + 1)[begin:M]]

    # extract the vector field and use it possibly to affect the PO functional
    lens1, lens2 = gh.lens
    newparams = set(gh.params, lens1, pred.params[1])
    newparams = set(newparams, lens2, pred.params[2])

    prob_ma = get_formulation(getprob(br))
    prob_vf = re_make(prob_ma.prob_vf, params = newparams)

    # build the variable to hold the functional for computing PO based on finite differences
    discPO, orbitguess = re_make(discPO, prob_vf, gh, gh.ζ, orbitguess_a, abs(2pi/pred.ω); orbit = pred.orbit)

    verbose && printstyled(color = :green, "━"^61*
            "\n┌─ Start branching from Bautin bif. point to folds of periodic orbits.",
            "\n├─── Bautin params = ", pred0.params,
            "\n├─── new params  p = ", pred.params, ", p - p0 = ", pred.params - pred0.params,
            "\n├─── period      T = ", 2pi / pred.ω, " (from T = $(2pi / pred0.ω))",
            "\n├─ Method = \n", discPO, "\n")

    if get_newton_options(_contParams).linsolver isa GMRESIterativeSolvers
        _contParams = @set _contParams.newton_options.linsolver.N = length(orbitguess)
    end

    # change the user provided functions by passing discPO in its parameters
    record_po = RecordForPeriodicOrbits(record_from_solution, nothing)
    _plotsol = modify_po_plot(discPO, getparams(discPO), getlens(discPO); plot_solution)

    jac = _generate_jacobian(discPO, discPO.jacobian, orbitguess, getparams(discPO); δ = getdelta(prob_vf))
    pbwrap = __wrap_po(discPO, jac, orbitguess, _plotsol, record_po)

    contParams = _contParams

    # create fold point guess
    foldpointguess = BorderedArray(orbitguess, _get(newparams, lens1))
    
    # TODO this does not work for matrix free or Shooting?
    # get the approximate null vectors
    L = jacobian(pbwrap, orbitguess, getparams(pbwrap))
    L★ = transpose(L)
    nj = length(orbitguess)
    a = randn(nj); b = randn(nj)
    rhs = VI.zerovector(a); #rhs[end] = 1
    newb, = bdlinsolver(L,  a, b, zero(𝒯), rhs, one(𝒯)) 
    newa, = bdlinsolver(L★, b, a, zero(𝒯), rhs, one(𝒯))

    ζad = newa; VI.scale!(ζad, 1 / normC(ζad))
    ζ   = newb; VI.scale!(ζ,   1 / normC(ζ))
    VI.scale!(ζad, 1 / VI.inner(ζ, ζad))

    branch = continuation_fold(pbwrap, alg,
        foldpointguess, getparams(pbwrap),
        lens1, lens2,
        ζ, ζad,
        contParams;
        kind = FoldPeriodicOrbitCont(),
        kwargs...,
        bdlinsolver,
    )
    return Branch(branch, gh)
end

function _continuation(hh::HopfHopf, br::AbstractResult{Tkind, Tprob},
            _contParams::ContinuationPar,
            discPO::AbstractBoundaryValueDiscretization;
            whichns::Int = 1,
            alg = getalg(br),
            δp = nothing, ampfactor::Real = 1,
            Teigvec = _getvectortype(br),
                        eigsolver = FloquetQaD(getsolver(geteigensolver(_contParams))),
            bdlinsolver::AbstractBorderedLinearSolver = get_formulation(getprob(br)).linbdsolver,
            record_from_solution = nothing,
            plot_solution = nothing,
            kwargs...) where {Tkind, Tprob <: Union{HopfMAProblem}}
    ~(whichns in (1, 2)) && error("This parameter must belong to {1,2}.")
    verbose = get(kwargs, :verbosity, 0) > 1 ? true : false
    
    # compute predictor for point on new branch
    ds = isnothing(δp) ? _contParams.ds : δp |> abs
    𝒯 = typeof(ds)
    pred = predictor(hh, Val(:NS), ds; verbose, ampfactor = 𝒯(ampfactor))
    pred0 = predictor(hh, Val(:NS), 0; verbose, ampfactor = 𝒯(ampfactor))

    _orbit  = whichns == 1 ? pred.ns1 : pred.ns2
    period  = whichns == 1 ? pred.T1  : pred.T2
    period0 = whichns == 1 ? pred0.T1 : pred0.T2

    M = get_mesh_size(discPO)
    ϕ = 0
    orbitguess_a = [_orbit(t - ϕ) for t in LinRange(0, 2pi, M + 1)[begin:M]]

    # extract the vector field and use it possibly to affect the PO functional
    lens1, lens2 = hh.lens
    _params = whichns == 1 ? pred.params1 : pred.params2
    newparams = _set(hh.params, (lens1, lens2), (_params[1], _params[2]))

    prob_ma = get_formulation(getprob(br))
    prob_vf = re_make(prob_ma.prob_vf, params = newparams)

    ~(lens1 == getlens(prob_vf)) && error("Please open an issue on the website of BifurcationKit")

    # build the variable to hold the functional for computing PO based on finite differences
    discPO, orbitguess = re_make(discPO, prob_vf, hh, hh.ζ.q1, orbitguess_a, period; orbit = _orbit)

    verbose && printstyled(color = :green, "━"^61*
        "\n┌─ Start branching from Hopf-Hopf bif. point to curve of Neimark-Sacker bifurcations of periodic orbits.",
        "\n├─── Hopf-Hopf params = ", pred0.params1,
        "\n├─── new params     p = ", _params, ", p - p0 = ", _params - pred0.params1,
        "\n├─── period         T = ", period, " (from T = $(period0))",
        "\n└─ Method = \n", discPO, "\n")

    if get_newton_options(_contParams).linsolver isa GMRESIterativeSolvers
        _contParams = @set _contParams.newton_options.linsolver.N = length(orbitguess)
    end

    contParams = compute_eigenelements(_contParams) ? (@set _contParams.newton_options.eigsolver = eigsolver) : _contParams

    # this is to remove this part from the arguments passed to continuation
    _kwargs = (;plot_solution = plot_solution)
    record_po = RecordForPeriodicOrbits(record_from_solution, nothing)
    _plotsol = modify_po_plot(discPO, getparams(discPO), getlens(discPO); _kwargs...)

    jac = _generate_jacobian(discPO, discPO.jacobian, orbitguess, getparams(discPO); δ = getdelta(prob_vf))
    pbwrap = __wrap_po(discPO, jac, orbitguess, _plotsol, record_po)

    # create fold point guess
    ωₙₛ = whichns == 1 ? pred.k1 : pred.k2
    nspointguess = BorderedArray(_copy(orbitguess), [_get(newparams, lens1), ωₙₛ])
    
    # get the approximate null vectors
    if pbwrap isa PeriodicOrbitFunctionalColl
        @debug "Collocation, get borders"
        jac = jacobian(pbwrap, orbitguess, getparams(pbwrap))
        J = Complex.(copy(jac))
        nj = size(J, 1)
        J[end, :] .= rand(nj) #must be close to eigensapce
        J[:, end] .= rand(nj)
        J[end, end] = 0
        # enforce NS boundary condition
        N, m, Ntst = size(discPO)
        J[end-N:end-1, end-N:end-1] .= LA.UniformScaling(cis(ωₙₛ))(N)

        rhs = zeros(nj); rhs[end] = 1
        q = J  \ rhs; q = q[begin:end-1]; q ./= norm(q) #≈ ker(J)
        p = J' \ rhs; p = p[begin:end-1]; p ./= norm(p)

        @reset contParams.newton_options.eigsolver = FloquetColl()
    else
        @debug "Shooting, get borders"
        J = jacobian_neimark_sacker(pbwrap, orbitguess, getparams(pbwrap), ωₙₛ)
        nj = length(orbitguess)-1
        q, = bdlinsolver(J, Complex.(rand(nj)), Complex.(rand(nj)), 0, Complex.(zeros(nj)), 1)
        q ./= norm(q)
        p = conj(q)
    end

    ~(sum(isnan, q) == 0) && error("Please report this error to the website.")

    # perform continuation
    # the finalizer is handled in NS continuation
    branch = continuation_ns(pbwrap, alg,
            nspointguess, getparams(pbwrap),
            lens1, lens2,
            p, q,
            # q, p,
            contParams;
            kind = NSPeriodicOrbitCont(),
            kwargs...,
            plot_solution = _plotsol,
            bdlinsolver,
    )
    return Branch(branch, hh)
end

function _continuation(zh::ZeroHopf, br::AbstractResult{Tkind, Tprob},
                        _contParams::ContinuationPar,
                        discPO::AbstractBoundaryValueDiscretization;
                        whichns::Int = 1,
                        alg = getalg(br),
                        δp = nothing, ampfactor::Real = 1,
                        Teigvec = _getvectortype(br),
            eigsolver = FloquetQaD(getsolver(geteigensolver(_contParams))),
                        bdlinsolver::AbstractBorderedLinearSolver = get_formulation(getprob(br)).linbdsolver,
                        record_from_solution = nothing,
                        plot_solution = nothing,
                        kwargs...) where {Tkind, Tprob <: Union{HopfMAProblem, FoldMAProblem}}
    ~(whichns in (1,2)) && error("This parameter must belong to {1,2}.")
    verbose = get(kwargs, :verbosity, 0) > 1 ? true : false

    # compute predictor for point on new branch
    ds = isnothing(δp) ? _contParams.ds : δp |> abs
    𝒯 = typeof(ds)
    pred  = predictor(zh, Val(:NS), ds; verbose, ampfactor = 𝒯(ampfactor))
    pred0 = predictor(zh, Val(:NS), 0;  verbose, ampfactor = 𝒯(ampfactor))

    _orbit = pred.orbit
    _params = pred.params
    period = pred.T
    period0 = pred0.T

    M = get_mesh_size(discPO)
    ϕ = 0
    orbitguess_a = [_orbit(t - ϕ) for t in LinRange(0, 2pi, M + 1)[begin:M]]

    # extract the vector field and use it possibly to affect the PO functional
    lens1, lens2 = zh.lens
    newparams = _set(zh.params, (lens1, lens2), _params)

    prob_ma = get_formulation(getprob(br))
    prob_vf = re_make(prob_ma.prob_vf, params = newparams)

    ~(lens1 == getlens(prob_vf)) && error("Please open an issue on the website of BifurcationKit")

    # build the variable to hold the functional for computing PO based on finite differences
    vp = zh.ζ[2]
    discPO, orbitguess = re_make(discPO, prob_vf, zh, vp, orbitguess_a, period; orbit = _orbit)

    verbose && printstyled(color = :green, "━"^61*
    "\n┌─ Start branching from Zero-Hopf bifurcation point to curve of Neimark-Sacker bifurcations of periodic orbits.",
    "\n├─── Zero-Hopf params = ", pred0.params,
    "\n├─── new params     p = ", _params, ", p - p0 = ", _params - pred0.params,
    "\n├─── period         T = ", period, " (from T = $(period0))",
    "\n└─ Method = \n", discPO, "\n")

    if get_newton_options(_contParams).linsolver isa GMRESIterativeSolvers
        _contParams = @set _contParams.newton_options.linsolver.N = length(orbitguess)
    end

    contParams = compute_eigenelements(_contParams) ? (@set _contParams.newton_options.eigsolver = eigsolver) : _contParams

    # change the user provided functions by passing discPO in its parameters
    record_po = RecordForPeriodicOrbits(record_from_solution, nothing)
    _plotsol = modify_po_plot(discPO, getparams(discPO), getlens(discPO); plot_solution)

    jac = _generate_jacobian(discPO, discPO.jacobian, orbitguess, getparams(discPO); δ = getdelta(prob_vf))
    pbwrap = __wrap_po(discPO, jac, orbitguess, _plotsol, record_po)

    # create fold point guess
    ωₙₛ = pred.k
    nspointguess = BorderedArray(_copy(orbitguess), [_get(newparams, lens1), 0.21])

    # get the approximate null vectors
    if pbwrap isa PeriodicOrbitFunctionalColl
        @debug "Collocation, get borders"
        jac = jacobian(pbwrap, orbitguess, getparams(pbwrap))
        J = Complex.(copy(jac))
        nj = size(J, 1)
        J[end, :] .= rand(nj) #must be close to eigensapce
        J[:, end] .= rand(nj)
        J[end, end] = 0
        # enforce NS boundary condition
        N, m, Ntst = size(discPO)
        J[end-N:end-1, end-N:end-1] .= LA.UniformScaling(cis(ωₙₛ))(N)

        rhs = zeros(nj); rhs[end] = 1
        q = J  \ rhs; q = q[begin:end-1]; q ./= norm(q) #≈ ker(J)
        p = J' \ rhs; p = p[begin:end-1]; p ./= norm(p)

        @reset contParams.newton_options.eigsolver = FloquetColl()
    else
        @debug "Shooting, get borders"
        J = jacobian_neimark_sacker(pbwrap, orbitguess, getparams(pbwrap), ωₙₛ)
        nj = length(orbitguess)-1
        q, = bdlinsolver(J, Complex.(rand(nj)), Complex.(rand(nj)), 0, Complex.(zeros(nj)), 1)
        q ./= norm(q)
        p = conj(q)
    end

    ~(sum(isnan, q) == 0) && error("Please report this error to the website.")

    # perform continuation
    branch = continuation_ns(pbwrap, alg,
        nspointguess, getparams(pbwrap),
        lens1, lens2,
        p, q,
        # q, p,
        contParams;
        kind = NSPeriodicOrbitCont(),
        kwargs...,
        plot_solution = _plotsol,
        bdlinsolver,
        # finalise_solution = _finsol
    )
    return Branch(branch, zh)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# shared implementation for the continuation of PD curves of periodic orbits
function _continuation_pd_po(br, ind_bif::Int64, lens2::AllOpticTypes,
        options_cont::ContinuationPar;
        alg = getalg(br),
        start_with_eigen = Val(false),
        bdlinsolver = MatrixBLS(),
        prm::Bool = getprob(br) isa PeriodicOrbitFunctionalSh,
        kwargs...)
    bifpt = br.specialpoint[ind_bif]
    if !(bifpt.type == :pd)
        error("The provided index does not refer to a PD point")
    end

    par = setparam(br, bifpt.param)
    pointguess = pd_point(br, ind_bif)

    powrap = deepcopy(getprob(br))
    restore_problem!(powrap, bifpt.x, par)
    x0 = saved_solution(pointguess.u)

    (; ζ, ζad) = _init_pd_vectors_minaug(powrap, x0, par, bdlinsolver, bdlinsolver, nothing, nothing, norm)

    return continuation_pd(powrap, alg,
        pointguess, par,
        getlens(br), lens2,
        ζ, ζad,
        options_cont;
        kwargs...,
        prm,
        bdlinsolver,
        kind = PDPeriodicOrbitCont())
end

# shared implementation for the continuation of NS curves of periodic orbits
function _continuation_ns_po(br, ind_bif::Int64, lens2::AllOpticTypes,
        options_cont::ContinuationPar;
        alg = getalg(br),
        start_with_eigen = Val(false),
        bdlinsolver = MatrixBLS(),
        prm::Bool = getprob(br) isa PeriodicOrbitFunctionalSh,
        kwargs...)
    bifpt = br.specialpoint[ind_bif]
    if !(bifpt.type == :ns)
        error("The provided index does not refer to a NS point")
    end

    par = setparam(br, bifpt.param)
    pointguess = ns_point(br, ind_bif)

    powrap = deepcopy(getprob(br))
    restore_problem!(powrap, bifpt.x, par)
    x0 = saved_solution(pointguess.u)

    λ = br.eig[bifpt.idx].eigenvals[bifpt.ind_ev]
    (; ζ, ζad) = _init_ns_vectors_minaug(powrap, x0, par, imag(λ), bdlinsolver, bdlinsolver, nothing, nothing, norm)

    return continuation_ns(powrap, alg,
        pointguess, par,
        getlens(br), lens2,
        ζ, ζad,
        options_cont;
        kwargs...,
        prm,
        bdlinsolver,
        kind = NSPeriodicOrbitCont())
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
function continuation(br::AbstractResult{Tkind, Tprob},
                      ind_bif::Int,
                      options_cont::ContinuationPar = getcontparams(br);
                      normal_form_kwargs = (),
                      kwargs...) where {Tkind <: AbstractTwoParamPeriodicOrbitCont, Tprob <: Union{FoldMAProblem, NSMAProblem, PDMAProblem}}
    verbose = get(kwargs, :verbosity, 0) > 1 ? true : false
    verbose && (println("──▶ Considering bifurcation point:"); _show(stdout, br.specialpoint[ind_bif], ind_bif))
    nf = get_normal_form(getprob(br), br, ind_bif; 
                nev = options_cont.nev,
                normal_form_kwargs...)
    return _continuation(nf, br, options_cont; kwargs...)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
function _continuation(r1::R1PO, br::AbstractResult{Tkind, Tprob},
            options_cont::ContinuationPar = getcontparams(br);
            alg = getalg(br),
            δp = nothing,
            ampfactor::Real = 1,
            bdlinsolver = MatrixBLS(),
            detect_codim2_bifurcation = 0,
            kwargs...) where {Tkind <: FoldPeriodicOrbitCont, Tprob}
    par = r1.params
    po = r1.po
    pbwrap = deepcopy(get_wrap_po(getprob(br)))
    restore_problem!(pbwrap, po, par)
    x0 = saved_solution(po)
    _ds = isnothing(δp) ? options_cont.ds : δp #|> abs

    verbose = get(kwargs, :verbosity, 0) > 1
    pred  = predictor(r1, Val(:NeimarkSacker), _ds; verbose, ampfactor)
    pred0 = predictor(r1, Val(:NeimarkSacker),   0; verbose, ampfactor)

    lens1, lens2 = r1.lens
    par = set(par, lens1, pred0.p1 + pred.δp[1])
    par = set(par, lens2, pred0.p2 + pred.δp[2])
    (; ζ, ζad) = _init_ns_vectors_minaug(pbwrap, x0, par, pred.ω, bdlinsolver, bdlinsolver, nothing, nothing, norm)

    verbose && printstyled(color = :green, "━"^61*
        "\n┌─ Start branching from R1 bif. point to curve of Neimark-Sacker bifurcations of periodic orbits.",
        "\n├─── R1 params  = ", pred0.params,
        "\n├─── δp = ", pred.δp,
        "\n├─── frequency  = ", pred.ω,
        "\n├─ Method = ", typeof(pbwrap).name, "\n")

    pointguess = BorderedArray(_copy(x0), [pred.p1, pred.ω])
    _contParams = modify_contparams_for_codim2(detect_codim2_bifurcation, options_cont; kwargs...)

    return continuation_ns(pbwrap, alg,
        pointguess, par,
        lens1, lens2,
        ζ, ζad,
        _contParams;
        kwargs...,
        bdlinsolver,
        kind = NSPeriodicOrbitCont())
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
function _continuation(r2::R2PO, br::AbstractResult{Tkind, Tprob},
            options_cont::ContinuationPar = getcontparams(br);
            alg = getalg(br),
            δp = nothing,
            ampfactor::Real = 1,
            bdlinsolver = MatrixBLS(),
            detect_codim2_bifurcation = 0,
            whichNS = 1,
            kwargs...) where {Tkind <: PDPeriodicOrbitCont, Tprob}
    par = r2.params
    po = r2.po
    pbwrap = deepcopy(get_wrap_po(getprob(br)))
    restore_problem!(pbwrap, po, par)
    x0 = saved_solution(po)
    _ds = isnothing(δp) ? options_cont.ds : δp #|> abs

    verbose = get(kwargs, :verbosity, 0) > 1
    pred = predictor(r2, Val(:NeimarkSacker), _ds; verbose, ampfactor, whichNS)

    lens1, lens2 = r2.lens
    par = set(par, lens1, pred.p1)
    par = set(par, lens2, pred.p2)
    (; ζ, ζad) = _init_ns_vectors_minaug(pbwrap, x0, par, pred.ω, bdlinsolver, bdlinsolver, nothing, nothing, norm)

    verbose && printstyled(color = :green, "━"^61*
        "\n┌─ Start branching from R2 bif. point to curve of Neimark-Sacker bifurcations of periodic orbits.",
        "\n├─── R2 params  = ", r2.params,
        "\n├─── new params = ", pred.params,
        "\n├─── δp         = ", pred.δp,
        "\n├─── frequency  = ", pred.ω,
        "\n├─ Method = ", typeof(pbwrap).name, "\n")

    pointguess = BorderedArray(_copy(x0), [pred.p1, pred.ω])
    _contParams = modify_contparams_for_codim2(detect_codim2_bifurcation, options_cont; kwargs...)

    return continuation_ns(pbwrap, alg,
        pointguess, par,
        lens1, lens2,
        ζ, ζad,
        _contParams;
        kwargs...,
        bdlinsolver,
        kind = NSPeriodicOrbitCont())
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
function _continuation(pdns::PDNSPO, br::AbstractResult{Tkind, Tprob},
            options_cont::ContinuationPar = getcontparams(br);
            alg = getalg(br),
            δp = nothing,
            ampfactor::Real = 1,
            bdlinsolver = MatrixBLS(),
            detect_codim2_bifurcation = 0,
            whichNS = 1,
            kwargs...) where {Tkind <: PDPeriodicOrbitCont, Tprob}
    par = pdns.params
    po = pdns.po
    pbwrap = deepcopy(get_wrap_po(getprob(br)))
    restore_problem!(pbwrap, po, par)
    x0 = saved_solution(po)
    _ds = isnothing(δp) ? options_cont.ds : δp #|> abs

    verbose = get(kwargs, :verbosity, 0) > 1
    lens1, lens2 = pdns.lens
    pred = (;ω = pdns.nf.θ, params = par)
    (; ζ, ζad) = _init_ns_vectors_minaug(pbwrap, x0, par, pred.ω, bdlinsolver, bdlinsolver, nothing, nothing, norm)

    verbose && printstyled(color = :green, "━"^61*
        "\n┌─ Start branching from PD-NS bif. point to curve of Neimark-Sacker bifurcations of periodic orbits.",
        "\n├─── PD-NS params = ", pdns.params,
        "\n├─── frequency    = ", pred.ω,
        "\n├─ Method = ", typeof(pbwrap).name, "\n")

    pointguess = BorderedArray(_copy(x0), [_get(par, lens1), pred.ω])
    _contParams = modify_contparams_for_codim2(detect_codim2_bifurcation, options_cont; kwargs...)

    return continuation_ns(pbwrap, alg,
        pointguess, par,
        lens1, lens2,
        ζ, ζad,
        _contParams;
        kwargs...,
        bdlinsolver,
        kind = NSPeriodicOrbitCont())
end

function _continuation(pdns::PDNSPO, br::AbstractResult{Tkind, Tprob},
            options_cont::ContinuationPar = getcontparams(br);
            alg = getalg(br),
            δp = nothing,
            ampfactor::Real = 1,
            bdlinsolver = MatrixBLS(),
            detect_codim2_bifurcation = 0,
            whichNS = 1,
            kwargs...) where {Tkind <: NSPeriodicOrbitCont, Tprob}
    par = pdns.params
    po = pdns.po
    pbwrap = deepcopy(get_wrap_po(getprob(br)))
    restore_problem!(pbwrap, po, par)
    x0 = saved_solution(po)
    _ds = isnothing(δp) ? options_cont.ds : δp #|> abs

    verbose = get(kwargs, :verbosity, 0) > 1
    lens1, lens2 = pdns.lens
    pred = (;ω = pdns.nf.θ, params = par)
    (; ζ, ζad) = _init_pd_vectors_minaug(pbwrap, x0, par, bdlinsolver, bdlinsolver, nothing, nothing, norm)

    verbose && printstyled(color = :green, "━"^61*
        "\n┌─ Start branching from PD-NS bif. point to curve of Neimark-Sacker bifurcations of periodic orbits.",
        "\n├─── PD-NS params = ", pdns.params,
        "\n├─── frequency    = ", pred.ω,
        "\n└─ Method = ", typeof(pbwrap).name, "\n")

    pointguess = BorderedArray(_copy(x0), _get(par, lens1))
    _contParams = modify_contparams_for_codim2(detect_codim2_bifurcation, options_cont; kwargs...)

    return continuation_pd(pbwrap, alg,
        pointguess, par,
        lens1, lens2,
        ζ, ζad,
        _contParams;
        kwargs...,
        bdlinsolver,
        kind = PDPeriodicOrbitCont())
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
for (nft, nfk) in [
        (:FoldPDPO, :PDPeriodicOrbitCont)
        (:FoldNSPO, :NSPeriodicOrbitCont)
    ]
    @eval begin
        function _continuation(bppo::$nft, br::AbstractResult{Tkind, Tprob},
                    options_cont::ContinuationPar = getcontparams(br);
                    alg = getalg(br),
                    δp = nothing,
                    ampfactor::Real = 1,
                    bdlinsolver = MatrixBLS(),
                    detect_codim2_bifurcation = 0,
                    kwargs...) where {Tkind <: $nfk, Tprob}
            par = bppo.params
            po = bppo.po
            pbwrap = deepcopy(get_wrap_po(getprob(br)))
            restore_problem!(pbwrap, po, par)
            x0 = saved_solution(po)

            verbose = get(kwargs, :verbosity, 0) > 1
            lens1, lens2 = bppo.lens
            (; ζ, ζad) = _init_fold_vectors_minaug(pbwrap, x0, par, bdlinsolver, bdlinsolver, nothing, nothing, norm)
            verbose && printstyled(color = :green, "━"^61*
                "\n┌─ Start branching from $(bppo) bif. point to curve of period-doubling bifurcations of periodic orbits.",
                "\n├─── Fold-PD params  = ", bppo.params,
                "\n└─ Method = ", typeof(pbwrap).name, "\n")

            pointguess = BorderedArray(_copy(x0), _get(par, lens1))
            _contParams = modify_contparams_for_codim2(detect_codim2_bifurcation, options_cont; kwargs...)

            return continuation_fold(pbwrap, alg,
                pointguess, par,
                lens1, lens2,
                ζ, ζad,
                _contParams;
                kwargs...,
                bdlinsolver,
                kind = FoldPeriodicOrbitCont())
        end
    end
end

function _continuation(bppo::FoldPDPO, br::AbstractResult{Tkind, Tprob},
                    options_cont::ContinuationPar = getcontparams(br);
                    alg = getalg(br),
                    δp = nothing,
                    ampfactor::Real = 1,
                    bdlinsolver = MatrixBLS(),
                    detect_codim2_bifurcation = 0,
                    kwargs...) where {Tkind <: FoldPeriodicOrbitCont, Tprob}
    par = bppo.params
    po = bppo.po
    pbwrap = deepcopy(get_wrap_po(getprob(br)))
    restore_problem!(pbwrap, po, par)
    x0 = saved_solution(po)

    verbose = get(kwargs, :verbosity, 0) > 1
    lens1, lens2 = bppo.lens
    (; ζ, ζad) = _init_pd_vectors_minaug(pbwrap, x0, par, bdlinsolver, bdlinsolver, nothing, nothing, norm)
    verbose && printstyled(color = :green, "━"^61*
        "\n┌─ Start branching from $(bppo) bif. point to curve of period-doubling bifurcations of periodic orbits.",
        "\n├─── Fold-PD params  = ", bppo.params,
        "\n└─ Method = ", typeof(pbwrap).name, "\n")

    pointguess = BorderedArray(_copy(x0), _get(par, lens1))
    _contParams = modify_contparams_for_codim2(detect_codim2_bifurcation, options_cont; kwargs...)

    return continuation_pd(pbwrap, alg,
        pointguess, par,
        lens1, lens2,
        ζ, ζad,
        _contParams;
        kwargs...,
        bdlinsolver,
        kind = PDPeriodicOrbitCont())
end

function _continuation(bppo::FoldNSPO, br::AbstractResult{Tkind, Tprob},
            options_cont::ContinuationPar = getcontparams(br);
            alg = getalg(br),
            δp = nothing,
            ampfactor::Real = 1,
            bdlinsolver = MatrixBLS(),
            detect_codim2_bifurcation = 0,
            whichNS = 1,
            kwargs...) where {Tkind <: FoldPeriodicOrbitCont, Tprob}
    par = bppo.params
    po = bppo.po
    pbwrap = deepcopy(get_wrap_po(getprob(br)))
    restore_problem!(pbwrap, po, par)
    x0 = saved_solution(po)
    _ds = isnothing(δp) ? options_cont.ds : δp #|> abs

    verbose = get(kwargs, :verbosity, 0) > 1
    lens1, lens2 = bppo.lens
    pred = (;ω = bppo.nf.θ, params = par)
    (; ζ, ζad) = _init_ns_vectors_minaug(pbwrap, x0, par, pred.ω, bdlinsolver, bdlinsolver, nothing, nothing, norm)

    verbose && printstyled(color = :green, "━"^61*
        "\n┌─ Start branching from Fold-NS bif. point to curve of Neimark-Sacker bifurcations of periodic orbits.",
        "\n├─── Fold-NS params = ", bppo.params,
        "\n├─── frequency    = ", pred.ω,
        "\n└─ Method = ", typeof(pbwrap).name, "\n")

    pointguess = BorderedArray(_copy(x0), [_get(par, lens1), pred.ω])
    _contParams = modify_contparams_for_codim2(detect_codim2_bifurcation, options_cont; kwargs...)

    return continuation_ns(pbwrap, alg,
        pointguess, par,
        lens1, lens2,
        ζ, ζad,
        _contParams;
        kwargs...,
        bdlinsolver,
        kind = NSPeriodicOrbitCont())
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
function _continuation(bp,
                       br::AbstractResult{Tkind, Tprob},
                       ::ContinuationPar = getcontparams(br);
                       kwargs...) where {Tkind <: AbstractTwoParamPeriodicOrbitCont, Tprob}
    error("Branch switching from this codim 2 bifurcation point of periodic orbits is not available.")
end