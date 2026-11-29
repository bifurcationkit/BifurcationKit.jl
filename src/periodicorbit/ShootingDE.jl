using SciMLBase: ODEProblem, DAEProblem, DDEProblem, EnsembleProblem, terminate!, VectorContinuousCallback, ContinuousCallback
const ODEType = Union{ODEProblem, DAEProblem}

function get_vector_field(odeprob::Union{ODEProblem, DAEProblem})
    if isinplace_sciml(odeprob)
        return (x, p) -> (out = similar(x); odeprob.f(out, x, p, odeprob.tspan[1]); return out)
    else
        return (x, p) -> odeprob.f(x, p, odeprob.tspan[1])
    end
end
get_vector_field(pb::EnsembleProblem) = get_vector_field(pb.prob)
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#                                     STANDARD SHOOTING
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
_sync_jacobian!(sh) = @reset sh.flow.jacobian = sh.jacobian

# this constructor takes into account a parameter passed to the vector field
# if M = 1, we disable parallel processing
function Shooting(prob::ODEType, alg, ds, section; parallel = false, par = prob.p, kwargs...)
    _M = length(ds)
    parallel = _M == 1 ? false : parallel
    _pb = parallel ? EnsembleProblem(prob) : prob
    kwargsSh = [k for k in kwargs if first(k) ∈ fieldnames(Shooting)]
    kwargsDE = setdiff(kwargs, kwargsSh)
    sh = Shooting(;
            M = _M, 
            flow = Flow(_pb, alg; kwargsDE...), 
            kwargsSh..., 
            ds = VI.scalartype(_flow_u0(prob)).(ds), 
            section, 
            parallel, 
            par)
    # set jacobian for the flow too
    _sync_jacobian!(sh)
end

Shooting(prob::ODEType, alg, M::Int, section; kwargs...) = Shooting(prob, alg, diff(LinRange(0, 1, M + 1)), section; kwargs...)

function Shooting(prob::ODEType, alg, centers::AbstractVector; parallel = false, par = prob.p, kwargs...)
    F = get_vector_field(prob)
    sh = Shooting(prob,
                        alg,
                        diff(LinRange(0, 1, length(centers) + 1)), 
                        SectionSS(F(centers[1], par) ./ norm(F(centers[1], par)), 
                        centers[1]); 
                        parallel, 
                        par,
                        kwargs...)
    # set jacobian for the flow too
    _sync_jacobian!(sh)
end

# this is the "simplest" constructor to use in automatic branching from Hopf
Shooting(M::Int, prob::ODEType, alg; kwargs...) = Shooting(prob, alg, M, nothing; kwargs...)

# idem but with an ODEProblem to define the derivative of the flow
function Shooting(prob1::ODEType, alg1, 
                         prob2::ODEType, alg2, 
                         ds, section; 
                         parallel = false, 
                         par = prob1.p, 
                         kwargs...)
    _M = length(ds)
    parallel = _M == 1 ? false : parallel
    _pb1 = parallel ? EnsembleProblem(prob1) : prob1
    _pb2 = parallel ? EnsembleProblem(prob2) : prob2
    kwargsSh = [k for k in kwargs if first(k) ∈ fieldnames(Shooting)]
    kwargsDE = setdiff(kwargs, kwargsSh)
    sh = Shooting(; M = _M, 
        flow = Flow(_pb1, alg1, _pb2, alg2; kwargsDE...), 
        kwargsSh..., 
        ds = VI.scalartype(_flow_u0(prob1)).(ds), 
        section, parallel, par = par)
    # set jacobian for the flow too
    _sync_jacobian!(sh)
end

Shooting(M::Int, prob1::ODEType, alg1, prob2::ODEType, alg2; kwargs...) = Shooting(prob1, alg1, prob2, alg2, M, nothing; kwargs...)

Shooting(prob1::ODEType, alg1, prob2::ODEType, alg2, M::Int, section; kwargs...) = Shooting(prob1, alg1, prob2, alg2, diff(LinRange(0, 1, M + 1)), section; kwargs...)

function Shooting(prob1::ODEType, alg1, prob2::ODEType, alg2, centers::AbstractVector; kwargs...)
    F = get_vector_field(prob1)
    p = prob1.p # parameters
    sh = Shooting(prob1, alg1, prob2, alg2, diff(LinRange(0, 1, length(centers) + 1)), SectionSS(F(centers[1], p)./ norm(F(centers[1], p)), centers[1]); kwargs...)
    # set jacobian for the flow too
    _sync_jacobian!(sh)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#                                     POINCARE SHOOTING
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
function PoincareShooting(prob::ODEProblem,
                                 alg,
                                 hyp::SectionPS;
                                 δ = 1e-8,
                                 interp_points = 50,
                                 parallel = false,
                                 par = prob.p,
                                 kwargs...)
    pSection(out, u, t, integrator) = (hyp(out, u); out .*= integrator.iter > 1)
    # SciMLBase v3 hands affect! a Vector{Int8} of per-event crossing flags
    # (+1 upcrossing, -1 downcrossing, 0 none). Terminate only on upcrossings.
    affect!(integrator, events) = any(==(Int8(1)), events) && terminate!(integrator)
    cb = VectorContinuousCallback(pSection, affect!, hyp.M;
                                    interp_points = interp_points)
    # change ODEProblem -> EnsembleProblem in the parallel case
    _M = hyp.M
    parallel = _M == 1 ? false : parallel
    _pb = parallel ? EnsembleProblem(prob) : prob

    kwargsSh = [k for k in kwargs if first(k) ∈ fieldnames(PoincareShooting)]
    kwargsDE = setdiff(kwargs, kwargsSh)

    psh = PoincareShooting(;
                flow = Flow(_pb, alg; callback = cb, kwargsDE...),
                kwargsSh...,
                M = hyp.M,
                section = hyp,
                parallel,
                par)
    # set jacobian for the flow too
    _sync_jacobian!(psh)
end

# this is the "simplest" constructor to use in automatic branching from Hopf
# this is a Hack to pass the arguments to construct a Flow. Indeed, we need to provide the
# appropriate callback for Poincare Shooting to work
function PoincareShooting(M::Int,
                            prob::ODEProblem,
                            alg;
                            parallel = false,
                            section = SectionPS(M),
                            par = prob.p,
                            kwargs...)
    kwargsSh = [k for k in kwargs if first(k) ∈ fieldnames(PoincareShooting)]
    kwargsDE = setdiff(kwargs, kwargsSh)
    psh = PoincareShooting(;
                M = M,
                flow = (par = par, prob = prob, alg = alg, kwargs = kwargsDE),
                kwargsSh...,
                parallel = (M == 1 ? false : parallel),
                section,
                par)
end

function PoincareShooting(M::Int,
                    prob1::ODEProblem, alg1,
                    prob2::ODEProblem, alg2;
                    parallel = false,
                    section = SectionPS(M),
                    lens = nothing,
                    updateSectionEveryStep = 0,
                    jacobian = AutoDiffDenseAnalytical(),
                    par = prob1.p,
                    kwargs...)
    kwargsSh = [k for k in kwargs if first(k) ∈ fieldnames(PoincareShooting)]
    kwargsDE = setdiff(kwargs, kwargsSh)

    psh = PoincareShooting(M = M, flow = (par = prob1.p, prob1 = prob1, alg1 = alg1, prob2 = prob2, alg2 = alg2, kwargs = kwargsDE), kwargsSh..., parallel = parallel, section = section, par = par)
end

function PoincareShooting(prob::ODEProblem,
                                alg,
                                normals::AbstractVector,
                                centers::AbstractVector;
                                δ = 1e-8,
                                interp_points = 50,
                                parallel = false,
                                radius = Inf,
                                par = prob.p,
                                kwargs...)

    psh = PoincareShooting(prob, alg,
                    SectionPS(normals, centers; radius = radius);
                    δ = δ, interp_points, parallel, par, kwargs...)
    # set jacobian for the flow too
    _sync_jacobian!(psh)
end

function PoincareShooting(prob1::ODEProblem, alg1,
                                prob2::ODEProblem, alg2,
                                hyp::SectionPS;
                                δ = 1e-8,
                                interp_points = 50,
                                parallel = false,
                                par = prob1.p,
                                kwargs...)
    p = prob1.p # parameters
    pSection(out, u, t, integrator) = (hyp(out, u); out .*= integrator.iter > 1)
    # SciMLBase v3 hands affect! a Vector{Int8} of per-event crossing flags
    # (+1 upcrossing, -1 downcrossing, 0 none). Terminate only on upcrossings.
    affect!(integrator, events) = any(==(Int8(1)), events) && terminate!(integrator)
    cb = VectorContinuousCallback(pSection, affect!, hyp.M; interp_points = interp_points)
    # change the ODEProblem -> EnsembleProblem for the parallel case
    _M = hyp.M
    parallel = _M == 1 ? false : parallel
    _pb1 = parallel ? EnsembleProblem(prob1) : prob1
    _pb2 = parallel ? EnsembleProblem(prob2) : prob2

    kwargsSh = [k for k in kwargs if first(k) ∈ fieldnames(PoincareShooting)]
    kwargsDE = setdiff(kwargs, kwargsSh)

    psh = PoincareShooting(;
        M = hyp.M,
        flow = Flow(_pb1, alg1, _pb2, alg2; callback = cb, kwargsDE...), kwargsSh...,
        section = hyp,
        δ,
        parallel,
        par)
    # set jacobian for the flow too
    _sync_jacobian!(psh)
end

function PoincareShooting(prob1::ODEProblem, alg1,
                                prob2::ODEProblem, alg2,
                                normals::AbstractVector, centers::AbstractVector;
                                δ = 1e-8,
                                interp_points = 50,
                                parallel = false,
                                radius = Inf,
                                kwargs...)
    psh = PoincareShooting(prob1, alg2, prob2, alg2,
                    SectionPS(normals, centers; radius = radius);
                    δ = δ, interp_points = interp_points, parallel = parallel, kwargs...)
    # set jacobian for the flow too
    _sync_jacobian!(psh)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
using SciMLBase: AbstractTimeseriesSolution
"""
$(TYPEDSIGNATURES)

Generate a guess and a periodic orbit problem from a solution.

## Arguments
- `shooting` a [`Shooting`](@ref) discretization
- `prob_bif` a bifurcation problem to provide the vector field
- `prob_de::ODEProblem` associated to `sol`
- `sol` an `AbstractTimeseriesSolution` (e.g. the output of `solve` on an `ODEProblem`)
- `optimal_period = true` optimizes the period
- `tspan::Tuple` estimate of the period of the periodic orbit
- `alg` algorithm for solving the Cauchy problem
- `prob_mono` problem for monodromy
- `alg_mono` algorithm for solving the monodromy Cauchy problem
- `ksh` kwargs arguments passed to the constructor of `Shooting`

## Output
- returns a `Shooting` and an initial guess.
"""
function generate_ci_problem(shooting::Shooting, 
                            prob_bif::AbstractBifurcationProblem, 
                            prob_de, 
                            sol::AbstractTimeseriesSolution, 
                            tspan::Tuple;
                            optimal_period::Bool = true,
                            prob_mono = nothing,
                            alg = sol.alg,
                            alg_mono = sol.alg,
                            use_bordered_array = false, 
                            ksh...)
    u0 = sol(sol.t[begin])
    M = shooting.M

    # find best period candidate
    if optimal_period
        _times = LinRange(tspan[1], tspan[2], 1000)
        period = _times[argmin(norm(sol(t) - sol(tspan[1])) for t in _times[begin+1:end])]
        @reset tspan[2] = tspan[1] + period
    end
    
    # points for the sections
    centers = [_copy(sol(t)) for t in LinRange(tspan[1], tspan[2], M+1)[begin:end-1]]
    
    # shooting kwargs
    sh_kw = (lens = getlens(prob_bif), 
            jacobian = shooting.jacobian,
            parallel = shooting.parallel,
            update_section_every_step = shooting.update_section_every_step,
    )

    # do we provide an ODE alg for computing the monodromy?
    if isnothing(prob_mono)
        probsh = Shooting(prob_de, alg, centers; 
        sh_kw..., 
        ksh...)
    else
        probsh = Shooting(prob_de, alg, prob_mono, alg_mono, centers; 
        sh_kw...,
        ksh...)
    end
    
    if ~use_bordered_array
        @assert u0 isa AbstractVector
        cish = reduce(vcat, centers)
        cish = vcat(cish, tspan[2]-tspan[1])
    else
        cish = BorderedArray(RecursiveArrayTools.VectorOfArray(deepcopy(centers)), tspan[2] - tspan[1])
    end
    
    return probsh, cish
end

function generate_ci_problem(pb::Shooting, prob_bif::AbstractBifurcationProblem, prob_de, sol::AbstractTimeseriesSolution, period::Real; ksh...)
    T = typeof(float(period))
    tspan = (zero(T), T(1.5) * T(period))
    return generate_ci_problem(pb, prob_bif, prob_de, sol, tspan; ksh...)
end