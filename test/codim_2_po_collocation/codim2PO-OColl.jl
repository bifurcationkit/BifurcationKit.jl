# using Revise, Plots
using Test, ForwardDiff, LinearAlgebra
using BifurcationKit, Test
const BK = BifurcationKit
using OrdinaryDiffEq
using OrdinaryDiffEqRosenbrock: Rodas5
###################################################################################################
function Pop!(du, X, p, t = 0)
    (;r,K,a,ϵ,b0,e,d) = p
    x, y, u, v = X
    p = a * x / (b0 * (1 + ϵ * u) + x)
    du[1] = r * (1 - x/K) * x - p * y
    du[2] = e * p * y - d * y
    s = u^2 + v^2
    du[3] = u-2pi * v - s * u
    du[4] = 2pi * u + v - s * v
    du
end

function record_po_coll_codim2(x, p; iter, state, k...)
    xtt = BK.get_periodic_orbit(BK.getprob(iter), x, BK.getparams(iter, state))
    return (max = maximum(xtt[1,:]),
            min = minimum(xtt[1,:]),
            period = getperiod(BK.getprob(iter), x, BK.getparams(iter, state)))
end

let
par_pop = ( K = 1., r = 2π, a = 4π, b0 = 0.25, e = 1., d = 2π, ϵ = 0.2, )
z0 = [0.1,0.1,1,0]
prob = BifurcationProblem(Pop!, z0, par_pop, (@optic _.b0); record_from_solution = (x, p; k...) -> (x = x[1], y = x[2], u = x[3]), R01 = BK.FiniteDifferences())
opts_br = ContinuationPar(p_min = 0., p_max = 20.0, ds = 0.002, dsmax = 0.01, n_inversion = 6, detect_bifurcation = 3, max_bisection_steps = 25, nev = 4, max_steps = 20000)
################################################################################
prob_de = ODEProblem(Pop!, z0, (0,600.), par_pop)
alg = Rodas5()
# alg = Vern9()
sol = OrdinaryDiffEq.solve(prob_de, alg)
prob_de = ODEProblem(Pop!, sol.u[end], (0,5.), par_pop, reltol = 1e-8, abstol = 1e-10)
sol = OrdinaryDiffEq.solve(prob_de, Rodas5())
################################################################################
argspo = (record_from_solution = record_po_coll_codim2,)
################################################################################
for _meshadapt in (false, true)
coll, ci = generate_ci_problem(Collocation(30, 4), prob, sol, 2.; use_adapted_mesh = true)
coll, ci = generate_ci_problem(Collocation(30, 4; meshadapt = _meshadapt), prob, sol, 2.)

solpo = newton(coll, ci, NewtonPar(verbose = false))
@test BK.converged(solpo)
_sol = BK.get_periodic_orbit(coll, solpo.u, 1)

opts_po_cont = setproperties(opts_br, max_steps = 40, save_eigenvectors = true, tol_stability = 1e-8)
@reset opts_po_cont.newton_options.verbose = false
brpo_fold = continuation(coll, deepcopy(ci), PALC(), opts_po_cont;
    verbosity = 0, plot = false,
    argspo...
    )
get_normal_form(brpo_fold, 1)

coll2 = deepcopy(coll)
coll2 = @set coll2.prob_vf = BK.re_make(prob, lens = @optic _.ϵ)
brpo_pd = continuation(coll2, deepcopy(ci), PALC(), ContinuationPar(opts_po_cont, dsmax = 5e-3);
    verbosity = 0, plot = false,
    argspo...
    )

get_normal_form(brpo_pd, 1, prm = Val(true))
# test PD normal form computation using Iooss method
get_normal_form(brpo_pd, 1, prm = Val(false))
################################################################################
# codim 2 Fold
opts_pocoll_fold = ContinuationPar(BK.getcontparams(brpo_fold), detect_bifurcation = 0, max_steps = 3, p_min = 0., p_max=1.2, n_inversion = 4)
@reset opts_pocoll_fold.newton_options.tol = 1e-12

for jacobian_ma in (BK.MinAug(), BK.MinAugMatrixBased(), ), usehessian in (true, false), steigen in (true, false)
    fold_po_coll1 = @time continuation(deepcopy(brpo_fold), 2, (@optic _.ϵ), opts_pocoll_fold;
            # verbosity = 0, plot = false,
            detect_codim2_bifurcation = 2,
            start_with_eigen = false,
            usehessian,
            bothside = Val(true),
            jacobian_ma,
            bdlinsolver = BorderingBLS(solver = DefaultLS(), check_precision = false),
            )
    @assert ~isnothing(fold_po_coll1.eig)
    @test fold_po_coll1.kind isa BK.FoldPeriodicOrbitCont
end

# codim 2 PD
opts_pocoll_pd = ContinuationPar(BK.getcontparams(brpo_pd), detect_bifurcation = 3, max_steps = 20, p_min = -1., dsmax = 1e-2, ds = 1e-3)
@reset opts_pocoll_pd.newton_options.tol = 1e-12

for jma in (BK.MinAug(), BK.MinAugMatrixBased(), ), usehessian in (true, false), steigen in (true, false)
    pd_po_coll = continuation(deepcopy(brpo_pd), 1, (@optic _.b0), 
                    ContinuationPar(opts_pocoll_pd; detect_bifurcation = 3);
                    # verbosity = 3, plot = true,
                    detect_codim2_bifurcation = 1,
                    update_minaug_every_step = 1, # keep this to be sure for the test
                    start_with_eigen = steigen,
                    usehessian = false,
                    jacobian_ma = jma,
                    normC = norminf,
                    callback_newton = BK.cbMaxNorm(10),
                    bothside = Val(true),
                    )
    @test all(minimum(abs.(Complex(0,pi) .- x.eigenvals)) < 1e-3 for x in pd_po_coll.eig)
    @test pd_po_coll.kind isa BK.PDPeriodicOrbitCont
    if pd_po_coll.specialpoint[2].type != :endpoint
        get_normal_form(pd_po_coll, 2)
    end
end
################################################################################
# find the NS case
par_pop2 = @set par_pop.b0 = 0.4
sol2 = OrdinaryDiffEq.solve(remake(prob_de, p = par_pop2, u0 = [0.1,0.1,1,0], tspan=(0,1000)), Rodas5())
sol2 = OrdinaryDiffEq.solve(remake(sol2.prob, tspan = (0, 10), u0 = sol2.u[end]), Rodas5())
probcoll, ci = generate_ci_problem(Collocation(30, 4), re_make(prob, params = sol2.prob.p), sol2, 1.2)

brpo_ns = continuation(probcoll, ci, PALC(), ContinuationPar(opts_po_cont; max_steps = 20, ds = -0.001);
    verbosity = 0, plot = false,
    argspo...,
    )

# compute NS normal form using Poincare return map
get_normal_form(brpo_ns, 1; prm = Val(true))
# compute NS normal form using Iooss method
get_normal_form(brpo_ns, 1; prm = Val(false))

opts_pocoll_ns = ContinuationPar(BK.getcontparams(brpo_ns), detect_bifurcation = 2, max_steps = 20, p_min = 0., dsmax = 7e-3, ds = -1e-3)

for jma in (BK.MinAug(), BK.MinAugMatrixBased(), ), usehessian in (true, false), steigen in (true, false)
    opts_pocoll_ns2 = @set opts_pocoll_ns.detect_bifurcation = 2
    ns_po_coll = continuation(brpo_ns, 1, (@optic _.ϵ), opts_pocoll_ns2;
            verbosity = 0, plot = false,
            detect_codim2_bifurcation = 1,
            update_minaug_every_step = 1, # keep this to be sure for the test
            start_with_eigen = steigen,
            usehessian = false,

            jacobian_ma = jma,
            normC = norminf,
            callback_newton = BK.cbMaxNorm(10),
            bothside = Val(true),
            ) 
    @test ns_po_coll.kind isa BK.NSPeriodicOrbitCont
    if jma isa BK.MinAug
        get_normal_form(ns_po_coll, 2)
        for step in eachindex(ns_po_coll.branch)
            ns_po_coll[step].ωₙₛ
            @test minimum(abs.(Complex(0,ns_po_coll[step].ωₙₛ) .- ns_po_coll.eig[step].eigenvals)) < 1e-5
        end
    end
end
################################################################################
# test of the implementation of the jacobian for the Fold case

################################################################################
# test of the implementation of the jacobian for the PD case
if _meshadapt == false
prob2 = @set probcoll.prob_vf.lens = @optic _.ϵ
brpo_pd = continuation(prob2, ci, PALC(), ContinuationPar(opts_po_cont, dsmax = 5e-3, p_min = 1e-3);
    argspo...,
    bothside = Val(true),
    )
pd_po_coll2 = continuation(deepcopy(brpo_pd), 2, (@optic _.b0), 
                    ContinuationPar(opts_pocoll_pd; detect_bifurcation = 3, max_steps = 50);
                    # verbosity = 3, plot = true,
                    detect_codim2_bifurcation = 2,
                    start_with_eigen = false,
                    usehessian = false,
                    jacobian_ma = BK.MinAug(),
                    normC = norminf,
                    callback_newton = BK.cbMaxNorm(1),
                    bothside = Val(true),
                    )
@test pd_po_coll2.specialpoint[2].type == :gpd
@test pd_po_coll2.specialpoint[4].type == :gpd
gpd_nf = BK.get_normal_form(pd_po_coll2, 4)
@test gpd_nf.params.ϵ ≈ 0.319 atol = 1e-4
@test gpd_nf.params.b0 ≈ 0.412 atol = 1e-4
gpd_nf = BK.get_normal_form(pd_po_coll2, 2)
@test gpd_nf.params.ϵ ≈ 1.093 atol = 1e-3
@test gpd_nf.params.b0 ≈ 0.218 atol = 1e-3

gpd_prm = BK.get_normal_form(pd_po_coll2, 4; prm = Val(true))

_probpd = pd_po_coll2.prob
_x = pd_po_coll2.sol[end].x
_solpo = _x.x
_p1 = _x.p1
_p2 = pd_po_coll2.sol[end].p
_param = BK.setparam(pd_po_coll2, _p1)
_param = @set _param.ϵ = _p2

_Jpdad = ForwardDiff.jacobian(x -> BK.residual(_probpd, x, _param), vcat(_solpo, _p1))
# _Jpdad = BK.finite_differences(x -> BK.residual(_probpd, x, _param), vcat(_solpo, _p1))

_duu = rand(length(_solpo))
𝐏𝐝 = _probpd.prob
_sol = BK.PDMALinearSolver(_solpo, _p1, 𝐏𝐝, _param, _duu, 1.)
_solfd = _Jpdad \ vcat(_duu, 1)

@test norminf(_solfd[1:end-1] - _sol[1]) < 1e-2 # it comes from FD in σₓ
@test abs(_solfd[end] - _sol[2]) < 5e-3

_probpd_matrix = @set _probpd.jacobian = BK.MinAugMatrixBased()
J_pd_mat = BK.jacobian(_probpd_matrix, vcat(_solpo, _p1), _param)
@test norminf(_Jpdad - J_pd_mat) < 1e-7
################################################################################
# test of the implementation of the jacobian for the NS case
ns_po_coll = continuation(brpo_ns, 1, (@optic _.ϵ), opts_pocoll_ns;
        verbosity = 0, plot = false,
        detect_codim2_bifurcation = 1,
        update_minaug_every_step = 1,
        start_with_eigen = false,
        usehessian = false,
        jacobian_ma = BK.MinAug(),
        normC = norminf,
        callback_newton = BK.cbMaxNorm(10),
        bothside = Val(true),
        ) 
_probns = ns_po_coll.prob
_x = ns_po_coll.sol[end].x
_solpo = _x.x
_p1 = _x.p1
_ω = _x.ω
_p2 = ns_po_coll.sol[end].p
_param = BK.setparam(ns_po_coll, _p1)
_param = @set _param.ϵ = _p2

_Jnsad = ForwardDiff.jacobian(x -> BK.residual(_probns, x, _param), vcat(_solpo, _p1, _ω))
# _Jnsad = BK.finite_differences(x -> BK.residual(_probns, x, _param), vcat(_solpo, _p1, _ω))

_duu = rand(length(_solpo))
_dp = rand()
_sol = BK.NSMALinearSolver(_solpo, _p1, _ω, _probns.prob, _param, _duu, _dp, 1.)
_solfd = _Jnsad \ vcat(_duu, _dp, 1)

@test norminf(_solfd[1:end-2] - _sol[1]) < 1e-2
@test abs(_solfd[end-1] - _sol[2]) < 1e-2
@test abs(_solfd[end] - _sol[3]) < 1e-2

_probpd_matrix = @set _probns.jacobian = BK.MinAugMatrixBased()
J_ns_mat = BK.jacobian(_probpd_matrix, vcat(_solpo, _p1, _ω), _param)
    @test norminf(_Jnsad - J_ns_mat) < 1e-7
end
end


end
################################################################################################
# test For Chenciner bifurcation
function SL!(du, u, p, t = 0)
    (;k1, k2, k3, k4, k5, k6, k7, k₋₇, k8) = p
    A, B, X, Y = u
    du[1] = -k1*A*B*X - k3*A*B*Y + k7 - k₋₇*A
    du[2] = -k1*A*B*X - k3*A*B*Y + k8
    du[3] =  k1*A*B*X - 2*k2*X^2 + 2*k3*A*B*Y - k4*X+k6
    du[4] = -k3*A*B*Y + 2*k2*X^2 - k5*Y
    du
end

let 
z0 = rand(4)
par_sl = (k1 = 0.1631021, k2 = 1250., k3 = 0.046875, k4 = 20., k5 = 1.104, k6 = 0.001, k₋₇ = 0.1175, k7 = 1.5, k8 = 0.75)
bifprob = BK.ODEBifProblem(SL!, z0, par_sl, (@optic _.k8);)

alg_ode = Rodas5()
prob_de = ODEProblem(SL!, z0, (0, 136.), par_sl)
sol_ode = OrdinaryDiffEq.solve(prob_de, alg_ode)
prob_de = ODEProblem(SL!, sol_ode.u[end], (0, 30.), sol_ode.prob.p, reltol = 1e-11, abstol = 1e-13)
sol_ode = OrdinaryDiffEq.solve(prob_de, alg_ode)

probcoll, cicoll = BK.generate_ci_problem( BK.Collocation(50, 4),
    deepcopy(bifprob), 
    sol_ode, 
    16.)

argspo = (;normC = norminf)
opts_po_cont = BK.ContinuationPar(p_min = 0., p_max = 2.0, 
    ds = 0.002, dsmax = 0.05, 
    n_inversion = 6,
    nev = 4,
    max_steps = 50, 
    detect_bifurcation = 3,
    tol_stability = 1e-5)

br_coll = BK.continuation(deepcopy(probcoll), copy(cicoll), BK.PALC(), opts_po_cont;
    argspo...,
    callback_newton = BK.cbMaxNorm(1e1),
    )

opts_pocl_ns = BK.ContinuationPar(br_coll.contparams, detect_bifurcation = 1, dsmax = 4e-2, max_steps = 40, n_inversion = 6)
ns_po_cl = BK.continuation(deepcopy(br_coll), 1, (@optic _.k7), opts_pocl_ns;
        detect_codim2_bifurcation = 2,
        jacobian_ma = BK.MinAugMatrixBased(),
        normC = norminf,
        callback_newton = BK.cbMaxNorm(1e1),
        )
@test ns_po_cl.specialpoint[1].type == :ch
ch_nf = BK.get_normal_form(ns_po_cl, 1)
@test ch_nf.params.k7 ≈ 1.757356 atol = 1e-3
@test ch_nf.params.k8 ≈ 0.9125773 atol = 1e-3
end