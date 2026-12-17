# using Revise
using Test, BifurcationKit
const BK = BifurcationKit

let
    prob_ana = BifurcationProblem((x,p)->[x[1]^2*p[1],sum(x)], rand(2), rand(2), (@optic _[1]), 
        R11 = (x,p,dx) -> [dx[1], 0], 
        R01 = (x,p) -> [x[1]^2,0], 
        R02 = (x,p) -> [0,0])
    BK.residual(prob_ana, prob_ana.u0, prob_ana.params)
    BK.jacobian(prob_ana, prob_ana.u0, prob_ana.params)
    @test BK.has_R01(prob_ana) == true
    BK.R01!(prob_ana, prob_ana.u0, prob_ana.u0, prob_ana.params, 0.1)
    BK.R01(prob_ana, prob_ana.u0, prob_ana.params)
    BK.R02(prob_ana, prob_ana.u0, prob_ana.params)
    BK.R11(prob_ana, prob_ana.u0, prob_ana.params, prob_ana.u0)

    # dispatch: user provided jet functions must be called
    prob_dispatch = BifurcationProblem((x,p)->[x[1]^2*p[1],sum(x)], rand(2), rand(2), (@optic _[1]);
        R01 = (x,p) -> fill(11.0, 2),
        R02 = (x,p) -> fill(22.0, 2),
        R11 = (x,p,dx) -> fill(33.0, 2),
        R40 = (x,p,dx1,dx2,dx3,dx4) -> fill(44.0, 2),
        R50 = (x,p,dx1,dx2,dx3,dx4,dx5) -> fill(55.0, 2))
    u0d, pd = prob_dispatch.u0, prob_dispatch.params
    @test BK.R01(prob_dispatch, u0d, pd) == fill(11.0, 2)
    @test BK.R02(prob_dispatch, u0d, pd) == fill(22.0, 2)
    @test BK.R11(prob_dispatch, u0d, pd, u0d) == fill(33.0, 2)
    @test BK.R40(prob_dispatch, u0d, pd, u0d, u0d, u0d, u0d) == fill(44.0, 2)
    @test BK.R50(prob_dispatch, u0d, pd, u0d, u0d, u0d, u0d, u0d) == fill(55.0, 2)

    @test BK.has_R01_trait(prob_dispatch) isa BK.TraitUserPassed
    @test BK.has_R02_trait(prob_dispatch) isa BK.TraitUserPassed
    @test BK.has_R11_trait(prob_dispatch) isa BK.TraitUserPassed
    @test BK.has_R40_trait(prob_dispatch) isa BK.TraitUserPassed
    @test BK.has_R50_trait(prob_dispatch) isa BK.TraitUserPassed
    @test BK.has_R40(prob_dispatch) == true
    @test BK.has_R50(prob_dispatch) == true

    for rij in (BK.AutoDiff(), BK.FiniteDifferences())
        prob = BifurcationProblem((x,p)->[x[1]^2*p[1],sum(x)], rand(2), rand(2), (@optic _[1]); R01 = rij, R02 = rij)
        BK.R01!(prob, prob.u0, prob.u0, prob.params, 0.1)
        BK.R01(prob, prob.u0, prob.params)
        BK.R02(prob, prob.u0, prob.params)
        BK.R11(prob, prob.u0, prob.params, prob.u0)
    end

    # markers select the default methods; empty R40/R50 fields fall back to AutoDiff
    for rij in (BK.AutoDiff(), BK.FiniteDifferences())
        prob = BifurcationProblem((x,p)->[x[1]^2*p[1],sum(x)], rand(2), rand(2), (@optic _[1]); R40 = rij, R50 = rij)
        @test BK.has_R40_trait(prob) isa typeof(rij)
        @test BK.has_R50_trait(prob) isa typeof(rij)
    end

    prob_r40_nothing = BifurcationProblem((x,p)->[x[1]^2*p[1],sum(x)], rand(2), rand(2), (@optic _[1]); R40 = nothing, R50 = nothing)
    @test BK.has_R40(prob_r40_nothing) == false
    @test BK.has_R50(prob_r40_nothing) == false
    @test BK.has_R40_trait(prob_r40_nothing) isa BK.AutoDiff
    @test BK.has_R50_trait(prob_r40_nothing) isa BK.AutoDiff

    # other jet fields keep the FiniteDifferences fallback when empty
    prob_r01_nothing = BifurcationProblem((x,p)->[x[1]^2*p[1],sum(x)], rand(2), rand(2), (@optic _[1]); R01 = nothing, R02 = nothing)
    @test BK.has_R01(prob_r01_nothing) == false
    @test BK.has_R02(prob_r01_nothing) == false
    @test BK.has_R01_trait(prob_r01_nothing) isa BK.FiniteDifferences
    @test BK.has_R02_trait(prob_r01_nothing) isa BK.FiniteDifferences

    # `nothing` for R40/R50 follows the same path as explicit AutoDiff
    prob_r40_ad = BifurcationProblem((x,p)->[x[1]^2*p[1],sum(x)], prob_r40_nothing.u0, prob_r40_nothing.params, (@optic _[1]); R40 = BK.AutoDiff(), R50 = BK.AutoDiff())
    dx = prob_r40_nothing.u0
    @test BK.R40(prob_r40_nothing, dx, prob_r40_nothing.params, dx, dx, dx, dx) ==
          BK.R40(prob_r40_ad, dx, prob_r40_ad.params, dx, dx, dx, dx)
    @test BK.R50(prob_r40_nothing, dx, prob_r40_nothing.params, dx, dx, dx, dx, dx) ==
          BK.R50(prob_r40_ad, dx, prob_r40_ad.params, dx, dx, dx, dx, dx)
    ######################################################################
    # test show of wrapped problem
    prob = BifurcationProblem((x,p)->[x[1]^2+p[1],sum(x)], rand(2), rand(2), (@optic _[1]))
    BK.PeriodicOrbitFunctionalTrap(prob, prob, prob.u0, BK.plot_default, BK.plot_default) |> show
    BK.PDMAProblem((prob_vf = prob,), prob, prob.u0, prob.lens, BK.plot_default, BK.plot_default) |> show    

    BK._getvectortype(prob)

    BK.d3F(prob, rand(2), rand(2), rand(2), rand(2), rand(2))

    BK.has_adjoint_MF(prob)

    BK.plot_default(0,0)
    BK.plot_default(0,0,0)

    BK.re_make(prob, J = (x,p)->zeros(2,2), Jᵗ = (x,p)->zeros(2,2), d2F=(x,p,dx1,dx2)->x, d3F=(x,p,dx1,dx2,dx3)->x)
    ######################################################################
    # test finite differences
    BK.finite_differences(identity, zeros(2))
    BK.finite_differences!((o, x) -> o .= x, zeros(2, 2), zeros(2))
end

# ----- restore_problem! -----
let
    F(x,p) = [x[1]^2 + p.a]
    par = (a = 0.1,)
    prob = BifurcationProblem(F, [1.0], par, (@optic _.a))
    @test BK.restore_problem!(prob, prob.u0, prob.params) === prob

    flag = Ref(false)
    prob2 = BifurcationProblem(F, [1.0], par, (@optic _.a);
                restore_problem! = (prob, x, pars) -> (flag[] = true; prob))
    @test BK.restore_problem!(prob2, prob2.u0, prob2.params) === prob2
    @test flag[]

    # re_make preserves the field
    prob3 = BK.re_make(prob2, params = (a = 0.2,))
    @test BK.restore_problem!(prob3, prob3.u0, prob3.params) === prob3
end
