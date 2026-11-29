# using Revise
using BifurcationKit, Test
const BK = BifurcationKit

function freire!(du, u, p, t = 0)
    x, y, z = u
    (;β, ν, γ, a₃, b₃, r) = p
    δ = y - x
    δ³ = δ^3
    du[1] = (-(β + ν) * x + β * y - a₃ * x^3 + b₃ * δ³) / r
    du[2] = β * x - (β + γ) * y - z - b₃ * δ³
    du[3] = y
    du
end

par_freire = (γ = -0.6, β = 0.5, a₃ = 0.328578, b₃ = 0.933578, r = 0.6, ϵ = 0.01, ν = -0.9)
prob = BK.BifurcationProblem(freire!, zeros(3), par_freire, (@optic _.ν))
br = continuation(prob, PALC(), ContinuationPar(dsmax = 0.05, n_inversion = 8))
##################################################################################
import OrdinaryDiffEq as ODE
using OrdinaryDiffEqRosenbrock: Rodas5

@views function record_from_solution(x, p; iter, state, k...)
    xtt = BK.get_periodic_orbit(iter, state)
    _max = maximum(xtt[1,:])
    _min = minimum(xtt[1,:])
    return (max = _max,
            min = _min,
            amplitude = _max - _min,
            period = getperiod(iter, state))
end

begin
    for M in (1, 15)
        probsh = ODE.ODEProblem(freire!, zeros(3), (0, 1), par_freire; abstol = 1e-12, reltol = 1e-10)
        br_po = continuation(br, 1,
            ContinuationPar(br.contparams, ds = -0.001, dsmax = 0.01, tol_stability = 1e-4, p_min = -0.7), 
            Shooting(M, probsh, Rodas5(); parallel = true, jacobian = BK.AutoDiffDense());
            record_from_solution,
            δp = 0.001, 
            )
        @test br_po.specialpoint[1].type == :bp
        @test br_po.specialpoint[2].type == :bp
        # plot(br, br_po)

        bp = get_normal_form(br_po, 2, detailed = Val(true))
        # BranchPoint bifurcation point of periodic orbit
        # ┌─ ν ≈ -0.587028830906188
        # ├─ Period = 8.689662062577005
        # ├─ Problem: Shooting
        # └─ Normal form =
        #         SubCritical - Pitchfork (Maps) bifurcation point at ν ≈ -0.587028830906188
        #         Normal form x ─▶ x + a01⋅δν + a02⋅δν² + x⋅(b11⋅δν + b30⋅x²/6)
        #         ┌─ a01 = -8.163493169461592e-6
        #         ├─ a02 = missing
        #         ├─ b11 = 208.2245517024439
        #         ├─ b20 = 0.00043572084481110726
        #         └─ b30 = 20810.79911023757
        @test_skip bp.nf.nf.a01 ≈ 1e-6    atol = 1e-5
        @test_skip bp.nf.nf.b11 ≈ 200     rtol = 1e-2
        @test_skip bp.nf.nf.b20 ≈ 4e-4    atol = 1e-2
        @test_skip bp.nf.nf.b30 ≈ 20811   rtol = 1e-5
        
        br_po_bp = continuation(deepcopy(br_po), 2;
            δp = -0.001, #ampfactor = 10.00201,
            normal_form_kwargs = (detailed = Val(true), ),
            record_from_solution,
            )
        
        @test br_po_bp.specialpoint[1].type == :ns
        @test br_po_bp.specialpoint[2].type == :pd
        
        ns = get_normal_form(br_po_bp, 1; detailed = Val(true))
        # SubCritical - Neimark-Sacker bifurcation point of periodic orbit
        # ┌─ ν ≈ -0.5916443088438629.
        # ├─ Frequency θ ≈ 0.6086161922184798
        # ├─ Period at the periodic orbit T ≈ 8.79402218448092
        # ├─ Second period of the bifurcated torus ≈ 33.62876573122387
        # ├─ Problem: Shooting
        # ├─ Normal form z ─▶ z⋅eⁱᶿ(1 + a⋅δp + b⋅|z|²)
        # ├─── a = 2.6737049501163685e10 + 5.4617863202378784e10im
        # ├─── b = 102.7022000803139 + 191.00816850082984im
        @test_skip ns.nf.type == :SubCritical
        @test_skip ns.nf.nf.a ≈ 2.6737049501163685e10 + 5.4617863202378784e10im rtol = 1e-2
        @test_skip ns.nf.nf.b ≈ 70.58781118983786 + 292.2047629412987im rtol = 1e-2
        
        pd = get_normal_form(br_po_bp, 2; detailed = Val(true))
        # Period-Doubling bifurcation point of periodic orbit
        # ├─ Period = 9.266316962864947 -> 18.532633925729893
        # ├─ Problem: Shooting
        # SuperCritical - Period-Doubling bifurcation point at ν ≈ -0.6149559327454004
        # ┌─ Normal form:
        # ├        x ─▶ x⋅(a⋅δν - 1 + c⋅x²)
        # ├─ a = 331.3072906262843
        # └─ c = 3978.7704270742147
        @test pd.nf.type == :SuperCritical
        @test_skip pd.nf.nf.a ≈ -1254 rtol = 1e-2
        @test_skip pd.nf.nf.b3 ≈ 5548 rtol = 1e-2
        
        # plot(br, br_po, br_po_bp, xlims = (-0.7,-0.5))
        
        br_po_pd = continuation(deepcopy(br_po_bp), 2;
            δp = -0.0005, ampfactor = 0.01,
            normal_form_kwargs =( detailed = Val(false),),
            record_from_solution,
        )
        # plot(br, br_po, br_po_bp,br_po_pd, xlims = (-0.7,-0.5))
    end
end
##################################################################################
begin
    for meshadapt in (false, true)
        br_po = continuation(br, 1, 
            ContinuationPar(br.contparams, ds = -0.001, dsmax = 0.01, tol_stability = 1e-4, p_min = -0.7), 
            Collocation(30, 4; jacobian = BK.DenseAnalytical(), meshadapt);
            δp = 0.001,
        )
        # plot(br, br_po)
        @test br_po.specialpoint[1].type == :bp
        @test br_po.specialpoint[1].param ≈ -0.5843347768629144 rtol = 1e-5
        @test br_po.specialpoint[2].type == :bp
        @test br_po.specialpoint[2].param ≈ -0.5870285000430254 rtol = 1e-5
        
        bp = get_normal_form(br_po, 2; detailed = Val(true), prm = Val(true))
        # BranchPoint bifurcation point of periodic orbit
        # ┌─ ν ≈ -0.5870284947982648
        # ├─ Period = 8.6896443530084
        # ├─ Problem: Collocation
        # └─ Normal form =
        #         SubCritical - Pitchfork (Maps) bifurcation point at ν ≈ -0.5870284947982648
        #         Normal form x ─▶ x + a01⋅δν + a02⋅δν² + x⋅(b11⋅δν + b30⋅x²/6)
        #         ┌─ a01 = 1.1322809575389241e-5
        #         ├─ a02 = missing
        #         ├─ b11 = 208.24884951239417
        #         ├─ b20 = -0.0003468378235432042
        #         └─ b30 = 1657.7095216289836
        @test bp.nf isa BK.PitchforkMap
        @test bp.nf.type == :SubCritical
        @test_skip bp.nf.nf.a01 ≈ 1e-5  atol = 1e-5
        @test_skip bp.nf.nf.b11 ≈ 219   rtol = 1e-2
        @test_skip bp.nf.nf.b20 ≈ -4e-4 atol = 1e-2
        @test_skip bp.nf.nf.b30 ≈ 1657  rtol = 1e-2
        
        bppo = get_normal_form(br_po, 2; detailed = Val(true), prm = Val(false))
        # ├─ Coefficients a:
        # │  ├─ a₀₁ = 6.063696684541312
        # │  ├─ a₁₁ = 0.3503839838400333
        # │  └─ a₂₀ = 5.1556795301639315
        # └─ Coefficients c:
        # ├─ c₀₁ = 9.242524775490827e-9
        # ├─ c₁₁ = 23.962778576037774
        # ├─ c₂  = 0.00027723045167497867
        # └─ c₃  = 40.527557475404556
        @test bppo isa BK.PitchforkPO
        @test bppo.nf.type == :SubCritical
        # the coefficients are mesh independent (uniform/adapted) and
        # converge with Ntst
        @test abs(bppo.nf.nf.c01) ≈ 0 atol = 1e-5
        @test bppo.nf.nf.c11 ≈ 23.9628 rtol = 3e-2
        @test bppo.nf.nf.c3  ≈ 35.93   rtol = 3e-2
        @test bppo.nf.nf.a01 ≈ 6.0637  rtol = 3e-2
        @test bppo.nf.nf.a20 ≈ 4.570   rtol = 3e-2
        again = get_normal_form(br_po, 2; detailed = Val(true), prm = Val(false))
        @test again isa BK.PitchforkPO
        @test abs(again.nf.nf.c01) ≈ abs(bppo.nf.nf.c01) atol = 1e-10
        pred = BK.predictor(bppo, 0.01, 0.1)

        # detailed = Val(false) skips all the normal form coefficients
        bppo_lite = get_normal_form(br_po, 2; detailed = Val(false))
        @test bppo_lite isa BK.BranchPointPO

        br_po_bp = continuation(deepcopy(br_po), 2; 
            δp = -0.001, ampfactor = 0.1,
            normal_form_kwargs =( detailed = Val(false),),
        )
        if true#~meshadapt
        @test br_po_bp.specialpoint[1].type == :ns
        @test br_po_bp.specialpoint[2].type == :pd
        # plot(br_po, br_po_bp, xlims = (-0.7,-0.5))
        
        ns_p = get_normal_form(br_po_bp, 1; detailed = Val(true), prm = Val(true))
        # ├─ Normal form z ─▶ z⋅eⁱᶿ(1 + a⋅δp + b⋅|z|²)
        # ├─── a = -32.872754365494636 - 23.24473045939222im
        # ├─── b = -9.86391592343346 - 37.45886938541454im
        @test_skip ns_p.nf.nf.b/(imag(ns_p.nf.nf.b)) ≈ (-6.724846398058799 - 52.018420910967144im)/(- 52.018420910967144) rtol = 1e-1
        @test ns_p.nf.type == :SuperCritical
        
        ns = get_normal_form(br_po_bp, 1; detailed = Val(true), prm = Val(false))
        # ├─── a = 1.2086957548846715 - 6.621812806754396e-17im
        # ├─── d = 0.058771382784879866 - 1.0245499755459073im
        @test_skip ns.nf.nf.a ≈ 1.2086369211684012 + 2.0403410963243346e-17im rtol = 1e-2
        @test_skip ns.nf.nf.d ≈ 0.058771382784879866 - 1.0245499755459073 rtol = 1e-2
        # @test ns_p.nf.type == ns.nf.type
        
        pd_p = get_normal_form(br_po_bp, 2; detailed = Val(true), prm = Val(true))
        # ┌─ Normal form:
        # ├        x ─▶ x⋅(a⋅δν - 1 + c⋅x²)
        # ├─ a = 331.401193529003
        # └─ c = 846.2852518958388
        # @test pd.nf.nf.a ≈ 21 rtol = 1e-1 # TODO THIS DOES NOT WORK!!??
        # @test pd_p.nf.nf.b3 ≈ 724 rtol = 1e-2
        # @test pd_p.nf.type == :SuperCritical
        
        pd = get_normal_form(br_po_bp, 2; detailed = Val(true), prm = Val(false))
        # ├─ Normal form (Iooss):
        # ├       ∂τ = 1 + a₀₁⋅δp + a₂⋅ξ²
        # ├       ∂ξ =  ξ⋅(c₁₁⋅δp + c₃⋅ξ²)
        # ├─── a₀₁ = 2.0689046045756663
        # ├─── a₂  = 0.3043446844214864
        # ├─── c₁₁ = -6.67667022612566
        # └─── c₃  = -6.735787974965195
        # @test pd.nf.type == :SuperCritical == pd_p.nf.type
        # @test pd.nf.nf.a₀₁ ≈ 2.06888            rtol = 1e-1
        # @test pd.nf.nf.a   ≈ 0.3043419215670348 rtol = 1e-1
        # @test pd.nf.nf.c₁₁ ≈ -247.7313562613303 rtol = 1e-1
        # @test pd.nf.nf.b3  ≈ -6.736             rtol = 1e-2
        
        br_po_pd = continuation(deepcopy(br_po_bp), 2;
        # δp = -0.0005, ampfactor = 0.01,
        # normal_form_kwargs =( detailed = Val(false),),
        record_from_solution,
        )
        end
        # plot(br, br_po, br_po_bp,br_po_pd, xlims = (-0.7,-0.5))
    end
end
##################################################################################
@testset "Iooss projection at a fold of cycles" begin
    # r' = r*(μ+r²-r⁴), θ' = 1+r²: cycles coalesce at r=1/√2.
    par = (μ = -0.25,); lens = (@optic _.μ)
    function vf(u, p)
        x, y = u; s = x^2 + y^2; a = p.μ + s - s^2
        [a*x - (1+s)*y, (1+s)*x + a*y]
    end
    prob_fold = BifurcationProblem(vf, zeros(2), par, lens)
    Ntst, m = 20, 4
    n = 2 * (Ntst*m + 1)
    coll = Collocation(Ntst, m; N = 2, prob_vf = prob_fold, ϕ = zeros(n), xπ = zeros(n), jacobian = BK.DenseAnalytical())
    x = BK.generate_solution(coll, t -> [cos(1.5t), sin(1.5t)] / sqrt(2), 2π / 1.5)
    BK.updatesection!(coll, x, par)
    jac = BK._generate_jacobian(coll, coll.jacobian, x, par)
    pb = BK.PeriodicOrbitFunctionalColl(coll, jac, x, nothing, nothing)
    bp0 = BK.BranchPoint(x, nothing, par.μ, par, lens, nothing, nothing, nothing, :none)
    fold = BK.branch_normal_form_iooss(pb, bp0)
    @test fold isa BK.FoldPO
    @test abs(fold.nf.nf.c01) ≈ 1/sqrt(2) rtol = 1e-5
end

begin
    br_po = continuation(br, 1, 
                ContinuationPar(br.contparams, ds = -0.001, dsmax = 0.01, tol_stability = 1e-4, p_min = -0.7), 
                Trapeze(M = 100; jacobian = BK.Dense());
                δp = 0.001, 
    )

    @test br_po.specialpoint[1].type == :bp
    @test br_po.specialpoint[2].type == :bp
    # plot(br, br_po, xlims = (-0.7,-0.5))

    bppo = get_normal_form(br_po, 2; detailed = Val(true))
    BK.predictor(bppo,0.01,0.1)

    br_po_bp = continuation(deepcopy(br_po), 2; 
                    δp = -0.001, ampfactor = 0.01,
                    normal_form_kwargs =( detailed = Val(false),prm = Val(false),),
    )

    @test br_po_bp.specialpoint[1].type == :ns
    @test br_po_bp.specialpoint[2].type == :pd

    get_normal_form(br_po_bp, 1; detailed = Val(true))
    get_normal_form(br_po_bp, 2; detailed = Val(true))
    # plot(br_po, br_po_bp)
end
