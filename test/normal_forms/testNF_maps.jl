using BifurcationKit, LinearAlgebra, ForwardDiff
const BK = BifurcationKit
####################################################################################################
struct EigMaps{T} <: BK.AbstractEigenSolver
    solver::T
end

function (eig::EigMaps)(J, nev; kwargs...)
    λs, evs, cv, it = eig.solver(J + I, nev; kwargs)
    return log.(Complex.(λs)), evs, cv, it
end
####################################################################################################
let
    opt_newton = NewtonPar(tol = 1e-9, max_iterations = 20)
    opts_br = ContinuationPar(dsmin = 0.001, dsmax = 0.05, ds = 0.01, p_max = 0.4, p_min = -0.5, detect_bifurcation = 3, nev = 2, newton_options = opt_newton, max_steps = 100, n_inversion = 4, tol_bisection_eigenvalue = 1e-8, dsmin_bisection = 1e-9)
    ####################################################################################################
    # case of the branch point
    for b in (0, 0.21), saveev in (true, false), jettype in (BK.AutoDiff(), BK.FiniteDifferences())
        Fbp(u, p) = @. u + (p.μ * p.a) * u + p.c * u^3 + p.b * u^2
        pars_bp = (μ = -0.2, a = -0.456, c = -1.234, b = b)

        probMap = BK.BifurcationProblem((x, p) -> Fbp(x, p) .- x, [0.0], pars_bp, (@optic _.μ);
                    R01 = jettype, R11 = jettype)

        _opts = opts_br

        @reset _opts.newton_options.eigsolver = EigMaps(DefaultEig())
        br = continuation(probMap, PALC(), ContinuationPar(opts_br; save_eigenvectors = saveev); normC = norminf, verbosity = 0)

        prob = BK.BifurcationProblem(Fbp, [0.0], pars_bp, (@optic _.μ))

        bp = BK.BranchPointMap(br.specialpoint[1].x, 
                                br.specialpoint[1].τ,
                                br.specialpoint[1].param,
                                (@set pars_bp.μ = br.specialpoint[1].param),
                                BK.getlens(br),
                                [1.],
                                [1.],
                                nothing,
                                :none)
        show(bp)

        nf = BK.get_normal_form1d_maps(prob, bp, DefaultLS(); verbose = true)
        @test nf.nf.a01 ≈ 0 
        @test nf.nf.b11 ≈ pars_bp.a
        @test nf.nf.b20/2 ≈ pars_bp.b
        @test nf.nf.b30/6 ≈ pars_bp.c
        show(nf)
        BK.type(nf)

        # test of the predictor
        pred = predictor(nf, 0.1)
        @test pred.x0 ≈ [0]
    end
end
####################################################################################################
# case of the period doubling
let
    Fpd(u, p) = @. (-1+p.μ * p.a) * u + p.c * u^3
    pars_pd = (μ = -0.2, a = 0.456, c = -1.234)

    for jettype in (BK.AutoDiff(), BK.FiniteDifferences())
        probMap = BK.BifurcationProblem((x, p) -> Fpd(x, p) .- x, [0.0], pars_pd, (@optic _.μ);
                R01 = jettype, R11 = jettype)

        opt_newton = NewtonPar(tol = 1e-9, max_iterations = 20)
        opts_br = ContinuationPar(dsmin = 0.001, dsmax = 0.05, ds = 0.01, p_max = 0.4, p_min = -0.5, detect_bifurcation = 3, nev = 2, newton_options = opt_newton, max_steps = 100, n_inversion = 4, tol_bisection_eigenvalue = 1e-8, dsmin_bisection = 1e-9)
        @reset opts_br.newton_options.eigsolver = EigMaps(DefaultEig())
        br = continuation(probMap, PALC(), opts_br; normC = norminf, verbosity = 0)

        prob = BK.BifurcationProblem(Fpd, [0.0], pars_pd, (@optic _.μ))

        pd = BK.PeriodDoubling(br.specialpoint[1].x, br.specialpoint[1].τ, br.specialpoint[1].param, (@set pars_pd.μ = br.specialpoint[1].param), BK.getlens(br), [1.], [1.], nothing, :none)
        BK.type(pd)

        nf = BK.period_doubling_normal_form(prob, pd, DefaultLS(); verbose = false)
        @test nf.nf.a ≈ pars_pd.a
        @test nf.nf.b3 ≈ pars_pd.c
        show(nf)
        BK.type(nf)

        # test of the predictor
        pred = predictor(nf, 0.1)
        @test pred.x0 ≈ 0
        @test pred.x1 ≈ abs(sqrt(-pars_pd.c*((pars_pd.a*0.1)^3 - 3*(pars_pd.a*0.1)^2 + 4*(pars_pd.a*0.1) - 2)*(pars_pd.a*0.1)*((pars_pd.a*0.1) - 2))/(pars_pd.c*((pars_pd.a*0.1)^3 - 3*(pars_pd.a*0.1)^2 + 4*(pars_pd.a*0.1) - 2)))
    end
end
####################################################################################################
# case of the Neimark-Sacker
function Fns!(f, u, p, t)
    (;θ, μ, c3, a) = p
    z = complex(u[1], u[2])
    dz = z * cis(θ) * (1 + a * μ + c3 * abs2(z))

    f[1] = real(dz)
    f[2] = imag(dz)

    return f
end
Fns(x, p) = Fns!(similar(x, promote_type(eltype(x), typeof(p.μ))), x, p, 0.)

let
    pars_ns = (a = 1.123, μ = -0.1, θ = 0.1, c3 = -6.789 - 0.456im)

    for jettype in (BK.AutoDiff(), BK.FiniteDifferences())
        prob_ns = BK.BifurcationProblem((x, p) -> Fns(x, p) .- x, 0.01rand(2), pars_ns, (@optic _.μ);
                R01 = jettype, R11 = jettype)
        opt_newton = NewtonPar(tol = 1e-9, max_iterations = 20)
        opts_br = ContinuationPar(dsmin = 0.001, dsmax = 0.05, ds = 0.01, p_max = 0.4, p_min = -0.5, detect_bifurcation = 3, nev = 2, newton_options = opt_newton, max_steps = 100, n_inversion = 6, tol_bisection_eigenvalue = 1e-8, dsmin_bisection = 1e-9)
        br = BK.continuation(prob_ns, PALC(), opts_br; normC = norminf, verbosity = 0)

        prob = BK.BifurcationProblem(Fns, [0.0, 0], pars_ns, (@optic _.μ))
        ns = BK.NeimarkSacker(br.specialpoint[1].x, br.specialpoint[1].τ, br.specialpoint[1].param, (abs∘imag)(eigenvals(br, br.specialpoint[1].idx)[1]), (@set pars_ns.μ = br.specialpoint[1].param), BK.getlens(br), [1.], [1.], nothing, :none)
        BK.type(ns)

        nf = BK.neimark_sacker_normal_form(prob, br, 1; nev = 2, verbose = true, detailed = Val(true))
        nf = BK.neimark_sacker_normal_form(prob, br, 1; nev = 2, verbose = true, detailed = Val(true))
        @test nf.nf.a ≈ pars_ns.a atol=1e-3
        @test nf.nf.b ≈ pars_ns.c3 atol=1e-2
        show(nf)
        BK.type(nf)

        nf = BK.neimark_sacker_normal_form(prob, br, 1; nev = 2, verbose = false, detailed = Val(false))
        BK.type(nf)
    end
end
####################################################################################################
# generalized eigenvectors computed with bordered linear solvers
let
    for (J, λ) in (
        ([1.0 1.0; 0.0 1.0], 1.0),
        ([-1.0 1.0; 0.0 -1.0], -1.0),
        ([1.0 1.0 0.0; 0.0 1.0 0.0; 0.0 0.0 2.0], 1.0),
    )
        ζ0, ζ1, ζ★0, ζ★1 = BK._get_jordan_block2(J, zeros(size(J, 1)), λ, BK.MatrixBLS(), BK.MatrixBLS())
        @test norm(J * ζ0 - λ * ζ0) < 1e-10
        @test norm(J * ζ1 - λ * ζ1 - ζ0) < 1e-10
        @test abs(dot(ζ★0, ζ0)) < 1e-10
        @test abs(dot(ζ★1, ζ1)) < 1e-10
        @test dot(ζ★0, ζ1) ≈ 1
        @test dot(ζ★1, ζ0) ≈ 1
    end
end
####################################################################################################
# case of the resonance 1:1
let
    Fr1(u, p) = [u[1] + u[2], p.s * u[1]^2 + p.t * u[1] * u[2] + u[2]]
    for pars in ((s = 1.0, t = 1.0), (s = 1.0, t = 3.0))
        prob = BK.BifurcationProblem(Fr1, zeros(2), pars, (@optic _.s))
        J = BK.jacobian(prob, zeros(2), pars)
        r1 = BK.R1_normal_form(prob, zeros(2), pars, J; bls = BK.MatrixBLS(), bls_adjoint = BK.MatrixBLS())
        @test r1 isa BK.R1
        @test abs(r1.nf.a) ≈ abs(pars.s)
        @test abs(r1.nf.b) ≈ abs(pars.t)
        @test r1.nf.a * r1.nf.b ≈ pars.s * pars.t
        r1low = BK.R1_normal_form(prob, zeros(2), pars, [1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0])
        @test r1low.nf.a ≈ pars.s
        @test r1low.nf.b ≈ pars.t
    end
end
####################################################################################################
# case of the resonance 1:2
let

    Fr2(u, p) = [-u[1] + u[2], p.c * u[1]^3 + p.d * u[1]^2 * u[2] - u[2]]
    pars = (c = 1.0, d = 2.0)
    prob = BK.BifurcationProblem(Fr2, zeros(2), pars, (@optic _.c))
    J = BK.jacobian(prob, zeros(2), pars)
    r2 = BK.R2_normal_form(prob, zeros(2), pars, J, DefaultLS(); bls = BK.MatrixBLS(), bls_adjoint = BK.MatrixBLS())
    @test r2 isa BK.R2
    @test r2.nf.c ≈ pars.c
    @test r2.nf.d ≈ pars.d
    @test r2.nf.C ≈ 4 * pars.c
    @test r2.nf.D ≈ -2 * pars.d - 6 * pars.c
    r2low = BK.R2_normal_form(prob, zeros(2), pars, J, [1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0], DefaultLS())
    @test r2low.nf.c ≈ pars.c
    @test r2low.nf.d ≈ pars.d
    @test r2low.nf.C ≈ 4 * pars.c
    @test r2low.nf.D ≈ -2 * pars.d - 6 * pars.c
end
####################################################################################################
# case of the resonance 1:3
let
    Fr3(u, p) = begin
        z = complex(u[1], u[2])
        λ = exp(2im * π / 3)
        dz = λ * z + p.b * conj(z)^2 + p.c * z * abs2(z)
        [real(dz), imag(dz)]
    end
    pars = (b = 1.0 + 0im, c = 2.0 + 0im)
    prob = BK.BifurcationProblem(Fr3, zeros(2), pars, (@optic _.b))
    x0 = zeros(2)
    J = BK.jacobian(prob, x0, pars)
    r3 = BK.R3_normal_form(prob, x0, pars, J, DefaultLS())
    @test r3 isa BK.R3
end
####################################################################################################
# case of the resonance 1:4
let
    Fr4(u, p) = begin
        z = complex(u[1], u[2])
        dz = im * z + p.C1 * z * abs2(z) + p.D1 * conj(z)^3
        [real(dz), imag(dz)]
    end
    pars = (C1 = 2.0 + 0im, D1 = 1.0 + 0im)
    prob = BK.BifurcationProblem(Fr4, zeros(2), pars, (@optic _.C1))
    x0 = zeros(2)
    J = BK.jacobian(prob, x0, pars)
    r4 = BK.R4_normal_form(prob, x0, pars, J, DefaultLS())
    @test r4 isa BK.R4
    @test r4.nf.c ≈ 4 atol = 1e-12
    @test r4.nf.d ≈ 2 atol = 1e-12
end
####################################################################################################
# case of the generalized period doubling (GPD)
let
    Fgpd(u, p) = [-u[1] + p.c3 * u[1]^3 + p.c5 * u[1]^5]
    pars = (c3 = 1.0, c5 = 3.0)
    for jettype in (BK.AutoDiff(), BK.FiniteDifferences())
        prob = BK.BifurcationProblem(Fgpd, zeros(1), pars, (@optic _.c3); R01 = jettype, R40 = jettype, R50 = jettype)
        J = BK.jacobian(prob, zeros(1), pars)
        gpd = BK.GPD_normal_form(prob, zeros(1), pars, J, DefaultLS())
        @test gpd isa BK.GPD
        @test gpd.nf.b ≈ pars.c3
        @test gpd.nf.c ≈ pars.c5
    end
    R40_ex(x, p, dx1, dx2, dx3, dx4) = [120 * p.c5 * x[1] * dx1[1] * dx2[1] * dx3[1] * dx4[1]]
    R50_ex(x, p, dx1, dx2, dx3, dx4, dx5) = [120 * p.c5 * dx1[1] * dx2[1] * dx3[1] * dx4[1] * dx5[1]]
    prob = BK.BifurcationProblem(Fgpd, zeros(1), pars, (@optic _.c3); R40 = R40_ex, R50 = R50_ex)
    J = BK.jacobian(prob, zeros(1), pars)
    gpd = BK.GPD_normal_form(prob, zeros(1), pars, J, DefaultLS())
    @test gpd.nf.b ≈ pars.c3
    @test gpd.nf.c ≈ pars.c5

    # generic 2D map with all orders of nonlinearities, cross-checked with the reference formulas
    Fgpd2(u, p) = [
        -u[1] + p.a2 * u[1]^2 + p.a3 * u[1]^3 + p.a4 * u[1]^4 + p.a5 * u[1]^5 + p.b2 * u[1] * u[2],
        p.mu * u[2] + p.c2 * u[1]^2,
    ]
    pars2 = (a2 = 0.3, a3 = -0.5, a4 = 0.7, a5 = 1.3, b2 = -0.2, mu = 0.5, c2 = 0.4)
    prob2 = BK.BifurcationProblem(Fgpd2, zeros(2), pars2, (@optic _.a2))
    x0 = zeros(2)
    J2 = BK.jacobian(prob2, x0, pars2)
    q = [1.0, 0.0]
    nf2 = BK.GPD_normal_form(prob2, x0, pars2, J2, q, q, DefaultLS())
    @test nf2 isa BK.GPD
    @test nf2.nf.b ≈ -0.57 atol = 1e-10
    @test nf2.nf.c ≈ 2.140675 atol = 1e-10
end
####################################################################################################
# case of the fold-period-doubling (LPPD)
let
    Fr1(u, p) = [u[1] + p.a / 2 * u[1]^2 + p.b / 2 * u[2]^2 + p.c / 6 * u[1]^3 + p.d / 2 * u[1] * u[2]^2,
                 -u[2] + p.e * u[1] * u[2]]
    pars = (a = 1.0, b = 2.0, c = 3.0, d = 4.0, e = 5.0)
    prob = BK.BifurcationProblem(Fr1, zeros(2), pars, (@optic _.a))
    J = BK.jacobian(prob, zeros(2), pars)
    ff = BK.FoldPD_normal_form(prob, zeros(2), pars, J)
    @test ff isa BK.FoldPD
    @test ff.nf.a0 ≈ pars.a / (2 * pars.e)
    @test ff.nf.b0 ≈ pars.b * pars.e / 2
    @test ff.nf.c0 ≈ pars.c / (6 * pars.e^2)
    @test ff.nf.d0 ≈ pars.d / 2
    fflow = BK.FoldPD_normal_form(prob, zeros(2), pars, J, [1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0])
    @test fflow.nf.a0 ≈ ff.nf.a0
    @test fflow.nf.b0 ≈ ff.nf.b0
    @test fflow.nf.c0 ≈ ff.nf.c0
    @test fflow.nf.d0 ≈ ff.nf.d0
end
####################################################################################################
# case of the fold-Neimark-Sacker (LPNS)
let
    θ = 0.7
    Fr2(u, p) = [u[1] + p.a / 2 * u[1]^2 + p.b / 2 * (u[2]^2 + u[3]^2) + p.c / 6 * u[1]^3 + p.d / 2 * u[1] * (u[2]^2 + u[3]^2),
                 cos(θ) * u[2] - sin(θ) * u[3] + p.g * u[1] * u[2],
                 sin(θ) * u[2] + cos(θ) * u[3] + p.g * u[1] * u[3]]
    pars = (a = 1.0, b = 2.0, c = 3.0, d = 4.0, g = 0.5)
    prob = BK.BifurcationProblem(Fr2, zeros(3), pars, (@optic _.a))
    J = BK.jacobian(prob, zeros(3), pars)
    fn = BK.FoldNS_normal_form(prob, zeros(3), pars, J, DefaultLS())
    @test fn isa BK.FoldNS
    @test fn.nf.s ≈ sign(pars.a * pars.b)
    @test fn.nf.a ≈ 2 * pars.g / pars.a
    @test fn.nf.b ≈ 2 * pars.g * pars.d / (pars.b * pars.a^2)
    @test fn.nf.c ≈ 2 * pars.c / (3 * pars.a^2)
    ζ1 = [1.0, 0.0, 0.0]
    ζ = [0.0, im / sqrt(2), 1 / sqrt(2)]
    fnlow = BK.FoldNS_normal_form(prob, zeros(3), pars, J, 2 .* ζ1, ζ1 ./ 2, 3 .* ζ, ζ ./ 3, DefaultLS())
    @test fnlow.nf.s ≈ fn.nf.s
    @test fnlow.nf.a ≈ fn.nf.a
    @test fnlow.nf.b ≈ fn.nf.b
    @test fnlow.nf.c ≈ fn.nf.c
end
####################################################################################################
# case of the period-doubling / Neimark-Sacker (PDNS)
let
    θ = 0.7
    Fr3(u, p) = [-u[1] + p.a / 6 * u[1]^3 + p.b / 2 * u[1] * (u[2]^2 + u[3]^2),
                 cos(θ) * u[2] - sin(θ) * u[3] + p.g * u[1]^2 * u[2] + p.h * u[2] * (u[2]^2 + u[3]^2),
                 sin(θ) * u[2] + cos(θ) * u[3] + p.g * u[1]^2 * u[3] + p.h * u[3] * (u[2]^2 + u[3]^2)]
    pars = (a = 1.0, b = 2.0, g = 0.5, h = 0.25)
    prob = BK.BifurcationProblem(Fr3, zeros(3), pars, (@optic _.a))
    J = BK.jacobian(prob, zeros(3), pars)
    pdns = BK.PDNS_normal_form(prob, zeros(3), pars, J, DefaultLS())
    @test pdns isa BK.PDNS
    # analytic values
    @test pdns.nf.a ≈ -pars.a / 6
    @test pdns.nf.b ≈ -pars.b
    @test pdns.nf.c ≈ pars.g * cos(θ)
    @test pdns.nf.d ≈ 2 * pars.h * cos(θ)
    # low level version with the normalized critical eigenvectors
    ζ1 = [1.0, 0.0, 0.0]
    ζ = [0.0, im / sqrt(2), 1 / sqrt(2)]
    pdnslow = BK.PDNS_normal_form(prob, zeros(3), pars, J, ζ1, ζ1, ζ, ζ, DefaultLS())
    @test pdnslow.nf.a ≈ pdns.nf.a
    @test pdnslow.nf.b ≈ pdns.nf.b
    @test pdnslow.nf.c ≈ pdns.nf.c
    @test pdnslow.nf.d ≈ pdns.nf.d
end
