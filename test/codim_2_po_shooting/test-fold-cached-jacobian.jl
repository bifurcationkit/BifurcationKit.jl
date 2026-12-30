using BifurcationKit, Test, LinearAlgebra, ForwardDiff
const BK = BifurcationKit

# A stable unit-circle oscillator coupled to z′ = α - β² - (z - β - β²)².
# The periodic orbits coalesce on α = β², z = β + β². The exact flow avoids
# ODE integration noise in the Fold Jacobian and continuation checks.
struct FoldCacheRegressionFlow <: BK.AbstractFlow
    vjp::Nothing
end
FoldCacheRegressionFlow() = FoldCacheRegressionFlow(nothing)

function BK.vector_field(::FoldCacheRegressionFlow, x, p)
    u, v, z = x
    g = 1 - u*u - v*v
    μ = p.α - p.β^2
    q = z - (p.β + p.β^2)
    return [u*g - p.ω*v, v*g + p.ω*u, μ - q*q]
end
BK.getdelta(::FoldCacheRegressionFlow) = 1e-6

function BK.evolve(::FoldCacheRegressionFlow, x, p, t; kwargs...)
    u, v, z = x
    r2 = u*u + v*v
    s = sqrt(r2 + (1 - r2)*exp(-2t))
    c, d = cos(p.ω*t), sin(p.ω*t)
    μ = p.α - p.β^2
    z0 = p.β + p.β^2
    q = z - z0
    # Analytic limit at μ = 0, including derivatives of the flow for ForwardDiff.
    zμ = μ*t*t
    k = abs(zμ) < 1e-6 ? t*(1 - zμ/3 + 2*zμ^2/15 - 17*zμ^3/315) :
        μ > 0 ? tanh(sqrt(μ)*t)/sqrt(μ) : tan(sqrt(-μ)*t)/sqrt(-μ)
    return (u = [(c*u - d*v)/s, (d*u + c*v)/s, z0 + (q + μ*k)/(1 + q*k)], t = t)
end
BK.evolve(f::FoldCacheRegressionFlow, ::Val{:SerialTimeSol}, x, p, t; kwargs...) = BK.evolve(f, x, p, t; kwargs...)
function BK.monodromy_matrix!(J, f::FoldCacheRegressionFlow, x, p, t; kwargs...)
    ForwardDiff.jacobian!(J, y -> BK.evolve(f, y, p, t).u, x)
    return J
end

@testset "Fold shooting with a cached Jacobian (#377)" begin
    function shooting_fixture(M, jacobian_mode)
        p = (α = 0.0, β = 0.0, ω = 2π)
        guess = vcat([vcat(cos(2π*k/M), sin(2π*k/M), 0.0) for k in 0:M-1]..., 1.0)
        a = zeros(length(guess))
        a[3:3:3M] .= 1/sqrt(M)
        sh = BK.Shooting(M = M, flow = FoldCacheRegressionFlow(),
            section = BK.SectionSS([0., 1., 0.], [1., 0., 0.]), par = p,
            lens = (@optic _.α), jacobian = jacobian_mode)
        jac = BK._generate_jacobian(sh, sh.jacobian, guess, p)
        record = BK.RecordForPeriodicOrbits((x, p; kwargs...) -> (period = BK.getvec(x)[end],), nothing)
        prob = BK.PeriodicOrbitFunctionalSh(sh, jac, guess, nothing, record)
        return prob, guess, a, p
    end

    for M in (1, 3)
        @testset "Jacobian, M = $M" begin
            prob, guess, a, p = shooting_fixture(M, BK.AutoDiffDenseAnalytical())
            fold = BK.FoldMinimallyAugmentedFormulation(prob, a, a, BK.DefaultLS(), BK.MatrixBLS(); usehessian = false)
            X = vcat(guess, 0.0)
            maprob = BK.FoldMAProblem(fold, BK.MinAugMatrixBased(), X, (@optic _.β), nothing, nothing)

            @test norm(BK.residual(maprob, X, p), Inf) < 1e-12
            @test BK.jacobian(prob, guess, p) === BK.jacobian(prob, guess, p)

            # Differentiate the same augmented residual with fresh Jacobian storage:
            # the cached Float64 matrix cannot store nested ForwardDiff duals.
            freshprob, _, fresha, _ = shooting_fixture(M, BK.AutoDiffDense())
            freshfold = BK.FoldMinimallyAugmentedFormulation(freshprob, fresha, fresha,
                BK.DefaultLS(), BK.MatrixBLS(); usehessian = false)
            freshmaprob = BK.FoldMAProblem(freshfold, BK.MinAugMatrixBased(), X, (@optic _.β), nothing, nothing)
            oracle = ForwardDiff.jacobian(Y -> BK.residual(freshmaprob, Y, p), X)
            J = BK.jacobian(maprob, X, p)
            rhs = collect(1.:length(X)) ./ length(X)
            dx, dα, _, _ = BK.foldMALinearSolver(guess, X[end], fold, p, rhs[1:end-1], rhs[end])
            @test J ≈ oracle atol = 1e-5 rtol = 1e-5
            @test oracle * vcat(dx, dα) ≈ rhs atol = 1e-5 rtol = 1e-5
        end
    end

    # The curved fold branch requires actual correction, not merely prediction.
    for mode in (BK.AutoDiffDense(), BK.AutoDiffDenseAnalytical()), ma in (BK.MinAugMatrixBased(), BK.MinAug())
        @testset "Continuation, $(typeof(mode)), $(typeof(ma))" begin
            prob, guess, a, p = shooting_fixture(1, mode)
            opts = ContinuationPar(ds = 0.02, dsmax = 0.02, dsmin = 1e-5, p_min = -0.2, p_max = 0.5,
                max_steps = 5, newton_options = NewtonPar(tol = 1e-12, max_iterations = 15),
                detect_event = 0, detect_bifurcation = 0, detect_fold = false, save_sol_every_step = 1)
            br = BK.continuation_fold(prob, PALC(), BorderedArray(guess, 0.0), p, (@optic _.α), (@optic _.β), a, a, opts;
                jacobian_ma = ma, usehessian = false, kind = BK.FoldPeriodicOrbitCont(),
                normC = x -> norm(x, Inf), verbosity = 0, plot = false, bothside = Val(false))
            @test length(br.sol) >= 5
            @test !isempty(br.sol) && maximum(s -> abs(s.p), br.sol) > 0.015
            maxres, maxerr = 0.0, 0.0
            for s in br.sol
                x, α, β = s.x.x, s.x.p1, s.p
                pars = (α = α, β = β, ω = p.ω)
                maxres = max(maxres, norm(BK.residual(br.prob, vcat(x, α), pars), Inf))
                maxerr = max(maxerr, abs(α - β^2), abs(x[3] - (β + β^2)), abs(x[end] - 1))
            end
            @test maxres <= 1e-12
            @test maxerr <= 1e-10
        end
    end
end
