# using Revise
using Test, BifurcationKit, LinearAlgebra, ForwardDiff
const BK = BifurcationKit

_source_term(x; a = 0.5, b = 0.01) = 1 + (x + a*x^2)/(1 + b*x^2)
_limits(x, i, N, b) = (i<1 || i>N) ? b : x[i]

function F_chan(x, p)
    (;α, β) = p
    N = length(x)
    f = similar(x)
    N = length(x)
    ind(x,i) = _limits(x,i,N,β)
    for i=1:N
        f[i] = (ind(x,i-1) - 2 * x[i] + ind(x,i+1)) * (N-1)^2 + α * _source_term(x[i], b = β)
    end
    return f
end

let
    par_chan = (α = 3.3, β = 0.01)

    n = 101
    sol0 = [(i-1)*(n-i)/n^2+0.1 for i=1:n]
    prob = BK.BifurcationProblem(F_chan, sol0, (α = 3.3, β = 0.01), (@optic _.α))
    opts_br0 = ContinuationPar(p_max = 4., max_steps = 100, newton_options = NewtonPar(tol = 1e-10))
    br = continuation(prob, PALC(), opts_br0)
####################################################################################################
# Fold continuation
    outfold = newton(br, 2; start_with_eigen = false)
    outfold = newton(br, 2; start_with_eigen = true)
    @test  BK.converged(outfold)
    outfold = BK.newton_fold((@set br.prob.VF.isSymmetric = true), 2; start_with_eigen = false, issymmetric = true)
    @test BK.converged(outfold)

    optcontfold = ContinuationPar(dsmin = 0.001, dsmax = 0.15, ds= 0.01, p_max = 4.1, p_min = 0., newton_options = NewtonPar(tol = 1e-8), max_steps = 5, detect_bifurcation = 0)
    for eig_st in (true, false)
        continuation(br, 2, (@optic _.β), optcontfold; start_with_eigen = eig_st, update_minaug_every_step = 1)
        continuation((@set br.prob.VF.isSymmetric = true), 2, (@optic _.β), optcontfold; start_with_eigen = eig_st, update_minaug_every_step = 1)
        # test use of jacobian_adjoint
        outfoldco = continuation((@set br.prob.VF.Jᵗ = (x,p)->transpose(BK.jacobian(prob,x,p))), 2, (@optic _.β), optcontfold; start_with_eigen = eig_st, update_minaug_every_step = 1)
        BK.getparams(outfoldco, 1)
    end

    # test of jacobian expression
    indfold = 1
    foldpt = BK.fold_point(br, indfold)
    foldpb = BK.FoldMinimallyAugmentedFormulation(
                    (@set prob.VF.d2F = nothing),
                    br.specialpoint[indfold].x,
                    br.specialpoint[indfold].x,
                    opts_br0.newton_options.linsolver)

    outfold = BK.newton_fold(prob, foldpt, par_chan, br.specialpoint[indfold].x, br.specialpoint[indfold].x, NewtonPar(tol = 1e-10), normN = norminf; jacobian_ma = BK.MinAug())
    @test BK.converged(outfold)

    # we now use the newton refined point
    foldpt = outfold.u

    # we define the following wrappers to be able to use ForwardDiff
    Bd2Vec(x) = vcat(x.u, x.p)
    Vec2Bd(x) = BorderedArray(x[1:end-1], x[end])
    foldpbVec(x, p) = Bd2Vec(foldpb(Vec2Bd(x), p))

    rhs = rand(n+1)
    Jac_fold_fdMA(u0) = ForwardDiff.jacobian( u -> foldpbVec(u, par_chan), u0)
    J_fold_fwdiff = Jac_fold_fdMA(Bd2Vec(foldpt))
    res_fd =  J_fold_fwdiff \ rhs

    # test against analytical jacobian, compare to ForwardDiff
    # The main error comes from the borders which are evaluated by finite differences in the functional
    𝐏𝐛 = BK.FoldMAProblem(BK.re_make(foldpb; params = par_chan), BK.MinAugMatrixBased(), Bd2Vec(foldpt), (@optic _.β), nothing, nothing)
    BK.has_adjoint(𝐏𝐛)
    BK.is_symmetric(𝐏𝐛)
    BK.residual!(𝐏𝐛, zero(Bd2Vec(foldpt)) ,Bd2Vec(foldpt), par_chan)
    J_ana = BK.jacobian(𝐏𝐛, Bd2Vec(foldpt), par_chan)
    @assert J_ana isa Matrix

    # test that the jacobian Matrix for the Fold problem is correct
    @test norminf(J_ana[1:end-1, 1:end-1] - J_fold_fwdiff[1:end-1, 1:end-1]) == 0
    @test norminf(J_ana - J_fold_fwdiff) < 1e-5

    ###
    Jac_fold_MA(u0, p, pb::BK.FoldMinimallyAugmentedFormulation) = BK.MAJacobian(u0, p, pb)
    res_explicit = BK.FoldLinearSolverMinAug()(Jac_fold_MA(foldpt, par_chan, foldpb), Vec2Bd(rhs))

    # we test the expression for σp
    σp_fd = J_fold_fwdiff[end, end]
    σp_fd_ana = J_ana[end, end]
    @test σp_fd ≈ σp_fd_ana atol = 1e-5

    # we test the expression for σx
    σx_fd = J_fold_fwdiff[end, 1:end-1]
    σx_ana = J_ana[end, 1:end-1]
    @test σx_fd ≈ σx_ana rtol = 1e-2

    σx_fd - σx_ana |> norminf
    J_ana[1:end-1, 1:end-1] - J_fold_fwdiff[1:end-1, 1:end-1] |> norminf

    # check our solution of the bordered problem
    res_exp = J_ana \ rhs
    @test norm(res_exp - Bd2Vec(res_explicit[1]), Inf64) < 1e-10

    # test the symmetric case
    @reset foldpb.prob_vf.VF.isSymmetric = true
    𝐏𝐛 = BK.FoldMAProblem(BK.re_make(foldpb; params = par_chan), BK.MinAugMatrixBased(), Bd2Vec(foldpt), (@optic _.β), nothing, nothing)
    rhs = rand(n+1)
    Jac_fold_fdMA(u0) = ForwardDiff.jacobian( u -> foldpbVec(u, par_chan), u0)
    J_fold_fwdiff = Jac_fold_fdMA(Bd2Vec(foldpt))
    res_fd =  J_fold_fwdiff \ rhs

    jacFoldSolver = BK.FoldLinearSolverMinAug()
    J_ana = BK.jacobian(𝐏𝐛, Bd2Vec(foldpt), par_chan)
    res_explicit = jacFoldSolver(Jac_fold_MA(foldpt, par_chan, foldpb), Vec2Bd(rhs))

    Jac_fold_MA(foldpt, 0.01, foldpb).params

    # test whether the Jacobian Matrix for the Fold problem is correct
    @test J_ana[1:end-1, 1:end-1] - J_fold_fwdiff[1:end-1, 1:end-1] |> norminf == 0

    # we test the expression for σp
    σp_fd = J_fold_fwdiff[end,end]
    σp_fd_ana = J_ana[end,end]
    @test σp_fd ≈ σp_fd_ana atol = 1e-5

    # we test the expression for σx
    σx_fd = J_fold_fwdiff[end,1:end-1]
    σx_ana = J_ana[end, 1:end-1]
    @test σx_fd ≈ σx_ana rtol = 1e-2
    @test σx_fd ≈ σx_ana atol = 1e-4

    # check our solution of the bordered problem
    res_exp = J_ana \ rhs
    @test norm(res_exp - Bd2Vec(res_explicit[1]), Inf64) < 1e-10
end

@testset "Fold Jacobian with reused storage (#377)" begin
    # For F(x, α) = α(1+x) - x² and bordered vectors a=b=1, σ=-∂F/∂x.
    F(x, p) = [p.α * (1 + x[1]) - x[1]^2]
    params = (α = 0.0, β = 0.0)
    for sparse in (false, true), reuse in (false, true), (symmetric, explicit_adjoint) in ((false, false), (true, false), (false, true))
        make_matrix(x) = sparse ? BK.SPA.sparse(reshape([x], 1, 1)) : reshape([x], 1, 1)
        buffer = make_matrix(1.0)
        J = reuse ? ((x,p) -> (buffer[1,1] = p.α - 2x[1]; buffer)) : ((x,p) -> make_matrix(p.α - 2x[1]))
        Jᵗ = explicit_adjoint ? ((x,p) -> transpose(J(x,p))) : nothing
        prob = BK.BifurcationProblem(F, [0.0], params, (@optic _.α);
                    J, Jᵗ, delta = 1e-5, issymmetric = symmetric)
        foldpb = BK.FoldMinimallyAugmentedFormulation(prob, [1.0], [1.0], BK.DefaultLS(), BK.MatrixBLS(); usehessian = false)
        maprob = BK.FoldMAProblem(foldpb, BK.MinAugMatrixBased(), [0.0, 0.0], (@optic _.β), nothing, nothing)
        for X in ([0.0, 0.0], [0.2, 0.1])
            x, α = X
            expected = [α-2x 1+x; 2.0 -1.0]
            @test BK.jacobian(maprob, X, params) ≈ expected atol = 1e-9
            rhs = [0.3, -0.7]
            dX, dσ, _, _ = BK.foldMALinearSolver([x], α, foldpb, params, [rhs[1]], rhs[2])
            @test vcat(dX, dσ) ≈ expected \ rhs atol = 1e-8
        end
    end

    # Keep the semantics and types of transposed and conjugate-transposed
    # matrices, without copying a matrix-free callable.
    A = ComplexF64[1+2im 3; 4im 5]
    At, Ah = transpose(A), adjoint(A)
    St, Sh = BK._fold_jacobian_snapshot(At), BK._fold_jacobian_snapshot(Ah)
    @test typeof(St) === typeof(At)
    @test typeof(Sh) === typeof(Ah)
    A[1,1] = 7
    @test St[1,1] == 1+2im
    @test Sh[1,1] == 1-2im
    op = identity
    @test BK._fold_jacobian_snapshot(op) === op
end
