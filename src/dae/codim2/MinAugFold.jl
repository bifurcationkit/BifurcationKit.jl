function compute_eigenvalues(eigsolver::FoldEig, 
                             iter::ContIterable{FoldCont, Tprob},
                             state,
                             u0,
                             par,
                             nev = getcontparams(iter).nev; 
                             kwargs...) where {Tprob <: FoldMAProblem{ <: FoldMinimallyAugmentedFormulation{ <: DAEMassBifProblem}}}
    𝐏𝐛 = getprob(iter)
    𝐅 = get_formulation(𝐏𝐛)
    # the mass matrix is evaluated at the physical (non bordered) solution and full parameters,
    # consistently with the `update!` methods of the Fold MA formulation
    M = getmassmatrix(𝐅.prob_vf, getvec(getx(state), 𝐅), par)
    J = jacobian(𝐏𝐛, u0, par)
    return eigsolver(J, M, nev; kwargs...)
end

@views function (eig::FoldEig{Tp, <: EigenDAE})(Jma::AbstractMatrix, Mass, nev; k...) where {Tp}
    return eig.eigsolver(Jma[begin:end-1, begin:end-1], Mass, nev; k...)
end

function (eig::FoldEig)(Jma::MAJacobian, Mass, nev; k...)
    𝐅 = Jma.prob
    newpar = set(Jma.params, getlens(𝐅), getp(Jma.x))
    J = jacobian(𝐅.prob_vf, getvec(Jma.x, 𝐅), newpar)
    return eig.eigsolver(J, Mass, nev; k...)
end