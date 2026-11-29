function get_normal_form(prob::AbstractBifurcationProblem,
                        br::AbstractResult{ <: AbstractTwoParamPeriodicOrbitCont}, id_bif::Int ;
                        nev = 1,
                        verbose = false,
                        ζs = nothing,
                        lens = getlens(br),
                        Teigvec = _getvectortype(br),
                        scaleζ = norm,
                        autodiff = false,
                        δ = getdelta(prob),
                        bls = MatrixBLS(),
                        bls_adjoint = bls,
                        prm = Val(false),
                        k...
                    )
    bifpt = br.specialpoint[id_bif]
    if (bifpt.type in (:endpoint,)) || ~(bifpt.type in (:cusp, :R1, :R2, :R3, :R4, :gpd, :ch, :foldNS, :foldpd, :foldFlip, :pdNS, :nsns))
        error("Normal form for $(bifpt.type) not implemented")
    end

    # parameters for normal form
    kwargs_nf = (;nev, verbose, lens, Teigvec, scaleζ)

    if bifpt.type == :R1
        return R1_normal_form(prob, br, id_bif; kwargs_nf..., autodiff)
    elseif bifpt.type == :R2
        return R2_normal_form(prob, br, id_bif; kwargs_nf..., autodiff)
    elseif bifpt.type == :R3
        return R3_normal_form(prob, br, id_bif; kwargs_nf..., autodiff)
    elseif bifpt.type == :R4
        return R4_normal_form(prob, br, id_bif; kwargs_nf..., autodiff)
    elseif bifpt.type == :gpd
        return GPD_normal_form(prob, br, id_bif; kwargs_nf..., autodiff)
    elseif bifpt.type == :cusp
        return CuspPO_normal_form(prob, br, id_bif; kwargs_nf..., autodiff)
    elseif bifpt.type == :ch
        return ChencinerPO_normal_form(prob, br, id_bif; kwargs_nf..., autodiff)
    end
    error("Normal form for $(bifpt.type) not yet implemented.")
end

for (op, nfop) in ((:CuspPO, :CuspPO), (:R1PO, :R1), (:R2PO, :R2), (:R3PO, :R3), (:R4PO, :R4), (:GPDPO, :GPD), (:FoldNSPO, :FoldNS), (:FoldPDPO, :FoldPD), (:PDNSPO, :PDNS), (:NSNSPO, :NSNS), (:ChencinerPO, :ChencinerPO))
    @eval begin
        function $(Symbol(nfop, :_normal_form))(𝐏𝐛::AbstractMABifurcationProblem, 
                                br, ind_bif;
                                kwargs_nf...)
            𝐌𝐚 = get_formulation(𝐏𝐛)
            powrap = get_wrap_po(𝐌𝐚)
            (; x0, parbif, saved) = get_bif_point_codim2(br, ind_bif)
            restore_problem!(powrap, saved, parbif)
            period = getperiod(powrap, x0, parbif)
            $op(x0, period, parbif, get_lenses(br), nothing, nothing, nothing, powrap, false)
        end
    end
end
end