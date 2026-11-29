abstract type AbstractCodim2BifurcationPointOfPO <: AbstractBifurcationPoint end

for op in (:CuspPO, :R1PO, :R2PO, :R3PO, :R4PO, :GPDPO, :FoldNSPO, :FoldPDPO, :PDNSPO, :NSNSPO, :ChencinerPO)
    @eval begin
        """
        $(TYPEDEF)

        Structure to hold the codim2 bifurcation of periodic orbits.

        # Internal fields
        $(TYPEDFIELDS)
        """
        mutable struct $op{Tprob, Tv, 𝒯, Tpar, Tlens, Tevr, Tevl, Tnf} <: AbstractCodim2BifurcationPointOfPO
            "Bifurcation point (periodic orbit)"
            po::Tv
            "Period"
            T::𝒯
            "Parameters used by the vector field."
            params::Tpar
            "Parameter axis used to compute the branch on which this cusp point was detected."
            lens::Tlens
            "Right eigenvector(s)"
            ζ::Tevr
            "Left eigenvector(s)"
            ζ★::Tevl
            "Normal form"
            nf::Tnf
            "Periodic orbit problem"
            prob::Tprob
            "Normal form computed using Poincaré return map"
            prm::Bool
        end
    end
end

function Base.show(io::IO, bp::AbstractCodim2BifurcationPointOfPO)
    lens1, lens2 = bp.lens
    p1 = _get(bp.params, lens1)
    p2 = _get(bp.params, lens2)
    type = typeof(bp).name.name
    if type == :GPDPO
        type = "Generalized Period-doubling"
    elseif type == :FoldNSPO
        type = "Fold-Neimark-Sacker"
    elseif type == :FoldPDPO
        type = "Fold-Period-doubling"
    elseif type == :PDNSPO
        type = "Period-doubling / Neimark-Sacker"
    elseif type == :NSNSPO
        type = "Double Neimark-Sacker"
    elseif type == :CuspPO
        type = "Cusp"
    end
    printstyled(io, "$type", color=:cyan, bold = true)
    println(io, " bifurcation point of periodic orbit ")
    println(io, "├─ ", get_lens_symbol(lens1, lens2)," ≈ ($p1, $p2)")
    println(io, "├─ Period = ", abs(bp.T))
    println(io, "└─ Problem : ", typeof(bp.prob).name.name)
end

function Base.show(io::IO, bp::R1PO)
    lens1, lens2 = bp.lens
    p1 = _get(bp.params, lens1)
    p2 = _get(bp.params, lens2)
    type = typeof(bp).name.name
    printstyled(io, "R1", color=:cyan, bold = true)
    println(io, " bifurcation point of periodic orbit ")
    println(io, "├─ ", get_lens_symbol(lens1, lens2)," ≈ ($p1, $p2)")
    println(io, "├─ Period = ", abs(bp.T))
    if ~isnothing(bp.nf)
        if bp.prm
            println(io, "├─ Normal form (Poincaré return map):")
            println(io, "├       x ─▶ x + y")
            println(io, "├       y ─▶ y + μ₁ + μ₂⋅x + a⋅x² + b⋅x⋅y")
            (; a, b) = bp.nf
            println(io, "├─── a = ", a)
            println(io, "├─── b = ", b)
            if haskey(bp.nf, :α)
                println(io, "├─── μ₁ = α₁⋅δp₁ + α₂⋅δp₂,  (α₁, α₂) = ", bp.nf.α)
                println(io, "├─── μ₂ = β₁⋅δp₁ + β₂⋅δp₂,  (β₁, β₂) = ", bp.nf.β)
            else
                println(io, "├─── β = β₁⋅δp₁ + β₂⋅δp₂,  (β₁, β₂) = ", bp.nf.β)
            end
            printstyled(io, "├─── NS curve on one side.\n", bold = true, color=:blue)
        else
            println(io, "├─ Normal form (Iooss):")
            println(io, "├       ∂ξ₁ = ξ₂")
            println(io, "├       ∂ξ₂ = α₁ + α₂⋅ξ₁ + a⋅ξ₁² + b⋅ξ₁ξ₂")
            println(io, "├─── a = ", bp.nf.a1)
            println(io, "├─── b = ", bp.nf.b1)
            println(io, "├─── a⋅b = ", bp.nf.a1*bp.nf.b1)
            printstyled(io, "├─── NS curve on one side.\n", bold = true, color=:blue)
        end
    end
    println(io, "└─ Problem : ", typeof(bp.prob).name.name)
end

function Base.show(io::IO, bp::R2PO)
    lens1, lens2 = bp.lens
    p1 = _get(bp.params, lens1)
    p2 = _get(bp.params, lens2)
    type = typeof(bp).name.name
    printstyled(io, "R2", color=:cyan, bold = true)
    println(io, " bifurcation point of periodic orbit ")
    println(io, "├─ ", get_lens_symbol(lens1, lens2)," ≈ ($p1, $p2)")
    println(io, "├─ Period = ", abs(bp.T))
    if ~isnothing(bp.nf)
        if bp.prm
            println(io, "├─ Normal form (Poincaré return map):")
            println(io, "├       x ─▶ -x + y")
            println(io, "├       y ─▶ μ₁⋅x + (-1+μ₂)⋅y + c⋅x³ + d⋅x²⋅y")
            println(io, "├─── c = ", bp.nf.c)
            println(io, "├─── d = ", bp.nf.d)
            println(io, "├─── μ₁ = μ₁₁⋅δp₁ + μ₁₂⋅δp₂,  (μ₁₁, μ₁₂) = ", bp.nf.μ1)
            println(io, "├─── μ₂ = μ₂₁⋅δp₁ + μ₂₂⋅δp₂,  (μ₂₁, μ₂₂) = ", bp.nf.μ2)
            if bp.nf.c < 0
                printstyled(io, "├─── NS curves on both sides.\n", bold = true, color=:blue)
            else
                printstyled(io, "├─── NS curve on one side.\n", bold = true, color=:blue)
            end
        else
            println(io, "├─ Normal form (Iooss):")
            println(io, "├       ∂ξ₁ = ξ₂")
            println(io, "├       ∂ξ₂ = α₁⋅ξ₁ + α₂⋅ξ₂ + a⋅ξ₁³ + b⋅ξ₁²ξ₂")
            println(io, "├─── a = ", bp.nf.a)
            println(io, "├─── b = ", bp.nf.b)
            if bp.nf.a < 0
                printstyled(io, "├─── NS curves on both sides.\n", bold = true, color=:blue)
            else
                printstyled(io, "├─── NS curve on one side.\n", bold = true, color=:blue)
            end
        end
    end
    println(io, "└─ Problem : ", typeof(bp.prob).name.name)
end

function Base.show(io::IO, bp::R3PO)
    lens1, lens2 = bp.lens
    p1 = _get(bp.params, lens1)
    p2 = _get(bp.params, lens2)
    type = typeof(bp).name.name
    printstyled(io, "R3", color=:cyan, bold = true)
    println(io, " bifurcation point of periodic orbit ")
    println(io, "├─ ", get_lens_symbol(lens1, lens2)," ≈ ($p1, $p2)")
    println(io, "├─ Period = ", abs(bp.T))
    if ~isnothing(bp.nf) && bp.prm
        println(io, "├─ Normal form (Poincaré return map):")
        μ = exp(2im * π / 3)
        coef = real(μ^2 * bp.nf.c / (bp.nf.b * conj(bp.nf.b)) - 1) / 3
        C02 = imag(μ^2 * bp.nf.c / (bp.nf.b * conj(bp.nf.b)) - 1) / 3
        println(io, "├       z ─▶ e^{2iπ/3}⋅z + b⋅z̄² + c⋅z⋅|z|²")
        println(io, "├─── b = ", bp.nf.b)
        println(io, "├─── c = ", bp.nf.c)
        println(io, "├─── θ  = ", coef)
        println(io, "├─── θ2 = ", C02)
        println(io, "├─── detuning θ = θ₁⋅δp₁ + θ₂⋅δp₂,  (θ₁, θ₂) = ", bp.nf.θ)
        println(io, "├─── radial r = r₁⋅δp₁ + r₂⋅δp₂,  (r₁, r₂) = ", bp.nf.r)
        printstyled(io, "├─── NS curves on both sides.\n", bold = true, color=:blue)
    end
    println(io, "└─ Problem : ", typeof(bp.prob).name.name)
end

function Base.show(io::IO, bp::R4PO)
    lens1, lens2 = bp.lens
    p1 = _get(bp.params, lens1)
    p2 = _get(bp.params, lens2)
    type = typeof(bp).name.name
    printstyled(io, "R4", color=:cyan, bold = true)
    println(io, " bifurcation point of periodic orbit ")
    println(io, "├─ ", get_lens_symbol(lens1, lens2)," ≈ ($p1, $p2)")
    println(io, "├─ Period = ", abs(bp.T))
    if ~isnothing(bp.nf) && bp.prm
        println(io, "├─ Normal form (Poincaré return map):")
        println(io, "├       z ─▶ i⋅z + c⋅z⋅|z|² + d⋅z̄³")
        println(io, "├─── c = ", bp.nf.c)
        println(io, "├─── d = ", bp.nf.d)
        println(io, "├─── A  = -i⋅c/|d| = ", -im * bp.nf.c / abs(bp.nf.d))
        println(io, "├─── detuning θ = θ₁⋅δp₁ + θ₂⋅δp₂,  (θ₁, θ₂) = ", bp.nf.θ)
        println(io, "├─── radial r = r₁⋅δp₁ + r₂⋅δp₂,  (r₁, r₂) = ", bp.nf.r)
    end
    println(io, "└─ Problem : ", typeof(bp.prob).name.name)
end

function Base.show(io::IO, bp::GPDPO)
    lens1, lens2 = bp.lens
    p1 = _get(bp.params, lens1)
    p2 = _get(bp.params, lens2)
    type = typeof(bp).name.name
    printstyled(io, "GDP", color=:cyan, bold = true)
    println(io, " bifurcation point of periodic orbit ")
    println(io, "├─ ", get_lens_symbol(lens1, lens2)," ≈ ($p1, $p2)")
    println(io, "├─ Period = ", abs(bp.T))
    if ~isnothing(bp.nf) && bp.prm
        println(io, "├─ Normal form (Poincaré return map):")
        println(io, "├       x ─▶ -x + β⋅x + b⋅x³ + c⋅x⁵")
        println(io, "├─── b = ", bp.nf.b)
        println(io, "├─── c = ", bp.nf.c)
        println(io, "├─── β = β₁⋅δp₁ + β₂⋅δp₂,  (β₁, β₂) = ", bp.nf.β)
    end
    println(io, "└─ Problem : ", typeof(bp.prob).name.name)
end

function Base.show(io::IO, bp::FoldPDPO)
    lens1, lens2 = bp.lens
    p1 = _get(bp.params, lens1)
    p2 = _get(bp.params, lens2)
    type = typeof(bp).name.name
    printstyled(io, "Fold-PD", color=:cyan, bold = true)
    println(io, " bifurcation point of periodic orbit ")
    println(io, "├─ ", get_lens_symbol(lens1, lens2)," ≈ ($p1, $p2)")
    println(io, "├─ Period = ", abs(bp.T))
    if ~isnothing(bp.nf) && bp.prm
        println(io, "├─ Normal form (Poincaré return map):")
        println(io, "├       x ─▶ μ₁ + (1+μ₂)⋅x + a0/2⋅x² + b0/2⋅y² + c0/6⋅x³ + d0/2⋅x⋅y²")
        println(io, "├       y ─▶ -y + x⋅y")
        a0, b0, c0, d0 = bp.nf.a0, bp.nf.b0, bp.nf.c0, bp.nf.d0
        println(io, "├─── a0 = ", a0)
        println(io, "├─── b0 = ", b0)
        println(io, "├─── c0 = ", c0)
        println(io, "├─── d0 = ", d0)
        println(io, "├─── CNS = ", b0 * c0 / 3 - a0 * (a0 * b0 / 2 + 3 * b0 + d0))
        println(io, "├─── μ₁ = μ₁₁⋅δp₁ + μ₁₂⋅δp₂,  (μ₁₁, μ₁₂) = ", bp.nf.μ1)
        println(io, "├─── μ₂ = μ₂₁⋅δp₁ + μ₂₂⋅δp₂,  (μ₂₁, μ₂₂) = ", bp.nf.μ2)
    end
    println(io, "└─ Problem : ", typeof(bp.prob).name.name)
end

function Base.show(io::IO, bp::FoldNSPO)
    lens1, lens2 = bp.lens
    p1 = _get(bp.params, lens1)
    p2 = _get(bp.params, lens2)
    printstyled(io, "Fold-NS", color=:cyan, bold = true)
    println(io, " bifurcation point of periodic orbit ")
    println(io, "├─ ", get_lens_symbol(lens1, lens2)," ≈ ($p1, $p2)")
    println(io, "├─ Period = ", abs(bp.T))
    if ~isnothing(bp.nf)
        if haskey(bp.nf, :θ)
            println(io, "├─ Normal form (Poincaré return map):")
            println(io, "├       x ─▶ x + β₁ + a⋅x² + b⋅|z|² + c⋅x³")
            println(io, "├       z ─▶ e^{iθ}⋅z⋅(1 + β₂ + γ⋅x + δ⋅x²)")
            println(io, "├─── θ = ", bp.nf.θ)
        end
        if haskey(bp.nf, :s)
            println(io, "├─── s = ", bp.nf.s)
            println(io, "├─── a = ", bp.nf.a)
            println(io, "├─── b = ", bp.nf.b)
            println(io, "├─── c = ", bp.nf.c)
            println(io, "├─── β₁ = β₁₁⋅δp₁ + β₁₂⋅δp₂,  (β₁₁, β₁₂) = ", bp.nf.β1)
            println(io, "├─── β₂ = β₂₁⋅δp₁ + β₂₂⋅δp₂,  (β₂₁, β₂₂) = ", bp.nf.β2)
        end
    end
    println(io, "└─ Problem : ", typeof(bp.prob).name.name)
end

function Base.show(io::IO, bp::PDNSPO)
    lens1, lens2 = bp.lens
    p1 = _get(bp.params, lens1)
    p2 = _get(bp.params, lens2)
    printstyled(io, "PD-NS", color=:cyan, bold = true)
    println(io, " bifurcation point of periodic orbit ")
    println(io, "├─ ", get_lens_symbol(lens1, lens2)," ≈ ($p1, $p2)")
    println(io, "├─ Period = ", abs(bp.T))
    if ~isnothing(bp.nf)
        if haskey(bp.nf, :θ)
            println(io, "├─ Normal form (Poincaré return map):")
            println(io, "├       x ─▶ (-1+μ₁)⋅x + a⋅x³ + b⋅x⋅|z|²")
            println(io, "├       z ─▶ e^{iθ}⋅(1+μ₂)⋅z + c⋅x²⋅z + d⋅z⋅|z|²")
            println(io, "├─── θ = ", bp.nf.θ)
        end
        if haskey(bp.nf, :a)
            println(io, "├─── a = ", bp.nf.a)
            println(io, "├─── b = ", bp.nf.b)
            println(io, "├─── c = ", bp.nf.c)
            println(io, "├─── d = ", bp.nf.d)
            println(io, "├─── μ₁ = μ₁₁⋅δp₁ + μ₁₂⋅δp₂,  (μ₁₁, μ₁₂) = ", bp.nf.μ1)
            println(io, "├─── μ₂ = μ₂₁⋅δp₁ + μ₂₂⋅δp₂,  (μ₂₁, μ₂₂) = ", bp.nf.μ2)
        end
    end
    println(io, "└─ Problem : ", typeof(bp.prob).name.name)
end

function Base.show(io::IO, bp::NSNSPO)
    lens1, lens2 = bp.lens
    p1 = _get(bp.params, lens1)
    p2 = _get(bp.params, lens2)
    printstyled(io, "Double Neimark-Sacker", color=:cyan, bold = true)
    println(io, " bifurcation point of periodic orbit ")
    println(io, "├─ ", get_lens_symbol(lens1, lens2)," ≈ ($p1, $p2)")
    println(io, "├─ Period = ", abs(bp.T))
    if ~isnothing(bp.nf)
        println(io, "├─ Normal form (Poincaré return map):")
        println(io, "├       z₁ ─▶ e^{iθ₁}⋅z₁⋅(...)")
        println(io, "├       z₂ ─▶ e^{iθ₂}⋅z₂⋅(...)")
        println(io, "├─── θ₁ = ", bp.nf.θ1)
        println(io, "├─── θ₂ = ", bp.nf.θ2)
        println(io, "├─── λ₁ = ", bp.nf.λ1)
        println(io, "├─── λ₂ = ", bp.nf.λ2)
    end
    println(io, "└─ Problem : ", typeof(bp.prob).name.name)
end
