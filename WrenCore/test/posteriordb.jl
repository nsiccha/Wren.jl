module WrenPosteriorDBTests

@info "testing posteriordb.jl"

import DifferentiationInterface as DI
import ForwardDiff
using PosteriorDB: PosteriorDB
using StableRNGs
using Test
using WrenCore
using WrenDists: WrenDists

# Models that are too slow to test here. prideprejudice_paragraph-ldaK5 has ~15,500
# parameters, so a single ForwardDiff gradient takes over 30 seconds. It uses the same Wren
# model as prideprejudice_chapter-ldaK5, which is tested, just with different data.
const SKIPPED_MODELS = ("prideprejudice_paragraph-ldaK5",)

@testset "posteriordb.jl" begin
    @testset "$name" for name in setdiff(available_posteriordb_models(), SKIPPED_MODELS)
        model = posteriordb_model(name)
        @test isfinite(logjoint(model, parameters(model, StableRNG(468))))

        if name == "prideprejudice_chapter-ldaK5"
            # Under the Dirichlet(0.1) priors, Plaice's simplex transform can round entries
            # of a prior draw to zero (Wren.jl issue 202), where the density is infinite.
            # Start at the origin of the unconstrained vector: K - 1 = 4 coordinates for
            # each of the 61 documents and V - 1 = 1494 for each of the 5 topics.
            origin = FromValues(
                VarNamedTuple(
                    theta=TransformedValue(zeros(4 * 61), AsUnconstrainedVec()),
                    phi=TransformedValue(zeros(5 * 1494), AsUnconstrainedVec()),
                ),
            )
            vm = VecModel(model, DI.AutoForwardDiff(); latent_source=origin)
            v = zeros(vm.dimension)
        else
            vm = VecModel(model, DI.AutoForwardDiff())
            v = vector_parameters(vm, StableRNG(468))
        end
        @test length(v) == vm.dimension
        logp, grad = lp_and_grad(vm, v)
        @test isfinite(logp)
        @test length(grad) == length(v)
        @test all(isfinite, grad)
    end

    @test_throws ArgumentError posteriordb_model("not-a-posterior")
end

end # module WrenPosteriorDBTests
