module TestScalarConeIndices

using Test, LinearAlgebra, SparseArrays
import LowRankOpt as LRO
import NLPModels

@testset "Nonnegative and zero rows of the scalar block" begin
    model = LRO.Model(
        [spdiagm([3.0, 4.0])],
        reshape([spdiagm([1.0, 2.0]), sparse([0.0 1; 1 0])], 1, 2),
        [-1.0, 2.0],
        sparse([2.0, 1.0]),
        sparse([1.0 0; -2.0 1]),
        [2];
        d_eq = sparsevec([-1.0]),
        C_eq = sparse(reshape([-1.0, -1.0], 2, 1)),
    )
    for dense_columns in (false, true)
        workspace = LRO.ModelWorkspace(model; schur = false, dense_columns)
        x, v = [0.2, 0.3], [-0.4, 0.7]
        constraints = NLPModels.cons(model, x)
        J = model.jacobian
        nonnegatives, zeros_rows = 1:2, 3:3
        for (S, rows) in (
            (LRO.NonnegativesIndex, nonnegatives),
            (LRO.ZerosIndex, zeros_rows),
        )
            result = zeros(length(rows))
            LRO.jprod!(workspace, v, result, S)
            @test result ≈ J[rows, :] * v
            multipliers = collect(1.0:length(rows))
            adjoint = zeros(2)
            LRO.jtprod!(workspace, multipliers, adjoint, S)
            @test adjoint ≈ J[rows, :]' * multipliers
            LRO.cons!(workspace, x, result, S)
            @test result ≈ constraints[rows]
            allocations = @allocated begin
                LRO.jprod!(workspace, v, result, S)
                LRO.jtprod!(workspace, multipliers, adjoint, S)
                LRO.cons!(workspace, x, result, S)
            end
            @test allocations == 0
        end
    end
end

end
