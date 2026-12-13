# Copyright (c) 2026: Benoît Legat and contributors
#
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE.md file or at https://opensource.org/licenses/MIT.

module TestCUDASchur

using Test, LinearAlgebra, SparseArrays
import CUDA
import LowRankOpt as LRO

function test_schur()
    CUDA.allowscalar(false)
    C = [spdiagm(ones(2)), spdiagm(ones(3))]
    A = [copy(c) for c in C, _ in 1:3]
    A[1, 2] = sparse([0.0 0.5; 0.5 -1.0])
    A[1, 3] = zero(C[1])
    A[2, 2] = sparse([1, 3], [3, 1], [-1.0, -1.0], 3, 3)
    A[2, 3] = spdiagm([1.0, 0.0, 3.0])
    function workspace(d, B)
        model = LRO.Model(C, A, ones(3), d, B, [2, 3])
        return LRO.ArrayModelWorkspace(
            model,
            CUDA.CuArray;
            coefficient_type = CUDA.cuSPARSE.CuSparseMatrixCSC,
        )
    end
    w = workspace(spzeros(0), spzeros(3, 0))
    left = [[2.0 1; 1 4], [3.0 1 0; 1 2 -1; 0 -1 4]]
    right = [[4.0 -2; -2 5], [2.0 0 1; 0 1 0; 1 0 3]]
    cone(x) = LRO.ShapedConeVector(CUDA.zeros(Float64, 0), CUDA.CuArray.(x))
    L, R = cone(left), cone(right)
    H = CUDA.ones(Float64, 3, 3)
    function expected(i, r)
        return [dot(A[i, j], left[i] * A[i, k] * r[i]) for j in 1:3, k in 1:3]
    end
    @test LRO.schur_complement!(w, L, R, H) === H
    @test Array(H) ≈ expected(1, right) + expected(2, right)
    @test LRO.schur_complement!(w, L, H) === H
    @test Array(H) ≈ expected(1, left) + expected(2, left)
    @test_throws DimensionMismatch LRO.schur_complement!(
        w,
        L,
        R,
        similar(H, 2, 2),
    )
    mixed = workspace(sparsevec([1.0]), sparse(ones(3, 1)))
    @test_throws ArgumentError LRO.schur_complement!(mixed, L, R, H)
    return
end

@testset "Sparse GPU Schur complement" begin
    if CUDA.functional()
        test_schur()
    else
        @test_skip CUDA.functional()
    end
end

end
