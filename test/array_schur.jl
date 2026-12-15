# Copyright (c) 2026: Benoît Legat and contributors
#
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE.md file or at https://opensource.org/licenses/MIT.

module TestArraySchur

using Test, LinearAlgebra, SparseArrays
import JLArrays as JL
import LowRankOpt as LRO

function test_schur()
    JL.allowscalar(false)
    C = [spdiagm(ones(2)), spdiagm(ones(3))]
    # Cross the 16 × 16 workgroup boundary in both dimensions.
    m = 19
    A = [j * c for c in C, j in 1:m]
    A[1, 2] = sparse([0.0 0.5; 0.5 -1.0])
    A[1, 3] = zero(C[1])
    A[2, 2] = sparse([1, 3], [3, 1], [-1.0, -1.0], 3, 3)
    A[2, 3] = spdiagm([1.0, 0.0, 3.0])
    function workspace(d, B)
        model = LRO.Model(C, A, ones(m), d, B, [2, 3])
        return LRO.ArrayModelWorkspace(
            model,
            JL.JLArray;
            coefficient_type = JL.JLSparseMatrixCSC,
        )
    end
    w = workspace(spzeros(0), spzeros(m, 0))
    for i in LRO.matrix_indices(w)
        @test LRO.buffer_for_coefficients(w, i) isa JL.JLSparseMatrixCSC
    end
    left = [[2.0 1; 1 4], [3.0 1 0; 1 2 -1; 0 -1 4]]
    right = [[4.0 -2; -2 5], [2.0 0 1; 0 1 0; 1 0 3]]
    cone(x) = LRO.ShapedConeVector(JL.JLArray(Float64[]), JL.JLArray.(x))
    L, R = cone(left), cone(right)
    H = JL.JLArray(ones(m, m))
    @test_throws ErrorException H[1, 1]
    function expected(i, r)
        return [dot(A[i, j], left[i] * A[i, k] * r[i]) for j in 1:m, k in 1:m]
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
    mixed = workspace(sparsevec([1.0]), sparse(ones(m, 1)))
    @test_throws ArgumentError LRO.schur_complement!(mixed, L, R, H)
    return
end

@testset "Sparse GPU Schur complement" begin
    # POCL kernels fail on i686 (JuliaGPU/GPUCompiler.jl#1085).
    if Sys.WORD_SIZE == 32
        @test_skip test_schur()
    else
        test_schur()
    end
end

end
