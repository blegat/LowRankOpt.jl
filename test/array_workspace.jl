# Copyright (c) 2026: Benoît Legat and contributors
#
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE.md file or at https://opensource.org/licenses/MIT.

module TestArrayWorkspace

using Test, SparseArrays, LinearAlgebra
import JLArrays as JL
import LowRankOpt as LRO
import NLPModels

# Test-only type piracy until JLArrays supports sparse mul! and its adjoint.
# Delegate just the product to SparseArrays with scalar indexing still disabled.
function LinearAlgebra.mul!(
    y::JL.JLVector,
    A::Union{JL.JLSparseMatrixCSC,Adjoint{<:Any,<:JL.JLSparseMatrixCSC}},
    x::JL.JLVector,
    α::Number,
    β::Number,
)
    M = A isa Adjoint ? SparseMatrixCSC(parent(A))' : SparseMatrixCSC(A)
    return copyto!(y, mul!(Array(y), M, Array(x), α, β))
end

function check_products(model, array_type, coefficient_type)
    w = LRO.ArrayModelWorkspace(model, array_type; coefficient_type)
    @test LRO.buffer_for_coefficients(w, LRO.ScalarIndex) isa coefficient_type
    @test eltype(w.coefficient_buffer) <: coefficient_type
    @test w.b isa array_type
    @test Array(w.b) == model.b
    @test LRO.num_scalars(w) == LRO.num_scalars(model)
    @test LRO.num_matrices(w) == LRO.num_matrices(model)
    T = eltype(model.b)
    x = collect(range(T(0.5); step = T(0.25), length = model.meta.nvar))
    v = collect(range(T(-1); step = T(0.5), length = model.meta.ncon))
    dx, dv = array_type(x), array_type(v)
    out, adj = similar(dv), similar(dx)
    @test LRO.cons!(w, dx, out) === out
    @test Array(out) ≈ NLPModels.cons(model, x)
    @test LRO.jprod!(w, dx, out) === out
    @test Array(out) ≈ NLPModels.jprod(model, x, x)
    @test LRO.jtprod!(w, dv, adj) === adj
    @test Array(adj) ≈ NLPModels.jtprod(model, x, v)
    @test dot(dx, adj) ≈ dot(out, dv)
    # Solvers can also keep each cone block in its own array.
    parts = LRO.ShapedConeVector(similar(dx, LRO.num_scalars(w)), similar.(w.C))
    @test LRO.ShapedConeVector{eltype(dx),eltype(parts.matrices)}(
        parts.scalars,
        parts.matrices,
    ).scalars === parts.scalars
    LRO.jprod!(w, dx, parts)
    @test Array(parts.scalars) == Array(out)[1:LRO.num_scalars(w)]
    flat = LRO.VectorizedConeVector(Array(out), model.dim)
    for i in LRO.matrix_indices(w)
        @test Array(parts[i]) == flat[i]
    end
    LRO.jtprod!(w, parts, adj)
    @test Array(adj) ≈ model.jacobian' * (model.jacobian * x)
    for i in LRO.matrix_indices(w)
        d = LRO.side_dimension(model, i)
        @test LRO.side_dimension(w, i) == d
        coefficients = LRO.buffer_for_coefficients(w, i)
        @test coefficients isa coefficient_type
        reference = hcat(
            [
                vec(Matrix(LRO.coefficient(model, j, i))) for j in eachindex(x)
            ]...,
        )
        @test nnz(coefficients) == count(!iszero, reference)
        @test SparseMatrixCSC(coefficients) == reference
        V = reshape(T.(1:(d^2)), d, d)
        matrix = array_type(V)
        LRO.jprod!(w, dx, matrix, i, T(2))
        @test vec(Array(matrix)) ≈ 2vec(V) - reference * x
        LRO.jtprod!(w, array_type(V), adj, i)
        @test Array(adj) ≈ -reference' * vec(V)
        copyto!(adj, dx)
        LRO.add_jtprod!(w, array_type(V), adj, i)
        @test Array(adj) ≈ x - reference' * vec(V)
    end
    return
end

function test_storage(array_type, coefficient_type)
    check(model) = check_products(model, array_type, coefficient_type)
    dims = [2, 3]
    b = [0.25, -2.0]
    C = [spdiagm(ones(d)) for d in dims]
    # Two components overlap on each block and include off-diagonal entries.
    A = [spdiagm(fill(Float64(j), d)) for d in dims, j in 1:2]
    F = [LRO.Factorization(collect(1.0:d), Float64(j)) for d in dims, j in 1:2]
    components = (LRO.BlockColumns(A), LRO.BlockColumns(F))
    d = sparsevec([3.0])
    B = sparse(reshape([1.0, -2.0], 2, 1))
    mixed = LRO.Model(C, components, b, d, B, dims; d_eq = 2d, C_eq = -B)
    check(mixed)
    check(LRO.Model(C, components, b, spzeros(0), spzeros(2, 0), dims))
    check(LRO.Model(C[1:0], (), b, d, B, Int[]))
    check(LRO.Model(C[1:0], (), b, spzeros(0), spzeros(2, 0), Int[]))
    LRO.append_second_order_constraints!(mixed, spzeros(2, 2), zeros(2), [2])
    @test_throws ArgumentError LRO.ArrayModelWorkspace(
        mixed,
        array_type;
        coefficient_type,
    )
    C32 = [spdiagm(ones(Float32, 2))]
    model32 = LRO.Model(
        C32,
        reshape(C32, 1, 1),
        Float32[2],
        spzeros(Float32, 0),
        spzeros(Float32, 1, 0),
        [2],
    )
    check(model32)
    return
end

@testset "Array model workspace" begin
    cone =
        LRO.ShapedConeVector{Float64,Matrix{Float64}}([1, 2], Matrix{Float64}[])
    @test cone.scalars == [1.0, 2.0]
    test_storage(Array, SparseMatrixCSC)
    # POCL kernels fail on i686 (JuliaGPU/GPUCompiler.jl#1085).
    if Sys.WORD_SIZE == 32
        @test_skip test_storage(JL.JLArray, JL.JLSparseMatrixCSC)
    else
        JL.allowscalar(false)
        test_storage(JL.JLArray, JL.JLSparseMatrixCSC)
    end
end

end
