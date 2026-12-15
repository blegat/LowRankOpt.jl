# Copyright (c) 2026: Benoît Legat and contributors
#
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE.md file or at https://opensource.org/licenses/MIT.

module LowRankOptGPUArraysExt

using KernelAbstractions
import GPUArrays
import LowRankOpt as LRO
import SparseArrays as SA

const SparseWorkspace =
    LRO.ArrayModelWorkspace{<:Any,<:Any,<:GPUArrays.AbstractGPUSparseMatrixCSC}

# One thread per pair of coefficient columns. For a theta edge each
# column has just two entries, so the inner product needs four terms.
@kernel function schur_kernel!(H, pointers, rows, values, L, R, n)
    i, j = @index(Global, NTuple)
    if j <= i
        acc = zero(eltype(H))
        @inbounds for p in pointers[i]:(pointers[i+1]-1)
            c, r = divrem(rows[p] - one(n), n)
            for q in pointers[j]:(pointers[j+1]-1)
                b, a = divrem(rows[q] - one(n), n)
                acc += values[p] * values[q] * L[r+1, a+1] * R[c+1, b+1]
            end
        end
        @inbounds H[i, j] += acc
        if i != j
            @inbounds H[j, i] += acc
        end
    end
end

function LRO.add_schur_complement!(
    w::SparseWorkspace,
    i::LRO.MatrixIndex,
    L::GPUArrays.AbstractGPUMatrix,
    R::GPUArrays.AbstractGPUMatrix,
    H::GPUArrays.AbstractGPUMatrix,
)
    A = LRO.buffer_for_coefficients(w, i)
    n = LRO.side_dimension(w, i)
    m = size(A, 2)
    if size(H) != (m, m) || size(L) != (n, n) || size(R) != (n, n)
        throw(DimensionMismatch("Invalid Schur complement dimensions."))
    end
    if m > 0
        kernel! = schur_kernel!(KernelAbstractions.get_backend(H), (16, 16))
        kernel!(
            H,
            SA.getcolptr(A),
            SA.rowvals(A),
            SA.nonzeros(A),
            L,
            R,
            SA.indtype(A)(n);
            ndrange = size(H),
        )
    end
    return H
end

function LRO.schur_complement!(
    w::SparseWorkspace,
    L,
    R,
    H::GPUArrays.AbstractGPUMatrix,
)
    if LRO.num_scalars(w) > 0
        throw(ArgumentError("GPU Schur assembly requires PSD blocks only."))
    end
    fill!(H, zero(eltype(H)))
    for i in LRO.matrix_indices(w)
        LRO.add_schur_complement!(w, i, L[i], R[i], H)
    end
    return H
end

function LRO.schur_complement!(
    w::SparseWorkspace,
    W,
    H::GPUArrays.AbstractGPUMatrix,
)
    return LRO.schur_complement!(w, W, W, H)
end

end
