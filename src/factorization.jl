# Copyright (c) 2024: Benoît Legat and contributors
#
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE.md file or at https://opensource.org/licenses/MIT.

abstract type AbstractFactorization{T,F} <: AbstractMatrix{T} end

function Base.size(m::AbstractFactorization)
    n = Int(size(left_factor(m), 1))
    return (n, n)
end

function Base.getindex(m::AbstractFactorization, i::Int, j::Int)
    left = left_factor(m)
    right = right_factor(m)
    return sum(
        (
            left[i, k] * m.scaling[k] * right[j, k]' for
            k in eachindex(m.scaling)
        );
        init = zero(eltype(m)),
    )
end

# Structural maximum rank
function max_rank(m::AbstractFactorization)
    return size(left_factor(m), 2)
end

"""
    struct Factorization{
        T,
        F<:Union{AbstractVector{T},AbstractMatrix{T}},
        D<:Union{T,AbstractVector{T}},
    } <: AbstractMatrix{T}
        factor::F
        scaling::D
    end

Matrix corresponding to `factor * Diagonal(diagonal) * factor'`.
If `factor` is a vector and `diagonal` is a scalar, this corresponds to
the matrix `diagonal * factor * factor'`.
If `factor` is a matrix and `diagonal` is a vector, this corresponds to
the matrix `factor * Diagonal(scaling) * factor'`.
"""
struct Factorization{
    T,
    F<:Union{AbstractVector{T},AbstractMatrix{T}},
    D<:Union{AbstractArray{T,0},AbstractVector{T}},
} <: AbstractFactorization{T,F}
    factor::F
    scaling::D
    function Factorization{T,F,S}(
        factor::AbstractMatrix{T},
        scaling::AbstractVector{T},
    ) where {T,F<:AbstractMatrix{T},S<:AbstractVector{T}}
        if length(scaling) != size(factor, 2)
            error(
                "Length `$(length(scaling))` of diagonal does not match number of columns `$(size(factor, 2))` of factor",
            )
        end
        return new{T,F,S}(factor, scaling)
    end
    function Factorization{T,F,S}(
        factor::AbstractVector{T},
        scaling::AbstractArray{T,0},
    ) where {T,F<:AbstractVector{T},S<:AbstractArray{T,0}}
        return new{T,F,S}(factor, scaling)
    end
end

function Factorization(
    factor::AbstractMatrix{T},
    scaling::AbstractVector{T},
) where {T}
    return Factorization{T,typeof(factor),typeof(scaling)}(factor, scaling)
end

function Factorization(
    factor::AbstractVector{T},
    scaling::AbstractArray{T,0},
) where {T}
    return Factorization{T,typeof(factor),typeof(scaling)}(factor, scaling)
end

function Factorization(factor::AbstractVector{T}, scaling::T) where {T}
    return Factorization(factor, fill(scaling, tuple()))
end

mul_scaling(m::Factorization, coef) = Factorization(m.factor, m.scaling * coef)

left_factor(m::Factorization) = m.factor
right_factor(m::Factorization) = m.factor

# Preserve factor sparsity instead of visiting every entry of the matrix.
function SparseArrays.sparse(A::Factorization{T,<:AbstractVector}) where {T}
    U = SparseArrays.sparse(A.factor)
    return SparseArrays.dropzeros!((U * only(A.scaling)) * U')
end

function SparseArrays.sparse(A::Factorization{T,<:AbstractMatrix}) where {T}
    U = SparseArrays.sparse(A.factor)
    return SparseArrays.dropzeros!((U * LinearAlgebra.Diagonal(A.scaling)) * U')
end

function Base.promote_rule(
    ::Type{Factorization{T,M,S1}},
    ::Type{Factorization{T,V,S2}},
) where {T,M<:AbstractMatrix{T},V<:AbstractVector{T},S1,S2}
    return Factorization{T,M,S1}
end

function Base.convert(
    ::Type{Factorization{T,F,V}},
    f::Factorization{S,<:AbstractVector{S},<:AbstractArray{S,0}},
) where {T,S,F<:AbstractMatrix{T},V<:AbstractVector{T}}
    return Factorization{T,F,V}(
        reshape(f.factor, length(f.factor), 1),
        reshape(f.scaling, 1),
    )
end

function Base.convert(
    ::Type{<:Factorization{T,F,V}},
    f::Factorization{S,<:AbstractMatrix{S},<:AbstractVector{S}},
) where {T,S,F<:AbstractVector{T},V<:AbstractArray{T,0}}
    return Factorization{T,F,V}(
        reshape(f.factor, size(f.factor, 1)),
        reshape(f.scaling, tuple()),
    )
end

function MOI.Bridges.Constraint.conversion_cost(
    ::Type{<:Factorization{T,<:AbstractMatrix{T},<:AbstractVector{T}}},
    ::Type{<:Factorization{T,<:AbstractVector{T},<:AbstractArray{T,0}}},
) where {T}
    return 1.0
end

function MOI.Bridges.Constraint.conversion_cost(
    ::Type{<:AbstractMatrix},
    ::Type{<:AbstractMatrix},
)
    return Inf
end

function _add_by_cat(a::Factorization, b::Factorization)
    return Factorization([a.factor b.factor], [a.scaling; b.scaling])
end

# Solvers are recommented to use this constant instead of hardcoding this
# `FillArrays` type so that the solver does not have to explicitly `import`
# `FillArrays` nor explicitly add it to its dependency so that it remains
# a detail that's internal to LowRankOpt that we can easily change later
# The rest of the code of LowRankOpt should also use these two constants
# and not `FillArrays` directly.

import FillArrays

const One{T} = FillArrays.Ones{T,0,Tuple{}}
const Ones{T} = FillArrays.Ones{T,1,Tuple{Base.OneTo{Int}}}

function positive_semidefinite_factorization(
    factor::AbstractVector{T},
) where {T}
    return Factorization(factor, One{T}(tuple()))
end

function positive_semidefinite_factorization(
    factor::AbstractMatrix{T},
) where {T}
    return Factorization(factor, Ones{T}(Base.OneTo(size(factor, 2))))
end

"""
    one_hot(::Type{T}, i::Integer, d::Integer) where {T}

Return the vector `eᵢ` of length `d` as a `FillArrays.OneElement` so that
`positive_semidefinite_factorization(one_hot(T, i, d))` is the matrix
`eᵢ eᵢ'` whose only nonzero is the diagonal entry `(i, i)`.

## Explicit structure

The structure of the constraints of an LMI is given explicitly by the
types of the matrices of the `LinearCombinationInSet` set. If all the
matrices of a PSD block are rank-one with a `one_hot` factor, i.e., each
constraint only involves one diagonal entry of `X`, the Schur complement
of this block is the Hadamard product
`H[j, k] = wⱼ wₖ L[iⱼ, iₖ] R[iⱼ, iₖ]`, which needs no matrix product.
This is the case for instance of the MAX-CUT constraints `Xᵢᵢ = 1`.
Giving these matrices as a `MOI.VectorAffineFunction` in
`MOI.PositiveSemidefiniteConeTriangle` instead uses the generic sparse
representation, unless they are detected by the `"detect_one_hot"`
option of `LowRankOpt.Optimizer`, which is `true` by default. Similarly,
the rank-one matrices of the other constraints are detected by the
`"detect_rank_one"` option, which is also `true` by default.

The constraints are currently given one by one. Ideally, the group of
constraints, e.g., `Xᵢᵢ = 1` for `i in Base.OneTo(d)`, would be given at
once with GenOpt. The structure would then be given explicitly as well,
including the fact that the indices form a `Base.OneTo` which allows
contiguous views. This is currently detected from the indices.
"""
function one_hot(::Type{T}, i::Integer, d::Integer) where {T}
    return FillArrays.OneElement(one(T), Int(i), Int(d))
end

# A uniform rank-one type lets detected coefficients share a concrete
# BlockColumns component without widening another component's element type.
const _SparseRankOne{T} =
    Factorization{T,SparseArrays.SparseVector{T,Int64},Array{T,0}}

function _sparse_rank_one(factor::SparseArrays.SparseVector{T}, s::T) where {T}
    return Factorization(
        SparseArrays.SparseVector{T,Int64}(factor),
        s,
    )::_SparseRankOne{T}
end

"""
    rank_one(A::AbstractMatrix{T}; atol = 0, rtol = √eps)

If the symmetric matrix `A` is rank one (or zero), return an equivalent
[`Factorization`](@ref) `s * b * b'`; otherwise return `nothing`. The zero
matrix maps to a zero-scaling factorization so that an array mixing zeros and
rank-one matrices can still be converted uniformly (see [`detect_rank_one`](@ref)).

No eigen/SVD is used: if `A = s b b'` then for any `p` with `A[p,p] ≠ 0`,
column `p` is `A[:,p] = (s b_p) b`, so `b ∝ A[:,p]` and
`A = A[:,p] A[:,p]' / A[p,p]`. We pick such a pivot `p` and verify the identity.
"""
function rank_one end

function rank_one(
    A::SparseArrays.SparseMatrixCSC{T};
    atol = zero(real(T)),
    rtol = sqrt(eps(real(float(T)))),
) where {T}
    n = LinearAlgebra.checksquare(A)
    if iszero(A)
        return _sparse_rank_one(SparseArrays.spzeros(T, n), zero(T))
    end
    p = findfirst(j -> !iszero(A[j, j]), 1:n)
    isnothing(p) && return nothing # nonzero but zero diagonal ⇒ not rank one
    u = A[:, p]
    s = inv(A[p, p])
    ui, uv = SparseArrays.findnz(u)
    # A rank-one `s u u'` has exactly `length(ui)^2` nonzeros, all on `ui × ui`.
    SparseArrays.nnz(A) == length(ui)^2 || return nothing
    for a in eachindex(ui), b in eachindex(ui)
        if !isapprox(A[ui[a], ui[b]], s * uv[a] * uv[b]; atol, rtol)
            return nothing
        end
    end
    return _sparse_rank_one(u, s)
end

function rank_one(A::FillArrays.Zeros{T}; kws...) where {T}
    n = LinearAlgebra.checksquare(A)
    return _sparse_rank_one(SparseArrays.spzeros(T, n), zero(T))
end

# Already rank one (vector factor): just coerce to the uniform sparse type.
function rank_one(
    A::Factorization{T,<:AbstractVector{T},<:AbstractArray{T,0}};
    kws...,
) where {T}
    return _sparse_rank_one(SparseArrays.sparse(A.factor), only(A.scaling))
end

rank_one(::AbstractMatrix; kws...) = nothing

"""
    detect_rank_one(A::AbstractMatrix{<:AbstractMatrix}; kws...)

Convert entries recognized by [`rank_one`](@ref), keeping other matrix
representations. Return a tuple of [`BlockColumns`](@ref) components grouped
by concrete matrix type. A PSD block missing from one component contributes
zero there; components may overlap and their contributions are summed.
Return `nothing` if no entries are convertible or the array is empty.
"""
function detect_rank_one(
    A::AbstractMatrix{<:AbstractMatrix{T}};
    kws...,
) where {T}
    isempty(A) && return nothing
    changed = false
    converted = map(A) do coefficient
        # Keep `Zeros` so that `_matrix_components` stores them as such
        coefficient isa FillArrays.Zeros && return coefficient
        factor = rank_one(coefficient; kws...)
        if isnothing(factor)
            return coefficient
        end
        changed = true
        return factor
    end
    return changed ? _matrix_components(converted) : nothing
end

struct AsymmetricFactorization{
    T,
    F<:Union{AbstractVector{T},AbstractMatrix{T}},
    D<:Union{AbstractArray{T,0},AbstractVector{T}},
} <: AbstractFactorization{T,F}
    left::F
    right::F
    scaling::D
    function AsymmetricFactorization{T,F,S}(
        left::AbstractMatrix{T},
        right::AbstractMatrix{T},
        scaling::AbstractVector{T},
    ) where {T,F<:AbstractMatrix{T},S<:AbstractVector{T}}
        if size(left) != size(right)
            error(
                "Size `$(size(left))` of left factor does not match size `$(size(right))` of right factor",
            )
        end
        if length(scaling) != size(left, 2)
            error(
                "Length `$(length(scaling))` of diagonal does not match number of columns `$(size(left, 2))` of factor",
            )
        end
        return new{T,F,S}(left, right, scaling)
    end
    function AsymmetricFactorization{T,F,S}(
        left::AbstractVector{T},
        right::AbstractVector{T},
        scaling::AbstractArray{T,0},
    ) where {T,F<:AbstractVector{T},S<:AbstractArray{T,0}}
        if length(left) != length(right)
            error(
                "Length `$(length(left))` of left factor does not match the length `$(length(right))` of right factor",
            )
        end
        return new{T,F,S}(left, right, scaling)
    end
end

function AsymmetricFactorization(
    left::AbstractMatrix{T},
    right::AbstractMatrix{T},
    scaling::AbstractVector{T},
) where {T}
    return AsymmetricFactorization{T,typeof(left),typeof(scaling)}(
        left,
        right,
        scaling,
    )
end

function AsymmetricFactorization(
    left::AbstractVector{T},
    right::AbstractVector{T},
    scaling::AbstractArray{T,0},
) where {T}
    return AsymmetricFactorization{T,typeof(left),typeof(scaling)}(
        left,
        right,
        scaling,
    )
end

left_factor(m::AsymmetricFactorization) = m.left
right_factor(m::AsymmetricFactorization) = m.right

"""
    symmetrize_factorization(L, R)

Factorization corresponding to the symmetrization `(L * R' + R * L') / 2` of `L * R'`.

Use a thin QR factorization of `[L R]` to reduce the eigenproblem to dimension
at most `2size(L, 2)`, without forming the full symmetrized matrix.

## Example

```jldoctest
julia> LowRankOpt.symmetrize_factorization([1, 0], [0, 1])
2×2 LowRankOpt.Factorization{Float64, Matrix{Float64}, Vector{Float64}}:
 0.0  0.5
 0.5  0.0
```
"""
function symmetrize_factorization(L, R)
    qr = LinearAlgebra.qr([L R])
    r = size(L, 2)
    left = qr.R[:, 1:r]
    right = qr.R[:, (r+1):end]
    sym = LinearAlgebra.Symmetric((left * right' + right * left') / 2)
    eigvals, factor = LinearAlgebra.eigen(sym)
    σ = sortperm(abs.(eigvals), rev = true)
    return Factorization(Matrix(qr.Q) * factor[:, σ], eigvals[σ])
end

struct TriangleVectorization{T,M<:AbstractMatrix{T}} <: AbstractVector{T}
    matrix::M
end

function Base.convert(
    ::Type{TriangleVectorization{T,M}},
    t::TriangleVectorization,
) where {T,M}
    return TriangleVectorization{T,M}(t.matrix)
end

function MOI.Bridges.Constraint.conversion_cost(
    ::Type{TriangleVectorization{T,M1}},
    ::Type{TriangleVectorization{T,M2}},
) where {T,M1,M2}
    return MOI.Bridges.Constraint.conversion_cost(M1, M2)
end

function Base.size(v::TriangleVectorization)
    n = size(v.matrix, 1)
    return (MOI.Utilities.trimap(n, n),)
end

function Base.getindex(v::TriangleVectorization, k::Int)
    return getindex(v.matrix, MOI.Utilities.inverse_trimap(k)...)
end

######## Dot product ########

# We don't want the fallback as it would be terribly slow,
# we prefer an error so that we can as a specialized method for this case
function _dot_error(a, b)
    return error(
        "`dot` is not implemented yet between `$(typeof(a))` and `$(typeof(b))`",
    )
end

function LinearAlgebra.dot(a::AbstractFactorization, b::AbstractFactorization)
    return _dot_error(a, b)
end
function LinearAlgebra.dot(a::AbstractFactorization, b::AbstractMatrix)
    return _dot_error(a, b)
end

_abs2!!(a) = abs2(a)

function _abs2!!(a::AbstractArray)
    for i in eachindex(a)
        a[i] = abs2(a[i])
    end
    return a
end

# Rank-one coefficients detected from ordinary matrices carry a 0-D Array
# scaling, unlike the unit FillArrays scalings used by PSD factorizations.
_lmul_diag!!(s::Array{<:Any,0}, value::Number) = s[] * value
_lmul_diag!!(s::Array{<:Any,0}, values) = LinearAlgebra.lmul!(s[], values)
_rmul_diag!!(value::Number, s::Array{<:Any,0}) = value * s[]
_rmul_diag!!(values, s::Array{<:Any,0}) = LinearAlgebra.rmul!(values, s[])

_lmul_diag!!(::FillArrays.Ones, VtU) = VtU
_rmul_diag!!(VtU, ::FillArrays.Ones) = VtU

function _lmul_diag!!(s::FillArrays.Fill, VtU::Number)
    return s.value * VtU
end

function _lmul_diag!!(s::FillArrays.Fill, VtU)
    return LinearAlgebra.lmul!(s.value, VtU)
end

function _lmul_diag!!(s::AbstractVector, VtU)
    return LinearAlgebra.lmul!(LinearAlgebra.Diagonal(s), VtU)
end

function _rmul_diag!!(VtU::Number, s::FillArrays.Fill)
    return VtU * s.value
end

function _rmul_diag!!(VtU, s::FillArrays.Fill)
    return LinearAlgebra.rmul!(VtU, s.value)
end

function _rmul_diag!!(VtU, s::AbstractVector)
    return LinearAlgebra.rmul!(VtU, LinearAlgebra.Diagonal(s))
end

function LinearAlgebra.dot(a::Factorization, b::Factorization)
    # `⟨UΣU', VΛV'⟩ = ⟨ΣU'VΛ, U'V⟩`
    VtU = a.factor' * b.factor
    VtU = _abs2!!(VtU)
    VtU = _lmul_diag!!(a.scaling, VtU)
    VtU = _rmul_diag!!(VtU, b.scaling)
    return sum(VtU)
end

# The `AbstractMatrix` fallback would go through every entry with `getindex`
function LinearAlgebra.norm(A::Factorization)
    return sqrt(real(LinearAlgebra.dot(A, A)))
end

function LinearAlgebra.dot(a::Factorization, b::AsymmetricFactorization)
    # `⟨XΛX', UΣV'⟩ = ⟨U'XΛ, ΣV'X⟩`
    UtX = left_factor(b)' * a.factor
    VtX = right_factor(b)' * a.factor
    UtX = MA.broadcast!!(*, UtX, VtX)
    UtX = _rmul_diag!!(UtX, a.scaling)
    UtX = _lmul_diag!!(b.scaling, UtX)
    return sum(UtX)
end

function _dot_mat_fact(
    a::AbstractMatrix,
    b::AbstractFactorization{T,<:AbstractVector},
) where {T}
    return b.scaling[] * LinearAlgebra.dot(left_factor(b), a, right_factor(b))
end

function _dot_mat_fact(
    a::AbstractMatrix{T},
    b::AbstractFactorization{U,<:AbstractMatrix},
) where {T,U}
    res = zero(MA.promote_sum_mul(T, U))
    for i in axes(left_factor(b), 2)
        res +=
            b.scaling[i] * LinearAlgebra.dot(
                view(left_factor(b), :, i),
                a,
                view(right_factor(b), :, i),
            )
    end
    return res
end

# Need to redirect to `dot_mat_fact` before adding the two methods to avoid ambiguity
# with `dot(::AbstractFactorization, ::AbstractFactorization)`
function LinearAlgebra.dot(a::AbstractMatrix, b::AbstractFactorization)
    return _dot_mat_fact(a, b)
end

######## Matrix multiplication ########

# `mul!(::Vector, ::SparseVector, ::Number, ::Number, ::Number)` does not have any specialized method
# I cannot add one since it would be type piracy so we define our own `_mul!`
# For this reason, I don't trust default fallbacks if `A` is sparse so I prefer erroring than
# silent performance issues.
function _add_mul!(
    res::AbstractVecOrMat,
    A::SparseArrays.AbstractSparseArray,
    B,
    _,
)
    return error(
        "Missing `_add_mul!` between `$(typeof(res))`, `$(typeof(A))` and `$(typeof(B))`",
    )
end

function _mul!(
    res::AbstractVecOrMat{T},
    A::SparseArrays.AbstractSparseArray,
    B,
    α,
    β,
) where {T}
    if iszero(β)
        # Since `A` is sparse, there may be some entries of `res` that we won't touch so
        # we cannot use `LinearAlgebra.MulAddMul(α, β)` as it won't set them to zero.
        # It's better to just set them to zero now and then use `_add_mul!`.
        fill!(res, zero(T))
    else
        @assert isone(β)
    end
    return _add_mul!(res, A, B, α)
end

function _add_mul!(
    res::AbstractVector,
    x::SparseArrays.SparseVector,
    C::Number,
    α,
)
    @assert axes(res, 1) == axes(x, 1)
    γ = C * α
    for (row, val) in zip(x.nzind, x.nzval)
        res[row] += val * γ
    end
end

function _add_mul!(
    res::AbstractMatrix,
    x::SparseArrays.SparseVector,
    C::LinearAlgebra.AdjOrTrans,
    α,
)
    # For a small sparse vector of two entries and `C` of length 15,
    # the `@assert` are slowers than what is gained by
    # `@inbounds` apparently. See `perf/holy.jl` benchmark `jtprod`
    #@assert axes(res, 1) == eachindex(x)
    #@assert axes(res, 2) == axes(C, 2)
    for (row, val) in zip(x.nzind, x.nzval)
        γ = val * α
        for j in axes(res, 2)
            res[row, j] += γ * C[j]
        end
    end
end

function _add_mul!(
    res::AbstractVector,
    F::SparseArrays.SparseMatrixCSC,
    C::AbstractVector,
    α,
)
    @assert axes(C, 1) == axes(F, 2)
    @assert axes(res, 1) == axes(F, 1)
    for col in axes(F, 2)
        for i in SparseArrays.nzrange(F, col)
            row = SparseArrays.rowvals(F)[i]
            res[row] += SparseArrays.nonzeros(F)[i] * C[col] * α
        end
    end
end

# `SparseArrays` has a specialized (CSC-traversing) `mul!` method for the
# adjoint of a `SparseMatrixCSC` so we can safely delegate. It requires a
# strided destination, so we restrict `res` to `StridedVector` to get a
# `MethodError` for a non-strided destination rather than silently hitting
# the generic `getindex`-based fallback.
function _add_mul!(
    res::StridedVector,
    Ft::LinearAlgebra.Adjoint{<:Any,<:SparseArrays.SparseMatrixCSC},
    C::AbstractVector,
    α,
)
    return LinearAlgebra.mul!(res, Ft, C, α, true)
end

# The adjoint of a column subset of a `SparseMatrixCSC` has no specialized
# `mul!` method so it would hit the generic `getindex`-based fallback
# that does a binary search for each entry of the full dense index space;
# iterate the stored entries of the selected columns of the parent instead.
function _add_mul!(
    res::AbstractVector,
    Ft::LinearAlgebra.Adjoint{
        <:Any,
        <:SubArray{
            <:Any,
            2,
            <:SparseArrays.SparseMatrixCSC,
            <:Tuple{Base.Slice,Any},
        },
    },
    C::AbstractVector,
    α,
)
    F = parent(parent(Ft))
    cols = parentindices(parent(Ft))[2]
    @assert axes(C, 1) == axes(F, 1)
    @assert axes(res, 1) == axes(cols, 1)
    rows = SparseArrays.rowvals(F)
    vals = SparseArrays.nonzeros(F)
    @inbounds for (k, col) in enumerate(cols)
        acc = zero(eltype(res))
        for i in SparseArrays.nzrange(F, col)
            acc += vals[i] * C[rows[i]]
        end
        res[k] += acc * α
    end
    return res
end

function _add_mul!(
    res::AbstractMatrix,
    F::SparseArrays.SparseMatrixCSC,
    C::AbstractMatrix,
    α,
)
    @assert axes(res, 2) == axes(C, 2)
    @assert axes(C, 1) == axes(F, 2)
    @assert axes(res, 1) == axes(F, 1)
    for col in axes(F, 2)
        for i in SparseArrays.nzrange(F, col)
            row = SparseArrays.rowvals(F)[i]
            γ = SparseArrays.nonzeros(F)[i] * α
            for j in axes(res, 2)
                res[row, j] += γ * C[col, j]
            end
        end
    end
end

# `MulAddMul(α, β)` is type unstable as the first two type parameters depends on whether `α` is one
# and whether `β` is zero.
# One way to avoid this allocation is to construct it and call the next method within `LinearAlgebra.@stable_muladdmul`
# which will add if-else clauses.
# This is however not done when calling `BLAS` since when we call BLAS we just wrap and then unwrap this `MulAddMul`
# so it should be optimized out and hence not allocation should be incurred due to type instability.
# For this to work, we need to call `@inline` as suggested by
# https://github.com/JuliaLang/julia/pull/29634#issuecomment-440512432
@inline _mul!(C, A, B, α, β) = LinearAlgebra.mul!(C, A, B, α, β)

_mul_to!(::Nothing, A, B) = A * B
_mul_to!(buffer, A, B) = LinearAlgebra.mul!(buffer, A, B)

# The fallbacks of `LinearAlgebra` for `FillArrays.OneElement` allocate on
# Julia v1.10, so we use the fact that only one entry is nonzero.

# `buffer = B * u`
function _mul_to!(
    buffer::AbstractVector,
    B::AbstractMatrix,
    u::FillArrays.OneElement{<:Any,1},
)
    i = only(u.ind)
    for k in eachindex(buffer)
        buffer[k] = B[k, i] * u.val
    end
    return buffer
end

# `res = α * u * C + β * res`
function _mul!(res, u::FillArrays.OneElement{<:Any,1}, C, α, β)
    # Same as for sparse `A`, see `_mul!` above
    if iszero(β)
        fill!(res, zero(eltype(res)))
    else
        @assert isone(β)
    end
    i, γ = only(u.ind), α * u.val
    for j in axes(res, 2)
        res[i, j] += γ * _row_entry(C, j)
    end
    return res
end
_row_entry(C::Number, _) = C
_row_entry(C::AbstractMatrix, j) = C[1, j]

@inline function buffered_mul!(
    res::AbstractVecOrMat,
    A::AbstractFactorization,
    B::AbstractVecOrMat,
    α,
    β,
    buffer,
)
    # TODO if `scaling` is `FillArrays.Fill`, we could just update `α`
    # We'd like the rows to be the number of columns of `B`
    # as we take submatrices as subsets of columns (for it to be contiguous)
    # in the buffer so we compute the transpose
    # `UΣV'B = U(B'VΣ)'`
    C = _mul_to!(buffer, B', right_factor(A))
    C = _rmul_diag!!(C, A.scaling)
    lA = left_factor(A)
    return _mul!(res, lA, C', α, β)
end

# We want the same implementation for the two following ones but we can't use
# `AbstractVecOrMat` as it would give ambiguity so we redirect to `_fact_mul!`
function buffered_mul!(
    res::AbstractVecOrMat,
    A::AbstractMatrix,
    B::AbstractVecOrMat,
    α,
    β,
    _,
)
    return LinearAlgebra.mul!(res, A, B, α, β)
end

function LinearAlgebra.mul!(
    ::AbstractVector,
    ::AbstractFactorization,
    ::AbstractVector,
    ::Number,
    ::Number,
)
    return error("This is inefficient, call `buffered_mul!` instead")
end

function LinearAlgebra.mul!(
    ::AbstractMatrix,
    ::AbstractFactorization,
    ::AbstractMatrix,
    ::Number,
    ::Number,
)
    return error("This is inefficient, call `buffered_mul!` instead")
end
