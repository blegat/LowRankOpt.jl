# Copyright (c) 2024: Benoît Legat and contributors
#
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE.md file or at https://opensource.org/licenses/MIT.

"""
    struct InnerAttribute{A<:MOI.AbstractConstraintAttribute} <: MOI.AbstractConstraintAttribute
        inner::A
    end

This attributes goes through all `Bridges.Variable.SetMapBridge` and `Bridges.Constraint.SetMapBridge`, ignoring the corresponding linear transformation.
"""
struct InnerAttribute{A<:MOI.AbstractConstraintAttribute} <:
       MOI.AbstractConstraintAttribute
    inner::A
end

function MOI.is_copyable(a::InnerAttribute)
    return MOI.is_copyable(a.inner)
end

function MOI.is_set_by_optimize(a::InnerAttribute)
    return MOI.is_set_by_optimize(a.inner)
end

function MOI.get(
    model::MOI.Utilities.UniversalFallback,
    attr::InnerAttribute,
    ci::MOI.ConstraintIndex,
)
    return MOI.get(model, attr.inner, ci)
end

function MOI.get_fallback(
    model::MOI.ModelLike,
    attr::InnerAttribute,
    ci::MOI.ConstraintIndex,
)
    return MOI.get(model, attr.inner, ci)
end

"""
    struct Factor <: MOI.AbstractConstraintAttribute end

Factor `F` found by a Burer-Monteiro solver for a positive semidefinite matrix
`X = F * F'`. The rank of the solution is at most `size(F, 2)`.
For nonnegative scalars that the solver replaced by squares of free variables,
it is the vector `f` such that these scalars are `f.^2`.

It is the common attribute of all Burer-Monteiro solvers: `LRO.Optimizer` with
`LRO.BurerMonteiro.Solver` and `SDPLR.Optimizer`.
As `LRO.BurerMonteiro.Solver` factorizes the dual of positive semidefinite
constraints, use `Dualization.dual_optimizer(LRO.Optimizer)` to get the factor of
positive semidefinite variables.

If the constraint is bridged, use `LRO.InnerAttribute(LRO.Factor())`.
"""
struct Factor <: MOI.AbstractConstraintAttribute end

MOI.is_set_by_optimize(::Factor) = true

"""
    struct MaxRank <: MOI.AbstractOptimizerAttribute end

Function `(m, n) -> r` returning the maximal rank `r` of the factor used by a
Burer-Monteiro solver for an `n × n` positive semidefinite matrix involved in
`m` constraints. It defaults to [`default_maxrank`](@ref) for `LRO.Optimizer`.

It is the common attribute of all Burer-Monteiro solvers: `LRO.Optimizer` with
`LRO.BurerMonteiro.Solver` and `SDPLR.Optimizer`.

## Example

Search for solutions of rank at most 2:
```julia
set_attribute(model, LRO.MaxRank(), (m, n) -> 2)
```
"""
struct MaxRank <: MOI.AbstractOptimizerAttribute end

"""
    default_maxrank(m, n)

Default value of [`MaxRank`](@ref): an upper bound on the Barvinok-Pataki bound
so there always exists an optimal solution of at most this rank.
"""
default_maxrank(m, n) = min(isqrt(2m) + 1, n)
