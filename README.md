# LowRankOpt

| **Build Status** |
|:----------------:|
| [![Build Status][build-img]][build-url] [![Codecov branch][codecov-img]][codecov-url] |

Semidefinite solvers solve a problem of the form
```math
\begin{aligned}
\min {} & \langle C, X \rangle &
\max {} & b^\top y
\\
\text{s.t. } & \langle A_j, X \rangle = b_j
\,\,\,
\forall j \in \{1,\ldots,m\} \qquad &
\text{s.t. } & \sum_{j=1}^m y_j A_j \preceq C
\\
& X \succeq 0
\end{aligned}
```
This package decouples the implementation of such solvers in two parts:

1. The computation of the scalar products between the solution $X$ and the matrices $C$ and $A_j$ as well as
   the computation $\sum_{j=1}^m y_j A_j$
2. The implementation of an iterative solver using the first part as callback.

This package implements the first part and interfaces with a solver implementing the second part using
[NLPModels](https://jso.dev/NLPModels.jl), slightly extended for the specifics of semidefinite programs.
It also implements the Burer-Monteiro approach that gets rid of the positive semidefinite constraints
which allows using any existing [NLPModels](https://jso.dev/NLPModels.jl) solver for part 2.
For the part 1., it is crucial to exploit the specific structure of the matrices $C$, $A_j$ and $X$ for efficiency.
For instance, $X$ is often block-diagonal with some blocks being diagonal.
Second, the matrices $C$ and $A_j$ may be dense ($(O(n^2))$ nonzeros), sparse ($(O(n))$ nonzeros), very sparse ($(O(1))$ nonzeros), zero.
These matrices may also be low-rank and the low-rank factors could be vectors or matrices that could again have different sparsity characteristics.
When using Burer-Monteiro, the blocks of the matrix $X$ are also low-rank.
Having to deal with all those possibilities when implementing the part 2. makes it challenging to write
an SDP solver. The goal of this package is to significantly simplify the implementation of new
SDP solver by taking care of part 1.

This packages also extends MathOptInterface (MOI) to low-rank constraints. This allows the user to
specify low-rank blocks of the $A_j$ matrices explicitly.
For a benchmark on the importance of low-rank constraints, see "Why you should stop using the monomial basis" at [JuMP-dev 2024](https://jump.dev/meetings/jumpdev2024/) : [slides](https://jump.dev/assets/jump-dev-workshops/2024/legat.html) [video](https://youtu.be/CGPHaHxCG2w)
This package started as an [MOI issue](https://github.com/jump-dev/MathOptInterface.jl/issues/2197) and [MOI PR](https://github.com/jump-dev/MathOptInterface.jl/pull/2198).

[build-img]: https://github.com/blegat/LowRankOpt.jl/actions/workflows/ci.yml/badge.svg?branch=main
[build-url]: https://github.com/blegat/LowRankOpt.jl/actions?query=workflow%3ACI
[codecov-img]: https://codecov.io/gh/blegat/LowRankOpt.jl/branch/main/graph/badge.svg
[codecov-url]: https://codecov.io/gh/blegat/LowRankOpt.jl/branch/main

## Use with JuMP

To use the Burer-Monteiro solver, choose a [JSO](https://jso.dev/) solver, say [Percival](https://github.com/JuliaSmoothOptimizers/Percival.jl),
and then write:
```julia
using JuMP
import LowRankOpt as LRO
import Percival
model = Model(LRO.Optimizer)
set_attribute(model, "solver", LRO.BurerMonteiro.Solver)
set_attribute(model, "sub_solver", Percival.PercivalSolver)
```
The maximal rank of the factor of each `n × n` matrix involved in `m` constraints can
be changed with the `LRO.MaxRank` attribute and the factor is obtained with the
`LRO.Factor` attribute. These attributes are also supported by
[SDPLR](https://github.com/jump-dev/SDPLR.jl).
```julia
model = Model(dual_optimizer(LRO.Optimizer)) # The factorized matrices are the variables
# ...
set_attribute(model, LRO.MaxRank(), (m, n) -> 2)
optimize!(model)
MOI.get(model, LRO.Factor(), VariableInSetRef(X))
```
You can replace Percival with any other [JSO](https://jso.dev/) solver (only first order at the moment).
You can also use [SDPLRPlus](https://github.com/luotuoqingshan/SDPLRPlus.jl), but it's a WIP so at the moment, you need to checkout [this branch](https://github.com/luotuoqingshan/SDPLRPlus.jl/pull/20).

As non-Burer-Monteiro solver, the currently only option is [Loraine](https://github.com/kocvara/Loraine.jl)
from which part of the code of part 1. was based.
It's also a WIP so you need to checkout [this branch](https://github.com/kocvara/Loraine.jl/pull/29).
```julia
using JuMP
import LowRankOpt as LRO
import Loraine
model = Model(dual_optimizer(LRO.Optimizer))
set_attribute(model, "solver", Loraine.Solver)
```

### Low-rank constraints

If your $A_j$ matrices have a custom structure that you would like the solver to exploit
to speed up computation, specify them with the sets `LowRankOpt.SetDotProducts` or
`LRO.LinearCombinationInSet`.
For you model to also work with other solvers not supporting these low-rank constraints,
add the bridges defined in this package.
```julia
LowRankOpt.add_all_bridges(model, Float64)
```
[Check with `print_active_bridges(model)`](https://jump.dev/JuMP.jl/stable/tutorials/conic/ellipse_approx/)
to see if the solver receives the low-rank constraint or if it is transformed to classical constraints.

> [!WARNING]
> `LRO.Optimizer` only supports `LowRankOpt.LinearCombinationInSet` constraints.
> If you use the set `LowRankOpt.SetDotProducts`, it will be transformed into
> classical SDP constraints by the bridges added by `LowRankOpt.add_all_bridges(model, Float64)`
> and the model will lose the structure of the matrices.
> So if you use `LowRankOpt.SetDotProducts` then add a
> [Dualization](https://github.com/jump-dev/Dualization.jl/) layer with:
> ```julia
> using Dualization
> model = Model(dual_optimizer(LRO.Optimizer))
> ```
> See [this tutorial on Dualization.jl](https://jump.dev/JuMP.jl/stable/tutorials/conic/dualization/).

### Explicit structure

The structure of the $A_j$ matrices is given explicitly by their types.
For instance, the matrices $e_i e_i^\top$ of constraints $X_{ii} = b_j$ are given
as `LRO.positive_semidefinite_factorization(LRO.one_hot(Float64, i, d))`.
If all the matrices of a PSD block are such one-hot matrices, the Schur complement of this
block needs no matrix product.
By default, `LRO.Optimizer` also detects this structure when the constraint is given as
a `MOI.VectorAffineFunction` in `MOI.PositiveSemidefiniteConeTriangle`; use
`set_attribute(model, "detect_one_hot", false)` to disable it.
Similarly, rank-one constraint matrices are detected by default; use
`set_attribute(model, "detect_rank_one", false)` to disable it.
See the docstring of `LRO.one_hot` for more details.

The solvers using the Schur complement, such as Loraine, form the dense matrix
`L Aᵢ R` for the sparse constraint matrices `Aᵢ` satisfying a dense condition.
The default `LRO.And(LRO.MinNonzeros(8), LRO.DenseCost(100))` can be changed
with, for instance, `set_attribute(model, "dense_condition", LRO.DenseCost(40))`
or any Julia function of a `LRO.DenseCandidate` returning a `Bool`.
See the docstring of `LRO.default_dense_condition` for more details.

The solvers that support `LRO.SetDotProducts` are:

* [DSDP.jl](https://github.com/jump-dev/DSDP.jl) : [⚠ WIP](https://github.com/jump-dev/DSDP.jl/pull/37)
* [Hypatia.jl](https://github.com/jump-dev/Hypatia.jl) since [v0.9](https://github.com/jump-dev/Hypatia.jl/releases/tag/v0.9.0)
* [SDPLR.jl](https://github.com/jump-dev/SDPLR.jl) since [v0.2](https://github.com/jump-dev/SDPLR.jl/releases/tag/v0.2.0)

The solvers that support `LRO.LinearCombinationInSet` are:

* [Hypatia.jl](https://github.com/jump-dev/Hypatia.jl) since [v0.9](https://github.com/jump-dev/Hypatia.jl/releases/tag/v0.9.0)
* `LowRankOpt.Optimizer` since [v0.2.1](https://github.com/blegat/LowRankOpt.jl/releases/tag/v0.2.1)

Note that `Hypatia.jl` only supports `LRO.SetDotProducts{LRO.WITHOUT_SET}` or `LRO.LinearCombinationInSet{LRO.WITHOUT_SET}` and not the `LRO.WITH_SET` version.

## Example

Below is [this example](https://github.com/jump-dev/SDPLR.jl?tab=readme-ov-file#example-modifying-the-rank-and-checking-optimality)
adapted to exploit the low-rank constraints.

```julia-repl
julia> include(joinpath(dirname(dirname(pathof(LowRankOpt))), "examples", "maxcut.jl"))
maxcut (generic function with 2 methods)

julia> weights = [0 5 7 6; 5 0 0 1; 7 0 0 1; 6 1 1 0];

julia> model = maxcut(weights, SDPLR.Optimizer);

julia> optimize!(model)

            ***   SDPLR 1.03-beta   ***

===================================================
 major   minor        val        infeas      time
---------------------------------------------------
    1        9   1.77916821e+02  2.0e+01       0
    2       12  -1.78345610e+01  4.7e-01       0
    3       14  -1.80546137e+01  2.5e-01       0
    4       16  -1.80170234e+01  9.7e-02       0
    5       18  -1.79967453e+01  4.0e-02       0
    6       19  -1.79987069e+01  1.1e-02       0
    7       20  -1.79999405e+01  1.7e-03       0
    8       21  -1.79999841e+01  3.3e-04       0
    9       22  -1.79999912e+01  5.9e-06       0
===================================================

DIMACS error measures: 5.86e-06 0.00e+00 0.00e+00 0.00e+00 2.25e-05 9.84e-06


julia> objective_value(model)
17.99998881724702

julia> con_ref = VariableInSetRef(model[:dot_prod_set]);
```

Use `LRO.InnerAttribute` to request the `LRO.Factor` attribute.
```julia-repl
julia> MOI.get(model, LRO.InnerAttribute(LRO.Factor()), VariableInSetRef(model[:dot_prod_set]))
4×3 Matrix{Float64}:
  0.949505   0.31101    0.0414433
 -0.950269  -0.308646  -0.0415714
 -0.949503  -0.311095  -0.0406689
 -0.948855  -0.312898  -0.0420402
```
We can see that SDPLR decided to search for a solution of rank at most 3.
To check if SDPLR found an optimal solution, we need to check whether the dual solution is feasible.
This can be achieved as follows:
```julia-repl
julia> dual_set = MOI.dual_set(constraint_object(con_ref).set);

julia> MOI.Utilities.distance_to_set(dual(con_ref), dual_set)
1.602881211577939e-8
```

For the MAX-CUT problem, we know there exists a rank-1 solution where
the entries of the factor are `-1` or `1` depending on the side of the cut
the nodes are on. Let's now be greedy and search for a solution of rank-1.
```julia
julia> set_attribute(model, LRO.MaxRank(), (m, n) -> 1)

julia> optimize!(model)

            ***   SDPLR 1.03-beta   ***

===================================================
 major   minor        val        infeas      time  
---------------------------------------------------
    1        0   2.68869170e-01  8.7e-01       0
    2        7   8.10081717e+01  1.0e+01       0
    3       10  -1.81587378e+01  2.3e-01       0
    4       11  -1.80062673e+01  1.3e-01       0
    5       13  -1.79951904e+01  5.0e-02       0
    6       15  -1.79981240e+01  1.4e-02       0
    7       16  -1.79998759e+01  2.2e-03       0
    8       17  -1.79999980e+01  1.9e-04       0
    9       18  -1.80000000e+01  1.4e-05       0
   10       19  -1.80000000e+01  7.1e-07       0
===================================================

DIMACS error measures: 7.12e-07 0.00e+00 0.00e+00 1.31e-05 1.59e-06 -7.81e-06


julia> MOI.get(model, LRO.InnerAttribute(LRO.Factor()), VariableInSetRef(model[:dot_prod_set]))
4×1 Matrix{Float64}:
 -0.9999998713637199
  0.9999995531365233
  0.9999997036204064
  0.9999995498147483
```

Note that even though a solution of rank-1 exists, SDPLR is more likely to
converge to a spurious local minimum if we use a lower-rank, so we should
be careful before claiming that we found the optimal solution.
Luckily, the following shows that the dual is feasible which gives a certificate
of primal optimality.
```julia-repl
julia> MOI.Utilities.distance_to_set(dual(con_ref), dual_set)
0.0
```


### Primal and dual model interfaces

`LowRankOpt.Model` exposes ordinary scalar decision variables through
NLPModels. Its constraint vector contains nonnegative and equality rows first,
then SOC blocks and PSD blocks identified by `model.dim`. Cone entries have free
componentwise metadata bounds; positive semidefiniteness is a block
restriction handled by conic solvers.

`LowRankOpt.Model` owns the coefficient data and the NLPModels interface.
Construct it directly from `C, A, b, d_lin, C_lin, msizes`:

```julia
model = LowRankOpt.Model(C, A, b, d_lin, C_lin, msizes)
```

For linear constraints, the MOI wrapper accepts vector affine functions in
`MOI.Nonnegatives`. A solver can also accept `MOI.Zeros` by defining

```julia
LowRankOpt.support_cone(::Type{MySolver}, ::Type{MOI.Zeros}) = true
```

MOI vectorizes scalar inputs. The solver receives two sparse coefficient
matrices with one column per constraint row. They define
`d_lin - C_lin' * x ≥ 0` and `d_eq - C_eq' * x = 0`. NLPModels lists the
inequality rows first, then the equality rows. JuMP returns each dual in
the shape of the original constraint. Each native equality row has one
free multiplier. A solver must opt into `MOI.Zeros` to receive these rows.
Use `JuMP.print_active_bridges(model)` to inspect reformulations applied by MOI.

Algorithms such as Burer–Monteiro explicitly request the cone-variable
formulation through `LowRankOpt.DualModel(model)` or
`LowRankOpt.dual_model(model)`. This adapter shares the model's coefficients;
`BufferedDualModel` adds caches for its operators.

```julia
dual = LowRankOpt.DualModel(model)
LowRankOpt.primal_model(dual) === model # true
```

Returning to the original model preserves its objective constant and
NLPModels metadata.

Here `NLPModels.obj(model, x) = -dot(b, x)`. Scalar constraints are
`d_lin - C_lin' * x ≥ 0`; each PSD block is
`C[i] - sum(A[i,j] * x[j]) ⪰ 0`. `PrimalSolution` queries refer to these
scalar decision variables. `DualSolution` queries refer to constraint
multipliers in a `VectorizedConeVector` or `ShapedConeVector`, rather than
being used as an indirect query for decision variables.


Solvers opt into standard Lorentz cone blocks with
`LowRankOpt.support_cone(::Type{MySolver}, ::Type{MOI.SecondOrderCone}) = true`.
MOI then bridges rotated cones and maps their multipliers back to the original
coordinates. This rotation loses the small entries of `(t, u, x)` to roundoff
when `t` and `u` have different magnitudes. To receive rotated cones without
it, also define `support_cone` for `MOI.RotatedSecondOrderCone`;
`is_rotated(model, i)` tells the kind of the cone `i::SOCIndex`. Cone vectors support `SOCIndex` alongside `ScalarIndex` and
`MatrixIndex`.

With Burer–Monteiro, MOI bridges SOC constraints before loading the solver.
For example, a three-dimensional SOC becomes a 2×2 PSD block. Include a
rank for that block in `ranks`. Use `JuMP.print_active_bridges(model)` to see
the reformulation.

Conic Farkas and recession certificates are checked independently of solver
termination heuristics by `infeasibility_certificate` and
`recession_certificate`.

### GPU constraint and Jacobian evaluation

Build the model once on the CPU and copy its affine data to a GPU
workspace. The same operations accept either flat vectors
or a `ShapedConeVector` of scalar rows and PSD matrices. Scalar rows
include inequalities and equalities in the model's native order. Models
with native second-order cone blocks require the CPU workspace.

```julia
import CUDA
import LowRankOpt as LRO

workspace = LRO.ArrayModelWorkspace(
    model, CUDA.CuArray; coefficient_type = CUDA.cuSPARSE.CuSparseMatrixCSC,
)
x = CUDA.zeros(eltype(model.b), model.meta.nvar)
constraints = similar(x, model.meta.ncon)
gradient = similar(x)
LRO.cons!(workspace, x, constraints)
LRO.jprod!(workspace, x, constraints)
LRO.jtprod!(workspace, constraints, gradient)
```

For a single PSD block, pass `LRO.MatrixIndex(i)` as the last argument
and supply a matrix for the constraint value or multiplier. The GPU
example uploads the nonzeros of each block's Jacobian and its compressed
column indices. The objective, constants and output blocks stay dense.
The original CPU workspace is available through `LRO.ModelWorkspace(model)`.

### GPU Schur complement

For PSD blocks with sparse GPU coefficients, `LRO.schur_complement!(workspace,
L, R, H)` fills the dense device matrix `H` with the sum of
`⟨Aᵢⱼ, Lᵢ Aᵢₖ Rᵢ⟩` over blocks `i` for each pair `j, k`. Supply symmetric
GPU matrices in two shaped cone vectors. Pass a single scaling vector
`W` for `L = R = W` via `LRO.schur_complement!(workspace, W, H)`.

Each GPU thread contracts a pair of sparse coefficient columns directly.
This works best for matrices with very few nonzeros. For example, each
pair of edge constraints in a Lovász theta SDP needs just four products.

The Schur kernel uses KernelAbstractions.jl and runs on the backend of
`H`. The tests run this kernel on the CPU with `JLArray` outputs,
`JLSparseMatrixCSC` coefficients and scalar indexing disabled. They
require no CUDA installation. Jacobian products rely on the backend's
`mul!`, which CUDA supplies through cuSPARSE.
