# Copyright (c) 2024: Benoît Legat and contributors
#
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE.md file or at https://opensource.org/licenses/MIT.

module LowRankOpt

import FastLapackInterface
import LinearAlgebra
import SparseArrays
import UnsafeArrays
import MathOptInterface as MOI
import NLPModels

include("sets.jl")
include("factorization.jl")
include("attributes.jl")
include("distance_to_set.jl")
include("Test/Test.jl")
include("Bridges/Bridges.jl")

include("cone_vector.jl")
include("block_columns.jl")
include("model.jl")
include("dual_model.jl")
include("dense_condition.jl")
include("buffer.jl")
include("dense_columns.jl")
include("soc_model.jl")
include("certificates.jl")
include("array_workspace.jl")
include("schur.jl")
include("MOI_wrapper.jl")
include("eigen_workspace.jl")
include("errors.jl")
include("BurerMonteiro/BurerMonteiro.jl")

end # module LowRankOpt
