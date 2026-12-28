# Copyright (c) 2024: Benoît Legat and contributors
#
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE.md file or at https://opensource.org/licenses/MIT.

module DualizationExt

import Dualization
import LowRankOpt

Dualization.dual_attribute(attr::LowRankOpt.RawStatus) = attr
Dualization.dual_attribute(attr::LowRankOpt.DualSolution) = attr
Dualization.dual_attribute(attr::LowRankOpt.Factor) = attr
function Dualization.dual_attribute(attr::LowRankOpt.InnerAttribute)
    return LowRankOpt.InnerAttribute(Dualization.dual_attribute(attr.inner))
end

end
