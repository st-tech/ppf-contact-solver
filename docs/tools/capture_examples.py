"""Fill the Examples panel's parameter fields before it is photographed.

The panel fills them from a timer after its first draw, and a capture can be
taken before the region is drawn again.
"""

import sys

sys.modules["bl_ext.user_default.ppf_contact_solver.ui.examples"]._sync_params()
