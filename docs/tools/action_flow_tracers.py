"""Look straight at the Flow View's slice with the tracers of the frame shown
all followed, from ``PPF_CAPTURE_BACK`` times as far."""

import os
import runpy

import bpy

from bl_ext.user_default.ppf_contact_solver.models.groups import get_addon_data
from bl_ext.user_default.ppf_contact_solver.ui.dynamics import flow_tracers

scene = bpy.context.scene
state = get_addon_data(scene).state
flow_tracers.wanted(scene, state).wait()
# Tracers have no slice to look at, the colors have.
state.flow_view_kind = "SLICE"
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "action_flow_slice.py"))
state.flow_view_kind = "TRACERS"
