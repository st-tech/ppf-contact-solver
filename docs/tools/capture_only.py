"""Hide the add-on's sidebar panels other than ``KEEP``.

``--action`` photographs the sidebar as it stands, and a panel below the one
a figure is about moves when a section opens, so it would land in the crop.
Each is re-registered with a poll that refuses, which keeps the class itself
for the add-on's own unregister. Run from a scene script with
``runpy.run_path(..., init_globals={"KEEP": <bl_idname>})``.
"""

import bpy

for name in ("MAIN_PT_RemotePanel", "SSH_PT_SolverPanel",
             "SSH_PT_ObjectGroupsManager", "DYNAMICS_PT_Groups",
             "SNAPMERGE_PT_SnapAndMerge", "UTILITY_PT_UtilityTools",
             "VISUALIZATION_PT_Visualization", "STATISTICS_PT_Statistics",
             "EXAMPLES_PT_Examples"):
    cls = getattr(bpy.types, name, None)
    if cls is not None and name != KEEP:  # noqa: F821 (init_globals)
        bpy.utils.unregister_class(cls)
        cls.poll = classmethod(lambda _cls, _context: False)
        bpy.utils.register_class(cls)
