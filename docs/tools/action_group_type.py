"""Open the group type dropdown of the first group."""

invoke(bpy.ops.wm.context_menu_enum,
       data_path="scene.zozo_contact_solver.object_group_0.object_type")
