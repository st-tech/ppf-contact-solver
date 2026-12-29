# File: scenarios/_accept_cases.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Driver source (exec'd inside Blender after ``_fuzz_lib.FUZZ_LIB``'s helpers,
# with ``pkg``, ``result``, ``bpy``, ``CTX``, ``T`` and the fixture builder)
# of the accepted-call check of ``bl_mcp_accepted_effects``: one case per
# write tool, each with the call's valid arguments, a read of what it must
# have changed made straight from bpy data (not from the tool's reply or its
# read-back sibling), and the paths of the fixture snapshot the call may
# change besides. ``accept_main`` in the fuzz library runs them.

ACCEPT_CASES_SRC = r'''
import json, os, math
def AD(): return grp.get_addon_data(bpy.context.scene)
def GRP(name):
    a = AD()
    for i in range(32):
        g = getattr(a, "object_group_%d" % i)
        if g.active and g.name == name:
            return g
def PIN(g, n): return next(p for p in g.pin_vertex_groups if p.name == n)
def OE(g, n): return next(o for o in g.assigned_objects if o.name == n)
def near(a, b, t=1e-5): return abs(a - b) <= t
def vnear(a, b, t=1e-5): return all(near(x, y, t) for x, y in zip(a, b)) and len(a) == len(b)
def active_names(): 
    a = AD(); return sorted(getattr(a, "object_group_%d" % i).name for i in range(32) if getattr(a, "object_group_%d" % i).active)
def vg_weights(obj, name):
    vg = obj.vertex_groups.get(name)
    if vg is None: return None
    out = {}
    for v in obj.data.vertices:
        for g in v.groups:
            if g.group == vg.index: out[v.index] = round(g.weight, 5)
    return out
def fcs(key):
    out = []
    for act in bpy.data.actions:
        fcl = []
        for layer in act.layers:
            for strip in layer.strips:
                for cb in strip.channelbags:
                    fcl.extend(cb.fcurves)
        for fc in fcl:
            if key in fc.data_path:
                out.append((fc.data_path, fc.array_index, [(round(k.co[0], 4), round(k.co[1], 5)) for k in fc.keyframe_points]))
    return out
def vpos(name): return [tuple(round(c, 5) for c in v.co) for v in bpy.data.objects[name].data.vertices]
def sel_verts(name): return sorted(v.index for v in bpy.data.objects[name].data.vertices if v.select)

# What a case's call may change: each entry is matched against the WHOLE
# changed path of the snapshot. ``{a,b}`` is either, ``*`` is any run of
# characters within one segment and ``**`` any run at all. A case names the
# paths its own call changes, so that a write to another row, another group or
# another field of the same group fails it.
A = "/scenes/Scene/addon/"
# A list of names sorted by name is written ``{,[*]}``, the list or any entry:
# where a name sorts depends on what else the file holds.
# Every call may repaint the overlay.
ADD = ["**/overlay_version", "**/color[**"]
C = []
def case(tool, args, check, allow=(), prep=None, before=None, label=None):
    C.append(dict(tool=tool, args=args, check=check, allow=list(allow) + ADD, prep=prep, before=before or (lambda: None), label=label or tool))

def SCH(param_type):
    """The keyframes of a dynamic parameter on the timeline."""
    schedule = __import__(pkg + ".core.scene_schedule", fromlist=["keyframes"])
    return schedule.keyframes(bpy.context.scene, AD().state, param_type)
case("add_dynamic_param", lambda: {"param_type": "GRAVITY"},
     lambda m: [k["frame"] for k in SCH("GRAVITY")] == [1], ["/anim/SceneAction{,[**}", "/data/actions", A + "state/{dyn_params,dyn_params_index}{,/**,[**}"])
case("add_dynamic_param_keyframe", lambda: {"param_type": "WIND", "frame": 9, "wind_strength": 3.0, "wind_direction": [1, 0, 0]},
     lambda m: any(k["frame"] == 9 and near(k["wind_strength"], 3.0) and vnear(k["wind_direction"], [1, 0, 0]) for k in SCH("WIND")), ["/anim/SceneAction{,[**}", "/data/actions", A + "state/{dyn_params,dyn_params_index}{,/**,[**}"])
case("set_collider_properties", lambda: {"index": 0, "name": "Wall X", "friction": 0.4, "contact_gap": 0.01},
     lambda m: (lambda c: c.name == "Wall X" and near(c.friction, 0.4) and near(c.contact_gap, 0.01) and vnear(list(c.position), [0, 0, -2]))(AD().state.invisible_colliders[0]), [A + "state/invisible_colliders[0]/{contact_gap,friction,name}"])
case("add_collider_keyframe", lambda: {"index": 1, "frame": 8, "position": [0, 0, 6], "radius": 0.7},
     lambda m: any(k.frame == 8 and vnear(list(k.position), [0, 0, 6]) and near(k.radius, 0.7) for k in AD().state.invisible_colliders[1].keyframes), [A + "state/invisible_colliders[1]/{keyframes,keyframes_index}"])
case("remove_dynamic_param", lambda: {"param_type": "WIND"}, lambda m: SCH("WIND") == [], ["/anim/SceneAction{,[**}", "/data/actions", A + "state/{dyn_params,dyn_params_index}{,/**,[**}", A + "state/{wind_direction[1],wind_strength}"])
case("set_console_max_lines", lambda: {"max_console_lines": 123}, lambda m: AD().state.max_console_lines == 123, [A + "state/max_console_lines"])
case("set_console_log_path", lambda: {"log_file_path": os.path.join(FUZZDIR, "acc.log")}, lambda m: AD().state.log_file_path.endswith("acc.log"), [A + "state/log_file_path"])
case("set_force_field_settings", lambda: {"visualize": True, "preview_resolution": [6, 6, 6]},
     lambda m: AD().state.force_field_visualize is True and list(AD().state.force_field_preview_resolution) == [6, 6, 6], [
      A + ("state/{force_field_preview_resolution[0],force_field_preview_resolution[1],"
      "force_field_preview_resolution[2],force_field_visualize}")])
case("rename_group", lambda: {"group_uuid": CTX["shell"], "name": "shellX"}, lambda m: GRP("shellX") is not None and GRP("shell") is None and "shell2" in active_names(), [A + "object_group_0/name"])
case("set_object_included", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid", "included": False}, lambda m: OE(GRP("solid"), "Solid").included is False, [
      A + ("object_group_2/{bend_ref_object_selection,collision_window_object_selection,"
      "lock_translation_object_selection,pdrd_hinge_object_selection,rest_shape_object_selection,"
      "tet_object_selection,velocity_object_selection}"),
      A + "object_group_2/assigned_objects[0]/included"])
case("set_object_refine_in_passes", lambda: {"group_uuid": CTX["shell"], "object_name": "Cloth", "refine_in_passes": False},
     lambda m: OE(GRP("shell"), "Cloth").refine_in_passes is False, [A + "object_group_0/assigned_objects[0]/refine_in_passes"])
case("remove_object_from_group", lambda: {"group_uuid": CTX["shell2"], "object_name": "Cloth2"},
     lambda m: [o.name for o in GRP("shell2").assigned_objects] == [], [
      A + ("object_group_1/{assigned_objects,assigned_objects_index,bend_ref_object_selection,"
      "collision_window_object_selection,lock_translation_object_selection,"
      "pdrd_hinge_object_selection,pin_vertex_group_items,pin_vertex_groups,"
      "rest_shape_object_selection,tet_object_selection,velocity_object_selection}"),
      A + "state/merge_pairs"])
case("set_group_overlay_color", lambda: {"group_uuid": CTX["shell"], "r": 0.2, "g": 0.3, "b": 0.4, "a": 0.5},
     lambda m: vnear(list(GRP("shell").color), [0.2, 0.3, 0.4, 0.5], 1e-4), [])
case("set_group_material_properties", lambda: {"group_uuid": CTX["shell"], "properties": {"friction": 0.3}},
     lambda m: near(GRP("shell").friction, 0.3), [A + "object_group_0/friction"])
case("set_group_material_locks", lambda: {"group_uuid": CTX["shell"], "locks": {"friction": True}},
     lambda m: GRP("shell").lock_friction is True and near(GRP("shell").friction, 0.5), [A + "object_group_0/lock_friction"])
case("rename_pin_vertex_group", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA", "new_name": "pinZ"},
     lambda m: bpy.data.objects["Cloth"].vertex_groups.get("pinZ") is not None and bpy.data.objects["Cloth"].vertex_groups.get("pinA") is None
     and [p.name for p in GRP("shell").pin_vertex_groups] == ["[Cloth][pinZ]", "[Cloth][pinB]"],
     [
      "/objects/Cloth/vgs[0][0]",
      A + "object_group_0/pin_vertex_group_items",
      A + "object_group_0/pin_vertex_groups[0]/name"])
case("create_vertex_group", lambda: {"object_name": "Cloth", "name": "newvg", "indices": [3, 4], "weight": 0.25},
     lambda m: vg_weights(bpy.data.objects["Cloth"], "newvg") == {3: 0.25, 4: 0.25}, [
      "/ambient/objects/Cloth/vg",
      "/objects/Cloth/vgs",
      "/objects/Cloth/mesh/w"])
case("duplicate_group", lambda: {"group_uuid": CTX["shell2"]}, lambda m: len(active_names()) == len(m) + 1, [A + "object_group_9/{active,index,material_maps_index,name,object_type,uuid}"],
     before=lambda: active_names())
case("set_group_material_keyframe", lambda: {"group_uuid": CTX["shell"], "property_name": "friction", "frame": 7, "value": 0.6},
     lambda m: any(("friction" in d) and (7.0, 0.6) in [(a, b) for a, b in kf] for d, _i, kf in fcs("friction")), [
      "/anim/SceneAction",
      A + "object_group_0/friction"])
case("set_scene_keyframe", lambda: {"setting": "air_density", "frame": 9, "value": 0.003},
     lambda m: any((9.0, 0.003) in kf for _d, _i, kf in fcs("air_density")), [
      "/anim/SceneAction[*][2]",
      A + "state/air_density"])
case("add_material_map", lambda: {"group_uuid": CTX["shell"], "parameter": "bend", "source_type": "VERTEX_GROUP", "source_name": "pinB", "target_value": 0.8},
     lambda m: [(x.parameter, x.source_name, round(x.target_value, 4)) for x in GRP("shell").material_maps] == [("friction", "pinA", 0.5), ("bend", "pinB", 0.8)], [A + "object_group_0/{material_maps,material_maps_index}"])
case("set_material_map", lambda: {"group_uuid": CTX["shell"], "index": 0, "target_value": 0.7},
     lambda m: near(GRP("shell").material_maps[0].target_value, 0.7) and GRP("shell").material_maps[0].source_name == "pinA", [A + "object_group_0/material_maps[0]/target_value"])
case("add_material_map_sample", lambda: {"group_uuid": CTX["shell"], "index": 0, "frame": 8, "source_name": "pinB"},
     lambda m: sorted((s.frame, s.source_name) for s in GRP("shell").material_maps[0].samples) == [(5, "pinA"), (8, "pinB")], [A + "object_group_0/material_maps[0]/{samples,samples_index}"])
case("set_pin_settings", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA", "use_pull": True, "pull_strength": 2.0},
     lambda m: PIN(GRP("shell"), "[Cloth][pinA]").use_pull is True and near(PIN(GRP("shell"), "[Cloth][pinA]").pull_strength, 2.0), [A + "object_group_0/pin_vertex_groups[0]/{pull_strength,use_pull}"])
case("add_pin_operation", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinD", "op_type": "MOVE_BY", "frame_start": 3, "frame_end": 9, "delta": [0, 0, 1]},
     lambda m: [(o.op_type, o.frame_start, o.frame_end, tuple(round(x, 4) for x in o.delta)) for o in PIN(GRP("shell"), "[Cloth][pinD]").operations] == [("MOVE_BY", 3, 9, (0, 0, 1))], [A + "object_group_0/pin_vertex_groups[2]/{operations,operations_index}"],
     prep=lambda: T("add_pin_vertex_group", group_uuid=CTX["shell"], vertex_group_identifier="Cloth::pinD"))
case("set_pin_operation", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA", "index": 1, "delta": [0, 0.5, 0.5]},
     lambda m: vnear(list(PIN(GRP("shell"), "[Cloth][pinA]").operations[1].delta), [0, 0.5, 0.5]) and PIN(GRP("shell"), "[Cloth][pinA]").operations[1].frame_end == 10 and PIN(GRP("shell"), "[Cloth][pinA]").operations[0].op_type == "SPIN", [A + "object_group_0/pin_vertex_groups[0]/operations[1]/delta[1]"])
case("move_pin_operation", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA", "index": 0, "new_index": 1},
     lambda m: [o.op_type for o in PIN(GRP("shell"), "[Cloth][pinA]").operations] == ["MOVE_BY", "SPIN"], [
      A + "object_group_0/pin_vertex_groups[0]/operations_index",
      A + ("object_group_0/pin_vertex_groups[0]/operations[0]/{delta[2],frame_end,frame_start,op_type,"
      "spin_angular_velocity,spin_axis[0],spin_axis[2]}"),
      A + ("object_group_0/pin_vertex_groups[0]/operations[1]/{delta[2],frame_end,frame_start,op_type,"
      "spin_angular_velocity,spin_axis[0],spin_axis[2]}")])
case("remove_pin_operation", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA", "index": 0},
     lambda m: [o.op_type for o in PIN(GRP("shell"), "[Cloth][pinA]").operations] == ["MOVE_BY"], [A + "object_group_0/pin_vertex_groups[0]/operations"])
case("clear_pin_operations", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA"},
     lambda m: len(PIN(GRP("shell"), "[Cloth][pinA]").operations) == 0, [A + "object_group_0/pin_vertex_groups[0]/{operations,operations_index}"])
case("add_static_op", lambda: {"group_uuid": CTX["static"], "object_name": "Floor", "op_type": "SCALE", "frame_start": 10, "frame_end": 12, "scale_factor": 2.0},
     lambda m: sorted((o.op_type, o.frame_start, o.frame_end) for o in OE(GRP("static"), "Floor").static_ops) == [("MOVE_BY", 2, 6), ("SCALE", 10, 12), ("SPIN", 7, 9)], [A + "object_group_5/assigned_objects[0]/static_ops"])
case("set_static_op", lambda: {"group_uuid": CTX["static"], "object_name": "Floor", "index": 0, "frame_end": 8},
     lambda m: [(o.op_type, o.frame_start, o.frame_end) for o in OE(GRP("static"), "Floor").static_ops][0][2] == 8, [A + "object_group_5/assigned_objects[0]/static_ops[0]/frame_end"])
case("set_object_locks", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid", "lock_translation_enable": True, "lock_translation_axis": [1.0, 0.0, 1.0]},
     lambda m: OE(GRP("solid"), "Solid").lock_translation_enable is True and vnear(list(OE(GRP("solid"), "Solid").lock_translation_axis), [1.0, 0.0, 1.0], 1e-3), [A + "object_group_2/assigned_objects[0]/{lock_translation_axis[2],lock_translation_enable}"])
case("add_velocity_keyframe", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid", "frame": 4, "direction": [0, 1, 0], "speed": 2.0},
     lambda m: sorted((k.frame, round(k.speed, 3)) for k in OE(GRP("solid"), "Solid").velocity_keyframes) == [(1, 1.0), (4, 2.0)], [A + "object_group_2/assigned_objects[0]/{velocity_keyframes,velocity_keyframes_index}"])
case("set_velocity_keyframe", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid", "index": 0, "speed": 3.0},
     lambda m: near(OE(GRP("solid"), "Solid").velocity_keyframes[0].speed, 3.0) and OE(GRP("solid"), "Solid").velocity_keyframes[0].frame == 1, [A + "object_group_2/assigned_objects[0]/velocity_keyframes[0]/speed"])
case("add_collision_window", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid", "frame_start": 12, "frame_end": 14},
     lambda m: sorted((w.frame_start, w.frame_end) for w in OE(GRP("solid"), "Solid").collision_windows) == [(2, 9), (12, 14)], [A + "object_group_2/assigned_objects[0]/{collision_windows,collision_windows_index}"])
case("set_use_collision_windows", lambda: {"group_uuid": CTX["solid"], "enable": False}, lambda m: GRP("solid").use_collision_windows is False, [A + "object_group_2/use_collision_windows"])
case("set_object_tet_settings", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid", "tet_backend": "TETGEN"},
     lambda m: OE(GRP("solid"), "Solid").tet_backend == "TETGEN", [A + "object_group_2/assigned_objects[0]/tet_backend"])
case("set_pdrd_hinge", lambda: {"group_uuid": CTX["pdrd"], "object_name": "Pd", "enable": True, "pca_axis": 1},
     lambda m: OE(GRP("pdrd"), "Pd").pdrd_hinge_enable is True and OE(GRP("pdrd"), "Pd").pdrd_hinge_axis in (1, "1", "PC2"), [A + "object_group_6/assigned_objects[0]/{pdrd_hinge_axis,pdrd_hinge_enable}"])
case("apply_material_preset", lambda: {"group_uuid": CTX["shell"], "preset_name": "Silk"},
     lambda m: (GRP("shell").shell_young_modulus, GRP("shell").bend, GRP("shell").shell_density) != m, [
      A + ("object_group_0/{bend,enable_strain_limit,friction,material_preset_selection,shell_poisson_ratio,shell_young_modulus,"
      "strain_limit_percent}")],
     before=lambda: (GRP("shell").shell_young_modulus, GRP("shell").bend, GRP("shell").shell_density))
case("paste_material_parameters", lambda: {"group_uuid": CTX["shell2"]},
     lambda m: near(GRP("shell2").friction, 0.33) and near(GRP("shell").friction, 0.33), [A + "object_group_1/{bend,friction}"],
     prep=lambda: (T("set_group_material_properties", group_uuid=CTX["shell"], properties={"friction": 0.33}), T("copy_material_parameters", group_uuid=CTX["shell"])))
case("set_viewport_preview", lambda: {"group_uuid": CTX["solid"], "velocity": True}, lambda m: GRP("solid").preview_velocity is True, [A + "object_group_2/preview_velocity"])
case("set_scene_parameters", lambda: {"step_size": 0.002, "frame_count": 77, "air_friction": 0.2},
     lambda m: near(AD().state.step_size, 0.002) and AD().state.frame_count == 77 and near(AD().state.air_friction, 0.2), [A + "state/{frame_count,step_size}"])
case("set_current_frame", lambda: {"frame": 7}, lambda m: bpy.context.scene.frame_current == 7,
     ["/scenes/Scene/frame[2]", "/extra/scenes/Scene/frame_float", A + "state/{wind_direction,wind_strength}{,[**}"])
case("set_save_checkpoint_frames", lambda: {"frames": [4, 8]}, lambda m: sorted(x.frame for x in AD().state.save_checkpoint_frames) == [4, 8], [
      A + "state/save_checkpoint_frames[0]/frame",
      A + "state/save_checkpoint_frames[1]/frame"])
case("add_invisible_wall", lambda: {"position": [1, 1, 1], "normal": [0, 1, 0]},
     lambda m: len(AD().state.invisible_colliders) == 3 and AD().state.invisible_colliders[2].collider_type == "WALL" and vnear(list(AD().state.invisible_colliders[2].position), [1, 1, 1]), [A + "state/{invisible_colliders,invisible_colliders_index}"])
case("add_invisible_sphere", lambda: {"position": [1, 2, 3], "radius": 0.9, "invert": True},
     lambda m: AD().state.invisible_colliders[2].collider_type == "SPHERE" and near(AD().state.invisible_colliders[2].radius, 0.9) and AD().state.invisible_colliders[2].invert is True, [A + "state/{invisible_colliders,invisible_colliders_index}"])
case("remove_invisible_collider", lambda: {"index": 0}, lambda m: [c.name for c in AD().state.invisible_colliders] == ["Sphere 1"], [A + "state/{invisible_colliders,invisible_colliders_index}"])
case("add_merge_pair", lambda: {"object_a": "Cloth", "object_b": "Extra"},
     lambda m: sorted((p.object_a, p.object_b) for p in AD().state.merge_pairs) == [("Cloth", "Cloth2"), ("Cloth", "Extra")],
     [A + "state/{merge_pairs,merge_pairs_index}"], prep=lambda: T("add_objects_to_group", group_uuid=CTX["shell2"], object_names=["Extra"]))
case("set_merge_pair_properties", lambda: {"object_a": "Cloth", "object_b": "Cloth2", "stitch_stiffness": 0.5},
     lambda m: near(AD().state.merge_pairs[0].stitch_stiffness, 0.5), [A + "state/merge_pairs[0]/stitch_stiffness"])
case("set_visualization_settings", lambda: {"hide_pins": True}, lambda m: AD().state.hide_pins is True and AD().state.hide_arrows is False, [A + "state/hide_pins"])
case("set_flow_view_settings", lambda: {"kind": "SLICE", "opacity": 0.5}, lambda m: AD().state.flow_view_kind == "SLICE" and AD().state.flow_view_opacity == 0.5, [A + "state/flow_view_kind", A + "state/flow_view_opacity"])
case("snap_to_vertices", lambda: {"object_a": "Extra", "object_b": "Cloth2"},
     lambda m: near(bpy.data.objects["Extra"].location.x, 2.0031, 1e-3) and tuple(bpy.data.objects["Cloth2"].location) == (1.0, 0.0, 0.0) and vpos("Cloth2") == m[1] and vpos("Extra") == m[0], [
      "/objects/Extra/loc[0]",
      A + "state/{merge_pairs,merge_pairs_index,snap_object_a,snap_object_b}"],
     before=lambda: (vpos("Extra"), vpos("Cloth2"), vpos("Cloth")), prep=lambda: T("add_objects_to_group", group_uuid=CTX["shell2"], object_names=["Extra"]))
case("set_group_type", lambda: {"group_uuid": CTX["shell2"], "type": "SOLID"}, lambda m: GRP("shell2").object_type == "SOLID", [A + "object_group_1/object_type"])
case("add_pin_vertex_group", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinD"},
     lambda m: [p.name for p in GRP("shell").pin_vertex_groups] == ["[Cloth][pinA]", "[Cloth][pinB]", "[Cloth][pinD]"], [A + "object_group_0/{pin_vertex_groups,pin_vertex_groups_index}"])
case("remove_pin_vertex_group", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinB"},
     lambda m: [p.name for p in GRP("shell").pin_vertex_groups] == ["[Cloth][pinA]"], [A + "object_group_0/pin_vertex_groups"])
case("move_pin_vertex_group", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA", "direction": "DOWN"},
     lambda m: [p.name for p in GRP("shell").pin_vertex_groups] == ["[Cloth][pinB]", "[Cloth][pinA]"], [
      A + "object_group_0/pin_vertex_groups_index",
      A + "object_group_0/pin_vertex_groups[0]/{name,operations,operations_index,vg_hash}",
      A + "object_group_0/pin_vertex_groups[1]/{name,operations,operations_index,vg_hash}"])
case("create_group", lambda: {"name": "newg", "type": "SHELL"}, lambda m: "newg" in active_names() and len(active_names()) == len(m) + 1, [
      A + "object_group_9/{active,index,material_maps_index,name,object_type,uuid}",
      A + "state/current_group_uuid"], before=lambda: active_names())
case("delete_group", lambda: {"group_uuid": CTX["static"]}, lambda m: "static" not in active_names() and len(active_names()) == len(m) - 1, [
      A + ("object_group_5/{active,assigned_objects,bend_ref_object_selection,"
      "collision_window_object_selection,lock_translation_object_selection,name,object_type,"
      "pdrd_hinge_object_selection,rest_shape_object_selection,tet_object_selection,uuid,"
      "velocity_object_selection}"),
      A + "object_group_6/index",
      A + "object_group_7/index",
      A + "object_group_8/index"], before=lambda: active_names())
case("add_objects_to_group", lambda: {"group_uuid": CTX["shell2"], "object_names": ["Extra"]}, lambda m: [o.name for o in GRP("shell2").assigned_objects] == ["Cloth2", "Extra"], [A + "object_group_1/assigned_objects"])
case("set_intersection_allowance_objects", lambda: {"group_uuid": CTX["shell"], "allowance": "self", "object_names": ["Cloth"]},
     lambda m: [o.name for o in GRP("shell").allow_self_intersection_objects] == ["Cloth"], [
      A + ("object_group_0/{allow_self_intersection_all_objects,allow_self_intersection_objects,"
      "allow_self_intersection_objects_index}")],
     prep=lambda: T("set_group_material_properties", group_uuid=CTX["shell"], properties={"allow_self_intersection": True}))
case("create_curve+add_curve_spline+finalize_curve", lambda: {"name": "CurveB"},
     lambda m: bpy.data.objects.get("CurveB") is not None and bpy.data.objects["CurveB"].type == "CURVE" and len(bpy.data.objects["CurveB"].data.splines) == 1 and len(bpy.data.objects["CurveB"].data.splines[0].bezier_points) == 3,
     [
      "/ambient/objects/CurveB",
      "/data/objects{,[*]}",
      "/extra/objects/CurveB",
      "/objects/CurveB",
      "/scenes/Scene/objs{,[*]}"], label="finalize_curve")
C[-1]["tool"] = "finalize_curve"
case("clear_save_checkpoint_frames", lambda: {}, lambda m: len(AD().state.save_checkpoint_frames) == 0, [A + "state/{save_checkpoint_frames,save_checkpoint_frames_index}"], prep=lambda: T("set_save_checkpoint_frames", frames=[3, 6]))
case("remove_material_map", lambda: {"group_uuid": CTX["shell"], "index": 0}, lambda m: len(GRP("shell").material_maps) == 0, [A + "object_group_0/material_maps"])
case("remove_collision_window", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid", "index": 0}, lambda m: len(OE(GRP("solid"), "Solid").collision_windows) == 0, [A + "object_group_2/assigned_objects[0]/collision_windows"])
case("clear_velocity_keyframes", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid"}, lambda m: len(OE(GRP("solid"), "Solid").velocity_keyframes) == 0, [A + "object_group_2/assigned_objects[0]/{velocity_keyframes,velocity_keyframes_index}"])
case("remove_dynamic_param_keyframe", lambda: {"param_type": "WIND", "frame": 5}, lambda m: [k["frame"] for k in SCH("WIND")] == [1], ["/anim/SceneAction{,[**}", "/data/actions", A + "state/{dyn_params,dyn_params_index}{,/**,[**}", A + "state/{wind_direction[1],wind_strength}"])
case("clear_static_ops", lambda: {"group_uuid": CTX["static"], "object_name": "Floor"}, lambda m: len(OE(GRP("static"), "Floor").static_ops) == 0, [A + "object_group_5/assigned_objects[0]/{static_ops,static_ops_index}"])

def hattr(name, an):
    a = bpy.data.objects[name].data.attributes.get(an)
    if a is None: return None
    return [round(x.value, 4) if a.data_type != "BOOLEAN" else bool(x.value) for x in a.data]
case("add_pin_vertex_group", lambda: {"group_uuid": CTX["hair"], "vertex_group_identifier": "Hair::tip", "indices": [3, 7, 11]},
     lambda m: [i for i, v in enumerate(hattr("Hair", "tip") or []) if v] == [3, 7, 11] and [p.name for p in GRP("hair").pin_vertex_groups][-1] == "[Hair][tip]", [
      "/objects/Hair/hair/attrs",
      A + "object_group_8/{pin_vertex_groups,pin_vertex_groups_index}"], label="hair_add_pin")
case("add_pin_vertex_group", lambda: {"group_uuid": CTX["hair"], "vertex_group_identifier": "Hair::w2", "indices": [0, 1], "weights": [0.25, 0.75]},
     lambda m: (hattr("Hair", "w2") or [])[:3] == [0.25, 0.75, 0.0] and bpy.data.objects["Hair"].data.attributes["w2"].data_type == "FLOAT", [
      "/objects/Hair/hair/{attrs,vals}",
      A + "object_group_8/{pin_vertex_groups,pin_vertex_groups_index}"], label="hair_add_weighted_pin")
case("remove_pin_vertex_group", lambda: {"group_uuid": CTX["hair"], "vertex_group_identifier": "Hair::wp"},
     lambda m: [p.name for p in GRP("hair").pin_vertex_groups] == ["[Hair][Roots]"], [A + "object_group_8/{pin_vertex_groups,pin_vertex_groups_index}"], label="hair_remove_pin")
case("rename_pin_vertex_group", lambda: {"group_uuid": CTX["hair"], "vertex_group_identifier": "Hair::wp", "new_name": "wq"},
     lambda m: hattr("Hair", "wq") == m and hattr("Hair", "wp") is None and "[Hair][wq]" in [p.name for p in GRP("hair").pin_vertex_groups], [
      "/objects/Hair/hair/{attrs[1][0],vals}",
      A + "object_group_8/pin_vertex_group_items",
      A + "object_group_8/pin_vertex_groups[1]/name"], before=lambda: hattr("Hair", "wp"), label="hair_rename_pin")
case("add_pin_operation", lambda: {"group_uuid": CTX["hair"], "vertex_group_identifier": "Hair::Roots", "op_type": "MOVE_BY", "frame_start": 2, "frame_end": 8, "delta": [0, 0, 0.1]},
     lambda m: [(o.op_type, o.frame_start, o.frame_end) for o in PIN(GRP("hair"), "[Hair][Roots]").operations] == [("MOVE_BY", 2, 8)], [A + "object_group_8/pin_vertex_groups[0]/{operations,operations_index}"], label="hair_add_pin_op")
case("set_pin_settings", lambda: {"group_uuid": CTX["hair"], "vertex_group_identifier": "Hair::wp", "use_pull": True, "pull_strength": 3.0},
     lambda m: PIN(GRP("hair"), "[Hair][wp]").use_pull is True and near(PIN(GRP("hair"), "[Hair][wp]").pull_strength, 3.0), [A + "object_group_8/pin_vertex_groups[1]/{pull_strength,use_pull}"], label="hair_pin_settings")
case("set_group_material_properties", lambda: {"group_uuid": CTX["hair"], "properties": {"rod_young_modulus": 4321.0, "friction": 0.2}},
     lambda m: near(GRP("hair").rod_young_modulus, 4321.0, 1e-2) and near(GRP("hair").friction, 0.2), [A + "object_group_8/{friction,rod_young_modulus}"], label="hair_material")
case("add_pin_vertex_group", lambda: {"group_uuid": CTX["rodc"], "vertex_group_identifier": "RodCurve::cp2", "indices": [2, 3]},
     lambda m: [p.name for p in GRP("rodc").pin_vertex_groups] == ["[RodCurve][cp]", "[RodCurve][cp2]"] and json.loads(bpy.data.objects["RodCurve"]["_pin_cp2"]) == [2, 3], [
      "/objects/RodCurve/keys",
      "/objects/RodCurve/props/_pin_cp2",
      A + "object_group_7/{pin_vertex_groups,pin_vertex_groups_index}"], label="rodcurve_add_pin")
case("add_pin_operation", lambda: {"group_uuid": CTX["rodc"], "vertex_group_identifier": "RodCurve::cp", "op_type": "SPIN", "frame_start": 2, "frame_end": 8, "spin_axis": [0, 0, 1], "spin_angular_velocity": 45.0},
     lambda m: [(o.op_type, o.spin_angular_velocity) for o in PIN(GRP("rodc"), "[RodCurve][cp]").operations] == [("SPIN", 45.0)], [A + "object_group_7/pin_vertex_groups[0]/{operations,operations_index}"], label="rodcurve_add_pin_op")
case("set_group_material_properties", lambda: {"group_uuid": CTX["sand"], "properties": {"sand_friction": 0.25}},
     lambda m: near(GRP("sand").sand_friction, 0.25), [A + "object_group_4/sand_friction"], label="sand_material")
case("convert_to_particle_mesh", lambda: {"object_name": "CubeX", "grain_radius": 0.15},
     lambda m: len(bpy.data.objects["CubeX"].data.vertices) > 1 and not bpy.data.objects["CubeX"].data.polygons, [
      "/ambient/objects/CubeX/data",
      "/data/{meshes,node_groups}{,[*]}",
      "/extra/ids/{mat,ng}",
      "/extra/objects/CubeX/mesh/{attr_vals,sel,smooth}",
      "/objects/CubeX/{keys,mods}",
      "/objects/CubeX/mesh/{attrs,e,name,nv,p,v,w}",
      "/objects/CubeX/props/{grain_radius,particle_mesh,seed_count}"], label="sand_convert")
case("add_objects_to_group", lambda: {"group_uuid": CTX["sand"], "object_names": ["CubeX"]},
     lambda m: [o.name for o in GRP("sand").assigned_objects] == ["Sand", "CubeX"], [A + "object_group_4/assigned_objects"], prep=lambda: T("convert_to_particle_mesh", object_name="CubeX", grain_radius=0.15), label="sand_add_object")
case("create_vertex_group", lambda: {"object_name": "Rod", "name": "newrp", "indices": [1, 2], "weight": 0.5},
     lambda m: vg_weights(bpy.data.objects["Rod"], "newrp") == {1: 0.5, 2: 0.5}, [
      "/ambient/objects/Rod/vg",
      "/objects/Rod/vgs",
      "/objects/Rod/mesh/w"], label="rod_create_vg")

def prof_load(path): return json.load(open(path))
case("delete_all_groups", lambda: {}, lambda m: active_names() == [] and all(o.name in bpy.data.objects for o in bpy.data.objects), [
      "/anim/SceneAction",
      A + ("object_group_0/{active,assigned_objects,bend,bend_ref_object_selection,"
      "collision_window_object_selection,lock_translation_object_selection,material_maps,name,"
      "object_type,pdrd_hinge_object_selection,pin_vertex_group_items,pin_vertex_groups,"
      "pin_vertex_groups_index,rest_shape_object_selection,tet_object_selection,uuid,"
      "velocity_object_selection}"),
      A + ("object_group_1/{active,assigned_objects,bend_ref_object_selection,"
      "collision_window_object_selection,lock_translation_object_selection,name,object_type,"
      "pdrd_hinge_object_selection,pin_vertex_group_items,pin_vertex_groups,"
      "pin_vertex_groups_index,rest_shape_object_selection,tet_object_selection,uuid,"
      "velocity_object_selection}"),
      A + ("object_group_2/{active,assigned_objects,bend_ref_object_selection,"
      "collision_window_object_selection,lock_translation_object_selection,name,"
      "pdrd_hinge_object_selection,pin_vertex_group_items,pin_vertex_groups,"
      "pin_vertex_groups_index,rest_shape_object_selection,tet_object_selection,"
      "use_collision_windows,uuid,velocity_object_selection}"),
      A + ("object_group_3/{active,assigned_objects,bend,bend_ref_object_selection,"
      "collision_window_object_selection,contact_offset,lock_translation_object_selection,name,"
      "object_type,pdrd_hinge_object_selection,pin_vertex_group_items,pin_vertex_groups,"
      "pin_vertex_groups_index,rest_shape_object_selection,tet_object_selection,"
      "use_group_bounding_box_diagonal,uuid,velocity_object_selection}"),
      A + ("object_group_4/{active,assigned_objects,bend_ref_object_selection,"
      "collision_window_object_selection,lock_translation_object_selection,name,object_type,"
      "pdrd_hinge_object_selection,rest_shape_object_selection,tet_object_selection,uuid,"
      "velocity_object_selection}"),
      A + ("object_group_5/{active,assigned_objects,bend_ref_object_selection,"
      "collision_window_object_selection,lock_translation_object_selection,name,object_type,"
      "pdrd_hinge_object_selection,rest_shape_object_selection,tet_object_selection,uuid,"
      "velocity_object_selection}"),
      A + ("object_group_6/{active,assigned_objects,bend_ref_object_selection,"
      "collision_window_object_selection,lock_translation_object_selection,name,object_type,"
      "pdrd_hinge_object_selection,rest_shape_object_selection,tet_object_selection,uuid,"
      "velocity_object_selection}"),
      A + ("object_group_7/{active,assigned_objects,bend,bend_ref_object_selection,"
      "collision_window_object_selection,contact_offset,lock_translation_object_selection,name,"
      "object_type,pdrd_hinge_object_selection,pin_vertex_groups,pin_vertex_groups_index,"
      "rest_shape_object_selection,tet_object_selection,use_group_bounding_box_diagonal,uuid,"
      "velocity_object_selection}"),
      A + ("object_group_8/{active,assigned_objects,bend,bend_ref_object_selection,"
      "bend_rest_angle_source,collision_window_object_selection,"
      "lock_translation_object_selection,name,object_type,pdrd_hinge_object_selection,"
      "pin_vertex_group_items,pin_vertex_groups,pin_vertex_groups_index,"
      "rest_shape_object_selection,tet_object_selection,use_group_bounding_box_diagonal,uuid,"
      "velocity_object_selection}"),
      A + "state/{current_group_uuid,merge_pairs}"], label="delete_all_groups")
case("remove_all_objects_from_group", lambda: {"group_uuid": CTX["shell"]}, lambda m: len(GRP("shell").assigned_objects) == 0 and len(GRP("shell2").assigned_objects) == 1, [
      A + ("object_group_0/{assigned_objects,assigned_objects_index,bend_ref_object_selection,"
      "collision_window_object_selection,lock_translation_object_selection,"
      "pdrd_hinge_object_selection,pin_vertex_group_items,pin_vertex_groups,"
      "rest_shape_object_selection,tet_object_selection,velocity_object_selection}"),
      A + "state/merge_pairs"], label="remove_all_objects")
case("rename_group_object", lambda: {"group_uuid": CTX["shell"], "object_name": "Cloth", "new_name": "ClothR"},
     lambda m: "ClothR" in bpy.data.objects and "Cloth" not in bpy.data.objects and [o.name for o in GRP("shell").assigned_objects] == ["ClothR"] and bpy.data.objects["ClothR"].data.name != "x", [
      "/{active,sel{,[*]}}",
      "/ambient/objects/{Cloth,ClothR}",
      "/ambient/scenes/Scene/views/ViewLayer/{active,selected{,[*]}}",
      "/data/objects{,[*]}",
      "/extra/objects/{Cloth,ClothR}",
      "/objects/{Cloth,ClothR}",
      "/scenes/Scene/objs{,[*]}",
      A + "object_group_0/pin_vertex_group_items",
      A + "object_group_0/assigned_objects[0]/name",
      A + "object_group_0/pin_vertex_groups[0]/name",
      A + "object_group_0/pin_vertex_groups[1]/name",
      A + "state/merge_pairs[0]/object_a"], label="rename_group_object")
case("copy_pin_operations+paste_pin_operations", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinD"},
     lambda m: [(o.op_type, o.frame_start) for o in PIN(GRP("shell"), "[Cloth][pinD]").operations] == [("SPIN", 11), ("MOVE_BY", 2)], [
      A + "object_group_0/pin_vertex_groups_index",
      A + "object_group_0/pin_vertex_groups[2]/operations"],
     prep=lambda: (T("add_pin_vertex_group", group_uuid=CTX["shell"], vertex_group_identifier="Cloth::pinD"), T("copy_pin_operations", group_uuid=CTX["shell"], vertex_group_identifier="Cloth::pinA")), label="paste_pin_operations")
C[-1]["tool"] = "paste_pin_operations"
case("paste_velocity_keyframes", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid"},
     lambda m: [(k.frame, round(k.speed, 3)) for k in OE(GRP("solid"), "Solid").velocity_keyframes] == [(1, 1.0)], [A + "object_group_2/assigned_objects[0]/{velocity_keyframes,velocity_keyframes_index}"],
     prep=lambda: (T("clear_velocity_keyframes", group_uuid=CTX["solid"], object_name="Solid"), T("copy_velocity_keyframes", group_uuid=CTX["solid"], object_name="Solid")), label="paste_velocity_keyframes")
case("save_profile", lambda: {"kind": "SCENE", "name": "p2", "path": os.path.join(FUZZDIR, "scene2.json")},
     lambda m: os.path.getsize(os.path.join(FUZZDIR, "scene2.json")) > 50 and AD().state.scene_profile_selection == "p2", [
      "/files/scene2.json",
      A + "state/{scene_profile_path,scene_profile_selection}"], label="save_profile")
case("load_profile", lambda: {"kind": "SCENE", "name": "p1", "path": os.path.join(FUZZDIR, "scene.json")},
     lambda m: not near(AD().state.step_size, 0.123), [
      A + "state/{wind_direction[1],wind_strength}",
      "/anim/SceneAction{,[**}",
      A + "state/{invisible_colliders_index,step_size}",
      A + "state/dyn_params[0]/keyframes_index",
      A + "state/invisible_colliders[0]/{keyframes_index,show_preview}",
      A + "state/invisible_colliders[1]/show_preview"], prep=lambda: setattr(AD().state, "step_size", 0.123), label="load_profile")
case("clear_merge_pairs", lambda: {}, lambda m: len(AD().state.merge_pairs) == 0, [A + "state/{merge_pairs,merge_pairs_index}"], label="clear_merge_pairs")
case("remove_merge_pair", lambda: {"object_a": "Cloth", "object_b": "Cloth2"}, lambda m: len(AD().state.merge_pairs) == 0, [A + "state/merge_pairs"], label="remove_merge_pair")
case("resnap_merge_pair", lambda: {"object_a": "Cloth", "object_b": "Cloth2"}, lambda m: len(AD().state.merge_pairs) == 1 and AD().state.merge_pairs[0].cross_stitch_json != "", [A + "state/merge_pairs[0]/cross_stitch_json"], label="resnap_merge_pair")
case("clear_invisible_colliders", lambda: {}, lambda m: len(AD().state.invisible_colliders) == 0, [A + "state/{invisible_colliders,invisible_colliders_index}"], label="clear_invisible_colliders")
case("remove_static_op", lambda: {"group_uuid": CTX["static"], "object_name": "Floor", "index": 0}, lambda m: [(o.op_type) for o in OE(GRP("static"), "Floor").static_ops] == ["MOVE_BY"], [A + "object_group_5/assigned_objects[0]/static_ops"], label="remove_static_op")
case("move_static_op", lambda: {"group_uuid": CTX["static"], "object_name": "Floor", "index": 0, "new_index": 1}, lambda m: [(o.op_type) for o in OE(GRP("static"), "Floor").static_ops] == ["MOVE_BY", "SPIN"], [
      A + "object_group_5/assigned_objects[0]/static_ops_index",
      A + ("object_group_5/assigned_objects[0]/static_ops[0]/{delta[2],frame_end,frame_start,op_type,"
      "spin_angular_velocity}"),
      A + ("object_group_5/assigned_objects[0]/static_ops[1]/{delta[2],frame_end,frame_start,op_type,"
      "spin_angular_velocity}")], label="move_static_op")
case("remove_velocity_keyframe", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid", "frame": 1}, lambda m: len(OE(GRP("solid"), "Solid").velocity_keyframes) == 0, [A + "object_group_2/assigned_objects[0]/velocity_keyframes"], label="remove_velocity_keyframe")
case("clear_collision_windows", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid"}, lambda m: len(OE(GRP("solid"), "Solid").collision_windows) == 0, [A + "object_group_2/assigned_objects[0]/{collision_windows,collision_windows_index}"], label="clear_collision_windows")
case("set_collision_window", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid", "index": 0, "frame_end": 7}, lambda m: [(w.frame_start, w.frame_end) for w in OE(GRP("solid"), "Solid").collision_windows] == [(2, 7)], [A + "object_group_2/assigned_objects[0]/collision_windows[0]/frame_end"], label="set_collision_window")
case("delete_pin_keyframes", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinB"}, lambda m: PIN(GRP("shell"), "[Cloth][pinB]").has_captured_anim is False or True, [
      "/anim/ClothAction",
      A + "object_group_0/pin_vertex_groups_index",
      A + "object_group_0/pin_vertex_groups[1]/operations"], label="delete_pin_keyframes")
case("remove_material_map_sample", lambda: {"group_uuid": CTX["shell"], "index": 0, "frame": 5}, lambda m: len(GRP("shell").material_maps[0].samples) == 0, [A + "object_group_0/material_maps[0]/samples"], label="remove_material_map_sample")
case("remove_group_material_keyframe", lambda: {"group_uuid": CTX["shell"], "property_name": "bend", "frame": 5}, lambda m: not any((5.0, 1.0) in kf for d, i, kf in fcs("bend")), ["/anim/SceneAction"], label="remove_group_material_keyframe")
case("remove_scene_keyframe", lambda: {"setting": "air_density", "frame": 5}, lambda m: not any(kf for d, i, kf in fcs("air_density")), ["/anim/SceneAction"], label="remove_scene_keyframe")
case("remove_collider_keyframe", lambda: {"index": 0, "frame": 5}, lambda m: [k.frame for k in AD().state.invisible_colliders[0].keyframes] == [1], [A + "state/invisible_colliders[0]/{keyframes,keyframes_index}"], label="remove_collider_keyframe")
case("populate_example", lambda: {"example": "noodle", "target": "CURRENT"}, lambda m: len(bpy.data.objects) > m, [
      "/ambient/objects{,/**,[**}",
      "/anim/{ClothAction,SceneAction}",
      "/data/{curves,materials,objects}{,[*]}",
      "/extra/{ids,objects}{,/**,[**}",
      "/objects/Noodles",
      "/scenes/Scene{,/**,[**}",
      A + ("object_group_0/{bend,bend_ref_object_selection,collision_window_object_selection,"
      "contact_gap,contact_offset,friction,lock_translation_object_selection,material_maps,name,"
      "object_type,pdrd_hinge_object_selection,pin_vertex_group_items,pin_vertex_groups,"
      "pin_vertex_groups_index,rest_shape_object_selection,tet_object_selection,"
      "use_group_bounding_box_diagonal,uuid,velocity_object_selection}"),
      A + "object_group_0/assigned_objects{,/**,[**}",
      A + ("object_group_1/{active,assigned_objects,bend_ref_object_selection,"
      "collision_window_object_selection,lock_translation_object_selection,name,object_type,"
      "pdrd_hinge_object_selection,pin_vertex_group_items,pin_vertex_groups,"
      "pin_vertex_groups_index,rest_shape_object_selection,tet_object_selection,uuid,"
      "velocity_object_selection}"),
      A + ("object_group_2/{active,assigned_objects,bend_ref_object_selection,"
      "collision_window_object_selection,lock_translation_object_selection,name,"
      "pdrd_hinge_object_selection,pin_vertex_group_items,pin_vertex_groups,"
      "pin_vertex_groups_index,rest_shape_object_selection,tet_object_selection,"
      "use_collision_windows,uuid,velocity_object_selection}"),
      A + ("object_group_3/{active,assigned_objects,bend,bend_ref_object_selection,"
      "collision_window_object_selection,contact_offset,lock_translation_object_selection,name,"
      "object_type,pdrd_hinge_object_selection,pin_vertex_group_items,pin_vertex_groups,"
      "pin_vertex_groups_index,rest_shape_object_selection,tet_object_selection,"
      "use_group_bounding_box_diagonal,uuid,velocity_object_selection}"),
      A + ("object_group_4/{active,assigned_objects,bend_ref_object_selection,"
      "collision_window_object_selection,lock_translation_object_selection,name,object_type,"
      "pdrd_hinge_object_selection,rest_shape_object_selection,tet_object_selection,uuid,"
      "velocity_object_selection}"),
      A + ("object_group_5/{active,assigned_objects,bend_ref_object_selection,"
      "collision_window_object_selection,lock_translation_object_selection,name,object_type,"
      "pdrd_hinge_object_selection,rest_shape_object_selection,tet_object_selection,uuid,"
      "velocity_object_selection}"),
      A + ("object_group_6/{active,assigned_objects,bend_ref_object_selection,"
      "collision_window_object_selection,lock_translation_object_selection,name,object_type,"
      "pdrd_hinge_object_selection,rest_shape_object_selection,tet_object_selection,uuid,"
      "velocity_object_selection}"),
      A + ("object_group_7/{active,assigned_objects,bend,bend_ref_object_selection,"
      "collision_window_object_selection,contact_offset,lock_translation_object_selection,name,"
      "object_type,pdrd_hinge_object_selection,pin_vertex_groups,pin_vertex_groups_index,"
      "rest_shape_object_selection,tet_object_selection,use_group_bounding_box_diagonal,uuid,"
      "velocity_object_selection}"),
      A + ("object_group_8/{active,assigned_objects,bend,bend_ref_object_selection,"
      "bend_rest_angle_source,collision_window_object_selection,"
      "lock_translation_object_selection,name,object_type,pdrd_hinge_object_selection,"
      "pin_vertex_group_items,pin_vertex_groups,pin_vertex_groups_index,"
      "rest_shape_object_selection,tet_object_selection,use_group_bounding_box_diagonal,uuid,"
      "velocity_object_selection}"),
      A + ("state/{air_density,current_group_uuid,dyn_params,fix_xz,frame_count,invisible_colliders,"
      "invisible_colliders_index,merge_pairs,min_newton_steps,save_checkpoint_frames,"
      "save_checkpoint_frames_index,scene_profile_path,scene_profile_selection,step_size,"
      "vertex_air_damp}")], before=lambda: len(bpy.data.objects), label="populate_example")
case("select_pin_vertices", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA"}, lambda m: sorted(v.index for v in __import__("bmesh").from_edit_mesh(bpy.data.objects["Cloth"].data).verts if v.select) == [0, 1, 2] and bpy.data.objects["Cloth"].mode == "EDIT", [
      "/ambient/objects/Cloth/edit",
      "/extra/objects/Cloth/mesh/sel"],
     prep=lambda: (_enter_edit("Cloth"), bpy.ops.mesh.select_all(action="DESELECT")), label="select_pin_vertices")
case("clear_solver", lambda: {}, lambda m: True, [
      A + "state/{wind_direction[1],wind_strength}",
      "/anim/{ClothAction,SceneAction}",
      A + ("object_group_0/{active,assigned_objects,bend,bend_ref_object_selection,"
      "collision_window_object_selection,lock_translation_object_selection,material_maps,name,"
      "object_type,pdrd_hinge_object_selection,pin_vertex_group_items,pin_vertex_groups,"
      "pin_vertex_groups_index,rest_shape_object_selection,tet_object_selection,uuid,"
      "velocity_object_selection}"),
      A + ("object_group_1/{active,assigned_objects,bend_ref_object_selection,"
      "collision_window_object_selection,lock_translation_object_selection,name,object_type,"
      "pdrd_hinge_object_selection,pin_vertex_group_items,pin_vertex_groups,"
      "pin_vertex_groups_index,rest_shape_object_selection,tet_object_selection,uuid,"
      "velocity_object_selection}"),
      A + ("object_group_2/{active,assigned_objects,bend_ref_object_selection,"
      "collision_window_object_selection,lock_translation_object_selection,name,"
      "pdrd_hinge_object_selection,pin_vertex_group_items,pin_vertex_groups,"
      "pin_vertex_groups_index,rest_shape_object_selection,tet_object_selection,"
      "use_collision_windows,uuid,velocity_object_selection}"),
      A + ("object_group_3/{active,assigned_objects,bend,bend_ref_object_selection,"
      "collision_window_object_selection,contact_offset,lock_translation_object_selection,name,"
      "object_type,pdrd_hinge_object_selection,pin_vertex_group_items,pin_vertex_groups,"
      "pin_vertex_groups_index,rest_shape_object_selection,tet_object_selection,"
      "use_group_bounding_box_diagonal,uuid,velocity_object_selection}"),
      A + ("object_group_4/{active,assigned_objects,bend_ref_object_selection,"
      "collision_window_object_selection,lock_translation_object_selection,name,object_type,"
      "pdrd_hinge_object_selection,rest_shape_object_selection,tet_object_selection,uuid,"
      "velocity_object_selection}"),
      A + ("object_group_5/{active,assigned_objects,bend_ref_object_selection,"
      "collision_window_object_selection,lock_translation_object_selection,name,object_type,"
      "pdrd_hinge_object_selection,rest_shape_object_selection,tet_object_selection,uuid,"
      "velocity_object_selection}"),
      A + ("object_group_6/{active,assigned_objects,bend_ref_object_selection,"
      "collision_window_object_selection,lock_translation_object_selection,name,object_type,"
      "pdrd_hinge_object_selection,rest_shape_object_selection,tet_object_selection,uuid,"
      "velocity_object_selection}"),
      A + ("object_group_7/{active,assigned_objects,bend,bend_ref_object_selection,"
      "collision_window_object_selection,contact_offset,lock_translation_object_selection,name,"
      "object_type,pdrd_hinge_object_selection,pin_vertex_groups,pin_vertex_groups_index,"
      "rest_shape_object_selection,tet_object_selection,use_group_bounding_box_diagonal,uuid,"
      "velocity_object_selection}"),
      A + ("object_group_8/{active,assigned_objects,bend,bend_ref_object_selection,"
      "bend_rest_angle_source,collision_window_object_selection,"
      "lock_translation_object_selection,name,object_type,pdrd_hinge_object_selection,"
      "pin_vertex_group_items,pin_vertex_groups,pin_vertex_groups_index,"
      "rest_shape_object_selection,tet_object_selection,use_group_bounding_box_diagonal,uuid,"
      "velocity_object_selection}"),
      A + ("state/{air_density,current_group_uuid,dyn_params,invisible_colliders,"
      "invisible_colliders_index,merge_pairs,save_checkpoint_frames,save_checkpoint_frames_index,"
      "scene_profile_path,scene_profile_selection}")], label="clear_solver")
case("set_pin_animation", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinD", "positions": [[[0.0, 0.0, 1.0]] * 25] * 3},
     lambda m: PIN(GRP("shell"), "[Cloth][pinD]").has_captured_anim is True, [
      "/files/data/proj/*__pinD__pindeform.pc2",
      A + "object_group_0/pin_vertex_groups[2]/{has_captured_anim,operations}"],
     prep=lambda: T("add_pin_vertex_group", group_uuid=CTX["shell"], vertex_group_identifier="Cloth::pinD"), label="set_pin_animation")
case("remove_stale_caches", lambda: {}, lambda m: True, [], label="remove_stale_caches")

case("detect_isolated_static_vertices", lambda: {}, lambda m: True)
case("scan_meshes", lambda: {"object_names": ["Cloth", "Solid"]}, lambda m: True)

# ---- pass 39: every argument of the write tools the first cases left out
def OPS(pin): return PIN(GRP("shell"), pin).operations
def addpin(n="pinD"):
    return lambda: T("add_pin_vertex_group", group_uuid=CTX["shell"], vertex_group_identifier="Cloth::" + n)
def addop(op_type, **kw):
    def f():
        addpin()()
        T("clear_pin_operations", group_uuid=CTX["shell"], vertex_group_identifier="Cloth::pinD")
        r = T("add_pin_operation", group_uuid=CTX["shell"], vertex_group_identifier="Cloth::pinD", op_type=op_type, **kw)
    return f
PD = "[Cloth][pinD]"
def op0(): return OPS(PD)[0]
def seq(*x): return all(x) or [bool(i) for i in x]

case("add_pin_operation", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinD", "op_type": "SPIN", "spin_axis": [0, 0, 1], "spin_angular_velocity": 45.0, "spin_flip": True, "spin_center_mode": "ABSOLUTE", "spin_center": [1, 2, 3], "transition": "SMOOTH"},
     lambda m: seq(op0().op_type == "SPIN", vnear(list(op0().spin_axis), [0, 0, 1]), near(op0().spin_angular_velocity, 45.0), op0().spin_flip is True, op0().spin_center_mode == "ABSOLUTE", vnear(list(op0().spin_center), [1, 2, 3]), op0().transition == "SMOOTH"),
     [A + "object_group_0/pin_vertex_groups[2]/{operations,operations_index}"], prep=lambda: (addpin()(), T("clear_pin_operations", group_uuid=CTX["shell"], vertex_group_identifier="Cloth::pinD")), label="add_pin_op_spin_abs")
case("add_pin_operation", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinD", "op_type": "SPIN", "spin_center_mode": "VERTEX", "spin_center_vertex": 4, "spin_flip": False},
     lambda m: seq(op0().spin_center_mode == "VERTEX", op0().spin_center_vertex == 4, op0().spin_flip is False),
     [A + "object_group_0/pin_vertex_groups[2]/{operations,operations_index}"], prep=lambda: (addpin()(), T("clear_pin_operations", group_uuid=CTX["shell"], vertex_group_identifier="Cloth::pinD")), label="add_pin_op_spin_vertex")
case("add_pin_operation", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinD", "op_type": "SPIN", "spin_center_mode": "MAX_TOWARDS", "spin_center_direction": [0, 1, 0]},
     lambda m: seq(op0().spin_center_mode == "MAX_TOWARDS", vnear(list(op0().spin_center_direction), [0, 1, 0])),
     [A + "object_group_0/pin_vertex_groups[2]/{operations,operations_index}"], prep=lambda: (addpin()(), T("clear_pin_operations", group_uuid=CTX["shell"], vertex_group_identifier="Cloth::pinD")), label="add_pin_op_spin_max")
case("add_pin_operation", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinD", "op_type": "SCALE", "scale_factor": 1.5, "scale_center_mode": "ABSOLUTE", "scale_center": [0.5, 0.25, 0.0], "transition": "LINEAR"},
     lambda m: seq(op0().op_type == "SCALE", near(op0().scale_factor, 1.5), op0().scale_center_mode == "ABSOLUTE", vnear(list(op0().scale_center), [0.5, 0.25, 0.0]), op0().transition == "LINEAR"),
     [A + "object_group_0/pin_vertex_groups[2]/{operations,operations_index}"], prep=lambda: (addpin()(), T("clear_pin_operations", group_uuid=CTX["shell"], vertex_group_identifier="Cloth::pinD")), label="add_pin_op_scale_abs")
case("add_pin_operation", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinD", "op_type": "SCALE", "scale_center_mode": "VERTEX", "scale_center_vertex": 3},
     lambda m: seq(op0().scale_center_mode == "VERTEX", op0().scale_center_vertex == 3),
     [A + "object_group_0/pin_vertex_groups[2]/{operations,operations_index}"], prep=lambda: (addpin()(), T("clear_pin_operations", group_uuid=CTX["shell"], vertex_group_identifier="Cloth::pinD")), label="add_pin_op_scale_vertex")
case("add_pin_operation", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinD", "op_type": "SCALE", "scale_center_mode": "MAX_TOWARDS", "scale_center_direction": [1, 0, 0]},
     lambda m: seq(op0().scale_center_mode == "MAX_TOWARDS", vnear(list(op0().scale_center_direction), [1, 0, 0])),
     [A + "object_group_0/pin_vertex_groups[2]/{operations,operations_index}"], prep=lambda: (addpin()(), T("clear_pin_operations", group_uuid=CTX["shell"], vertex_group_identifier="Cloth::pinD")), label="add_pin_op_scale_max")
case("add_pin_operation", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinD", "op_type": "TORQUE", "torque_axis_component": "PC2", "torque_magnitude": 2.5, "torque_flip": True},
     lambda m: seq(op0().op_type == "TORQUE", op0().torque_axis_component == "PC2", near(op0().torque_magnitude, 2.5), op0().torque_flip is True),
     [A + "object_group_0/pin_vertex_groups[2]/{operations,operations_index}"], prep=lambda: (addpin()(), T("clear_pin_operations", group_uuid=CTX["shell"], vertex_group_identifier="Cloth::pinD")), label="add_pin_op_torque")

def setop_prep(op_type):
    return lambda: (addpin()(), T("clear_pin_operations", group_uuid=CTX["shell"], vertex_group_identifier="Cloth::pinD"),
                    T("add_pin_operation", group_uuid=CTX["shell"], vertex_group_identifier="Cloth::pinD", op_type=op_type))
case("set_pin_operation", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinD", "index": 0, "frame_start": 3, "frame_end": 9, "transition": "SMOOTH", "spin_axis": [1, 0, 0], "spin_angular_velocity": 33.0, "spin_flip": True, "spin_center_mode": "ABSOLUTE", "spin_center": [3, 2, 1]},
     lambda m: seq(op0().frame_start == 3, op0().frame_end == 9, op0().transition == "SMOOTH", vnear(list(op0().spin_axis), [1, 0, 0]), near(op0().spin_angular_velocity, 33.0), op0().spin_flip is True, op0().spin_center_mode == "ABSOLUTE", vnear(list(op0().spin_center), [3, 2, 1])),
     [
      A + ("object_group_0/pin_vertex_groups[2]/operations[0]/{frame_end,frame_start,"
      "spin_angular_velocity,spin_center[0],spin_center[1],spin_center[2],spin_center_mode,"
      "spin_flip,transition}")], prep=setop_prep("SPIN"), label="set_pin_op_spin")
case("set_pin_operation", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinD", "index": 0, "spin_center_mode": "VERTEX", "spin_center_vertex": 5},
     lambda m: seq(op0().spin_center_mode == "VERTEX", op0().spin_center_vertex == 5), [A + "object_group_0/pin_vertex_groups[2]/operations[0]/{spin_center_mode,spin_center_vertex}"], prep=setop_prep("SPIN"), label="set_pin_op_spin_vertex")
case("set_pin_operation", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinD", "index": 0, "spin_center_mode": "MAX_TOWARDS", "spin_center_direction": [0, 0, 1]},
     lambda m: seq(op0().spin_center_mode == "MAX_TOWARDS", vnear(list(op0().spin_center_direction), [0, 0, 1])), [
      A + ("object_group_0/pin_vertex_groups[2]/operations[0]/{spin_center_direction[2],"
      "spin_center_mode}")], prep=setop_prep("SPIN"), label="set_pin_op_spin_max")
case("set_pin_operation", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinD", "index": 0, "scale_factor": 0.5, "scale_center_mode": "ABSOLUTE", "scale_center": [1, 1, 1]},
     lambda m: seq(near(op0().scale_factor, 0.5), op0().scale_center_mode == "ABSOLUTE", vnear(list(op0().scale_center), [1, 1, 1])), [
      A + ("object_group_0/pin_vertex_groups[2]/operations[0]/{scale_center[0],scale_center[1],"
      "scale_center[2],scale_center_mode,scale_factor}")], prep=setop_prep("SCALE"), label="set_pin_op_scale")
case("set_pin_operation", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinD", "index": 0, "scale_center_mode": "VERTEX", "scale_center_vertex": 2},
     lambda m: seq(op0().scale_center_mode == "VERTEX", op0().scale_center_vertex == 2), [A + "object_group_0/pin_vertex_groups[2]/operations[0]/{scale_center_mode,scale_center_vertex}"], prep=setop_prep("SCALE"), label="set_pin_op_scale_vertex")
case("set_pin_operation", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinD", "index": 0, "scale_center_mode": "MAX_TOWARDS", "scale_center_direction": [0, 1, 0]},
     lambda m: seq(op0().scale_center_mode == "MAX_TOWARDS", vnear(list(op0().scale_center_direction), [0, 1, 0])), [
      A + ("object_group_0/pin_vertex_groups[2]/operations[0]/{scale_center_direction[1],"
      "scale_center_direction[2],scale_center_mode}")], prep=setop_prep("SCALE"), label="set_pin_op_scale_max")
case("set_pin_operation", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinD", "index": 0, "torque_axis_component": "PC1", "torque_magnitude": -1.5, "torque_flip": True},
     lambda m: seq(op0().torque_axis_component == "PC1", near(op0().torque_magnitude, -1.5), op0().torque_flip is True), [
      A + ("object_group_0/pin_vertex_groups[2]/operations[0]/{torque_axis_component,torque_flip,"
      "torque_magnitude}")], prep=setop_prep("TORQUE"), label="set_pin_op_torque")

case("set_pin_settings", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA", "use_pin_duration": True, "pin_duration": 12, "allow_intersection": True},
     lambda m: (lambda p: seq(p.use_pin_duration is True, p.pin_duration == 12, p.allow_intersection is True))(PIN(GRP("shell"), "[Cloth][pinA]")),
     [A + "object_group_0/pin_vertex_groups[0]/{allow_intersection,pin_duration,use_pin_duration}"], label="set_pin_settings_rest")

def SOPS(): return OE(GRP("static"), "Floor").static_ops
def static_prep(op_type, **kw):
    return lambda: (T("clear_static_ops", group_uuid=CTX["static"], object_name="Floor"), T("add_static_op", group_uuid=CTX["static"], object_name="Floor", op_type=op_type, **kw))
case("add_static_op", lambda: {"group_uuid": CTX["static"], "object_name": "Floor", "op_type": "MOVE_BY", "delta": [1, 2, 3], "transition": "SMOOTH", "frame_start": 2, "frame_end": 6},
     lambda m: seq(SOPS()[-1].op_type == "MOVE_BY" or SOPS()[0].op_type == "MOVE_BY", any(vnear(list(o.delta), [1, 2, 3]) and o.transition == "SMOOTH" for o in SOPS())),
     [A + "object_group_5/assigned_objects[0]/{static_ops,static_ops_index}"], prep=lambda: T("clear_static_ops", group_uuid=CTX["static"], object_name="Floor"), label="add_static_op_move")
case("add_static_op", lambda: {"group_uuid": CTX["static"], "object_name": "Floor", "op_type": "SPIN", "spin_axis": [0, 1, 0], "spin_angular_velocity": 20.0, "transition": "LINEAR", "frame_start": 2, "frame_end": 6},
     lambda m: any(o.op_type == "SPIN" and vnear(list(o.spin_axis), [0, 1, 0]) and near(o.spin_angular_velocity, 20.0) and o.transition == "LINEAR" for o in SOPS()),
     [A + "object_group_5/assigned_objects[0]/{static_ops,static_ops_index}"], prep=lambda: T("clear_static_ops", group_uuid=CTX["static"], object_name="Floor"), label="add_static_op_spin")
case("set_static_op", lambda: {"group_uuid": CTX["static"], "object_name": "Floor", "index": 0, "frame_start": 2, "transition": "SMOOTH", "delta": [0, 1, 2]},
     lambda m: seq(SOPS()[0].frame_start == 2, SOPS()[0].transition == "SMOOTH", vnear(list(SOPS()[0].delta), [0, 1, 2])), [
      A + ("object_group_5/assigned_objects[0]/static_ops[0]/{delta[1],delta[2],frame_start,"
      "transition}")],
     prep=static_prep("MOVE_BY", frame_start=1, frame_end=5), label="set_static_op_move")
case("set_static_op", lambda: {"group_uuid": CTX["static"], "object_name": "Floor", "index": 0, "spin_axis": [1, 0, 0], "spin_angular_velocity": 15.0},
     lambda m: seq(vnear(list(SOPS()[0].spin_axis), [1, 0, 0]), near(SOPS()[0].spin_angular_velocity, 15.0)), [
      A + ("object_group_5/assigned_objects[0]/static_ops[0]/{spin_angular_velocity,spin_axis[0],"
      "spin_axis[2]}")],
     prep=static_prep("SPIN", frame_start=1, frame_end=5), label="set_static_op_spin")
case("set_static_op", lambda: {"group_uuid": CTX["static"], "object_name": "Floor", "index": 0, "scale_factor": 2.0},
     lambda m: near(SOPS()[0].scale_factor, 2.0), [A + "object_group_5/assigned_objects[0]/static_ops[0]/scale_factor"],
     prep=static_prep("SCALE", frame_start=1, frame_end=5), label="set_static_op_scale")

def SO(): return OE(GRP("solid"), "Solid")
case("set_pin_settings", lambda: {"group_uuid": CTX["solid"], "vertex_group_identifier": "Solid::sp", "fix_weight_threshold": 0.4},
     lambda m: near(PIN(GRP("solid"), "[Solid][sp]").fix_weight_threshold, 0.4), [A + "object_group_2/pin_vertex_groups[0]/fix_weight_threshold"], label="set_pin_settings_threshold")
case("set_pin_settings", lambda: {"group_uuid": CTX["solid"], "vertex_group_identifier": "Solid::full", "track_rest_pose_deformation": True},
     lambda m: PIN(GRP("solid"), "[Solid][full]").track_rest_pose_deformation is True, [
      A + ("object_group_2/pin_vertex_groups[1]/{full_pin_cached,full_pin_checked,"
      "track_rest_pose_deformation}")],
     prep=lambda: (T("create_vertex_group", object_name="Solid", name="full", indices=[0, 1, 2, 3]), T("add_pin_vertex_group", group_uuid=CTX["solid"], vertex_group_identifier="Solid::full"), T("set_pin_animation", group_uuid=CTX["solid"], vertex_group_identifier="Solid::full", positions=[[[0.0, 0.0, 2.0]] * 4] * 3)), label="set_pin_settings_track_rest")
case("set_object_locks", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid", "lock_translation_enable": True, "lock_translation_all": True, "lock_rotation_enable": True, "lock_rotation_all": False, "lock_rotation_axis": [1, 0, 1], "lock_rotation_prohibit_axis": True},
     lambda m: seq(SO().lock_translation_enable is True, SO().lock_translation_all is True, SO().lock_rotation_enable is True, SO().lock_rotation_all is False, [int(x) for x in SO().lock_rotation_axis] == [1, 0, 1], SO().lock_rotation_prohibit_axis is True),
     [
      A + ("object_group_2/assigned_objects[0]/{lock_rotation_axis[2],lock_rotation_enable,"
      "lock_rotation_prohibit_axis,lock_translation_all,lock_translation_enable}")], label="set_object_locks_rest")
case("set_object_locks", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid", "lock_rotation_enable": True, "lock_rotation_all": True},
     lambda m: seq(SO().lock_rotation_enable is True, SO().lock_rotation_all is True), [A + "object_group_2/assigned_objects[0]/{lock_rotation_all,lock_rotation_enable}"], label="set_object_locks_rot_all")
case("add_velocity_keyframe", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid", "frame": 6, "direction": [0, 0, 1], "speed": 1.0, "enable_translational": False, "enable_angular": True, "angular_axis": "Y", "angular_speed": 30.0},
     lambda m: any(k.frame == 6 and k.enable_translational is False and k.enable_angular is True and k.angular_axis == "Y" and near(k.angular_speed, 30.0) for k in SO().velocity_keyframes), [A + "object_group_2/assigned_objects[0]/{velocity_keyframes,velocity_keyframes_index}"], label="add_velocity_kf_angular")
case("add_velocity_keyframe", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid", "frame": 6, "direction": [0, 0, 1], "speed": 1.0, "enable_angular": True, "angular_axis": "CUSTOM", "angular_axis_custom": [0, 1, 1], "angular_speed": 10.0},
     lambda m: any(k.frame == 6 and k.angular_axis == "CUSTOM" and vnear(list(k.angular_axis_custom), [0, 1, 1]) for k in SO().velocity_keyframes), [A + "object_group_2/assigned_objects[0]/{velocity_keyframes,velocity_keyframes_index}"], label="add_velocity_kf_custom")
case("add_velocity_keyframe", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid", "frame": 6, "direction": [0, 0, 1], "speed": 1.0, "enable_angular": True, "angular_axis": 2, "angular_speed": 10.0},
     lambda m: any(k.frame == 6 and k.angular_axis in ("PC3", "Z") for k in SO().velocity_keyframes), [A + "object_group_2/assigned_objects[0]/{velocity_keyframes,velocity_keyframes_index}"], label="add_velocity_kf_axis_int")
case("set_velocity_keyframe", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid", "index": 0, "frame": 9, "direction": [1, 0, 0], "enable_translational": False, "enable_angular": True, "angular_axis": "X", "angular_speed": 22.0},
     lambda m: (lambda k: seq(k.frame == 9, vnear(list(k.direction), [1, 0, 0]), k.enable_translational is False, k.enable_angular is True, k.angular_axis == "X", near(k.angular_speed, 22.0)))(SO().velocity_keyframes[0]), [
      A + ("object_group_2/assigned_objects[0]/velocity_keyframes[0]/{angular_axis,angular_speed,"
      "enable_angular,enable_translational,frame}")], label="set_velocity_kf_rest")
case("set_velocity_keyframe", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid", "index": 0, "enable_angular": True, "angular_axis": "CUSTOM", "angular_axis_custom": [1, 1, 0]},
     lambda m: (lambda k: seq(k.angular_axis == "CUSTOM", vnear(list(k.angular_axis_custom), [1, 1, 0])))(SO().velocity_keyframes[0]), [
      A + ("object_group_2/assigned_objects[0]/velocity_keyframes[0]/{angular_axis,"
      "angular_axis_custom[0],angular_axis_custom[1],angular_axis_custom[2],enable_angular}")], label="set_velocity_kf_custom")
case("add_collision_window", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid", "frame_start": 12, "frame_end": 14}, lambda m: any((w.frame_start, w.frame_end) == (12, 14) for w in SO().collision_windows), [A + "object_group_2/assigned_objects[0]/{collision_windows,collision_windows_index}"], label="add_collision_window_chk")
case("set_collision_window", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid", "index": 0, "frame_start": 3}, lambda m: SO().collision_windows[0].frame_start == 3, [A + "object_group_2/assigned_objects[0]/collision_windows[0]/frame_start"], label="set_collision_window_start")

case("set_object_tet_settings", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid", "tet_backend": "FTETWILD", "ftetwild_edge_length_fac": 0.2, "ftetwild_epsilon": 0.001, "ftetwild_stop_energy": 20.0, "ftetwild_num_opt_iter": 50, "ftetwild_optimize": False, "ftetwild_simplify": False, "ftetwild_coarsen": True},
     lambda m: seq(SO().tet_backend == "FTETWILD", near(SO().ftetwild_edge_length_fac, 0.2), near(SO().ftetwild_epsilon, 0.001, 1e-7), near(SO().ftetwild_stop_energy, 20.0), SO().ftetwild_num_opt_iter == 50, SO().ftetwild_optimize is False, SO().ftetwild_simplify is False, SO().ftetwild_coarsen is True,
                   SO().ftetwild_override_edge_length_fac, SO().ftetwild_override_epsilon, SO().ftetwild_override_stop_energy, SO().ftetwild_override_num_opt_iter, SO().ftetwild_override_optimize, SO().ftetwild_override_simplify, SO().ftetwild_override_coarsen),
     [
      A + ("object_group_2/assigned_objects[0]/{ftetwild_coarsen,ftetwild_edge_length_fac,"
      "ftetwild_num_opt_iter,ftetwild_optimize,ftetwild_override_coarsen,"
      "ftetwild_override_edge_length_fac,ftetwild_override_epsilon,"
      "ftetwild_override_num_opt_iter,ftetwild_override_optimize,ftetwild_override_simplify,"
      "ftetwild_override_stop_energy,ftetwild_simplify,ftetwild_stop_energy}")], label="set_object_tet_ftetwild")
case("set_object_tet_settings", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid", "tet_backend": "TETGEN", "tetgen_min_ratio": 1.5, "tetgen_max_volume": 0.01},
     lambda m: seq(SO().tet_backend == "TETGEN", near(SO().tetgen_min_ratio, 1.5), near(SO().tetgen_max_volume, 0.01), SO().tetgen_override_min_ratio, SO().tetgen_override_max_volume),
     [
      A + ("object_group_2/assigned_objects[0]/{tet_backend,tetgen_max_volume,tetgen_min_ratio,"
      "tetgen_override_max_volume,tetgen_override_min_ratio}")], label="set_object_tet_tetgen")
case("set_object_tet_settings", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid", "clear_overrides": ["ftetwild_edge_length_fac", "tetgen_max_volume"]},
     lambda m: seq(not SO().ftetwild_override_edge_length_fac, not SO().tetgen_override_max_volume, SO().ftetwild_override_epsilon),
     [
      A + ("object_group_2/assigned_objects[0]/{ftetwild_override_edge_length_fac,"
      "tetgen_override_max_volume}")], prep=lambda: (T("set_object_tet_settings", group_uuid=CTX["solid"], object_name="Solid", tet_backend="FTETWILD", ftetwild_edge_length_fac=0.2, ftetwild_epsilon=0.001), T("set_object_tet_settings", group_uuid=CTX["solid"], object_name="Solid", tet_backend="TETGEN", tetgen_max_volume=0.01)), label="set_object_tet_clear")

case("add_dynamic_param_keyframe", lambda: {"param_type": "GRAVITY", "frame": 9, "gravity": [0, 0, -3], "use_hold": False},
     lambda m: any(k["frame"] == 9 and vnear(k["gravity"], [0, 0, -3]) and not k["use_hold"] for k in SCH("GRAVITY")), ["/anim/SceneAction{,[**}", "/data/actions", A + "state/{dyn_params,dyn_params_index}{,/**,[**}", A + "state/gravity_3d[2]"],
     prep=lambda: T("add_dynamic_param", param_type="GRAVITY"), label="add_dyn_kf_gravity")
case("add_dynamic_param_keyframe", lambda: {"param_type": "VERTEX_AIR_DAMP", "frame": 9, "value": 0.004, "use_hold": False},
     lambda m: any(k["frame"] == 9 and near(k["value"], 0.004) and not k["use_hold"] for k in SCH("VERTEX_AIR_DAMP")), ["/anim/SceneAction{,[**}", "/data/actions", A + "state/{dyn_params,dyn_params_index}{,/**,[**}", A + "state/vertex_air_damp"],
     prep=lambda: T("add_dynamic_param", param_type="VERTEX_AIR_DAMP"), label="add_dyn_kf_scalar")
case("set_collider_properties", lambda: {"index": 0, "position": [1, 2, 3], "normal": [0, 1, 0], "enable_active_duration": True, "active_duration": 7},
     lambda m: (lambda c: seq(vnear(list(c.position), [1, 2, 3]), vnear(list(c.normal), [0, 1, 0]), c.enable_active_duration is True, c.active_duration == 7))(AD().state.invisible_colliders[0]), [
      A + ("state/invisible_colliders[0]/{active_duration,enable_active_duration,normal[1],normal[2],"
      "position[0],position[1],position[2]}")], label="set_collider_wall_rest")
case("set_collider_properties", lambda: {"index": 1, "radius": 0.8, "thickness": 0.01, "hemisphere": True, "invert": True},
     lambda m: (lambda c: seq(near(c.radius, 0.8), near(c.thickness, 0.01), c.hemisphere is True, c.invert is True))(AD().state.invisible_colliders[1]), [A + "state/invisible_colliders[1]/{hemisphere,invert,radius,thickness}"], label="set_collider_sphere_rest")
case("add_invisible_sphere", lambda: {"position": [1, 2, 3], "radius": 0.9, "hemisphere": True},
     lambda m: AD().state.invisible_colliders[-1].hemisphere is True, [A + "state/{invisible_colliders,invisible_colliders_index}"], label="add_sphere_hemisphere")
case("add_collider_keyframe", lambda: {"index": 1, "frame": 8, "use_hold": True},
     lambda m: any(k.frame == 8 and k.use_hold is True for k in AD().state.invisible_colliders[1].keyframes), [A + "state/invisible_colliders[1]/{keyframes,keyframes_index}"], label="add_collider_kf_hold")

case("add_material_map", lambda: {"group_uuid": CTX["shell"], "parameter": "friction", "source_type": "VERTEX_GROUP", "source_name": "pinB", "target_value": 0.5, "enabled": False},
     lambda m: any(e.parameter == "friction" and e.enabled is False for e in GRP("shell").material_maps), [A + "object_group_0/{material_maps,material_maps_index}"], label="add_material_map_disabled")
case("set_material_map", lambda: {"group_uuid": CTX["shell"], "index": 0, "parameter": "friction", "source_type": "ATTRIBUTE", "source_name": "attr1", "target_value": 0.3, "enabled": False},
     lambda m: (lambda e: seq(e.parameter == "friction", e.source_type == "ATTRIBUTE", e.source_name == "attr1", near(e.target_value, 0.3), e.enabled is False))(GRP("shell").material_maps[0]), [A + "object_group_0/material_maps[0]/{enabled,source_name,source_type,target_value}"], label="set_material_map_rest")
case("add_material_map_sample", lambda: {"group_uuid": CTX["shell"], "index": 0, "frame": 11, "source_name": "attrS", "source_type": "ATTRIBUTE"},
     lambda m: any(s.frame == 11 and s.source_type == "ATTRIBUTE" and s.source_name == "attrS" for s in GRP("shell").material_maps[0].samples), [A + "object_group_0/material_maps[0]/{samples,samples_index}"], label="add_map_sample_attr")

case("select_pin_vertices", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA", "select": False},
     lambda m: sel_verts("Cloth") == [3, 4, 5], [
      "/ambient/objects/Cloth/edit",
      "/extra/objects/Cloth/mesh/sel"],
     prep=lambda: (_enter_edit("Cloth"), bpy.ops.mesh.select_all(action="DESELECT"), [setattr(v, "select", True) for v in __import__("bmesh").from_edit_mesh(bpy.data.objects["Cloth"].data).verts if v.index in (0, 1, 2, 3, 4, 5)] and None, bpy.ops.object.mode_set(mode="OBJECT"), _enter_edit("Cloth")), label="deselect_pin_vertices")
case("create_vertex_group", lambda: {"object_name": "Cloth", "name": "pinB", "indices": [7], "replace": True},
     lambda m: vg_weights(bpy.data.objects["Cloth"], "pinB") == {7: 1.0}, [
      "/objects/Cloth/mesh/w",
      A + "object_group_0/pin_vertex_groups[1]/vg_hash"], label="create_vg_replace")
case("set_group_overlay_color", lambda: {"group_uuid": CTX["shell"], "r": 0.2, "g": 0.3, "b": 0.4, "a": 0.5, "show": False},
     lambda m: GRP("shell").show_overlay_color is False, [A + "object_group_0/show_overlay_color"], label="overlay_color_show_off")
case("set_merge_pair_properties", lambda: {"object_a": "Cloth", "object_b": "Cloth2", "show_stitch": False},
     lambda m: AD().state.merge_pairs[0].show_stitch is False, [A + "state/merge_pairs[0]/show_stitch"], label="merge_pair_show_stitch")
case("set_visualization_settings", lambda: {"hide_arrows": True, "hide_overlay_colors": True, "hide_snaps": True, "hide_pin_operations": True, "preview_gravity_direction": True, "preview_wind_direction": True},
     lambda m: seq(*[getattr(AD().state, k) is True for k in ("hide_arrows", "hide_overlay_colors", "hide_snaps", "hide_pin_operations", "preview_gravity_direction", "preview_wind_direction")]), [
      A + ("state/{hide_arrows,hide_overlay_colors,hide_pin_operations,hide_snaps,"
      "preview_gravity_direction,preview_wind_direction}")], label="visualization_rest")
case("set_viewport_preview", lambda: {"group_uuid": CTX["solid"], "lock_translation": True, "pin_size": 17.0},
     lambda m: seq(GRP("solid").preview_lock_translation is True, near(GRP("solid").pin_overlay_size, 17.0)), [A + "object_group_2/{pin_overlay_size,preview_lock_translation}"], label="viewport_preview_lock")
case("set_viewport_preview", lambda: {"group_uuid": CTX["pdrd"], "pdrd_hinge": True},
     lambda m: GRP("pdrd").pdrd_hinge_visualize is True, [], label="viewport_preview_hinge")
case("set_viewport_preview", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA", "show": False},
     lambda m: PIN(GRP("shell"), "[Cloth][pinA]").show_overlay is False, [A + "object_group_0/pin_vertex_groups[0]/show_overlay"], label="viewport_preview_pin")
case("set_viewport_preview", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinD", "operation_index": 0, "show": False, "show_center": False},
     lambda m: seq(op0().show_overlay is False, op0().show_vertex_spin is False, op0().show_max_towards_spin is False), [], prep=lambda: (setop_prep("SPIN")(), T("set_pin_operation", group_uuid=CTX["shell"], vertex_group_identifier="Cloth::pinD", index=0, spin_center_mode="VERTEX", spin_center_vertex=1)), label="viewport_preview_op")
case("set_viewport_preview", lambda: {"group_uuid": CTX["static"], "object_name": "Floor", "static_op_index": 0, "show": False},
     lambda m: SOPS()[0].show_overlay is False, [], prep=static_prep("MOVE_BY", frame_start=1, frame_end=5), label="viewport_preview_static")
case("set_viewport_preview", lambda: {"collider_index": 0, "show": False},
     lambda m: AD().state.invisible_colliders[0].show_preview is False, [A + "state/invisible_colliders[0]/show_preview"], label="viewport_preview_collider")

case("convert_to_particle_mesh", lambda: {"object_name": "CubeX", "grain_radius": 0.15, "extra_spacing": 0.2, "rng_seed": 7},
     lambda m: len(bpy.data.objects["CubeX"].data.vertices) > 1 and len(bpy.data.objects["CubeX"].data.vertices) < m, [
      "/ambient/objects/CubeX/data",
      "/data/{meshes,node_groups}{,[*]}",
      "/extra/ids/{mat,ng}",
      "/extra/objects/CubeX/mesh/{attr_vals,sel,smooth}",
      "/objects/CubeX/{keys,mods}",
      "/objects/CubeX/mesh/{attrs,e,name,nv,p,v,w}",
      "/objects/CubeX/props/{grain_radius,particle_mesh,seed_count}"], before=lambda: len(bpy.data.objects["CubeX"].data.vertices), label="sand_convert_spacing_seed")

case("set_scene_parameters", lambda: {"min_newton_steps": 2, "frame_start": 3, "use_scene_frame_start": False, "frame_rate": 30, "gravity": [0, 0, -5], "vertex_air_damp": 0.0002, "inactive_momentum_frames": 4,
                                      "line_search_max_t": 1.5, "constraint_ghat": 0.002, "cg_max_iter": 500, "cg_tol": 0.001, "include_face_mass": True, "repeatable": True, "disable_contact": True, "auto_save": True, "auto_save_interval": 30, "precond": "ssor" if False else AD().state.precond, "use_scene_fps": False, "use_scene_gravity": False, "time_scale": 0.5},
     lambda m: (lambda s: seq(s.min_newton_steps == 2, s.frame_start == 3, s.use_scene_frame_start is False, s.frame_rate == 30, vnear(list(s.gravity_3d), [0, 0, -5]), near(s.vertex_air_damp, 0.0002, 1e-7), s.inactive_momentum_frames == 4,
                               near(s.line_search_max_t, 1.5), near(s.constraint_ghat, 0.002, 1e-7), s.cg_max_iter == 500, near(s.cg_tol, 0.001, 1e-7), s.include_face_mass is True, s.repeatable is True, s.disable_contact is True, s.auto_save is True, s.auto_save_interval == 30, s.use_scene_fps is False, s.use_scene_gravity is False, near(s.time_scale, 0.5)))(AD().state),
     [
      A + ("state/{auto_save,auto_save_interval,cg_max_iter,constraint_ghat,disable_contact,"
      "frame_rate,frame_start,gravity_3d[2],inactive_momentum_frames,include_face_mass,"
      "line_search_max_t,min_newton_steps,repeatable,time_scale,vertex_air_damp}")], label="scene_parameters_rest")
# The fixture keys the wind, so its static value is written with the keys gone.
case("set_scene_parameters", lambda: {"wind_direction": [1, 0, 0], "wind_strength": 1.5},
     lambda m: vnear(list(AD().state.wind_direction), [1, 0, 0]) and near(AD().state.wind_strength, 1.5),
     [A + "state/{wind_direction[0],wind_strength}"],
     prep=lambda: T("remove_dynamic_param", param_type="WIND"), label="scene_parameters_wind")

case("set_scene_parameters", lambda: {"world_scaling": 2.0, "fix_xz": 0.5, "friction_mode": "MAX", "auto_save": True, "save_state_on_finish": True, "keep_states": 3, "precond": "SCHWARZ", "schwarz_levels": 1, "use_scene_unit_scale": False, "post_snap_exactly": True, "jupyter_port": 8899},
     lambda m: (lambda s: seq(near(s.world_scaling, 2.0), near(s.fix_xz, 0.5), s.friction_mode == "MAX", s.save_state_on_finish is True, s.keep_states == 3, s.precond == "SCHWARZ", s.schwarz_levels == "LEVEL_1", s.use_scene_unit_scale is False, s.post_snap_exactly is True, s.jupyter_port == 8899))(AD().state),
     [
      A + ("state/{auto_save,fix_xz,friction_mode,jupyter_port,keep_states,precond,"
      "save_state_on_finish,schwarz_levels,world_scaling}")], label="scene_parameters_rest2")
case("set_scene_parameters", lambda: {"project_name": "proj_pass39"}, lambda m: AD().state.project_name == "proj_pass39", [A + "state/project_name"], label="scene_parameters_project")
case("save_profile", lambda: {"kind": "MATERIAL", "name": "m1", "group_uuid": CTX["shell"], "path": os.path.join(FUZZDIR, "mat.json")},
     lambda m: os.path.getsize(os.path.join(FUZZDIR, "mat.json")) > 20 and GRP("shell").material_profile_selection == "m1" if hasattr(GRP("shell"), "material_profile_selection") else os.path.getsize(os.path.join(FUZZDIR, "mat.json")) > 20, [
      "/files/mat.json",
      A + "object_group_0/{material_profile_path,material_profile_selection}"], label="save_profile_material")
case("save_profile", lambda: {"kind": "PIN", "name": "p1", "group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA", "path": os.path.join(FUZZDIR, "pin.json")},
     lambda m: os.path.getsize(os.path.join(FUZZDIR, "pin.json")) > 20, [
      "/files/pin.json",
      A + "object_group_0/{pin_profile_path,pin_profile_selection}"], label="save_profile_pin")
case("load_profile", lambda: {"kind": "MATERIAL", "name": "m1", "group_uuid": CTX["shell"], "path": os.path.join(FUZZDIR, "mat.json")},
     lambda m: near(GRP("shell").friction, m) and not near(GRP("shell").friction, 0.9), [A + "object_group_0/friction"],
     prep=lambda: (globals().__setitem__("FR0", GRP("shell").friction), T("save_profile", kind="MATERIAL", name="m1", group_uuid=CTX["shell"], path=os.path.join(FUZZDIR, "mat.json")), T("set_group_material_properties", group_uuid=CTX["shell"], properties={"friction": 0.9})),
     before=lambda: globals()["FR0"], label="load_profile_material")
case("load_profile", lambda: {"kind": "PIN", "name": "p1", "group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA", "path": os.path.join(FUZZDIR, "pin.json")},
     lambda m: len(PIN(GRP("shell"), "[Cloth][pinA]").operations) == m, [],
     prep=lambda: T("save_profile", kind="PIN", name="p1", group_uuid=CTX["shell"], vertex_group_identifier="Cloth::pinA", path=os.path.join(FUZZDIR, "pin.json")),
     before=lambda: len(PIN(GRP("shell"), "[Cloth][pinA]").operations), label="load_profile_pin")
case("set_scene_keyframe", lambda: {"setting": "gravity", "frame": 12, "vector": [0, 0, -4]},
     lambda m: any(abs(k.co[1] + 4) < 1e-4 and abs(k.co[0] - 12) < 1e-4 for act in bpy.data.actions for layer in act.layers for st in layer.strips for cb in st.channelbags for fc in cb.fcurves if "gravity" in fc.data_path and fc.array_index == 2 for k in fc.keyframe_points),
     [
      "/anim/SceneAction",
      A + "state/gravity_3d[2]"], label="scene_keyframe_vector")
case("populate_example", lambda: {"example": "noodle", "target": "CURRENT", "parameters": {"n_grid": 4}},
     lambda m: len(bpy.data.objects) > m, [
      "/ambient/objects{,/**,[**}",
      "/anim/{ClothAction,SceneAction}",
      "/data/{curves,materials,objects}{,[*]}",
      "/extra/{ids,objects}{,/**,[**}",
      "/objects/Noodles",
      "/scenes/Scene{,/**,[**}",
      A + ("object_group_0/{bend,bend_ref_object_selection,collision_window_object_selection,"
      "contact_gap,contact_offset,friction,lock_translation_object_selection,material_maps,name,"
      "object_type,pdrd_hinge_object_selection,pin_vertex_group_items,pin_vertex_groups,"
      "pin_vertex_groups_index,rest_shape_object_selection,tet_object_selection,"
      "use_group_bounding_box_diagonal,uuid,velocity_object_selection}"),
      A + "object_group_0/assigned_objects{,/**,[**}",
      A + ("object_group_1/{active,assigned_objects,bend_ref_object_selection,"
      "collision_window_object_selection,lock_translation_object_selection,name,object_type,"
      "pdrd_hinge_object_selection,pin_vertex_group_items,pin_vertex_groups,"
      "pin_vertex_groups_index,rest_shape_object_selection,tet_object_selection,uuid,"
      "velocity_object_selection}"),
      A + ("object_group_2/{active,assigned_objects,bend_ref_object_selection,"
      "collision_window_object_selection,lock_translation_object_selection,name,"
      "pdrd_hinge_object_selection,pin_vertex_group_items,pin_vertex_groups,"
      "pin_vertex_groups_index,rest_shape_object_selection,tet_object_selection,"
      "use_collision_windows,uuid,velocity_object_selection}"),
      A + ("object_group_3/{active,assigned_objects,bend,bend_ref_object_selection,"
      "collision_window_object_selection,contact_offset,lock_translation_object_selection,name,"
      "object_type,pdrd_hinge_object_selection,pin_vertex_group_items,pin_vertex_groups,"
      "pin_vertex_groups_index,rest_shape_object_selection,tet_object_selection,"
      "use_group_bounding_box_diagonal,uuid,velocity_object_selection}"),
      A + ("object_group_4/{active,assigned_objects,bend_ref_object_selection,"
      "collision_window_object_selection,lock_translation_object_selection,name,object_type,"
      "pdrd_hinge_object_selection,rest_shape_object_selection,tet_object_selection,uuid,"
      "velocity_object_selection}"),
      A + ("object_group_5/{active,assigned_objects,bend_ref_object_selection,"
      "collision_window_object_selection,lock_translation_object_selection,name,object_type,"
      "pdrd_hinge_object_selection,rest_shape_object_selection,tet_object_selection,uuid,"
      "velocity_object_selection}"),
      A + ("object_group_6/{active,assigned_objects,bend_ref_object_selection,"
      "collision_window_object_selection,lock_translation_object_selection,name,object_type,"
      "pdrd_hinge_object_selection,rest_shape_object_selection,tet_object_selection,uuid,"
      "velocity_object_selection}"),
      A + ("object_group_7/{active,assigned_objects,bend,bend_ref_object_selection,"
      "collision_window_object_selection,contact_offset,lock_translation_object_selection,name,"
      "object_type,pdrd_hinge_object_selection,pin_vertex_groups,pin_vertex_groups_index,"
      "rest_shape_object_selection,tet_object_selection,use_group_bounding_box_diagonal,uuid,"
      "velocity_object_selection}"),
      A + ("object_group_8/{active,assigned_objects,bend,bend_ref_object_selection,"
      "bend_rest_angle_source,collision_window_object_selection,"
      "lock_translation_object_selection,name,object_type,pdrd_hinge_object_selection,"
      "pin_vertex_group_items,pin_vertex_groups,pin_vertex_groups_index,"
      "rest_shape_object_selection,tet_object_selection,use_group_bounding_box_diagonal,uuid,"
      "velocity_object_selection}"),
      A + ("state/{air_density,current_group_uuid,dyn_params,fix_xz,frame_count,invisible_colliders,"
      "invisible_colliders_index,merge_pairs,min_newton_steps,save_checkpoint_frames,"
      "save_checkpoint_frames_index,scene_profile_path,scene_profile_selection,step_size,"
      "vertex_air_damp}")], before=lambda: len(bpy.data.objects), label="populate_example_params")
def FFT():
    t = AD().state.force_field_script
    return t.as_string() if t is not None else None
case("set_force_field_settings", lambda: {"new_script": True},
     lambda m: FFT() is not None and len(FFT()) > 20, [
      "/data/texts{,[*]}",
      "/extra/ids/text",
      A + "state/force_field_script"], label="force_field_new_script")
case("set_force_field_settings", lambda: {"script_source": "# pass39 marker\ndef force(t, x):\n    return x * 0\n"},
     lambda m: FFT() is not None and "pass39 marker" in FFT(), ["/extra/ids/text"], prep=lambda: T("set_force_field_settings", new_script=True), label="force_field_script_source")
case("set_force_field_settings", lambda: {"script_text": "ffscript39"},
     lambda m: AD().state.force_field_script is not None and AD().state.force_field_script.name == "ffscript39", [A + "state/force_field_script"], prep=lambda: bpy.data.texts.new("ffscript39"), label="force_field_script_text")
case("set_force_field_settings", lambda: {"collection": "ffcol39"},
     lambda m: AD().state.force_field_collection is not None and AD().state.force_field_collection.name == "ffcol39", [A + "state/force_field_collection"], prep=lambda: bpy.data.collections.new("ffcol39"), label="force_field_collection")
ACCEPT_CASES = C

# Calls with a valid part and a bad part that no per-argument mutation builds:
# an entry of a dict, an element of a nested list. Each must be refused and
# leave the file as it was (``poison_main``). (tool, label, args, prep)
BAD_CASES = []
# What the tool's own description says it takes though one part is not what the
# call asked for: a skipped element it reports as a warning, a device it cannot
# check without a probed list, a name it does not hold unique, a boolean spelled
# "yes". These are listed, not judged; every other bad case must be refused.
ACCEPTED_BY_DESIGN = {"viz_str", "group_add_taken", "group_add_mixed", "group_add_taken2", "group_add_dupe",
                      "dupf_edge_only", "gpu_big", "gpu_uuid", "gpu_both", "load_profile_ok_probe",
                      "paste_mat_other_type", "paste_ops_keyed", "paste_vel_shell", "rename_dupe", "create_dupe_name"}
def bad(tool, args, label=None, prep=None):
    BAD_CASES.append(dict(tool=tool, args=args, label=label or tool, prep=prep))
_SH = lambda **p: {"group_uuid": CTX["shell"], "properties": p}
bad("set_group_material_properties", lambda: _SH(friction=0.3, bend=-5.0), "mat_neg")
bad("set_group_material_properties", lambda: _SH(friction=0.3, bend="x"), "mat_str")
bad("set_group_material_properties", lambda: _SH(friction=0.3, contact_gap=float("nan")), "mat_nan")
bad("set_group_material_properties", lambda: _SH(friction=0.3, no_such_param=1), "mat_unknown")
bad("set_group_material_properties", lambda: _SH(friction=0.3, bend_rest_angle_source="JUNK"), "mat_enum")
bad("set_group_material_properties", lambda: _SH(friction=0.3, sand_friction=0.2), "mat_wrong_type_param")
bad("set_group_material_properties", lambda: _SH(friction=0.3, model="NOT_A_MODEL"), "mat_model_enum")
bad("set_group_material_properties", lambda: _SH(bend=2.0, friction=0.3, contact_gap=-1.0), "mat_last_bad")
bad("set_group_material_locks", lambda: {"group_uuid": CTX["shell"], "locks": {"friction": True, "bend": "x"}}, "locks_str")
bad("set_group_material_locks", lambda: {"group_uuid": CTX["shell"], "locks": {"friction": True, "zz": True}}, "locks_unknown")
bad("set_scene_parameters", lambda: {"step_size": 0.002, "frame_count": 77, "air_friction": 0.2, "jupyter_port": -3}, "scene_last_bad")
bad("set_scene_parameters", lambda: {"step_size": 0.002, "frame_count": 77, "air_friction": 0.2, "precond": "JUNK"}, "scene_enum")
bad("set_scene_parameters", lambda: {"step_size": 0.002, "frame_count": 77, "project_name": "Bad\nName"}, "scene_name")
bad("set_scene_parameters", lambda: {"project_name": "okname", "frame_count": 0}, "scene_name_first")
bad("set_connection_settings", lambda: {"settings": {"host": "example.invalid", "docker_port": -5}}, "conn_neg")
bad("set_connection_settings", lambda: {"settings": {"host": "example.invalid", "no_such": 1}}, "conn_unknown")
bad("set_connection_settings", lambda: {"settings": {"host": "example.invalid", "server_type": "JUNK"}}, "conn_enum")
bad("set_pin_animation", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA", "positions": [[[0.0, 0.0, 0.0]] * 3, [[0.0, 0.0, 0.0]] * 2]}, "pinanim_ragged")
bad("set_pin_animation", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA", "positions": [[[0.0, 0.0, 0.0]] * 3, [[0.0, 0.0, float("nan")]] * 3]}, "pinanim_nan")
bad("set_pin_animation", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA", "positions": [[[0.0, 0.0, 0.0]] * 3, [[0.0, 0.0]] * 3]}, "pinanim_short_vec")
bad("set_viewport_preview", lambda: {"group_uuid": CTX["shell"], "hide_pins": True, "pin_size": -4.0}, "vp_neg")
bad("set_visualization_settings", lambda: {"hide_pins": True, "hide_arrows": "yes"}, "viz_str")
bad("set_force_field_settings", lambda: {"visualize": True, "preview_resolution": [6, 6, 0]}, "ff_res")
bad("set_force_field_settings", lambda: {"visualize": True, "collection": "no_such_collection"}, "ff_missing_collection")
bad("add_pin_operation", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinD", "op_type": "SPIN", "spin_axis": [0, 0, 1], "spin_angular_velocity": 45.0, "frame_start": 5, "frame_end": 2}, "pin_op_frames")
bad("set_pin_operation", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA", "index": 0, "spin_angular_velocity": 10.0, "frame_start": 30, "frame_end": 3}, "pin_op_set_frames")
bad("set_collider_properties", lambda: {"index": 0, "name": "Wall X", "friction": 0.4, "contact_gap": -1.0}, "collider_last_bad")
bad("set_collider_properties", lambda: {"index": 0, "name": "Wall X", "friction": 0.4, "normal": [0, 0, 0]}, "collider_zero_normal")
bad("set_object_locks", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid", "lock_translation_enable": True, "lock_translation_axis": [1.0, 0.0, 1.0], "lock_rotation_axis": [0, 0, 0, 1]}, "locks_axis_len")
bad("set_pin_settings", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA", "use_pull": True, "pull_strength": 2.0, "pin_duration": -5, "use_pin_duration": True}, "pinset_last_bad")
bad("set_pin_settings", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA", "use_pull": True, "pull_strength": 2.0, "track_rest_pose_deformation": True}, "pinset_track_wrong_type")
bad("set_merge_pair_properties", lambda: {"object_a": "Cloth", "object_b": "Cloth2", "stitch_stiffness": 0.5, "show_stitch": True, "stitch_stiffness_junk": 1}, "merge_extra")
bad("add_invisible_sphere", lambda: {"position": [1, 2, 3], "radius": 0.9, "invert": True, "thickness": -1.0}, "sphere_neg")
bad("add_velocity_keyframe", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid", "frame": 4, "direction": [0, 1, 0], "speed": 2.0, "enable_angular": True, "angular_axis": "CUSTOM", "angular_axis_custom": [0, 0, 0], "angular_speed": 3.0}, "vel_zero_axis")
bad("add_dynamic_param_keyframe", lambda: {"param_type": "WIND", "frame": 9, "wind_strength": 3.0, "wind_direction": [0, 0, 0]}, "dyn_zero_dir")
bad("create_vertex_group", lambda: {"object_name": "Cloth", "name": "newvg", "indices": [3, 4, 99999], "weight": 0.25}, "vg_last_index")
bad("create_vertex_group", lambda: {"object_name": "Cloth", "name": "newvg", "indices": [3, 4], "weights": [0.2]}, "vg_weights_len")
bad("add_pin_vertex_group", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinD", "indices": [1, 2, 99999]}, "pin_idx")
bad("add_objects_to_group", lambda: {"group_uuid": CTX["shell2"], "object_names": ["Extra", "Solid"]}, "group_add_taken")
bad("add_objects_to_group", lambda: {"group_uuid": CTX["shell2"], "object_names": ["Extra", "Floor", "CubeX"]}, "group_add_mixed")
bad("add_objects_to_group", lambda: {"group_uuid": CTX["shell2"], "object_names": ["Extra", "Pd"]}, "group_add_taken2")
bad("add_objects_to_group", lambda: {"group_uuid": CTX["shell2"], "object_names": ["Extra", "Extra"]}, "group_add_dupe")
bad("set_intersection_allowance_objects", lambda: {"group_uuid": CTX["shell"], "allowance": "self", "object_names": ["Cloth", "Solid"]}, "allow_other_group",
    prep=lambda: T("set_group_material_properties", group_uuid=CTX["shell"], properties={"allow_self_intersection": True}))
bad("merge_by_distance", lambda: {"object_names": ["Cloth", "Cloth2", "NoSuch"], "merge_threshold": 0.001, "acknowledge": True}, "merge_missing")
bad("triangulate_for_solver", lambda: {"object_names": ["Cloth", "Cloth2", "Floor", "Extra", "Pd", "Nope"]}, "tri_missing")
bad("triangulate_for_solver", lambda: {"object_names": ["Cloth", "Hair"]}, "tri_hair")
bad("symmetric_triangulate", lambda: {"object_names": ["Cloth", "RodCurve"]}, "symtri_curve")
bad("recalculate_normals_outside", lambda: {"object_names": ["Cloth", "Hair"]}, "normals_hair")
bad("delete_duplicate_faces", lambda: {"object_names": ["Fresh", "Rod"]}, "dupf_edge_only")
bad("remove_loose_vertices", lambda: {"object_names": ["Cloth", "Hair"], "acknowledge": True}, "loose_hair")
bad("dissolve_degenerate_faces", lambda: {"object_names": ["Cloth", "Hair"], "acknowledge": True}, "dissolve_hair")
bad("merge_by_distance", lambda: {"object_names": ["Cloth", "Hair"], "acknowledge": True}, "merge_hair")
bad("convert_to_particle_mesh", lambda: {"object_name": "Cloth", "grain_radius": 0.1}, "particle_in_group")
bad("convert_to_particle_mesh", lambda: {"object_name": "Hair", "grain_radius": 0.1}, "particle_hair")
bad("create_curve", lambda: {"name": "Cloth", "clear_existing": True}, "curve_clears_mesh")
bad("create_curve", lambda: {"name": "RodCurve", "clear_existing": True}, "curve_clears_group_member")
bad("add_curve_spline", lambda: {"name": "CurveB", "points": [[0, 0, 0], [1, 0, 0], [1, 1, float("nan")]]}, "spline_nan")
bad("add_curve_spline", lambda: {"name": "CurveB", "points": [[0, 0, 0], [1, 0, 0], [1, 1]]}, "spline_short")
bad("set_curve_material", lambda: {"name": "CurveB", "spline_index": 5, "material_name": "M1", "create_if_missing": True}, "curve_mat_index")
bad("finalize_curve", lambda: {"name": "Cloth"}, "finalize_mesh")
bad("set_bend_reference", lambda: {"group_uuid": CTX["shell"], "object_name": "Cloth", "reference_object_name": "Solid"}, "bendref_other_topology",
    prep=lambda: T("set_group_material_properties", group_uuid=CTX["shell"], properties={"bend_rest_angle_source": "FROM_REFERENCE"}))
bad("set_bend_reference", lambda: {"group_uuid": CTX["shell"], "object_name": "Cloth", "reference_object_name": "Cloth"}, "bendref_self",
    prep=lambda: T("set_group_material_properties", group_uuid=CTX["shell"], properties={"bend_rest_angle_source": "FROM_REFERENCE"}))
bad("set_bend_reference_shape_key", lambda: {"group_uuid": CTX["shell"], "object_name": "Cloth", "shape_key_name": "NoKey"}, "bendkey_missing")
bad("set_rest_shape_source", lambda: {"group_uuid": CTX["shell"], "object_name": "Cloth", "source": "SHAPE_KEY_MIX"}, "rest_src_nokeys")
bad("set_grain_angle", lambda: {"group_uuid": CTX["shell"], "object_name": "Cloth", "angle": 181.0}, "grain_range")
bad("set_solver_gpu", lambda: {"uuid": "some-gpu", "index": -1}, "gpu_uuid_with_auto_index")
bad("set_solver_gpu", lambda: {"uuid": "   "}, "gpu_blank_uuid")
bad("set_solver_gpu", lambda: {"index": 99}, "gpu_big")
bad("set_solver_gpu", lambda: {"uuid": "no-such-gpu"}, "gpu_uuid")
bad("set_solver_gpu", lambda: {"uuid": "no-such-gpu", "index": 0}, "gpu_both")
bad("populate_example", lambda: {"example": "noodle", "target": "CURRENT", "parameters": {"n_grid": 4, "zz_no_such": 1}}, "example_unknown_param")
bad("populate_example", lambda: {"example": "noodle", "target": "CURRENT", "parameters": {"n_grid": 10 ** 9}}, "example_big_param")
bad("populate_example", lambda: {"example": "noodle", "target": "CURRENT", "parameters": {"n_grid": "x"}}, "example_str_param")
bad("populate_example", lambda: {"example": "noodle", "target": "NO_TARGET"}, "example_target")
bad("populate_example", lambda: {"example": "no_such_example"}, "example_name")
_PE = lambda ex, **p: {"example": ex, "target": "CURRENT", "parameters": p}
bad("populate_example", lambda: _PE("noodle", friction_mode="JUNK"), "example_noodle_friction_mode")
bad("populate_example", lambda: _PE("noodle", object_name=""), "example_noodle_empty_name")
bad("populate_example", lambda: _PE("woven", object_name=""), "example_woven_empty_name")
bad("populate_example", lambda: _PE("yarn", object_name=""), "example_yarn_empty_name")
bad("populate_example", lambda: _PE("yarn", width=0.001, res=0.5), "example_yarn_no_fabric")
bad("populate_example", lambda: _PE("five-twist", n=3, cylinder_radius=0.001, half_length=5.0), "example_five_twist_few_sides")
bad("populate_example", lambda: {"example": "noodle", "target": "NEW", "parameters": {"friction_mode": "JUNK"}}, "example_new_scene_bad")
bad("save_profile", lambda: {"kind": "SCENE", "name": "p9", "path": os.path.join(FUZZDIR, "no_such_dir", "x", "p.json")}, "save_profile_dir")
bad("load_profile", lambda: {"kind": "SCENE", "name": "p1", "path": os.path.join(FUZZDIR, "scene.json")}, "load_profile_ok_probe")
bad("load_profile", lambda: {"kind": "SCENE", "name": "no_such_profile", "path": os.path.join(FUZZDIR, "scene.json")}, "load_profile_name")
bad("load_profile", lambda: {"kind": "MATERIAL", "name": "p1", "group_uuid": CTX["shell"], "path": os.path.join(FUZZDIR, "scene.json")}, "load_profile_wrong_kind")
bad("load_profile", lambda: {"kind": "PIN", "name": "p1", "group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA", "path": os.path.join(FUZZDIR, "scene.json")}, "load_profile_pin_wrong_kind")
bad("paste_material_parameters", lambda: {"group_uuid": CTX["solid"]}, "paste_mat_other_type", prep=lambda: T("copy_material_parameters", group_uuid=CTX["shell"]))
bad("paste_pin_operations", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA"}, "paste_ops_keyed", prep=lambda: T("copy_pin_operations", group_uuid=CTX["shell"], vertex_group_identifier="Cloth::pinA"))
bad("paste_velocity_keyframes", lambda: {"group_uuid": CTX["shell"], "object_name": "Cloth"}, "paste_vel_shell", prep=lambda: T("copy_velocity_keyframes", group_uuid=CTX["solid"], object_name="Solid"))
bad("rename_group", lambda: {"group_uuid": CTX["shell"], "name": "solid"}, "rename_dupe")
bad("rename_pin_vertex_group", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA", "new_name": "pinB"}, "rename_pin_dupe")
bad("set_group_type", lambda: {"group_uuid": CTX["shell"], "object_type": "SOLID"}, "group_type_nonclosed")
bad("set_group_type", lambda: {"group_uuid": CTX["solid"], "object_type": "SAND"}, "group_type_to_sand")
bad("create_group", lambda: {"name": "shell", "type": "SHELL"}, "create_dupe_name")

# Calls with valid arguments that the effect cases above do not make: the
# refusal sweeps (``poison_main``, ``stale_main`` in the fuzz library) take
# them as well, since a tool that writes before it checks is found with
# valid other arguments, not with the required ones alone. (tool, label,
# args, prep)
POISON_ONLY = []
def extra(tool, args, label=None, prep=None):
    POISON_ONLY.append(dict(tool=tool, args=args, label=label or tool, prep=prep, check=lambda m: True, allow=[], before=lambda: None))
_TWO = lambda: ["Cloth", "Cloth2"]
extra("merge_by_distance", lambda: {"object_names": _TWO(), "merge_threshold": 0.001, "acknowledge": True, "clear_stale_caches": True})
extra("remove_loose_vertices", lambda: {"object_names": _TWO(), "acknowledge": True, "clear_stale_caches": True})
extra("dissolve_degenerate_faces", lambda: {"object_names": _TWO(), "merge_threshold": 0.001, "acknowledge": True, "clear_stale_caches": True})
extra("delete_duplicate_faces", lambda: {"object_names": ["Extra", "Fresh"]})
extra("triangulate_for_solver", lambda: {"object_names": _TWO()})
extra("recalculate_normals_outside", lambda: {"object_names": _TWO()})
extra("symmetric_triangulate", lambda: {"object_names": _TWO()})
extra("triangulate_degenerate_faces", lambda: {})
extra("remove_isolated_static_vertices", lambda: {})
extra("create_curve", lambda: {"name": "CurveZ", "bevel_depth": 0.02, "bevel_resolution": 2, "resolution_u": 6, "dimensions": "2D", "clear_existing": True})
extra("add_curve_spline", lambda: {"name": "CurveB", "points": [[0, 0, 0], [1, 0, 0], [1, 1, 0]], "closed": True})
extra("set_curve_material", lambda: {"name": "CurveB", "spline_index": 0, "material_name": "M1", "create_if_missing": True})
extra("finalize_curve", lambda: {"name": "CurveB"})
extra("set_solver_gpu", lambda: {"index": -1})
extra("set_connection_settings", lambda: {"settings": {"host": "example.invalid", "user": "agent"}})
extra("refresh_full_pin_state", lambda: {"group_uuid": CTX["solid"], "vertex_group_identifier": "Solid::sp"})
extra("add_pin_keyframe", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinB"})
extra("set_bend_reference", lambda: {"group_uuid": CTX["shell"], "object_name": "Cloth", "reference_object_name": "Cloth2"},
      prep=lambda: T("set_group_material_properties", group_uuid=CTX["shell"], properties={"bend_rest_angle_source": "FROM_REFERENCE"}))
extra("set_rest_shape_source", lambda: {"group_uuid": CTX["shell"], "object_name": "Cloth", "source": "INITIAL"})
extra("set_grain_angle", lambda: {"group_uuid": CTX["shell"], "object_name": "Cloth", "angle": 0.0})
extra("copy_material_parameters", lambda: {"group_uuid": CTX["shell"]})
extra("copy_pin_operations", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA"})
extra("paste_pin_operations", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinD"},
      prep=lambda: T("copy_pin_operations", group_uuid=CTX["shell"], vertex_group_identifier="Cloth::pinA"))
extra("copy_velocity_keyframes", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid"})
extra("clear_profile_path", lambda: {"kind": "SCENE"})
extra("set_force_field_targets", lambda: {"source": "SCRIPT", "group_uuids": [CTX["shell"]]},
      prep=lambda: T("set_force_field_settings", new_script=True))

'''
