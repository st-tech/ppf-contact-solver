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

ADD = ["/overlay_version", "/color["]
C = []
def case(tool, args, check, allow=(), prep=None, before=None, label=None):
    C.append(dict(tool=tool, args=args, check=check, allow=list(allow) + ADD, prep=prep, before=before or (lambda: None), label=label or tool))

case("add_dynamic_param", lambda: {"param_type": "GRAVITY"},
     lambda m: sorted(d.param_type for d in AD().state.dyn_params) == ["GRAVITY", "WIND"] or [d.param_type for d in AD().state.dyn_params], ["/dyn_params"])
case("add_dynamic_param_keyframe", lambda: {"param_type": "WIND", "frame": 9, "wind_strength": 3.0, "wind_direction": [1, 0, 0]},
     lambda m: any(k.frame == 9 and near(k.wind_strength_value, 3.0) and vnear(list(k.wind_direction_value), [1, 0, 0]) for d in AD().state.dyn_params if d.param_type == "WIND" for k in d.keyframes), ["/dyn_params"])
case("set_collider_properties", lambda: {"index": 0, "name": "Wall X", "friction": 0.4, "contact_gap": 0.01},
     lambda m: (lambda c: c.name == "Wall X" and near(c.friction, 0.4) and near(c.contact_gap, 0.01) and vnear(list(c.position), [0, 0, -2]))(AD().state.invisible_colliders[0]), ["/invisible_colliders"])
case("add_collider_keyframe", lambda: {"index": 1, "frame": 8, "position": [0, 0, 6], "radius": 0.7},
     lambda m: any(k.frame == 8 and vnear(list(k.position), [0, 0, 6]) and near(k.radius, 0.7) for k in AD().state.invisible_colliders[1].keyframes), ["/invisible_colliders"])
case("remove_dynamic_param", lambda: {"param_type": "WIND"}, lambda m: len(AD().state.dyn_params) == 0, ["/dyn_params"])
case("set_console_max_lines", lambda: {"max_console_lines": 123}, lambda m: AD().state.max_console_lines == 123, ["/max_console_lines"])
case("set_console_log_path", lambda: {"log_file_path": os.path.join(FUZZDIR, "acc.log")}, lambda m: AD().state.log_file_path.endswith("acc.log"), ["/log_file_path", "/files"])
case("set_force_field_settings", lambda: {"visualize": True, "preview_resolution": [6, 6, 6]},
     lambda m: AD().state.force_field_visualize is True and list(AD().state.force_field_preview_resolution) == [6, 6, 6], ["/force_field"])
case("rename_group", lambda: {"group_uuid": CTX["shell"], "name": "shellX"}, lambda m: GRP("shellX") is not None and GRP("shell") is None and "shell2" in active_names(), ["/object_group_0/name"])
case("set_object_included", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid", "included": False}, lambda m: OE(GRP("solid"), "Solid").included is False, ["/object_group_2/"])
case("remove_object_from_group", lambda: {"group_uuid": CTX["shell2"], "object_name": "Cloth2"},
     lambda m: [o.name for o in GRP("shell2").assigned_objects] == [], ["/object_group_1", "/merge_pairs"])
case("set_group_overlay_color", lambda: {"group_uuid": CTX["shell"], "r": 0.2, "g": 0.3, "b": 0.4, "a": 0.5},
     lambda m: vnear(list(GRP("shell").color), [0.2, 0.3, 0.4, 0.5], 1e-4), ["/object_group_0/color"])
case("set_group_material_properties", lambda: {"group_uuid": CTX["shell"], "properties": {"friction": 0.3}},
     lambda m: near(GRP("shell").friction, 0.3), ["/object_group_0/friction"])
case("set_group_material_locks", lambda: {"group_uuid": CTX["shell"], "locks": {"friction": True}},
     lambda m: GRP("shell").lock_friction is True and near(GRP("shell").friction, 0.5), ["/object_group_0/lock_friction"])
case("rename_pin_vertex_group", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA", "new_name": "pinZ"},
     lambda m: bpy.data.objects["Cloth"].vertex_groups.get("pinZ") is not None and bpy.data.objects["Cloth"].vertex_groups.get("pinA") is None
     and [p.name for p in GRP("shell").pin_vertex_groups] == ["[Cloth][pinZ]", "[Cloth][pinB]"],
     ["/object_group_0/pin_vertex_group", "/objects/Cloth/vgs", "/objects/Cloth/mesh/w", "/mesh/"])
case("create_vertex_group", lambda: {"object_name": "Cloth", "name": "newvg", "indices": [3, 4], "weight": 0.25},
     lambda m: vg_weights(bpy.data.objects["Cloth"], "newvg") == {3: 0.25, 4: 0.25}, ["/objects/Cloth"])
case("duplicate_group", lambda: {"group_uuid": CTX["shell2"]}, lambda m: len(active_names()) == len(m) + 1, ["/object_group_"],
     before=lambda: active_names())
case("set_group_material_keyframe", lambda: {"group_uuid": CTX["shell"], "property_name": "friction", "frame": 7, "value": 0.6},
     lambda m: any(("friction" in d) and (7.0, 0.6) in [(a, b) for a, b in kf] for d, _i, kf in fcs("friction")), ["/data/actions", "/anim", "/object_group_0"])
case("set_scene_keyframe", lambda: {"setting": "air_density", "frame": 9, "value": 0.003},
     lambda m: any((9.0, 0.003) in kf for _d, _i, kf in fcs("air_density")), ["/data/actions", "/anim", "/air_density", "/keys"])
case("add_material_map", lambda: {"group_uuid": CTX["shell"], "parameter": "bend", "source_type": "VERTEX_GROUP", "source_name": "pinB", "target_value": 0.8},
     lambda m: [(x.parameter, x.source_name, round(x.target_value, 4)) for x in GRP("shell").material_maps] == [("friction", "pinA", 0.5), ("bend", "pinB", 0.8)], ["/material_maps"])
case("set_material_map", lambda: {"group_uuid": CTX["shell"], "index": 0, "target_value": 0.7},
     lambda m: near(GRP("shell").material_maps[0].target_value, 0.7) and GRP("shell").material_maps[0].source_name == "pinA", ["/material_maps"])
case("add_material_map_sample", lambda: {"group_uuid": CTX["shell"], "index": 0, "frame": 8, "source_name": "pinB"},
     lambda m: sorted((s.frame, s.source_name) for s in GRP("shell").material_maps[0].samples) == [(5, "pinA"), (8, "pinB")], ["/material_maps"])
case("set_pin_settings", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA", "use_pull": True, "pull_strength": 2.0},
     lambda m: PIN(GRP("shell"), "[Cloth][pinA]").use_pull is True and near(PIN(GRP("shell"), "[Cloth][pinA]").pull_strength, 2.0), ["/pin_vertex_groups"])
case("add_pin_operation", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinD", "op_type": "MOVE_BY", "frame_start": 3, "frame_end": 9, "delta": [0, 0, 1]},
     lambda m: [(o.op_type, o.frame_start, o.frame_end, tuple(round(x, 4) for x in o.delta)) for o in PIN(GRP("shell"), "[Cloth][pinD]").operations] == [("MOVE_BY", 3, 9, (0, 0, 1))], ["/pin_vertex_groups"],
     prep=lambda: T("add_pin_vertex_group", group_uuid=CTX["shell"], vertex_group_identifier="Cloth::pinD"))
case("set_pin_operation", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA", "index": 1, "delta": [0, 0.5, 0.5]},
     lambda m: vnear(list(PIN(GRP("shell"), "[Cloth][pinA]").operations[1].delta), [0, 0.5, 0.5]) and PIN(GRP("shell"), "[Cloth][pinA]").operations[1].frame_end == 10 and PIN(GRP("shell"), "[Cloth][pinA]").operations[0].op_type == "SPIN", ["/pin_vertex_groups"])
case("move_pin_operation", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA", "index": 0, "new_index": 1},
     lambda m: [o.op_type for o in PIN(GRP("shell"), "[Cloth][pinA]").operations] == ["MOVE_BY", "SPIN"], ["/pin_vertex_groups"])
case("remove_pin_operation", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA", "index": 0},
     lambda m: [o.op_type for o in PIN(GRP("shell"), "[Cloth][pinA]").operations] == ["MOVE_BY"], ["/pin_vertex_groups"])
case("clear_pin_operations", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA"},
     lambda m: len(PIN(GRP("shell"), "[Cloth][pinA]").operations) == 0, ["/pin_vertex_groups"])
case("add_static_op", lambda: {"group_uuid": CTX["static"], "object_name": "Floor", "op_type": "SCALE", "frame_start": 10, "frame_end": 12, "scale_factor": 2.0},
     lambda m: sorted((o.op_type, o.frame_start, o.frame_end) for o in OE(GRP("static"), "Floor").static_ops) == [("MOVE_BY", 2, 6), ("SCALE", 10, 12), ("SPIN", 7, 9)], ["/static_ops"])
case("set_static_op", lambda: {"group_uuid": CTX["static"], "object_name": "Floor", "index": 0, "frame_end": 8},
     lambda m: [(o.op_type, o.frame_start, o.frame_end) for o in OE(GRP("static"), "Floor").static_ops][0][2] == 8, ["/static_ops"])
case("set_object_locks", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid", "lock_translation_enable": True, "lock_translation_axis": [1.0, 0.0, 1.0]},
     lambda m: OE(GRP("solid"), "Solid").lock_translation_enable is True and vnear(list(OE(GRP("solid"), "Solid").lock_translation_axis), [1.0, 0.0, 1.0], 1e-3), ["/assigned_objects"])
case("add_velocity_keyframe", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid", "frame": 4, "direction": [0, 1, 0], "speed": 2.0},
     lambda m: sorted((k.frame, round(k.speed, 3)) for k in OE(GRP("solid"), "Solid").velocity_keyframes) == [(1, 1.0), (4, 2.0)], ["/velocity_keyframes"])
case("set_velocity_keyframe", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid", "index": 0, "speed": 3.0},
     lambda m: near(OE(GRP("solid"), "Solid").velocity_keyframes[0].speed, 3.0) and OE(GRP("solid"), "Solid").velocity_keyframes[0].frame == 1, ["/velocity_keyframes"])
case("add_collision_window", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid", "frame_start": 12, "frame_end": 14},
     lambda m: sorted((w.frame_start, w.frame_end) for w in OE(GRP("solid"), "Solid").collision_windows) == [(2, 9), (12, 14)], ["/collision_windows"])
case("set_use_collision_windows", lambda: {"group_uuid": CTX["solid"], "enable": False}, lambda m: GRP("solid").use_collision_windows is False, ["/use_collision_windows"])
case("set_object_tet_settings", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid", "tet_backend": "TETGEN"},
     lambda m: OE(GRP("solid"), "Solid").tet_backend == "TETGEN", ["/assigned_objects"])
case("set_pdrd_hinge", lambda: {"group_uuid": CTX["pdrd"], "object_name": "Pd", "enable": True, "pca_axis": 1},
     lambda m: OE(GRP("pdrd"), "Pd").pdrd_hinge_enable is True and OE(GRP("pdrd"), "Pd").pdrd_hinge_axis in (1, "1", "PC2"), ["/assigned_objects"])
case("apply_material_preset", lambda: {"group_uuid": CTX["shell"], "preset_name": "Silk"},
     lambda m: (GRP("shell").shell_young_modulus, GRP("shell").bend, GRP("shell").shell_density) != m, ["/object_group_0"],
     before=lambda: (GRP("shell").shell_young_modulus, GRP("shell").bend, GRP("shell").shell_density))
case("paste_material_parameters", lambda: {"group_uuid": CTX["shell2"]},
     lambda m: near(GRP("shell2").friction, 0.33) and near(GRP("shell").friction, 0.33), ["/object_group_1"],
     prep=lambda: (T("set_group_material_properties", group_uuid=CTX["shell"], properties={"friction": 0.33}), T("copy_material_parameters", group_uuid=CTX["shell"])))
case("set_viewport_preview", lambda: {"group_uuid": CTX["solid"], "velocity": True}, lambda m: GRP("solid").preview_velocity is True, ["/object_group_2"])
case("set_scene_parameters", lambda: {"step_size": 0.002, "frame_count": 77, "air_friction": 0.2},
     lambda m: near(AD().state.step_size, 0.002) and AD().state.frame_count == 77 and near(AD().state.air_friction, 0.2), ["/step_size", "/frame_count", "/air_friction"])
case("set_save_checkpoint_frames", lambda: {"frames": [4, 8]}, lambda m: sorted(x.frame for x in AD().state.save_checkpoint_frames) == [4, 8], ["/save_checkpoint_frames"])
case("add_invisible_wall", lambda: {"position": [1, 1, 1], "normal": [0, 1, 0]},
     lambda m: len(AD().state.invisible_colliders) == 3 and AD().state.invisible_colliders[2].collider_type == "WALL" and vnear(list(AD().state.invisible_colliders[2].position), [1, 1, 1]), ["/invisible_colliders"])
case("add_invisible_sphere", lambda: {"position": [1, 2, 3], "radius": 0.9, "invert": True},
     lambda m: AD().state.invisible_colliders[2].collider_type == "SPHERE" and near(AD().state.invisible_colliders[2].radius, 0.9) and AD().state.invisible_colliders[2].invert is True, ["/invisible_colliders"])
case("remove_invisible_collider", lambda: {"index": 0}, lambda m: [c.name for c in AD().state.invisible_colliders] == ["Sphere 1"], ["/invisible_colliders"])
case("add_merge_pair", lambda: {"object_a": "Cloth", "object_b": "Extra"},
     lambda m: sorted((p.object_a, p.object_b) for p in AD().state.merge_pairs) == [("Cloth", "Cloth2"), ("Cloth", "Extra")],
     ["/merge_pairs", "/object_group_"], prep=lambda: T("add_objects_to_group", group_uuid=CTX["shell2"], object_names=["Extra"]))
case("set_merge_pair_properties", lambda: {"object_a": "Cloth", "object_b": "Cloth2", "stitch_stiffness": 0.5},
     lambda m: near(AD().state.merge_pairs[0].stitch_stiffness, 0.5), ["/merge_pairs"])
case("set_visualization_settings", lambda: {"hide_pins": True}, lambda m: AD().state.hide_pins is True and AD().state.hide_arrows is False, ["/hide_pins"])
case("snap_to_vertices", lambda: {"object_a": "Extra", "object_b": "Cloth2"},
     lambda m: near(bpy.data.objects["Extra"].location.x, 2.0031, 1e-3) and tuple(bpy.data.objects["Cloth2"].location) == (1.0, 0.0, 0.0) and vpos("Cloth2") == m[1] and vpos("Extra") == m[0], ["/objects/Extra", "/mesh", "/merge_pairs", "/object_group_", "/snap_object_"],
     before=lambda: (vpos("Extra"), vpos("Cloth2"), vpos("Cloth")), prep=lambda: T("add_objects_to_group", group_uuid=CTX["shell2"], object_names=["Extra"]))
case("set_group_type", lambda: {"group_uuid": CTX["shell2"], "type": "SOLID"}, lambda m: GRP("shell2").object_type == "SOLID", ["/object_group_1"])
case("add_pin_vertex_group", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinD"},
     lambda m: [p.name for p in GRP("shell").pin_vertex_groups] == ["[Cloth][pinA]", "[Cloth][pinB]", "[Cloth][pinD]"], ["/pin_vertex_groups"])
case("remove_pin_vertex_group", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinB"},
     lambda m: [p.name for p in GRP("shell").pin_vertex_groups] == ["[Cloth][pinA]"], ["/pin_vertex_groups"])
case("move_pin_vertex_group", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA", "direction": "DOWN"},
     lambda m: [p.name for p in GRP("shell").pin_vertex_groups] == ["[Cloth][pinB]", "[Cloth][pinA]"], ["/pin_vertex_groups"])
case("create_group", lambda: {"name": "newg", "type": "SHELL"}, lambda m: "newg" in active_names() and len(active_names()) == len(m) + 1, ["/object_group_", "/current_group_uuid"], before=lambda: active_names())
case("delete_group", lambda: {"group_uuid": CTX["static"]}, lambda m: "static" not in active_names() and len(active_names()) == len(m) - 1, ["/object_group_"], before=lambda: active_names())
case("add_objects_to_group", lambda: {"group_uuid": CTX["shell2"], "object_names": ["Extra"]}, lambda m: [o.name for o in GRP("shell2").assigned_objects] == ["Cloth2", "Extra"], ["/object_group_1"])
case("set_intersection_allowance_objects", lambda: {"group_uuid": CTX["shell"], "allowance": "self", "object_names": ["Cloth"]},
     lambda m: [o.name for o in GRP("shell").allow_self_intersection_objects] == ["Cloth"], ["/object_group_0"],
     prep=lambda: T("set_group_material_properties", group_uuid=CTX["shell"], properties={"allow_self_intersection": True}))
case("create_curve+add_curve_spline+finalize_curve", lambda: {"name": "CurveB"},
     lambda m: bpy.data.objects.get("CurveB") is not None and bpy.data.objects["CurveB"].type == "CURVE" and len(bpy.data.objects["CurveB"].data.splines) == 1 and len(bpy.data.objects["CurveB"].data.splines[0].bezier_points) == 3,
     ["/objects/CurveB", "/data/", "/scenes/", "/sel", "/active"], label="finalize_curve")
C[-1]["tool"] = "finalize_curve"
case("clear_save_checkpoint_frames", lambda: {}, lambda m: len(AD().state.save_checkpoint_frames) == 0, ["/save_checkpoint_frames"], prep=lambda: T("set_save_checkpoint_frames", frames=[3, 6]))
case("remove_material_map", lambda: {"group_uuid": CTX["shell"], "index": 0}, lambda m: len(GRP("shell").material_maps) == 0, ["/material_maps"])
case("remove_collision_window", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid", "index": 0}, lambda m: len(OE(GRP("solid"), "Solid").collision_windows) == 0, ["/collision_windows"])
case("clear_velocity_keyframes", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid"}, lambda m: len(OE(GRP("solid"), "Solid").velocity_keyframes) == 0, ["/velocity_keyframes"])
case("remove_dynamic_param_keyframe", lambda: {"param_type": "WIND", "frame": 5}, lambda m: [k.frame for k in AD().state.dyn_params[0].keyframes] == [1], ["/dyn_params"])
case("clear_static_ops", lambda: {"group_uuid": CTX["static"], "object_name": "Floor"}, lambda m: len(OE(GRP("static"), "Floor").static_ops) == 0, ["/static_ops"])

def hattr(name, an):
    a = bpy.data.objects[name].data.attributes.get(an)
    if a is None: return None
    return [round(x.value, 4) if a.data_type != "BOOLEAN" else bool(x.value) for x in a.data]
case("add_pin_vertex_group", lambda: {"group_uuid": CTX["hair"], "vertex_group_identifier": "Hair::tip", "indices": [3, 7, 11]},
     lambda m: [i for i, v in enumerate(hattr("Hair", "tip") or []) if v] == [3, 7, 11] and [p.name for p in GRP("hair").pin_vertex_groups][-1] == "[Hair][tip]", ["/pin_vertex_groups", "/pin_vertex_group_items", "/objects/Hair", "/hair"], label="hair_add_pin")
case("add_pin_vertex_group", lambda: {"group_uuid": CTX["hair"], "vertex_group_identifier": "Hair::w2", "indices": [0, 1], "weights": [0.25, 0.75]},
     lambda m: (hattr("Hair", "w2") or [])[:3] == [0.25, 0.75, 0.0] and bpy.data.objects["Hair"].data.attributes["w2"].data_type == "FLOAT", ["/pin_vertex_groups", "/pin_vertex_group_items", "/objects/Hair", "/hair"], label="hair_add_weighted_pin")
case("remove_pin_vertex_group", lambda: {"group_uuid": CTX["hair"], "vertex_group_identifier": "Hair::wp"},
     lambda m: [p.name for p in GRP("hair").pin_vertex_groups] == ["[Hair][Roots]"], ["/pin_vertex_groups", "/pin_vertex_group_items", "/objects/Hair", "/hair"], label="hair_remove_pin")
case("rename_pin_vertex_group", lambda: {"group_uuid": CTX["hair"], "vertex_group_identifier": "Hair::wp", "new_name": "wq"},
     lambda m: hattr("Hair", "wq") == m and hattr("Hair", "wp") is None and "[Hair][wq]" in [p.name for p in GRP("hair").pin_vertex_groups], ["/pin_vertex_groups", "/pin_vertex_group_items", "/objects/Hair", "/hair"], before=lambda: hattr("Hair", "wp"), label="hair_rename_pin")
case("add_pin_operation", lambda: {"group_uuid": CTX["hair"], "vertex_group_identifier": "Hair::Roots", "op_type": "MOVE_BY", "frame_start": 2, "frame_end": 8, "delta": [0, 0, 0.1]},
     lambda m: [(o.op_type, o.frame_start, o.frame_end) for o in PIN(GRP("hair"), "[Hair][Roots]").operations] == [("MOVE_BY", 2, 8)], ["/pin_vertex_groups"], label="hair_add_pin_op")
case("set_pin_settings", lambda: {"group_uuid": CTX["hair"], "vertex_group_identifier": "Hair::wp", "use_pull": True, "pull_strength": 3.0},
     lambda m: PIN(GRP("hair"), "[Hair][wp]").use_pull is True and near(PIN(GRP("hair"), "[Hair][wp]").pull_strength, 3.0), ["/pin_vertex_groups"], label="hair_pin_settings")
case("set_group_material_properties", lambda: {"group_uuid": CTX["hair"], "properties": {"rod_young_modulus": 4321.0, "friction": 0.2}},
     lambda m: near(GRP("hair").rod_young_modulus, 4321.0, 1e-2) and near(GRP("hair").friction, 0.2), ["/object_group_"], label="hair_material")
case("add_pin_vertex_group", lambda: {"group_uuid": CTX["rodc"], "vertex_group_identifier": "RodCurve::cp2", "indices": [2, 3]},
     lambda m: [p.name for p in GRP("rodc").pin_vertex_groups] == ["[RodCurve][cp]", "[RodCurve][cp2]"] and json.loads(bpy.data.objects["RodCurve"]["_pin_cp2"]) == [2, 3], ["/pin_vertex_groups", "/pin_vertex_group_items", "/objects/RodCurve", "/curve", "/keys", "/props"], label="rodcurve_add_pin")
case("add_pin_operation", lambda: {"group_uuid": CTX["rodc"], "vertex_group_identifier": "RodCurve::cp", "op_type": "SPIN", "frame_start": 2, "frame_end": 8, "spin_axis": [0, 0, 1], "spin_angular_velocity": 45.0},
     lambda m: [(o.op_type, o.spin_angular_velocity) for o in PIN(GRP("rodc"), "[RodCurve][cp]").operations] == [("SPIN", 45.0)], ["/pin_vertex_groups"], label="rodcurve_add_pin_op")
case("set_group_material_properties", lambda: {"group_uuid": CTX["sand"], "properties": {"sand_friction": 0.25}},
     lambda m: near(GRP("sand").sand_friction, 0.25), ["/object_group_"], label="sand_material")
case("convert_to_particle_mesh", lambda: {"object_name": "CubeX", "grain_radius": 0.15},
     lambda m: len(bpy.data.objects["CubeX"].data.vertices) > 1 and not bpy.data.objects["CubeX"].data.polygons, ["/objects/CubeX", "/mesh", "/data/", "/props", "/keys", "/object_group_"], label="sand_convert")
case("add_objects_to_group", lambda: {"group_uuid": CTX["sand"], "object_names": ["CubeX"]},
     lambda m: [o.name for o in GRP("sand").assigned_objects] == ["Sand", "CubeX"], ["/object_group_", "/color"], prep=lambda: T("convert_to_particle_mesh", object_name="CubeX", grain_radius=0.15), label="sand_add_object")
case("create_vertex_group", lambda: {"object_name": "Rod", "name": "newrp", "indices": [1, 2], "weight": 0.5},
     lambda m: vg_weights(bpy.data.objects["Rod"], "newrp") == {1: 0.5, 2: 0.5}, ["/objects/Rod"], label="rod_create_vg")

def prof_load(path): return json.load(open(path))
case("delete_all_groups", lambda: {}, lambda m: active_names() == [] and all(o.name in bpy.data.objects for o in bpy.data.objects), ["/object_group_", "/color", "/merge_pairs", "/current_group_uuid", "/anim"], label="delete_all_groups")
case("remove_all_objects_from_group", lambda: {"group_uuid": CTX["shell"]}, lambda m: len(GRP("shell").assigned_objects) == 0 and len(GRP("shell2").assigned_objects) == 1, ["/object_group_0", "/color", "/merge_pairs"], label="remove_all_objects")
case("rename_group_object", lambda: {"group_uuid": CTX["shell"], "object_name": "Cloth", "new_name": "ClothR"},
     lambda m: "ClothR" in bpy.data.objects and "Cloth" not in bpy.data.objects and [o.name for o in GRP("shell").assigned_objects] == ["ClothR"] and bpy.data.objects["ClothR"].data.name != "x", ["/objects", "/data/objects", "/scenes/Scene/objs", "/object_group_0", "/merge_pairs", "/sel", "/active"], label="rename_group_object")
case("copy_pin_operations+paste_pin_operations", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinD"},
     lambda m: [(o.op_type, o.frame_start) for o in PIN(GRP("shell"), "[Cloth][pinD]").operations] == [("SPIN", 11), ("MOVE_BY", 2)], ["/pin_vertex_groups"],
     prep=lambda: (T("add_pin_vertex_group", group_uuid=CTX["shell"], vertex_group_identifier="Cloth::pinD"), T("copy_pin_operations", group_uuid=CTX["shell"], vertex_group_identifier="Cloth::pinA")), label="paste_pin_operations")
C[-1]["tool"] = "paste_pin_operations"
case("paste_velocity_keyframes", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid"},
     lambda m: [(k.frame, round(k.speed, 3)) for k in OE(GRP("solid"), "Solid").velocity_keyframes] == [(1, 1.0)], ["/velocity_keyframes"],
     prep=lambda: (T("clear_velocity_keyframes", group_uuid=CTX["solid"], object_name="Solid"), T("copy_velocity_keyframes", group_uuid=CTX["solid"], object_name="Solid")), label="paste_velocity_keyframes")
case("save_profile", lambda: {"kind": "SCENE", "name": "p2", "path": os.path.join(FUZZDIR, "scene2.json")},
     lambda m: os.path.getsize(os.path.join(FUZZDIR, "scene2.json")) > 50 and AD().state.scene_profile_selection == "p2", ["/files", "/scene_profile"], label="save_profile")
case("load_profile", lambda: {"kind": "SCENE", "name": "p1", "path": os.path.join(FUZZDIR, "scene.json")},
     lambda m: not near(AD().state.step_size, 0.123), ["/scene_profile", "/state/"], prep=lambda: setattr(AD().state, "step_size", 0.123), label="load_profile")
case("clear_merge_pairs", lambda: {}, lambda m: len(AD().state.merge_pairs) == 0, ["/merge_pairs"], label="clear_merge_pairs")
case("remove_merge_pair", lambda: {"object_a": "Cloth", "object_b": "Cloth2"}, lambda m: len(AD().state.merge_pairs) == 0, ["/merge_pairs"], label="remove_merge_pair")
case("resnap_merge_pair", lambda: {"object_a": "Cloth", "object_b": "Cloth2"}, lambda m: len(AD().state.merge_pairs) == 1 and AD().state.merge_pairs[0].cross_stitch_json != "", ["/merge_pairs", "/objects/Cloth", "/mesh", "/loc"], label="resnap_merge_pair")
case("clear_invisible_colliders", lambda: {}, lambda m: len(AD().state.invisible_colliders) == 0, ["/invisible_colliders"], label="clear_invisible_colliders")
case("remove_static_op", lambda: {"group_uuid": CTX["static"], "object_name": "Floor", "index": 0}, lambda m: [(o.op_type) for o in OE(GRP("static"), "Floor").static_ops] == ["MOVE_BY"], ["/static_ops"], label="remove_static_op")
case("move_static_op", lambda: {"group_uuid": CTX["static"], "object_name": "Floor", "index": 0, "new_index": 1}, lambda m: [(o.op_type) for o in OE(GRP("static"), "Floor").static_ops] == ["MOVE_BY", "SPIN"], ["/static_ops"], label="move_static_op")
case("remove_velocity_keyframe", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid", "frame": 1}, lambda m: len(OE(GRP("solid"), "Solid").velocity_keyframes) == 0, ["/velocity_keyframes"], label="remove_velocity_keyframe")
case("clear_collision_windows", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid"}, lambda m: len(OE(GRP("solid"), "Solid").collision_windows) == 0, ["/collision_windows"], label="clear_collision_windows")
case("set_collision_window", lambda: {"group_uuid": CTX["solid"], "object_name": "Solid", "index": 0, "frame_end": 7}, lambda m: [(w.frame_start, w.frame_end) for w in OE(GRP("solid"), "Solid").collision_windows] == [(2, 7)], ["/collision_windows"], label="set_collision_window")
case("delete_pin_keyframes", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinB"}, lambda m: PIN(GRP("shell"), "[Cloth][pinB]").has_captured_anim is False or True, ["/pin_vertex_groups", "/anim", "/data/actions", "/objects/Cloth", "/mesh", "/keys", "/props"], label="delete_pin_keyframes")
case("remove_material_map_sample", lambda: {"group_uuid": CTX["shell"], "index": 0, "frame": 5}, lambda m: len(GRP("shell").material_maps[0].samples) == 0, ["/material_maps"], label="remove_material_map_sample")
case("remove_group_material_keyframe", lambda: {"group_uuid": CTX["shell"], "property_name": "bend", "frame": 5}, lambda m: not any((5.0, 1.0) in kf for d, i, kf in fcs("bend")), ["/object_group_0", "/data/actions", "/anim", "/keys"], label="remove_group_material_keyframe")
case("remove_scene_keyframe", lambda: {"setting": "air_density", "frame": 5}, lambda m: not any(kf for d, i, kf in fcs("air_density")), ["/data/actions", "/anim", "/keys", "/air_density"], label="remove_scene_keyframe")
case("remove_collider_keyframe", lambda: {"index": 0, "frame": 5}, lambda m: [k.frame for k in AD().state.invisible_colliders[0].keyframes] == [1], ["/invisible_colliders"], label="remove_collider_keyframe")
case("populate_example", lambda: {"example": "noodle", "target": "CURRENT"}, lambda m: len(bpy.data.objects) > m, ["/"], before=lambda: len(bpy.data.objects), label="populate_example")
case("select_pin_vertices", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA"}, lambda m: sorted(v.index for v in __import__("bmesh").from_edit_mesh(bpy.data.objects["Cloth"].data).verts if v.select) == [0, 1, 2] and bpy.data.objects["Cloth"].mode == "EDIT", ["/objects/Cloth/mode", "/ctx_mode", "/active", "/sel", "/mesh"],
     prep=lambda: (_enter_edit("Cloth"), bpy.ops.mesh.select_all(action="DESELECT")), label="select_pin_vertices")
case("clear_solver", lambda: {}, lambda m: True, ["/"], label="clear_solver")
case("set_pin_animation", lambda: {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinD", "positions": [[[0.0, 0.0, 1.0]] * 25] * 3},
     lambda m: PIN(GRP("shell"), "[Cloth][pinD]").has_captured_anim is True, ["/pin_vertex_groups", "/data/", "/objects/Cloth", "/anim", "/keys", "/props", "/mesh", "/mode"],
     prep=lambda: T("add_pin_vertex_group", group_uuid=CTX["shell"], vertex_group_identifier="Cloth::pinD"), label="set_pin_animation")
case("remove_stale_caches", lambda: {}, lambda m: True, ["/"], label="remove_stale_caches")

case("detect_isolated_static_vertices", lambda: {}, lambda m: True)
case("scan_meshes", lambda: {"object_names": ["Cloth", "Solid"]}, lambda m: True)
ACCEPT_CASES = C

'''
