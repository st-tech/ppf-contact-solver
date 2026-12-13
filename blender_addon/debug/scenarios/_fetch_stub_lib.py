# File: scenarios/_fetch_stub_lib.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A fetch with no server and no solver: a connection whose reads come from a
# session folder written here, driven through the real reducer, runner, I/O
# worker and frame apply.
#
# Prepended to a driver after ``_driver_lib.DRIVER_LIB``.

FETCH_STUB_LIB = r"""
import os
from dataclasses import replace

import numpy


class FetchStub:
    backend_type = "linux_native"
    server_port = 9090

    def __init__(self, root, response):
        self.current_directory = root
        self.response = response
        # path basename -> what runs before that file is read
        self.before_read = lambda name: None

    def query(self, request, project, chunk):
        return (dict(self.response), True)

    def receive_data(self, path, project, chunk_size=None, **_):
        self.before_read(os.path.basename(path))
        if not os.path.isfile(path):
            raise Exception(f"File not found: {path}")
        with open(path, "rb") as f:
            return f.read()

    def exec_command(self, *args, **kwargs):
        return {"exit_code": 0, "stdout": [], "stderr": []}

    def is_alive(self):
        return True

    def disconnect(self):
        pass


def write_fetch_session(dh, root, objs, frames, statistics):
    # The session of a finished solve of *objs*: frame n is each mesh moved by
    # n along its own Z, written in the solver's coordinates.
    # Returns {uuid: frame -> the object-space positions to expect}.
    import cbor2

    registry = __import__(dh.pkg + ".core.uuid_registry", fromlist=["x"])
    stats = __import__(dh.pkg + ".core.statistics_cache", fromlist=["x"])
    transform = __import__(dh.pkg + ".core.transform", fromlist=["x"])
    out = os.path.join(root, "session", "output")
    os.makedirs(out, exist_ok=True)

    def envelope(kind, payload):
        return cbor2.dumps({"version": 1, "kind": kind, "payload": payload})

    def write(path, data):
        with open(path, "wb") as f:
            f.write(data)

    uids, rows, offset, rest = [], {}, 0, []
    for obj in objs:
        uid = registry.get_or_create_object_uuid(obj)
        count = len(obj.data.vertices)
        co = numpy.empty(count * 3, dtype=numpy.float32)
        obj.data.vertices.foreach_get("co", co)
        uids.append(uid)
        rows[uid] = list(range(offset, offset + count))
        matrix = numpy.array(transform.world_matrix(obj), dtype=numpy.float64)
        rest.append((co.reshape(count, 3).astype(numpy.float64), matrix))
        offset += count
    write(os.path.join(root, "session", "map.pickle"), envelope("VertexMap", rows))
    write(os.path.join(root, "session", "display_pin_map.pickle"),
          envelope("DisplayPinMap", {"version": 1, "n_total": 0, "blocks": []}))
    expected = {uid: {} for uid in uids}
    for n in range(1, frames + 1):
        solver = []
        for uid, (co, matrix) in zip(uids, rest):
            local = co + numpy.array((0.0, 0.0, n))
            expected[uid][n] = local
            solver.append(local @ matrix[:3, :3].T + matrix[:3, 3])
        write(os.path.join(out, f"vert_{n}.bin"),
              numpy.concatenate(solver).astype(numpy.float32).tobytes())
    if statistics:
        mask = (1 << len(stats.CHANNELS)) - 1
        write(os.path.join(out, "statistics_manifest.cbor"), envelope(
            stats.MANIFEST_KIND, {"objects": [
                {"object_index": i, "object_uuid": uid, "supported_channels": mask}
                for i, uid in enumerate(uids)]}))
        zero3 = [0.0, 0.0, 0.0]
        record = {
            "valid_channels": mask, "location": zero3, "volume": 1.0,
            "surface_area": 1.0, "area_stretch": 1.0, "rod_length": 1.0,
            "length_stretch": 1.0, "velocity": zero3, "speed": 0.0,
            "acceleration": zero3, "acceleration_magnitude": 0.0,
            "angular_velocity": zero3, "angular_speed": 0.0,
            "angular_axis": zero3, "volume_stretch": 1.0, "contact_count": 0,
        }
        for n in range(0, frames + 1):
            write(os.path.join(out, f"statistics_{n}.cbor"), envelope(
                stats.FRAME_KIND, {
                    "solver_frame": n, "time_seconds": n * 0.01,
                    "objects": [dict(record, object_index=i)
                                for i in range(len(uids))]}))
    return expected


def connect_fetch_stub(dh, root, frames):
    # The add-on connected to the session at *root*, the run finished.
    protocol = __import__(dh.pkg + ".core.protocol", fromlist=["x"])
    stm = __import__(dh.pkg + ".core.state", fromlist=["x"])
    engine, runner = dh.facade.engine, dh.facade.runner
    response = {
        "protocol_version": protocol.PROTOCOL_VERSION,
        "status": protocol.STATUS_READY, "frame": frames,
        "upload_id": "u1", "error": "", "root": root,
    }
    stub = FetchStub(root, response)
    project = dh.groups.get_addon_data(bpy.context.scene).state.project_name
    runner.project_name = project
    runner._backend = stub
    runner._response_cache.record(response)
    with engine._lock:
        engine._state = replace(
            stm.AppState(), phase=stm.Phase.ONLINE, server=stm.Server.RUNNING,
            solver=stm.Solver.READY, remote_root=root, frame=frames,
            server_upload_id="u1", known_upload_id="u1", session_id="s1")
    return stub


def pinned_cloth_objects(dh, count, subdivisions=3):
    # *count* small grids in one cloth group, each with a pin, side by side.
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    objs = []
    for i in range(count):
        bpy.ops.mesh.primitive_grid_add(
            x_subdivisions=subdivisions, y_subdivisions=subdivisions,
            size=0.5, location=(0.75 * i, 0.0, 0.0))
        obj = bpy.context.active_object
        obj.name = "Cloth%03d" % i
        obj.vertex_groups.new(name="AllPin").add(
            list(range(len(obj.data.vertices))), 1.0, "REPLACE")
        cloth.add(obj.name)
        cloth.create_pin(obj.name, "AllPin")
        objs.append(obj)
    return cloth, objs
"""
