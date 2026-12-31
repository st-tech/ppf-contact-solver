# File: member_reader.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Which vertices belong to each vertex group of a mesh, read in slices.
#
# The read is a Python step per vertex with no bulk form, so a large mesh read
# whole holds Blender for as long as the read takes. A viewport draw reads one
# slice itself; what is left is read by a timer, a slice a tick, and the draw
# that follows shows it. Until then a mesh shows the members of its last read,
# if it has as many vertices as then, and nothing otherwise.
#
# This module touches no Blender data: the caller says how to read a slice of
# a mesh and what the mesh is now, so the same code runs on a test's meshes.
#

import numpy as np

# Vertices one draw reads itself, and one timer tick after it.
DRAW_SLICE = 50_000
TICK_SLICE = 20_000
# What a mesh counts for at least, so a tick over many small meshes is bounded
# by their number too.
MESH_COST = 100


class _Job:
    """One read in progress. ``where`` is the caller's way back to the
    mesh."""

    def __init__(self, total, where):
        self.total = total
        self.where = where
        self.next = 0
        self.members: dict = {}


class MemberReader:
    """A read is named by ``(mesh id, overlay version, data key)``: what it
    is of and everything it depends on. Objects that share a mesh and agree on
    the rest share its read, and ones that do not read it apart.

    ``results``: read name -> ``[members, draw]``, a whole read, ``members``
    being ``{group: index array}`` and ``draw`` the draw that first took it,
    None until one has. ``last``: mesh id -> ``(vertex count, members)``, the
    newest whole read of a mesh, shown while the next one is made.

    ``epoch`` grows when a draw has something new to take: a read finished, a
    read was dropped because its mesh changed, or everything was forgotten.
    """

    def __init__(self, draw_slice=DRAW_SLICE, tick_slice=TICK_SLICE,
                 mesh_cost=MESH_COST):
        self.draw_slice = draw_slice
        self.tick_slice = tick_slice
        self.mesh_cost = mesh_cost
        self.jobs: dict = {}
        self.results: dict = {}
        self.last: dict = {}
        self.epoch = 0
        self._budget = 0
        self._unannounced = False
        self._used: set = set()
        self._draw = 0

    def begin_draw(self, reread=True):
        """A draw starts. *reread* False: the draw is only there to take what
        was read, so a mesh taken before it is not read anew for it. Reading
        anew for such a draw would ask for another one, and two large meshes
        would take turns at that for ever.
        """
        self._budget = self.draw_slice
        if reread:
            self._draw += 1

    def request(self, name, total, read, *, where=None, kept=True,
                sliced=True):
        """The members the read *name* gives, or those of its mesh's last
        read when the vertex count is unchanged, or None.

        *read* ``(start, stop, members)`` adds the vertices of one slice to
        *members*. A mesh Blender reports no updates for (*kept* False) is
        read anew for every draw. *sliced* False reads it whole now.
        """
        self._used.add(name)
        held = self.results.get(name)
        if held is not None and (
            kept or (sliced and held[1] in (None, self._draw))
        ):
            held[1] = self._draw
            self.jobs.pop(name, None)
            return held[0]
        job = self.jobs.get(name)
        if job is None:
            job = self.jobs[name] = _Job(total, where)
        if sliced:
            self._budget -= self._advance(job, read, self._budget)
        else:
            self._advance(job, read, None)
        if job.next >= job.total:
            del self.jobs[name]
            return self._publish(name, job, draw=self._draw)
        last = self.last.get(name[0])
        if last is not None and last[0] == total:
            return last[1]
        return None

    def has_read(self, name) -> bool:
        """Whether the read *name* is whole."""
        return name in self.results

    def renew(self, name) -> None:
        """Hold on to the read *name* for a build that shows what an earlier
        one made of it and asks for nothing."""
        if name in self.results:
            self._used.add(name)

    def _advance(self, job, read, budget) -> int:
        """Read the next slice of *job*, at most *budget* vertices (None: all
        that is left), and return what it counted for."""
        stop = job.total
        if budget is not None:
            if budget <= 0:
                return 0
            stop = min(stop, job.next + budget)
        count = stop - job.next
        if count:
            read(job.next, stop, job.members)
            job.next = stop
        return max(count, self.mesh_cost)

    def _publish(self, name, job, *, draw):
        members = {
            group: np.array(listed, dtype=np.intp)
            for group, listed in job.members.items()
        }
        self.results[name] = [members, draw]
        self.last[name[0]] = (job.total, members)
        return members

    def tick(self, current) -> bool:
        """Read one tick's worth of the pending meshes. *current*
        ``(mesh id, where)`` answers ``(data key, read)`` for the mesh as it is
        now, or None when it is gone. Returns whether reads are left."""
        budget = self.tick_slice
        dropped = False
        for name in list(self.jobs):
            if budget <= 0:
                break
            job = self.jobs[name]
            now = current(name[0], job.where)
            if now is None or now[0] != name[2]:
                # Changed or gone under the read: what was read is of no
                # single state of it, and the next draw asks again.
                del self.jobs[name]
                dropped = True
                continue
            budget -= self._advance(job, now[1], budget)
            if job.next >= job.total:
                del self.jobs[name]
                self._publish(name, job, draw=None)
                self._unannounced = True
        if dropped or (self._unannounced and not self.jobs):
            self._unannounced = False
            self.epoch += 1
        return bool(self.jobs)

    def prune(self):
        """Forget the reads not asked for since the last prune."""
        for held in (self.results, self.jobs):
            for name in [n for n in held if n not in self._used]:
                del held[name]
        meshes = {name[0] for name in self._used}
        for mesh_id in [m for m in self.last if m not in meshes]:
            del self.last[mesh_id]
        self._used = set()

    def clear(self):
        """Forget everything: the data it was read from was replaced."""
        self.jobs.clear()
        self.results.clear()
        self.last.clear()
        self._used.clear()
        self._unannounced = False
        self.epoch += 1
