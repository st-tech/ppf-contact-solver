# File: tailor_piece.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What a piece of cloth holds for the finished view, and the look a view has.

import bpy  # pyright: ignore

from bpy.props import BoolProperty, FloatProperty, IntProperty, PointerProperty, StringProperty  # pyright: ignore


def _on_plies_changed(self, _context):
    from ..mesh_ops.finished_ops import update_look

    for scene in self.id_data.users_scene:
        update_look(scene)


class TailorPiece(bpy.types.PropertyGroup):
    # [node] finished_view.plies
    # [feature] prop:TailorPiece.plies
    plies: FloatProperty(  # pyright: ignore
        name="Plies",
        description="Of how many layers of cloth the piece is made, as a strap of two glued ones. The finished view "
        "shows it that many times as thick. It does not change the simulation",
        default=1.0, min=0.1, max=100.0, soft_min=1.0, soft_max=4.0, step=50, precision=1,
        update=_on_plies_changed, options=set())


def _on_look_changed(self, _context):
    from ..mesh_ops.finished_ops import update_look

    for scene in self.id_data.users_scene:
        update_look(scene, self.id_data)


class FinishedLook(bpy.types.PropertyGroup):
    """How a finished view looks (mesh_ops/finished_ops.py)."""

    # [node] finished_view.smoothness
    # [feature] prop:FinishedLook.smoothness
    smoothness: IntProperty(
        name="Smoothness",
        default=1,
        min=0,
        max=3,
        description=(
            "How often the finished view divides each face to smooth the cloth. "
            "The render divides once more. 0 shows the simulated faces"
        ),
        update=_on_look_changed,
        options=set(),
    )  # pyright: ignore
    # [node] finished_view.thickness
    # [feature] prop:FinishedLook.thickness
    thickness: FloatProperty(
        name="Thickness",
        default=0.002,
        min=0.0,
        soft_max=0.01,
        max=1000.0,
        step=0.01,
        precision=4,
        subtype="DISTANCE",
        description=(
            "How thick the finished view shows the cloth. It does not change "
            "the simulation. 0 shows a single surface"
        ),
        update=_on_look_changed,
        options=set(),
    )  # pyright: ignore

    # [node] finished_view.seam_lines
    # [feature] prop:FinishedLook.seam_lines
    seam_lines: BoolProperty(
        name="Seam Lines",
        default=False,
        description="Press the closed seams of the finished view into a shallow groove, as where two rolled edges meet",
        update=_on_look_changed,
        options=set(),
    )  # pyright: ignore

    # [node] finished_view.handmade
    # [feature] prop:FinishedLook.handmade
    handmade: FloatProperty(
        name="Handmade",
        default=0.0,
        min=0.0,
        max=1.0,
        step=5,
        precision=2,
        subtype="FACTOR",
        description=(
            "How much the stitches and round buttons look sewn by hand: uneven stitches, "
            "a row that wanders, buttons a little turned. 0 shows a machine's work"
        ),
        update=_on_look_changed,
        options=set(),
    )  # pyright: ignore

    # [node] finished_view.stitch_dents
    # [feature] prop:FinishedLook.stitch_dents
    stitch_dents: FloatProperty(
        name="Stitch Dents",
        default=1.0,
        min=0.0,
        max=1.0,
        step=5,
        precision=2,
        subtype="FACTOR",
        description=(
            "How deep rows of stitches draw the cloth in. "
            "It shows on materials with the node group Stitch Dents before their Normal"
        ),
        options=set(),
        update=_on_look_changed,
    )  # pyright: ignore

    # [node] finished_view.wear
    # [feature] prop:FinishedLook.wear
    wear: FloatProperty(
        name="Wear",
        default=0.0,
        min=0.0,
        max=1.0,
        step=5,
        precision=2,
        subtype="FACTOR",
        description=(
            "How worn the cloth looks. Ridges of creases, seams and edges pale, and valleys stay dark. "
            "It is measured on the fetched frames. Materials read it from the attribute ppf_wear"
        ),
        update=_on_look_changed,
        options=set(),
    )  # pyright: ignore

    # [node] finished_view.fuzz
    # [feature] prop:FinishedLook.fuzz
    fuzz: FloatProperty(
        name="Fuzz",
        default=0.0,
        min=0.0,
        max=1.0,
        step=5,
        precision=2,
        subtype="FACTOR",
        description="How much loose fiber stands off the cloth, as real curves. It shows in the render only",
        update=_on_look_changed,
        options=set(),
    )  # pyright: ignore

    # [node] finished_view.lining
    # [feature] prop:FinishedLook.lining
    lining: PointerProperty(
        name="Lining",
        type=bpy.types.Material,
        description="Material of the inside of the finished view. Empty shows the same cloth on both sides",
        update=_on_look_changed,
        options=set(),
    )  # pyright: ignore
    # [node] finished_view.facing
    # [feature] prop:FinishedLook.facing
    facing: StringProperty(
        name="Facing",
        default="",
        description="Vertex group of the pieces where the inside shows the outer cloth, as along a front edge, a vent or a hem",
        update=_on_look_changed,
        options=set(),
    )  # pyright: ignore

    # [node] finished_view.edge
    # [feature] prop:FinishedLook.edge
    edge: PointerProperty(
        name="Edge",
        type=bpy.types.Material,
        description="Material of the cut edges of the finished view, as painted leather has. Turned edges keep the cloth. Empty shows the cloth",
        update=_on_look_changed,
        options=set(),
    )  # pyright: ignore


def register():
    bpy.utils.register_class(FinishedLook)
    bpy.types.Object.ppf_finished = PointerProperty(type=FinishedLook)
    bpy.utils.register_class(TailorPiece)
    bpy.types.Object.ppf_tailor = PointerProperty(type=TailorPiece)


def unregister():
    del bpy.types.Object.ppf_tailor
    bpy.utils.unregister_class(TailorPiece)
    del bpy.types.Object.ppf_finished
    bpy.utils.unregister_class(FinishedLook)
