"""Builds every shot of a story and renders it. Runs inside Blender:

    blender -b --factory-startup -P video/shots_blender.py -- <out dir> [--stills 40,200] [--scale 50]

Reads <out dir>/story.json and <out dir>/timeline.json (written by make_video.py).

Each line of the story gets its own small studio set (curved backdrop, key/fill/rim
lights, props built from code) placed 100 m apart in one scene. Each set has its own
camera; timeline markers switch cameras, so the whole film is one render with one
frame numbering. On-screen graphics (counters, check lists, the stamp) are children of
the camera, laid out in screen units: x from -4.5 to 4.5, y from -8 to 8.
Captions are not drawn here; make_video.py burns them in word by word.
"""
import json
import math
import random
import sys
from pathlib import Path

import bpy
import bmesh

argv = sys.argv[sys.argv.index("--") + 1:]
OUT = Path(argv[0])
STILLS = [int(x) for x in argv[argv.index("--stills") + 1].split(",")] if "--stills" in argv else None
SCALE = int(argv[argv.index("--scale") + 1]) if "--scale" in argv else 100
STORY = json.loads((OUT / "story.json").read_text(encoding="utf-8"))
TL = json.loads((OUT / "timeline.json").read_text(encoding="utf-8"))
FPS = 30
FONT = Path(r"C:\Windows\Fonts\bahnschrift.ttf")
HEAVY = Path(r"C:\Windows\Fonts\seguibl.ttf")
INK, PAPER = "#142029", "#ffffff"
RED, GREEN, YELLOW = "#e34948", "#1baf7a", "#f2b705"
WA_GREEN = "#0e7a40"  # dark enough for white text
LENS, SENSOR = 50, 36
PERSP = LENS / 35  # shots are framed for 35 mm; cameras pull back by this much
SET_DARK = {}      # set index -> dark backdrop (light text on it)
# Screen zones (y in screen units): graphics and props stay above -2.6; captions are
# burned into -2.9..-4.6; below that the apps put their buttons and descriptions.
# Backdrops are mid-tone colours, never white, so props and cards stand out.
OVERLAY_DIST = 1.0
UNIT = OVERLAY_DIST * (SENSOR / 2 / LENS) * 2 / 16   # one screen unit (of 16 tall) at the overlay distance


def F(t):
    """Seconds to a global frame number."""
    return int(round(t * FPS)) + 1


# ---------- materials ----------
def lin(hex_colour):
    h = hex_colour.lstrip("#")
    return tuple((c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
                 for c in (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))) + (1.0,)


_mats = {}


def flat(hex_colour, strength=1.0):
    key = ("flat", hex_colour, strength)
    if key not in _mats:
        m = bpy.data.materials.new(f"flat {hex_colour}")
        m.use_nodes = True
        n = m.node_tree.nodes
        n.clear()
        e = n.new("ShaderNodeEmission")
        e.inputs["Color"].default_value = lin(hex_colour)
        e.inputs["Strength"].default_value = strength
        o = n.new("ShaderNodeOutputMaterial")
        m.node_tree.links.new(e.outputs[0], o.inputs[0])
        _mats[key] = m
    return _mats[key]


def solid(hex_colour, rough=0.5, metal=0.0, sss=0.0, bump=0.0, bump_scale=60.0, transmission=0.0, spec=0.5, coat=0.0):
    key = ("solid", hex_colour, rough, metal, sss, bump, bump_scale, transmission, spec, coat)
    if key in _mats:
        return _mats[key]
    m = bpy.data.materials.new(f"solid {hex_colour}")
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = lin(hex_colour)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["Specular IOR Level"].default_value = spec
    if coat:
        b.inputs["Coat Weight"].default_value = coat
    if sss:
        b.inputs["Subsurface Weight"].default_value = sss
        b.inputs["Subsurface Radius"].default_value = (0.4, 0.25, 0.2)
    if transmission:
        b.inputs["Transmission Weight"].default_value = transmission
    if bump:  # fine grain: frosty ice, brick
        tex = nt.nodes.new("ShaderNodeTexNoise")
        tex.inputs["Scale"].default_value = bump_scale
        tex.inputs["Detail"].default_value = 6.0
        bn = nt.nodes.new("ShaderNodeBump")
        bn.inputs["Strength"].default_value = bump
        bn.inputs["Distance"].default_value = 0.02
        nt.links.new(tex.outputs["Fac"], bn.inputs["Height"])
        nt.links.new(bn.outputs["Normal"], b.inputs["Normal"])
    _mats[key] = m
    return m


# ---------- geometry helpers ----------
def active():
    return bpy.context.view_layer.objects.active


def box(size, loc, mat, bevel=0.02, segments=3, name="box"):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    o = active()
    o.name = name
    o.scale = size
    bpy.ops.object.transform_apply(scale=True)
    if bevel:
        m = o.modifiers.new("bevel", "BEVEL")
        m.width, m.segments = bevel, segments
        bpy.ops.object.shade_smooth()
    o.data.materials.append(mat)
    return o


def cylinder(r, depth, loc, mat, rot=(0, 0, 0), verts=32, name="cyl", caps=True):
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=depth, location=loc, rotation=rot, vertices=verts,
                                        end_fill_type="NGON" if caps else "NOTHING")
    o = active()
    o.name = name
    bpy.ops.object.shade_smooth()
    o.data.materials.append(mat)
    return o


def empty(name, loc=(0, 0, 0), parent=None):
    e = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(e)
    e.location = loc
    e.parent = parent
    return e


def parent(objs, to):
    """Props build their parts around (0, 0, 0), so the parts' locations are already local."""
    for o in objs:
        o.parent = to


def text3d(body, size, mat, loc=(0, 0, 0), align="CENTER", font=None, extrude=0.0, rot=(math.pi / 2, 0, 0), name="text"):
    c = bpy.data.curves.new(name, "FONT")
    c.body = body
    c.size = size
    c.align_x = align
    c.align_y = "CENTER"
    c.extrude = extrude
    c.font = font or FONT_REG
    o = bpy.data.objects.new(name, c)
    bpy.context.collection.objects.link(o)
    o.location = loc
    o.rotation_euler = rot
    o.data.materials.append(mat)
    return o


def key(obj, path, frame, value):
    setattr(obj, path, value)
    obj.keyframe_insert(path, frame=frame)


def keys(obj, path, frames_values):
    for f, v in frames_values:
        key(obj, path, f, v)


def pop(obj, frame, size=1.0, length=7, hold_from=None):
    """Grows from nothing with a small overshoot. Hidden (scale 0) before."""
    s = lambda v: (v * size, v * size, v * size)  # noqa: E731
    keys(obj, "scale", [(hold_from or 1, s(0)), (frame, s(0)), (frame + int(length * 0.6), s(1.12)), (frame + length, s(1.0))])


# ---------- sets ----------
def cyclorama(origin, colour, fade=0.45):
    """Floor curving up into a back wall: a seamless studio backdrop. Matte and low
    specular, so the floor never flares to white."""
    me = bpy.data.meshes.new("cyc")
    bm = bmesh.new()
    prof = [(y, 0.0) for y in (-30, -6, 0, 2)]
    r = 3.0
    for k in range(1, 9):
        a = k / 8 * math.pi / 2
        prof.append((2 + r * math.sin(a), r - r * math.cos(a)))
    prof += [(2 + r, 10.0), (2 + r, 30.0)]
    rows = []
    for x in (-30, 30):
        rows.append([bm.verts.new((x, y, z)) for y, z in prof])
    for i in range(len(prof) - 1):
        bm.faces.new((rows[0][i], rows[0][i + 1], rows[1][i + 1], rows[1][i]))
    bm.to_mesh(me)
    bm.free()
    o = bpy.data.objects.new("backdrop", me)
    bpy.context.collection.objects.link(o)
    o.location = origin
    for p in o.data.polygons:
        p.use_smooth = True
    # darker toward the camera: a pool of light on the set, never a white floor
    m = bpy.data.materials.new(f"backdrop {colour}")
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = 0.92
    b.inputs["Specular IOR Level"].default_value = 0.12
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    rng = nt.nodes.new("ShaderNodeMapRange")
    rng.inputs["From Min"].default_value, rng.inputs["From Max"].default_value = -5.0, 0.5
    rng.inputs["To Min"].default_value, rng.inputs["To Max"].default_value = fade, 1.0
    mixn = nt.nodes.new("ShaderNodeMix")
    mixn.data_type, mixn.blend_type = "RGBA", "MULTIPLY"
    mixn.inputs["Factor"].default_value = 1.0
    mixn.inputs["A"].default_value = lin(colour)
    nt.links.new(tc.outputs["Object"], sep.inputs[0])
    nt.links.new(sep.outputs["Y"], rng.inputs["Value"])
    nt.links.new(rng.outputs["Result"], mixn.inputs["B"])
    nt.links.new(mixn.outputs["Result"], b.inputs["Base Color"])
    o.data.materials.append(m)
    return o


def studio(i, colour, cam_loc=(0, -6.0, 1.3), target=(0, 0, 0.55), dark=False, fade=0.45):
    """A set at x = 100 * i with lights and its own camera. Returns (origin, camera).
    cam_loc is given for a 35 mm lens; the camera is pulled back to keep the same
    framing with the longer LENS (flatter perspective, less distortion)."""
    ox = 100.0 * i
    origin = (ox, 0, 0)
    cyclorama(origin, colour, fade)
    SET_DARK[i] = dark
    # key:fill about 3:1 so props keep a shadow side; the rim separates them from the wall
    for name, loc, energy, size, col in (("key", (3.0, -1.8, 5.0), 560, 2.6, "#fff1e0"),
                                         ("fill", (-4.5, -1.2, 2.6), 170, 4.0, "#dfeaff"),
                                         ("rim", (-1.2, 3.2, 3.8), 520 if dark else 380, 2.0, "#ffffff")):
        if name == "rim":
            # a spot with a fully soft edge: an area light only lights what is in front of
            # it, and that edge cut a hard diagonal line across the wall behind
            ld = bpy.data.lights.new(f"{name}{i}", "SPOT")
            ld.spot_size, ld.spot_blend, ld.shadow_soft_size = math.radians(150), 1.0, size / 2
        else:
            ld = bpy.data.lights.new(f"{name}{i}", "AREA")
            ld.size = size
        ld.energy = energy
        ld.color = lin(col)[:3]
        lo = bpy.data.objects.new(f"{name}{i}", ld)
        bpy.context.collection.objects.link(lo)
        lo.location = (ox + loc[0], loc[1], loc[2])
        aim(lo, (ox + target[0], target[1], target[2]))
    cd = bpy.data.cameras.new(f"cam{i}")
    cd.lens, cd.sensor_width = LENS, SENSOR
    cd.sensor_fit = "AUTO"
    cd.clip_start = 0.05
    cam = bpy.data.objects.new(f"cam{i}", cd)
    bpy.context.collection.objects.link(cam)
    cam.location = tuple(t + (c - t) * PERSP for c, t in zip((ox + cam_loc[0], cam_loc[1], cam_loc[2]),
                                                              (ox + target[0], target[1], target[2])))
    aim(cam, (ox + target[0], target[1], target[2]))
    return origin, cam


def extra_light(origin, loc, energy, size, target, colour="#fff6ea", name="extra"):
    """A light for one shot only (e.g. to open up a face that turns away from the key)."""
    ld = bpy.data.lights.new(name, "AREA")
    ld.energy, ld.size = energy, size
    ld.color = lin(colour)[:3]
    lo = bpy.data.objects.new(name, ld)
    bpy.context.collection.objects.link(lo)
    lo.location = (origin[0] + loc[0], loc[1], loc[2])
    aim(lo, (origin[0] + target[0], target[1], target[2]))
    return ld


def aim(obj, target):
    from mathutils import Vector
    d = Vector(target) - obj.location
    obj.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()


def dolly(cam, f0, f1, move):
    """Slow camera move across the shot: keeps every shot alive."""
    from mathutils import Vector
    start = cam.location.copy()
    keys(cam, "location", [(f0, start), (f1, start + Vector(move) * PERSP)])


# ---------- camera-space overlay (screen graphics) ----------
def overlay(cam):
    root = empty(f"overlay-{cam.name}", (0, 0, -OVERLAY_DIST), parent=cam)
    root.scale = (UNIT, UNIT, UNIT)
    return root


def ui(obj, root, x, y, z=0.0):
    """z layers graphics toward the camera (panel 0, badge 0.03, text 0.07) so they
    never sit at the same depth and flicker through each other."""
    obj.parent = root
    obj.location = (x, y, z)
    obj.rotation_euler = (0, 0, 0)
    obj.visible_shadow = False
    return obj


def ui_text(root, body, size, colour, x, y, align="CENTER", font=None, name="label"):
    return ui(text3d(body, size, flat(colour), align=align, font=font, rot=(0, 0, 0), name=name), root, x, y, 0.07)


def ui_panel(root, w, h, colour, x, y, radius=0.3, name="panel", z=0.0, shadow=None):
    """A rounded card. shadow: a darker copy just below it, so a card never melts
    into a light backdrop."""
    bpy.ops.mesh.primitive_plane_add(size=1)
    p = active()
    p.name = name
    p.scale = (w, h, 1)
    bpy.ops.object.transform_apply(scale=True)
    m = p.modifiers.new("round", "BEVEL")
    m.affect, m.width, m.segments = "VERTICES", radius, 8
    p.data.materials.append(flat(colour))
    if shadow:
        ui_panel(root, w + 0.06, h + 0.06, shadow, x, y - 0.12, radius + 0.03, name=f"{name}-shadow", z=z - 0.01)
    return ui(p, root, x, y, z)


def ui_group(root, name, x, y):
    g = empty(name, parent=root)
    g.location = (x, y, 0)
    return g


def brand(root, dark=False):
    ui_text(root, "ANTI-TIMPA", 0.42, "#f4f7f8" if dark else INK, -4.0, 7.35, align="LEFT", font=FONT_HEAVY, name="brand")
    ui_text(root, "Ilustrasi 3D", 0.34, "#d0d9de" if dark else "#26323a", 4.0, 7.35, align="RIGHT", name="tag")


COUNTERS = []  # (text curve, f0, f1, target, suffix): updated every frame by a handler


def counter(root, target, suffix, f0, f1, x, y, size=1.0):
    t = ui_text(root, "0", size, INK, x, y, font=FONT_HEAVY, name="counter")
    s = ui_text(root, suffix, size * 0.42, "#44525b", x, y - size * 0.95, name="counter-unit")
    COUNTERS.append((t.data, f0, f1, target))
    return t, s


def update_counters(scene, *_):
    f = scene.frame_current
    for curve, f0, f1, target in COUNTERS:
        p = min(1.0, max(0.0, (f - f0) / max(1, f1 - f0)))
        p = 1 - (1 - p) ** 3  # ease out: fast, then settles
        curve.body = f"{int(round(target * p)):,}".replace(",", ".")


# ---------- props ----------
def _layer(w, d, h, z, mat, cut_mat, side):
    """One layer of the treat. side 0: whole; -1/+1: the left/right half of a clean
    cut at x = 0, with a flat cut face (material 1) and no bevel on it."""
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0))
    o = active()
    o.scale = (w, d, h)
    bpy.ops.object.transform_apply(scale=True)
    b = o.modifiers.new("bevel", "BEVEL")
    b.width, b.segments = 0.03, 3
    bpy.ops.object.modifier_apply(modifier=b.name)
    o.data.materials.append(mat)
    if side:
        o.data.materials.append(cut_mat)
        bm = bmesh.new()
        bm.from_mesh(o.data)
        res = bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=(0, 0, 0),
                                     plane_no=(1, 0, 0), clear_inner=side > 0, clear_outer=side < 0)
        cut = [e for e in res["geom_cut"] if isinstance(e, bmesh.types.BMEdge)]
        for f in bmesh.ops.holes_fill(bm, edges=cut, sides=0)["faces"]:
            f.material_index = 1
        bm.to_mesh(o.data)
        bm.free()
    for p in o.data.polygons:
        p.use_smooth = p.material_index == 0
    o.location = (0, 0, z + h / 2)
    return o


def mix(a, b, t):
    """Blend two hex colours."""
    ca = [int(a.lstrip("#")[k:k + 2], 16) for k in (0, 2, 4)]
    cb = [int(b.lstrip("#")[k:k + 2], 16) for k in (0, 2, 4)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(ca, cb))


def es_gabus(loc, scale=1.0, halves=False, name="es"):
    """Jadul 'es gabus': one chilled layered block (pink, cream, green) with chocolate
    sprinkles on top. halves=True: the same block cut in two at x = 0; each half's
    origin sits on the cut, so rotating a half turns its cut face toward the camera."""
    root = empty(name, loc)
    layers = (("#f7859f", 0.0), ("#fdf1dc", 0.32), ("#5fcf86", 0.64))
    w, d, h = 1.5, 0.8, 0.32
    choc = solid("#3a1d10", rough=0.25, coat=0.6)
    parts = []
    for side in ((-1, 1) if halves else (0,)):
        half = empty(f"{name}-half{side}", parent=root)
        for col, z in layers:
            mat = solid(col, rough=0.6, sss=0.15, bump=0.12, bump_scale=90)
            cut_mat = solid(mix(col, "#ffffff", 0.35), rough=0.9, sss=0.1, bump=0.6, bump_scale=220)  # inside: paler, dense icy grain, no foam pores
            _layer(w, d, h, z, mat, cut_mat, side).parent = half
        rnd = random.Random(7 + side)
        for _ in range(55 if halves else 110):
            sx = (rnd.random() - 0.5) * (w - 0.12)
            if side and sx * side < 0.04:
                sx = -sx if sx * side < 0 else sx + side * 0.04
            sy = (rnd.random() - 0.5) * (d - 0.12)
            s = cylinder(0.016, rnd.uniform(0.05, 0.08), (0, 0, 0), choc,
                         rot=(math.pi / 2, 0, rnd.random() * math.pi), verts=8, name="sprinkle")
            s.parent = half
            s.location = (sx, sy, 3 * h + 0.008)
        parts.append(half)
    root.scale = (scale, scale, scale)
    return root, parts


def sponge(loc, scale=1.0):
    return box((1.3, 0.8, 0.85), (loc[0], loc[1], loc[2] + 0.425 * scale),
               solid("#f2c94c", rough=0.95, bump=0.9, bump_scale=18), 0.08, 4, name="sponge")


def rounded_plate(w, h, r, thick, mat, name="plate", edge=0.0):
    """A rounded rectangle standing upright, facing the camera (-y), front face at
    y = 0; thick extrudes it backwards (+y)."""
    bpy.ops.mesh.primitive_plane_add(size=1)
    o = active()
    o.name = name
    o.scale = (w, h, 1)
    o.rotation_euler = (math.pi / 2, 0, 0)
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    m = o.modifiers.new("round", "BEVEL")
    m.affect, m.width, m.segments = "VERTICES", r, 10
    if thick:
        s = o.modifiers.new("thick", "SOLIDIFY")
        s.thickness, s.offset = thick, -1.0
        if edge:
            e = o.modifiers.new("edge", "BEVEL")
            e.width, e.segments, e.limit_method = edge, 4, "ANGLE"
        try:
            bpy.ops.object.shade_smooth_by_angle(angle=math.radians(40))
        except Exception:  # noqa: BLE001 - older Blender: flat shading is fine
            pass
    o.data.materials.append(mat)
    return o


def phone(loc, screen="#1b2b36", scale=1.0, name="phone", home="#9aa7b4"):
    """A modern phone: rounded aluminium body, glass screen, camera island, side
    buttons, home bar. Screen content goes in front of y = -0.05."""
    root = empty(name, loc)
    metal = solid("#2a2f37", rough=0.28, metal=0.75)
    body = rounded_plate(0.95, 1.9, 0.16, 0.09, metal, "body", edge=0.02)
    body.location = (0, -0.045, 0)
    scr = rounded_plate(0.87, 1.82, 0.12, 0, flat(screen, 1.0), "screen")
    scr.location = (0, -0.05, 0)
    island = rounded_plate(0.22, 0.055, 0.0275, 0, flat("#05070a"), "island")
    island.location = (0, -0.054, 0.82)
    bar = rounded_plate(0.3, 0.018, 0.009, 0, flat(home), "home-bar")
    bar.location = (0, -0.054, -0.85)
    buttons = [box((0.03, 0.05, 0.2), (0.48, 0, 0.42), metal, 0.01, name="power"),
               box((0.03, 0.05, 0.14), (-0.48, 0, 0.5), metal, 0.01, name="vol-up"),
               box((0.03, 0.05, 0.14), (-0.48, 0, 0.3), metal, 0.01, name="vol-down")]
    parent([body, scr, island, bar, *buttons], root)
    root.scale = (scale, scale, scale)
    return root, scr


def play_icon(loc, size, parent_obj):
    me = bpy.data.meshes.new("play")
    bm = bmesh.new()
    v = [bm.verts.new(p) for p in ((-0.4 * size, 0, 0.5 * size), (-0.4 * size, 0, -0.5 * size), (0.5 * size, 0, 0))]
    bm.faces.new(v)
    bm.to_mesh(me)
    bm.free()
    o = bpy.data.objects.new("play", me)
    bpy.context.collection.objects.link(o)
    o.data.materials.append(flat("#ffffff"))
    o.parent = parent_obj
    o.location = loc
    return o


def glass_material(colour="#d8f1ff", alpha=0.3, rim=1.0):
    """See-through glass that EEVEE draws without ray tracing: mostly transparent,
    glossy so the edges catch the light, and a bright rim so it reads on any backdrop."""
    key = ("glass", colour, alpha, rim)
    if key not in _mats:
        m = bpy.data.materials.new("glass")
        m.use_nodes = True
        nt = m.node_tree
        b = nt.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = lin(colour)
        b.inputs["Roughness"].default_value = 0.04
        b.inputs["Coat Weight"].default_value = 1.0
        fres = nt.nodes.new("ShaderNodeLayerWeight")
        fres.inputs["Blend"].default_value = 0.35
        ramp = nt.nodes.new("ShaderNodeMath")
        ramp.operation = "MULTIPLY_ADD"
        ramp.inputs[1].default_value = 0.6
        ramp.inputs[2].default_value = alpha
        nt.links.new(fres.outputs["Facing"], ramp.inputs[0])
        nt.links.new(ramp.outputs[0], b.inputs["Alpha"])
        b.inputs["Emission Color"].default_value = (1, 1, 1, 1)
        glow = nt.nodes.new("ShaderNodeMath")
        glow.operation = "MULTIPLY"
        glow.inputs[1].default_value = rim
        nt.links.new(fres.outputs["Facing"], glow.inputs[0])
        nt.links.new(glow.outputs[0], b.inputs["Emission Strength"])
        if hasattr(m, "surface_render_method"):
            m.surface_render_method = "BLENDED"
        else:
            m.blend_method = "BLEND"
        m.use_backface_culling = True  # the inside walls would mirror the lights as white squares
        _mats[key] = m
    return _mats[key]


def test_tube(loc, liquid="#38bdf8", fill=0.5, name="tube"):
    """Round-bottomed glass tube with a lip, half full of coloured liquid."""
    root = empty(name, loc)
    r, h = 0.13, 1.25
    glass = cylinder(r, h, (0, 0, r + h / 2), glass_material(), name="glass", caps=False)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=(0, 0, r))
    bottom = active()
    bpy.ops.object.shade_smooth()
    bottom.data.materials.append(glass_material())
    bpy.ops.mesh.primitive_torus_add(major_radius=r + 0.005, minor_radius=0.018, location=(0, 0, r + h))
    lip = active()
    bpy.ops.object.shade_smooth()
    lip.data.materials.append(glass_material("#ffffff", 0.5))
    wet = solid(liquid, rough=0.15, sss=0.3, coat=0.5)
    liq = cylinder(r - 0.022, h * fill, (0, 0, r + h * fill / 2), wet, name="liquid")
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r - 0.022, location=(0, 0, r))
    lb = active()
    bpy.ops.object.shade_smooth()
    lb.data.materials.append(wet)
    parent([glass, bottom, lip, liq, lb], root)
    return root


def magnifier(loc, scale=1.0):
    """Smooth metal ring, a lens that reads as glass (tint, bright rim, a highlight
    streak), and a handle that starts outside the ring."""
    root = empty("magnifier", loc)
    steel = solid("#323c46", rough=0.25, metal=0.85)
    bpy.ops.mesh.primitive_torus_add(major_radius=0.45, minor_radius=0.06, major_segments=72, minor_segments=24,
                                     location=(0, 0, 0), rotation=(math.pi / 2, 0, 0))
    ring = active()
    bpy.ops.object.shade_smooth()
    ring.data.materials.append(steel)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.43, segments=48, ring_count=24, location=(0, 0, 0))
    lens = active()
    lens.scale = (1, 0.12, 1)
    bpy.ops.object.shade_smooth()
    lens.data.materials.append(glass_material("#bfe8ff", 0.22))
    glint = rounded_plate(0.07, 0.34, 0.035, 0, flat("#ffffff", 1.0), "glint")
    glint.location = (-0.17, -0.06, 0.15)
    glint.rotation_euler = (0, math.radians(-38), 0)
    d = (math.sin(math.radians(135)), 0, math.cos(math.radians(135)))  # down-right
    at = lambda r: (d[0] * r, 0, d[2] * r)  # noqa: E731
    ferrule = cylinder(0.065, 0.14, at(0.57), solid("#c3ccd3", rough=0.2, metal=0.9), rot=(0, math.radians(135), 0))
    handle = cylinder(0.08, 0.62, at(0.95), solid("#1d2630", rough=0.5), rot=(0, math.radians(135), 0))
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.08, location=at(1.26))
    cap = active()
    bpy.ops.object.shade_smooth()
    cap.data.materials.append(solid("#1d2630", rough=0.5))
    parent([ring, lens, glint, ferrule, handle, cap], root)
    root.scale = (scale, scale, scale)
    return root


def prism(profile, depth, mat, name="prism"):
    """Extrudes a polygon drawn in the x-z plane along y (centred)."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    front = [bm.verts.new((x, -depth / 2, z)) for x, z in profile]
    back = [bm.verts.new((x, depth / 2, z)) for x, z in profile]
    bm.faces.new(front[::-1])
    bm.faces.new(back)
    n = len(profile)
    for k in range(n):
        bm.faces.new((front[k], front[(k + 1) % n], back[(k + 1) % n], back[k]))
    bm.to_mesh(me)
    bm.free()
    o = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(o)
    o.data.materials.append(mat)
    return o


def factory(loc, scale=1.0):
    """Brick hall with a sawtooth roof and lit skylights, a row of warm windows, a
    roller door and a tapered chimney: reads as a factory at a glance."""
    root = empty("factory", loc)
    roof = solid("#3a4550", rough=0.6)
    parts = [box((1.7, 1.05, 0.08), (0, 0, 0.04), solid("#2f3842", rough=0.7), 0.01, name="plinth"),
             box((1.56, 0.92, 0.74), (0, 0, 0.45), solid("#c4683f", rough=0.85, bump=0.15, bump_scale=40), 0.02, name="hall"),
             box((0.42, 0.02, 0.44), (-0.45, -0.465, 0.3), solid("#2b333b", rough=0.5), 0.01, name="door")]
    for k in range(4):  # roller-door slats
        parts.append(box((0.4, 0.01, 0.012), (-0.45, -0.478, 0.14 + k * 0.1), solid("#47515b", rough=0.5), 0, name="slat"))
    for k in range(3):
        parts.append(box((0.2, 0.02, 0.18), (0.05 + k * 0.27, -0.465, 0.55), flat("#ffd88a", 1.4), 0.01, name="window"))
    for k in range(3):  # sawtooth: steep glazed side faces the camera's right
        x0 = -0.78 + k * 0.52
        tooth = prism([(x0, 0.82), (x0 + 0.52, 0.82), (x0 + 0.52, 1.1)], 0.92, roof, name="tooth")
        glass = box((0.02, 0.86, 0.2), (x0 + 0.51, 0, 0.95), flat("#a8dcff", 1.3), 0, name="skylight")
        parts += [tooth, glass]
    bpy.ops.mesh.primitive_cone_add(vertices=32, radius1=0.12, radius2=0.085, depth=1.0, location=(0.55, 0.25, 1.3))
    stack = active()
    bpy.ops.object.shade_smooth()
    stack.data.materials.append(solid("#6c7781", rough=0.6))
    bpy.ops.mesh.primitive_torus_add(major_radius=0.09, minor_radius=0.025, location=(0.55, 0.25, 1.8))
    rim = active()
    bpy.ops.object.shade_smooth()
    rim.data.materials.append(solid("#3a4550", rough=0.5))
    parts += [stack, rim]
    parent(parts, root)
    root.scale = (scale, scale, scale)
    return root


def caution_sign(loc, scale=1.0):
    root = empty("caution", loc)
    me = bpy.data.meshes.new("tri")
    bm = bmesh.new()
    v = [bm.verts.new(p) for p in ((-0.6, 0, 0), (0.6, 0, 0), (0, 0, 1.04))]
    bm.faces.new(v)
    bm.to_mesh(me)
    bm.free()
    tri = bpy.data.objects.new("tri", me)
    bpy.context.collection.objects.link(tri)
    tri.data.materials.append(solid(YELLOW, rough=0.4))
    thick = tri.modifiers.new("thick", "SOLIDIFY")
    thick.thickness = 0.08
    bev = tri.modifiers.new("b", "BEVEL")
    bev.width, bev.segments = 0.05, 4
    mark = text3d("!", 0.62, solid(INK, rough=0.4), loc=(0, -0.05, 0.42), font=FONT_HEAVY, extrude=0.01)
    parent([tri, mark], root)
    root.scale = (scale, scale, scale)
    return root


def chat_phone(loc, scale=1.0):
    """A phone showing a forwarded message (grey) and the checker's reply (green, with
    a tick). No face: props stay objects, never characters."""
    root, _ = phone(loc, screen="#eef2f1", scale=1.0, name="chat-phone", home="#2a2f37")
    head = rounded_plate(0.8, 0.2, 0.04, 0, flat(WA_GREEN, 1.0), "chat-header")
    head.location = (0, -0.055, 0.66)
    bpy.ops.mesh.primitive_circle_add(vertices=32, radius=0.055, fill_type="NGON", location=(-0.29, -0.058, 0.66),
                                      rotation=(math.pi / 2, 0, 0))
    avatar = active()
    avatar.data.materials.append(flat("#ffffff"))
    name = rounded_plate(0.3, 0.04, 0.02, 0, flat("#ffffff"), "chat-name")
    name.location = (-0.04, -0.058, 0.66)
    parent([head, avatar, name], root)
    grey = flat("#c9d0d3", 1.0)
    for i, (w, z) in enumerate(((0.56, 0.55), (0.42, 0.38))):
        o = rounded_plate(w, 0.13, 0.05, 0, grey, f"msg{i}")
        o.location = (-0.36 + w / 2, -0.056, z)
        o.parent = root
    reply = empty("reply", parent=root)
    reply.location = (0.1, -0.058, -0.08)
    bubble = rounded_plate(0.5, 0.4, 0.08, 0, flat(WA_GREEN, 1.0), "reply-bubble")
    short = rounded_plate(0.17, 0.06, 0.03, 0, flat("#ffffff", 1.0), "tick-a")
    short.location = (-0.08, -0.004, -0.04)
    short.rotation_euler = (0, math.radians(45), 0)
    long = rounded_plate(0.3, 0.06, 0.03, 0, flat("#ffffff", 1.0), "tick-b")
    long.location = (0.05, -0.004, 0.02)
    long.rotation_euler = (0, math.radians(-50), 0)
    for o in (bubble, short, long):
        o.parent = reply
    root.scale = (scale, scale, scale)
    return root, reply


def check_badge(root, ok, x, y, size=0.55):
    """A green tick or red cross in a circle, drawn with thick rounded strokes (a font
    glyph is too thin at phone size)."""
    g = ui_group(root, "badge", x, y)
    bpy.ops.mesh.primitive_circle_add(vertices=48, radius=size, fill_type="NGON")
    c = active()
    c.data.materials.append(flat(GREEN if ok else RED))
    ui(c, g, 0, 0, 0.03)
    s, wgt = size, size * 0.2
    if ok:
        strokes = (((-0.19 * s, -0.06 * s), 0.44 * s, -45), ((0.11 * s, 0.03 * s), 0.74 * s, 52))
    else:
        strokes = (((0, 0), 0.8 * s, 45), ((0, 0), 0.8 * s, -45))
    for (sx, sy), length, angle in strokes:
        st = ui_panel(g, length, wgt, "#ffffff", sx, sy, radius=wgt / 2, name="stroke", z=0.06)
        st.rotation_euler = (0, 0, math.radians(angle))
    return g


# ---------- shots ----------
def cue_frames(line_id):
    return {c.get("event", c.get("sfx")): F(c["time"]) for c in TL["cues"] if c["line"] == line_id}


def shot_phone_counter(i, line, f0, f1, cues):
    origin, cam = studio(i, "#24324a", cam_loc=(0.4, -5.0, 1.0), target=(0, 0, 0.85), dark=True)
    ph, scr = phone((origin[0], 0, 1.2), screen="#16222e", scale=1.0)
    ph.rotation_euler = (0, 0, math.radians(-14))
    # a video app: the clip, its progress bar, the like/share column, the view count
    clip = rounded_plate(0.87, 0.9, 0.02, 0, flat("#2f6f8f", 1.0), "clip")
    clip.location = (0, -0.052, 0.2)
    clip.parent = ph
    play_icon((0, -0.058, 0.2), 0.3, ph)
    track = rounded_plate(0.7, 0.02, 0.01, 0, flat("#5b6870"), "track")
    track.location = (0, -0.054, -0.3)
    track.parent = ph
    done = rounded_plate(0.42, 0.02, 0.01, 0, flat("#ff4d5e"), "progress")
    done.location = (-0.14, -0.056, -0.3)
    done.parent = ph
    for k, col in enumerate(("#ff4d5e", "#e8eef2", "#e8eef2")):
        bpy.ops.mesh.primitive_circle_add(vertices=32, radius=0.045, fill_type="NGON", location=(0.33, -0.056, 0.1 - k * 0.13),
                                          rotation=(math.pi / 2, 0, 0))
        dot = active()
        dot.data.materials.append(flat(col))
        dot.parent = ph
    t = text3d("0", 0.2, flat("#ffffff"), loc=(0, -0.058, -0.5), font=FONT_HEAVY, rot=(math.pi / 2, 0, 0))
    t.parent = ph
    COUNTERS.append((t.data, f0 + 6, F(line["end"]) - 4, line_shot(line)["to"]))
    lab = text3d(line_shot(line)["unit"], 0.09, flat("#b9c6ce"), loc=(0, -0.058, -0.66), rot=(math.pi / 2, 0, 0))
    lab.parent = ph
    keys(ph, "rotation_euler", [(f0, (0, 0, math.radians(-24))), (f1, (0, 0, math.radians(-8)))])
    dolly(cam, f0, f1, (-0.2, 0.9, 0))
    root = overlay(cam)
    brand(root, dark=True)
    return cam


def shot_hero_treat(i, line, f0, f1, cues):
    origin, cam = studio(i, "#cf9d76", cam_loc=(0, -4.6, 2.0), target=(0, 0, 0.3))
    es, _ = es_gabus((origin[0], 0, 0), 1.0)
    keys(es, "rotation_euler", [(f0, (0, 0, math.radians(-35))), (f1, (0, 0, math.radians(25)))])
    keys(es, "scale", [(f0, (0.82, 0.82, 0.82)), (f0 + 5, (1.04, 1.04, 1.04)), (f0 + 9, (1, 1, 1))])  # visible on the cut
    dolly(cam, f0, f1, (0, 0.8, -0.3))
    root = overlay(cam)
    brand(root)
    # the question tag points down at the treat
    q = ui_group(root, "question", 1.4, 3.0)
    ui_panel(q, 3.2, 1.3, RED, 0, 0, radius=0.3, shadow="#8e1f1f")
    tip = ui_panel(q, 0.55, 0.55, RED, -0.7, -0.62, radius=0.06, name="pointer")
    tip.rotation_euler = (0, 0, math.radians(45))
    ui_text(q, line_shot(line)["label"], 0.72, "#ffffff", 0, -0.02, font=FONT_HEAVY)
    q.rotation_euler = (0, 0, math.radians(5))
    pop(q, cues.get("label", F(line["start"]) + 20), length=7)
    return cam


def shot_phone_grid(i, line, f0, f1, cues):
    origin, cam = studio(i, "#24324a", cam_loc=(0, -8.4, 1.0), target=(0, 0, 1.25), dark=True)
    start = cues.get("ticks", f0 + 8)
    rnd = random.Random(3)
    for r in range(3):
        for c in range(4):
            x, z = (c - 1.5) * 1.1, 0.58 + r * 1.08
            ph, scr = phone((origin[0] + x, rnd.uniform(-0.3, 0.3), z), screen="#16222e", scale=0.5, home="#5b6870")
            ph.rotation_euler = (0, 0, math.radians(rnd.uniform(-10, 10)))
            lit = start + (r * 4 + c) * 2
            # the screen lights up with the video when the share reaches this phone
            glow = bpy.data.materials.new("glow")
            glow.use_nodes = True
            nt = glow.node_tree
            nt.nodes.clear()
            em = nt.nodes.new("ShaderNodeEmission")
            em.inputs["Color"].default_value = lin("#3f8fb5")
            outn = nt.nodes.new("ShaderNodeOutputMaterial")
            nt.links.new(em.outputs[0], outn.inputs[0])
            s = em.inputs["Strength"]
            for f, v in ((f0, 0.08), (lit, 0.08), (lit + 3, 2.0), (lit + 10, 1.0)):
                s.default_value = v
                s.keyframe_insert("default_value", frame=f)
            scr.data.materials[0] = glow
            icon = play_icon((0, -0.06, 0.05), 0.36, ph)
            pop(icon, lit + 2, length=5)
            keys(ph, "scale", [(f0, (0.5, 0.5, 0.5)), (lit, (0.5, 0.5, 0.5)), (lit + 3, (0.55, 0.55, 0.55)), (lit + 7, (0.5, 0.5, 0.5))])
    dolly(cam, f0, f1, (0, 1.0, 0.05))
    root = overlay(cam)
    brand(root, dark=True)
    panel = ui_group(root, "count", 0, 5.55)
    ui_panel(panel, 6.2, 2.2, "#ffffff", 0, 0, radius=0.35)
    t, _ = counter(panel, line_shot(line)["to"], "", start, F(line["end"]), 0, 0.3, size=1.1)
    ui_text(panel, line_shot(line)["unit"], 0.46, "#44525b", 0, -0.72)
    pop(panel, start, length=7)
    return cam


def shot_caution(i, line, f0, f1, cues):
    origin, cam = studio(i, "#3d5a73", cam_loc=(0.55, -6.2, 1.8), target=(0.55, 0, 0.5), dark=True)
    es, _ = es_gabus((origin[0] - 0.05, -0.2, 0.06), 0.72)
    es.rotation_euler = (0, 0, math.radians(-20))
    cylinder(0.7, 0.06, (origin[0] - 0.05, -0.2, 0.03), solid("#eef2f4", rough=0.25, coat=0.5), verts=64, name="plate")
    sign = caution_sign((origin[0] + 1.1, 0.3, 0), 0.95)
    sign.rotation_euler = (0, 0, math.radians(-12))
    pop(sign, cues.get("sign", f0 + 20), size=0.95, length=8)
    dolly(cam, f0, f1, (0.2, 0.7, 0))
    root = overlay(cam)
    brand(root, dark=True)
    return cam


def shot_lab(i, line, f0, f1, cues):
    origin, cam = studio(i, "#2b4a55", cam_loc=(0.1, -5.9, 1.7), target=(0.1, 0, 0.7), dark=True)
    ox = origin[0]
    bpy.data.lights[f"key{i}"].specular_factor = 0.35  # its reflection would sit on the sample
    # rack at the back left: base, two posts, a top bar; three tubes of reagent
    rack = solid("#d8e2e8", rough=0.35)
    rx, ry = ox - 0.62, 0.45
    box((1.5, 0.5, 0.06), (rx, ry, 0.03), rack, 0.02, name="rack-base")
    for sx in (-0.72, 0.72):
        box((0.06, 0.06, 0.75), (rx + sx, ry, 0.4), rack, 0.01, name="rack-post")
    box((1.5, 0.45, 0.05), (rx, ry, 0.78), rack, 0.02, name="rack-bar")
    for k, (x, col) in enumerate(((-0.44, "#38bdf8"), (0.0, "#34d399"), (0.44, "#f472b6"))):
        test_tube((rx + x, ry, 0.06), liquid=col, fill=0.45, name=f"tube{k}")
    # beaker in front: the sample drops into it and fizzes
    bx, by = ox + 0.62, -0.35
    cylinder(0.42, 0.85, (bx, by, 0.425), glass_material("#e8f6ff", 0.08), verts=64, name="beaker", caps=False)
    cylinder(0.39, 0.5, (bx, by, 0.27), glass_material("#7dd3fc", 0.2, rim=0.25), verts=64, name="beaker-liquid")
    bpy.ops.mesh.primitive_torus_add(major_radius=0.42, minor_radius=0.02, major_segments=64, location=(bx, by, 0.85))
    lip = active()
    lip.data.materials.append(glass_material("#ffffff", 0.5))
    chunk, _ = es_gabus((bx, by, 2.2), 0.18, name="sample")
    drop = cues.get("drop", F(line["end"]) - 10)
    keys(chunk, "location", [(f0, (bx, by, 2.2)), (drop, (bx, by, 2.2)), (drop + 8, (bx - 0.05, by, 0.2)),
                             (drop + 11, (bx - 0.05, by, 0.25)), (drop + 14, (bx - 0.05, by, 0.22))])
    keys(chunk, "rotation_euler", [(f0, (0, 0, 0.3)), (drop + 8, (0.25, 0.1, 0.9))])
    rnd = random.Random(11)
    for k in range(7):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=rnd.uniform(0.025, 0.045), location=(0, 0, 0))
        b = active()
        bpy.ops.object.shade_smooth()
        b.data.materials.append(glass_material("#ffffff", 0.25, rim=1.5))
        x0, y0 = bx + rnd.uniform(-0.2, 0.15), by + rnd.uniform(-0.15, 0.15)
        t0 = drop + 9 + k * 2
        keys(b, "location", [(f0, (x0, y0, 0.25)), (t0, (x0, y0, 0.25)), (t0 + 14, (x0 + 0.03, y0, 0.5))])
        pop(b, t0, length=4)
    dolly(cam, f0, f1, (-0.3, 0.8, -0.1))
    root = overlay(cam)
    brand(root, dark=True)
    tag = ui_group(root, "lab-tag", -2.0, 4.6)
    ui_panel(tag, 3.8, 1.0, "#ffffff", 0, 0, radius=0.25)
    ui_text(tag, "Laboratorium", 0.5, INK, 0, -0.02, font=FONT_HEAVY)
    pop(tag, drop - 4, length=7)
    return cam


def shot_cross_section(i, line, f0, f1, cues):
    origin, cam = studio(i, "#8aa994", cam_loc=(0, -5.2, 1.7), target=(0, 0, 0.5))
    box((2.05, 1.3, 0.08), (origin[0], 0, 0.04), solid("#33443c", rough=0.6), 0.02, name="board")
    extra_light(origin, (-2.6, -2.8, 1.6), 180, 2.5, (0.3, 0, 0.5), name=f"cutfill{i}")
    es, halves = es_gabus((origin[0], 0, 0.08), 0.95, halves=True)
    cut = cues.get("slice", f0 + 6)
    knife = box((0.03, 1.2, 0.9), (origin[0], 0, 2.2), solid("#c8d0d5", rough=0.15, metal=1.0), 0.01, name="knife")
    keys(knife, "location", [(f0, (origin[0], 0, 2.6)), (cut, (origin[0], 0, 2.6)), (cut + 6, (origin[0], 0, 0.6)),
                             (cut + 12, (origin[0], 0, 3.8))])
    # open like a book: each half slides out, then turns its cut face to the camera
    for side, h in zip((-1, 1), halves):
        keys(h, "location", [(f0, (0, 0, 0)), (cut + 6, (0, 0, 0)), (cut + 14, (side * 0.36, 0, 0))])
        keys(h, "rotation_euler", [(f0, (0, 0, 0)), (cut + 8, (0, 0, 0)), (cut + 18, (0, 0, math.radians(side * 50)))])
    dolly(cam, f0, f1, (0, 0.6, -0.2))
    root = overlay(cam)
    brand(root)
    for k, chk in enumerate(line_shot(line)["checks"]):
        y = 5.9 - k * 1.35
        row = ui_group(root, f"check{k}", 0, y)
        ui_panel(row, 7.6, 1.15, "#ffffff", 0, 0, radius=0.28, shadow="#6b8a75")
        check_badge(row, chk["ok"], -3.15, 0, 0.4)
        ui_text(row, chk["text"], 0.52, INK, -2.5, -0.02, align="LEFT")
        pop(row, cues.get(f"check{k}", cut + 20 + 12 * k), length=6)
    return cam


def shot_two_checks(i, line, f0, f1, cues):
    origin, cam = studio(i, "#8fa3b6", cam_loc=(0, -6.4, 1.2), target=(0, 0, 0.35))
    mg = magnifier((origin[0] - 0.1, 0, 1.15), 0.72)
    right = cues.get("right", f0 + 30)
    keys(mg, "location", [(f0, (origin[0] - 0.1, 0, 1.15)), (right - 4, (origin[0] - 0.1, 0, 1.15)),
                          (right + 8, (origin[0] - 1.0, 0, 1.0))])
    keys(mg, "rotation_euler", [(f0, (0, math.radians(-4), math.radians(-18))), (right - 4, (0, math.radians(-16), math.radians(-6))),
                                (right + 8, (0, math.radians(-12), math.radians(-12)))])
    fac = factory((origin[0] + 0.85, 0.25, 0.0), 0.8)
    fac.rotation_euler = (0, 0, math.radians(-22))
    pop(mg, cues.get("left", f0 + 6), size=0.72, length=8)
    pop(fac, cues.get("right", f0 + 30), size=0.8, length=8)
    dolly(cam, f0, f1, (0, 0.3, 0))
    root = overlay(cam)
    brand(root)
    s = STORY_LINE_SHOT[line["id"]]
    for side, label, ev in ((-1, s["left"], "left"), (1, s["right"], "right")):
        g = ui_group(root, f"name{side}", side * 2.15, -2.05)
        ui_panel(g, 3.8, 1.0, "#ffffff", 0, 0, radius=0.25, shadow="#71869b")
        ui_text(g, label, 0.42, INK, 0, -0.02)
        pop(g, cues.get(ev, f0 + 6), length=6)
        b = check_badge(root, True, side * 3.85, -1.55, 0.4)  # on each card's outer corner
        pop(b, cues.get("tick", F(line["end"]) - 6) - 6 + (0 if side < 0 else 2), length=6)
    return cam


def shot_verdict(i, line, f0, f1, cues):
    origin, cam = studio(i, "#2a2427", cam_loc=(0, -4.4, 2.0), target=(0, 0, 0.35), dark=True)
    es, _ = es_gabus((origin[0], 0, 0), 1.0)
    es.rotation_euler = (0, 0, math.radians(-15))
    start = cam.location.copy()
    dolly(cam, f0, f1, (0, 0.6, -0.1))
    root = overlay(cam)
    brand(root, dark=True)
    hit = cues.get("stamp", F(line["end"]) - 8)
    # a rubber stamp: thick dark edge below, red face, white inner border, the word
    stamp = ui_group(root, "stamp", 0, -0.1)
    ui_panel(stamp, 6.6, 2.3, "#7d1b1b", 0.07, -0.1, radius=0.34, name="stamp-edge", z=-0.01)
    ui_panel(stamp, 6.6, 2.3, RED, 0, 0, radius=0.34)
    ui_panel(stamp, 6.0, 1.75, "#ffffff", 0, 0, radius=0.22, name="stamp-line", z=0.01)
    ui_panel(stamp, 5.8, 1.55, RED, 0, 0, radius=0.18, name="stamp-inner", z=0.02)
    ui_text(stamp, STORY["verdict"], 1.3, "#ffffff", 0, -0.08, font=FONT_HEAVY)
    stamp.rotation_euler = (0, 0, math.radians(-7))
    keys(stamp, "scale", [(1, (0, 0, 0)), (hit - 1, (0, 0, 0)), (hit, (2.2, 2.2, 2.2)), (hit + 4, (0.82, 0.82, 0.82)), (hit + 8, (0.88, 0.88, 0.88))])
    # the impact shakes the camera, on top of the dolly's straight path
    for k, (dx, dz) in enumerate(((0.05, -0.04), (-0.04, 0.03), (0.02, -0.01), (0, 0))):
        p = (hit + 4 + k - f0) / max(1, f1 - f0)
        key(cam, "location", hit + 4 + k, (start.x + dx, start.y + 0.6 * PERSP * p, start.z - 0.1 * PERSP * p + dz))
    return cam


def shot_outro(i, line, f0, f1, cues):
    """Sign-off: where to check the next claim. The checker is MAFINDO's service, not
    ours, so the card names who runs it. No captions here, so the layout uses the
    caption band too (it stays clear of the apps' buttons below -4.6)."""
    origin, cam = studio(i, "#efe8dc", cam_loc=(0, -5.5, 1.5), target=(0, 0, 0.9), fade=0.85)
    ph, reply = chat_phone((origin[0], 0, 1.7), 0.9)
    ph.rotation_euler = (math.radians(4), 0, math.radians(-12))
    pop(ph, f0 + 1, size=0.9, length=9)
    pop(reply, cues.get("card", f0 + 12) - 4, length=8)
    root = overlay(cam)
    ui_text(root, "ANTI-TIMPA", 0.55, INK, 0, 6.6, font=FONT_HEAVY)
    ui_text(root, "Cek dulu sebelum sebar.", 0.74, INK, 0, -0.9, font=FONT_HEAVY)
    c = STORY.get("checker")
    if c:
        card = ui_group(root, "checker", 0, -2.55)
        ui_panel(card, 8.0, 2.1, WA_GREEN, 0, 0, radius=0.35, shadow="#c9bfae")
        ui_text(card, f"Ragu? Chat {c['name']} di WhatsApp", 0.42, "#ffffff", 0, 0.5)
        ui_text(card, c["number"], 0.84, "#ffffff", 0, -0.4, font=FONT_HEAVY)
        pop(card, cues.get("card", f0 + 12), length=8)
        ui_text(root, f"Layanan {c['by']}  ·  Sumber: {STORY['source_name']}", 0.36, "#4d5a62", 0, -4.0)
    else:
        ui_text(root, f"Sumber: {STORY['source_name']}", 0.5, "#4d5a62", 0, -2.3)
    return cam


SHOTS = {"phone_counter": shot_phone_counter, "hero_treat": shot_hero_treat, "phone_grid": shot_phone_grid,
         "caution": shot_caution, "lab": shot_lab, "cross_section": shot_cross_section,
         "two_checks": shot_two_checks, "verdict": shot_verdict, "outro": shot_outro}
STORY_LINE_SHOT = {ln["id"]: ln["shot"] for ln in STORY["lines"]}
STORY_LINE = {ln["id"]: ln for ln in STORY["lines"]}


def line_shot(line):
    return STORY_LINE_SHOT[line["id"]]


# ---------- build ----------
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
FONT_REG = bpy.data.fonts.load(str(FONT)) if FONT.exists() else None
FONT_HEAVY = bpy.data.fonts.load(str(HEAVY)) if HEAVY.exists() else FONT_REG
SYM = Path(r"C:\Windows\Fonts\seguisym.ttf")
FONT_SYMBOL = bpy.data.fonts.load(str(SYM)) if SYM.exists() else FONT_HEAVY

scene.render.fps = FPS
scene.render.resolution_x, scene.render.resolution_y = 1080, 1920
scene.render.resolution_percentage = SCALE
for engine in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
    try:
        scene.render.engine = engine
        break
    except TypeError:
        continue
if hasattr(scene, "eevee"):
    scene.eevee.taa_render_samples = 40
scene.view_settings.view_transform = "Standard"
scene.render.image_settings.file_format = "PNG"
scene.render.filepath = str(OUT / "frames" / "####")
world = bpy.data.worlds.new("w")
scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = lin("#d8dee2")
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.18

lines = TL["lines"]
for i, line in enumerate(lines):
    hold = lambda k: STORY_LINE.get(lines[k]["id"], {}).get("hold", 0.0)  # noqa: E731
    f0 = 1 if i == 0 else F(line["start"] - 0.12 + hold(i - 1))
    f1 = F(lines[i + 1]["start"] - 0.12 + hold(i)) - 1 if i + 1 < len(lines) else F(TL["duration"])
    cam = SHOTS[line_shot(line)["type"]](i, line, f0, f1, cue_frames(line["id"]))
    marker = scene.timeline_markers.new(line["id"], frame=f0)
    marker.camera = cam
    if i == 0:
        scene.camera = cam
scene.frame_start, scene.frame_end = 1, F(TL["duration"])
bpy.app.handlers.frame_change_pre.append(update_counters)

if "--save" in argv:
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "scene.blend"))
if STILLS:
    for f in STILLS:
        scene.frame_set(f)
        update_counters(scene)
        scene.render.filepath = str(OUT / "stills" / f"{f:04d}.png")
        bpy.ops.render.render(write_still=True)
else:
    bpy.ops.render.render(animation=True)
