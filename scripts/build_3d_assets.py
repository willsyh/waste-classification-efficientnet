"""Bangun aset 3D meja putar Smart Bank Sampah di Blender, lalu ekspor ke GLB.

Jalankan (Blender 4.2+ / 5.x):
    blender --background --factory-startup --python scripts/build_3d_assets.py -- [--preview out.png]

Hasil:
    app/web/assets/sampah.glb     dipakai Three.js di app/web/index.html
    assets/3d/sampah.blend        berkas sumber untuk diedit di Blender

Setiap kelas sampah adalah satu Empty bernama  obj_<kelas>  (tanda '-' jadi '_')
dengan titik asal di dasar tengah objek, tinggi kira-kira 1,6-1,9 unit.
Meja putar bernama  pedestal  dengan permukaan atas di z = 0,2.
Semua bentuk diputar (lathe) dari profil berfilet, dibevel, dan di-shade smooth;
tekstur (kardus, label, kulit apel, kertas bergaris) dibuat prosedural dengan numpy
lalu dikemas ke dalam GLB.
"""
import math
import os
import sys

import bmesh
import bpy
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GLB = os.path.join(ROOT, "app", "web", "assets", "sampah.glb")
BLEND = os.path.join(ROOT, "assets", "3d", "sampah.blend")
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
PREVIEW = argv[argv.index("--preview") + 1] if "--preview" in argv else None

rng = np.random.default_rng(7)

# ---------------------------------------------------------------- scene reset
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = "METRIC"


# ---------------------------------------------------------------- helpers: colour
def lin(h):
    """'#rrggbb' sRGB -> linear RGBA tuple."""
    h = h.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(((x / 12.92) if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4) for x in c) + (1.0,)


# ---------------------------------------------------------------- helpers: images
def blur(a, s, axis):
    if s <= 0:
        return a
    out = np.zeros_like(a)
    for k in range(-s, s + 1):
        out += np.roll(a, k, axis=axis)
    return out / (2 * s + 1)


def noise(h, w, sx, sy, seed):
    r = np.random.default_rng(seed).random((h, w))
    for _ in range(2):
        r = blur(blur(r, sx, 1), sy, 0)
    r -= r.min()
    return r / max(r.max(), 1e-6)


def make_image(name, rgb, non_color=False):
    """rgb: (H, W, 3) float 0..1 in sRGB (or raw data if non_color); row 0 = bottom (v=0)."""
    h, w, _ = rgb.shape
    img = bpy.data.images.new(name, w, h, alpha=False, is_data=non_color)
    if non_color:  # must be set before writing pixels: changing it later resets the buffer
        img.colorspace_settings.name = "Non-Color"
    px = np.concatenate([np.clip(rgb, 0, 1), np.ones((h, w, 1))], axis=2).astype(np.float32)
    img.pixels.foreach_set(px.ravel())
    img.file_format = "PNG"
    img.pack()
    return img


def normal_from_height(hgt, strength):
    dx = (np.roll(hgt, -1, 1) - np.roll(hgt, 1, 1)) * strength
    dy = (np.roll(hgt, -1, 0) - np.roll(hgt, 1, 0)) * strength
    n = np.stack([-dx, -dy, np.ones_like(hgt)], axis=2)
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return n * 0.5 + 0.5


def grid(h, w):
    v, u = np.mgrid[0:h, 0:w]
    return u / w, v / h  # 0..1


def paint(img, mask, col, alpha=1.0):
    m = np.clip(mask.astype(np.float32), 0, 1)[..., None] * alpha
    img[:] = img * (1 - m) + np.array(col)[None, None, :] * m


def hexf(h):
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- textures
def tex_cardboard():
    S = 512
    u, v = grid(S, S)
    fib = noise(S, S, 22, 1, 1)           # fibre streaks along u
    low = noise(S, S, 40, 40, 2)
    grain = np.random.default_rng(3).random((S, S))
    corr = 0.5 + 0.5 * np.sin(v * 2 * np.pi * 34)
    shade = 0.86 + 0.1 * low + 0.07 * fib + 0.035 * grain
    img = np.array(hexf("#b98a58"))[None, None, :] * shade[..., None]
    ink = hexf("#5b3a1c")
    # two "this way up" arrows, printed slightly faded
    for cx in (0.38, 0.62):
        shaft = (abs(u - cx) < 0.018) & (v > 0.30) & (v < 0.58)
        head = (v >= 0.58) & (v < 0.70) & (abs(u - cx) < (0.70 - v) * 0.55)
        paint(img, shaft | head, ink, 0.78)
    paint(img, (v > 0.22) & (v < 0.235) & (abs(u - 0.5) < 0.2), ink, 0.7)
    img *= (0.94 + 0.06 * grain)[..., None]
    hgt = 0.55 * fib + 0.25 * corr + 0.2 * grain
    return make_image("T_Cardboard", img), make_image("T_Cardboard_N", normal_from_height(hgt, 1.6), True)


def tex_paper_ruled():
    S = 512
    u, v = grid(S, S)
    g = np.random.default_rng(4).random((S, S))
    img = np.array(hexf("#f7f4ec"))[None, None, :] * (0.975 + 0.025 * g)[..., None]
    lines = (np.mod(v * S, 22) < 1.6) & (v < 0.9)
    paint(img, lines, hexf("#9cc3e6"), 0.9)
    paint(img, abs(u - 0.13) < 0.0035, hexf("#e58a8a"), 0.9)
    # a few hand-written-ish strokes
    for row in range(6):
        y = 0.82 - row * 22 * 2 / S
        length = 0.3 + 0.45 * ((row * 37) % 10) / 10
        wav = y + 0.006 * np.sin(u * 160 + row)
        paint(img, (abs(v - wav) < 0.0028) & (u > 0.17) & (u < 0.17 + length), hexf("#3b4c7a"), 0.55)
    return make_image("T_Paper_Ruled", img)


def tex_apple():
    W, H = 512, 256
    u, v = grid(H, W)
    streak = noise(H, W, 2, 18, 5)
    blot = noise(H, W, 30, 14, 6)
    red, yel = np.array(hexf("#a81c1a")), np.array(hexf("#d6a83a"))
    k = np.clip(0.18 * streak + 0.22 * blot + 0.5 * smoothstep(0.7, 0.98, v) + 0.3 * smoothstep(0.2, 0.0, v) - 0.08, 0, 1)
    img = red[None, None, :] * (1 - k[..., None]) + yel[None, None, :] * k[..., None]
    img *= (0.88 + 0.12 * noise(H, W, 1, 6, 8))[..., None]
    dots = np.random.default_rng(9).random((H, W)) > 0.9988
    paint(img, blur(blur(dots.astype(float), 1, 0), 1, 1) > 0.05, hexf("#e9c98a"), 0.45)
    return make_image("T_Apple", img)


def tex_banana():
    """Outer banana skin along one peel strip: u = neck -> tip, v = across the strip."""
    W, H = 512, 128
    u, v = grid(H, W)
    streak = noise(H, W, 18, 1, 21)                      # fibres run along the strip
    img = np.array(hexf("#e6b012"))[None, None, :] * (0.92 + 0.08 * streak)[..., None]
    # the ridge where two skin facets meet: a faint darker line down the middle
    paint(img, smoothstep(0.04, 0.0, abs(v - 0.5)), hexf("#b07f10"), 0.55)
    # greenish-brown near the stem, dark bruised tip
    paint(img, smoothstep(0.14, 0.0, u), hexf("#8c7a28"), 0.8)
    paint(img, smoothstep(0.86, 0.99, u), hexf("#4a3216"), 0.95)
    # sugar spots: small dark freckles, a few larger bruises
    rng2 = np.random.default_rng(22)
    small = blur(blur((rng2.random((H, W)) > 0.993).astype(float), 1, 0), 2, 1) > 0.04
    big = blur(blur((rng2.random((H, W)) > 0.99975).astype(float), 3, 0), 5, 1) > 0.02
    paint(img, small, hexf("#3a2410"), 0.95)
    paint(img, big, hexf("#5a3a14"), 0.7)
    return make_image("T_Banana", img)


def tex_battery():
    W, H = 512, 256
    u, v = grid(H, W)
    img = np.zeros((H, W, 3)) + np.array(hexf("#1d2124"))
    paint(img, v > 0.62, hexf("#e0473a"))
    paint(img, abs(v - 0.62) < 0.018, hexf("#ffc93c"))
    # brushed sheen on the dark part
    img *= (0.92 + 0.08 * noise(H, W, 30, 0, 10))[..., None]
    for cu in (0.25, 0.75):       # "+" on both sides
        plus = ((abs(u - cu) < 0.035) & (abs(v - 0.80) < 0.011 * 2)) | ((abs(u - cu) < 0.008) & (abs(v - 0.80) < 0.075))
        paint(img, plus, hexf("#ffffff"))
        bars = (abs(u - cu) < 0.06) & (abs(v - 0.36) < 0.012)
        paint(img, bars, hexf("#c9d0cf"))
        paint(img, (abs(u - cu) < 0.06) & (abs(v - 0.30) < 0.006), hexf("#7d8786"))
    return make_image("T_Battery", img)


def tex_can():
    W, H = 512, 256
    u, v = grid(H, W)
    img = np.zeros((H, W, 3)) + np.array(hexf("#d63a2f"))
    wave = 0.5 + 0.08 * np.sin(u * 2 * np.pi * 2)
    paint(img, abs(v - wave) < 0.07, hexf("#ffffff"))
    paint(img, abs(v - wave) < 0.025, hexf("#ffc93c"))
    paint(img, (v > 0.83) | (v < 0.17), hexf("#b32c23"))
    img *= (0.95 + 0.05 * noise(H, W, 40, 0, 11))[..., None]
    return make_image("T_Can", img)


def tex_pet_label():
    W, H = 512, 128
    u, v = grid(H, W)
    img = np.zeros((H, W, 3)) + np.array(hexf("#1f6fd1"))
    paint(img, v > 0.5 + 0.18 * np.sin(u * 2 * np.pi * 3), hexf("#4aa3ff"))
    paint(img, abs(v - (0.5 + 0.18 * np.sin(u * 2 * np.pi * 3))) < 0.05, hexf("#ffffff"))
    paint(img, (v < 0.1) | (v > 0.9), hexf("#ffffff"))
    return make_image("T_PET_Label", img)


def tex_beer_label():
    W, H = 512, 128
    u, v = grid(H, W)
    img = np.zeros((H, W, 3)) + np.array(hexf("#efe3c4"))
    img *= (0.96 + 0.04 * noise(H, W, 3, 3, 12))[..., None]
    paint(img, abs(v - 0.5) < 0.16, hexf("#0e3b38"))
    paint(img, abs(v - 0.5) < 0.05, hexf("#ffc93c"))
    paint(img, (abs(v - 0.12) < 0.012) | (abs(v - 0.88) < 0.012), hexf("#8a4f22"))
    return make_image("T_Beer_Label", img)


# ---------------------------------------------------------------- helpers: materials
MATS = {}


def mat(name, color="#ffffff", rough=0.5, metal=0.0, tex=None, normal=None, transmission=0.0, ior=1.45,
        coat=0.0, emission=None, emission_strength=0.0, double=False):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.use_backface_culling = not double
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = lin(color)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    p.inputs["IOR"].default_value = ior
    if transmission:
        p.inputs["Transmission Weight"].default_value = transmission
    if coat:
        p.inputs["Coat Weight"].default_value = coat
        p.inputs["Coat Roughness"].default_value = 0.08
    if emission:
        p.inputs["Emission Color"].default_value = lin(emission)
        p.inputs["Emission Strength"].default_value = emission_strength
    if tex is not None:
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = tex
        nt.links.new(t.outputs["Color"], p.inputs["Base Color"])
    if normal is not None:
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = normal
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = 0.6
        nt.links.new(t.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], p.inputs["Normal"])
    MATS[name] = m
    return m


# ---------------------------------------------------------------- helpers: geometry
def fillet(pts, n=6):
    """pts: (r, z) or (r, z, radius). Rounds every corner that has a radius."""
    out = []
    for i, p in enumerate(pts):
        rad = p[2] if len(p) > 2 else 0
        if i == 0 or i == len(pts) - 1 or rad <= 0:
            out.append((p[0], p[1]))
            continue
        p1 = np.array(p[:2], float)
        p0, p2 = np.array(pts[i - 1][:2], float), np.array(pts[i + 1][:2], float)
        d1, d2 = p0 - p1, p2 - p1
        l1, l2 = np.linalg.norm(d1), np.linalg.norm(d2)
        rr = min(rad, l1 * 0.48, l2 * 0.48)
        a, b = p1 + d1 / l1 * rr, p1 + d2 / l2 * rr
        for k in range(n + 1):
            t = k / n
            q = (1 - t) ** 2 * a + 2 * (1 - t) * t * p1 + t * t * b
            out.append((float(q[0]), float(q[1])))
    return out


def shell(outer, t):
    """Turn an outer profile (axis -> lip) into a closed thin-walled vessel profile."""
    P = np.array(outer, float)
    n = np.zeros_like(P)
    for i in range(len(P)):
        a, b = P[max(i - 1, 0)], P[min(i + 1, len(P) - 1)]
        d = b - a
        nn = np.array([d[1], -d[0]])
        n[i] = nn / max(np.linalg.norm(nn), 1e-9)
    inner = P[1:] - n[1:] * t
    inner[:, 0] = np.maximum(inner[:, 0], 0.002)
    prof = [tuple(p) for p in P] + [tuple(p) for p in inner[::-1]] + [(0.0, P[0][1] + t)]
    return prof


def mesh_obj(name, verts, faces, uvs=None, mat_idx=None, mats=(), parent=None, sharp_deg=32, smooth=True):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces])
    if uvs is not None:
        uvl = me.uv_layers.new(name="UVMap")
        for poly in me.polygons:
            fu = uvs[poly.index]
            for k, li in enumerate(poly.loop_indices):
                uvl.data[li].uv = fu[k]
    for m in mats:
        me.materials.append(m)
    if mat_idx is not None:
        me.polygons.foreach_set("material_index", list(mat_idx))
    if smooth:
        me.shade_smooth()
        if sharp_deg:
            me.set_sharp_from_angle(angle=math.radians(sharp_deg))
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    if parent is not None:
        ob.parent = parent
    return ob


def lathe(name, prof, segs=72, rfunc=None, matfn=None, mats=(), parent=None, sharp_deg=32, vrange=None):
    zs = [p[1] for p in prof]
    zmin, zmax = vrange if vrange else (min(zs), max(zs))
    verts, rings = [], []
    for (r, z) in prof:
        if r < 1e-5:
            rings.append([len(verts)])
            verts.append((0.0, 0.0, z))
        else:
            ring = []
            for j in range(segs):
                th = 2 * math.pi * j / segs
                rr = rfunc(r, z, th) if rfunc else r
                ring.append(len(verts))
                verts.append((rr * math.cos(th), rr * math.sin(th), z))
            rings.append(ring)
    faces, uvs, midx = [], [], []
    vv = lambda z: (z - zmin) / max(zmax - zmin, 1e-6)
    for i in range(len(prof) - 1):
        A, B = rings[i], rings[i + 1]
        za, zb = vv(prof[i][1]), vv(prof[i + 1][1])
        mi = matfn(i, prof[i], prof[i + 1]) if matfn else 0
        if len(A) == 1 and len(B) == 1:
            continue
        for j in range(segs):
            j2 = (j + 1) % segs
            u0, u1 = j / segs, (j + 1) / segs
            if len(A) == 1:
                faces.append((A[0], B[j2], B[j]))
                uvs.append([((u0 + u1) / 2, za), (u1, zb), (u0, zb)])
            elif len(B) == 1:
                faces.append((A[j], A[j2], B[0]))
                uvs.append([(u0, za), (u1, za), ((u0 + u1) / 2, zb)])
            else:
                faces.append((A[j], A[j2], B[j2], B[j]))
                uvs.append([(u0, za), (u1, za), (u1, zb), (u0, zb)])
            midx.append(mi)
    return mesh_obj(name, verts, faces, uvs, midx, mats, parent, sharp_deg)


def rbox(name, sx, sy, sz, mats, parent, loc=(0, 0, 0), rot=(0, 0, 0), bevel=0.02, segs=4):
    """Box with bevelled edges and weighted normals; per-face UVs 0..1."""
    x, y, z = sx / 2, sy / 2, sz / 2
    V = [(-x, -y, -z), (x, -y, -z), (x, y, -z), (-x, y, -z), (-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z)]
    F = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (3, 0, 4, 7)]
    UV = [[(0, 0), (0, 1), (1, 1), (1, 0)], [(0, 0), (1, 0), (1, 1), (0, 1)]] + [[(0, 0), (1, 0), (1, 1), (0, 1)]] * 4
    ob = mesh_obj(name, V, F, UV, [0] * 6, mats, parent, sharp_deg=0)
    bv = ob.modifiers.new("Bevel", "BEVEL")
    bv.width, bv.segments, bv.limit_method = bevel, segs, "NONE"
    bv.use_clamp_overlap = True
    ob.modifiers.new("WeightedNormal", "WEIGHTED_NORMAL").keep_sharp = True
    ob.location, ob.rotation_euler = loc, rot
    return ob


def sphere_obj(name, subdiv, radius, disp, mats, parent, sharp_deg=0, loc=(0, 0, 0)):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=radius)
    V = [disp(np.array(v.co)) for v in bm.verts]
    F = [[v.index for v in f.verts] for f in bm.faces]
    bm.free()
    UV = []
    for f in F:
        UV.append([(0.5 + math.atan2(V[i][1], V[i][0]) / (2 * math.pi), 0.5 + V[i][2] / (2 * radius)) for i in f])
    ob = mesh_obj(name, V, F, UV, [0] * len(F), mats, parent, sharp_deg)
    ob.location = loc
    return ob


def empty(name):
    e = bpy.data.objects.new(name, None)
    e.empty_display_size = 0.3
    bpy.context.scene.collection.objects.link(e)
    return e


# ================================================================ materials
t_card, t_card_n = tex_cardboard()
M = dict(
    alu=mat("Aluminium", "#c9ced3", 0.22, 1.0),
    gold=mat("Brass", "#d9a95a", 0.28, 1.0),
    cap_gold=mat("Crown_Cap", "#d4b35a", 0.3, 1.0),
    lid=mat("Jar_Lid", "#e9ecee", 0.3, 1.0),
    battery=mat("Battery_Label", tex=tex_battery(), rough=0.32, metal=0.35, coat=0.6),
    can=mat("Can_Paint", tex=tex_can(), rough=0.28, metal=0.6, coat=0.5),
    glass_brown=mat("Glass_Brown", "#7a3a12", 0.04, transmission=1.0, ior=1.5),
    glass_green=mat("Glass_Green", "#1f8a4c", 0.04, transmission=1.0, ior=1.5),
    glass_clear=mat("Glass_Clear", "#e8f6f2", 0.03, transmission=1.0, ior=1.5),
    pet=mat("PET_Clear", "#cfe6ff", 0.06, transmission=1.0, ior=1.45),
    pet_cap=mat("PET_Cap", "#2a7de1", 0.38, coat=0.3),
    pet_label=mat("PET_Label", tex=tex_pet_label(), rough=0.35, double=True),
    beer_label=mat("Beer_Label", tex=tex_beer_label(), rough=0.6, double=True),
    cork=mat("Cork", "#b88a5a", 0.85),
    foil=mat("Foil_Wine", "#7d1c24", 0.3, 0.8),
    card=mat("Cardboard", tex=t_card, normal=t_card_n, rough=0.9),
    tape=mat("Tape", "#e1cd9f", 0.25, coat=0.4),
    paper=mat("Paper_Plain", "#f4f1e8", 0.85),
    paper2=mat("Paper_Cream", "#efe6d2", 0.85),
    ruled=mat("Paper_Ruled", tex=tex_paper_ruled(), rough=0.85),
    apple=mat("Apple_Skin", tex=tex_apple(), rough=0.38, coat=0.35),
    stem=mat("Apple_Stem", "#5a3d1e", 0.8),
    leaf=mat("Leaf", "#4c8f3a", 0.45, double=True),
    banana=mat("Banana_Peel", tex=tex_banana(), rough=0.55),
    banana_in=mat("Banana_Inner", "#efe3bd", 0.8),
    banana_stem=mat("Banana_Stem", "#4f3a1d", 0.85),
    bag=mat("Trash_Bag", "#3a4341", 0.3, coat=0.5),
    ped_top=mat("Pedestal_Top", "#0f3835", 0.42, 0.15),
    ped_rim=mat("Pedestal_Rim", "#2a6a63", 0.3, 0.7),
    ped_glow=mat("Pedestal_Glow", "#ffc93c", 0.4, emission="#ffc93c", emission_strength=2.0),
)

# ================================================================ pedestal
ped = empty("pedestal")
ped_prof = fillet([(0, 0.0), (3.15, 0.0, 0.06), (3.32, 0.07, 0.08), (3.32, 0.15, 0.03), (3.22, 0.2, 0.02),
                   (3.06, 0.2, 0.004), (3.05, 0.185, 0.004), (2.98, 0.185, 0.004), (2.97, 0.2, 0.004), (0, 0.2)])


def ped_mat(i, a, b):
    r = (a[0] + b[0]) / 2
    if 2.965 < r < 3.065 and min(a[1], b[1]) < 0.199:
        return 2
    return 1 if r > 3.1 else 0


lathe("pedestal_mesh", ped_prof, 96, matfn=ped_mat, mats=(M["ped_top"], M["ped_rim"], M["ped_glow"]), parent=ped)

# ================================================================ battery
o = empty("obj_battery")
prof = fillet([(0, 0.0), (0.29, 0.0, 0.03), (0.31, 0.03, 0.03), (0.31, 1.45, 0.04), (0.28, 1.48, 0.02),
               (0.13, 1.48, 0.015), (0.12, 1.49, 0.01), (0.12, 1.57, 0.03), (0, 1.57)], 8)
lathe("battery_body", prof, 72,
      matfn=lambda i, a, b: 1 if (min(a[1], b[1]) > 0.025 and max(a[1], b[1]) < 1.455 and min(a[0], b[0]) > 0.305) else 0,
      mats=(M["alu"], M["battery"]), parent=o, vrange=(0.03, 1.45))
# brass terminal sits on top of the aluminium cap
lathe("battery_terminal", fillet([(0, 1.485), (0.125, 1.485), (0.125, 1.575, 0.03), (0, 1.575)], 6), 48,
      mats=(M["gold"],), parent=o)

# ================================================================ organic: apple + leaf + banana peel
o = empty("obj_biological")
apple_prof = fillet([(0, 0.07), (0.12, 0.02, 0.06), (0.36, 0.0, 0.14), (0.53, 0.2, 0.16), (0.55, 0.45, 0.16),
                     (0.47, 0.76, 0.14), (0.27, 0.86, 0.1), (0.1, 0.8, 0.05), (0, 0.72)], 10)
lathe("apple", apple_prof, 72, rfunc=lambda r, z, th: r * (1 + 0.035 * math.cos(5 * th) * min(1, z / 0.5)),
      mats=(M["apple"],), parent=o, sharp_deg=0)
st = lathe("apple_stem", fillet([(0, 0), (0.028, 0, 0.01), (0.022, 0.24, 0.01), (0, 0.24)]), 16,
           mats=(M["stem"],), parent=o, sharp_deg=0)
st.location, st.rotation_euler = (0, 0, 0.72), (0.0, 0.32, 0.0)
# leaf
nx, ny, L = 16, 7, 0.46
V, F, UV = [], [], []
for i in range(nx + 1):
    t = i / nx
    w = 0.13 * math.sin(math.pi * t) ** 0.8 * (1 - 0.2 * t)
    for j in range(ny + 1):
        s = j / ny * 2 - 1
        V.append((t * L, s * w, 0.14 * (t * L) ** 2 * 3 + 0.05 * s * s - 0.03 * t))
for i in range(nx):
    for j in range(ny):
        a = i * (ny + 1) + j
        F.append((a, a + ny + 1, a + ny + 2, a + 1))
        UV.append([(i / nx, j / ny), ((i + 1) / nx, j / ny), ((i + 1) / nx, (j + 1) / ny), (i / nx, (j + 1) / ny)])
lf = mesh_obj("apple_leaf", V, F, UV, [0] * len(F), (M["leaf"],), o, sharp_deg=0)
lf.location, lf.rotation_euler = (0.05, 0.0, 0.9), (0.25, -0.35, 0.5)
# banana peel beside the apple, the classic dropped-peel silhouette: a dark stem on top,
# four strips arching out and down to the table, yellow freckled skin outside, cream inside,
# bruised brown tips curling up off the table
peel = empty("banana_peel")
peel.parent = o
NECK = 0.4
strips = [(0.35, 0.60), (1.85, 0.52), (3.3, 0.64), (4.75, 0.55)]  # (angle, reach): uneven, like a real peel
for k, (ang, reach) in enumerate(strips):
    V, F, UV = [], [], []
    n, m = 28, 6
    for i in range(n + 1):
        t = i / n
        r = 0.045 + reach * t
        # arch: leaves the neck almost vertically, lands on the table, tip curls back up
        z = NECK * (1 - t) ** 1.7 + 0.012 + 0.05 * smoothstep(0.84, 1.0, np.array(t)).item()
        w = 0.034 + 0.1 * math.sin(math.pi * min(1.0, 0.12 + 0.95 * t)) ** 0.8
        cx, cy = math.cos(ang) * r, math.sin(ang) * r
        px, py = -math.sin(ang), math.cos(ang)
        for j in range(m + 1):
            s = j / m * 2 - 1
            # each strip is a slice of a tube: crowned across its width
            V.append((cx + px * s * w, cy + py * s * w, z + 0.035 * (1 - s * s) * (0.4 + 0.6 * math.sin(math.pi * t))))
    for i in range(n):
        for j in range(m):
            a = i * (m + 1) + j
            F.append((a, a + m + 1, a + m + 2, a + 1))
            UV.append([(i / n, j / m), ((i + 1) / n, j / m), ((i + 1) / n, (j + 1) / m), (i / n, (j + 1) / m)])
    pe = mesh_obj(f"banana_peel_{k}", V, F, UV, [0] * len(F), (M["banana"], M["banana_in"]), peel, sharp_deg=0)
    sol = pe.modifiers.new("Solidify", "SOLIDIFY")
    sol.thickness = 0.022
    sol.material_offset = 1        # the inner shell is the cream flesh side
    sol.material_offset_rim = 1
    pe.modifiers.new("Subsurf", "SUBSURF").levels = 1
# stem: short tapered stalk with a dark cut end, slightly tilted
bst = lathe("banana_stem", fillet([(0, NECK - 0.05), (0.06, NECK - 0.05, 0.02), (0.05, NECK + 0.06, 0.01),
                                   (0.038, NECK + 0.16, 0.01), (0, NECK + 0.17)]), 24,
            mats=(M["banana_stem"],), parent=peel, sharp_deg=0)
bst.rotation_euler = (0.18, -0.12, 0.0)
peel.location = (0.5, -0.36, 0.0)
peel.rotation_euler = (0.0, 0.0, 0.4)
peel.scale = (1.15, 1.15, 1.15)
o.scale = (1.12, 1.12, 1.12)

# ================================================================ glass bottles
o = empty("obj_brown_glass")
outer = fillet([(0, 0.05), (0.22, 0.0, 0.04), (0.33, 0.06, 0.06), (0.33, 1.0, 0.14), (0.135, 1.32, 0.22),
                (0.12, 1.6, 0.02), (0.14, 1.62, 0.01), (0.14, 1.67, 0.01), (0.12, 1.69)], 8)
lathe("brown_bottle", shell(outer, 0.022), 56, mats=(M["glass_brown"],), parent=o)
lathe("brown_label", [(0.336, 0.3), (0.336, 0.82)], 72, mats=(M["beer_label"],), parent=o, sharp_deg=0)
lathe("crown_cap", fillet([(0, 1.725), (0.135, 1.725, 0.02), (0.15, 1.69, 0.015), (0.152, 1.62), (0.145, 1.62), (0.13, 1.66)], 5), 84,
      rfunc=lambda r, z, th: r * (1 + (0.045 * math.cos(21 * th) if z < 1.705 and r > 0.14 else 0)),
      mats=(M["cap_gold"],), parent=o)

o = empty("obj_green_glass")
outer = fillet([(0, 0.15), (0.17, 0.05, 0.06), (0.27, 0.0, 0.03), (0.3, 0.06, 0.05), (0.3, 1.12, 0.16),
                (0.125, 1.48, 0.24), (0.11, 1.78), (0.125, 1.8, 0.01), (0.125, 1.86, 0.01), (0.108, 1.87)], 8)
lathe("green_bottle", shell(outer, 0.022), 56, mats=(M["glass_green"],), parent=o)
lathe("wine_foil", fillet([(0.118, 1.62), (0.118, 1.85, 0.01), (0.13, 1.86, 0.01), (0.13, 1.9, 0.015), (0, 1.9)], 5), 48,
      mats=(M["foil"],), parent=o)

o = empty("obj_white_glass")
outer = fillet([(0, 0.04), (0.33, 0.0, 0.05), (0.42, 0.07, 0.09), (0.42, 0.86, 0.12), (0.35, 0.96, 0.04),
                (0.35, 1.08, 0.01), (0.33, 1.09)], 8)
lathe("jar", shell(outer, 0.025), 56, mats=(M["glass_clear"],), parent=o)
lid = lathe("jar_lid", fillet([(0.355, 0.98), (0.375, 0.99, 0.01), (0.375, 1.17, 0.03), (0.33, 1.19, 0.03), (0, 1.19)], 6), 96,
            rfunc=lambda r, z, th: r * (1 + (0.012 * max(0.0, math.cos(48 * th)) if 1.0 < z < 1.16 else 0)),
            mats=(M["lid"],), parent=o)
o.scale = (1.15, 1.15, 1.15)

# ================================================================ plastic PET bottle
o = empty("obj_plastic")
outer = fillet([(0, 0.04), (0.2, 0.0, 0.04), (0.33, 0.03, 0.06), (0.36, 0.13, 0.05), (0.36, 0.5, 0.02),
                (0.345, 0.53, 0.02), (0.36, 0.56, 0.02), (0.36, 0.95, 0.12), (0.16, 1.33, 0.18), (0.13, 1.42),
                (0.13, 1.46), (0.175, 1.47, 0.008), (0.175, 1.49, 0.008), (0.13, 1.5), (0.13, 1.58), (0.115, 1.585)], 8)
lathe("pet_bottle", shell(outer, 0.014), 56,
      rfunc=lambda r, z, th: r * (1 - (0.09 * max(0.0, math.cos(5 * th)) * (1 - z / 0.13) if z < 0.13 else 0)),
      mats=(M["pet"],), parent=o)
lathe("pet_label", [(0.366, 0.6), (0.366, 0.92)], 72, mats=(M["pet_label"],), parent=o, sharp_deg=0)
lathe("pet_cap", fillet([(0.14, 1.5), (0.155, 1.5, 0.01), (0.155, 1.68, 0.025), (0, 1.68)], 6), 96,
      rfunc=lambda r, z, th: r * (1 + (0.03 * max(0.0, math.cos(36 * th)) if 1.51 < z < 1.66 else 0)),
      mats=(M["pet_cap"],), parent=o)

# ================================================================ metal can
o = empty("obj_metal")
prof = fillet([(0, 0.11), (0.24, 0.02, 0.05), (0.3, 0.0, 0.02), (0.36, 0.06, 0.04), (0.4, 0.17, 0.05),
               (0.4, 1.06, 0.06), (0.335, 1.2, 0.03), (0.34, 1.245, 0.012), (0.325, 1.255, 0.008),
               (0.31, 1.215, 0.01), (0, 1.215)], 8)
lathe("can_body", prof, 96,
      matfn=lambda i, a, b: 1 if (min(a[1], b[1]) > 0.16 and max(a[1], b[1]) < 1.07 and min(a[0], b[0]) > 0.39) else 0,
      mats=(M["alu"], M["can"]), parent=o, vrange=(0.16, 1.07))
# pull tab: stadium ring with a hole, extruded
bm = bmesh.new()


def stadium(length, rad, n, cx=0.0):
    pts = []
    for k in range(n):
        a = math.pi / 2 + math.pi * k / (n - 1)
        pts.append((cx - length / 2 + rad * math.cos(a), rad * math.sin(a)))
    for k in range(n):
        a = -math.pi / 2 + math.pi * k / (n - 1)
        pts.append((cx + length / 2 + rad * math.cos(a), rad * math.sin(a)))
    return pts


outer2, inner2 = stadium(0.14, 0.065, 14), stadium(0.07, 0.03, 14, cx=0.03)
th = 0.014
vo = [bm.verts.new((x, y, 0)) for x, y in outer2] + [bm.verts.new((x, y, th)) for x, y in outer2]
vi = [bm.verts.new((x, y, 0)) for x, y in inner2] + [bm.verts.new((x, y, th)) for x, y in inner2]
N = len(outer2)
for k in range(N):
    k2 = (k + 1) % N
    bm.faces.new((vo[N + k], vo[N + k2], vi[N + k2], vi[N + k]))  # top
    bm.faces.new((vo[k], vi[k], vi[k2], vo[k2]))                  # bottom
    bm.faces.new((vo[k], vo[k2], vo[N + k2], vo[N + k]))          # outer wall
    bm.faces.new((vi[k], vi[N + k], vi[N + k2], vi[k2]))          # inner wall
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
V = [tuple(v.co) for v in bm.verts]
F = [[v.index for v in f.verts] for f in bm.faces]
bm.free()
tab = mesh_obj("can_tab", V, F, None, [0] * len(F), (M["alu"],), o, sharp_deg=40)
bv = tab.modifiers.new("Bevel", "BEVEL")
bv.width, bv.segments, bv.limit_method = 0.004, 2, "ANGLE"
tab.location, tab.rotation_euler = (0.06, 0.0, 1.222), (0, -0.04, 0)
lathe("can_rivet", fillet([(0, 1.215), (0.025, 1.215), (0.025, 1.232, 0.01), (0, 1.236)], 4), 24,
      mats=(M["alu"],), parent=o)
o.scale = (1.12, 1.12, 1.12)

# ================================================================ cardboard box
o = empty("obj_cardboard")
W_, D_, H_ = 1.4, 1.0, 0.95
rbox("box", W_, D_, H_, (M["card"],), o, loc=(0, 0, H_ / 2), bevel=0.025)
# top flaps seam + packing tape
rbox("tape_top", 0.24, D_ + 0.006, 0.006, (M["tape"],), o, loc=(0, 0, H_ + 0.001), bevel=0.002, segs=2)
rbox("tape_front", 0.24, 0.006, 0.28, (M["tape"],), o, loc=(0, -D_ / 2 - 0.002, H_ - 0.14), bevel=0.002, segs=2)
rbox("tape_back", 0.24, 0.006, 0.28, (M["tape"],), o, loc=(0, D_ / 2 + 0.002, H_ - 0.14), bevel=0.002, segs=2)
o.scale = (1.0, 1.0, 1.0)

# ================================================================ paper stack + crumpled ball
o = empty("obj_paper")
for k in range(6):
    m_ = M["ruled"] if k == 5 else (M["paper"] if k % 2 else M["paper2"])
    rbox(f"sheet_{k}", 1.25, 0.9, 0.022, (m_,), o, loc=(0.0, 0.0, 0.011 + k * 0.026),
         rot=(0, 0, math.radians((k * 37 % 11 - 5) * 1.4)), bevel=0.006, segs=2)
dirs = rng.normal(size=(9, 3))
dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
phs = rng.random(9) * 6.28


def crumple(p):
    d = p / np.linalg.norm(p)
    f = sum(abs(math.sin(float(d @ dirs[k]) * 5.0 + phs[k])) for k in range(9)) / 9
    return tuple(p * (0.82 + 0.38 * f))


sphere_obj("paper_ball", 3, 0.3, crumple, (M["paper"],), o, sharp_deg=28, loc=(0.25, 0.1, 0.42))

# ================================================================ trash bag
o = empty("obj_trash")
d2 = rng.normal(size=(14, 3))
d2 /= np.linalg.norm(d2, axis=1, keepdims=True)
p2 = rng.random(14) * 6.28


def bag(p):
    d = p / np.linalg.norm(p)
    lump = sum(math.sin(float(d @ d2[k]) * (2.0 + k * 0.45) + p2[k]) for k in range(14)) / 14
    wr = sum(abs(math.sin(float(d @ d2[k]) * (9 + k) + p2[k])) for k in range(6, 14)) / 8
    q = p * (1 + 0.22 * lump - 0.05 * wr)
    q[2] *= 0.82
    if q[2] < -0.3:
        q[2] = -0.3 + (q[2] + 0.3) * 0.18
    return tuple(q)


sphere_obj("bag_body", 5, 0.62, bag, (M["bag"],), o, sharp_deg=0, loc=(0, 0, 0.34))
neck = lathe("bag_neck", fillet([(0.17, 0.0), (0.07, 0.14, 0.05), (0.06, 0.2, 0.03), (0.11, 0.26, 0.02), (0, 0.3)], 6), 40,
             rfunc=lambda r, z, th: r * (1 + 0.12 * math.sin(7 * th + z * 9)), mats=(M["bag"],), parent=o, sharp_deg=0)
neck.location = (0.02, 0.0, 0.62)


def ear(p):
    return tuple(p * np.array([1.0, 0.45, 0.3]))


for k, (x, ang) in enumerate(((-0.12, 0.6), (0.14, -0.5))):
    e = sphere_obj(f"bag_ear_{k}", 3, 0.17, ear, (M["bag"],), o, sharp_deg=0, loc=(x, 0.0, 0.9))
    e.rotation_euler = (0.3, ang, 0.2 * k)

# ================================================================ export
ORDER = ["battery", "biological", "brown_glass", "cardboard", "green_glass", "metal", "paper", "plastic", "trash", "white_glass"]
bpy.context.view_layer.update()
info = {}
for k in ORDER:
    e = bpy.data.objects["obj_" + k]
    pts = []
    for c in e.children_recursive:
        if c.type == "MESH":
            pts += [c.matrix_world @ __import__("mathutils").Vector(b) for b in c.bound_box]
    zs = [p.z for p in pts]
    info[k] = (round(min(zs), 3), round(max(zs), 3))

os.makedirs(os.path.dirname(GLB), exist_ok=True)
os.makedirs(os.path.dirname(BLEND), exist_ok=True)
bpy.ops.export_scene.gltf(filepath=GLB, export_format="GLB", use_selection=False, export_apply=True,
                          export_image_format="JPEG", export_jpeg_quality=88, export_yup=True,
                          export_cameras=False, export_lights=False, export_extras=False,
                          export_draco_mesh_compression_enable=True, export_draco_mesh_compression_level=7,
                          export_draco_position_quantization=14, export_draco_normal_quantization=10,
                          export_draco_texcoord_quantization=12)
bpy.ops.wm.save_as_mainfile(filepath=BLEND, compress=True)
print("HEIGHTS", info)
print("GLB_BYTES", os.path.getsize(GLB))

# ================================================================ optional preview render
if PREVIEW:
    for i, k in enumerate(ORDER):
        e = bpy.data.objects["obj_" + k]
        e.location = ((i % 5 - 2) * 1.55, (i // 5) * 1.7, 0.2)
    bpy.data.objects["pedestal"].location = (0, 0.85, 0)
    bpy.data.objects["pedestal"].scale = (1.35, 1.0, 1.0)
    cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
    scene.collection.objects.link(cam)
    cam.location = (0, -7.8, 4.2)
    cam.rotation_euler = (math.radians(62), 0, 0)
    cam.data.lens = 38
    scene.camera = cam
    for nm, loc, en, size in (("Key", (4, -5, 7), 900, 4), ("Fill", (-6, -3, 3), 300, 5), ("Rim", (0, 6, 5), 600, 4)):
        ld = bpy.data.lights.new(nm, "AREA")
        ld.energy, ld.size = en, size
        lo = bpy.data.objects.new(nm, ld)
        lo.location = loc
        scene.collection.objects.link(lo)
        lo.rotation_euler = (math.atan2(math.hypot(loc[0], loc[1]), loc[2]), 0, math.atan2(loc[0], -loc[1]))
    w = bpy.data.worlds.new("W")
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = lin("#0e3b38")
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.8
    scene.world = w
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 48
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = 1400, 800
    scene.view_settings.view_transform = "AgX"
    scene.render.filepath = PREVIEW
    bpy.ops.render.render(write_still=True)
    print("PREVIEW", PREVIEW)
