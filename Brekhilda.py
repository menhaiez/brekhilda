# -*- coding: utf-8 -*-
"""
Брехильда (Brekka + Hulda) — многофункциональный аддон-модификатор Blender
для подготовки модели к 3D-печати и фрезеровке под молды.

Версии: 0.x.y — бета (патч — мелкие правки, минор — крупные); 1.x.y — релиз.

Фрезеровка под молды:
  1. Heightfield-пересборка с гарантированным уклоном стенок.
  2. Анализ проходимости фрезы с цветовой картой.
  3. Юбка для скульпта и контур площадки.

3D-печать:
  - ремеш под целевое число вершин и упрощение;
  - «Поднутрение» / «Сделать развёртываемой» (3D-Print Toolbox);
  - объёмные надписи и подложка;
  - гравировка и цветовая палитра объектов.

Install: Edit > Preferences > Add-ons > Install from Disk... > this file.
Panel: 3D Viewport > N > "Brekhilda" tab.
"""

bl_info = {
    "name": "Brekhilda 0.9.50",
    "author": "Menhaiez",
    "version": (0, 9, 50),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar > Brekhilda",
    "description": "Multifunctional Blender add-on/modifier for 3D printing and mold milling",
    "category": "Mesh",
}

import base64
import io
import math
import os
import re
import tempfile
import time
import types
import zlib

import bmesh
import bpy
import bpy.utils.previews
import json
import numpy as np
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    StringProperty,
)
from bpy.types import AddonPreferences, Menu, Operator, Panel, PropertyGroup
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

# Область пересборки: длина диагонали, к которой приводятся радиусы (сетка ~0.1 мм).
REFERENCE_DIAG = 90.0


# ===========================================================================
#  1. Heightfield-пересборка
# ===========================================================================

def _find_back_plane(bm, total_area, scale):
    """Найти плоскую спину модели независимо от ориентации.

    Возвращает (rotation, normal, area) или None.
    *rotation* переводит нормаль спины в -Z: спина оказывается снизу.
    """
    bins = {}
    for f in bm.faces:
        n = f.normal
        if n.length_squared < 0.25:
            continue
        key = (round(n.x * 8.0), round(n.y * 8.0), round(n.z * 8.0))
        bins[key] = bins.get(key, 0.0) + f.calc_area()
    if not bins:
        return None

    need = 0.02 * total_area
    tol = max(1e-4, 0.15 * scale)

    for key, barea in sorted(bins.items(), key=lambda kv: -kv[1])[:4]:
        if barea < need:
            continue
        kn = Vector((key[0] / 8.0, key[1] / 8.0, key[2] / 8.0))
        if kn.length_squared < 1e-8:
            continue
        kn.normalize()

        acc = Vector((0.0, 0.0, 0.0))
        aacc = 0.0
        for f in bm.faces:
            if f.normal.dot(kn) > 0.985:
                a = f.calc_area()
                acc += f.normal * a
                aacc += a
        if aacc < need:
            continue
        n = acc.normalized()

        # спина — крайняя сторона: почти все вершины лежат по одну сторону
        for sign in (1.0, -1.0):
            nn = n * sign
            dmax = max(v.co.dot(nn) for v in bm.verts)
            area = 0.0
            for f in bm.faces:
                if f.normal.dot(nn) > 0.99 and \
                        all(abs(v.co.dot(nn) - dmax) <= tol for v in f.verts):
                    area += f.calc_area()
            if area >= need:
                q = nn.to_track_quat('-Z', 'Y')
                return q.inverted().to_matrix(), nn, area
    return None


def _sample_heightfield(bm, res, zmin, zmax, x0g, x1g, y0g, y1g):
    """Лучи сверху вниз: высота поверхности на регулярной сетке."""
    nx = int((x1g - x0g) / res) + 5
    ny = int((y1g - y0g) / res) + 5
    if nx * ny > 25_000_000:
        raise RuntimeError(
            "Слишком мелкий шаг сетки: %d x %d ячеек. Увеличьте шаг." % (nx, ny)
        )
    x0 = x0g - 2.0 * res
    y0 = y0g - 2.0 * res
    xs = x0 + np.arange(nx) * res
    ys = y0 + np.arange(ny) * res

    bvh = BVHTree.FromBMesh(bm)
    field = np.zeros((nx, ny), np.float32)
    down = Vector((0.0, 0.0, -1.0))
    for i in range(nx):
        for j in range(ny):
            hit = bvh.ray_cast(Vector((xs[i], ys[j], zmax + 5.0)), down)
            if hit[0] is not None:
                h = hit[0].z - zmin
                if h > 1e-5:
                    field[i, j] = h
    return field, xs, ys, nx, ny


def _limit_slope(field, res, draft_deg, max_iter=30):
    """Ограничить наклон: u = min_q [f(q) + |p-q| / tan(draft)]."""
    c = 1.0 / math.tan(math.radians(draft_deg))
    u = field.copy()
    w1 = c * res
    w2 = w1 * math.sqrt(2.0)
    steps = [(-1, 0, w1), (1, 0, w1), (0, -1, w1), (0, 1, w1),
             (-1, -1, w2), (-1, 1, w2), (1, -1, w2), (1, 1, w2)]
    nx, ny = field.shape
    for _ in range(max_iter):
        padded = np.pad(u, 1, constant_values=0)
        cand = u.copy()
        for di, dj, w in steps:
            cand = np.minimum(
                cand, padded[1 + di:1 + di + nx, 1 + dj:1 + dj + ny] + w
            )
        done = np.abs(cand - u).max() < 1e-4
        u = cand
        if done:
            break
    return u


def _build_field_mesh(field, u, xs, ys, nx, ny, zmin):
    """Сетка по высотной карте: лицевая поверхность + плоская спина."""
    inside = field > 0
    padded = np.pad(inside, 1, constant_values=False)
    active = np.zeros_like(inside)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            active |= padded[1 + di:1 + di + nx, 1 + dj:1 + dj + ny]

    cells = inside[:-1, :-1] | inside[1:, :-1] | inside[:-1, 1:] | inside[1:, 1:]
    ci, cj = np.nonzero(cells)
    if len(ci) == 0:
        raise RuntimeError("Не удалось построить высотную карту (пустая проекция)")

    front_index = -np.ones((nx, ny), np.int64)
    ii, jj = np.nonzero(active)
    n_front = len(ii)
    front_index[ii, jj] = np.arange(n_front)

    back_index = -np.ones((nx, ny), np.int64)
    bi, bj = np.nonzero(inside)
    n_back = len(bi)
    back_index[bi, bj] = np.arange(n_back)

    verts = np.empty((n_front + n_back, 3))
    verts[:n_front, 0] = xs[ii]
    verts[:n_front, 1] = ys[jj]
    verts[:n_front, 2] = zmin + u[ii, jj]
    verts[n_front:, 0] = xs[bi]
    verts[n_front:, 1] = ys[bj]
    verts[n_front:, 2] = zmin

    faces = []
    for a, b in zip(ci, cj):
        corners = ((a, b), (a + 1, b), (a + 1, b + 1), (a, b + 1))
        flags = [1 if inside[i, j] else 0 for (i, j) in corners]
        fv = [front_index[i, j] for (i, j) in corners]
        bv = [n_front + back_index[i, j] if inside[i, j] else front_index[i, j]
              for (i, j) in corners]

        # Если внутри только один угол, режем диагональю через него: иначе
        # автотриангуляция создаёт плоский треугольник, дублирующий спину.
        if sum(flags) == 1:
            k = flags.index(1)
            order = [(k + n) % 4 for n in range(4)]
        else:
            order = [0, 1, 2, 3]
        o0, o1, o2, o3 = order
        faces.append((fv[o0], fv[o1], fv[o2]))
        faces.append((fv[o0], fv[o2], fv[o3]))
        faces.append((bv[o0], bv[o2], bv[o1]))
        faces.append((bv[o0], bv[o3], bv[o2]))

    return verts, faces, active


def _smooth_border(mesh, active, inside, xs, ys, zmin,
                   iterations, radius, strength):
    """Сгладить полосу у кромки, чтобы скрыть ступеньки сетки.

    Рим (z == zmin) закреплён: спина остаётся плоской.
    """
    if iterations <= 0 or radius <= 0:
        return
    border = np.nonzero(active & ~inside)
    if not len(border[0]):
        return
    bxy = np.column_stack((xs[border[0]], ys[border[1]]))
    kd = KDTree(len(bxy))
    for k in range(len(bxy)):
        kd.insert(Vector((bxy[k, 0], bxy[k, 1], 0.0)), k)
    kd.balance()

    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.verts.ensure_lookup_table()
    selected = []
    for v in bm.verts:
        if v.co.z <= zmin + 1e-4:
            continue
        _, _, dist = kd.find(Vector((v.co.x, v.co.y, 0.0)))
        if dist <= radius:
            selected.append(v)

    for _ in range(int(iterations)):
        moved = {}
        for v in selected:
            if not v.link_edges:
                continue
            avg = Vector((0.0, 0.0, 0.0))
            for e in v.link_edges:
                avg += e.other_vert(v).co
            moved[v] = v.co.lerp(avg / len(v.link_edges), strength)
        for v, co in moved.items():
            v.co = co

    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


# ===========================================================================
#  Юбка: создание и восстановление после ремеша
# ===========================================================================

SKIRT_GROUP = "draft_skirt"     # группа вершин с тем же именем
SKIRT_EXT = "hf_base_extend"    # сколько опущено дно


def _grow_skirt(obj, depth):
    """Наростить юбку: опустить спинку модели на *depth* вниз.

    Отдельный шаг после пересборки (и после ремеша). Спинка = плоские
    нижние грани на минимальной отметке. Возвращает (сколько опущено, z_спины).
    """
    me = obj.data
    if not depth or depth <= 0 or len(me.vertices) == 0:
        return None
    if not len(me.polygons):
        return None

    mode = obj.mode
    if mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    try:
        coords = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", coords)
        zs = coords.reshape(-1, 3)[:, 2]
        zmin = float(zs.min())
        zmax = float(zs.max())
        # «разбежка»: допуск на неровное дно (1% высоты, не меньше 0.02 мм)
        tol = max(0.05, 0.02 * (zmax - zmin))

        bm = bmesh.new()
        bm.from_mesh(me)
        bm.faces.ensure_lookup_table()

        def _low(f):
            return all(v.co.z <= zmin + tol for v in f.verts)

        caps = [f for f in bm.faces if f.normal.z < -0.5 and _low(f)]
        if not caps:
            # дно могли «поправить»/вывернуть — берём низ по любой нормали
            caps = [f for f in bm.faces if _low(f) and f.normal.z < 0.5]
        if not caps:
            caps = [f for f in bm.faces if _low(f)]
        if not caps:
            bm.free()
            return None
        result = bmesh.ops.extrude_face_region(bm, geom=caps)
        new_verts = [g for g in result.get("geom", [])
                     if isinstance(g, bmesh.types.BMVert)]
        bmesh.ops.translate(bm, vec=Vector((0.0, 0.0, -float(depth))),
                            verts=new_verts)
        bmesh.ops.delete(bm, geom=caps, context='FACES')
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.to_mesh(me)
        bm.free()
        me.update()
    finally:
        if mode != 'OBJECT':
            bpy.ops.object.mode_set(mode=mode)

    # вершины новой спинки: всё, что на глубине ниже прежнего дна
    coords = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", coords)
    z = coords.reshape(-1, 3)[:, 2]
    idx = np.nonzero(z < zmin - 1e-4)[0]

    old_group = obj.vertex_groups.get(SKIRT_GROUP)
    if old_group is not None:
        obj.vertex_groups.remove(old_group)
    group = obj.vertex_groups.new(name=SKIRT_GROUP)
    if len(idx):
        group.add([int(i) for i in idx], 1.0, 'REPLACE')

    obj[SKIRT_EXT] = float(depth)
    return len(idx), zmin


def _skirt_band_verts(obj, depth):
    """Вершины в полосе юбки: от низа модели до низа + depth."""
    me = obj.data
    n = len(me.vertices)
    if n == 0:
        return np.zeros(0, np.int64), 0.0
    coords = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", coords)
    z = coords.reshape(-1, 3)[:, 2]
    zmin = float(z.min())
    return np.nonzero(z < zmin + float(depth))[0], zmin


def _mesh_stats(mesh, axis=None):
    """Максимальный наклон, площадь крутых граней, неманифолдные рёбра.

    *axis* — нормаль лицевой стороны в мировых координатах (None => Z).
    """
    if axis is None:
        axis = Vector((0.0, 0.0, 1.0))
    axis = axis.normalized()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.faces.ensure_lookup_table()
    betas = []
    areas = []
    for f in bm.faces:
        areas.append(f.calc_area())
        cos = abs(f.normal.dot(axis))
        betas.append(math.degrees(math.acos(min(1.0, cos))))
    nonmanifold = sum(1 for e in bm.edges if len(e.link_faces) != 2)
    bm.free()
    areas = np.asarray(areas)
    betas = np.asarray(betas)
    return {
        'triangles': len(areas),
        'total_area': float(areas.sum()),
        'max_beta': float(betas.max()) if len(betas) else 0.0,
        'steep_area': float(areas[betas > 89.5].sum()),
        'nonmanifold': nonmanifold,
    }


def heightfield_draft(obj, wall_angle_deg=91.5, resolution=0.10,
                      keep_original=True, margin_deg=0.7, smooth_iters=20,
                      smooth_radius=0.8, smooth_strength=0.5):
    """Пересобрать рельеф как heightfield с ограниченным наклоном.

    Возвращает (object, stats). Ориентация объекта значения не имеет:
    плоскость спины находится автоматически, после обработки модель
    возвращается в исходную ориентацию.
    """
    if obj.type != 'MESH':
        raise RuntimeError("Объект не является мешем")
    me = obj.data
    if len(me.vertices) == 0 or len(me.polygons) == 0:
        raise RuntimeError("Меш пустой")

    draft_deg = max(0.1, wall_angle_deg - 90.0 + margin_deg)
    res = max(0.01, float(resolution))

    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    coords = [v.co for v in bm.verts]
    lo = Vector((min(c.x for c in coords), min(c.y for c in coords),
                 min(c.z for c in coords)))
    hi = Vector((max(c.x for c in coords), max(c.y for c in coords),
                 max(c.z for c in coords)))
    diag = (hi - lo).length
    total_area = sum(f.calc_area() for f in bm.faces)
    scale = diag / REFERENCE_DIAG

    found = _find_back_plane(bm, total_area, scale)
    if found is None:
        bm.free()
        raise RuntimeError(
            "Не найден большой плоский участок (спинка). Нужна модель с "
            "более-менее плоской спиной (допускается волна до ~0.15)."
        )
    rotation = found[0]
    for v in bm.verts:
        v.co = rotation @ v.co
    bm.normal_update()

    coords = [v.co for v in bm.verts]
    zmin = min(c.z for c in coords)
    zmax = max(c.z for c in coords)
    x0g = min(c.x for c in coords)
    x1g = max(c.x for c in coords)
    y0g = min(c.y for c in coords)
    y1g = max(c.y for c in coords)

    field, xs, ys, nx, ny = _sample_heightfield(bm, res, zmin, zmax, x0g, x1g, y0g, y1g)
    bm.free()

    u = _limit_slope(field, res, draft_deg)
    verts, faces, active = _build_field_mesh(field, u, xs, ys, nx, ny, zmin)

    mesh = bpy.data.meshes.new("heightfield")
    _ok = False
    try:
        mesh.from_pydata(verts.tolist(), [], faces)
        mesh.validate()
        mesh.update()

        if smooth_iters > 0 and smooth_radius > 0:
            _smooth_border(mesh, active, field > 0, xs, ys, zmin,
                           smooth_iters, smooth_radius * res / 0.12,
                           smooth_strength)

        # ось переда в исходной ориентации (нормаль спины, развёрнутая на перед)
        front_axis = rotation.transposed() @ Vector((0.0, 0.0, 1.0))
        stats = _mesh_stats(mesh, front_axis)

        # обратно в исходную ориентацию
        back = rotation.transposed()
        for v in mesh.vertices:
            v.co = back @ v.co
        mesh.update()

        stats.update({'resolution': res, 'draft_deg': draft_deg})

        if keep_original:
            new_obj = bpy.data.objects.new(obj.name + "_HF", mesh)
            new_obj.matrix_world = obj.matrix_world.copy()
            collection = obj.users_collection[0] if obj.users_collection else \
                bpy.context.scene.collection
            collection.objects.link(new_obj)
            _ok = True
            return new_obj, stats

        old = obj.data
        obj.data = mesh
        if old.users == 0:
            bpy.data.meshes.remove(old)
        _ok = True
        return obj, stats
    finally:
        if not _ok and mesh.users == 0:
            try:
                bpy.data.meshes.remove(mesh)
            except Exception:
                pass


# ===========================================================================
#  2. Анализ для скульпта
# ===========================================================================

COL_OK = (0.55, 0.60, 0.55, 1.0)
COL_RED = (0.90, 0.02, 0.02, 1.0)
COL_ORANGE = (1.00, 0.55, 0.00, 1.0)      # V: не проходит по углу
COL_DARK_ORANGE = (0.80, 0.28, 0.00, 1.0)  # сверху перекрыто
COL_MAGENTA = (0.85, 0.00, 0.75, 1.0)      # фреза не пролезает
COL_SKIRT = (0.22, 0.30, 0.42, 1.0)
ANALYSIS_ATTR = "draft_analysis"

# для сравнения цветов из массива (float32) без ошибок округления
_PALETTE = np.array([COL_OK, COL_DARK_ORANGE, COL_ORANGE, COL_RED,
                     COL_MAGENTA, COL_SKIRT], np.float32)

# 8 горизонтальных направлений для проверки ширины щели
_DIRS8 = ((1.0, 0.0), (0.7071, 0.7071), (0.0, 1.0), (-0.7071, 0.7071),
          (-1.0, 0.0), (-0.7071, -0.7071), (0.0, -1.0), (0.7071, -0.7071))
_DIRS4 = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))

# (значение, иконка, название) — кнопки выбора фрезы
CUTTERS = (
    ('BALL', 'SPHERE', 'draft.cutter_ball'),
    ('FLAT', 'MESH_CYLINDER', 'draft.cutter_flat'),
    ('TAPER', 'CONE', 'draft.cutter_taper'),
)

_analysis_state = {}
_analysis_visible = False
_zoom_cursor = 0
def _scene_settings():
    scene = getattr(bpy.context, "scene", None)
    if scene is None or not hasattr(scene, "draft_fix"):
        return None
    return scene.draft_fix


def _view_is_vertex():
    """Виден ли сейчас Attribute-цвет в 3D-окне."""
    screen = getattr(bpy.context, "screen", None)
    if not screen:
        return True
    for area in screen.areas:
        if area.type != 'VIEW_3D':
            continue
        for space in area.spaces:
            if space.type == 'VIEW_3D' and space.shading.color_type != 'VERTEX':
                return False
    return True


def _stop_analysis_tick():
    if bpy.app.timers.is_registered(_analysis_tick):
        bpy.app.timers.unregister(_analysis_tick)


def _set_view_color(mode):
    screen = getattr(bpy.context, "screen", None)
    if not screen:
        return
    for area in screen.areas:
        if area.type != 'VIEW_3D':
            continue
        for space in area.spaces:
            if space.type == 'VIEW_3D':
                try:
                    space.shading.color_type = mode
                except Exception:
                    pass


def _clear_other_analysis(active_obj):
    """Убрать раскраску у всех мешей, кроме активного."""
    for obj in bpy.data.objects:
        if obj.type != 'MESH' or obj is active_obj or obj.data is active_obj.data:
            continue
        attr = obj.data.color_attributes.get(ANALYSIS_ATTR)
        if attr is not None:
            try:
                obj.data.color_attributes.remove(attr)
            except Exception:
                pass


def _slot_width(center, bvh, radius, dirs=_DIRS8):
    """Ширина щели: расстояния до стенок в противоположных направлениях."""
    reach = 2.0 * radius
    o = center + Vector((0.0, 0.0, max(1e-3, radius * 0.35)))
    dist = []
    for dx, dy in dirs:
        hit = bvh.ray_cast(o, Vector((dx, dy, 0.0)), reach)
        dist.append(hit[3] if hit[0] is not None else 1.0e9)
    half = len(dirs) // 2
    return min(dist[i] + dist[i + half] for i in range(half))


def _obb_world(ob):
    bb = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
    xs = [p.x for p in bb]
    ys = [p.y for p in bb]
    zs = [p.z for p in bb]
    return min(xs), max(xs), min(ys), max(ys), min(zs), max(zs)


def _backing_mask(ob, dg, res, offset):
    """Силуэт меша лучами сверху; True — над клеткой есть геометрия."""
    x0, x1, y0, y1, z0, z1 = _obb_world(ob)
    margin = offset + 4.0 * res
    gx0 = x0 - margin
    gy0 = y0 - margin
    w = int(math.ceil((x1 - x0 + 2 * margin) / res)) + 1
    h = int(math.ceil((y1 - y0 + 2 * margin) / res)) + 1
    bvh = BVHTree.FromObject(ob, dg)
    inv = ob.matrix_world.inverted()
    down = Vector((0.0, 0.0, -1.0))
    d_local = (inv.to_3x3() @ down).normalized()
    top = z1 + 10.0
    mask = np.zeros((h, w), bool)
    for iy in range(h):
        y = gy0 + (iy + 0.5) * res
        for ix in range(w):
            x = gx0 + (ix + 0.5) * res
            o = inv @ Vector((x, y, top))
            if bvh.ray_cast(o, d_local, 2000.0)[0] is not None:
                mask[iy, ix] = True
    return mask, gx0, gy0, z0


def _dt1d(f):
    n = len(f)
    d = np.empty(n, np.float64)
    v = np.zeros(n, np.int32)
    z = np.empty(n + 1, np.float64)
    k = 0
    v[0] = 0
    z[0] = -1e20
    z[1] = 1e20
    for q in range(1, n):
        fq = f[q]
        while True:
            p = v[k]
            s = ((fq + q * q) - (f[p] + p * p)) / (2.0 * q - 2.0 * p)
            if s <= z[k] and k > 0:
                k -= 1
                continue
            break
        k += 1
        v[k] = q
        z[k] = s
        z[k + 1] = 1e20
    k = 0
    for q in range(n):
        while z[k + 1] < q:
            k += 1
        d[q] = (q - v[k]) ** 2 + f[v[k]]
    return d


def _dt2d(mask):
    f = np.where(mask, 0.0, 1e9)
    h, w = f.shape
    for i in range(h):
        f[i] = _dt1d(f[i])
    for j in range(w):
        f[:, j] = _dt1d(f[:, j])
    return f


def _backing_loops(inside):
    """Обход границы маски по клеткам (crack following)."""
    h, w = inside.shape
    edges = set()
    for i in range(h):
        for j in range(w):
            if not inside[i, j]:
                continue
            if i == 0 or not inside[i - 1, j]:
                edges.add(((i, j), (i, j + 1)))
            if i == h - 1 or not inside[i + 1, j]:
                edges.add(((i + 1, j), (i + 1, j + 1)))
            if j == 0 or not inside[i, j - 1]:
                edges.add(((i, j), (i + 1, j)))
            if j == w - 1 or not inside[i, j + 1]:
                edges.add(((i, j + 1), (i + 1, j + 1)))
    adj = {}
    for a, b in edges:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    dirs = ((0, 1), (1, 0), (0, -1), (-1, 0))
    used = set()
    loops = []
    for a, b in edges:
        if (a, b) in used:
            continue
        loop = [a, b]
        used.add((a, b))
        used.add((b, a))
        prev, cur = a, b
        while True:
            dy = cur[0] - prev[0]
            dx = cur[1] - prev[1]
            if dy == 0 and dx == 1:
                d = 0
            elif dy == 1 and dx == 0:
                d = 1
            elif dy == 0 and dx == -1:
                d = 2
            else:
                d = 3
            nxt = None
            for od in ((d + 1) % 4, d, (d + 3) % 4, (d + 2) % 4):
                c = (cur[0] + dirs[od][0], cur[1] + dirs[od][1])
                if c in adj.get(cur, ()) and (cur, c) not in used:
                    nxt = c
                    break
            if nxt is None:
                break
            used.add((cur, nxt))
            used.add((nxt, cur))
            loop.append(nxt)
            prev, cur = cur, nxt
            if cur == a:
                break
        if len(loop) > 4:
            if loop[-1] == loop[0]:
                loop = loop[:-1]
            loops.append(loop)
    return loops


def _resample_loop(pts, n):
    pts = np.asarray(pts, dtype=np.float64)
    pts = np.vstack([pts, pts[0]])
    d = np.sqrt(((pts[1:] - pts[:-1]) ** 2).sum(axis=1))
    cum = np.concatenate([[0.0], np.cumsum(d)])
    total = cum[-1]
    if total <= 0.0:
        return pts[:-1]
    t = np.linspace(0.0, total, n, endpoint=False)
    out = np.empty((n, 2), np.float64)
    for k, ti in enumerate(t):
        i = np.searchsorted(cum, ti, side="right") - 1
        i = min(max(i, 0), len(d) - 1)
        seg = d[i] if d[i] > 1e-9 else 1.0
        f = (ti - cum[i]) / seg
        out[k] = pts[i] + (pts[i + 1] - pts[i]) * f
    # убрать случайные дубликаты (в т.ч. замыкающую точку)
    if len(out) > 1:
        d = np.linalg.norm(np.diff(out, axis=0, append=out[:1]), axis=1)
        out = out[d > 1e-6]
    return out


def _smooth_loop(pts, passes=2):
    out = pts.copy()
    for _ in range(passes):
        out = (np.roll(out, 1, axis=0) + out * 2.0 +
               np.roll(out, -1, axis=0)) / 4.0
    return out


def _short_color(center, normal, bvh, radius, kind, v_angle, min_nz, zmin,
                 skirt_z, min_radius, dirs=_DIRS8, check_draft=True,
                 check_tool=True, taper_angle=4.88):
    """Цвет грани: красный (уклон), оранжевый (фреза по углу), маджента
    (не пролезет), юбка. Остальное — норма."""
    nz = normal.z
    if center.z < skirt_z - 1e-4:
        return COL_SKIRT
    if nz < -0.5 and center.z < zmin + 1e-3:
        return COL_OK
    if check_draft and nz < min_nz:
        return COL_RED
    if radius <= 0.0 or not check_tool:
        return COL_OK
    if kind == 'V':
        half = math.radians(max(1.0, v_angle) * 0.5)
        nh = math.hypot(normal.x, normal.y)
        phi = math.atan2(abs(nz), nh) if nh > 1e-6 else math.pi * 0.5
        if phi < half - 1e-4:
            return COL_ORANGE
    elif kind == 'TAPER':
        # конус не пройдёт стенку круче своего уклона
        if nz < math.sin(math.radians(max(0.1, taper_angle))) - 1e-4:
            return COL_ORANGE
    if nz > 0.85 and min_radius > 0.0:
        if _slot_width(center, bvh, min_radius, dirs) < 2.0 * min_radius - 1e-9:
            return COL_MAGENTA
    return COL_OK


def _read_geometry(me):
    n = len(me.polygons)
    centers = np.empty(n * 3, np.float32)
    me.polygons.foreach_get("center", centers)
    normals = np.empty(n * 3, np.float32)
    me.polygons.foreach_get("normal", normals)
    loop_totals = np.empty(n, np.int32)
    me.polygons.foreach_get("loop_total", loop_totals)
    loop_verts = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", loop_verts)
    verts = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", verts)
    return {
        'centers': centers.reshape(n, 3),
        'normals': normals.reshape(n, 3),
        'loop_totals': loop_totals,
        'loop_verts': loop_verts,
        'verts': verts.reshape(-1, 3),
    }


def _analysis_full(obj, radius, min_nz, context, kind='BALL', v_angle=60.0,
                   min_radius=0.25, check_draft=True, check_tool=True,
                   taper_angle=4.88):
    """Полный расчёт: (красные, оранжевые, тёмно-оранжевые, всего, маджента)."""
    me = obj.data
    n = len(me.polygons)
    if n > ANALYSIS_MAX_FACES:
        raise RuntimeError(
            "Слишком тяжёлая модель: %d граней (лимит %d). Упростите до ~1 млн."
            % (n, ANALYSIS_MAX_FACES))
    geo = _read_geometry(me)
    zmin = float(geo['verts'][:, 2].min())
    ext = float(obj.get(SKIRT_EXT, 0.0) or 0.0)
    skirt_z = (zmin + ext) if ext > 0.0 else zmin

    bvh = BVHTree.FromObject(obj, context.evaluated_depsgraph_get())
    colors = np.empty((n, 4), np.float32)
    colors[:] = COL_OK
    red = 0
    angle = 0
    phys = 0
    tight = 0
    wm = getattr(bpy.context, "window_manager", None)
    try:
        if wm is not None:
            wm.progress_begin(0, n)
    except Exception:
        wm = None
    try:
        for i in range(n):
            color = _short_color(Vector(geo['centers'][i]),
                                 Vector(geo['normals'][i]), bvh, radius, kind,
                                 v_angle, min_nz, zmin, skirt_z, min_radius,
                                 _DIRS8, check_draft, check_tool, taper_angle)
            colors[i] = color
            if color is COL_RED:
                red += 1
            elif color is COL_ORANGE:
                angle += 1
            elif color is COL_DARK_ORANGE:
                phys += 1
            elif color is COL_MAGENTA:
                tight += 1
            if wm is not None and i % 50000 == 0:
                try:
                    wm.progress_update(i)
                except Exception:
                    wm = None
    finally:
        if wm is not None:
            try:
                wm.progress_end()
            except Exception:
                pass

    attr = me.color_attributes.get(ANALYSIS_ATTR)
    if attr is None or attr.domain != 'CORNER':
        if attr is not None:
            try:
                me.color_attributes.remove(attr)
            except Exception:
                pass
        # CORNER: у каждой грани свой плоский цвет — границы меток резкие
        attr = me.color_attributes.new(name=ANALYSIS_ATTR, type='BYTE_COLOR',
                                       domain='CORNER')
    loop_colors = np.repeat(colors, geo['loop_totals'], axis=0)
    attr.data.foreach_set("color", loop_colors.ravel())
    try:
        me.color_attributes.active_color = attr
    except Exception:
        pass
    me.update()
    _set_view_color('VERTEX')

    global _analysis_visible, _zoom_cursor
    _analysis_visible = True
    _zoom_cursor = 0

    # все грани каждой вершины (CSR): нужно, чтобы перекрашивать все
    # соседние грани, а не только одну
    counts = np.bincount(geo['loop_verts'], minlength=len(geo['verts']))
    vert_offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
    face_of_loop = np.repeat(np.arange(n, dtype=np.int64), geo['loop_totals'])
    vert_faces = face_of_loop[np.argsort(geo['loop_verts'], kind='stable')]

    _analysis_state.clear()
    _analysis_state.update({
        'obj': obj.name,
        'verts': geo['verts'],
        'v_offsets': vert_offsets,
        'v_faces': vert_faces,
        'face_colors': colors,
        'attr': attr,
        'radius': radius,
        'kind': kind,
        'min_nz': min_nz,
        'min_radius': min_radius,
        'check_draft': bool(check_draft),
        'check_tool': bool(check_tool),
        'taper_angle': float(taper_angle),
        'taper_nz': math.sin(math.radians(max(0.1, taper_angle))),
        'zmin': zmin,
        'skirt_z': skirt_z,
        # кэш буфера и отметки изменений для дешёвого тика
        'scratch': np.empty(len(geo['verts']) * 3, np.float32),
        'diff': np.empty(len(geo['verts']) * 3, bool),
        'changed': np.zeros(len(geo['verts']), bool),
        'n_verts': len(geo['verts']),
        'loop_total': geo['loop_totals'],
        'loop_verts': geo['loop_verts'],
    })
    return red, angle, phys, n, tight


def _mesh_face_normals(me):
    n = len(me.polygons)
    nor = np.empty(n * 3, np.float32)
    me.polygons.foreach_get("normal", nor)
    return nor.reshape(-1, 3)


def _mesh_face_areas(me):
    n = len(me.polygons)
    area = np.empty(n, np.float32)
    me.polygons.foreach_get("area", area)
    return area


def _laplacian_smooth(me, indices, factor, clamp=0.3):
    """Сглаживание Лапласа с ограничением шага.

    Шаг вершины не больше `clamp` от её самого короткого ребра — иначе на
    плотной сетке тонкие грани вытягиваются в иглы и выворачиваются
    (в Solid они чёрные). Возвращает число сдвинутых вершин.
    """
    nv = len(me.vertices)
    if not nv or not len(indices):
        return 0
    co = np.empty(nv * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)

    ne = len(me.edges)
    if not ne:
        return 0
    ev = np.empty(ne * 2, np.int32)
    me.edges.foreach_get("vertices", ev)
    ev = ev.reshape(-1, 2)

    deg = np.zeros(nv, np.float32)
    acc = np.zeros((nv, 3), np.float64)
    np.add.at(deg, ev[:, 0], 1.0)
    np.add.at(deg, ev[:, 1], 1.0)
    np.add.at(acc, ev[:, 0], co[ev[:, 1]])
    np.add.at(acc, ev[:, 1], co[ev[:, 0]])

    idx = np.asarray(indices, np.int64)
    idx = idx[(idx >= 0) & (idx < nv)]
    if not len(idx):
        return 0
    d = deg[idx]
    avg = np.zeros((len(idx), 3), np.float64)
    nz = d > 0
    avg[nz] = acc[idx[nz]] / d[nz][:, None]
    avg[~nz] = co[idx[~nz]]

    delta = (avg - co[idx]) * factor
    # ограничение шага по короткому ребру
    elen = np.linalg.norm(co[ev[:, 0]] - co[ev[:, 1]], axis=1)
    short = np.full(nv, np.inf, np.float32)
    np.minimum.at(short, ev[:, 0], elen)
    np.minimum.at(short, ev[:, 1], elen)
    lim = short[idx] * clamp
    dl = np.linalg.norm(delta, axis=1)
    scale = np.minimum(1.0, lim / np.maximum(dl, 1e-9))
    co[idx] += (delta * scale[:, None]).astype(np.float32)
    me.vertices.foreach_set("co", co.ravel())
    me.update()
    return int(len(idx))


AUTO_MAX_FACES = 2_500_000      # выше — живой пересчёт не включаем
PHYS_LIVE_MAX = 40000           # сколько помеченных граней пересчитывать на мазке
MARK_RECHECK_MAX = 1500         # ... но не больше этого за один тик (лучи дорогие)
ANALYSIS_MAX_FACES = 3_000_000  # выше — полный анализ слишком долгий


def _near_marked(me, marked_idx, moved_coords, pad):
    """Индексы помеченных граней в кубе вокруг изменённых вершин."""
    lo = moved_coords.min(axis=0) - pad
    hi = moved_coords.max(axis=0) + pad
    idx = np.asarray(marked_idx, dtype=np.int64)
    if not len(idx) or not len(me.polygons):
        return []
    try:
        centers = np.empty(len(me.polygons) * 3, np.float32)
        me.polygons.foreach_get("center", centers)
        centers = centers.reshape(-1, 3)[idx]
    except Exception:
        centers = np.array([me.polygons[int(i)].center[:] for i in idx],
                           np.float32)
    mask = ((centers[:, 0] >= lo[0]) & (centers[:, 0] <= hi[0]) &
            (centers[:, 1] >= lo[1]) & (centers[:, 1] <= hi[1]) &
            (centers[:, 2] >= lo[2]) & (centers[:, 2] <= hi[2]))
    return idx[mask].tolist()


SHORT_LIVE_MAX = 5000           # мелкий мазок — считаем всё, крупный — только цвет по нормали


def _tick_bvh(obj, max_age=0.5):
    """BVH по текущей геометрии, но не чаще раза в max_age секунд."""
    st = _analysis_state
    now = time.time()
    bvh = st.get('bvh')
    if bvh is not None and now - st.get('bvh_t', 0.0) < max_age:
        return bvh
    try:
        bvh = BVHTree.FromObject(obj, bpy.context.evaluated_depsgraph_get())
    except Exception:
        return None
    st['bvh'] = bvh
    st['bvh_t'] = now
    return bvh


def _analysis_tick():
    """Таймер: перекрасить только грани, задетые кистью.

    Красный/оранжевый — векторно по нормалям; маджента — лучами по BVH
    (BVH кэшируется на полсекунды, чтобы не строить его каждый тик).
    Возвращает паузу; None останавливает таймер.
    """
    t0 = time.perf_counter()
    st = _analysis_state
    settings = _scene_settings()
    if not st or settings is None:
        return None
    if not settings.analysis_auto or not _analysis_visible:
        return None
    wait = max(0.2, settings.analysis_update_ms / 1000.0)
    obj = bpy.data.objects.get(st['obj'])
    if not obj or obj.type != 'MESH':
        _analysis_state.clear()
        return None
    if obj.mode != 'SCULPT':
        return wait
    me = obj.data
    n_polys = len(me.polygons)
    if len(me.vertices) != st['n_verts'] or n_polys != len(st['face_colors']):
        _analysis_state.clear()
        return None
    if n_polys > AUTO_MAX_FACES:
        _analysis_state.clear()
        return None
    if n_polys > 1_500_000:
        wait = max(wait, 0.6)
    if not _view_is_vertex():
        return wait

    verts = st['scratch']
    me.vertices.foreach_get("co", verts)
    np.not_equal(verts, st['verts'].ravel(), out=st['diff'])
    changed = st['changed']
    np.any(st['diff'].reshape(-1, 3), axis=1, out=changed)
    moved = np.nonzero(changed)[0]
    if not len(moved):
        return wait

    offs = st['v_offsets']
    vfaces = st['v_faces']
    counts = offs[moved + 1] - offs[moved]
    total = int(counts.sum())
    if not total:
        st['verts'][:] = verts.reshape(-1, 3)
        return wait
    starts = np.repeat(offs[moved], counts)
    base = np.repeat(np.cumsum(counts) - counts, counts)
    faces = vfaces[starts + (np.arange(total) - base)].astype(np.int64)
    faces = np.unique(faces)
    faces = faces[(faces >= 0) & (faces < n_polys)]

    if len(faces) * 4 < n_polys:
        centers = np.empty((len(faces), 3), np.float32)
        normals = np.empty((len(faces), 3), np.float32)
        polys = me.polygons
        for k, f in enumerate(faces.tolist()):
            poly = polys[f]
            centers[k] = poly.center
            normals[k] = poly.normal
    else:
        fcenters = np.empty(n_polys * 3, np.float32)
        fnormals = np.empty(n_polys * 3, np.float32)
        me.polygons.foreach_get("center", fcenters)
        me.polygons.foreach_get("normal", fnormals)
        centers = fcenters.reshape(-1, 3)[faces]
        normals = fnormals.reshape(-1, 3)[faces]

    face_colors = st['face_colors']
    was_magenta = np.all(face_colors[faces] == _PALETTE[4], axis=1)
    changed_color = False

    # старые маджента-метки рядом с кистью (без BVH — только bbox)
    mag = np.nonzero(np.all(face_colors == _PALETTE[4], axis=1))[0]
    near = []
    if len(mag):
        mv = verts.reshape(-1, 3)[moved]
        ext = float(np.linalg.norm(mv.max(axis=0) - mv.min(axis=0)))
        near = _near_marked(me, mag, mv, max(ext * 0.12, 1e-4))
        near = near[:MARK_RECHECK_MAX]

    bvh = None
    if len(faces) <= SHORT_LIVE_MAX or near:
        bvh = _tick_bvh(obj)

    if bvh is not None and len(faces) <= SHORT_LIVE_MAX:
        for k in range(len(faces)):
            f = int(faces[k])
            c = _short_color(Vector(centers[k]), Vector(normals[k]), bvh,
                             st['radius'], st['kind'],
                             st['min_nz'], st['zmin'], st['skirt_z'],
                             st['min_radius'], _DIRS4,
                             st['check_draft'], st['check_tool'],
                             st['taper_angle'])
            if not np.array_equal(face_colors[f], c):
                face_colors[f] = c
                changed_color = True
    else:
        nz = normals[:, 2]
        skirt = centers[:, 2] < st['skirt_z'] - 1e-4
        down = nz < -0.5
        red = (nz < st['min_nz']) & ~skirt & ~down
        if not st['check_draft']:
            red = np.zeros(len(faces), bool)
        orange = np.zeros(len(faces), bool)
        if st['check_tool'] and st['kind'] == 'TAPER':
            orange = (nz < st['taper_nz']) & ~skirt & ~down & ~red
        face_colors[faces] = COL_OK
        if len(skirt):
            face_colors[faces[skirt]] = COL_SKIRT
        if len(red):
            face_colors[faces[red]] = COL_RED
        if len(orange):
            face_colors[faces[orange]] = COL_ORANGE
        keep = was_magenta & ~red & ~orange & ~skirt
        if not st['check_tool']:
            keep = np.zeros(len(faces), bool)
        if len(keep):
            face_colors[faces[keep]] = COL_MAGENTA
        changed_color = True

    if near and bvh is not None:
        polys = me.polygons
        for i in near:
            poly = polys[i]
            c = _short_color(Vector(poly.center), Vector(poly.normal), bvh,
                             st['radius'], st['kind'],
                             st['min_nz'], st['zmin'], st['skirt_z'],
                             st['min_radius'], _DIRS8,
                             st['check_draft'], st['check_tool'],
                             st['taper_angle'])
            if not np.array_equal(face_colors[i], c):
                face_colors[i] = c
                changed_color = True

    if changed_color:
        loop_colors = np.repeat(face_colors, st['loop_total'], axis=0)
        st['attr'].data.foreach_set("color", loop_colors.ravel())
        me.update()

    st['verts'][:] = verts.reshape(-1, 3)
    cost = time.perf_counter() - t0
    if cost > 0.4:
        wait = min(4.0, max(wait, cost * 1.6))
    return wait


def _migrate_dim_text_default(scene):
    """Однократно поднять старое дефолтное значение размера подписей с 5 до 15 мм."""
    try:
        if scene.get("brekhilda_dim_text_15"):
            return False
        s = getattr(scene, "draft_fix", None)
        changed = False
        if s is not None and abs(float(s.dim_text_size) - 5.0) < 1e-6:
            s.dim_text_size = 15.0
            changed = True
        scene["brekhilda_dim_text_15"] = True
        return changed
    except Exception:
        return False


@bpy.app.handlers.persistent
def _on_file_load(_dummy=None):
    """Новый файл: сбросить состояние, остановить таймер, свернуть блоки."""
    global _analysis_visible
    _analysis_visible = False
    _analysis_state.clear()
    _stop_analysis_tick()
    try:
        s = bpy.context.scene.draft_fix
        _migrate_dim_text_default(bpy.context.scene)
        for nm in ("show_hf", "show_analysis", "show_backing",
                   "show_labels", "show_hf_opts", "show_an_checks",
                   "show_plate", "show_labels_opts"):
            setattr(s, nm, False)
        # старое значение-заглушка: освобождаем поле под подсказку
        if getattr(s, "backing_label_text", "") == "Extruder":
            s.backing_label_text = ""
        if abs(float(getattr(s, "backing_bottom_inset", 0.0)) - 4.0) < 1e-6:
            s.backing_bottom_inset = 8.0
        if int(getattr(s, "flat_percent", 1)) in (5, 30):
            s.flat_percent = 1
        _reset_swatches()
        _schedule_swatches()
        try:
            prefs = bpy.context.preferences.addons.get(__name__).preferences
            _ensure_tabs(prefs)
        except Exception:
            pass
        bpy.app.timers.register(_init_layout, first_interval=0.2)
    except Exception:
        pass


# ===========================================================================
#  3. Настройки
# ===========================================================================

def _checks_toggled(self, context):
    """Галочки «Уклоны»/«Проход фрезы»: перекрасить сразу, если анализ виден."""
    obj = context.active_object
    if obj and obj.type == 'MESH' and _analysis_visible and _analysis_state:
        try:
            _recolor_analysis(obj, self, context)
        except Exception:
            pass


def _auto_toggled(self, context):
    """Флажок «Автообновление»: сразу включить или остановить таймер."""
    if not self.analysis_auto:
        _stop_analysis_tick()
        return
    obj = context.active_object
    if not obj or obj.type != 'MESH':
        return
    if len(obj.data.polygons) > AUTO_MAX_FACES:
        return
    if _analysis_state and _analysis_visible and \
            not bpy.app.timers.is_registered(_analysis_tick):
        bpy.app.timers.register(_analysis_tick, first_interval=0.3)


_PALETTE_PRESETS = (
    (0.85, 0.08, 0.08, 1.0),
    (0.08, 0.62, 0.14, 1.0),
    (0.08, 0.25, 0.85, 1.0),
    (0.90, 0.72, 0.05, 1.0),
)

_SWATCHES = None
_SWATCH_CACHE = {}


class DRAFT_PaletteColor(bpy.types.PropertyGroup):
    color: FloatVectorProperty(
        name="Цвет",
        subtype='COLOR',
        size=4,
        min=0.0, max=1.0,
        default=(0.85, 0.1, 0.1, 1.0),
    )


def _palette_key(color):
    return tuple(round(float(c), 3) for c in color[:4])


def _build_swatches(settings):
    """Сгенерировать иконки-квадратики для цветов палитры (вне draw)."""
    global _SWATCHES
    if _SWATCHES is None:
        try:
            _SWATCHES = bpy.utils.previews.new()
        except Exception:
            return
    for it in settings.palette:
        key = _palette_key(it.color)
        if key in _SWATCH_CACHE:
            continue
        try:
            img = bpy.data.images.new("brekka_swatch", 16, 16, alpha=True)
            img.pixels = list(it.color[:4]) * (16 * 16)
            path = os.path.join(tempfile.gettempdir(),
                                "brekka_sw_%d.png" % len(_SWATCH_CACHE))
            img.filepath_raw = path
            img.file_format = 'PNG'
            img.save()
            bpy.data.images.remove(img)
            prev = _SWATCHES.load(str(len(_SWATCH_CACHE)), path, 'IMAGE')
            _SWATCH_CACHE[key] = prev.icon_id
        except Exception:
            pass


def _ensure_palette(settings):
    if len(settings.palette) == 0:
        for c in _PALETTE_PRESETS:
            it = settings.palette.add()
            it.color = c
    _build_swatches(settings)


def _reset_swatches():
    """Свежая коллекция превью: после загрузки файла старые id мертвы."""
    global _SWATCHES
    try:
        _SWATCHES = bpy.utils.previews.new()
    except Exception:
        _SWATCHES = None
    _SWATCH_CACHE.clear()


def _redraw_all():
    try:
        for win in bpy.context.window_manager.windows:
            for area in win.screen.areas:
                area.tag_redraw()
    except Exception:
        pass


def _deferred_swatches():
    try:
        _ensure_palette(bpy.context.scene.draft_fix)
    except Exception:
        pass
    _redraw_all()
    return None


def _schedule_swatches():
    try:
        if not bpy.app.timers.is_registered(_deferred_swatches):
            bpy.app.timers.register(_deferred_swatches, first_interval=0.1)
    except Exception:
        pass


def _alpha_toggled(self, context):
    """Ползунок прозрачности: применять к выделенным сразу."""
    a = max(0.0, min(1.0, float(self.obj_alpha) / 100.0))
    objs = list(context.selected_objects)
    if not objs and context.active_object:
        objs = [context.active_object]
    for obj in objs:
        try:
            col = tuple(obj.color)
            obj.color = (col[0], col[1], col[2], a)
            obj.show_transparent = a < 0.999
        except Exception:
            pass
    try:
        for area in context.screen.areas:
            if area.type != 'VIEW_3D':
                continue
            for space in area.spaces:
                if space.type == 'VIEW_3D':
                    space.shading.color_type = 'OBJECT'
    except Exception:
        pass


def _dim_gypsum_pct_changed(self, context):
    try:
        water = round(max(0.0, min(100.0, 100.0 - float(self.dim_gypsum_percent))), 2)
        if abs(float(self.dim_water_percent) - water) > 1e-3:
            self.dim_water_percent = water
    except Exception:
        pass


def _dim_water_pct_changed(self, context):
    try:
        gypsum = round(max(0.0, min(100.0, 100.0 - float(self.dim_water_percent))), 2)
        if abs(float(self.dim_gypsum_percent) - gypsum) > 1e-3:
            self.dim_gypsum_percent = gypsum
    except Exception:
        pass


class DraftFixSettings(bpy.types.PropertyGroup):
    wall_angle: FloatProperty(
        name="Угол стены",
        description="Угол между лицевой плоскостью и стенкой (90 = вертикально)",
        default=91.5, min=90.1, max=95.0, step=1, precision=2,
    )
    hf_resolution: FloatProperty(
        name="Шаг сетки",
        description="Разрешение пересборки в единицах модели",
        default=0.12, min=0.04, max=0.40, precision=3,
    )
    hf_smooth_iters: IntProperty(
        name="Сглаживание кромки",
        description="Проходов сглаживания у нижней кромки (0 = выключено)",
        default=20, min=0, max=40,
    )
    hf_keep_original: BoolProperty(
        name="Оставить оригинал",
        description="Создать новый объект, исходный не трогать",
        default=True,
    )
    hf_base_extend: FloatProperty(
        name="Удлинить дно",
        description="Опустить дно на N вниз: жертвенная юбка для скульпта",
        default=0.5, min=0.0, max=10.0, precision=3,
    )
    flat_percent: IntProperty(
        name="Дно, %",
        description="Какой процент нижней части модели опустить и выровнять",
        default=1, min=1, max=90, subtype='PERCENTAGE',
    )
    key_offset: FloatProperty(
        name="Отступ, мм",
        description="Отступ ключа внутрь от силуэта модели",
        default=3.0, min=0.0, max=20.0, precision=2,
    )
    key_height: FloatProperty(
        name="Высота, мм",
        description="Высота ключа-пластины",
        default=1.6, min=0.2, max=5.0, precision=2,
    )
    key_overlap: FloatProperty(
        name="Внутрь, мм",
        description="Насколько ключ входит внутрь модели",
        default=0.1, min=0.0, max=2.0, precision=2,
    )
    key_ring_off: FloatProperty(
        name="Кольцо, мм",
        description="Небольшой отступ вокруг отверстия кольца",
        default=1.0, min=0.0, max=10.0, precision=2,
    )
    key_bridge: FloatProperty(
        name="Мостик, мм",
        description="Ширина перемычки от кольца к основному ключу",
        default=7.0, min=0.2, max=20.0, precision=2,
    )
    d_ball: FloatProperty(
        name="Ø шара, мм", description="Диаметр шаровой фрезы",
        default=1.0, min=0.1, max=20.0, step=1, precision=2,
    )
    d_flat: FloatProperty(
        name="Ø плоской, мм", description="Диаметр плоской фрезы",
        default=1.0, min=0.1, max=20.0, step=1, precision=2,
    )
    d_v: FloatProperty(
        name="Ø V, мм", description="Диаметр V-образной фрезы",
        default=1.0, min=0.1, max=20.0, step=1, precision=2,
    )
    d_taper: FloatProperty(
        name="Ø конусной, мм",
        description="Диаметр сферического носика конусной фрезы (R = Ø/2)",
        default=0.5, min=0.1, max=20.0, step=1, precision=2,
    )
    taper_angle: FloatProperty(
        name="Угол конуса, °",
        description="Угол наклона боковой кромки конусной фрезы (A на картинке)",
        default=4.88, min=0.5, max=45.0, step=1, precision=2,
    )
    backing_offset: FloatProperty(
        name="Отступ плиты",
        description="На сколько подложка выступает за силуэт модели, мм",
        default=14.0, min=0.0, max=40.0, step=1, precision=2,
    )
    backing_thickness: FloatProperty(
        name="Верх",
        description="Толщина верхней части подложки",
        default=3.0, min=0.2, max=10.0, step=1, precision=2,
    )
    backing_bottom_th: FloatProperty(
        name="Низ",
        description="Толщина нижней (узкой) части подложки",
        default=4.0, min=0.2, max=10.0, step=1, precision=2,
    )
    backing_bottom_inset: FloatProperty(
        name="Уступ",
        description="На сколько нижняя часть уже верхней, мм",
        default=8.0, min=0.0, max=50.0, step=1, precision=2,
    )
    backing_rim: FloatProperty(
        name="Кромка",
        description="Аккуратная кромка сверху и снизу (inset)",
        default=0.5, min=0.0, max=5.0, step=1, precision=2,
    )
    backing_label: BoolProperty(
        name="Extruder",
        description="Объёмная надпись Extruder на подложке",
        default=True,
    )
    backing_label_text: StringProperty(
        name="Название",
        description="Название модели для надписи (пусто — название не делается)",
        default="",
    )
    side_extruder: EnumProperty(
        name="Сторона Extruder",
        items=(('N', "С", "Север, сверху"), ('S', "Ю", "Юг, снизу"),
               ('E', "В", "Восток, справа"), ('W', "З", "Запад, слева")),
        default='N',
    )
    side_name: EnumProperty(
        name="Сторона названия",
        items=(('N', "С", "Север, сверху"), ('S', "Ю", "Юг, снизу"),
               ('E', "В", "Восток, справа"), ('W', "З", "Запад, слева")),
        default='S',
    )
    backing_label_size: FloatProperty(
        name="Высота букв, мм",
        description="Размер объёмной надписи",
        default=14.0, min=0.5, max=50.0, step=1, precision=2,
    )
    backing_label_extrude: FloatProperty(
        name="Выступ",
        description="Насколько надпись выступает над подложкой",
        default=0.5, min=0.1, max=10.0, step=1, precision=2,
    )
    def _set_gap46(self, context):
        if self.gap46:
            self.gap35 = False

    def _set_gap35(self, context):
        if self.gap35:
            self.gap46 = False

    gap46: BoolProperty(
        name="Щель 4.6", description="Опалубка 4.6 мм", default=True,
        update=_set_gap46)
    gap35: BoolProperty(
        name="Щель 3.5", description="Опалубка 3.5 мм", default=False,
        update=_set_gap35)
    label_margin: FloatProperty(
        name="Отступ букв",
        description="Зазор от силуэта модели до буквы и от буквы до стенки, мм",
        default=0.4, min=0.0, max=2.0, step=1, precision=2,
    )
    dim_text_size: FloatProperty(
        name="Размер, мм",
        description="Высота текста подписей размеров (1 единица Blender = 1 мм)",
        default=15.0, min=0.5, max=50.0, step=1, precision=2,
    )
    dim_ignore_key: BoolProperty(
        name="Игнорировать ключ",
        description=("Не учитывать внешний выступ ключа в высоте модели; "
                     "выступ берётся из последнего созданного ключа"),
        default=False,
    )
    dim_axes: BoolProperty(
        name="Размерные линии (Beta)",
        description=("Beta: размерные линии ещё дорабатываются; подписи размеров "
                     "работают. Линии по осям: X — красная, Y — зелёная, Z — синяя. "
                     "Подписи окрашены в цвет оси; по Z подпись вдоль линии, "
                     "если помещается"),
        default=False,
    )
    dim_volumes: BoolProperty(
        name="Объём, воск и гипс",
        description=("Добавлять к подписи объём полости или модели, объём и массу "
                     "воска, а также гипс и воду. Для полых шкатулок ищет в сцене "
                     "сплошную внешнюю копию и берёт разность объёмов."),
        default=False,
    )
    dim_wax_density: FloatProperty(
        name="Плотность воска, г/мл",
        description="Плотность соевого воска для пересчёта объёма в массу",
        default=0.90, min=0.10, max=2.0, precision=3, step=1,
    )
    dim_gypsum_density: FloatProperty(
        name="Плотность гипса, г/мл",
        description="Ориентировочная плотность застывшего гипса",
        default=1.30, min=0.10, max=3.0, precision=3, step=1,
    )
    dim_gypsum_percent: FloatProperty(
        name="Гипс, % смеси",
        description=("Доля сухого гипса по массе от общей смеси гипс + вода; "
                     "по умолчанию 62.5% (вода 37.5%, примерно 0.6 части воды на гипс)"),
        default=62.5, min=0.0, max=100.0, precision=2, step=1,
        update=_dim_gypsum_pct_changed,
    )
    dim_water_percent: FloatProperty(
        name="Вода, % смеси",
        description="Доля воды по массе от общей смеси; дополняет долю гипса до 100%",
        default=37.5, min=0.0, max=100.0, precision=2, step=1,
        update=_dim_water_pct_changed,
    )
    engrave_text: StringProperty(
        name="Текст",
        description="Текст для лазерной гравировки",
        default="YLK 1/3",
    )
    engrave_mode: StringProperty(
        name="Режим",
        description="Где разместить текст: между линиями или вдоль линии",
        default='TWO',
    )
    engrave_font: StringProperty(
        name="Шрифт",
        description="Шрифт и способ: контуром или тонкой линией",
        default='MONTSERRAT',
    )
    engrave_kern: FloatProperty(
        name="Кернинг",
        description="Дополнительный межбуквенный интервал",
        default=0.0, min=-1.0, max=5.0, precision=2, step=10,
    )
    engrave_shift: FloatProperty(
        name="Сдвиг вдоль линии",
        description="Сдвинуть текст вдоль выбранной линии",
        default=0.0, min=-1.0, max=1.0, precision=2, step=5,
    )
    engrave_side: StringProperty(
        name="Сторона",
        description="С какой стороны от линии писать (режим «Вдоль линии»)",
        default='OUTSIDE',
    )
    engrave_size: FloatProperty(
        name="Размер, мм",
        description="Высота текста для режима «Вдоль линии»",
        default=10.0, min=1.0, max=200.0, step=10, precision=1,
    )
    engrave_offset: FloatProperty(
        name="Отступ, мм",
        description="Расстояние от линии реза до текста",
        default=1.0, min=0.0, max=100.0, step=5, precision=1,
    )
    outline_gap: FloatProperty(
        name="Зазор контура, мм",
        description="0 = ровно по силуэту модели",
        default=0.0, min=0.0, max=5.0, step=1, precision=2,
    )
    outline_points: IntProperty(
        name="Точек",
        description="Сколько точек в контуре",
        default=400, min=20, max=5000,
    )
    platform_offset: FloatProperty(
        name="Отступ",
        description="На сколько контур площадки выступает за силуэт модели",
        default=14.0, min=0.0, max=60.0, step=1, precision=2,
    )
    platform_inset: FloatProperty(
        name="Уступ, мм",
        description="Насколько нижняя ступень уже верхней (для контура «Низ»)",
        default=4.0, min=0.0, max=50.0, step=1, precision=2,
    )
    platform_step: EnumProperty(
        name="Ступень",
        description="Контур по верхней (широкой) или нижней (узкой) ступени",
        items=(('TOP', "Верх", "Верхняя, широкая ступень"),
               ('BOT', "Низ", "Нижняя, узкая ступень")),
        default='TOP',
    )

    def _get_diameter(self):
        return getattr(self, "d_" + self.cutter_type.lower())

    def _set_diameter(self, value):
        setattr(self, "d_" + self.cutter_type.lower(), value)

    analysis_diameter: FloatProperty(
        name="Диаметр фрезы, мм",
        description="Диаметр активной фрезы (у каждого типа свой)",
        get=_get_diameter, set=_set_diameter,
        min=0.1, max=20.0, step=1, precision=2,
    )
    cutter_type: EnumProperty(
        name="Фреза",
        description="Тип фрезы для анализа: шар, плоская или конусная",
        items=(
            ('BALL', "Шар", "Шаровая фреза"),
            ('FLAT', "Плоская", "Плоская фреза с острой кромкой"),
            ('V', "V-образная", "V-образная фреза (угол задаётся ниже)"),
            ('TAPER', "Конусная", "Конусная сферическая: R0.25, уклон 4.88°"),
        ),
        default='BALL',
    )
    analysis_update_ms: IntProperty(
        name="Пауза, мс",
        description=("Пауза после мазка. Больше — легче скульпту, но подсветка "
                     "следует за кистью медленнее"),
        default=400, min=200, max=2000, step=50,
    )
    remesh_target: IntProperty(
        name="Цель",
        description="Целевое число вершин после воксельного ремеша",
        default=5, min=1, max=20,
    )
    simplify_target: FloatProperty(
        name="До",
        description="До какого числа вершин упростить модификатором Decimate",
        default=1.0, min=0.1, max=10.0, precision=1,
    )
    check_draft: BoolProperty(
        name="Уклоны",
        description="Красным подсветит грани, которым не хватает уклона: "
                    "они круче угла стены (91.5°)",
        default=True, update=_checks_toggled,
    )
    check_tool: BoolProperty(
        name="Проход фрезы",
        description="Оранжевым/маджентой — места, куда не пройдёт активная фреза",
        default=True, update=_checks_toggled,
    )
    analysis_auto: BoolProperty(
        name="Автообновление",
        description="Пересчитывать подсветку после каждого мазка кистью",
        default=True,
        update=_auto_toggled,
    )

    # --- свёрнутые блоки панели (по умолчанию всё закрыто) ---
    show_hf: BoolProperty(name="Пересборка", default=False)
    show_analysis: BoolProperty(name="Анализ", default=False)
    show_backing: BoolProperty(name="Подложка", default=False)
    show_labels: BoolProperty(name="Надписи", default=False)
    # --- шестерёнки настроек внутри блоков ---
    show_hf_opts: BoolProperty(name="Параметры", default=False)
    show_an_checks: BoolProperty(name="Проверки", default=False)
    show_plate: BoolProperty(name="Параметры плиты", default=False)
    show_labels_opts: BoolProperty(name="Параметры", default=False)

    # --- палитра цветов объектов (Solid / Object color) ---
    palette: CollectionProperty(type=DRAFT_PaletteColor)
    obj_alpha: IntProperty(
        name="Прозрачность",
        description="Прозрачность выделенных объектов в Solid-режиме",
        default=100, min=0, max=100, subtype='PERCENTAGE',
        update=_alpha_toggled,
    )


def _settings(context):
    return context.scene.draft_fix


def _min_nz(settings):
    """Минимальная z-нормаль, при которой грань ещё не красная."""
    return math.sin(math.radians(max(0.1, settings.wall_angle - 90.0)))


def _mesh_target(op, context):
    """Активный меш или None (с сообщением об ошибке)."""
    obj = context.active_object
    if not obj or obj.type != "MESH":
        op.report({'ERROR'}, "Выделите меш-модель")
        return None
    return obj


# ===========================================================================
#  4. Операторы
# ===========================================================================

def _report_analysis(op, name, stats):
    op.report({'INFO'},
              "%s: %d треугольников | макс. наклон %.2f° (угол у лица %.2f°) | "
              "круче 89.5°: %.2f | неманифолдных рёбер %d" %
              (name, stats['triangles'], stats['max_beta'], 180.0 - stats['max_beta'],
               stats['steep_area'], stats['nonmanifold']))


# ---- рефакторинг: голый вызов для одного объекта ---------------------------

class DRAFT_OT_heightfield(Operator):
    bl_idname = "draft.heightfield"
    bl_label = "Пересобрать (heightfield)"
    bl_description = "Пересобрать активную модель: убрать поднутрения и крутые стенки"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        settings = _settings(context)
        obj = _mesh_target(self, context)
        if obj is None:
            return {'CANCELLED'}
        try:
            new_obj, stats = heightfield_draft(
                obj, settings.wall_angle, settings.hf_resolution,
                keep_original=settings.hf_keep_original,
                smooth_iters=settings.hf_smooth_iters)
        except RuntimeError as ex:
            self.report({'ERROR'}, str(ex))
            return {'CANCELLED'}
        _report_analysis(self, new_obj.name, stats)
        self.report({'INFO'}, "Детали мельче ~%.2f могут сгладиться. Оригинал %s." %
                    (stats['resolution'] * 2.0,
                     "сохранён" if settings.hf_keep_original else "заменён"))
        self.report({'INFO'}, "Дальше: блок «Юбка» → «Наростить».")
        if settings.hf_keep_original:
            for o in context.scene.objects:
                o.select_set(False)
            new_obj.select_set(True)
            context.view_layer.objects.active = new_obj
        return {'FINISHED'}


# ---- анализ --------------------------------------------------------------

class DRAFT_OT_analyze(Operator):
    bl_idname = "draft.analyze"
    bl_label = "Показать/обновить анализ"
    bl_description = ("Раскрасить активную модель.\n"
                      "Красный — не хватает уклона / поднутрение.\n"
                      "Оранжевый — фреза не пройдёт по углу.\n"
                      "Маджента — щель уже фрезы.\n"
                      "Синий — юбка, её срезать.\n"
                      "Плоская спина не входит в анализ.")
    bl_options = {'REGISTER'}

    def execute(self, context):
        settings = _settings(context)
        obj = _mesh_target(self, context)
        if obj is None:
            return {'CANCELLED'}
        if len(obj.data.polygons) == 0:
            self.report({'ERROR'}, "В модели нет полигонов")
            return {'CANCELLED'}
        try:
            hidden = obj.hide_get() or obj.hide_viewport
        except Exception:
            hidden = obj.hide_viewport
        if hidden:
            self.report({'ERROR'}, "Объект скрыт — включите видимость")
            return {'CANCELLED'}

        kind = settings.cutter_type
        n_polys = len(obj.data.polygons)
        if n_polys > ANALYSIS_MAX_FACES:
            self.report({'ERROR'},
                        "Слишком тяжёлая модель: %d граней (лимит %d). "
                        "Упростите до ~1 млн: блок «Ремеш» → «Упростить»."
                        % (n_polys, ANALYSIS_MAX_FACES))
            return {'CANCELLED'}
        _clear_other_analysis(obj)
        started = time.time()
        try:
            red, angle, phys, total, tight = _recolor_analysis(obj, settings, context)
        except Exception as ex:
            self.report({'ERROR'}, "Анализ не удался: %s" % ex)
            return {'CANCELLED'}
        total = len(obj.data.polygons)
        heavy = total > AUTO_MAX_FACES
        names = {'BALL': "шар", 'FLAT': "плоская", 'TAPER': "конус %.2f°" % float(settings.taper_angle)}
        self.report({'INFO'},
                    "Анализ (%s Ø%.2f) за %.1f с: красных %d (круче %.1f°), "
                    "оранжевых %d (конус по углу), маджента %d (не пролезет) "
                    "из %d. Автообновление %s." %
                    (names.get(kind, kind), float(settings.analysis_diameter),
                     time.time() - started, red, settings.wall_angle,
                     angle, tight, total,
                     "вкл" if settings.analysis_auto and not heavy else "выкл"))
        if heavy:
            self.report({'INFO'},
                        "Автообновление не включено: %d граней (лимит %d). "
                        "Упростите модель до ~1 млн." % (total, AUTO_MAX_FACES))
        elif settings.analysis_auto and \
                not bpy.app.timers.is_registered(_analysis_tick):
            bpy.app.timers.register(_analysis_tick, first_interval=0.3)
        return {'FINISHED'}


class DRAFT_OT_analyze_hide(Operator):
    bl_idname = "draft.analyze_hide"
    bl_label = "Скрыть анализ"
    bl_description = "Вернуть обычный цвет материала и остановить фоновый пересчёт"
    bl_options = {'REGISTER'}

    def execute(self, context):
        global _analysis_visible
        _analysis_visible = False
        _stop_analysis_tick()
        _set_view_color('MATERIAL')
        return {'FINISHED'}


class DRAFT_OT_zoom_red(Operator):
    bl_idname = "draft.zoom_red"
    bl_label = "Найти красное"
    bl_description = ("Приблизить вьюпорт к следующему красному/маджента пятну, "
                      "чтобы его поправить")
    bl_options = {'REGISTER'}

    def execute(self, context):
        obj = _mesh_target(self, context)
        if obj is None:
            return {'CANCELLED'}
        st = _analysis_state
        if not st or st.get('obj') != obj.name or \
                not len(st.get('face_colors', ())):
            self.report({'ERROR'}, "Сначала нажми «Анализ»")
            return {'CANCELLED'}
        fc = st['face_colors']
        red = np.all(fc == _PALETTE[3], axis=1)
        mag = np.all(fc == _PALETTE[4], axis=1)
        mask = red if red.any() else mag
        if not mask.any():
            self.report({'INFO'}, "Красных и маджента граней нет")
            return {'FINISHED'}
        idx = np.nonzero(mask)[0]
        me = obj.data
        mw = obj.matrix_world
        polys = me.polygons
        world = np.array([tuple(mw @ polys[int(i)].center) for i in idx],
                         dtype=np.float64)
        diag = float(obj.dimensions.length) or 1.0
        cell = max(diag / 40.0, 1e-4)
        groups = {}
        for k, w in enumerate(world.tolist()):
            key = (int(w[0] // cell), int(w[1] // cell), int(w[2] // cell))
            groups.setdefault(key, []).append(k)
        clusters = sorted(groups.values(), key=len, reverse=True)

        global _zoom_cursor
        sel = _zoom_cursor % len(clusters)
        _zoom_cursor = sel + 1
        members = world[clusters[sel]]
        center = members.mean(axis=0)
        radius = float(np.linalg.norm(members - center, axis=1).max()) \
            if len(members) > 1 else cell

        space = None
        sd = getattr(context, "space_data", None)
        if sd is not None and getattr(sd, "type", None) == 'VIEW_3D':
            space = sd
        if space is None:
            screen = getattr(context, "screen", None)
            if screen:
                for area in screen.areas:
                    if area.type == 'VIEW_3D':
                        space = area.spaces.active
                        break
        if space is not None and getattr(space, "region_3d", None) is not None:
            r3d = space.region_3d
            r3d.view_location = Vector(center)
            r3d.view_distance = max(radius * 3.0, cell * 4.0)
        self.report({'INFO'}, "Пятно %d/%d: граней %d" %
                    (sel + 1, len(clusters), len(clusters[sel])))
        return {'FINISHED'}


class _CutterButton(Operator):
    """Общий предок трёх кнопок-фрез: ставит тип и перекрашивает, если надо."""
    bl_options = {'REGISTER'}
    cutter = 'BALL'

    def execute(self, context):
        s = _settings(context)
        s.cutter_type = self.cutter
        obj = context.active_object
        if obj and obj.type == 'MESH' and _analysis_state and _analysis_visible:
            try:
                _recolor_analysis(obj, s, context)
            except Exception:
                pass
        return {'FINISHED'}


class DRAFT_OT_cutter_ball(_CutterButton):
    bl_idname = "draft.cutter_ball"
    bl_label = "Шар"
    bl_description = "Шаровая фреза: радиус скругления как у шара"
    cutter = 'BALL'


class DRAFT_OT_cutter_flat(_CutterButton):
    bl_idname = "draft.cutter_flat"
    bl_label = "Плоская"
    bl_description = "Плоская фреза с острой кромкой"
    cutter = 'FLAT'


class DRAFT_OT_cutter_v(_CutterButton):
    bl_idname = "draft.cutter_v"
    bl_label = "V-образная"
    bl_description = "V-образная (коническая) фреза, угол задаётся ниже"
    cutter = 'V'


class DRAFT_OT_cutter_taper(_CutterButton):
    bl_idname = "draft.cutter_taper"
    bl_label = "Конусная"
    bl_description = ("Конусная сферическая Ø0.5 (R0.25, уклон 4.88°) — "
                      "проход считается оранжевым")
    cutter = 'TAPER'

    def execute(self, context):
        s = _settings(context)
        s.cutter_type = self.cutter
        obj = context.active_object
        if obj and obj.type == 'MESH' and _analysis_state and _analysis_visible:
            try:
                _recolor_analysis(obj, s, context)
            except Exception:
                pass
        return {'FINISHED'}


def _recolor_analysis(obj, s, context):
    """Пересчитать раскраску активной модели под текущие настройки."""
    d_ball = float(s.d_ball)
    d_flat = float(s.d_flat)
    d_taper = float(s.d_taper)
    min_radius = min(d_ball, d_flat, d_taper) * 0.5
    res = _analysis_full(obj, float(s.analysis_diameter) * 0.5, _min_nz(s),
                         context, s.cutter_type, min_radius,
                         bool(s.check_draft), bool(s.check_tool),
                         float(s.taper_angle))
    # любой путь анализа (кнопка, фреза, юбка, сглаживание) поднимает таймер
    if s.analysis_auto and _analysis_visible and \
            not bpy.app.timers.is_registered(_analysis_tick):
        bpy.app.timers.register(_analysis_tick, first_interval=0.3)
    return res




def _contour_at(pts, cum, length, total):
    length = length % total
    i = int(np.searchsorted(cum, length, side='right') - 1)
    i = max(0, min(i, len(pts) - 1))
    seg = max(cum[i + 1] - cum[i] if i + 1 < len(cum) else total - cum[i], 1e-9)
    k = (length - cum[i]) / seg
    a = pts[i]
    b = pts[(i + 1) % len(pts)]
    pos = a + (b - a) * k
    tan = b - a
    ln = float(np.hypot(tan[0], tan[1])) or 1.0
    tan = tan / ln
    return pos, tan


def _align_loop(p, ref):
    d = np.linalg.norm(p - ref[0], axis=1)
    k = int(np.argmin(d))
    p = np.roll(p, -k, axis=0)

    def _ar(a):
        return 0.5 * float(np.sum(a[:, 0] * np.roll(a[:, 1], -1) -
                                np.roll(a[:, 0], -1) * a[:, 1]))

    if _ar(p) * _ar(ref) < 0:
        p = p[::-1].copy()
        d = np.linalg.norm(p - ref[0], axis=1)
        k = int(np.argmin(d))
        p = np.roll(p, -k, axis=0)
    return p


_FONT_CAP_CACHE = {}

_LABEL_SIDE_DIR = {
    'N': (0.0, 1.0),
    'S': (0.0, -1.0),
    'E': (1.0, 0.0),
    'W': (-1.0, 0.0),
}


def _text_mesh_bbox(text, size, font):
    """Габариты текстовой сетки без выдавливания: align LEFT, по базовой линии."""
    cu = bpy.data.curves.new("_lbb", 'FONT')
    cu.body = text
    cu.size = float(size)
    cu.align_x = 'LEFT'
    cu.align_y = 'BOTTOM_BASELINE'
    if font is not None:
        cu.font = font
    ob = bpy.data.objects.new("_lbb", cu)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    bpy.data.objects.remove(ob, do_unlink=True)
    bpy.data.curves.remove(cu)
    bb = None
    if len(me.vertices):
        xs = [v.co.x for v in me.vertices]
        ys = [v.co.y for v in me.vertices]
        bb = (min(xs), max(xs), min(ys), max(ys))
    bpy.data.meshes.remove(me)
    return bb


def _font_cap_ratio(font):
    """Высота заглавной буквы в долях от размера шрифта (em)."""
    key = font.name if font is not None else "_default"
    if key in _FONT_CAP_CACHE:
        return _FONT_CAP_CACHE[key]
    ratio = 0.55
    bb = _text_mesh_bbox("H", 100.0, font)
    if bb is not None and (bb[3] - bb[2]) > 1e-6:
        ratio = (bb[3] - bb[2]) / 100.0
    _FONT_CAP_CACHE[key] = ratio
    return ratio


def _glyph_mesh(ch, size, extrude, font):
    """Меш одной буквы. Начало координат — перо на базовой линии."""
    cu = bpy.data.curves.new("_lg", 'FONT')
    cu.body = ch
    cu.size = float(size)
    cu.extrude = float(extrude) * 0.5
    cu.align_x = 'LEFT'
    cu.align_y = 'BOTTOM_BASELINE'
    if font is not None:
        cu.font = font
    ob = bpy.data.objects.new("_lg", cu)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    bpy.data.objects.remove(ob, do_unlink=True)
    bpy.data.curves.remove(cu)
    if len(me.vertices):
        # склеить крышки и боковины в один замкнутый объём: иначе нормали
        # «гуляют» и буква выглядит вывернутой
        bm = bmesh.new()
        bm.from_mesh(me)
        xs = [v.co.x for v in bm.verts]
        ys = [v.co.y for v in bm.verts]
        box = max(max(xs) - min(xs), max(ys) - min(ys))
        if box > 1e-6:
            bmesh.ops.remove_doubles(bm, verts=list(bm.verts),
                                     dist=box * 1e-5)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.to_mesh(me)
        bm.free()
        me.update()
    return me


def _label_layout(text, size, font):
    """Раскладка строки: настоящие метрики и кернинг шрифта из Blender.

    Возвращает ([(символ, перо, ширина ячейки)], центр видимой части,
    глубина нижних выносов). Перья считаются по разнице габаритов префиксов,
    поэтому пары вроде «ГА»/«AV» садятся так же, как в обычном тексте.
    """
    chars = list(text)
    pens = []
    bbs = []
    prev_pen = 0.0
    prev_w = size * 0.3
    for i, ch in enumerate(chars):
        bb = _text_mesh_bbox(ch, size, font)
        bbs.append(bb)
        if bb is None:
            pen = prev_pen + prev_w
        else:
            pbb = _text_mesh_bbox("".join(chars[:i + 1]), size, font)
            pen = (pbb[1] - bb[1]) if pbb is not None else (prev_pen + prev_w)
            if i > 0 and pen < prev_pen + 1e-4:
                pen = prev_pen + max(1e-4, prev_w)
        pens.append(pen)
        prev_w = (bb[1] - bb[0]) if bb is not None else size * 0.3
        prev_pen = pen

    full = _text_mesh_bbox(text, size, font)
    cells = []
    for i, ch in enumerate(chars):
        if i + 1 < len(chars):
            adv = max(1e-4, pens[i + 1] - pens[i])
        elif full is not None:
            adv = max(1e-4, full[1] - pens[i])
        else:
            adv = max(1e-4, (bbs[i][1] - bbs[i][0]) if bbs[i] else size * 0.3)
        cells.append((ch, pens[i], adv))
    if full is not None:
        center = 0.5 * (full[0] + full[1])
        desc = max(0.0, -full[2])
    else:
        center = 0.0
        desc = 0.0
    return cells, center, desc


def _loop_area2(pts):
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _ellipse_pts(cx, cy, a, b, n=720):
    t = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.stack([cx + a * np.cos(t), cy + b * np.sin(t)], axis=1)


def _label_sdf(mask, dist, res, gap):
    """Знаковое расстояние до силуэта для трассы букв.

    Узкие щели (между лапами, ногами) морфологически закрываются: буква
    высотой почти в щель не должна проваливаться в паз. Внутри — минус.
    """
    r_close = min(4.2, max(1.2, float(gap) * 0.9))
    dil = mask | (dist <= r_close)
    closed = np.sqrt(_dt2d(~dil)) * res > r_close
    if not closed.any():
        closed = mask.copy()
    d_out2 = np.sqrt(_dt2d(closed)) * res
    d_in2 = np.sqrt(_dt2d(~closed)) * res
    return np.where(closed, -d_in2, d_out2)


def _raster_tri(a, b, c, cell, out):
    """Залить треугольник в сетку (для проверки пересечения букв)."""
    x0 = min(a[0], b[0], c[0])
    x1 = max(a[0], b[0], c[0])
    y0 = min(a[1], b[1], c[1])
    y1 = max(a[1], b[1], c[1])
    ix0 = int(math.floor(x0 / cell))
    ix1 = int(math.floor(x1 / cell))
    iy0 = int(math.floor(y0 / cell))
    iy1 = int(math.floor(y1 / cell))
    if (ix1 - ix0 + 1) * (iy1 - iy0 + 1) > 4000:
        return
    for iy in range(iy0, iy1 + 1):
        py = (iy + 0.5) * cell
        for ix in range(ix0, ix1 + 1):
            px = (ix + 0.5) * cell
            d1 = (a[0] - px) * (b[1] - py) - (b[0] - px) * (a[1] - py)
            d2 = (b[0] - px) * (c[1] - py) - (c[0] - px) * (b[1] - py)
            d3 = (c[0] - px) * (a[1] - py) - (a[0] - px) * (c[1] - py)
            if (d1 >= -1e-9 and d2 >= -1e-9 and d3 >= -1e-9) or \
                    (d1 <= 1e-9 and d2 <= 1e-9 and d3 <= 1e-9):
                out.add((ix, iy))


def _fix_island_normals(bm):
    """Развернуть острова с отрицательным объёмом: нормали строго наружу."""
    seen = set()
    for f in bm.faces:
        if f.index in seen:
            continue
        stack = [f]
        seen.add(f.index)
        comp = []
        while stack:
            g = stack.pop()
            comp.append(g)
            for e in g.edges:
                for h in e.link_faces:
                    if h.index not in seen:
                        seen.add(h.index)
                        stack.append(h)
        vol = 0.0
        for g in comp:
            vs = [v.co for v in g.verts]
            for k in range(1, len(vs) - 1):
                vol += vs[0].dot(vs[k].cross(vs[k + 1])) / 6.0
        if vol < 0.0:
            bmesh.ops.reverse_faces(bm, faces=comp)


def _label_mesh_on_loop(pts, text, h, extrude, font, margin, ring_r, side,
                        mirror, gap=None, dist_fn=None):
    """Жёсткие буквы вдоль реального контура силуэта.

    Каждая буква — отдельная сетка, которая только поворачивается по
    касательной и переносится; сетка не гнётся. Шаг вдоль контура — по
    кернингу шрифта, по дуге контура. Верх буквы смотрит на силуэт
    (как у надписи на дне молда), база — наружу, к стенке.
    """
    text = (text or "").strip()
    if not text or pts is None or len(pts) < 8:
        return None
    pts = np.asarray(pts, np.float64)
    # контур всегда против часовой: тогда касательная и «верх» буквы
    # согласованы на всех моделях и текст не переворачивается
    if _loop_area2(pts) < 0.0:
        pts = pts[::-1].copy()
    seg = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total < 1e-6:
        return None

    def _normal(t):
        return np.array([t[1], -t[0]])

    def _extreme():
        if side == 'N':
            return int(np.argmax(pts[:, 1]))
        if side == 'S':
            return int(np.argmin(pts[:, 1]))
        if side == 'E':
            return int(np.argmax(pts[:, 0]))
        return int(np.argmin(pts[:, 0]))

    # якорь стороны: точка контура на оси габаритов (а не случайный «носок»,
    # который оказался самым нижним) — надпись стоит по центру стороны
    ccx = 0.5 * (float(pts[:, 0].min()) + float(pts[:, 0].max()))
    ccy = 0.5 * (float(pts[:, 1].min()) + float(pts[:, 1].max()))

    def _anchor():
        if side in ('N', 'S'):
            along = (pts[:, 1] - ccy) * (1.0 if side == 'N' else -1.0)
            off = np.abs(pts[:, 0] - ccx)
        else:
            along = (pts[:, 0] - ccx) * (1.0 if side == 'E' else -1.0)
            off = np.abs(pts[:, 1] - ccy)
        mask_side = along > 0.0
        if mask_side.any():
            cand = np.where(mask_side)[0]
            return int(cand[int(np.argmin(off[cand]))])
        return _extreme()

    idx = _anchor()
    _, t0 = _contour_at(pts, cum, cum[idx], total)
    if float(np.dot(_normal(t0), np.array(_LABEL_SIDE_DIR.get(
            side, (0.0, 1.0))))) < 0.0:
        pts = pts[::-1].copy()
        seg = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        total = float(cum[-1])
        idx = _anchor()

    s0 = float(cum[idx])
    size = h / max(0.05, _font_cap_ratio(font))
    cells, center, desc = _label_layout(text, size, font)
    # буквы верхом к силуэту: верх буквы на отступе margin, база — наружу.
    # Контур идёт по середине щели ring_r, отсчёт вдоль «верха» (внутрь).
    y_shift = float(ring_r) - float(margin) - float(h)

    verts = []
    faces = []
    occupied = set()
    cell = 0.1  # мм: растр для проверки, что буквы не пересекаются
    for ch, pen, adv in cells:
        if not ch.strip():
            continue
        me = _glyph_mesh(ch, size, extrude, font)
        if not len(me.vertices):
            bpy.data.meshes.remove(me)
            continue
        s_base = pen + adv * 0.5 - center
        gv = []
        used = set()
        gv_best = None
        for _attempt in range(24):
            if mirror:
                pos, tan = _contour_at(pts, cum,
                                       s0 - s_base - _attempt * 0.15, total)
            else:
                pos, tan = _contour_at(pts, cum,
                                       s0 + s_base + _attempt * 0.15, total)
            nrm = _normal(tan)
            up = -nrm
            xdir = np.array([up[1], -up[0]])
            gv0 = []
            for v in me.vertices:
                lx = v.co.x - adv * 0.5
                if mirror:
                    lx = -lx
                ly = y_shift + v.co.y
                gv0.append((float(pos[0] + xdir[0] * lx + up[0] * ly),
                            float(pos[1] + xdir[1] * lx + up[1] * ly),
                            float(v.co.z)))
            gv = list(gv0)
            if dist_fn is not None and gap:
                # буква целиком лежит в щели: 0.4 от модели и 0.4 от стенки.
                # Если на изгибе не влезает — чуть уменьшаем вокруг базы.
                lim_lo = float(margin)
                lim_hi = float(gap) - float(margin)
                base_p = [pos[0] + up[0] * y_shift,
                          pos[1] + up[1] * y_shift]
                k = 1.0
                for _ in range(12):
                    dmin = min(dist_fn(p[0], p[1]) for p in gv)
                    dmax = max(dist_fn(p[0], p[1]) for p in gv)
                    if dmin >= lim_lo - 1e-3 and dmax <= lim_hi + 1e-3:
                        break
                    span = dmax - dmin
                    room = lim_hi - lim_lo
                    if span > room + 1e-3:
                        k = min(k, max(0.62, k * room / span))
                        gv = [(base_p[0] + k * (q[0] - base_p[0]),
                               base_p[1] + k * (q[1] - base_p[1]), q[2])
                              for q in gv0]
                        continue
                    if dmin < lim_lo - 1e-3:
                        mv = min(lim_lo - dmin, lim_hi - dmax)
                    else:
                        mv = -min(dmax - lim_hi, dmin - lim_lo)
                    if abs(mv) < 1e-3:
                        break
                    gv0 = [(p[0] + nrm[0] * mv, p[1] + nrm[1] * mv, p[2])
                           for p in gv0]
                    gv = list(gv0)
                    base_p[0] += nrm[0] * mv
                    base_p[1] += nrm[1] * mv
            used = set()
            for f in me.polygons:
                idx = list(f.vertices)
                for k2 in range(1, len(idx) - 1):
                    _raster_tri(gv[idx[0]], gv[idx[k2]], gv[idx[k2 + 1]],
                                cell, used)
            if not (used & occupied):
                gv_best = gv
                occupied |= used
                break
        if gv_best is None:
            gv_best = gv
            occupied |= used
        base = len(verts)
        verts.extend(gv_best)
        for f in me.polygons:
            faces.append([base + i for i in f.vertices])
        bpy.data.meshes.remove(me)
    if not verts:
        return None

    me_l = bpy.data.meshes.new("Label")
    me_l.from_pydata(verts, [], faces)
    me_l.update()
    bm = bmesh.new()
    bm.from_mesh(me_l)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    _fix_island_normals(bm)
    bm.to_mesh(me_l)
    bm.free()
    me_l.update()
    return me_l








def _pts_area(pts):
    s = 0.0
    n = len(pts)
    for i in range(n):
        p = pts[i]
        q = pts[(i + 1) % n]
        s += p[0] * q[1] - q[0] * p[1]
    return abs(s) * 0.5


class DRAFT_MT_remove_color(Menu):
    bl_idname = "DRAFT_MT_remove_color"
    bl_label = "Удалить цвет"

    def draw(self, context):
        layout = self.layout
        s = _settings(context)
        if not len(s.palette):
            layout.label(text="Палитра пуста")
            return
        for i, it in enumerate(s.palette):
            icon = _SWATCH_CACHE.get(_palette_key(it.color))
            if icon:
                op = layout.operator("draft.remove_color",
                                     text="Удалить цвет %d" % (i + 1),
                                     icon_value=icon)
            else:
                op = layout.operator("draft.remove_color",
                                     text="Удалить цвет %d" % (i + 1),
                                     icon='COLOR')
            op.index = i


class DRAFT_OT_remove_color(Operator):
    bl_idname = "draft.remove_color"
    bl_label = "Удалить цвет"
    bl_description = "Удалить цвет из палитры"
    bl_options = {'REGISTER', 'UNDO'}

    index: IntProperty(default=-1)

    def execute(self, context):
        s = _settings(context)
        n = len(s.palette)
        if n == 0:
            return {'CANCELLED'}
        i = self.index if 0 <= self.index < n else n - 1
        s.palette.remove(i)
        return {'FINISHED'}


class DRAFT_OT_set_alpha(Operator):
    bl_idname = "draft.set_alpha"
    bl_label = "Прозрачность объекта"
    bl_description = "Полупрозрачность выделенных объектов в Solid-режиме"
    bl_options = {'REGISTER', 'UNDO'}

    alpha: FloatProperty(name="Прозрачность", default=0.5, min=0.0, max=1.0)

    def execute(self, context):
        objs = list(context.selected_objects)
        if not objs and context.active_object:
            objs = [context.active_object]
        try:
            s = _settings(context)
            s.obj_alpha = int(round(float(self.alpha) * 100.0))
        except Exception:
            pass
        done = 0
        for obj in objs:
            try:
                col = tuple(obj.color)
                obj.color = (col[0], col[1], col[2], float(self.alpha))
                obj.show_transparent = float(self.alpha) < 0.999
                done += 1
            except Exception:
                pass
        try:
            for area in context.screen.areas:
                if area.type != 'VIEW_3D':
                    continue
                for space in area.spaces:
                    if space.type == 'VIEW_3D':
                        space.shading.color_type = 'OBJECT'
        except Exception:
            pass
        if done:
            self.report({'INFO'}, "Прозрачность %d%%: %d" %
                        (round(self.alpha * 100), done))
        else:
            self.report({'WARNING'}, "Выделите объекты")
        return {'FINISHED'}


class DRAFT_OT_clear_color(Operator):
    bl_idname = "draft.clear_color"
    bl_label = "Сбросить цвет"
    bl_description = "Вернуть выделенным объектам обычный цвет и убрать прозрачность"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        objs = list(context.selected_objects)
        if not objs and context.active_object:
            objs = [context.active_object]
        done = 0
        for obj in objs:
            try:
                obj.color = (1.0, 1.0, 1.0, 1.0)
                obj.show_transparent = False
                done += 1
            except Exception:
                pass
        if done:
            self.report({'INFO'}, "Цвет сброшен: %d" % done)
        else:
            self.report({'WARNING'}, "Выделите объекты")
        return {'FINISHED'}


class DRAFT_OT_toggle(Operator):
    bl_idname = "draft.toggle"
    bl_label = "Настройки блока"
    bl_description = "Показать/скрыть настройки блока"
    bl_options = {'REGISTER'}

    prop: StringProperty()

    _PAIRS = {
        "show_hf_opts": "show_hf",
        "show_an_checks": "show_analysis",
        "show_plate": "show_backing",
        "show_labels_opts": "show_labels",
    }

    def execute(self, context):
        s = _settings(context)
        name = self.prop
        if not name or not hasattr(s, name):
            return {'CANCELLED'}
        val = not bool(getattr(s, name))
        setattr(s, name, val)
        if val:
            block = self._PAIRS.get(name)
            if block:
                setattr(s, block, True)
        return {'FINISHED'}


class DRAFT_OT_label_side(Operator):
    bl_idname = "draft.label_side"
    bl_label = "Сторона надписи"
    bl_options = {'REGISTER', 'UNDO'}
    side: bpy.props.StringProperty(default='N')
    target: bpy.props.StringProperty(default='extruder')

    def execute(self, context):
        s = _settings(context)
        if self.target == 'name':
            s.side_name = self.side
        else:
            s.side_extruder = self.side
        return {'FINISHED'}


class DRAFT_OT_backing(Operator):
    bl_idname = "draft.backing"
    bl_label = "Создать подложку"
    bl_description = ("Двухуровневая подложка: верх 3 мм (шире), низ 4 мм (уже), "
                      "плюс зеркальная надпись по контуру")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        obj = _mesh_target(self, context)
        if obj is None:
            return {'CANCELLED'}
        s = _settings(context)
        off = float(s.backing_offset)
        top_th = float(s.backing_thickness)
        bot_th = float(s.backing_bottom_th)
        inset = float(s.backing_bottom_inset)
        dg = context.evaluated_depsgraph_get()
        x0, x1, y0, y1, z0, z1 = _obb_world(obj)
        maxdim = max(x1 - x0, y1 - y0)
        res = min(0.5, max(0.2, maxdim / 700.0))
        mask, gx0, gy0, z0 = _backing_mask(obj, dg, res, off)
        if not mask.any():
            self.report({'ERROR'}, "Силуэт пуст")
            return {'CANCELLED'}
        dist = np.sqrt(_dt2d(mask)) * res
        loops = _backing_loops(dist <= off)
        if not loops:
            self.report({'ERROR'}, "Не удалось построить контур")
            return {'CANCELLED'}
        def _loop_at(level):
            lv = max(0.2, float(level))
            ls = _backing_loops(dist <= lv)
            if not ls:
                return None
            ls.sort(key=len, reverse=True)
            p = np.array([[gx0 + gx * res, gy0 + gy * res]
                          for (gy, gx) in ls[0]], np.float64)
            p = _resample_loop(p, 400)
            return _smooth_loop(p, 2)

        area_top = _pts_area(np.array([[gx0 + gx * res, gy0 + gy * res]
                                       for (gy, gx) in loops[0]], np.float64))
        r_mean = math.sqrt(max(area_top, 1e-6) / math.pi)
        rim = min(float(s.backing_rim), 0.3 * r_mean)
        ins = min(inset, 0.55 * r_mean)
        pts_top = _loop_at(off)
        pts_rim = _loop_at(off - rim)
        pts_step = _loop_at(off - ins)
        pts_step_rim = _loop_at(off - ins - rim)
        if pts_top is not None and pts_rim is not None:
            pts_rim = _align_loop(pts_rim, pts_top)
        if pts_top is not None and pts_step is not None:
            pts_step = _align_loop(pts_step, pts_top)
        if pts_step is not None and pts_step_rim is not None:
            pts_step_rim = _align_loop(pts_step_rim, pts_step)
        if pts_top is None or pts_rim is None or pts_step is None \
                or pts_step_rim is None:
            self.report({'ERROR'}, "Не удалось построить кромку")
            return {'CANCELLED'}

        # чистая топология: ngon, inset-кромка, extrude вниз,
        # уступ внутрь, ещё extrude вниз, нижний ngon + inset
        z_mid = -top_th
        z_bot = -top_th - bot_th
        rings = [
            (pts_top, 0.0),          # A: верхний внешний
            (pts_rim, 0.0),          # B: верхний внутренний (кромка)
            (pts_top, z_mid),        # C: низ верхней плиты
            (pts_step, z_mid),       # D: верх нижней ступени
            (pts_step, z_bot),       # E: низ нижней ступени
            (pts_step_rim, z_bot),   # F: нижняя кромка
        ]
        verts = []
        starts = []
        for pts, zz in rings:
            starts.append(len(verts))
            for p in pts:
                verts.append((float(p[0]), float(p[1]), float(zz)))
        n = len(pts_top)

        def ring_quads(i0, i1):
            for k in range(n):
                k2 = (k + 1) % n
                faces.append([i0 + k, i0 + k2, i1 + k2, i1 + k])

        faces = []
        A, B, C, D, E, F = starts
        ring_quads(A, B)                          # верхняя кромка
        faces.append(list(range(B, B + n)))       # верхний ngon
        ring_quads(A, C)                          # стенка верхней плиты
        ring_quads(C, D)                          # ступенька
        ring_quads(D, E)                          # стенка нижней
        ring_quads(E, F)                          # нижняя кромка
        faces.append(list(range(F + n - 1, F - 1, -1)))  # нижний ngon

        me = bpy.data.meshes.new("Backing")
        me.from_pydata(verts, [], faces)
        me.update()
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.to_mesh(me)
        bm.free()
        me.update()

        plate_name = "Backing_%s" % obj.name
        old = bpy.data.objects.get(plate_name)
        if old is not None:
            bpy.data.objects.remove(old, do_unlink=True)
        plate = bpy.data.objects.new(plate_name, me)
        context.scene.collection.objects.link(plate)
        plate.location.z = z0 - 0.005
        try:
            plate["outline_pts"] = [float(v) for p in pts_top
                                    for v in (p[0], p[1])]
        except Exception:
            pass

        # надписи: каждая буква отдельно, жёстко, по касательной к силуэту.
        # Всегда зеркально и заглавными: на силиконе/отливке читается верно.
        texts = []
        if bool(s.backing_label):
            texts.append(("EXTRUDER", s.side_extruder))
        nm = (s.backing_label_text or "").strip().upper()
        if nm:
            texts.append((nm, s.side_name))
        if texts:
            for _o in list(bpy.data.objects):
                if _o.name.startswith("Label_") and \
                        _o.name.endswith("_" + obj.name):
                    bpy.data.objects.remove(_o, do_unlink=True)
            gap = 4.6 if bool(s.gap46) else 3.5
            margin = max(0.0, float(s.label_margin))
            h = max(0.6, gap - 2.0 * margin)
            extr = float(s.backing_label_extrude)
            font = _dim_font()
            ring_r = max(res * 0.5, min(gap * 0.5,
                                        max(res, float(off) * 0.5)))
            bx0, bx1, by0, by1, bz0, bz1 = _obb_world(obj)
            cx = (bx0 + bx1) * 0.5
            cy = (by0 + by1) * 0.5
            # контур для букв: силуэт после «закрытия» узких щелей, чтобы
            # буква не проваливалась в паз между лапами/ногами
            sdf = _label_sdf(mask, dist, res, gap)
            base_pts = None
            try:
                loops_l = _backing_loops(sdf <= ring_r)
            except Exception:
                loops_l = []
            if loops_l:
                loops_l.sort(key=len, reverse=True)
                pp = np.array([[gx0 + gx * res, gy0 + gy * res]
                               for (gy, gx) in loops_l[0]], np.float64)
                if len(pp) > 8:
                    pp = _resample_loop(pp, 720)
                    base_pts = _smooth_loop(pp, 3)
            if base_pts is None:
                base_pts = _ellipse_pts(cx, cy,
                                        (bx1 - bx0) * 0.5 + ring_r,
                                        (by1 - by0) * 0.5 + ring_r, 720)

            def _dist_at(x, y, _d=sdf, _x=gx0, _y=gy0, _r=res):
                fx = (x - _x) / _r
                fy = (y - _y) / _r
                ix = int(math.floor(fx))
                iy = int(math.floor(fy))
                tx = fx - ix
                ty = fy - iy
                h, w = _d.shape
                ix0 = 0 if ix < 0 else (w - 1 if ix >= w else ix)
                iy0 = 0 if iy < 0 else (h - 1 if iy >= h else iy)
                ix1 = min(ix0 + 1, w - 1)
                iy1 = min(iy0 + 1, h - 1)
                a = _d[iy0, ix0] * (1.0 - tx) + _d[iy0, ix1] * tx
                b = _d[iy1, ix0] * (1.0 - tx) + _d[iy1, ix1] * tx
                return float(a * (1.0 - ty) + b * ty)

            zl = bz0 - 0.005 + extr * 0.5
            for txt, side in texts:
                me_l = _label_mesh_on_loop(
                    base_pts, txt, h, extr, font, margin, ring_r, side,
                    True, gap=gap, dist_fn=_dist_at)
                if me_l is None:
                    continue
                name = "Label_%s_%s" % (txt.replace(" ", "_")[:16], obj.name)
                old_l = bpy.data.objects.get(name)
                if old_l is not None:
                    bpy.data.objects.remove(old_l, do_unlink=True)
                lo = bpy.data.objects.new(name, me_l)
                context.scene.collection.objects.link(lo)
                lo.location = (0.0, 0.0, zl)

        self.report({'INFO'},
                    "Подложка %s: верх %.1f, низ %.1f, уступ %.1f%s"
                    % (plate_name, top_th, bot_th, ins,
                       ", надпись" if s.backing_label else ""))
        return {'FINISHED'}


def _dim_font():
    """Montserrat Alternates из системных шрифтов (или Montserrat)."""
    import os
    names = (
        "MontserratAlternates-ExtraBold.ttf",
        "MontserratAlternates-Bold.ttf",
        "MontserratAlternates-Medium.ttf",
        "Montserrat-SemiBold.ttf",
        "Montserrat-Bold.ttf",
        "Montserrat-Regular.ttf",
    )
    roots = []
    la = os.environ.get("LOCALAPPDATA")
    if la:
        roots.append(os.path.join(la, "Microsoft", "Windows", "Fonts"))
    roots.append(os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))
    for root in roots:
        for nm in names:
            p = os.path.join(root, nm)
            if not os.path.isfile(p):
                continue
            font = bpy.data.fonts.get(nm)
            if font is None:
                try:
                    font = bpy.data.fonts.load(p)
                except Exception:
                    continue
            return font
    return None


def _label_color(ob):
    """Цвет подписи: цвет объекта, иначе цвет материала, иначе оранжевый."""
    try:
        c = tuple(ob.color)
        if len(c) >= 3 and max(c[0], c[1], c[2]) < 0.98:
            return (float(c[0]), float(c[1]), float(c[2]), 1.0)
    except Exception:
        pass
    mat = ob.active_material
    if mat is not None:
        try:
            c = tuple(mat.diffuse_color)
            if len(c) >= 3 and max(c[0], c[1], c[2]) < 0.98:
                return (float(c[0]), float(c[1]), float(c[2]), 1.0)
        except Exception:
            pass
        try:
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            if bsdf is not None:
                c = tuple(bsdf.inputs["Base Color"].default_value)
                if len(c) >= 3 and max(c[0], c[1], c[2]) < 0.98:
                    return (float(c[0]), float(c[1]), float(c[2]), 1.0)
        except Exception:
            pass
    return (1.0, 0.38, 0.0, 1.0)


def _size_label_material(ob, color):
    name = "SizeMat_%s" % ob.name
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
    mat.diffuse_color = color
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = color
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = color
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = 2.0
    return mat


AXIS_BLUE = (0.00, 0.20, 1.00, 1.0)
AXIS_RED = (1.00, 0.00, 0.00, 1.0)
AXIS_GREEN = (0.00, 0.90, 0.05, 1.0)


def _axis_material(name, color):
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
    mat.diffuse_color = color
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = color
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = color
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = 2.0
    return mat


def _axis_text(ob, name, body, loc, color, mat, size, font,
               align_x='CENTER', align_y='BOTTOM', rot=None):
    old = bpy.data.objects.get(name)
    if old is not None:
        bpy.data.objects.remove(old, do_unlink=True)
    cu = bpy.data.curves.new(name, 'FONT')
    cu.body = body
    cu.size = size
    if font is not None:
        cu.font = font
    cu.align_x = align_x
    cu.align_y = align_y
    cu.materials.append(mat)
    txt = bpy.data.objects.new(name, cu)
    txt.color = color
    txt.location = loc
    if rot is not None:
        txt.rotation_euler = rot
    bpy.context.scene.collection.objects.link(txt)
    txt.parent = ob
    txt.matrix_parent_inverse = ob.matrix_world.inverted()
    return txt


def _axis_curve(ob, name, segments, mat, size):
    old = bpy.data.objects.get(name)
    if old is not None:
        bpy.data.objects.remove(old, do_unlink=True)
    cu = bpy.data.curves.new(name, 'CURVE')
    cu.dimensions = '3D'
    cu.bevel_depth = max(0.01, size * 0.25)
    cu.bevel_resolution = 1
    cu.resolution_u = 1
    for pts in segments:
        if len(pts) < 2:
            continue
        sp = cu.splines.new('POLY')
        sp.points.add(len(pts) - 1)
        for i, (x, y, z) in enumerate(pts):
            sp.points[i].co = (float(x), float(y), float(z), 1.0)
    cu.materials.append(mat)
    obj = bpy.data.objects.new(name, cu)
    bpy.context.scene.collection.objects.link(obj)
    obj.parent = ob
    obj.matrix_parent_inverse = ob.matrix_world.inverted()
    return obj


def _axis_bar(ob, name, center, size_vec, mat):
    """Прямоугольный брусок размерной линии (как в эталонном STL)."""
    old = bpy.data.objects.get(name)
    if old is not None:
        bpy.data.objects.remove(old, do_unlink=True)
    bm = bmesh.new()
    try:
        bmesh.ops.create_cube(bm, size=1.0)
        sx, sy, sz = size_vec
        for v in bm.verts:
            v.co.x *= sx
            v.co.y *= sy
            v.co.z *= sz
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
    finally:
        bm.free()
    obj = bpy.data.objects.new(name, me)
    obj.location = center
    try:
        obj.color = tuple(mat.diffuse_color)
    except Exception:
        pass
    me.materials.append(mat)
    bpy.context.scene.collection.objects.link(obj)
    obj.parent = ob
    obj.matrix_parent_inverse = ob.matrix_world.inverted()
    return obj


def _remove_dim_objects(ob):
    for nm in ("Size_%s" % ob.name, "Size_%s_W" % ob.name,
               "Size_%s_H" % ob.name, "Size_%s_D" % ob.name,
               "Size_%s_V" % ob.name,
               "SizeAxisX_%s" % ob.name, "SizeAxisY_%s" % ob.name,
               "SizeAxisZ_%s" % ob.name):
        old = bpy.data.objects.get(nm)
        if old is not None:
            bpy.data.objects.remove(old, do_unlink=True)


def _dim_volume_num(value):
    try:
        value = float(value)
    except Exception:
        return "?"
    digits = 2 if abs(value) < 10.0 else 1
    return ("%." + str(digits) + "f") % value


def _dim_mesh_volume_ml(ob, cache, context):
    """Объём геометрии в мл (1 ед. Blender = 1 мм) с учётом scale и модификаторов."""
    key = ob.name
    if key in cache:
        return cache[key]
    value = None
    ev = None
    try:
        if ob.modifiers:
            ev = ob.evaluated_get(context.evaluated_depsgraph_get())
            me = ev.to_mesh()
        else:
            me = ob.data
        if me is not None and len(me.vertices) >= 4:
            me.calc_loop_triangles()
            m = len(me.loop_triangles)
            if m:
                n = len(me.vertices)
                co = np.empty(n * 3, dtype=np.float32)
                me.vertices.foreach_get("co", co)
                co = co.reshape(-1, 3)
                tri_idx = np.empty(m * 3, dtype=np.int32)
                me.loop_triangles.foreach_get("vertices", tri_idx)
                total = 0.0
                step = 300000
                for start in range(0, m, step):
                    end = min(m, start + step)
                    tri = tri_idx[start * 3:end * 3].reshape(-1, 3)
                    a = co[tri[:, 0]].astype(np.float64)
                    b = co[tri[:, 1]].astype(np.float64)
                    c = co[tri[:, 2]].astype(np.float64)
                    total += float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum())
                det = abs(float(ob.matrix_world.to_3x3().determinant()))
                if det > 1e-15:
                    value = abs(total / 6.0) * det / 1000.0
    except Exception:
        value = None
    finally:
        if ev is not None:
            try:
                ev.to_mesh_clear()
            except Exception:
                pass
    cache[key] = value
    return value


def _dim_outer_volume_ml(ob, material_ml, cache, context):
    """Найти в сцене сплошную внешнюю копию полой модели по габаритам."""
    if material_ml is None:
        return None
    try:
        dims = ob.dimensions
        tol_xy = max(0.5, max(dims.x, dims.y) * 0.01)
        z_margin = max(5.0, dims.z * 0.15)
        best = None
        for other in context.scene.objects:
            if other is ob or other.type != 'MESH':
                continue
            if other.name.startswith(("Size_", "SizeAxis")):
                continue
            od = other.dimensions
            if abs(od.x - dims.x) > tol_xy or abs(od.y - dims.y) > tol_xy:
                continue
            if od.z < dims.z - 0.05 or od.z > dims.z + z_margin:
                continue
            v = _dim_mesh_volume_ml(other, cache, context)
            if v is None:
                continue
            if v > material_ml + max(1.0, material_ml * 0.10):
                if best is None or v < best:
                    best = v
        return best
    except Exception:
        return None


def _dim_volume_info(ob, s, cache, context):
    material = _dim_mesh_volume_ml(ob, cache, context)
    if material is None or not math.isfinite(material) or material <= 0.0:
        return None
    outer = _dim_outer_volume_ml(ob, material, cache, context)
    cavity = outer is not None
    capacity = (outer - material) if cavity else material
    if capacity <= 0.0 or not math.isfinite(capacity):
        return None
    try:
        wax_density = float(getattr(s, "dim_wax_density", 0.90))
        gypsum_density = float(getattr(s, "dim_gypsum_density", 1.30))
        gypsum_percent = max(0.0, float(getattr(s, "dim_gypsum_percent", 62.5)))
        water_percent = max(0.0, float(getattr(s, "dim_water_percent", 37.5)))
        water_ratio = (water_percent / gypsum_percent
                       if gypsum_percent > 1e-9 else 0.0)
    except Exception:
        wax_density, gypsum_density, water_ratio = 0.90, 1.30, 0.60
    wax_g = capacity * wax_density
    gypsum_g = capacity * gypsum_density / (1.0 + water_ratio)
    water_ml = gypsum_g * water_ratio
    return {"capacity_ml": capacity, "cavity": cavity,
            "wax_g": wax_g, "gypsum_g": gypsum_g, "water_ml": water_ml}


def _dim_volume_lines(info):
    if not info:
        return []
    vol = _dim_volume_num(info["capacity_ml"])
    title = "Объём полости" if info["cavity"] else "Объём"
    return [title + ": " + vol + " мл",
            "Воск: " + vol + " мл ≈ " + _dim_volume_num(info["wax_g"]) + " г",
            "Гипс: " + _dim_volume_num(info["gypsum_g"]) + " г + вода "
            + _dim_volume_num(info["water_ml"]) + " мл"]


_DIMENSION_LINES_ENABLED = False


class DRAFT_OT_dimensions(Operator):
    bl_idname = "draft.dimensions"
    bl_label = "Подписать размеры"
    bl_description = ("Создать текстовые подписи Ш/Г/В рядом с моделями. "
                      "1 единица Blender = 1 мм. При включённой галочке — объём, "
                      "воск и гипс.")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        s = _settings(context)
        objs = [o for o in context.selected_objects if o.type == 'MESH']
        if not objs and context.active_object and \
                context.active_object.type == 'MESH':
            objs = [context.active_object]
        if s.dim_ignore_key:
            objs = [o for o in objs if not o.name.startswith("Key_")]
        if not objs:
            self.report({'ERROR'}, "Выделите меш-модели")
            return {'CANCELLED'}
        size = float(s.dim_text_size)

        font = _dim_font()
        made = 0
        vol_cache = {}
        for ob in objs:
            x0, x1, y0, y1, z0, z1 = _obb_world(ob)
            dx = int(math.ceil(round(x1 - x0, 4)))
            dy = int(math.ceil(round(y1 - y0, 4)))
            zlo, zhi = z0, z1
            if s.dim_ignore_key:
                key = bpy.data.objects.get("Key_%s" % ob.name)
                kz0 = kz1 = None
                if key is not None and key.type == 'MESH':
                    try:
                        _kx0, _kx1, _ky0, _ky1, kz0, kz1 = _obb_world(key)
                        zlo = min(zlo, kz0)
                        zhi = max(zhi, kz1)
                    except Exception:
                        kz0 = kz1 = None
                rise = float(ob.get("draft_key_rise", 0.0))
                if rise <= 0.0 and kz0 is not None:
                    # старый ключ без лога: внешний выступ по габаритам
                    rise = max(0.0, z0 - kz0, kz1 - z1)
                dz_f = max(0.0, zhi - zlo - rise)
                dz = max(0, int(math.ceil(round(dz_f, 4))))
            else:
                dz_f = max(0.0, z1 - z0)
                dz = int(math.ceil(round(dz_f, 4)))
            vol_info = (_dim_volume_info(ob, s, vol_cache, context)
                        if s.dim_volumes else None)
            if _DIMENSION_LINES_ENABLED and s.dim_axes:
                _remove_dim_objects(ob)
                # Габарит в мировых осях: ширина X, высота Y, глубина Z.
                x0w, x1w, y0w, y1w, z0w, z1w = _obb_world(ob)
                dx = max(0.0, x1w - x0w)
                dy = max(0.0, y1w - y0w)
                dz = max(0.0, z1w - z0w)
                if s.dim_ignore_key:
                    dy = max(0.0, dy - float(ob.get("draft_key_rise", 0.0)))
                dx_i = max(0, int(math.ceil(round(dx, 4))))
                dy_i = max(0, int(math.ceil(round(dy, 4))))
                dz_i = max(0, int(math.ceil(round(dz, 4))))
                mred = _axis_material("Brekka_AxisRed", AXIS_RED)
                mgreen = _axis_material("Brekka_AxisGreen", AXIS_GREEN)
                mblue = _axis_material("Brekka_AxisBlue", AXIS_BLUE)
                t = max(0.8, size * 0.14)
                gap_y = size * 0.55
                gap_x = size * 0.21
                zbar = z0w + t * 0.55
                ybar = y0w - gap_y
                xbar = x0w - gap_x
                # ширина — красный брусок вдоль X
                _axis_bar(ob, "SizeAxisX_%s" % ob.name,
                          ((x0w + x1w) * 0.5, ybar, zbar),
                          (dx, t, t), mred)
                # высота — зелёный брусок вдоль Y
                _axis_bar(ob, "SizeAxisY_%s" % ob.name,
                          (xbar, (y0w + y1w) * 0.5, zbar),
                          (t, dy, t), mgreen)
                # глубина — синий брусок вдоль Z
                _axis_bar(ob, "SizeAxisZ_%s" % ob.name,
                          (xbar, ybar, (z0w + z1w) * 0.5),
                          (t, t, dz), mblue)
                # подписи — плоско, у своих линий
                _axis_text(ob, "Size_%s_W" % ob.name,
                           "Ш: %d мм" % dx_i,
                           ((x0w + x1w) * 0.5, ybar - size * 0.55, zbar),
                           AXIS_RED, mred, size, font,
                           align_x='CENTER', align_y='CENTER', rot=None)
                _axis_text(ob, "Size_%s_H" % ob.name,
                           "В: %d мм" % dy_i,
                           (xbar - size * 0.75, (y0w + y1w) * 0.5, zbar),
                           AXIS_GREEN, mgreen, size, font,
                           align_x='CENTER', align_y='CENTER',
                           rot=(0.0, 0.0, math.radians(90.0)))
                body_d = "Г: %d мм" % dz_i
                text_d_len = len(body_d) * size * 0.55
                if text_d_len <= dz * 0.95:
                    # помещается вдоль синей линии Z — ставим вдоль неё
                    _axis_text(ob, "Size_%s_D" % ob.name,
                               body_d,
                               (xbar - size * 0.55, ybar,
                                (z0w + z1w) * 0.5),
                               AXIS_BLUE, mblue, size, font,
                               align_x='CENTER', align_y='CENTER',
                               rot=Matrix(((0.0, 1.0, 0.0),
                                           (0.0, 0.0, 1.0),
                                           (1.0, 0.0, 0.0))).to_euler())
                else:
                    # не помещается — горизонтально в левом нижнем углу
                    _axis_text(ob, "Size_%s_D" % ob.name,
                               body_d,
                               (xbar - size * 0.90, ybar - size * 0.90,
                                z0w - t * 0.2),
                               AXIS_BLUE, mblue, size, font,
                               align_x='CENTER', align_y='CENTER', rot=None)
                if vol_info:
                    _axis_text(ob, "Size_%s_V" % ob.name,
                               "\n".join(_dim_volume_lines(vol_info)),
                               ((x0w + x1w) * 0.5, ybar - size * 1.9, zbar),
                               AXIS_BLUE, mblue, size * 0.85, font,
                               align_x='CENTER', align_y='TOP', rot=None)
                made += 1
                continue
            color = _label_color(ob)
            mat = _size_label_material(ob, color)
            _remove_dim_objects(ob)
            name = "Size_%s" % ob.name
            cu = bpy.data.curves.new(name, 'FONT')
            body = "Ш: %d мм\nГ: %d мм\nВ: %d мм" % (dx, dy, dz)
            if vol_info:
                body += "\n" + "\n".join(_dim_volume_lines(vol_info))
            cu.body = body
            cu.size = size
            if font is not None:
                cu.font = font
            cu.align_x = 'CENTER'
            cu.align_y = 'BOTTOM'
            cu.materials.append(mat)
            txt = bpy.data.objects.new(name, cu)
            txt.color = color
            txt.location = ((x0 + x1) * 0.5, y1 + size * 1.1 + 1.0, z0 + 0.02)
            context.scene.collection.objects.link(txt)
            txt.parent = ob
            txt.matrix_parent_inverse = ob.matrix_world.inverted()
            made += 1
        self.report({'INFO'}, "Подписано моделей: %d" % made)
        return {'FINISHED'}


def _boundary_loops_any(objs):
    loops = [(pts, True) for pts in _boundary_loops_mesh(
        [o for o in objs if o.type == 'MESH'])]
    for o in objs:
        if o.type != 'CURVE':
            continue
        for sp in o.data.splines:
            if sp.type == 'POLY':
                pts = [o.matrix_world @ p.co.xyz for p in sp.points]
            elif sp.type == 'BEZIER':
                bp = sp.bezier_points
                n = len(bp)
                if n < 2:
                    continue
                pts = []
                segs = n if sp.use_cyclic_u else n - 1
                for i in range(segs):
                    a = bp[i]
                    b = bp[(i + 1) % n]
                    p0 = o.matrix_world @ a.co
                    p1 = o.matrix_world @ a.handle_right
                    p2 = o.matrix_world @ b.handle_left
                    p3 = o.matrix_world @ b.co
                    steps = 10
                    for k in range(steps):
                        t = k / float(steps)
                        mt = 1.0 - t
                        pts.append(mt * mt * mt * p0 +
                                   3.0 * mt * mt * t * p1 +
                                   3.0 * mt * t * t * p2 +
                                   t * t * t * p3)
                if not sp.use_cyclic_u:
                    pts.append(o.matrix_world @ bp[-1].co)
            else:
                pts = [o.matrix_world @ p.co for p in sp.bezier_points]
            if len(pts) > 3:
                loops.append((pts, bool(sp.use_cyclic_u)))
    return loops


def _boundary_loops_mesh(objs):
    """Замкнутые границы (рёбра с одной гранью) в мировых координатах."""
    loops = []
    for ob in objs:
        me = ob.data
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.verts.ensure_lookup_table()
        edges = [e for e in bm.edges if len(e.link_faces) <= 1]
        if not edges:
            bm.free()
            continue
        adj = {}
        for e in edges:
            a, b = e.verts[0].index, e.verts[1].index
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
        used = set()
        for e in edges:
            a, b = e.verts[0].index, e.verts[1].index
            if (a, b) in used:
                continue
            loop = [a, b]
            used.add((a, b))
            used.add((b, a))
            prev, cur = a, b
            while True:
                nxt = None
                for c in adj.get(cur, ()):
                    if c != prev and (cur, c) not in used:
                        nxt = c
                        break
                if nxt is None:
                    break
                used.add((cur, nxt))
                used.add((nxt, cur))
                loop.append(nxt)
                prev, cur = cur, nxt
                if cur == a:
                    break
            if len(loop) > 3:
                if loop[-1] == loop[0]:
                    loop = loop[:-1]
                pts = [ob.matrix_world @ bm.verts[i].co for i in loop]
                loops.append(pts)
        bm.free()
    return loops




# Montserrat / Poiret One outline glyphs (uppercase subset), SIL OFL 1.1.
# Montserrat: Copyright 2024 The Montserrat.Git Project Authors.
# Poiret One: Copyright 2011 Denis Masharov.
# Licenses: OFL_Montserrat.txt, OFL_PoiretOne.txt (https://openfontlicense.org)
MONTSERRAT_FONT = {
    '!': (2.23, [[(0.87, 1.8), (0.75, 6.0), (1.47, 6.0), (1.35, 1.8), (0.87, 1.8)], [(1.11, -0.04), (1.05, -0.04), (0.99, -0.03), (0.94, -0.01), (0.89, 0.02), (0.84, 0.05), (0.79, 0.09), (0.75, 0.14), (0.72, 0.18), (0.69, 0.23), (0.67, 0.29), (0.66, 0.34), (0.66, 0.4), (0.66, 0.46), (0.67, 0.52), (0.69, 0.58), (0.72, 0.63), (0.75, 0.67), (0.79, 0.72), (0.84, 0.75), (0.89, 0.78), (0.94, 0.81), (0.99, 0.83), (1.05, 0.84), (1.11, 0.84), (1.18, 0.84), (1.24, 0.83), (1.29, 0.81), (1.34, 0.78), (1.39, 0.75), (1.44, 0.72), (1.47, 0.67), (1.5, 0.63), (1.53, 0.58), (1.55, 0.52), (1.56, 0.46), (1.56, 0.4), (1.56, 0.34), (1.55, 0.29), (1.53, 0.23), (1.5, 0.18), (1.47, 0.14), (1.44, 0.09), (1.39, 0.05), (1.34, 0.02), (1.29, -0.01), (1.24, -0.03), (1.18, -0.04), (1.11, -0.04)]]),

    '"': (3.2, [[(0.63, 3.74), (0.59, 6.0), (1.13, 6.0), (1.09, 3.74), (0.63, 3.74)], [(2.1, 3.74), (2.06, 6.0), (2.6, 6.0), (2.55, 3.74), (2.1, 3.74)]]),

    '#': (5.97, [[(1.27, 0.0), (2.01, 6.0), (2.48, 6.0), (1.73, 0.0), (1.27, 0.0)], [(0.25, 1.63), (0.25, 2.1), (5.43, 2.1), (5.43, 1.63), (0.25, 1.63)], [(3.5, 0.0), (4.23, 6.0), (4.7, 6.0), (3.96, 0.0), (3.5, 0.0)], [(0.52, 3.9), (0.52, 4.37), (5.71, 4.37), (5.71, 3.9), (0.52, 3.9)]]),

    '%': (7.11, [[(1.25, 0.0), (5.35, 6.0), (5.85, 6.0), (1.76, 0.0), (1.25, 0.0)], [(1.71, 2.79), (1.58, 2.79), (1.46, 2.81), (1.33, 2.84), (1.22, 2.88), (1.11, 2.93), (1.0, 2.99), (0.9, 3.06), (0.81, 3.14), (0.73, 3.23), (0.65, 3.33), (0.59, 3.44), (0.53, 3.56), (0.48, 3.68), (0.43, 3.82), (0.4, 3.96), (0.38, 4.1), (0.36, 4.25), (0.36, 4.41), (0.36, 4.57), (0.38, 4.73), (0.4, 4.87), (0.43, 5.01), (0.48, 5.15), (0.53, 5.27), (0.59, 5.39), (0.65, 5.5), (0.73, 5.6), (0.81, 5.69), (0.9, 5.77), (1.0, 5.84), (1.11, 5.9), (1.22, 5.95), (1.33, 5.99), (1.46, 6.02), (1.58, 6.04), (1.71, 6.04), (1.85, 6.04), (1.97, 6.02), (2.09, 5.99), (2.21, 5.95), (2.32, 5.9), (2.42, 5.84), (2.52, 5.77), (2.61, 5.69), (2.69, 5.6), (2.77, 5.5), (2.84, 5.39), (2.9, 5.28), (2.95, 5.15), (2.99, 5.02), (3.03, 4.88), (3.05, 4.73), (3.06, 4.58), (3.07, 4.41), (3.06, 4.25), (3.05, 4.1), (3.03, 3.96), (2.99, 3.82), (2.95, 3.68), (2.9, 3.56), (2.84, 3.44), (2.77, 3.33), (2.69, 3.23), (2.61, 3.14), (2.52, 3.06), (2.42, 2.99), (2.32, 2.93), (2.21, 2.88), (2.09, 2.84), (1.97, 2.81), (1.85, 2.79), (1.71, 2.79)], [(1.71, 3.17), (1.85, 3.18), (1.98, 3.21), (2.09, 3.25), (2.2, 3.32), (2.3, 3.4), (2.39, 3.5), (2.46, 3.62), (2.53, 3.75), (2.58, 3.89), (2.61, 4.05), (2.63, 4.23), (2.64, 4.41), (2.63, 4.6), (2.61, 4.77), (2.58, 4.93), (2.53, 5.08), (2.46, 5.21), (2.39, 5.33), (2.3, 5.43), (2.2, 5.51), (2.09, 5.57), (1.98, 5.62), (1.85, 5.65), (1.71, 5.66), (1.58, 5.65), (1.45, 5.62), (1.33, 5.57), (1.22, 5.51), (1.12, 5.43), (1.04, 5.33), (0.96, 5.21), (0.9, 5.08), (0.85, 4.93), (0.82, 4.77), (0.8, 4.6), (0.79, 4.41), (0.8, 4.23), (0.82, 4.05), (0.85, 3.89), (0.9, 3.75), (0.96, 3.62), (1.04, 3.5), (1.12, 3.4), (1.22, 3.32), (1.33, 3.25), (1.45, 3.21), (1.58, 3.18), (1.71, 3.17)], [(5.39, -0.04), (5.26, -0.04), (5.14, -0.02), (5.02, 0.01), (4.9, 0.05), (4.79, 0.1), (4.69, 0.16), (4.59, 0.23), (4.5, 0.31), (4.41, 0.4), (4.34, 0.5), (4.27, 0.61), (4.21, 0.73), (4.16, 0.85), (4.11, 0.99), (4.08, 1.13), (4.06, 1.27), (4.04, 1.43), (4.04, 1.59), (4.04, 1.75), (4.06, 1.9), (4.08, 2.04), (4.11, 2.18), (4.16, 2.32), (4.21, 2.44), (4.27, 2.56), (4.34, 2.67), (4.41, 2.77), (4.5, 2.86), (4.59, 2.94), (4.69, 3.01), (4.79, 3.07), (4.9, 3.12), (5.02, 3.16), (5.14, 3.19), (5.26, 3.21), (5.39, 3.21), (5.53, 3.21), (5.65, 3.19), (5.78, 3.16), (5.89, 3.12), (6.0, 3.07), (6.11, 3.01), (6.2, 2.94), (6.29, 2.86), (6.38, 2.77), (6.45, 2.67), (6.52, 2.56), (6.58, 2.44), (6.63, 2.32), (6.67, 2.18), (6.7, 2.04), (6.73, 1.9), (6.74, 1.75), (6.75, 1.59), (6.74, 1.43), (6.73, 1.27), (6.7, 1.13), (6.67, 0.99), (6.63, 0.85), (6.58, 0.73), (6.52, 0.61), (6.45, 0.5), (6.38, 0.4), (6.29, 0.31), (6.2, 0.23), (6.11, 0.16), (6.0, 0.1), (5.89, 0.05), (5.78, 0.01), (5.65, -0.02), (5.53, -0.04), (5.39, -0.04)], [(5.39, 0.34), (5.53, 0.35), (5.65, 0.38), (5.77, 0.43), (5.88, 0.49), (5.98, 0.57), (6.06, 0.67), (6.14, 0.79), (6.2, 0.92), (6.25, 1.07), (6.29, 1.23), (6.31, 1.4), (6.32, 1.59), (6.31, 1.77), (6.29, 1.95), (6.25, 2.11), (6.2, 2.25), (6.14, 2.38), (6.06, 2.5), (5.98, 2.6), (5.88, 2.68), (5.77, 2.75), (5.65, 2.79), (5.53, 2.82), (5.39, 2.83), (5.26, 2.82), (5.13, 2.79), (5.01, 2.75), (4.91, 2.68), (4.81, 2.6), (4.72, 2.5), (4.64, 2.38), (4.58, 2.25), (4.53, 2.11), (4.49, 1.95), (4.47, 1.77), (4.47, 1.59), (4.47, 1.4), (4.49, 1.23), (4.53, 1.07), (4.58, 0.92), (4.64, 0.79), (4.72, 0.67), (4.81, 0.57), (4.91, 0.49), (5.01, 0.43), (5.13, 0.38), (5.26, 0.35), (5.39, 0.34)]]),

    '&': (5.73, [[(5.27, -0.09), (1.96, 3.31), (1.87, 3.41), (1.78, 3.51), (1.69, 3.61), (1.62, 3.7), (1.55, 3.78), (1.49, 3.86), (1.43, 3.94), (1.38, 4.02), (1.34, 4.09), (1.3, 4.17), (1.27, 4.24), (1.24, 4.31), (1.22, 4.38), (1.2, 4.46), (1.19, 4.53), (1.18, 4.61), (1.18, 4.69), (1.17, 4.77), (1.18, 4.89), (1.19, 5.01), (1.22, 5.13), (1.26, 5.24), (1.3, 5.34), (1.36, 5.44), (1.42, 5.53), (1.5, 5.62), (1.58, 5.69), (1.67, 5.76), (1.78, 5.83), (1.89, 5.88), (2.0, 5.93), (2.13, 5.97), (2.26, 6.0), (2.4, 6.03), (2.54, 6.04), (2.69, 6.04), (2.83, 6.04), (2.96, 6.03), (3.08, 6.01), (3.2, 5.98), (3.32, 5.94), (3.42, 5.9), (3.52, 5.85), (3.62, 5.79), (3.7, 5.73), (3.78, 5.66), (3.85, 5.58), (3.91, 5.49), (3.97, 5.4), (4.01, 5.3), (4.04, 5.2), (4.07, 5.09), (4.08, 4.97), (4.09, 4.85), (4.08, 4.74), (4.07, 4.64), (4.05, 4.54), (4.02, 4.44), (3.98, 4.34), (3.93, 4.24), (3.87, 4.15), (3.8, 4.06), (3.72, 3.96), (3.63, 3.87), (3.53, 3.78), (3.41, 3.69), (3.28, 3.6), (3.14, 3.5), (2.99, 3.4), (2.82, 3.3), (2.63, 3.2), (2.43, 3.09), (2.26, 2.99), (2.1, 2.89), (1.95, 2.8), (1.82, 2.71), (1.69, 2.62), (1.58, 2.54), (1.48, 2.45), (1.39, 2.37), (1.31, 2.29), (1.25, 2.21), (1.19, 2.13), (1.14, 2.05), (1.1, 1.97), (1.07, 1.89), (1.04, 1.81), (1.03, 1.72), (1.02, 1.63), (1.01, 1.53), (1.02, 1.43), (1.03, 1.33), (1.06, 1.23), (1.09, 1.14), (1.14, 1.05), (1.2, 0.96), (1.26, 0.89), (1.33, 0.81), (1.42, 0.75), (1.51, 0.69), (1.6, 0.63), (1.71, 0.59), (1.82, 0.55), (1.94, 0.51), (2.06, 0.49), (2.19, 0.47), (2.33, 0.46), (2.47, 0.45), (2.67, 0.46), (2.85, 0.48), (3.04, 0.52), (3.21, 0.56), (3.38, 0.63), (3.54, 0.7), (3.69, 0.79), (3.84, 0.9), (3.97, 1.02), (4.1, 1.15), (4.22, 1.3), (4.33, 1.46), (4.44, 1.63), (4.53, 1.82), (4.61, 2.03), (4.68, 2.25), (4.75, 2.48), (4.8, 2.73), (5.29, 2.57), (5.23, 2.29), (5.15, 2.03), (5.07, 1.78), (4.97, 1.55), (4.86, 1.33), (4.73, 1.13), (4.59, 0.95), (4.45, 0.77), (4.29, 0.62), (4.12, 0.48), (3.94, 0.36), (3.75, 0.25), (3.56, 0.16), (3.35, 0.08), (3.13, 0.02), (2.91, -0.02), (2.68, -0.04), (2.43, -0.05), (2.24, -0.05), (2.06, -0.03), (1.88, -0.0), (1.71, 0.03), (1.55, 0.08), (1.4, 0.14), (1.25, 0.21), (1.12, 0.29), (0.99, 0.37), (0.88, 0.47), (0.77, 0.57), (0.68, 0.68), (0.6, 0.79), (0.54, 0.92), (0.49, 1.05), (0.45, 1.18), (0.43, 1.33), (0.42, 1.47), (0.42, 1.6), (0.44, 1.72), (0.46, 1.84), (0.5, 1.96), (0.54, 2.07), (0.59, 2.18), (0.65, 2.29), (0.73, 2.39), (0.82, 2.5), (0.91, 2.61), (1.02, 2.71), (1.14, 2.82), (1.28, 2.92), (1.43, 3.03), (1.59, 3.14), (1.77, 3.25), (1.96, 3.36), (2.16, 3.47), (2.33, 3.57), (2.49, 3.66), (2.64, 3.75), (2.78, 3.84), (2.9, 3.91), (3.0, 3.99), (3.1, 4.06), (3.19, 4.13), (3.26, 4.2), (3.33, 4.27), (3.39, 4.34), (3.44, 4.41), (3.48, 4.48), (3.51, 4.55), (3.53, 4.62), (3.55, 4.69), (3.56, 4.77), (3.57, 4.84), (3.56, 4.95), (3.54, 5.05), (3.51, 5.15), (3.46, 5.23), (3.41, 5.31), (3.34, 5.38), (3.26, 5.45), (3.17, 5.5), (3.06, 5.54), (2.95, 5.57), (2.83, 5.58), (2.69, 5.59), (2.55, 5.58), (2.41, 5.56), (2.29, 5.53), (2.18, 5.49), (2.08, 5.43), (1.99, 5.36), (1.91, 5.28), (1.85, 5.2), (1.8, 5.1), (1.77, 5.0), (1.75, 4.89), (1.74, 4.77), (1.74, 4.71), (1.75, 4.66), (1.75, 4.6), (1.76, 4.54), (1.78, 4.49), (1.8, 4.43), (1.82, 4.38), (1.84, 4.32), (1.88, 4.26), (1.92, 4.2), (1.96, 4.14), (2.01, 4.07), (2.07, 4.0), (2.13, 3.93), (2.2, 3.85), (2.28, 3.76), (2.36, 3.67), (2.45, 3.57), (5.62, 0.31), (5.27, -0.09)]]),

    "'": (1.73, [[(0.63, 3.74), (0.59, 6.0), (1.13, 6.0), (1.09, 3.74), (0.63, 3.74)]]),

    '(': (2.82, [[(1.89, -1.66), (1.73, -1.4), (1.59, -1.12), (1.47, -0.82), (1.35, -0.51), (1.25, -0.19), (1.15, 0.14), (1.07, 0.49), (1.01, 0.84), (0.96, 1.21), (0.92, 1.58), (0.9, 1.96), (0.89, 2.35), (0.9, 2.74), (0.92, 3.12), (0.96, 3.49), (1.01, 3.86), (1.07, 4.22), (1.15, 4.56), (1.25, 4.9), (1.35, 5.22), (1.47, 5.53), (1.59, 5.82), (1.73, 6.1), (1.89, 6.36), (2.47, 6.36), (2.31, 6.06), (2.16, 5.76), (2.03, 5.45), (1.91, 5.14), (1.81, 4.81), (1.73, 4.49), (1.66, 4.15), (1.6, 3.81), (1.55, 3.46), (1.52, 3.1), (1.5, 2.73), (1.49, 2.35), (1.5, 1.97), (1.52, 1.6), (1.55, 1.24), (1.6, 0.89), (1.66, 0.54), (1.73, 0.21), (1.81, -0.12), (1.91, -0.44), (2.03, -0.75), (2.16, -1.06), (2.31, -1.37), (2.47, -1.66), (1.89, -1.66)]]),

    ')': (2.82, [[(0.34, -1.66), (0.51, -1.37), (0.65, -1.06), (0.79, -0.75), (0.9, -0.44), (1.01, -0.12), (1.09, 0.21), (1.16, 0.54), (1.22, 0.89), (1.27, 1.24), (1.3, 1.6), (1.32, 1.97), (1.33, 2.35), (1.32, 2.73), (1.3, 3.1), (1.27, 3.46), (1.22, 3.81), (1.16, 4.15), (1.09, 4.49), (1.01, 4.81), (0.9, 5.14), (0.79, 5.45), (0.65, 5.76), (0.51, 6.06), (0.34, 6.36), (0.93, 6.36), (1.08, 6.1), (1.23, 5.82), (1.36, 5.53), (1.47, 5.22), (1.58, 4.9), (1.67, 4.56), (1.75, 4.22), (1.81, 3.86), (1.86, 3.49), (1.9, 3.12), (1.92, 2.74), (1.93, 2.35), (1.92, 1.96), (1.9, 1.58), (1.86, 1.21), (1.81, 0.84), (1.75, 0.49), (1.67, 0.14), (1.58, -0.19), (1.47, -0.51), (1.36, -0.82), (1.23, -1.12), (1.08, -1.4), (0.93, -1.66), (0.34, -1.66)]]),

    '*': (3.31, [[(1.46, 3.26), (1.47, 4.57), (1.55, 4.53), (0.39, 3.85), (0.19, 4.21), (1.38, 4.88), (1.38, 4.74), (0.19, 5.41), (0.39, 5.77), (1.55, 5.09), (1.47, 5.05), (1.46, 6.36), (1.85, 6.36), (1.85, 5.05), (1.76, 5.09), (2.92, 5.77), (3.12, 5.41), (1.94, 4.74), (1.94, 4.88), (3.12, 4.21), (2.92, 3.85), (1.76, 4.53), (1.85, 4.57), (1.85, 3.26), (1.46, 3.26)]]),

    '+': (4.93, [[(2.19, 1.18), (2.19, 4.82), (2.73, 4.82), (2.73, 1.18), (2.19, 1.18)], [(0.6, 2.74), (0.6, 3.25), (4.33, 3.25), (4.33, 2.74), (0.6, 2.74)]]),

    ',': (1.82, [[(0.48, -1.25), (0.86, 0.33), (0.93, -0.03), (0.86, -0.03), (0.8, -0.02), (0.74, -0.0), (0.69, 0.02), (0.64, 0.06), (0.6, 0.09), (0.56, 0.14), (0.52, 0.19), (0.5, 0.24), (0.48, 0.3), (0.47, 0.36), (0.46, 0.43), (0.47, 0.5), (0.48, 0.56), (0.5, 0.61), (0.52, 0.67), (0.56, 0.72), (0.6, 0.76), (0.64, 0.8), (0.69, 0.83), (0.74, 0.86), (0.8, 0.88), (0.86, 0.89), (0.92, 0.89), (0.98, 0.89), (1.04, 0.88), (1.1, 0.86), (1.15, 0.83), (1.2, 0.8), (1.24, 0.75), (1.28, 0.71), (1.31, 0.66), (1.33, 0.6), (1.35, 0.55), (1.36, 0.49), (1.36, 0.43), (1.36, 0.41), (1.36, 0.38), (1.36, 0.36), (1.36, 0.34), (1.36, 0.31), (1.35, 0.29), (1.35, 0.27), (1.35, 0.24), (1.34, 0.22), (1.34, 0.19), (1.33, 0.17), (1.32, 0.14), (1.31, 0.11), (1.3, 0.08), (1.29, 0.04), (1.28, 0.01), (1.27, -0.03), (1.25, -0.07), (0.89, -1.25), (0.48, -1.25)]]),

    '-': (3.27, [[(0.51, 2.06), (0.51, 2.59), (2.76, 2.59), (2.76, 2.06), (0.51, 2.06)]]),

    '.': (1.82, [[(0.91, -0.04), (0.85, -0.04), (0.79, -0.03), (0.73, -0.01), (0.68, 0.02), (0.63, 0.05), (0.59, 0.09), (0.55, 0.14), (0.51, 0.19), (0.49, 0.25), (0.47, 0.3), (0.46, 0.36), (0.45, 0.43), (0.46, 0.5), (0.47, 0.56), (0.49, 0.61), (0.51, 0.67), (0.55, 0.72), (0.59, 0.76), (0.63, 0.8), (0.68, 0.83), (0.73, 0.86), (0.79, 0.88), (0.85, 0.89), (0.91, 0.89), (0.97, 0.89), (1.03, 0.88), (1.08, 0.86), (1.14, 0.83), (1.18, 0.8), (1.23, 0.76), (1.27, 0.72), (1.3, 0.67), (1.33, 0.61), (1.35, 0.56), (1.36, 0.5), (1.36, 0.43), (1.36, 0.36), (1.35, 0.3), (1.33, 0.25), (1.3, 0.19), (1.27, 0.14), (1.23, 0.09), (1.18, 0.05), (1.14, 0.02), (1.08, -0.01), (1.03, -0.03), (0.97, -0.04), (0.91, -0.04)]]),

    '/': (2.87, [[(-0.21, -0.86), (2.61, 7.22), (3.17, 7.22), (0.34, -0.86), (-0.21, -0.86)]]),

    '0': (5.67, [[(2.84, -0.05), (2.61, -0.04), (2.39, -0.01), (2.18, 0.04), (1.98, 0.11), (1.79, 0.2), (1.6, 0.31), (1.43, 0.44), (1.27, 0.59), (1.12, 0.76), (0.99, 0.94), (0.86, 1.14), (0.75, 1.36), (0.66, 1.59), (0.58, 1.84), (0.52, 2.11), (0.48, 2.39), (0.45, 2.69), (0.45, 3.0), (0.45, 3.31), (0.48, 3.61), (0.52, 3.89), (0.58, 4.16), (0.66, 4.41), (0.75, 4.64), (0.86, 4.86), (0.99, 5.06), (1.12, 5.24), (1.27, 5.41), (1.43, 5.56), (1.6, 5.69), (1.79, 5.8), (1.98, 5.89), (2.18, 5.96), (2.39, 6.01), (2.61, 6.04), (2.84, 6.05), (3.06, 6.04), (3.28, 6.01), (3.49, 5.96), (3.69, 5.89), (3.89, 5.8), (4.07, 5.69), (4.25, 5.56), (4.41, 5.41), (4.55, 5.24), (4.69, 5.06), (4.81, 4.86), (4.92, 4.64), (5.02, 4.41), (5.1, 4.16), (5.16, 3.89), (5.2, 3.61), (5.23, 3.31), (5.24, 3.0), (5.23, 2.69), (5.2, 2.39), (5.16, 2.11), (5.1, 1.84), (5.02, 1.59), (4.92, 1.36), (4.81, 1.14), (4.69, 0.94), (4.55, 0.76), (4.41, 0.59), (4.25, 0.44), (4.07, 0.31), (3.89, 0.2), (3.69, 0.11), (3.49, 0.04), (3.28, -0.01), (3.06, -0.04), (2.84, -0.05)], [(2.84, 0.51), (3.01, 0.52), (3.18, 0.55), (3.33, 0.59), (3.48, 0.64), (3.63, 0.71), (3.76, 0.8), (3.89, 0.9), (4.01, 1.02), (4.11, 1.16), (4.21, 1.3), (4.3, 1.46), (4.38, 1.64), (4.45, 1.83), (4.5, 2.04), (4.55, 2.26), (4.58, 2.49), (4.6, 2.74), (4.6, 3.0), (4.6, 3.26), (4.58, 3.51), (4.55, 3.74), (4.5, 3.96), (4.45, 4.17), (4.38, 4.36), (4.3, 4.54), (4.21, 4.7), (4.11, 4.85), (4.01, 4.98), (3.89, 5.1), (3.76, 5.2), (3.63, 5.29), (3.48, 5.36), (3.33, 5.41), (3.18, 5.45), (3.01, 5.48), (2.84, 5.49), (2.67, 5.48), (2.51, 5.45), (2.35, 5.41), (2.2, 5.36), (2.06, 5.29), (1.92, 5.2), (1.79, 5.1), (1.67, 4.98), (1.56, 4.85), (1.46, 4.7), (1.37, 4.54), (1.29, 4.36), (1.23, 4.17), (1.17, 3.96), (1.13, 3.74), (1.1, 3.51), (1.08, 3.26), (1.07, 3.0), (1.08, 2.74), (1.1, 2.49), (1.13, 2.26), (1.17, 2.04), (1.23, 1.83), (1.29, 1.64), (1.37, 1.46), (1.46, 1.3), (1.56, 1.16), (1.67, 1.02), (1.79, 0.9), (1.92, 0.8), (2.06, 0.71), (2.2, 0.64), (2.35, 0.59), (2.51, 0.55), (2.67, 0.52), (2.84, 0.51)]]),

    '1': (3.09, [[(1.49, 0.0), (1.49, 5.74), (1.77, 5.45), (0.08, 5.45), (0.08, 6.0), (2.11, 6.0), (2.11, 0.0), (1.49, 0.0)]]),

    '2': (4.87, [[(0.33, 0.0), (0.33, 0.44), (2.83, 2.88), (2.94, 2.99), (3.04, 3.09), (3.13, 3.19), (3.21, 3.29), (3.28, 3.38), (3.34, 3.47), (3.4, 3.55), (3.44, 3.63), (3.49, 3.71), (3.52, 3.79), (3.55, 3.87), (3.57, 3.94), (3.59, 4.02), (3.61, 4.09), (3.62, 4.16), (3.63, 4.23), (3.63, 4.3), (3.63, 4.36), (3.62, 4.53), (3.59, 4.69), (3.55, 4.83), (3.48, 4.96), (3.39, 5.08), (3.28, 5.19), (3.15, 5.28), (3.0, 5.35), (2.84, 5.41), (2.65, 5.45), (2.45, 5.48), (2.23, 5.49), (2.05, 5.48), (1.89, 5.47), (1.73, 5.45), (1.58, 5.41), (1.43, 5.37), (1.29, 5.32), (1.16, 5.26), (1.03, 5.19), (0.91, 5.12), (0.8, 5.03), (0.69, 4.93), (0.59, 4.82), (0.15, 5.19), (0.28, 5.33), (0.41, 5.45), (0.56, 5.56), (0.71, 5.66), (0.88, 5.75), (1.05, 5.83), (1.24, 5.9), (1.43, 5.95), (1.64, 6.0), (1.84, 6.03), (2.06, 6.05), (2.28, 6.05), (2.48, 6.05), (2.67, 6.03), (2.85, 6.0), (3.02, 5.97), (3.18, 5.92), (3.33, 5.86), (3.48, 5.79), (3.61, 5.71), (3.73, 5.62), (3.84, 5.52), (3.94, 5.42), (4.02, 5.3), (4.1, 5.17), (4.16, 5.04), (4.21, 4.9), (4.24, 4.75), (4.26, 4.59), (4.27, 4.43), (4.27, 4.33), (4.26, 4.24), (4.25, 4.14), (4.23, 4.05), (4.21, 3.95), (4.19, 3.86), (4.16, 3.76), (4.12, 3.67), (4.07, 3.57), (4.02, 3.47), (3.96, 3.36), (3.9, 3.26), (3.82, 3.15), (3.73, 3.04), (3.64, 2.93), (3.53, 2.81), (3.41, 2.68), (3.28, 2.55), (0.99, 0.31), (0.82, 0.55), (4.54, 0.55), (4.54, 0.0), (0.33, 0.0)]]),

    '3': (4.83, [[(2.24, -0.05), (2.02, -0.05), (1.81, -0.03), (1.6, 0.0), (1.4, 0.04), (1.2, 0.09), (1.01, 0.16), (0.82, 0.23), (0.65, 0.31), (0.49, 0.4), (0.34, 0.5), (0.2, 0.61), (0.08, 0.72), (0.38, 1.21), (0.48, 1.11), (0.59, 1.02), (0.72, 0.93), (0.86, 0.85), (1.0, 0.78), (1.16, 0.71), (1.33, 0.65), (1.5, 0.6), (1.68, 0.56), (1.86, 0.54), (2.05, 0.52), (2.24, 0.51), (2.48, 0.52), (2.7, 0.55), (2.9, 0.6), (3.08, 0.66), (3.24, 0.74), (3.38, 0.84), (3.5, 0.95), (3.6, 1.08), (3.68, 1.22), (3.74, 1.37), (3.77, 1.54), (3.78, 1.71), (3.77, 1.89), (3.74, 2.06), (3.68, 2.21), (3.61, 2.35), (3.51, 2.47), (3.39, 2.59), (3.25, 2.69), (3.08, 2.77), (2.89, 2.83), (2.67, 2.88), (2.43, 2.91), (2.16, 2.91), (1.73, 2.91), (1.73, 3.37), (3.58, 5.69), (3.67, 5.45), (0.33, 5.45), (0.33, 6.0), (4.18, 6.0), (4.18, 5.56), (2.33, 3.24), (2.03, 3.44), (2.26, 3.44), (2.61, 3.42), (2.92, 3.38), (3.21, 3.32), (3.46, 3.22), (3.68, 3.1), (3.88, 2.96), (4.04, 2.79), (4.18, 2.61), (4.28, 2.41), (4.35, 2.2), (4.4, 1.97), (4.41, 1.72), (4.41, 1.56), (4.39, 1.4), (4.35, 1.24), (4.31, 1.09), (4.25, 0.95), (4.17, 0.81), (4.09, 0.68), (3.99, 0.56), (3.87, 0.45), (3.75, 0.35), (3.6, 0.26), (3.45, 0.18), (3.28, 0.11), (3.1, 0.05), (2.9, 0.01), (2.7, -0.03), (2.47, -0.05), (2.24, -0.05)]]),

    '4': (5.67, [[(0.34, 1.58), (0.34, 2.02), (3.52, 6.0), (4.21, 6.0), (1.05, 2.02), (0.72, 2.13), (5.55, 2.13), (5.55, 1.58), (0.34, 1.58)], [(3.73, 0.0), (3.73, 1.58), (3.75, 2.13), (3.75, 3.51), (4.35, 3.51), (4.35, 0.0), (3.73, 0.0)]]),

    '5': (4.85, [[(2.34, -0.05), (2.13, -0.05), (1.92, -0.03), (1.71, 0.0), (1.51, 0.04), (1.31, 0.09), (1.11, 0.16), (0.93, 0.23), (0.75, 0.31), (0.59, 0.4), (0.44, 0.5), (0.31, 0.61), (0.19, 0.72), (0.49, 1.21), (0.59, 1.11), (0.7, 1.02), (0.82, 0.93), (0.96, 0.85), (1.11, 0.78), (1.26, 0.71), (1.43, 0.65), (1.6, 0.6), (1.78, 0.56), (1.96, 0.54), (2.14, 0.52), (2.33, 0.51), (2.58, 0.52), (2.8, 0.55), (3.0, 0.6), (3.19, 0.66), (3.35, 0.75), (3.49, 0.85), (3.61, 0.97), (3.71, 1.1), (3.79, 1.24), (3.85, 1.4), (3.88, 1.56), (3.89, 1.74), (3.89, 1.87), (3.87, 1.99), (3.85, 2.1), (3.81, 2.21), (3.76, 2.31), (3.71, 2.4), (3.64, 2.49), (3.56, 2.58), (3.46, 2.65), (3.35, 2.72), (3.22, 2.78), (3.09, 2.84), (2.93, 2.88), (2.76, 2.92), (2.57, 2.95), (2.36, 2.97), (2.13, 2.99), (1.89, 2.99), (0.61, 2.99), (0.92, 6.0), (4.2, 6.0), (4.2, 5.45), (1.17, 5.45), (1.48, 5.75), (1.22, 3.23), (0.9, 3.54), (2.02, 3.54), (2.32, 3.53), (2.59, 3.52), (2.84, 3.48), (3.07, 3.44), (3.29, 3.39), (3.48, 3.32), (3.65, 3.24), (3.81, 3.15), (3.95, 3.05), (4.08, 2.94), (4.18, 2.82), (4.27, 2.7), (4.35, 2.56), (4.41, 2.42), (4.46, 2.26), (4.49, 2.11), (4.51, 1.94), (4.52, 1.77), (4.51, 1.6), (4.49, 1.44), (4.46, 1.28), (4.41, 1.13), (4.35, 0.99), (4.28, 0.84), (4.19, 0.71), (4.09, 0.59), (3.98, 0.47), (3.85, 0.37), (3.71, 0.27), (3.56, 0.19), (3.39, 0.12), (3.21, 0.06), (3.01, 0.01), (2.8, -0.02), (2.58, -0.04), (2.34, -0.05)]]),

    '6': (5.22, [[(2.91, -0.05), (2.65, -0.04), (2.4, -0.01), (2.17, 0.04), (1.95, 0.11), (1.75, 0.2), (1.56, 0.3), (1.38, 0.43), (1.22, 0.58), (1.08, 0.74), (0.95, 0.92), (0.83, 1.12), (0.73, 1.33), (0.64, 1.56), (0.57, 1.81), (0.52, 2.07), (0.48, 2.35), (0.45, 2.64), (0.45, 2.95), (0.46, 3.28), (0.48, 3.59), (0.53, 3.89), (0.6, 4.16), (0.69, 4.42), (0.79, 4.66), (0.92, 4.88), (1.05, 5.08), (1.21, 5.26), (1.38, 5.43), (1.56, 5.57), (1.76, 5.7), (1.97, 5.81), (2.19, 5.9), (2.42, 5.96), (2.67, 6.01), (2.92, 6.04), (3.19, 6.05), (3.32, 6.05), (3.45, 6.04), (3.58, 6.03), (3.71, 6.02), (3.84, 6.0), (3.96, 5.97), (4.08, 5.95), (4.2, 5.91), (4.31, 5.87), (4.41, 5.83), (4.51, 5.78), (4.61, 5.73), (4.36, 5.23), (4.28, 5.28), (4.2, 5.32), (4.11, 5.36), (4.02, 5.39), (3.93, 5.42), (3.83, 5.45), (3.73, 5.47), (3.63, 5.48), (3.52, 5.5), (3.42, 5.5), (3.31, 5.51), (3.2, 5.51), (2.89, 5.49), (2.59, 5.44), (2.33, 5.36), (2.08, 5.24), (1.85, 5.08), (1.65, 4.89), (1.47, 4.67), (1.33, 4.42), (1.22, 4.12), (1.14, 3.8), (1.09, 3.44), (1.07, 3.05), (1.07, 2.99), (1.07, 2.92), (1.08, 2.84), (1.08, 2.76), (1.09, 2.67), (1.09, 2.58), (1.1, 2.49), (1.11, 2.4), (1.13, 2.31), (1.15, 2.21), (1.17, 2.12), (1.19, 2.03), (0.98, 2.19), (1.01, 2.34), (1.06, 2.48), (1.12, 2.61), (1.18, 2.73), (1.26, 2.84), (1.35, 2.95), (1.44, 3.05), (1.54, 3.14), (1.65, 3.23), (1.77, 3.3), (1.9, 3.37), (2.03, 3.43), (2.17, 3.48), (2.31, 3.52), (2.46, 3.55), (2.61, 3.57), (2.77, 3.59), (2.93, 3.59), (3.13, 3.59), (3.32, 3.57), (3.5, 3.54), (3.67, 3.49), (3.83, 3.44), (3.99, 3.37), (4.13, 3.29), (4.27, 3.2), (4.39, 3.1), (4.5, 2.99), (4.61, 2.87), (4.7, 2.74), (4.78, 2.6), (4.84, 2.46), (4.89, 2.3), (4.93, 2.14), (4.95, 1.97), (4.95, 1.79), (4.95, 1.61), (4.92, 1.44), (4.89, 1.27), (4.84, 1.11), (4.77, 0.96), (4.69, 0.82), (4.59, 0.69), (4.49, 0.56), (4.37, 0.45), (4.24, 0.35), (4.11, 0.26), (3.96, 0.18), (3.8, 0.11), (3.63, 0.05), (3.46, 0.01), (3.28, -0.03), (3.1, -0.05), (2.91, -0.05)], [(2.88, 0.47), (3.02, 0.48), (3.15, 0.49), (3.28, 0.51), (3.41, 0.54), (3.53, 0.58), (3.64, 0.63), (3.74, 0.69), (3.84, 0.75), (3.93, 0.82), (4.02, 0.9), (4.09, 0.99), (4.16, 1.08), (4.21, 1.19), (4.26, 1.29), (4.3, 1.4), (4.32, 1.52), (4.34, 1.65), (4.35, 1.77), (4.33, 1.96), (4.3, 2.14), (4.24, 2.31), (4.16, 2.46), (4.06, 2.59), (3.94, 2.72), (3.79, 2.82), (3.64, 2.91), (3.46, 2.98), (3.27, 3.03), (3.06, 3.06), (2.84, 3.07), (2.69, 3.06), (2.54, 3.05), (2.4, 3.03), (2.27, 2.99), (2.15, 2.95), (2.03, 2.9), (1.92, 2.84), (1.82, 2.77), (1.73, 2.69), (1.64, 2.61), (1.56, 2.53), (1.49, 2.43), (1.43, 2.33), (1.38, 2.22), (1.34, 2.11), (1.32, 2.0), (1.3, 1.88), (1.29, 1.76), (1.3, 1.65), (1.31, 1.54), (1.34, 1.44), (1.37, 1.34), (1.42, 1.24), (1.47, 1.14), (1.54, 1.04), (1.61, 0.95), (1.7, 0.87), (1.79, 0.79), (1.9, 0.72), (2.01, 0.66), (2.13, 0.6), (2.26, 0.55), (2.41, 0.52), (2.55, 0.49), (2.71, 0.48), (2.88, 0.47)]]),

    '7': (5.05, [[(1.5, 0.0), (4.09, 5.73), (4.28, 5.45), (0.57, 5.45), (0.88, 5.75), (0.88, 4.33), (0.27, 4.33), (0.27, 6.0), (4.68, 6.0), (4.68, 5.56), (2.17, 0.0), (1.5, 0.0)]]),

    '8': (5.47, [[(2.73, -0.05), (2.49, -0.05), (2.27, -0.03), (2.06, 0.0), (1.86, 0.04), (1.67, 0.09), (1.49, 0.15), (1.32, 0.23), (1.17, 0.31), (1.03, 0.41), (0.9, 0.51), (0.79, 0.63), (0.69, 0.75), (0.6, 0.88), (0.54, 1.03), (0.48, 1.18), (0.44, 1.33), (0.42, 1.5), (0.41, 1.67), (0.42, 1.84), (0.44, 2.0), (0.48, 2.15), (0.53, 2.29), (0.6, 2.42), (0.68, 2.55), (0.78, 2.67), (0.89, 2.77), (1.01, 2.87), (1.15, 2.96), (1.3, 3.04), (1.47, 3.11), (1.65, 3.17), (1.84, 3.22), (2.04, 3.26), (2.26, 3.29), (2.49, 3.3), (2.73, 3.31), (2.96, 3.3), (3.19, 3.29), (3.4, 3.26), (3.61, 3.22), (3.8, 3.17), (3.98, 3.11), (4.14, 3.04), (4.3, 2.96), (4.44, 2.87), (4.57, 2.77), (4.68, 2.67), (4.78, 2.55), (4.86, 2.42), (4.93, 2.29), (4.99, 2.15), (5.03, 2.0), (5.05, 1.84), (5.06, 1.67), (5.05, 1.5), (5.03, 1.33), (4.99, 1.18), (4.93, 1.03), (4.86, 0.88), (4.77, 0.75), (4.67, 0.63), (4.56, 0.51), (4.43, 0.41), (4.29, 0.31), (4.14, 0.23), (3.97, 0.15), (3.79, 0.09), (3.6, 0.04), (3.4, 0.0), (3.18, -0.03), (2.96, -0.05), (2.73, -0.05)], [(2.73, 0.47), (2.98, 0.48), (3.22, 0.51), (3.44, 0.55), (3.63, 0.62), (3.81, 0.7), (3.97, 0.8), (4.11, 0.91), (4.22, 1.04), (4.31, 1.18), (4.37, 1.33), (4.41, 1.5), (4.42, 1.68), (4.41, 1.86), (4.37, 2.03), (4.31, 2.18), (4.22, 2.32), (4.11, 2.44), (3.97, 2.56), (3.81, 2.66), (3.63, 2.74), (3.44, 2.8), (3.22, 2.84), (2.98, 2.87), (2.73, 2.88), (2.47, 2.87), (2.23, 2.84), (2.02, 2.8), (1.82, 2.74), (1.64, 2.66), (1.48, 2.56), (1.35, 2.44), (1.24, 2.32), (1.15, 2.18), (1.09, 2.03), (1.05, 1.86), (1.04, 1.68), (1.05, 1.5), (1.09, 1.33), (1.15, 1.18), (1.24, 1.04), (1.35, 0.91), (1.48, 0.8), (1.64, 0.7), (1.82, 0.62), (2.02, 0.55), (2.23, 0.51), (2.47, 0.48), (2.73, 0.47)], [(2.73, 3.37), (2.95, 3.38), (3.16, 3.4), (3.35, 3.44), (3.53, 3.5), (3.68, 3.57), (3.82, 3.66), (3.94, 3.76), (4.04, 3.88), (4.12, 4.0), (4.17, 4.14), (4.21, 4.28), (4.22, 4.44), (4.21, 4.61), (4.17, 4.76), (4.12, 4.9), (4.04, 5.02), (3.93, 5.14), (3.81, 5.24), (3.67, 5.33), (3.51, 5.4), (3.34, 5.46), (3.15, 5.5), (2.94, 5.52), (2.73, 5.53), (2.51, 5.52), (2.3, 5.5), (2.12, 5.46), (1.94, 5.4), (1.79, 5.33), (1.65, 5.24), (1.52, 5.14), (1.42, 5.03), (1.34, 4.9), (1.29, 4.76), (1.25, 4.61), (1.24, 4.45), (1.25, 4.29), (1.29, 4.14), (1.34, 4.0), (1.42, 3.88), (1.51, 3.76), (1.63, 3.66), (1.77, 3.57), (1.93, 3.5), (2.1, 3.44), (2.29, 3.4), (2.5, 3.38), (2.73, 3.37)], [(2.73, 2.96), (2.51, 2.96), (2.3, 2.98), (2.11, 3.0), (1.92, 3.04), (1.75, 3.08), (1.59, 3.14), (1.44, 3.2), (1.3, 3.27), (1.18, 3.36), (1.06, 3.45), (0.96, 3.55), (0.87, 3.66), (0.8, 3.77), (0.74, 3.9), (0.69, 4.03), (0.65, 4.17), (0.63, 4.31), (0.63, 4.47), (0.63, 4.63), (0.65, 4.78), (0.69, 4.93), (0.74, 5.07), (0.81, 5.2), (0.89, 5.32), (0.98, 5.43), (1.08, 5.54), (1.2, 5.63), (1.33, 5.72), (1.47, 5.8), (1.62, 5.86), (1.78, 5.92), (1.95, 5.97), (2.13, 6.0), (2.32, 6.03), (2.52, 6.05), (2.73, 6.05), (2.93, 6.05), (3.13, 6.03), (3.32, 6.0), (3.5, 5.97), (3.67, 5.92), (3.84, 5.86), (3.99, 5.8), (4.13, 5.72), (4.26, 5.63), (4.38, 5.54), (4.48, 5.43), (4.58, 5.32), (4.66, 5.2), (4.72, 5.07), (4.78, 4.93), (4.81, 4.78), (4.84, 4.63), (4.84, 4.47), (4.84, 4.31), (4.82, 4.17), (4.78, 4.03), (4.73, 3.9), (4.67, 3.77), (4.59, 3.66), (4.51, 3.55), (4.4, 3.45), (4.29, 3.36), (4.16, 3.27), (4.02, 3.2), (3.87, 3.14), (3.71, 3.08), (3.53, 3.04), (3.35, 3.0), (3.15, 2.98), (2.94, 2.96), (2.73, 2.96)]]),

    '9': (5.22, [[(2.03, -0.05), (1.9, -0.05), (1.77, -0.04), (1.64, -0.03), (1.51, -0.02), (1.39, 0.0), (1.26, 0.03), (1.14, 0.05), (1.03, 0.09), (0.92, 0.13), (0.81, 0.17), (0.71, 0.22), (0.61, 0.27), (0.86, 0.77), (0.94, 0.72), (1.02, 0.68), (1.11, 0.64), (1.2, 0.61), (1.29, 0.58), (1.39, 0.55), (1.49, 0.53), (1.6, 0.52), (1.7, 0.5), (1.81, 0.5), (1.91, 0.49), (2.02, 0.49), (2.33, 0.51), (2.63, 0.56), (2.89, 0.64), (3.14, 0.76), (3.37, 0.92), (3.57, 1.11), (3.75, 1.33), (3.89, 1.58), (4.0, 1.88), (4.08, 2.2), (4.13, 2.56), (4.15, 2.95), (4.15, 3.02), (4.15, 3.09), (4.14, 3.17), (4.14, 3.25), (4.13, 3.33), (4.13, 3.42), (4.12, 3.51), (4.11, 3.6), (4.09, 3.69), (4.07, 3.79), (4.05, 3.88), (4.03, 3.97), (4.24, 3.81), (4.21, 3.66), (4.16, 3.52), (4.11, 3.39), (4.04, 3.27), (3.97, 3.16), (3.88, 3.05), (3.78, 2.95), (3.68, 2.86), (3.57, 2.77), (3.45, 2.7), (3.33, 2.63), (3.19, 2.57), (3.05, 2.52), (2.91, 2.48), (2.76, 2.45), (2.61, 2.43), (2.45, 2.41), (2.29, 2.41), (2.1, 2.41), (1.91, 2.43), (1.73, 2.46), (1.56, 2.51), (1.4, 2.56), (1.24, 2.63), (1.09, 2.71), (0.96, 2.8), (0.83, 2.9), (0.72, 3.01), (0.61, 3.13), (0.52, 3.26), (0.44, 3.4), (0.38, 3.54), (0.33, 3.7), (0.29, 3.86), (0.27, 4.03), (0.27, 4.21), (0.27, 4.39), (0.3, 4.57), (0.33, 4.74), (0.38, 4.89), (0.45, 5.04), (0.53, 5.19), (0.63, 5.32), (0.73, 5.44), (0.85, 5.55), (0.98, 5.65), (1.11, 5.74), (1.26, 5.82), (1.42, 5.89), (1.59, 5.95), (1.76, 5.99), (1.94, 6.03), (2.12, 6.05), (2.31, 6.05), (2.57, 6.04), (2.82, 6.01), (3.05, 5.96), (3.27, 5.89), (3.47, 5.8), (3.66, 5.7), (3.84, 5.57), (4.0, 5.42), (4.14, 5.26), (4.27, 5.08), (4.39, 4.89), (4.49, 4.67), (4.58, 4.44), (4.65, 4.19), (4.7, 3.93), (4.74, 3.65), (4.77, 3.36), (4.77, 3.05), (4.76, 2.72), (4.74, 2.41), (4.69, 2.12), (4.62, 1.84), (4.53, 1.59), (4.43, 1.35), (4.3, 1.12), (4.17, 0.92), (4.01, 0.74), (3.84, 0.57), (3.66, 0.43), (3.46, 0.3), (3.25, 0.19), (3.03, 0.1), (2.8, 0.04), (2.55, -0.01), (2.3, -0.04), (2.03, -0.05)], [(2.38, 2.93), (2.53, 2.94), (2.68, 2.95), (2.82, 2.97), (2.95, 3.01), (3.07, 3.05), (3.19, 3.1), (3.3, 3.16), (3.41, 3.23), (3.5, 3.31), (3.59, 3.39), (3.66, 3.48), (3.73, 3.57), (3.79, 3.68), (3.84, 3.78), (3.88, 3.89), (3.9, 4.0), (3.92, 4.12), (3.93, 4.24), (3.92, 4.35), (3.91, 4.46), (3.88, 4.57), (3.85, 4.67), (3.8, 4.77), (3.75, 4.87), (3.68, 4.96), (3.61, 5.05), (3.52, 5.13), (3.43, 5.21), (3.33, 5.28), (3.21, 5.34), (3.09, 5.4), (2.96, 5.45), (2.82, 5.48), (2.67, 5.51), (2.51, 5.52), (2.34, 5.53), (2.2, 5.52), (2.07, 5.51), (1.94, 5.49), (1.81, 5.46), (1.69, 5.42), (1.58, 5.37), (1.48, 5.31), (1.38, 5.25), (1.29, 5.18), (1.2, 5.1), (1.13, 5.01), (1.06, 4.92), (1.01, 4.82), (0.96, 4.71), (0.92, 4.6), (0.9, 4.48), (0.88, 4.36), (0.87, 4.23), (0.89, 4.04), (0.92, 3.86), (0.98, 3.69), (1.06, 3.54), (1.16, 3.41), (1.28, 3.28), (1.43, 3.18), (1.58, 3.09), (1.76, 3.02), (1.95, 2.97), (2.16, 2.94), (2.38, 2.93)]]),

    ':': (1.82, [[(0.91, 3.61), (0.85, 3.61), (0.79, 3.62), (0.73, 3.64), (0.68, 3.67), (0.63, 3.7), (0.59, 3.75), (0.55, 3.79), (0.51, 3.84), (0.49, 3.9), (0.47, 3.96), (0.46, 4.02), (0.45, 4.08), (0.46, 4.15), (0.47, 4.21), (0.49, 4.27), (0.51, 4.32), (0.55, 4.37), (0.59, 4.41), (0.63, 4.45), (0.68, 4.49), (0.73, 4.51), (0.79, 4.53), (0.85, 4.54), (0.91, 4.54), (0.97, 4.54), (1.03, 4.53), (1.08, 4.51), (1.14, 4.49), (1.18, 4.45), (1.23, 4.41), (1.27, 4.37), (1.3, 4.32), (1.33, 4.27), (1.35, 4.21), (1.36, 4.15), (1.36, 4.08), (1.36, 4.02), (1.35, 3.96), (1.33, 3.9), (1.3, 3.84), (1.27, 3.79), (1.23, 3.75), (1.18, 3.7), (1.14, 3.67), (1.08, 3.64), (1.03, 3.62), (0.97, 3.61), (0.91, 3.61)], [(0.91, -0.04), (0.85, -0.04), (0.79, -0.03), (0.73, -0.01), (0.68, 0.02), (0.63, 0.05), (0.59, 0.09), (0.55, 0.14), (0.51, 0.19), (0.49, 0.25), (0.47, 0.3), (0.46, 0.36), (0.45, 0.43), (0.46, 0.5), (0.47, 0.56), (0.49, 0.61), (0.51, 0.67), (0.55, 0.72), (0.59, 0.76), (0.63, 0.8), (0.68, 0.83), (0.73, 0.86), (0.79, 0.88), (0.85, 0.89), (0.91, 0.89), (0.97, 0.89), (1.03, 0.88), (1.08, 0.86), (1.14, 0.83), (1.18, 0.8), (1.23, 0.76), (1.27, 0.72), (1.3, 0.67), (1.33, 0.61), (1.35, 0.56), (1.36, 0.5), (1.36, 0.43), (1.36, 0.36), (1.35, 0.3), (1.33, 0.25), (1.3, 0.19), (1.27, 0.14), (1.23, 0.09), (1.18, 0.05), (1.14, 0.02), (1.08, -0.01), (1.03, -0.03), (0.97, -0.04), (0.91, -0.04)]]),

    '=': (4.93, [[(0.6, 3.74), (0.6, 4.24), (4.33, 4.24), (4.33, 3.74), (0.6, 3.74)], [(0.6, 1.76), (0.6, 2.26), (4.33, 2.26), (4.33, 1.76), (0.6, 1.76)]]),

    '?': (4.86, [[(2.01, 1.8), (2.02, 1.92), (2.03, 2.03), (2.04, 2.13), (2.07, 2.23), (2.09, 2.33), (2.13, 2.42), (2.17, 2.5), (2.21, 2.58), (2.26, 2.66), (2.31, 2.73), (2.36, 2.8), (2.42, 2.87), (2.48, 2.94), (2.54, 3.0), (2.6, 3.06), (2.67, 3.12), (2.73, 3.18), (2.8, 3.24), (2.87, 3.3), (2.93, 3.35), (2.99, 3.41), (3.06, 3.47), (3.12, 3.53), (3.18, 3.59), (3.24, 3.65), (3.29, 3.71), (3.34, 3.77), (3.39, 3.84), (3.43, 3.9), (3.47, 3.97), (3.51, 4.04), (3.53, 4.12), (3.56, 4.2), (3.57, 4.29), (3.58, 4.37), (3.58, 4.47), (3.57, 4.62), (3.54, 4.76), (3.49, 4.89), (3.42, 5.01), (3.33, 5.12), (3.22, 5.22), (3.09, 5.31), (2.95, 5.38), (2.79, 5.44), (2.61, 5.48), (2.41, 5.5), (2.2, 5.51), (2.02, 5.51), (1.85, 5.49), (1.69, 5.47), (1.54, 5.43), (1.39, 5.39), (1.25, 5.34), (1.12, 5.27), (1.0, 5.2), (0.88, 5.12), (0.77, 5.03), (0.66, 4.93), (0.57, 4.82), (0.11, 5.16), (0.23, 5.3), (0.36, 5.42), (0.5, 5.54), (0.66, 5.64), (0.82, 5.74), (0.99, 5.82), (1.18, 5.89), (1.37, 5.95), (1.58, 5.99), (1.79, 6.03), (2.01, 6.04), (2.25, 6.05), (2.44, 6.05), (2.63, 6.03), (2.81, 6.01), (2.98, 5.97), (3.14, 5.93), (3.29, 5.87), (3.43, 5.81), (3.56, 5.73), (3.68, 5.65), (3.79, 5.56), (3.89, 5.46), (3.97, 5.36), (4.05, 5.24), (4.11, 5.12), (4.16, 4.99), (4.19, 4.85), (4.21, 4.71), (4.22, 4.56), (4.21, 4.44), (4.2, 4.33), (4.19, 4.22), (4.17, 4.12), (4.14, 4.02), (4.1, 3.93), (4.06, 3.84), (4.02, 3.76), (3.97, 3.68), (3.92, 3.61), (3.87, 3.54), (3.81, 3.47), (3.75, 3.4), (3.69, 3.34), (3.63, 3.27), (3.56, 3.21), (3.5, 3.15), (3.43, 3.09), (3.37, 3.03), (3.3, 2.97), (3.24, 2.91), (3.17, 2.85), (3.11, 2.79), (3.05, 2.73), (2.99, 2.67), (2.94, 2.61), (2.89, 2.54), (2.84, 2.48), (2.8, 2.4), (2.76, 2.33), (2.73, 2.25), (2.7, 2.17), (2.68, 2.09), (2.66, 2.0), (2.65, 1.9), (2.65, 1.8), (2.01, 1.8)], [(2.33, -0.04), (2.27, -0.04), (2.22, -0.03), (2.16, -0.01), (2.11, 0.02), (2.06, 0.05), (2.02, 0.09), (1.98, 0.14), (1.94, 0.18), (1.92, 0.23), (1.9, 0.29), (1.89, 0.34), (1.89, 0.4), (1.89, 0.46), (1.9, 0.52), (1.92, 0.58), (1.94, 0.63), (1.98, 0.67), (2.02, 0.72), (2.06, 0.75), (2.11, 0.78), (2.16, 0.81), (2.22, 0.83), (2.27, 0.84), (2.33, 0.84), (2.4, 0.84), (2.46, 0.83), (2.51, 0.81), (2.56, 0.78), (2.61, 0.75), (2.66, 0.72), (2.7, 0.67), (2.73, 0.63), (2.75, 0.58), (2.77, 0.52), (2.78, 0.46), (2.79, 0.4), (2.78, 0.34), (2.77, 0.29), (2.75, 0.23), (2.73, 0.18), (2.7, 0.14), (2.66, 0.09), (2.61, 0.05), (2.56, 0.02), (2.51, -0.01), (2.46, -0.03), (2.4, -0.04), (2.33, -0.04)]]),

    '@': (8.85, [[(4.41, -1.71), (4.12, -1.71), (3.84, -1.68), (3.57, -1.64), (3.31, -1.59), (3.05, -1.51), (2.8, -1.43), (2.57, -1.33), (2.34, -1.21), (2.12, -1.08), (1.92, -0.94), (1.73, -0.79), (1.55, -0.62), (1.38, -0.44), (1.22, -0.25), (1.08, -0.05), (0.95, 0.16), (0.84, 0.38), (0.73, 0.61), (0.65, 0.86), (0.57, 1.1), (0.52, 1.36), (0.48, 1.63), (0.45, 1.9), (0.45, 2.18), (0.45, 2.46), (0.48, 2.73), (0.52, 3.0), (0.57, 3.25), (0.65, 3.5), (0.73, 3.74), (0.84, 3.97), (0.95, 4.19), (1.08, 4.4), (1.23, 4.6), (1.38, 4.79), (1.56, 4.97), (1.74, 5.13), (1.94, 5.29), (2.14, 5.43), (2.36, 5.55), (2.59, 5.67), (2.83, 5.77), (3.08, 5.86), (3.34, 5.93), (3.6, 5.98), (3.88, 6.02), (4.16, 6.04), (4.45, 6.05), (4.74, 6.04), (5.01, 6.02), (5.29, 5.98), (5.55, 5.93), (5.8, 5.86), (6.05, 5.78), (6.28, 5.68), (6.51, 5.57), (6.72, 5.45), (6.93, 5.31), (7.12, 5.16), (7.3, 5.0), (7.47, 4.83), (7.63, 4.65), (7.77, 4.45), (7.9, 4.25), (8.02, 4.03), (8.12, 3.81), (8.21, 3.57), (8.28, 3.33), (8.34, 3.08), (8.38, 2.82), (8.4, 2.55), (8.41, 2.27), (8.4, 2.04), (8.39, 1.81), (8.37, 1.6), (8.33, 1.4), (8.29, 1.21), (8.24, 1.03), (8.18, 0.87), (8.11, 0.71), (8.04, 0.57), (7.95, 0.45), (7.86, 0.34), (7.76, 0.24), (7.65, 0.15), (7.53, 0.08), (7.41, 0.03), (7.28, -0.01), (7.14, -0.04), (6.99, -0.04), (6.85, -0.04), (6.72, -0.01), (6.6, 0.02), (6.49, 0.08), (6.38, 0.14), (6.29, 0.22), (6.21, 0.32), (6.14, 0.42), (6.09, 0.54), (6.06, 0.67), (6.03, 0.81), (6.03, 0.97), (6.03, 1.65), (6.09, 2.19), (6.01, 3.05), (6.01, 4.35), (6.57, 4.35), (6.57, 1.1), (6.57, 0.98), (6.58, 0.88), (6.6, 0.79), (6.63, 0.71), (6.67, 0.65), (6.72, 0.59), (6.77, 0.55), (6.83, 0.51), (6.89, 0.48), (6.96, 0.46), (7.02, 0.45), (7.1, 0.45), (7.18, 0.45), (7.27, 0.47), (7.35, 0.5), (7.42, 0.54), (7.49, 0.59), (7.56, 0.66), (7.62, 0.74), (7.68, 0.82), (7.73, 0.92), (7.78, 1.03), (7.83, 1.15), (7.86, 1.28), (7.9, 1.42), (7.92, 1.57), (7.94, 1.73), (7.96, 1.9), (7.97, 2.08), (7.97, 2.26), (7.96, 2.51), (7.94, 2.75), (7.91, 2.98), (7.86, 3.21), (7.79, 3.42), (7.71, 3.63), (7.62, 3.84), (7.52, 4.03), (7.4, 4.21), (7.28, 4.38), (7.14, 4.54), (6.99, 4.7), (6.82, 4.84), (6.65, 4.97), (6.47, 5.09), (6.28, 5.2), (6.08, 5.29), (5.87, 5.38), (5.65, 5.45), (5.43, 5.51), (5.19, 5.56), (4.95, 5.59), (4.7, 5.61), (4.45, 5.61), (4.19, 5.61), (3.94, 5.59), (3.7, 5.55), (3.47, 5.5), (3.24, 5.44), (3.02, 5.37), (2.81, 5.28), (2.6, 5.18), (2.41, 5.06), (2.23, 4.94), (2.06, 4.81), (1.9, 4.66), (1.75, 4.5), (1.61, 4.33), (1.48, 4.16), (1.37, 3.97), (1.27, 3.78), (1.17, 3.57), (1.1, 3.36), (1.03, 3.14), (0.98, 2.91), (0.95, 2.67), (0.92, 2.43), (0.92, 2.18), (0.92, 1.93), (0.95, 1.68), (0.98, 1.45), (1.03, 1.22), (1.09, 0.99), (1.17, 0.78), (1.26, 0.57), (1.36, 0.38), (1.48, 0.19), (1.6, 0.01), (1.74, -0.16), (1.89, -0.31), (2.05, -0.46), (2.21, -0.6), (2.39, -0.72), (2.58, -0.83), (2.78, -0.93), (2.99, -1.02), (3.21, -1.1), (3.44, -1.16), (3.67, -1.21), (3.91, -1.25), (4.16, -1.27), (4.41, -1.28), (4.54, -1.27), (4.68, -1.27), (4.81, -1.25), (4.95, -1.24), (5.1, -1.21), (5.24, -1.18), (5.39, -1.15), (5.53, -1.11), (5.67, -1.06), (5.8, -1.02), (5.93, -0.96), (6.06, -0.9), (6.21, -1.32), (6.07, -1.38), (5.94, -1.44), (5.79, -1.49), (5.65, -1.54), (5.49, -1.58), (5.33, -1.62), (5.17, -1.65), (5.01, -1.67), (4.86, -1.69), (4.71, -1.7), (4.56, -1.71), (4.41, -1.71)], [(4.31, -0.04), (4.11, -0.03), (3.92, -0.01), (3.74, 0.03), (3.56, 0.08), (3.39, 0.16), (3.22, 0.24), (3.07, 0.35), (2.93, 0.46), (2.79, 0.59), (2.67, 0.72), (2.56, 0.87), (2.46, 1.03), (2.38, 1.2), (2.31, 1.38), (2.26, 1.57), (2.22, 1.76), (2.19, 1.97), (2.19, 2.18), (2.19, 2.39), (2.22, 2.59), (2.26, 2.78), (2.31, 2.97), (2.38, 3.15), (2.46, 3.32), (2.56, 3.48), (2.67, 3.62), (2.79, 3.76), (2.93, 3.88), (3.07, 4.0), (3.22, 4.1), (3.39, 4.18), (3.56, 4.25), (3.74, 4.31), (3.92, 4.35), (4.11, 4.37), (4.31, 4.38), (4.5, 4.37), (4.69, 4.35), (4.87, 4.31), (5.04, 4.26), (5.2, 4.2), (5.36, 4.11), (5.51, 4.02), (5.65, 3.91), (5.77, 3.79), (5.89, 3.66), (5.99, 3.51), (6.08, 3.36), (6.16, 3.19), (6.23, 3.01), (6.28, 2.81), (6.31, 2.61), (6.34, 2.4), (6.34, 2.18), (6.34, 1.95), (6.31, 1.74), (6.28, 1.54), (6.23, 1.35), (6.16, 1.17), (6.08, 0.99), (5.99, 0.83), (5.89, 0.69), (5.77, 0.55), (5.65, 0.43), (5.51, 0.32), (5.37, 0.23), (5.21, 0.14), (5.05, 0.08), (4.88, 0.02), (4.7, -0.01), (4.51, -0.04), (4.31, -0.04)], [(4.39, 0.45), (4.54, 0.46), (4.69, 0.48), (4.83, 0.51), (4.97, 0.55), (5.1, 0.6), (5.22, 0.67), (5.34, 0.74), (5.45, 0.83), (5.56, 0.93), (5.65, 1.03), (5.73, 1.15), (5.81, 1.27), (5.87, 1.41), (5.92, 1.55), (5.96, 1.69), (5.99, 1.85), (6.01, 2.01), (6.02, 2.18), (6.01, 2.35), (5.99, 2.51), (5.96, 2.66), (5.92, 2.81), (5.87, 2.95), (5.81, 3.08), (5.73, 3.2), (5.65, 3.32), (5.56, 3.42), (5.45, 3.51), (5.34, 3.6), (5.22, 3.67), (5.1, 3.74), (4.97, 3.79), (4.83, 3.83), (4.69, 3.86), (4.54, 3.88), (4.39, 3.88), (4.23, 3.88), (4.08, 3.86), (3.94, 3.83), (3.8, 3.79), (3.67, 3.74), (3.54, 3.67), (3.42, 3.6), (3.31, 3.51), (3.21, 3.42), (3.12, 3.31), (3.04, 3.2), (2.96, 3.08), (2.9, 2.95), (2.84, 2.81), (2.8, 2.66), (2.77, 2.51), (2.76, 2.35), (2.75, 2.18), (2.76, 2.01), (2.77, 1.85), (2.8, 1.7), (2.84, 1.55), (2.9, 1.41), (2.96, 1.28), (3.04, 1.15), (3.12, 1.04), (3.21, 0.93), (3.31, 0.84), (3.42, 0.75), (3.54, 0.67), (3.67, 0.61), (3.8, 0.55), (3.94, 0.51), (4.08, 0.48), (4.23, 0.46), (4.39, 0.45)]]),

    'A': (6.15, [[(0.02, 0.0), (2.76, 6.0), (3.39, 6.0), (6.13, 0.0), (5.46, 0.0), (2.94, 5.63), (3.2, 5.63), (0.68, 0.0), (0.02, 0.0)], [(1.1, 1.6), (1.29, 2.12), (4.77, 2.12), (4.96, 1.6), (1.1, 1.6)]]),

    'B': (6.46, [[(0.98, 0.0), (0.98, 6.0), (3.57, 6.0), (3.89, 5.99), (4.18, 5.96), (4.46, 5.9), (4.7, 5.82), (4.92, 5.72), (5.12, 5.6), (5.29, 5.45), (5.43, 5.29), (5.54, 5.11), (5.61, 4.91), (5.66, 4.69), (5.67, 4.46), (5.67, 4.3), (5.65, 4.15), (5.62, 4.01), (5.57, 3.87), (5.52, 3.75), (5.45, 3.63), (5.37, 3.53), (5.28, 3.43), (5.18, 3.34), (5.07, 3.26), (4.96, 3.19), (4.83, 3.13), (4.7, 3.08), (4.56, 3.03), (4.42, 3.0), (4.28, 2.98), (4.13, 2.96), (3.98, 2.96), (4.12, 3.16), (4.31, 3.16), (4.49, 3.14), (4.66, 3.12), (4.82, 3.08), (4.97, 3.04), (5.11, 2.99), (5.25, 2.92), (5.37, 2.85), (5.48, 2.77), (5.59, 2.68), (5.68, 2.58), (5.76, 2.46), (5.83, 2.34), (5.89, 2.21), (5.93, 2.08), (5.97, 1.93), (5.99, 1.77), (5.99, 1.6), (5.98, 1.36), (5.93, 1.13), (5.85, 0.93), (5.74, 0.74), (5.6, 0.57), (5.43, 0.42), (5.23, 0.29), (4.99, 0.19), (4.73, 0.11), (4.43, 0.05), (4.1, 0.01), (3.74, 0.0), (0.98, 0.0)], [(1.61, 0.52), (3.73, 0.52), (3.98, 0.53), (4.21, 0.55), (4.42, 0.59), (4.62, 0.64), (4.79, 0.71), (4.94, 0.79), (5.07, 0.89), (5.17, 1.01), (5.25, 1.14), (5.31, 1.3), (5.35, 1.47), (5.36, 1.65), (5.35, 1.84), (5.31, 2.01), (5.25, 2.16), (5.17, 2.29), (5.07, 2.41), (4.94, 2.51), (4.79, 2.59), (4.62, 2.66), (4.42, 2.71), (4.21, 2.75), (3.98, 2.77), (3.73, 2.78), (1.54, 2.78), (1.54, 3.3), (3.52, 3.3), (3.75, 3.31), (3.97, 3.33), (4.16, 3.37), (4.34, 3.42), (4.5, 3.49), (4.64, 3.57), (4.76, 3.67), (4.86, 3.79), (4.94, 3.92), (5.0, 4.06), (5.03, 4.22), (5.04, 4.39), (5.03, 4.56), (5.0, 4.72), (4.94, 4.87), (4.86, 5.0), (4.76, 5.11), (4.64, 5.21), (4.5, 5.29), (4.34, 5.36), (4.16, 5.41), (3.97, 5.45), (3.75, 5.47), (3.52, 5.48), (1.61, 5.48), (1.61, 0.52)]]),

    'C': (6.08, [[(3.58, -0.05), (3.36, -0.05), (3.14, -0.03), (2.93, 0.01), (2.73, 0.05), (2.53, 0.11), (2.33, 0.18), (2.14, 0.26), (1.97, 0.35), (1.8, 0.45), (1.63, 0.56), (1.48, 0.68), (1.34, 0.81), (1.2, 0.96), (1.08, 1.1), (0.96, 1.26), (0.86, 1.43), (0.77, 1.6), (0.68, 1.78), (0.61, 1.97), (0.55, 2.17), (0.5, 2.37), (0.47, 2.57), (0.45, 2.78), (0.45, 3.0), (0.45, 3.22), (0.47, 3.43), (0.5, 3.63), (0.55, 3.83), (0.61, 4.03), (0.68, 4.22), (0.77, 4.4), (0.86, 4.57), (0.96, 4.74), (1.08, 4.9), (1.21, 5.04), (1.34, 5.19), (1.49, 5.32), (1.64, 5.44), (1.8, 5.55), (1.97, 5.65), (2.15, 5.74), (2.34, 5.82), (2.53, 5.89), (2.73, 5.95), (2.94, 5.99), (3.15, 6.03), (3.37, 6.05), (3.59, 6.05), (3.81, 6.05), (4.02, 6.03), (4.22, 6.0), (4.43, 5.95), (4.62, 5.9), (4.82, 5.83), (5.0, 5.75), (5.18, 5.66), (5.35, 5.56), (5.5, 5.44), (5.65, 5.32), (5.79, 5.18), (5.38, 4.77), (5.26, 4.89), (5.13, 5.0), (5.0, 5.1), (4.86, 5.18), (4.71, 5.26), (4.57, 5.32), (4.42, 5.37), (4.26, 5.41), (4.11, 5.44), (3.94, 5.47), (3.78, 5.48), (3.61, 5.49), (3.43, 5.48), (3.26, 5.47), (3.09, 5.44), (2.92, 5.4), (2.76, 5.36), (2.61, 5.3), (2.45, 5.24), (2.31, 5.16), (2.17, 5.08), (2.04, 4.99), (1.92, 4.89), (1.8, 4.78), (1.69, 4.66), (1.59, 4.54), (1.49, 4.41), (1.41, 4.28), (1.33, 4.14), (1.26, 3.99), (1.21, 3.84), (1.16, 3.68), (1.12, 3.52), (1.09, 3.35), (1.08, 3.18), (1.07, 3.0), (1.08, 2.82), (1.09, 2.65), (1.12, 2.48), (1.16, 2.32), (1.21, 2.16), (1.26, 2.01), (1.33, 1.86), (1.41, 1.72), (1.49, 1.59), (1.59, 1.46), (1.69, 1.34), (1.8, 1.22), (1.92, 1.11), (2.04, 1.01), (2.17, 0.92), (2.31, 0.84), (2.45, 0.76), (2.61, 0.7), (2.76, 0.64), (2.92, 0.6), (3.09, 0.56), (3.26, 0.53), (3.43, 0.52), (3.61, 0.51), (3.78, 0.52), (3.94, 0.53), (4.11, 0.56), (4.26, 0.59), (4.42, 0.63), (4.57, 0.69), (4.72, 0.75), (4.86, 0.82), (5.0, 0.91), (5.13, 1.01), (5.26, 1.11), (5.38, 1.23), (5.79, 0.83), (5.65, 0.69), (5.5, 0.56), (5.35, 0.45), (5.18, 0.34), (5.0, 0.25), (4.82, 0.17), (4.62, 0.1), (4.42, 0.05), (4.22, 0.0), (4.01, -0.03), (3.8, -0.05), (3.58, -0.05)]]),

    'D': (7.08, [[(0.98, 0.0), (0.98, 6.0), (3.42, 6.0), (3.73, 5.99), (4.03, 5.96), (4.32, 5.9), (4.6, 5.83), (4.86, 5.74), (5.1, 5.62), (5.34, 5.48), (5.55, 5.33), (5.75, 5.16), (5.93, 4.98), (6.09, 4.78), (6.23, 4.56), (6.35, 4.33), (6.46, 4.09), (6.53, 3.83), (6.59, 3.57), (6.62, 3.29), (6.63, 3.0), (6.62, 2.71), (6.59, 2.43), (6.53, 2.17), (6.46, 1.91), (6.35, 1.67), (6.23, 1.44), (6.09, 1.22), (5.93, 1.02), (5.75, 0.84), (5.55, 0.67), (5.34, 0.52), (5.1, 0.38), (4.86, 0.26), (4.6, 0.17), (4.32, 0.1), (4.03, 0.04), (3.73, 0.01), (3.42, 0.0), (0.98, 0.0)], [(1.61, 0.55), (3.39, 0.55), (3.65, 0.56), (3.89, 0.58), (4.13, 0.63), (4.36, 0.69), (4.57, 0.77), (4.77, 0.86), (4.96, 0.97), (5.13, 1.1), (5.29, 1.23), (5.44, 1.39), (5.57, 1.55), (5.68, 1.73), (5.78, 1.92), (5.86, 2.11), (5.93, 2.32), (5.97, 2.54), (6.0, 2.76), (6.01, 3.0), (6.0, 3.24), (5.97, 3.47), (5.93, 3.68), (5.86, 3.89), (5.78, 4.09), (5.68, 4.28), (5.57, 4.45), (5.44, 4.62), (5.29, 4.77), (5.13, 4.9), (4.96, 5.03), (4.77, 5.14), (4.57, 5.23), (4.36, 5.31), (4.13, 5.37), (3.89, 5.42), (3.65, 5.44), (3.39, 5.45), (1.61, 5.45), (1.61, 0.55)]]),

    'E': (5.73, [[(0.98, 0.0), (0.98, 6.0), (5.09, 6.0), (5.09, 5.45), (1.61, 5.45), (1.61, 0.55), (5.22, 0.55), (5.22, 0.0), (0.98, 0.0)], [(1.54, 2.78), (1.54, 3.32), (4.71, 3.32), (4.71, 2.78), (1.54, 2.78)]]),

    'F': (5.43, [[(0.98, 0.0), (0.98, 6.0), (5.09, 6.0), (5.09, 5.45), (1.61, 5.45), (1.61, 0.0), (0.98, 0.0)], [(1.54, 2.55), (1.54, 3.09), (4.71, 3.09), (4.71, 2.55), (1.54, 2.55)]]),

    'G': (6.63, [[(3.61, -0.05), (3.38, -0.05), (3.16, -0.03), (2.95, 0.01), (2.74, 0.05), (2.54, 0.11), (2.34, 0.18), (2.16, 0.26), (1.98, 0.35), (1.8, 0.45), (1.64, 0.56), (1.49, 0.68), (1.34, 0.81), (1.21, 0.96), (1.08, 1.1), (0.96, 1.26), (0.86, 1.43), (0.77, 1.6), (0.68, 1.78), (0.61, 1.97), (0.55, 2.17), (0.5, 2.37), (0.47, 2.57), (0.45, 2.78), (0.45, 3.0), (0.45, 3.22), (0.47, 3.43), (0.5, 3.63), (0.55, 3.83), (0.61, 4.03), (0.68, 4.22), (0.77, 4.4), (0.86, 4.57), (0.97, 4.74), (1.08, 4.9), (1.21, 5.04), (1.35, 5.19), (1.49, 5.32), (1.65, 5.44), (1.81, 5.55), (1.98, 5.65), (2.16, 5.74), (2.35, 5.82), (2.55, 5.89), (2.75, 5.95), (2.96, 5.99), (3.17, 6.03), (3.39, 6.05), (3.62, 6.05), (3.84, 6.05), (4.06, 6.03), (4.27, 6.0), (4.48, 5.96), (4.68, 5.9), (4.87, 5.84), (5.06, 5.76), (5.23, 5.67), (5.4, 5.57), (5.56, 5.45), (5.71, 5.33), (5.85, 5.19), (5.45, 4.78), (5.32, 4.9), (5.19, 5.01), (5.06, 5.11), (4.91, 5.19), (4.77, 5.26), (4.62, 5.32), (4.47, 5.37), (4.31, 5.41), (4.15, 5.45), (3.98, 5.47), (3.82, 5.48), (3.64, 5.49), (3.46, 5.48), (3.28, 5.47), (3.11, 5.44), (2.94, 5.4), (2.78, 5.36), (2.62, 5.3), (2.47, 5.24), (2.32, 5.16), (2.18, 5.08), (2.05, 4.99), (1.92, 4.89), (1.8, 4.78), (1.69, 4.66), (1.59, 4.54), (1.5, 4.41), (1.41, 4.28), (1.33, 4.14), (1.26, 3.99), (1.21, 3.84), (1.16, 3.68), (1.12, 3.52), (1.09, 3.35), (1.08, 3.18), (1.07, 3.0), (1.08, 2.83), (1.09, 2.65), (1.12, 2.49), (1.16, 2.33), (1.21, 2.17), (1.26, 2.01), (1.33, 1.87), (1.41, 1.72), (1.5, 1.59), (1.59, 1.46), (1.69, 1.34), (1.8, 1.22), (1.92, 1.11), (2.05, 1.01), (2.18, 0.92), (2.32, 0.84), (2.47, 0.76), (2.62, 0.7), (2.78, 0.64), (2.94, 0.6), (3.11, 0.56), (3.28, 0.53), (3.45, 0.52), (3.63, 0.51), (3.8, 0.52), (3.97, 0.53), (4.13, 0.55), (4.3, 0.58), (4.45, 0.62), (4.61, 0.67), (4.76, 0.73), (4.9, 0.8), (5.05, 0.88), (5.19, 0.97), (5.32, 1.07), (5.45, 1.19), (5.81, 0.71), (5.66, 0.59), (5.51, 0.48), (5.35, 0.38), (5.18, 0.29), (5.0, 0.21), (4.81, 0.14), (4.62, 0.08), (4.42, 0.03), (4.22, -0.0), (4.02, -0.03), (3.82, -0.05), (3.61, -0.05)], [(5.81, 0.71), (5.2, 0.79), (5.2, 3.0), (5.81, 3.0), (5.81, 0.71)]]),

    'H': (6.97, [[(5.37, 0.0), (5.37, 6.0), (5.99, 6.0), (5.99, 0.0), (5.37, 0.0)], [(0.98, 0.0), (0.98, 6.0), (1.61, 6.0), (1.61, 0.0), (0.98, 0.0)], [(1.54, 2.77), (1.54, 3.33), (5.43, 3.33), (5.43, 2.77), (1.54, 2.77)]]),

    'I': (2.59, [[(0.98, 0.0), (0.98, 6.0), (1.61, 6.0), (1.61, 0.0), (0.98, 0.0)]]),

    'J': (4.29, [[(1.62, -0.05), (1.45, -0.05), (1.29, -0.03), (1.13, 0.0), (0.97, 0.05), (0.82, 0.1), (0.67, 0.17), (0.53, 0.25), (0.4, 0.34), (0.28, 0.44), (0.16, 0.55), (0.06, 0.67), (-0.03, 0.81), (0.33, 1.23), (0.42, 1.12), (0.51, 1.01), (0.6, 0.92), (0.7, 0.83), (0.8, 0.75), (0.91, 0.69), (1.02, 0.63), (1.13, 0.58), (1.25, 0.54), (1.37, 0.52), (1.5, 0.5), (1.63, 0.5), (1.97, 0.53), (2.25, 0.64), (2.46, 0.83), (2.62, 1.08), (2.71, 1.41), (2.74, 1.82), (2.74, 5.45), (0.55, 5.45), (0.55, 6.0), (3.37, 6.0), (3.37, 1.84), (3.36, 1.54), (3.32, 1.26), (3.26, 1.01), (3.17, 0.79), (3.06, 0.59), (2.93, 0.42), (2.77, 0.28), (2.59, 0.16), (2.38, 0.07), (2.15, 0.0), (1.9, -0.04), (1.62, -0.05)]]),

    'K': (6.09, [[(1.53, 1.49), (1.5, 2.26), (5.13, 6.0), (5.86, 6.0), (3.21, 3.22), (2.85, 2.84), (1.53, 1.49)], [(0.98, 0.0), (0.98, 6.0), (1.61, 6.0), (1.61, 0.0), (0.98, 0.0)], [(5.29, 0.0), (2.7, 2.98), (3.13, 3.45), (6.04, 0.0), (5.29, 0.0)]]),

    'L': (5.05, [[(0.98, 0.0), (0.98, 6.0), (1.61, 6.0), (1.61, 0.55), (4.97, 0.55), (4.97, 0.0), (0.98, 0.0)]]),

    'M': (8.19, [[(0.98, 0.0), (0.98, 6.0), (1.5, 6.0), (4.24, 1.32), (3.97, 1.32), (6.69, 6.0), (7.21, 6.0), (7.21, 0.0), (6.6, 0.0), (6.6, 5.05), (6.75, 5.05), (4.24, 0.76), (3.94, 0.76), (1.42, 5.05), (1.59, 5.05), (1.59, 0.0), (0.98, 0.0)]]),

    'N': (6.97, [[(0.98, 0.0), (0.98, 6.0), (1.5, 6.0), (5.64, 0.79), (5.37, 0.79), (5.37, 6.0), (5.99, 6.0), (5.99, 0.0), (5.47, 0.0), (1.34, 5.21), (1.61, 5.21), (1.61, 0.0), (0.98, 0.0)]]),

    'O': (7.19, [[(3.6, -0.05), (3.38, -0.05), (3.16, -0.03), (2.95, 0.01), (2.74, 0.05), (2.54, 0.11), (2.34, 0.18), (2.16, 0.26), (1.98, 0.35), (1.8, 0.45), (1.64, 0.56), (1.49, 0.69), (1.34, 0.82), (1.21, 0.96), (1.08, 1.11), (0.96, 1.27), (0.86, 1.43), (0.77, 1.61), (0.68, 1.79), (0.61, 1.97), (0.55, 2.17), (0.5, 2.37), (0.47, 2.57), (0.45, 2.78), (0.45, 3.0), (0.45, 3.22), (0.47, 3.43), (0.5, 3.63), (0.55, 3.83), (0.61, 4.03), (0.68, 4.21), (0.77, 4.39), (0.86, 4.57), (0.96, 4.73), (1.08, 4.89), (1.21, 5.04), (1.34, 5.18), (1.49, 5.31), (1.64, 5.44), (1.8, 5.55), (1.97, 5.65), (2.15, 5.74), (2.34, 5.82), (2.53, 5.89), (2.74, 5.95), (2.94, 5.99), (3.16, 6.03), (3.37, 6.05), (3.6, 6.05), (3.82, 6.05), (4.04, 6.03), (4.25, 5.99), (4.46, 5.95), (4.66, 5.89), (4.85, 5.82), (5.04, 5.74), (5.22, 5.65), (5.39, 5.55), (5.55, 5.44), (5.7, 5.32), (5.85, 5.19), (5.99, 5.04), (6.11, 4.9), (6.23, 4.74), (6.33, 4.57), (6.43, 4.4), (6.51, 4.22), (6.58, 4.03), (6.64, 3.83), (6.69, 3.63), (6.72, 3.43), (6.74, 3.22), (6.75, 3.0), (6.74, 2.78), (6.72, 2.57), (6.69, 2.37), (6.64, 2.17), (6.58, 1.97), (6.51, 1.78), (6.43, 1.6), (6.33, 1.43), (6.23, 1.26), (6.11, 1.1), (5.99, 0.96), (5.85, 0.81), (5.7, 0.68), (5.55, 0.56), (5.39, 0.45), (5.22, 0.35), (5.04, 0.26), (4.85, 0.18), (4.66, 0.11), (4.46, 0.05), (4.25, 0.01), (4.04, -0.03), (3.82, -0.05), (3.6, -0.05)], [(3.6, 0.51), (3.78, 0.52), (3.95, 0.53), (4.12, 0.56), (4.28, 0.6), (4.44, 0.64), (4.6, 0.7), (4.75, 0.76), (4.89, 0.84), (5.03, 0.92), (5.16, 1.01), (5.28, 1.11), (5.4, 1.22), (5.5, 1.34), (5.6, 1.46), (5.7, 1.59), (5.78, 1.72), (5.86, 1.86), (5.92, 2.01), (5.98, 2.16), (6.03, 2.32), (6.06, 2.48), (6.09, 2.65), (6.11, 2.82), (6.11, 3.0), (6.11, 3.18), (6.09, 3.35), (6.06, 3.52), (6.03, 3.68), (5.98, 3.84), (5.92, 3.99), (5.86, 4.14), (5.78, 4.28), (5.7, 4.41), (5.6, 4.54), (5.5, 4.66), (5.4, 4.78), (5.28, 4.89), (5.16, 4.99), (5.03, 5.08), (4.89, 5.16), (4.75, 5.24), (4.6, 5.3), (4.44, 5.36), (4.28, 5.4), (4.12, 5.44), (3.95, 5.47), (3.78, 5.48), (3.6, 5.49), (3.42, 5.48), (3.25, 5.47), (3.08, 5.44), (2.91, 5.4), (2.75, 5.36), (2.6, 5.3), (2.45, 5.24), (2.3, 5.16), (2.17, 5.08), (2.04, 4.99), (1.91, 4.89), (1.8, 4.78), (1.69, 4.66), (1.59, 4.54), (1.49, 4.41), (1.41, 4.28), (1.33, 4.14), (1.26, 3.99), (1.21, 3.84), (1.16, 3.68), (1.12, 3.52), (1.09, 3.35), (1.08, 3.18), (1.07, 3.0), (1.08, 2.83), (1.09, 2.65), (1.12, 2.49), (1.16, 2.33), (1.21, 2.17), (1.26, 2.01), (1.33, 1.87), (1.41, 1.72), (1.49, 1.59), (1.59, 1.46), (1.69, 1.34), (1.8, 1.22), (1.91, 1.11), (2.04, 1.01), (2.17, 0.92), (2.3, 0.84), (2.45, 0.76), (2.6, 0.7), (2.75, 0.64), (2.91, 0.6), (3.08, 0.56), (3.25, 0.53), (3.42, 0.52), (3.6, 0.51)]]),

    'P': (6.15, [[(0.98, 0.0), (0.98, 6.0), (3.22, 6.0), (3.47, 5.99), (3.71, 5.97), (3.93, 5.94), (4.14, 5.89), (4.35, 5.83), (4.53, 5.76), (4.71, 5.67), (4.87, 5.57), (5.02, 5.46), (5.15, 5.33), (5.27, 5.2), (5.38, 5.05), (5.47, 4.89), (5.54, 4.73), (5.6, 4.55), (5.64, 4.36), (5.67, 4.15), (5.67, 3.94), (5.67, 3.74), (5.64, 3.54), (5.6, 3.35), (5.54, 3.18), (5.47, 3.01), (5.38, 2.85), (5.27, 2.7), (5.15, 2.57), (5.02, 2.44), (4.87, 2.33), (4.71, 2.23), (4.53, 2.14), (4.35, 2.07), (4.14, 2.0), (3.93, 1.96), (3.71, 1.92), (3.47, 1.9), (3.22, 1.89), (1.33, 1.89), (1.61, 2.19), (1.61, 0.0), (0.98, 0.0)], [(1.61, 2.14), (1.33, 2.45), (3.21, 2.45), (3.49, 2.46), (3.76, 2.49), (4.0, 2.55), (4.21, 2.62), (4.41, 2.72), (4.57, 2.84), (4.72, 2.98), (4.83, 3.14), (4.92, 3.31), (4.99, 3.5), (5.03, 3.71), (5.04, 3.94), (5.03, 4.17), (4.99, 4.39), (4.92, 4.58), (4.83, 4.76), (4.72, 4.92), (4.57, 5.06), (4.41, 5.18), (4.21, 5.28), (4.0, 5.35), (3.76, 5.41), (3.49, 5.44), (3.21, 5.45), (1.33, 5.45), (1.61, 5.75), (1.61, 2.14)]]),

    'Q': (7.19, [[(3.6, -0.05), (3.38, -0.05), (3.16, -0.03), (2.95, 0.01), (2.74, 0.05), (2.54, 0.11), (2.34, 0.18), (2.16, 0.26), (1.98, 0.35), (1.8, 0.45), (1.64, 0.56), (1.49, 0.69), (1.34, 0.82), (1.21, 0.96), (1.08, 1.11), (0.96, 1.27), (0.86, 1.43), (0.77, 1.61), (0.68, 1.79), (0.61, 1.97), (0.55, 2.17), (0.5, 2.37), (0.47, 2.57), (0.45, 2.78), (0.45, 3.0), (0.45, 3.22), (0.47, 3.43), (0.5, 3.63), (0.55, 3.83), (0.61, 4.03), (0.68, 4.21), (0.77, 4.39), (0.86, 4.57), (0.96, 4.73), (1.08, 4.89), (1.21, 5.04), (1.34, 5.18), (1.49, 5.31), (1.64, 5.44), (1.8, 5.55), (1.97, 5.65), (2.15, 5.74), (2.34, 5.82), (2.53, 5.89), (2.74, 5.95), (2.94, 5.99), (3.16, 6.03), (3.37, 6.05), (3.6, 6.05), (3.82, 6.05), (4.04, 6.03), (4.25, 5.99), (4.46, 5.95), (4.66, 5.89), (4.85, 5.82), (5.04, 5.74), (5.22, 5.65), (5.39, 5.55), (5.55, 5.44), (5.7, 5.32), (5.85, 5.19), (5.99, 5.04), (6.11, 4.9), (6.23, 4.74), (6.33, 4.57), (6.43, 4.4), (6.51, 4.22), (6.58, 4.03), (6.64, 3.83), (6.69, 3.63), (6.72, 3.43), (6.74, 3.22), (6.75, 3.0), (6.74, 2.78), (6.72, 2.57), (6.69, 2.37), (6.64, 2.17), (6.58, 1.97), (6.51, 1.78), (6.43, 1.6), (6.33, 1.43), (6.23, 1.26), (6.11, 1.1), (5.99, 0.96), (5.85, 0.81), (5.7, 0.68), (5.55, 0.56), (5.39, 0.45), (5.22, 0.35), (5.04, 0.26), (4.85, 0.18), (4.66, 0.11), (4.46, 0.05), (4.25, 0.01), (4.04, -0.03), (3.82, -0.05), (3.6, -0.05)], [(5.56, -1.19), (5.47, -1.19), (5.38, -1.18), (5.29, -1.17), (5.2, -1.16), (5.12, -1.14), (5.03, -1.12), (4.95, -1.1), (4.86, -1.07), (4.77, -1.03), (4.69, -1.0), (4.6, -0.95), (4.51, -0.9), (4.43, -0.85), (4.34, -0.79), (4.25, -0.73), (4.16, -0.66), (4.07, -0.59), (3.98, -0.51), (3.88, -0.43), (3.79, -0.34), (3.69, -0.25), (3.59, -0.15), (3.48, -0.04), (3.38, 0.07), (4.07, 0.24), (4.16, 0.14), (4.25, 0.04), (4.33, -0.05), (4.42, -0.13), (4.51, -0.21), (4.59, -0.28), (4.67, -0.35), (4.76, -0.41), (4.84, -0.46), (4.92, -0.51), (5.01, -0.55), (5.09, -0.59), (5.17, -0.62), (5.25, -0.64), (5.33, -0.66), (5.41, -0.67), (5.49, -0.68), (5.57, -0.69), (5.79, -0.67), (6.0, -0.62), (6.19, -0.55), (6.38, -0.44), (6.55, -0.3), (6.71, -0.14), (7.02, -0.51), (6.82, -0.72), (6.61, -0.89), (6.37, -1.02), (6.12, -1.12), (5.85, -1.17), (5.56, -1.19)], [(3.6, 0.51), (3.78, 0.52), (3.95, 0.53), (4.12, 0.56), (4.28, 0.6), (4.44, 0.64), (4.6, 0.7), (4.75, 0.76), (4.89, 0.84), (5.03, 0.92), (5.16, 1.01), (5.28, 1.12), (5.4, 1.23), (5.5, 1.34), (5.6, 1.47), (5.7, 1.6), (5.78, 1.73), (5.86, 1.87), (5.92, 2.02), (5.98, 2.17), (6.03, 2.33), (6.06, 2.49), (6.09, 2.65), (6.11, 2.83), (6.11, 3.0), (6.11, 3.18), (6.09, 3.35), (6.06, 3.52), (6.03, 3.68), (5.98, 3.84), (5.92, 3.99), (5.86, 4.14), (5.78, 4.28), (5.7, 4.41), (5.6, 4.54), (5.5, 4.66), (5.4, 4.78), (5.28, 4.89), (5.16, 4.99), (5.03, 5.08), (4.89, 5.16), (4.75, 5.24), (4.6, 5.3), (4.44, 5.36), (4.28, 5.4), (4.12, 5.44), (3.95, 5.47), (3.78, 5.48), (3.6, 5.49), (3.42, 5.48), (3.25, 5.47), (3.08, 5.44), (2.91, 5.4), (2.75, 5.36), (2.6, 5.3), (2.45, 5.24), (2.3, 5.16), (2.17, 5.08), (2.04, 4.99), (1.91, 4.89), (1.8, 4.78), (1.69, 4.66), (1.59, 4.54), (1.49, 4.41), (1.41, 4.28), (1.33, 4.14), (1.26, 3.99), (1.21, 3.84), (1.16, 3.68), (1.12, 3.52), (1.09, 3.35), (1.08, 3.18), (1.07, 3.0), (1.08, 2.83), (1.09, 2.65), (1.12, 2.49), (1.16, 2.33), (1.21, 2.17), (1.26, 2.02), (1.33, 1.87), (1.41, 1.73), (1.49, 1.6), (1.59, 1.47), (1.69, 1.34), (1.8, 1.23), (1.91, 1.12), (2.04, 1.01), (2.17, 0.92), (2.3, 0.84), (2.45, 0.76), (2.6, 0.7), (2.75, 0.64), (2.91, 0.6), (3.08, 0.56), (3.25, 0.53), (3.42, 0.52), (3.6, 0.51)]]),

    'R': (6.2, [[(0.98, 0.0), (0.98, 6.0), (3.22, 6.0), (3.59, 5.98), (3.93, 5.94), (4.24, 5.86), (4.53, 5.76), (4.79, 5.62), (5.02, 5.46), (5.22, 5.26), (5.38, 5.05), (5.51, 4.81), (5.6, 4.54), (5.66, 4.25), (5.67, 3.94), (5.67, 3.74), (5.64, 3.54), (5.6, 3.35), (5.54, 3.18), (5.47, 3.01), (5.38, 2.85), (5.27, 2.7), (5.15, 2.57), (5.02, 2.45), (4.87, 2.33), (4.71, 2.23), (4.53, 2.15), (4.35, 2.07), (4.14, 2.01), (3.93, 1.96), (3.71, 1.93), (3.47, 1.91), (3.22, 1.9), (1.33, 1.9), (1.61, 2.19), (1.61, 0.0), (0.98, 0.0)], [(5.07, 0.0), (3.53, 2.18), (4.22, 2.18), (5.77, 0.0), (5.07, 0.0)], [(1.61, 2.14), (1.33, 2.44), (3.21, 2.44), (3.49, 2.45), (3.76, 2.49), (4.0, 2.54), (4.21, 2.62), (4.41, 2.72), (4.57, 2.84), (4.72, 2.98), (4.83, 3.14), (4.92, 3.31), (4.99, 3.5), (5.03, 3.71), (5.04, 3.94), (5.03, 4.17), (4.99, 4.39), (4.92, 4.58), (4.83, 4.76), (4.72, 4.92), (4.57, 5.06), (4.41, 5.18), (4.21, 5.28), (4.0, 5.35), (3.76, 5.41), (3.49, 5.44), (3.21, 5.45), (1.33, 5.45), (1.61, 5.75), (1.61, 2.14)]]),

    'S': (5.27, [[(2.63, -0.05), (2.41, -0.05), (2.19, -0.03), (1.98, 0.0), (1.76, 0.05), (1.56, 0.1), (1.35, 0.17), (1.15, 0.24), (0.97, 0.33), (0.81, 0.42), (0.66, 0.51), (0.52, 0.62), (0.4, 0.73), (0.65, 1.22), (0.76, 1.12), (0.89, 1.02), (1.02, 0.93), (1.17, 0.85), (1.33, 0.77), (1.5, 0.7), (1.68, 0.63), (1.87, 0.58), (2.05, 0.54), (2.24, 0.51), (2.44, 0.49), (2.63, 0.49), (2.81, 0.49), (2.99, 0.5), (3.14, 0.52), (3.29, 0.55), (3.43, 0.59), (3.55, 0.63), (3.67, 0.68), (3.77, 0.74), (3.86, 0.8), (3.94, 0.86), (4.01, 0.93), (4.08, 1.01), (4.13, 1.09), (4.17, 1.18), (4.2, 1.26), (4.22, 1.35), (4.24, 1.45), (4.24, 1.54), (4.24, 1.66), (4.22, 1.76), (4.19, 1.86), (4.15, 1.95), (4.1, 2.03), (4.04, 2.11), (3.97, 2.18), (3.89, 2.24), (3.81, 2.3), (3.72, 2.35), (3.62, 2.4), (3.51, 2.45), (3.4, 2.49), (3.29, 2.53), (3.17, 2.56), (3.05, 2.6), (2.92, 2.63), (2.79, 2.67), (2.66, 2.7), (2.53, 2.73), (2.4, 2.76), (2.27, 2.8), (2.14, 2.83), (2.01, 2.87), (1.88, 2.9), (1.75, 2.95), (1.63, 2.99), (1.51, 3.04), (1.39, 3.1), (1.28, 3.15), (1.18, 3.22), (1.08, 3.29), (0.98, 3.36), (0.9, 3.45), (0.82, 3.53), (0.75, 3.63), (0.69, 3.73), (0.64, 3.85), (0.6, 3.97), (0.57, 4.11), (0.55, 4.25), (0.55, 4.41), (0.56, 4.55), (0.57, 4.69), (0.61, 4.83), (0.65, 4.97), (0.71, 5.1), (0.78, 5.22), (0.87, 5.34), (0.97, 5.46), (1.08, 5.56), (1.21, 5.66), (1.35, 5.74), (1.51, 5.82), (1.68, 5.89), (1.86, 5.95), (2.07, 5.99), (2.28, 6.03), (2.51, 6.05), (2.76, 6.05), (2.93, 6.05), (3.1, 6.04), (3.26, 6.02), (3.43, 5.99), (3.6, 5.95), (3.76, 5.91), (3.92, 5.86), (4.08, 5.8), (4.23, 5.74), (4.36, 5.67), (4.5, 5.6), (4.62, 5.52), (4.41, 5.01), (4.28, 5.1), (4.14, 5.17), (4.01, 5.24), (3.87, 5.3), (3.73, 5.35), (3.59, 5.39), (3.44, 5.43), (3.3, 5.46), (3.16, 5.48), (3.02, 5.5), (2.89, 5.51), (2.75, 5.51), (2.58, 5.51), (2.41, 5.5), (2.26, 5.48), (2.12, 5.45), (1.98, 5.41), (1.86, 5.37), (1.75, 5.31), (1.65, 5.26), (1.55, 5.2), (1.47, 5.13), (1.4, 5.05), (1.34, 4.98), (1.29, 4.89), (1.25, 4.81), (1.22, 4.72), (1.19, 4.62), (1.18, 4.52), (1.17, 4.42), (1.18, 4.31), (1.2, 4.2), (1.22, 4.11), (1.26, 4.02), (1.31, 3.93), (1.38, 3.86), (1.45, 3.79), (1.52, 3.72), (1.61, 3.67), (1.7, 3.61), (1.8, 3.57), (1.91, 3.52), (2.02, 3.48), (2.13, 3.45), (2.25, 3.41), (2.38, 3.37), (2.5, 3.34), (2.63, 3.31), (2.76, 3.28), (2.89, 3.24), (3.02, 3.21), (3.16, 3.18), (3.29, 3.14), (3.42, 3.1), (3.54, 3.06), (3.67, 3.02), (3.79, 2.98), (3.91, 2.93), (4.02, 2.87), (4.14, 2.82), (4.24, 2.75), (4.34, 2.69), (4.43, 2.61), (4.52, 2.53), (4.6, 2.44), (4.67, 2.35), (4.73, 2.25), (4.78, 2.13), (4.82, 2.01), (4.85, 1.88), (4.86, 1.74), (4.87, 1.59), (4.86, 1.44), (4.84, 1.3), (4.81, 1.16), (4.76, 1.03), (4.7, 0.9), (4.63, 0.78), (4.54, 0.66), (4.44, 0.54), (4.33, 0.44), (4.2, 0.34), (4.05, 0.26), (3.9, 0.18), (3.72, 0.11), (3.54, 0.05), (3.33, 0.01), (3.11, -0.03), (2.88, -0.05), (2.63, -0.05)]]),

    'T': (4.92, [[(2.14, 0.0), (2.14, 5.45), (0.03, 5.45), (0.03, 6.0), (4.89, 6.0), (4.89, 5.45), (2.78, 5.45), (2.78, 0.0), (2.14, 0.0)]]),

    'U': (6.79, [[(3.39, -0.05), (3.03, -0.03), (2.68, 0.02), (2.37, 0.11), (2.08, 0.24), (1.82, 0.41), (1.59, 0.61), (1.38, 0.85), (1.22, 1.12), (1.09, 1.43), (1.0, 1.77), (0.94, 2.15), (0.93, 2.56), (0.93, 6.0), (1.56, 6.0), (1.56, 2.59), (1.57, 2.25), (1.61, 1.94), (1.68, 1.67), (1.77, 1.42), (1.89, 1.2), (2.04, 1.02), (2.21, 0.87), (2.4, 0.74), (2.62, 0.64), (2.86, 0.57), (3.11, 0.53), (3.39, 0.51), (3.68, 0.53), (3.94, 0.57), (4.18, 0.64), (4.39, 0.74), (4.59, 0.87), (4.76, 1.02), (4.9, 1.2), (5.02, 1.42), (5.12, 1.67), (5.18, 1.94), (5.22, 2.25), (5.24, 2.59), (5.24, 6.0), (5.85, 6.0), (5.85, 2.56), (5.84, 2.15), (5.78, 1.77), (5.69, 1.43), (5.56, 1.12), (5.4, 0.85), (5.2, 0.61), (4.97, 0.41), (4.71, 0.24), (4.42, 0.11), (4.11, 0.02), (3.76, -0.03), (3.39, -0.05)]]),

    'V': (5.98, [[(2.68, 0.0), (0.03, 6.0), (0.71, 6.0), (3.2, 0.35), (2.82, 0.35), (5.32, 6.0), (5.97, 6.0), (3.31, 0.0), (2.68, 0.0)]]),

    'W': (9.52, [[(2.34, 0.0), (0.32, 6.0), (0.97, 6.0), (2.86, 0.35), (2.54, 0.35), (4.49, 6.0), (5.07, 6.0), (7.0, 0.35), (6.69, 0.35), (8.61, 6.0), (9.21, 6.0), (7.19, 0.0), (6.52, 0.0), (4.68, 5.36), (4.85, 5.36), (3.0, 0.0), (2.34, 0.0)]]),

    'X': (5.62, [[(0.15, 0.0), (2.61, 3.33), (2.61, 2.84), (0.29, 6.0), (1.02, 6.0), (2.97, 3.36), (2.68, 3.35), (4.63, 6.0), (5.31, 6.0), (3.03, 2.88), (3.03, 3.33), (5.48, 0.0), (4.74, 0.0), (2.67, 2.82), (2.93, 2.82), (0.87, 0.0), (0.15, 0.0)]]),

    'Y': (5.44, [[(2.41, 0.0), (2.41, 2.23), (2.55, 1.83), (0.01, 6.0), (0.69, 6.0), (2.92, 2.34), (2.56, 2.34), (4.8, 6.0), (5.43, 6.0), (2.89, 1.83), (3.03, 2.23), (3.03, 0.0), (2.41, 0.0)]]),

    'Z': (5.58, [[(0.39, 0.0), (0.39, 0.44), (4.55, 5.69), (4.62, 5.45), (0.45, 5.45), (0.45, 6.0), (5.2, 6.0), (5.2, 5.56), (1.05, 0.31), (0.97, 0.55), (5.31, 0.55), (5.31, 0.0), (0.39, 0.0)]]),

    '[': (2.73, [[(0.98, -1.66), (0.98, 6.36), (2.55, 6.36), (2.55, 5.85), (1.59, 5.85), (1.59, -1.16), (2.55, -1.16), (2.55, -1.66), (0.98, -1.66)]]),

    ']': (2.73, [[(0.18, -1.66), (0.18, -1.16), (1.14, -1.16), (1.14, 5.85), (0.18, 5.85), (0.18, 6.36), (1.75, 6.36), (1.75, -1.66), (0.18, -1.66)]]),

    '_': (4.29, [[(0.0, -0.41), (0.0, 0.0), (4.29, 0.0), (4.29, -0.41), (0.0, -0.41)]]),

    'Ё': (5.65, [[(1.01, 0.0), (1.01, 6.0), (5.13, 6.0), (5.13, 5.45), (1.65, 5.45), (1.65, 0.55), (5.25, 0.55), (5.25, 0.0), (1.01, 0.0)], [(1.58, 2.78), (1.58, 3.32), (4.75, 3.32), (4.75, 2.78), (1.58, 2.78)], [(3.83, 6.69), (3.78, 6.69), (3.74, 6.7), (3.69, 6.71), (3.65, 6.73), (3.61, 6.76), (3.57, 6.79), (3.54, 6.82), (3.51, 6.86), (3.49, 6.91), (3.48, 6.95), (3.47, 7.0), (3.46, 7.05), (3.47, 7.11), (3.48, 7.16), (3.49, 7.2), (3.51, 7.24), (3.54, 7.28), (3.57, 7.32), (3.61, 7.35), (3.65, 7.38), (3.69, 7.4), (3.74, 7.41), (3.78, 7.42), (3.83, 7.42), (3.88, 7.42), (3.93, 7.41), (3.97, 7.4), (4.02, 7.38), (4.06, 7.35), (4.09, 7.32), (4.13, 7.28), (4.15, 7.24), (4.17, 7.2), (4.19, 7.16), (4.2, 7.11), (4.2, 7.05), (4.2, 7.0), (4.19, 6.95), (4.17, 6.91), (4.15, 6.86), (4.13, 6.82), (4.09, 6.79), (4.06, 6.76), (4.02, 6.73), (3.97, 6.71), (3.93, 6.7), (3.88, 6.69), (3.83, 6.69)], [(2.31, 6.69), (2.26, 6.69), (2.21, 6.7), (2.16, 6.71), (2.12, 6.73), (2.08, 6.76), (2.04, 6.79), (2.01, 6.82), (1.98, 6.86), (1.96, 6.91), (1.95, 6.95), (1.94, 7.0), (1.94, 7.05), (1.94, 7.11), (1.95, 7.16), (1.96, 7.2), (1.98, 7.24), (2.01, 7.28), (2.04, 7.32), (2.08, 7.35), (2.12, 7.38), (2.16, 7.4), (2.21, 7.41), (2.26, 7.42), (2.31, 7.42), (2.35, 7.42), (2.4, 7.41), (2.44, 7.4), (2.48, 7.38), (2.52, 7.35), (2.56, 7.32), (2.6, 7.28), (2.62, 7.24), (2.65, 7.2), (2.66, 7.16), (2.67, 7.11), (2.67, 7.05), (2.67, 7.0), (2.66, 6.95), (2.65, 6.91), (2.62, 6.86), (2.6, 6.82), (2.56, 6.79), (2.52, 6.76), (2.48, 6.73), (2.44, 6.71), (2.4, 6.7), (2.35, 6.69), (2.31, 6.69)]]),

    'А': (6.38, [[(0.13, 0.0), (2.87, 6.0), (3.5, 6.0), (6.24, 0.0), (5.57, 0.0), (3.05, 5.63), (3.31, 5.63), (0.79, 0.0), (0.13, 0.0)], [(1.21, 1.6), (1.4, 2.12), (4.89, 2.12), (5.07, 1.6), (1.21, 1.6)]]),

    'Б': (6.22, [[(1.01, 0.0), (1.01, 6.0), (5.4, 6.0), (5.4, 5.46), (1.64, 5.46), (1.64, 3.5), (3.6, 3.5), (3.94, 3.49), (4.25, 3.45), (4.54, 3.39), (4.79, 3.3), (5.02, 3.2), (5.22, 3.06), (5.38, 2.91), (5.52, 2.73), (5.63, 2.53), (5.71, 2.31), (5.75, 2.06), (5.77, 1.79), (5.75, 1.51), (5.7, 1.26), (5.62, 1.03), (5.5, 0.82), (5.35, 0.63), (5.17, 0.46), (4.96, 0.32), (4.72, 0.21), (4.45, 0.12), (4.15, 0.05), (3.82, 0.01), (3.46, 0.0), (1.01, 0.0)], [(1.64, 0.51), (3.45, 0.51), (3.72, 0.51), (3.96, 0.54), (4.18, 0.59), (4.38, 0.65), (4.56, 0.73), (4.71, 0.83), (4.84, 0.94), (4.95, 1.07), (5.03, 1.22), (5.09, 1.39), (5.12, 1.57), (5.13, 1.77), (5.09, 2.14), (4.95, 2.45), (4.71, 2.69), (4.39, 2.86), (3.97, 2.96), (3.45, 2.99), (1.64, 2.99), (1.64, 0.51)]]),

    'В': (6.42, [[(1.01, 0.0), (1.01, 6.0), (3.51, 6.0), (3.81, 5.99), (4.09, 5.96), (4.36, 5.9), (4.59, 5.83), (4.81, 5.73), (5.0, 5.61), (5.17, 5.47), (5.3, 5.31), (5.41, 5.13), (5.49, 4.93), (5.53, 4.71), (5.55, 4.47), (5.53, 4.23), (5.49, 4.01), (5.42, 3.81), (5.31, 3.63), (5.18, 3.48), (5.02, 3.34), (4.84, 3.22), (4.64, 3.13), (4.42, 3.05), (4.18, 3.0), (3.93, 2.97), (3.65, 2.96), (3.8, 3.17), (4.12, 3.16), (4.41, 3.13), (4.68, 3.07), (4.92, 3.0), (5.14, 2.9), (5.32, 2.78), (5.48, 2.64), (5.61, 2.47), (5.71, 2.29), (5.79, 2.09), (5.83, 1.86), (5.85, 1.62), (5.83, 1.37), (5.79, 1.14), (5.71, 0.94), (5.6, 0.75), (5.47, 0.58), (5.3, 0.42), (5.1, 0.29), (4.88, 0.19), (4.62, 0.11), (4.33, 0.05), (4.02, 0.01), (3.67, 0.0), (1.01, 0.0)], [(1.64, 0.51), (3.67, 0.51), (3.91, 0.51), (4.14, 0.54), (4.34, 0.58), (4.52, 0.63), (4.68, 0.7), (4.83, 0.79), (4.95, 0.89), (5.04, 1.01), (5.12, 1.15), (5.18, 1.3), (5.21, 1.47), (5.22, 1.66), (5.21, 1.85), (5.18, 2.02), (5.12, 2.17), (5.04, 2.3), (4.95, 2.42), (4.83, 2.52), (4.68, 2.6), (4.52, 2.67), (4.34, 2.73), (4.14, 2.76), (3.91, 2.79), (3.67, 2.79), (1.64, 2.79), (1.64, 0.51)], [(1.64, 3.28), (3.47, 3.28), (3.69, 3.29), (3.9, 3.31), (4.09, 3.35), (4.25, 3.41), (4.41, 3.48), (4.54, 3.56), (4.65, 3.66), (4.75, 3.78), (4.82, 3.91), (4.87, 4.05), (4.9, 4.21), (4.91, 4.39), (4.9, 4.56), (4.87, 4.72), (4.82, 4.87), (4.75, 5.0), (4.65, 5.12), (4.54, 5.22), (4.41, 5.3), (4.25, 5.37), (4.09, 5.42), (3.9, 5.46), (3.69, 5.49), (3.47, 5.49), (1.64, 5.49), (1.64, 3.28)]]),

    'Г': (4.9, [[(1.01, 0.0), (1.01, 6.0), (4.83, 6.0), (4.83, 5.45), (1.47, 5.45), (1.63, 5.61), (1.64, 0.0), (1.01, 0.0)]]),

    'Д': (6.81, [[(1.01, 0.42), (0.32, 0.55), (0.43, 0.55), (0.53, 0.57), (0.63, 0.6), (0.72, 0.65), (0.81, 0.72), (0.89, 0.8), (0.96, 0.89), (1.03, 1.0), (1.09, 1.12), (1.14, 1.25), (1.19, 1.39), (1.24, 1.54), (1.28, 1.71), (1.31, 1.88), (1.35, 2.06), (1.38, 2.26), (1.4, 2.46), (1.42, 2.67), (1.44, 2.88), (1.46, 3.11), (1.47, 3.33), (1.49, 3.57), (1.5, 3.81), (1.51, 4.05), (1.58, 6.0), (5.62, 6.0), (5.62, 0.3), (5.0, 0.3), (5.0, 5.45), (2.13, 5.45), (2.07, 3.99), (2.06, 3.77), (2.05, 3.55), (2.04, 3.33), (2.03, 3.12), (2.01, 2.9), (1.99, 2.7), (1.97, 2.49), (1.95, 2.3), (1.92, 2.11), (1.89, 1.92), (1.86, 1.75), (1.82, 1.58), (1.78, 1.42), (1.74, 1.27), (1.69, 1.13), (1.63, 1.01), (1.58, 0.89), (1.51, 0.78), (1.45, 0.68), (1.37, 0.6), (1.29, 0.54), (1.2, 0.48), (1.11, 0.44), (1.01, 0.42)], [(0.09, -1.35), (0.1, 0.55), (6.52, 0.55), (6.52, -1.35), (5.93, -1.35), (5.93, 0.0), (0.69, 0.0), (0.69, -1.35), (0.09, -1.35)]]),

    'Е': (5.65, [[(1.01, 0.0), (1.01, 6.0), (5.13, 6.0), (5.13, 5.45), (1.65, 5.45), (1.65, 0.55), (5.25, 0.55), (5.25, 0.0), (1.01, 0.0)], [(1.58, 2.78), (1.58, 3.32), (4.75, 3.32), (4.75, 2.78), (1.58, 2.78)]]),

    'Ж': (8.67, [[(7.72, 0.0), (5.73, 2.99), (6.27, 3.3), (8.46, 0.0), (7.72, 0.0)], [(0.21, 0.0), (2.4, 3.3), (2.94, 2.99), (0.94, 0.0), (0.21, 0.0)], [(2.37, 2.93), (0.36, 6.0), (1.05, 6.0), (2.95, 3.03), (2.37, 2.93)], [(2.5, 2.75), (2.5, 3.31), (4.22, 3.31), (4.22, 2.75), (2.5, 2.75)], [(4.03, 0.0), (4.03, 6.0), (4.65, 6.0), (4.65, 0.0), (4.03, 0.0)], [(4.45, 2.75), (4.45, 3.31), (6.16, 3.31), (6.16, 2.75), (4.45, 2.75)], [(6.29, 2.93), (5.71, 3.03), (7.62, 6.0), (8.31, 6.0), (6.29, 2.93)]]),

    'З': (5.32, [[(2.37, -0.05), (2.12, -0.05), (1.89, -0.03), (1.66, -0.0), (1.44, 0.03), (1.23, 0.08), (1.02, 0.14), (0.82, 0.21), (0.64, 0.29), (0.47, 0.37), (0.31, 0.47), (0.17, 0.57), (0.03, 0.69), (0.27, 1.17), (0.4, 1.06), (0.53, 0.97), (0.67, 0.88), (0.83, 0.8), (0.99, 0.73), (1.17, 0.67), (1.35, 0.61), (1.54, 0.57), (1.74, 0.53), (1.94, 0.51), (2.16, 0.49), (2.37, 0.49), (2.67, 0.5), (2.94, 0.53), (3.18, 0.57), (3.4, 0.64), (3.58, 0.72), (3.75, 0.82), (3.88, 0.93), (3.99, 1.06), (4.08, 1.21), (4.14, 1.36), (4.18, 1.53), (4.19, 1.71), (4.19, 1.83), (4.17, 1.95), (4.14, 2.06), (4.1, 2.16), (4.05, 2.26), (3.99, 2.35), (3.92, 2.43), (3.84, 2.51), (3.75, 2.57), (3.65, 2.63), (3.55, 2.68), (3.43, 2.73), (3.31, 2.77), (3.18, 2.8), (3.05, 2.82), (2.9, 2.84), (2.75, 2.85), (2.6, 2.85), (1.23, 2.85), (1.23, 3.37), (2.57, 3.37), (2.78, 3.38), (2.97, 3.4), (3.14, 3.43), (3.3, 3.48), (3.45, 3.55), (3.57, 3.63), (3.68, 3.72), (3.77, 3.82), (3.84, 3.94), (3.89, 4.08), (3.92, 4.22), (3.93, 4.38), (3.93, 4.5), (3.91, 4.62), (3.88, 4.73), (3.84, 4.83), (3.78, 4.93), (3.72, 5.01), (3.64, 5.09), (3.55, 5.17), (3.46, 5.23), (3.36, 5.29), (3.26, 5.34), (3.14, 5.38), (3.02, 5.41), (2.9, 5.44), (2.77, 5.47), (2.64, 5.48), (2.5, 5.49), (2.37, 5.49), (2.26, 5.49), (2.15, 5.49), (2.05, 5.48), (1.94, 5.47), (1.83, 5.45), (1.72, 5.43), (1.61, 5.41), (1.5, 5.39), (1.4, 5.36), (1.29, 5.33), (1.19, 5.3), (1.08, 5.26), (0.98, 5.22), (0.89, 5.18), (0.79, 5.14), (0.7, 5.1), (0.61, 5.05), (0.52, 5.0), (0.33, 5.5), (0.48, 5.59), (0.63, 5.67), (0.79, 5.74), (0.96, 5.8), (1.13, 5.86), (1.3, 5.91), (1.48, 5.95), (1.66, 5.98), (1.83, 6.01), (2.01, 6.03), (2.19, 6.04), (2.37, 6.04), (2.51, 6.04), (2.65, 6.03), (2.79, 6.02), (2.93, 6.0), (3.06, 5.98), (3.2, 5.95), (3.33, 5.91), (3.45, 5.87), (3.57, 5.83), (3.68, 5.78), (3.79, 5.72), (3.9, 5.66), (4.0, 5.59), (4.09, 5.51), (4.18, 5.43), (4.25, 5.35), (4.33, 5.26), (4.39, 5.16), (4.44, 5.06), (4.49, 4.95), (4.52, 4.83), (4.55, 4.71), (4.56, 4.59), (4.57, 4.46), (4.56, 4.32), (4.55, 4.19), (4.52, 4.06), (4.48, 3.94), (4.43, 3.82), (4.38, 3.71), (4.31, 3.61), (4.23, 3.51), (4.14, 3.42), (4.04, 3.34), (3.94, 3.26), (3.82, 3.2), (3.7, 3.14), (3.57, 3.09), (3.43, 3.06), (3.29, 3.03), (3.13, 3.01), (2.97, 3.01), (3.02, 3.21), (3.18, 3.2), (3.34, 3.19), (3.49, 3.16), (3.64, 3.13), (3.79, 3.08), (3.93, 3.03), (4.06, 2.96), (4.18, 2.89), (4.3, 2.81), (4.4, 2.71), (4.5, 2.61), (4.58, 2.5), (4.66, 2.38), (4.72, 2.26), (4.76, 2.12), (4.8, 1.98), (4.82, 1.82), (4.83, 1.66), (4.82, 1.5), (4.79, 1.34), (4.75, 1.19), (4.7, 1.05), (4.63, 0.91), (4.54, 0.78), (4.44, 0.65), (4.33, 0.53), (4.19, 0.43), (4.05, 0.33), (3.89, 0.24), (3.72, 0.17), (3.53, 0.1), (3.32, 0.05), (3.11, 0.0), (2.87, -0.03), (2.63, -0.05), (2.37, -0.05)]]),

    'И': (7.06, [[(1.01, 0.0), (1.01, 6.0), (1.64, 6.0), (1.64, 1.03), (5.48, 6.0), (6.05, 6.0), (6.05, 0.0), (5.43, 0.0), (5.43, 4.96), (1.59, 0.0), (1.01, 0.0)]]),

    'Й': (7.06, [[(1.01, 0.0), (1.01, 6.0), (1.64, 6.0), (1.64, 1.03), (5.48, 6.0), (6.05, 6.0), (6.05, 0.0), (5.43, 0.0), (5.43, 4.96), (1.59, 0.0), (1.01, 0.0)], [(3.51, 6.44), (3.31, 6.45), (3.12, 6.47), (2.94, 6.51), (2.78, 6.57), (2.63, 6.64), (2.5, 6.73), (2.38, 6.83), (2.29, 6.95), (2.22, 7.08), (2.16, 7.22), (2.13, 7.38), (2.12, 7.54), (2.59, 7.54), (2.6, 7.43), (2.62, 7.33), (2.66, 7.24), (2.71, 7.15), (2.77, 7.07), (2.85, 7.0), (2.94, 6.94), (3.04, 6.89), (3.14, 6.86), (3.26, 6.83), (3.38, 6.81), (3.51, 6.81), (3.65, 6.81), (3.77, 6.83), (3.89, 6.86), (3.99, 6.89), (4.09, 6.94), (4.18, 7.0), (4.26, 7.07), (4.32, 7.15), (4.37, 7.24), (4.41, 7.33), (4.43, 7.43), (4.44, 7.54), (4.91, 7.54), (4.9, 7.38), (4.86, 7.22), (4.81, 7.08), (4.74, 6.95), (4.64, 6.83), (4.53, 6.73), (4.39, 6.64), (4.25, 6.57), (4.08, 6.51), (3.91, 6.47), (3.72, 6.45), (3.51, 6.44)]]),

    'К': (6.02, [[(5.12, 0.0), (2.81, 2.99), (3.33, 3.3), (5.85, 0.0), (5.12, 0.0)], [(1.01, 0.0), (1.01, 6.0), (1.63, 6.0), (1.63, 0.0), (1.01, 0.0)], [(1.44, 2.75), (1.44, 3.31), (3.32, 3.31), (3.32, 2.75), (1.44, 2.75)], [(3.38, 2.93), (2.79, 3.03), (5.03, 6.0), (5.72, 6.0), (3.38, 2.93)]]),

    'Л': (6.73, [[(0.57, -0.05), (0.53, -0.05), (0.5, -0.05), (0.46, -0.05), (0.42, -0.05), (0.38, -0.04), (0.34, -0.04), (0.31, -0.03), (0.27, -0.03), (0.23, -0.02), (0.18, -0.01), (0.14, -0.0), (0.09, 0.01), (0.15, 0.57), (0.19, 0.56), (0.24, 0.56), (0.29, 0.55), (0.34, 0.54), (0.38, 0.54), (0.43, 0.54), (0.55, 0.55), (0.67, 0.57), (0.78, 0.62), (0.88, 0.68), (0.97, 0.75), (1.05, 0.84), (1.13, 0.96), (1.19, 1.08), (1.26, 1.23), (1.31, 1.4), (1.36, 1.58), (1.41, 1.79), (1.44, 2.01), (1.48, 2.25), (1.5, 2.52), (1.53, 2.8), (1.55, 3.1), (1.56, 3.43), (1.65, 6.0), (5.72, 6.0), (5.72, 0.0), (5.09, 0.0), (5.09, 5.62), (5.25, 5.45), (2.05, 5.45), (2.2, 5.63), (2.13, 3.45), (2.11, 3.15), (2.1, 2.87), (2.08, 2.61), (2.05, 2.35), (2.03, 2.12), (2.0, 1.89), (1.96, 1.68), (1.92, 1.48), (1.88, 1.29), (1.83, 1.11), (1.78, 0.95), (1.72, 0.8), (1.66, 0.66), (1.59, 0.54), (1.52, 0.42), (1.44, 0.32), (1.35, 0.23), (1.26, 0.16), (1.16, 0.09), (1.06, 0.04), (0.95, 0.0), (0.83, -0.03), (0.71, -0.05), (0.57, -0.05)]]),

    'М': (8.25, [[(1.01, 0.0), (1.01, 6.0), (1.53, 6.0), (4.28, 1.32), (4.0, 1.32), (6.72, 6.0), (7.24, 6.0), (7.24, 0.0), (6.63, 0.0), (6.63, 5.05), (6.78, 5.05), (4.28, 0.76), (3.98, 0.76), (1.46, 5.05), (1.62, 5.05), (1.62, 0.0), (1.01, 0.0)]]),

    'Н': (7.04, [[(5.4, 0.0), (5.4, 6.0), (6.03, 6.0), (6.03, 0.0), (5.4, 0.0)], [(1.01, 0.0), (1.01, 6.0), (1.65, 6.0), (1.65, 0.0), (1.01, 0.0)], [(1.58, 2.77), (1.58, 3.33), (5.46, 3.33), (5.46, 2.77), (1.58, 2.77)]]),

    'О': (7.29, [[(3.64, -0.05), (3.42, -0.05), (3.2, -0.03), (2.99, 0.01), (2.78, 0.05), (2.58, 0.11), (2.39, 0.18), (2.2, 0.26), (2.02, 0.35), (1.85, 0.45), (1.68, 0.56), (1.53, 0.69), (1.38, 0.82), (1.25, 0.96), (1.12, 1.11), (1.01, 1.27), (0.9, 1.43), (0.81, 1.61), (0.72, 1.79), (0.65, 1.97), (0.59, 2.17), (0.55, 2.37), (0.51, 2.57), (0.5, 2.78), (0.49, 3.0), (0.5, 3.22), (0.51, 3.43), (0.55, 3.63), (0.59, 3.83), (0.65, 4.03), (0.72, 4.21), (0.81, 4.39), (0.9, 4.57), (1.01, 4.73), (1.12, 4.89), (1.25, 5.04), (1.38, 5.18), (1.53, 5.31), (1.68, 5.44), (1.85, 5.55), (2.02, 5.65), (2.2, 5.74), (2.38, 5.82), (2.58, 5.89), (2.78, 5.95), (2.99, 5.99), (3.2, 6.03), (3.42, 6.05), (3.64, 6.05), (3.87, 6.05), (4.08, 6.03), (4.29, 5.99), (4.5, 5.95), (4.7, 5.89), (4.89, 5.82), (5.08, 5.74), (5.26, 5.65), (5.43, 5.55), (5.59, 5.44), (5.75, 5.32), (5.89, 5.19), (6.03, 5.04), (6.15, 4.9), (6.27, 4.74), (6.37, 4.57), (6.47, 4.4), (6.55, 4.22), (6.62, 4.03), (6.68, 3.83), (6.73, 3.63), (6.76, 3.43), (6.78, 3.22), (6.79, 3.0), (6.78, 2.78), (6.76, 2.57), (6.73, 2.37), (6.68, 2.17), (6.62, 1.97), (6.55, 1.78), (6.47, 1.6), (6.37, 1.43), (6.27, 1.26), (6.15, 1.1), (6.03, 0.96), (5.89, 0.81), (5.75, 0.68), (5.59, 0.56), (5.43, 0.45), (5.26, 0.35), (5.08, 0.26), (4.89, 0.18), (4.7, 0.11), (4.5, 0.05), (4.29, 0.01), (4.08, -0.03), (3.87, -0.05), (3.64, -0.05)], [(3.64, 0.51), (3.82, 0.52), (3.99, 0.53), (4.16, 0.56), (4.33, 0.6), (4.49, 0.64), (4.64, 0.7), (4.79, 0.76), (4.93, 0.84), (5.07, 0.92), (5.2, 1.01), (5.32, 1.11), (5.44, 1.22), (5.55, 1.34), (5.65, 1.46), (5.74, 1.59), (5.82, 1.72), (5.9, 1.86), (5.97, 2.01), (6.02, 2.16), (6.07, 2.32), (6.11, 2.48), (6.13, 2.65), (6.15, 2.82), (6.15, 3.0), (6.15, 3.18), (6.13, 3.35), (6.11, 3.52), (6.07, 3.68), (6.02, 3.84), (5.97, 3.99), (5.9, 4.14), (5.82, 4.28), (5.74, 4.41), (5.65, 4.54), (5.55, 4.66), (5.44, 4.78), (5.32, 4.89), (5.2, 4.99), (5.07, 5.08), (4.93, 5.16), (4.79, 5.24), (4.64, 5.3), (4.49, 5.36), (4.33, 5.4), (4.16, 5.44), (3.99, 5.47), (3.82, 5.48), (3.64, 5.49), (3.47, 5.48), (3.29, 5.47), (3.12, 5.44), (2.96, 5.4), (2.8, 5.36), (2.64, 5.3), (2.49, 5.24), (2.35, 5.16), (2.21, 5.08), (2.08, 4.99), (1.95, 4.89), (1.84, 4.78), (1.73, 4.66), (1.63, 4.54), (1.54, 4.41), (1.45, 4.28), (1.38, 4.14), (1.31, 3.99), (1.25, 3.84), (1.2, 3.68), (1.16, 3.52), (1.14, 3.35), (1.12, 3.18), (1.11, 3.0), (1.12, 2.83), (1.14, 2.65), (1.16, 2.49), (1.2, 2.33), (1.25, 2.17), (1.31, 2.01), (1.38, 1.87), (1.45, 1.72), (1.54, 1.59), (1.63, 1.46), (1.73, 1.34), (1.84, 1.22), (1.95, 1.11), (2.08, 1.01), (2.21, 0.92), (2.35, 0.84), (2.49, 0.76), (2.64, 0.7), (2.8, 0.64), (2.96, 0.6), (3.12, 0.56), (3.29, 0.53), (3.47, 0.52), (3.64, 0.51)]]),

    'П': (7.07, [[(1.01, 0.0), (1.01, 6.0), (6.06, 6.0), (6.06, 0.0), (5.43, 0.0), (5.43, 5.62), (5.6, 5.45), (1.47, 5.45), (1.64, 5.62), (1.64, 0.0), (1.01, 0.0)]]),

    'Р': (6.08, [[(1.01, 0.0), (1.01, 6.0), (3.26, 6.0), (3.51, 5.99), (3.74, 5.97), (3.97, 5.94), (4.18, 5.89), (4.38, 5.83), (4.57, 5.76), (4.74, 5.67), (4.91, 5.57), (5.05, 5.46), (5.19, 5.33), (5.31, 5.2), (5.41, 5.05), (5.5, 4.89), (5.58, 4.73), (5.63, 4.55), (5.68, 4.36), (5.7, 4.15), (5.71, 3.94), (5.7, 3.74), (5.68, 3.54), (5.63, 3.35), (5.58, 3.18), (5.5, 3.01), (5.41, 2.85), (5.31, 2.7), (5.19, 2.57), (5.05, 2.44), (4.91, 2.33), (4.74, 2.23), (4.57, 2.14), (4.38, 2.07), (4.18, 2.0), (3.97, 1.96), (3.74, 1.92), (3.51, 1.9), (3.26, 1.89), (1.36, 1.89), (1.65, 2.19), (1.65, 0.0), (1.01, 0.0)], [(1.65, 2.14), (1.36, 2.45), (3.24, 2.45), (3.53, 2.46), (3.79, 2.49), (4.03, 2.55), (4.25, 2.62), (4.44, 2.72), (4.61, 2.84), (4.75, 2.98), (4.87, 3.14), (4.96, 3.31), (5.02, 3.5), (5.06, 3.71), (5.07, 3.94), (5.06, 4.17), (5.02, 4.39), (4.96, 4.58), (4.87, 4.76), (4.75, 4.92), (4.61, 5.06), (4.44, 5.18), (4.25, 5.28), (4.03, 5.35), (3.79, 5.41), (3.53, 5.44), (3.24, 5.45), (1.36, 5.45), (1.65, 5.75), (1.65, 2.14)]]),

    'С': (6.14, [[(3.63, -0.05), (3.41, -0.05), (3.19, -0.03), (2.98, 0.01), (2.78, 0.05), (2.58, 0.11), (2.38, 0.18), (2.2, 0.26), (2.02, 0.35), (1.85, 0.45), (1.69, 0.56), (1.53, 0.68), (1.39, 0.81), (1.25, 0.96), (1.13, 1.1), (1.01, 1.26), (0.91, 1.43), (0.82, 1.6), (0.73, 1.78), (0.66, 1.97), (0.6, 2.17), (0.56, 2.37), (0.52, 2.57), (0.5, 2.78), (0.5, 3.0), (0.5, 3.22), (0.52, 3.43), (0.56, 3.63), (0.6, 3.83), (0.66, 4.03), (0.73, 4.22), (0.82, 4.4), (0.91, 4.57), (1.02, 4.74), (1.13, 4.9), (1.26, 5.04), (1.39, 5.19), (1.54, 5.32), (1.69, 5.44), (1.85, 5.55), (2.03, 5.65), (2.2, 5.74), (2.39, 5.82), (2.59, 5.89), (2.79, 5.95), (2.99, 5.99), (3.2, 6.03), (3.42, 6.05), (3.64, 6.05), (3.86, 6.05), (4.07, 6.03), (4.28, 6.0), (4.48, 5.95), (4.68, 5.9), (4.87, 5.83), (5.06, 5.75), (5.23, 5.66), (5.4, 5.56), (5.55, 5.44), (5.7, 5.32), (5.84, 5.18), (5.43, 4.77), (5.31, 4.89), (5.18, 5.0), (5.05, 5.1), (4.91, 5.18), (4.77, 5.26), (4.62, 5.32), (4.47, 5.37), (4.32, 5.41), (4.16, 5.44), (4.0, 5.47), (3.83, 5.48), (3.66, 5.49), (3.48, 5.48), (3.31, 5.47), (3.14, 5.44), (2.97, 5.4), (2.81, 5.36), (2.66, 5.3), (2.51, 5.24), (2.36, 5.16), (2.22, 5.08), (2.09, 4.99), (1.97, 4.89), (1.85, 4.78), (1.74, 4.66), (1.64, 4.54), (1.55, 4.41), (1.46, 4.28), (1.38, 4.14), (1.32, 3.99), (1.26, 3.84), (1.21, 3.68), (1.17, 3.52), (1.14, 3.35), (1.13, 3.18), (1.12, 3.0), (1.13, 2.82), (1.14, 2.65), (1.17, 2.48), (1.21, 2.32), (1.26, 2.16), (1.32, 2.01), (1.38, 1.86), (1.46, 1.72), (1.55, 1.59), (1.64, 1.46), (1.74, 1.34), (1.85, 1.22), (1.97, 1.11), (2.09, 1.01), (2.22, 0.92), (2.36, 0.84), (2.51, 0.76), (2.66, 0.7), (2.81, 0.64), (2.97, 0.6), (3.14, 0.56), (3.31, 0.53), (3.48, 0.52), (3.66, 0.51), (3.83, 0.52), (4.0, 0.53), (4.16, 0.56), (4.32, 0.59), (4.47, 0.63), (4.62, 0.69), (4.77, 0.75), (4.91, 0.82), (5.05, 0.91), (5.18, 1.01), (5.31, 1.11), (5.43, 1.23), (5.84, 0.83), (5.7, 0.69), (5.55, 0.56), (5.4, 0.45), (5.23, 0.34), (5.06, 0.25), (4.87, 0.17), (4.67, 0.1), (4.48, 0.05), (4.27, 0.0), (4.06, -0.03), (3.85, -0.05), (3.63, -0.05)]]),

    'Т': (5.04, [[(2.2, 0.0), (2.2, 5.62), (2.37, 5.45), (0.09, 5.45), (0.09, 6.0), (4.94, 6.0), (4.94, 5.45), (2.67, 5.45), (2.83, 5.62), (2.83, 0.0), (2.2, 0.0)]]),

    'У': (5.83, [[(0.73, 0.08), (0.91, 0.59), (1.05, 0.54), (1.19, 0.51), (1.33, 0.49), (1.47, 0.48), (1.6, 0.49), (1.73, 0.51), (1.86, 0.55), (1.98, 0.62), (2.1, 0.71), (2.22, 0.82), (2.33, 0.95), (2.44, 1.11), (2.73, 1.58), (2.79, 1.65), (5.09, 6.0), (5.73, 6.0), (3.0, 0.98), (2.91, 0.81), (2.81, 0.66), (2.7, 0.52), (2.59, 0.4), (2.47, 0.29), (2.35, 0.2), (2.23, 0.12), (2.1, 0.05), (1.97, 0.0), (1.84, -0.04), (1.7, -0.06), (1.56, -0.08), (1.43, -0.08), (1.29, -0.07), (1.15, -0.05), (1.01, -0.02), (0.87, 0.03), (0.73, 0.08)], [(2.78, 1.08), (0.18, 6.0), (0.86, 6.0), (3.12, 1.6), (2.78, 1.08)]]),

    'Ф': (7.86, [[(3.85, 0.41), (3.5, 0.42), (3.17, 0.45), (2.85, 0.49), (2.56, 0.55), (2.28, 0.62), (2.01, 0.72), (1.77, 0.82), (1.54, 0.95), (1.34, 1.09), (1.15, 1.25), (0.99, 1.42), (0.84, 1.6), (0.71, 1.8), (0.61, 2.02), (0.53, 2.25), (0.47, 2.49), (0.44, 2.74), (0.43, 3.01), (0.44, 3.28), (0.47, 3.53), (0.53, 3.77), (0.61, 4.0), (0.71, 4.21), (0.84, 4.41), (0.99, 4.6), (1.15, 4.77), (1.34, 4.92), (1.54, 5.06), (1.77, 5.19), (2.01, 5.3), (2.28, 5.39), (2.56, 5.47), (2.85, 5.53), (3.17, 5.57), (3.5, 5.6), (3.85, 5.61), (3.86, 5.61), (3.87, 5.61), (3.88, 5.61), (3.89, 5.61), (3.9, 5.61), (3.91, 5.61), (3.93, 5.61), (3.94, 5.61), (3.95, 5.61), (3.96, 5.61), (3.97, 5.61), (3.98, 5.61), (3.99, 5.61), (4.0, 5.61), (4.35, 5.6), (4.69, 5.57), (5.0, 5.53), (5.3, 5.47), (5.58, 5.39), (5.85, 5.3), (6.09, 5.19), (6.32, 5.06), (6.52, 4.92), (6.71, 4.77), (6.87, 4.6), (7.02, 4.41), (7.15, 4.21), (7.25, 4.0), (7.33, 3.77), (7.39, 3.53), (7.42, 3.28), (7.43, 3.01), (7.42, 2.74), (7.39, 2.49), (7.33, 2.25), (7.25, 2.02), (7.15, 1.8), (7.02, 1.6), (6.88, 1.42), (6.71, 1.25), (6.53, 1.09), (6.32, 0.95), (6.1, 0.82), (5.85, 0.72), (5.59, 0.62), (5.31, 0.55), (5.02, 0.49), (4.7, 0.45), (4.37, 0.42), (4.03, 0.41), (4.02, 0.41), (4.01, 0.41), (4.0, 0.41), (3.99, 0.41), (3.97, 0.41), (3.96, 0.41), (3.95, 0.41), (3.93, 0.41), (3.92, 0.41), (3.91, 0.41), (3.9, 0.41), (3.88, 0.41), (3.87, 0.41), (3.86, 0.41), (3.85, 0.41)], [(3.92, 0.91), (3.93, 0.91), (3.94, 0.91), (3.95, 0.91), (3.96, 0.91), (3.97, 0.91), (3.98, 0.91), (4.27, 0.92), (4.55, 0.94), (4.81, 0.98), (5.06, 1.02), (5.3, 1.09), (5.52, 1.16), (5.72, 1.25), (5.91, 1.35), (6.08, 1.46), (6.23, 1.59), (6.37, 1.72), (6.49, 1.87), (6.59, 2.03), (6.67, 2.21), (6.74, 2.39), (6.79, 2.59), (6.81, 2.79), (6.82, 3.01), (6.81, 3.23), (6.79, 3.44), (6.74, 3.63), (6.67, 3.82), (6.59, 3.99), (6.48, 4.15), (6.36, 4.3), (6.23, 4.43), (6.07, 4.56), (5.9, 4.67), (5.72, 4.77), (5.52, 4.86), (5.3, 4.93), (5.07, 4.99), (4.82, 5.04), (4.56, 5.07), (4.28, 5.09), (3.99, 5.1), (3.98, 5.1), (3.97, 5.1), (3.96, 5.1), (3.95, 5.1), (3.94, 5.1), (3.93, 5.1), (3.92, 5.1), (3.62, 5.09), (3.34, 5.07), (3.08, 5.04), (2.82, 4.99), (2.59, 4.93), (2.37, 4.86), (2.16, 4.77), (1.97, 4.67), (1.8, 4.56), (1.64, 4.44), (1.5, 4.3), (1.38, 4.15), (1.28, 3.99), (1.19, 3.82), (1.12, 3.63), (1.08, 3.44), (1.05, 3.23), (1.04, 3.01), (1.05, 2.79), (1.08, 2.58), (1.12, 2.38), (1.19, 2.19), (1.28, 2.02), (1.38, 1.86), (1.51, 1.71), (1.65, 1.57), (1.81, 1.45), (1.98, 1.33), (2.17, 1.23), (2.38, 1.15), (2.6, 1.08), (2.84, 1.02), (3.09, 0.97), (3.35, 0.94), (3.63, 0.92), (3.92, 0.91)], [(3.63, -0.21), (3.63, 6.21), (4.23, 6.21), (4.23, -0.21), (3.63, -0.21)]]),

    'Х': (5.57, [[(0.19, 0.0), (2.39, 3.09), (0.34, 6.0), (1.07, 6.0), (2.78, 3.63), (4.47, 6.0), (5.22, 6.0), (3.17, 3.12), (5.38, 0.0), (4.64, 0.0), (2.78, 2.58), (0.92, 0.0), (0.19, 0.0)]]),

    'Ц': (7.09, [[(1.01, 0.0), (1.01, 6.0), (1.64, 6.0), (1.64, 0.55), (5.26, 0.55), (5.26, 6.0), (5.89, 6.0), (5.89, 0.0), (1.01, 0.0)], [(6.25, -1.41), (6.25, 0.17), (6.41, 0.0), (5.26, 0.0), (5.26, 0.55), (6.84, 0.55), (6.84, -1.41), (6.25, -1.41)]]),

    'Ч': (6.13, [[(2.61, 2.07), (2.27, 2.08), (1.95, 2.12), (1.67, 2.19), (1.41, 2.29), (1.17, 2.42), (0.96, 2.58), (0.78, 2.76), (0.64, 2.96), (0.52, 3.19), (0.44, 3.44), (0.39, 3.72), (0.38, 4.02), (0.38, 6.0), (0.99, 6.0), (0.99, 4.09), (1.01, 3.87), (1.04, 3.66), (1.1, 3.47), (1.19, 3.3), (1.3, 3.15), (1.44, 3.01), (1.59, 2.89), (1.77, 2.79), (1.96, 2.72), (2.18, 2.67), (2.41, 2.63), (2.67, 2.62), (2.82, 2.63), (2.98, 2.64), (3.14, 2.65), (3.3, 2.68), (3.46, 2.71), (3.62, 2.75), (3.79, 2.79), (3.95, 2.84), (4.12, 2.9), (4.28, 2.96), (4.45, 3.03), (4.61, 3.1), (4.61, 2.54), (4.44, 2.46), (4.26, 2.4), (4.09, 2.33), (3.92, 2.28), (3.75, 2.23), (3.58, 2.19), (3.41, 2.15), (3.24, 2.12), (3.08, 2.1), (2.92, 2.08), (2.76, 2.07), (2.61, 2.07)], [(4.49, 0.0), (4.49, 6.0), (5.12, 6.0), (5.12, 0.0), (4.49, 0.0)]]),

    'Ш': (9.38, [[(1.01, 0.0), (1.01, 6.0), (1.64, 6.0), (1.64, 0.38), (1.47, 0.55), (4.53, 0.55), (4.38, 0.38), (4.38, 6.0), (5.01, 6.0), (5.01, 0.38), (4.83, 0.55), (7.91, 0.55), (7.74, 0.38), (7.74, 6.0), (8.37, 6.0), (8.37, 0.0), (1.01, 0.0)]]),

    'Щ': (9.57, [[(1.01, 0.0), (1.01, 6.0), (1.64, 6.0), (1.64, 0.38), (1.47, 0.55), (4.53, 0.55), (4.38, 0.38), (4.38, 6.0), (5.01, 6.0), (5.01, 0.38), (4.83, 0.55), (7.91, 0.55), (7.74, 0.38), (7.74, 6.0), (8.37, 6.0), (8.37, 0.0), (1.01, 0.0)], [(8.71, -1.35), (8.71, 0.17), (8.88, 0.0), (7.73, 0.0), (7.73, 0.55), (9.3, 0.55), (9.3, -1.35), (8.71, -1.35)]]),

    'Ъ': (7.03, [[(1.96, 0.0), (1.96, 5.45), (0.09, 5.45), (0.09, 6.0), (2.59, 6.0), (2.59, 3.86), (4.47, 3.86), (4.81, 3.84), (5.12, 3.8), (5.41, 3.74), (5.66, 3.65), (5.89, 3.53), (6.09, 3.38), (6.26, 3.21), (6.4, 3.01), (6.51, 2.79), (6.59, 2.54), (6.64, 2.27), (6.65, 1.97), (6.63, 1.66), (6.58, 1.38), (6.5, 1.12), (6.38, 0.89), (6.23, 0.68), (6.05, 0.5), (5.84, 0.35), (5.59, 0.22), (5.32, 0.13), (5.02, 0.06), (4.69, 0.01), (4.34, 0.0), (1.96, 0.0)], [(2.59, 0.51), (4.33, 0.51), (4.59, 0.52), (4.84, 0.55), (5.06, 0.6), (5.26, 0.67), (5.44, 0.76), (5.59, 0.87), (5.73, 1.01), (5.83, 1.16), (5.92, 1.33), (5.98, 1.52), (6.01, 1.73), (6.03, 1.95), (6.01, 2.18), (5.98, 2.39), (5.92, 2.57), (5.84, 2.74), (5.73, 2.88), (5.6, 3.0), (5.44, 3.11), (5.27, 3.19), (5.07, 3.26), (4.84, 3.31), (4.6, 3.33), (4.33, 3.34), (2.59, 3.34), (2.59, 0.51)]]),

    'Ы': (8.38, [[(1.01, 0.0), (1.01, 6.0), (1.64, 6.0), (1.64, 3.86), (3.52, 3.86), (3.86, 3.84), (4.18, 3.8), (4.46, 3.74), (4.72, 3.65), (4.95, 3.53), (5.15, 3.38), (5.32, 3.21), (5.46, 3.01), (5.57, 2.79), (5.65, 2.54), (5.69, 2.27), (5.71, 1.97), (5.69, 1.66), (5.64, 1.38), (5.56, 1.12), (5.44, 0.89), (5.29, 0.68), (5.11, 0.5), (4.89, 0.35), (4.65, 0.22), (4.38, 0.13), (4.08, 0.06), (3.75, 0.01), (3.39, 0.0), (1.01, 0.0)], [(1.64, 0.51), (3.38, 0.51), (3.64, 0.52), (3.89, 0.55), (4.11, 0.6), (4.31, 0.67), (4.49, 0.76), (4.64, 0.87), (4.77, 1.01), (4.88, 1.16), (4.97, 1.33), (5.03, 1.52), (5.06, 1.73), (5.07, 1.95), (5.06, 2.18), (5.03, 2.39), (4.97, 2.57), (4.88, 2.74), (4.78, 2.88), (4.65, 3.0), (4.49, 3.11), (4.31, 3.19), (4.11, 3.26), (3.89, 3.31), (3.65, 3.33), (3.38, 3.34), (1.64, 3.34), (1.64, 0.51)], [(6.75, 0.0), (6.75, 6.0), (7.37, 6.0), (7.37, 0.0), (6.75, 0.0)]]),

    'Ь': (6.09, [[(1.01, 0.0), (1.01, 6.0), (1.64, 6.0), (1.64, 3.86), (3.52, 3.86), (3.86, 3.84), (4.18, 3.8), (4.46, 3.74), (4.72, 3.65), (4.95, 3.53), (5.15, 3.38), (5.32, 3.21), (5.46, 3.01), (5.57, 2.79), (5.65, 2.54), (5.69, 2.27), (5.71, 1.97), (5.69, 1.66), (5.64, 1.38), (5.56, 1.12), (5.44, 0.89), (5.29, 0.68), (5.11, 0.5), (4.89, 0.35), (4.65, 0.22), (4.38, 0.13), (4.08, 0.06), (3.75, 0.01), (3.39, 0.0), (1.01, 0.0)], [(1.64, 0.51), (3.38, 0.51), (3.64, 0.52), (3.89, 0.55), (4.11, 0.6), (4.31, 0.67), (4.49, 0.76), (4.64, 0.87), (4.77, 1.01), (4.88, 1.16), (4.97, 1.33), (5.03, 1.52), (5.06, 1.73), (5.07, 1.95), (5.06, 2.18), (5.03, 2.39), (4.97, 2.57), (4.88, 2.74), (4.78, 2.88), (4.65, 3.0), (4.49, 3.11), (4.31, 3.19), (4.11, 3.26), (3.89, 3.31), (3.65, 3.33), (3.38, 3.34), (1.64, 3.34), (1.64, 0.51)]]),

    'Э': (6.05, [[(2.56, -0.05), (2.34, -0.05), (2.12, -0.03), (1.9, 0.0), (1.69, 0.05), (1.49, 0.1), (1.29, 0.17), (1.09, 0.25), (0.91, 0.34), (0.74, 0.45), (0.58, 0.56), (0.44, 0.69), (0.3, 0.83), (0.69, 1.23), (0.82, 1.11), (0.96, 1.0), (1.09, 0.9), (1.24, 0.82), (1.38, 0.74), (1.53, 0.68), (1.69, 0.63), (1.85, 0.59), (2.02, 0.56), (2.19, 0.53), (2.36, 0.52), (2.54, 0.51), (2.7, 0.52), (2.87, 0.54), (3.02, 0.56), (3.18, 0.6), (3.33, 0.65), (3.48, 0.7), (3.62, 0.77), (3.75, 0.84), (3.88, 0.93), (4.0, 1.02), (4.12, 1.12), (4.23, 1.23), (4.33, 1.34), (4.43, 1.46), (4.52, 1.59), (4.6, 1.72), (4.67, 1.86), (4.73, 2.01), (4.79, 2.16), (4.83, 2.32), (4.87, 2.48), (4.89, 2.65), (4.91, 2.82), (4.91, 3.0), (4.91, 3.18), (4.89, 3.35), (4.87, 3.52), (4.83, 3.68), (4.79, 3.84), (4.73, 3.99), (4.67, 4.14), (4.6, 4.28), (4.52, 4.41), (4.43, 4.54), (4.33, 4.66), (4.23, 4.77), (4.12, 4.88), (4.0, 4.98), (3.88, 5.07), (3.75, 5.16), (3.62, 5.23), (3.48, 5.3), (3.33, 5.35), (3.18, 5.4), (3.02, 5.44), (2.87, 5.46), (2.7, 5.48), (2.54, 5.49), (2.36, 5.48), (2.19, 5.47), (2.02, 5.44), (1.85, 5.41), (1.69, 5.37), (1.53, 5.31), (1.38, 5.25), (1.24, 5.18), (1.09, 5.09), (0.96, 4.99), (0.82, 4.89), (0.69, 4.77), (0.3, 5.17), (0.44, 5.31), (0.58, 5.44), (0.74, 5.55), (0.91, 5.66), (1.09, 5.75), (1.29, 5.83), (1.49, 5.9), (1.69, 5.95), (1.9, 6.0), (2.12, 6.03), (2.34, 6.05), (2.56, 6.05), (2.77, 6.05), (2.98, 6.03), (3.18, 5.99), (3.37, 5.95), (3.56, 5.89), (3.75, 5.82), (3.92, 5.74), (4.09, 5.65), (4.25, 5.55), (4.41, 5.44), (4.55, 5.32), (4.69, 5.19), (4.82, 5.04), (4.94, 4.9), (5.05, 4.74), (5.15, 4.57), (5.24, 4.4), (5.32, 4.22), (5.39, 4.03), (5.45, 3.83), (5.49, 3.63), (5.52, 3.43), (5.54, 3.22), (5.55, 3.0), (5.54, 2.78), (5.52, 2.57), (5.49, 2.37), (5.45, 2.17), (5.39, 1.97), (5.32, 1.78), (5.24, 1.6), (5.15, 1.43), (5.05, 1.26), (4.94, 1.1), (4.82, 0.96), (4.69, 0.81), (4.55, 0.68), (4.41, 0.56), (4.25, 0.45), (4.09, 0.35), (3.92, 0.26), (3.75, 0.18), (3.56, 0.11), (3.37, 0.05), (3.18, 0.01), (2.98, -0.03), (2.77, -0.05), (2.56, -0.05)], [(1.81, 2.79), (1.81, 3.32), (5.13, 3.32), (5.13, 2.79), (1.81, 2.79)]]),

    'Ю': (9.36, [[(5.85, -0.05), (5.64, -0.05), (5.44, -0.03), (5.24, 0.01), (5.04, 0.05), (4.85, 0.11), (4.67, 0.18), (4.49, 0.26), (4.32, 0.35), (4.16, 0.45), (4.0, 0.56), (3.86, 0.68), (3.72, 0.81), (3.59, 0.96), (3.46, 1.1), (3.35, 1.26), (3.25, 1.43), (3.17, 1.6), (3.09, 1.78), (3.02, 1.97), (2.96, 2.17), (2.92, 2.37), (2.89, 2.57), (2.87, 2.78), (2.86, 3.0), (2.87, 3.22), (2.89, 3.43), (2.92, 3.63), (2.96, 3.83), (3.02, 4.03), (3.09, 4.22), (3.17, 4.4), (3.25, 4.57), (3.35, 4.74), (3.46, 4.9), (3.59, 5.04), (3.72, 5.19), (3.86, 5.32), (4.0, 5.44), (4.16, 5.55), (4.32, 5.65), (4.49, 5.74), (4.67, 5.82), (4.85, 5.89), (5.04, 5.95), (5.24, 5.99), (5.44, 6.03), (5.64, 6.05), (5.85, 6.05), (6.07, 6.05), (6.27, 6.03), (6.47, 5.99), (6.67, 5.95), (6.86, 5.89), (7.05, 5.82), (7.22, 5.74), (7.4, 5.65), (7.56, 5.55), (7.71, 5.44), (7.86, 5.32), (8.0, 5.19), (8.13, 5.04), (8.25, 4.9), (8.36, 4.74), (8.46, 4.57), (8.55, 4.4), (8.63, 4.22), (8.7, 4.03), (8.75, 3.83), (8.8, 3.63), (8.83, 3.43), (8.85, 3.22), (8.85, 3.0), (8.85, 2.78), (8.83, 2.57), (8.8, 2.37), (8.75, 2.17), (8.7, 1.97), (8.63, 1.78), (8.55, 1.6), (8.46, 1.43), (8.36, 1.26), (8.25, 1.1), (8.13, 0.96), (8.0, 0.81), (7.86, 0.68), (7.71, 0.56), (7.56, 0.45), (7.4, 0.35), (7.22, 0.26), (7.05, 0.18), (6.86, 0.11), (6.67, 0.05), (6.47, 0.01), (6.27, -0.03), (6.07, -0.05), (5.85, -0.05)], [(1.01, 0.0), (1.01, 6.0), (1.64, 6.0), (1.64, 3.33), (3.19, 3.33), (3.19, 2.76), (1.64, 2.76), (1.64, 0.0), (1.01, 0.0)], [(5.85, 0.51), (6.02, 0.52), (6.18, 0.53), (6.34, 0.56), (6.5, 0.6), (6.65, 0.64), (6.79, 0.7), (6.93, 0.76), (7.07, 0.84), (7.2, 0.92), (7.32, 1.01), (7.43, 1.11), (7.54, 1.22), (7.64, 1.33), (7.74, 1.45), (7.83, 1.58), (7.9, 1.71), (7.98, 1.85), (8.04, 2.0), (8.1, 2.15), (8.14, 2.31), (8.18, 2.48), (8.2, 2.65), (8.22, 2.82), (8.22, 3.0), (8.22, 3.18), (8.2, 3.35), (8.18, 3.52), (8.14, 3.69), (8.1, 3.85), (8.04, 4.0), (7.98, 4.15), (7.9, 4.29), (7.83, 4.42), (7.74, 4.55), (7.64, 4.67), (7.54, 4.78), (7.43, 4.89), (7.32, 4.99), (7.2, 5.08), (7.07, 5.16), (6.93, 5.24), (6.79, 5.3), (6.65, 5.36), (6.5, 5.4), (6.34, 5.44), (6.18, 5.47), (6.02, 5.48), (5.85, 5.49), (5.69, 5.48), (5.53, 5.47), (5.37, 5.44), (5.22, 5.4), (5.07, 5.36), (4.92, 5.3), (4.78, 5.24), (4.65, 5.16), (4.52, 5.08), (4.4, 4.99), (4.28, 4.89), (4.17, 4.78), (4.07, 4.67), (3.98, 4.55), (3.89, 4.42), (3.81, 4.29), (3.74, 4.15), (3.68, 4.0), (3.62, 3.85), (3.58, 3.69), (3.54, 3.52), (3.52, 3.35), (3.5, 3.18), (3.5, 3.0), (3.5, 2.82), (3.52, 2.65), (3.54, 2.48), (3.58, 2.31), (3.62, 2.15), (3.68, 2.0), (3.74, 1.85), (3.81, 1.71), (3.89, 1.58), (3.98, 1.45), (4.07, 1.33), (4.17, 1.22), (4.28, 1.11), (4.4, 1.01), (4.52, 0.92), (4.65, 0.84), (4.78, 0.76), (4.92, 0.7), (5.07, 0.64), (5.22, 0.6), (5.37, 0.56), (5.53, 0.53), (5.69, 0.52), (5.85, 0.51)]]),

    'Я': (6.27, [[(4.64, 0.0), (4.64, 1.99), (4.81, 1.82), (2.85, 1.82), (2.61, 1.82), (2.39, 1.84), (2.18, 1.88), (1.98, 1.93), (1.79, 1.99), (1.62, 2.07), (1.45, 2.15), (1.3, 2.25), (1.17, 2.37), (1.04, 2.49), (0.93, 2.63), (0.84, 2.77), (0.75, 2.93), (0.69, 3.1), (0.63, 3.28), (0.6, 3.47), (0.57, 3.67), (0.57, 3.87), (0.57, 4.1), (0.6, 4.31), (0.64, 4.51), (0.7, 4.7), (0.77, 4.87), (0.86, 5.04), (0.96, 5.19), (1.08, 5.33), (1.21, 5.45), (1.35, 5.57), (1.51, 5.67), (1.68, 5.76), (1.87, 5.83), (2.06, 5.89), (2.26, 5.94), (2.48, 5.97), (2.7, 5.99), (2.93, 6.0), (5.26, 6.0), (5.26, 0.0), (4.64, 0.0)], [(0.57, 0.0), (2.04, 2.11), (2.69, 2.11), (1.24, 0.0), (0.57, 0.0)], [(4.64, 2.17), (4.64, 5.63), (4.81, 5.45), (2.96, 5.45), (2.69, 5.44), (2.44, 5.41), (2.21, 5.35), (2.01, 5.27), (1.82, 5.17), (1.66, 5.05), (1.52, 4.91), (1.4, 4.75), (1.31, 4.56), (1.25, 4.36), (1.21, 4.14), (1.2, 3.89), (1.21, 3.66), (1.25, 3.44), (1.31, 3.24), (1.39, 3.06), (1.5, 2.9), (1.63, 2.76), (1.78, 2.63), (1.96, 2.53), (2.16, 2.46), (2.38, 2.4), (2.63, 2.37), (2.9, 2.36), (4.81, 2.36), (4.64, 2.17)]]),

}

POIRET_FONT = {
    '!': (1.81, [[(0.78, 6.0), (1.05, 6.0), (1.05, 0.8), (0.78, 0.8), (0.78, 6.0)], [(0.9, -0.06), (0.82, -0.05), (0.76, -0.03), (0.71, 0.01), (0.67, 0.05), (0.65, 0.12), (0.64, 0.19), (0.65, 0.27), (0.67, 0.33), (0.71, 0.38), (0.76, 0.41), (0.82, 0.43), (0.9, 0.44), (0.98, 0.43), (1.05, 0.41), (1.1, 0.38), (1.14, 0.33), (1.16, 0.27), (1.17, 0.19), (1.16, 0.12), (1.14, 0.05), (1.1, 0.01), (1.05, -0.03), (0.98, -0.05), (0.9, -0.06)]]),

    '"': (2.2, [[(0.56, 5.05), (0.56, 6.48), (0.82, 6.48), (0.82, 5.05), (0.56, 5.05)], [(1.38, 5.05), (1.38, 6.48), (1.64, 6.48), (1.64, 5.05), (1.38, 5.05)]]),

    '#': (5.38, [[(0.12, 3.97), (2.16, 3.97), (3.05, 5.98), (3.31, 5.98), (2.42, 3.97), (3.9, 3.97), (4.79, 5.98), (5.06, 5.98), (4.17, 3.97), (5.26, 3.97), (5.26, 3.72), (4.06, 3.72), (3.51, 2.5), (5.26, 2.5), (5.26, 2.25), (3.41, 2.25), (2.42, 0.0), (2.16, 0.0), (3.15, 2.25), (1.66, 2.25), (0.67, 0.0), (0.42, 0.0), (1.41, 2.25), (0.12, 2.25), (0.12, 2.5), (1.52, 2.5), (2.06, 3.72), (0.12, 3.72), (0.12, 3.97)], [(2.32, 3.72), (1.78, 2.5), (3.26, 2.5), (3.8, 3.72), (2.32, 3.72)]]),

    '%': (5.54, [[(4.09, -0.09), (4.01, -0.09), (3.84, -0.08), (3.68, -0.04), (3.53, 0.01), (3.39, 0.09), (3.25, 0.18), (3.12, 0.3), (3.01, 0.44), (2.91, 0.58), (2.84, 0.73), (2.79, 0.89), (2.75, 1.05), (2.74, 1.22), (2.75, 1.4), (2.79, 1.56), (2.84, 1.72), (2.91, 1.86), (3.01, 2.0), (3.13, 2.14), (3.26, 2.25), (3.4, 2.35), (3.55, 2.42), (3.71, 2.48), (3.88, 2.51), (4.06, 2.52), (4.24, 2.51), (4.41, 2.48), (4.57, 2.42), (4.72, 2.35), (4.86, 2.25), (4.99, 2.14), (5.11, 2.0), (5.21, 1.86), (5.28, 1.72), (5.33, 1.56), (5.37, 1.4), (5.38, 1.22), (5.37, 1.05), (5.33, 0.89), (5.28, 0.73), (5.21, 0.58), (5.11, 0.44), (5.0, 0.3), (4.87, 0.18), (4.73, 0.09), (4.58, 0.01), (4.42, -0.04), (4.26, -0.08), (4.09, -0.09)], [(5.12, 1.21), (5.11, 1.35), (5.08, 1.49), (5.04, 1.61), (4.98, 1.74), (4.9, 1.85), (4.8, 1.96), (4.7, 2.06), (4.58, 2.14), (4.46, 2.21), (4.33, 2.25), (4.2, 2.28), (4.06, 2.29), (3.93, 2.28), (3.79, 2.25), (3.67, 2.21), (3.54, 2.14), (3.43, 2.06), (3.32, 1.96), (3.22, 1.85), (3.14, 1.74), (3.08, 1.61), (3.04, 1.49), (3.01, 1.35), (3.0, 1.21), (3.01, 1.07), (3.04, 0.94), (3.08, 0.81), (3.14, 0.69), (3.22, 0.57), (3.32, 0.46), (3.43, 0.37), (3.54, 0.29), (3.67, 0.22), (3.79, 0.18), (3.93, 0.15), (4.06, 0.14), (4.2, 0.15), (4.33, 0.18), (4.46, 0.22), (4.58, 0.29), (4.7, 0.37), (4.8, 0.46), (4.9, 0.57), (4.98, 0.69), (5.04, 0.81), (5.08, 0.94), (5.11, 1.07), (5.12, 1.21)], [(1.5, 3.48), (1.42, 3.48), (1.25, 3.49), (1.09, 3.52), (0.94, 3.58), (0.8, 3.65), (0.66, 3.75), (0.53, 3.87), (0.42, 4.01), (0.33, 4.15), (0.25, 4.3), (0.2, 4.46), (0.17, 4.62), (0.16, 4.79), (0.17, 4.96), (0.2, 5.13), (0.26, 5.28), (0.33, 5.43), (0.42, 5.57), (0.54, 5.7), (0.67, 5.82), (0.81, 5.92), (0.96, 5.99), (1.12, 6.05), (1.29, 6.08), (1.47, 6.09), (1.65, 6.08), (1.81, 6.05), (1.97, 5.99), (2.12, 5.92), (2.26, 5.82), (2.4, 5.7), (2.51, 5.57), (2.61, 5.43), (2.68, 5.28), (2.73, 5.13), (2.77, 4.96), (2.78, 4.79), (2.77, 4.62), (2.73, 4.46), (2.68, 4.3), (2.61, 4.15), (2.51, 4.01), (2.4, 3.87), (2.27, 3.75), (2.13, 3.65), (1.99, 3.58), (1.83, 3.52), (1.67, 3.49), (1.5, 3.48)], [(2.21, 5.53), (2.11, 5.63), (1.99, 5.71), (1.87, 5.78), (1.75, 5.82), (1.61, 5.85), (1.47, 5.86), (1.33, 5.85), (1.2, 5.82), (1.07, 5.78), (0.95, 5.71), (0.83, 5.63), (0.72, 5.53), (0.62, 5.42), (0.54, 5.3), (0.48, 5.18), (0.44, 5.05), (0.41, 4.92), (0.4, 4.78), (0.41, 4.64), (0.44, 4.51), (0.48, 4.38), (0.54, 4.26), (0.62, 4.14), (0.72, 4.03), (0.83, 3.93), (0.95, 3.85), (1.07, 3.79), (1.2, 3.75), (1.33, 3.72), (1.47, 3.71), (1.61, 3.72), (1.75, 3.75), (1.87, 3.79), (1.99, 3.85), (2.11, 3.93), (2.21, 4.03), (2.31, 4.14), (2.38, 4.25), (2.44, 4.37), (2.49, 4.5), (2.51, 4.64), (2.52, 4.78), (2.51, 4.92), (2.49, 5.05), (2.44, 5.18), (2.38, 5.3), (2.31, 5.42), (2.21, 5.53)], [(4.74, 6.0), (5.05, 6.0), (0.58, 0.0), (0.28, 0.0), (4.74, 6.0)]]),

    '&': (5.57, [[(0.28, 1.9), (0.29, 2.11), (0.32, 2.32), (0.38, 2.52), (0.46, 2.71), (0.56, 2.9), (0.68, 3.08), (0.81, 3.25), (0.97, 3.4), (1.13, 3.53), (1.31, 3.64), (1.5, 3.73), (1.7, 3.81), (1.61, 3.86), (1.52, 3.92), (1.43, 3.99), (1.36, 4.07), (1.28, 4.15), (1.22, 4.25), (1.16, 4.35), (1.11, 4.45), (1.07, 4.55), (1.05, 4.66), (1.03, 4.76), (1.02, 4.87), (1.03, 5.04), (1.06, 5.19), (1.11, 5.34), (1.18, 5.48), (1.27, 5.61), (1.38, 5.73), (1.51, 5.84), (1.64, 5.92), (1.79, 5.99), (1.95, 6.04), (2.11, 6.07), (2.29, 6.08), (2.46, 6.07), (2.63, 6.03), (2.79, 5.98), (2.94, 5.9), (3.07, 5.79), (3.2, 5.66), (3.2, 5.24), (3.16, 5.33), (3.11, 5.41), (3.05, 5.48), (2.98, 5.55), (2.91, 5.62), (2.82, 5.68), (2.73, 5.73), (2.64, 5.78), (2.54, 5.81), (2.43, 5.84), (2.33, 5.85), (2.21, 5.86), (2.1, 5.85), (1.99, 5.82), (1.88, 5.78), (1.77, 5.73), (1.67, 5.65), (1.57, 5.56), (1.48, 5.46), (1.41, 5.36), (1.35, 5.25), (1.31, 5.13), (1.29, 5.01), (1.28, 4.88), (1.29, 4.75), (1.31, 4.63), (1.35, 4.51), (1.41, 4.4), (1.48, 4.3), (1.57, 4.2), (1.67, 4.11), (1.78, 4.03), (1.89, 3.98), (2.01, 3.94), (2.13, 3.91), (2.26, 3.9), (2.38, 3.9), (2.38, 3.68), (2.31, 3.68), (2.08, 3.67), (1.85, 3.62), (1.64, 3.55), (1.44, 3.44), (1.24, 3.31), (1.06, 3.15), (0.9, 2.97), (0.76, 2.77), (0.66, 2.57), (0.59, 2.35), (0.54, 2.13), (0.53, 1.89), (0.54, 1.66), (0.59, 1.43), (0.66, 1.22), (0.76, 1.02), (0.89, 0.82), (1.06, 0.64), (1.24, 0.48), (1.43, 0.35), (1.63, 0.25), (1.85, 0.18), (2.07, 0.13), (2.31, 0.12), (2.55, 0.13), (2.78, 0.18), (2.99, 0.25), (3.19, 0.35), (3.39, 0.48), (3.57, 0.64), (3.73, 0.82), (3.86, 1.01), (3.96, 1.21), (4.04, 1.43), (4.08, 1.66), (4.1, 1.9), (4.1, 3.68), (2.98, 3.68), (2.98, 3.9), (5.45, 3.9), (5.45, 3.68), (4.34, 3.68), (4.34, 0.0), (4.1, 0.0), (4.1, 1.02), (4.03, 0.87), (3.94, 0.72), (3.84, 0.58), (3.71, 0.45), (3.57, 0.33), (3.41, 0.22), (3.24, 0.12), (3.06, 0.03), (2.88, -0.03), (2.7, -0.08), (2.51, -0.1), (2.31, -0.11), (2.04, -0.1), (1.78, -0.05), (1.53, 0.04), (1.3, 0.15), (1.08, 0.3), (0.88, 0.48), (0.69, 0.69), (0.54, 0.91), (0.43, 1.14), (0.35, 1.38), (0.3, 1.64), (0.28, 1.9)]]),

    "'": (1.46, [[(0.6, 5.06), (0.6, 6.48), (0.86, 6.48), (0.86, 5.06), (0.6, 5.06)]]),

    '(': (2.66, [[(2.46, 6.54), (2.46, 6.26), (2.0, 5.78), (1.62, 5.27), (1.32, 4.73), (1.11, 4.15), (0.99, 3.55), (0.94, 2.92), (0.96, 2.6), (0.99, 2.29), (1.04, 1.99), (1.12, 1.69), (1.22, 1.4), (1.34, 1.11), (1.49, 0.83), (1.65, 0.57), (1.82, 0.31), (2.02, 0.07), (2.23, -0.16), (2.46, -0.38), (2.46, -0.7), (2.2, -0.46), (1.95, -0.2), (1.73, 0.06), (1.52, 0.35), (1.33, 0.64), (1.16, 0.95), (1.01, 1.27), (0.89, 1.6), (0.8, 1.93), (0.73, 2.26), (0.69, 2.6), (0.68, 2.94), (0.69, 3.28), (0.73, 3.62), (0.8, 3.95), (0.89, 4.28), (1.01, 4.6), (1.16, 4.92), (1.32, 5.23), (1.51, 5.52), (1.72, 5.8), (1.95, 6.06), (2.2, 6.31), (2.46, 6.54)]]),

    ')': (2.67, [[(0.2, -0.69), (0.2, -0.38), (0.43, -0.16), (0.65, 0.07), (0.85, 0.31), (1.02, 0.56), (1.19, 0.83), (1.33, 1.11), (1.45, 1.4), (1.55, 1.69), (1.63, 1.99), (1.68, 2.29), (1.72, 2.6), (1.73, 2.92), (1.72, 3.24), (1.68, 3.55), (1.63, 3.85), (1.55, 4.15), (1.45, 4.45), (1.33, 4.74), (1.19, 5.02), (1.02, 5.28), (0.85, 5.54), (0.65, 5.78), (0.43, 6.01), (0.2, 6.23), (0.2, 6.47), (0.23, 6.49), (0.5, 6.26), (0.75, 6.02), (0.97, 5.76), (1.18, 5.49), (1.36, 5.2), (1.53, 4.9), (1.67, 4.59), (1.79, 4.27), (1.88, 3.95), (1.94, 3.61), (1.98, 3.28), (1.99, 2.93), (1.98, 2.59), (1.94, 2.25), (1.87, 1.91), (1.78, 1.58), (1.66, 1.26), (1.51, 0.94), (1.34, 0.64), (1.15, 0.34), (0.94, 0.06), (0.72, -0.2), (0.47, -0.45), (0.2, -0.69)]]),

    '*': (2.5, [[(1.17, 5.96), (1.37, 5.96), (1.37, 5.23), (1.92, 5.8), (2.09, 5.64), (1.53, 5.08), (2.22, 5.08), (2.22, 4.87), (1.53, 4.87), (2.08, 4.34), (1.9, 4.17), (1.37, 4.72), (1.37, 4.01), (1.17, 4.01), (1.17, 4.73), (0.62, 4.17), (0.45, 4.34), (1.0, 4.87), (0.28, 4.87), (0.28, 5.08), (1.01, 5.08), (0.44, 5.64), (0.6, 5.8), (1.17, 5.23), (1.17, 5.96)]]),

    '+': (2.73, [[(1.24, 3.1), (0.12, 3.1), (0.12, 3.34), (1.24, 3.34), (1.24, 4.46), (1.5, 4.46), (1.5, 3.34), (2.61, 3.34), (2.61, 3.1), (1.5, 3.1), (1.5, 2.02), (1.24, 2.02), (1.24, 3.1)]]),

    ',': (1.11, [[(0.53, -0.5), (0.53, -0.06), (0.45, -0.05), (0.39, -0.03), (0.34, 0.01), (0.31, 0.05), (0.29, 0.12), (0.28, 0.19), (0.29, 0.27), (0.31, 0.33), (0.35, 0.38), (0.4, 0.41), (0.47, 0.43), (0.56, 0.44), (0.64, 0.43), (0.71, 0.41), (0.76, 0.38), (0.8, 0.33), (0.82, 0.27), (0.83, 0.19), (0.83, 0.17), (0.83, 0.15), (0.83, 0.13), (0.82, 0.11), (0.82, 0.09), (0.81, 0.06), (0.56, -0.5), (0.53, -0.5)]]),

    '-': (3.13, [[(2.81, 3.1), (0.32, 3.1), (0.32, 3.34), (2.81, 3.34), (2.81, 3.1)]]),

    '.': (1.11, [[(0.56, -0.06), (0.47, -0.05), (0.4, -0.03), (0.35, 0.01), (0.31, 0.05), (0.29, 0.12), (0.28, 0.19), (0.29, 0.27), (0.31, 0.33), (0.35, 0.38), (0.4, 0.41), (0.47, 0.43), (0.56, 0.44), (0.64, 0.43), (0.71, 0.41), (0.76, 0.38), (0.8, 0.33), (0.82, 0.27), (0.83, 0.19), (0.82, 0.12), (0.8, 0.05), (0.76, 0.01), (0.71, -0.03), (0.64, -0.05), (0.56, -0.06)]]),

    '/': (5.17, [[(4.66, 5.98), (4.97, 5.98), (0.5, 0.0), (0.2, 0.0), (4.66, 5.98)]]),

    '0': (6.85, [[(3.48, -0.1), (3.36, -0.1), (2.96, -0.08), (2.57, -0.0), (2.21, 0.13), (1.86, 0.31), (1.53, 0.54), (1.22, 0.82), (0.95, 1.14), (0.72, 1.48), (0.55, 1.83), (0.42, 2.21), (0.35, 2.6), (0.32, 3.0), (0.35, 3.41), (0.42, 3.8), (0.55, 4.17), (0.73, 4.52), (0.95, 4.86), (1.23, 5.17), (1.55, 5.45), (1.88, 5.68), (2.24, 5.86), (2.61, 5.99), (3.01, 6.06), (3.42, 6.09), (3.84, 6.06), (4.24, 5.99), (4.61, 5.86), (4.97, 5.68), (5.3, 5.45), (5.62, 5.18), (5.89, 4.86), (6.12, 4.53), (6.3, 4.17), (6.43, 3.8), (6.5, 3.4), (6.53, 2.98), (6.52, 2.72), (6.48, 2.46), (6.43, 2.2), (6.35, 1.95), (6.24, 1.7), (6.12, 1.46), (5.98, 1.23), (5.81, 1.02), (5.64, 0.82), (5.44, 0.64), (5.23, 0.47), (5.0, 0.32), (4.77, 0.19), (4.52, 0.09), (4.27, 0.0), (4.01, -0.06), (3.75, -0.09), (3.48, -0.1)], [(6.26, 2.99), (6.24, 3.37), (6.17, 3.74), (6.05, 4.08), (5.89, 4.41), (5.68, 4.72), (5.43, 5.01), (5.14, 5.27), (4.83, 5.48), (4.51, 5.65), (4.16, 5.76), (3.8, 5.83), (3.42, 5.86), (3.04, 5.83), (2.68, 5.76), (2.33, 5.65), (2.01, 5.48), (1.7, 5.27), (1.42, 5.01), (1.16, 4.72), (0.95, 4.41), (0.79, 4.08), (0.68, 3.74), (0.61, 3.37), (0.58, 2.99), (0.61, 2.6), (0.68, 2.24), (0.79, 1.89), (0.95, 1.57), (1.16, 1.26), (1.42, 0.97), (1.7, 0.71), (2.01, 0.5), (2.33, 0.34), (2.68, 0.22), (3.04, 0.15), (3.42, 0.13), (3.8, 0.15), (4.16, 0.22), (4.51, 0.34), (4.83, 0.5), (5.14, 0.71), (5.43, 0.97), (5.68, 1.26), (5.89, 1.57), (6.05, 1.89), (6.17, 2.24), (6.24, 2.6), (6.26, 2.99)]]),

    '1': (1.93, [[(1.06, 0.0), (1.06, 5.75), (0.12, 5.75), (0.12, 5.98), (1.33, 5.98), (1.33, 0.0), (1.06, 0.0)]]),

    '2': (5.1, [[(4.45, 3.84), (4.43, 4.1), (4.39, 4.36), (4.32, 4.6), (4.21, 4.82), (4.08, 5.04), (3.92, 5.25), (3.73, 5.43), (3.53, 5.58), (3.31, 5.7), (3.06, 5.78), (2.8, 5.83), (2.52, 5.85), (2.24, 5.83), (1.97, 5.78), (1.72, 5.69), (1.49, 5.57), (1.27, 5.41), (1.07, 5.22), (0.89, 5.0), (0.75, 4.77), (0.63, 4.53), (0.55, 4.26), (0.5, 3.99), (0.49, 3.7), (0.24, 3.7), (0.26, 4.03), (0.31, 4.34), (0.4, 4.63), (0.53, 4.9), (0.7, 5.16), (0.9, 5.39), (1.12, 5.6), (1.37, 5.77), (1.63, 5.9), (1.91, 6.0), (2.21, 6.05), (2.53, 6.07), (2.85, 6.05), (3.14, 6.0), (3.42, 5.91), (3.67, 5.78), (3.9, 5.61), (4.11, 5.41), (4.3, 5.18), (4.45, 4.94), (4.56, 4.68), (4.65, 4.41), (4.7, 4.13), (4.71, 3.83), (4.67, 3.4), (4.55, 3.0), (4.36, 2.62), (4.08, 2.26), (3.73, 1.93), (3.3, 1.62), (1.12, 0.26), (4.69, 0.26), (4.69, 0.0), (0.29, 0.0), (3.08, 1.77), (3.5, 2.07), (3.84, 2.38), (4.11, 2.72), (4.3, 3.07), (4.41, 3.45), (4.45, 3.84)]]),

    '3': (4.71, [[(4.35, 1.94), (4.34, 1.66), (4.28, 1.4), (4.2, 1.16), (4.08, 0.93), (3.93, 0.71), (3.75, 0.51), (3.54, 0.33), (3.32, 0.18), (3.08, 0.07), (2.83, -0.01), (2.57, -0.06), (2.3, -0.08), (2.02, -0.06), (1.76, -0.02), (1.51, 0.06), (1.27, 0.17), (1.05, 0.31), (0.84, 0.49), (0.66, 0.68), (0.51, 0.89), (0.39, 1.11), (0.31, 1.34), (0.26, 1.59), (0.24, 1.85), (0.24, 2.02), (0.49, 2.02), (0.49, 1.89), (0.5, 1.65), (0.55, 1.43), (0.62, 1.22), (0.72, 1.02), (0.85, 0.83), (1.01, 0.65), (1.19, 0.5), (1.39, 0.37), (1.59, 0.27), (1.81, 0.2), (2.04, 0.16), (2.28, 0.14), (2.52, 0.16), (2.75, 0.2), (2.97, 0.27), (3.18, 0.37), (3.37, 0.5), (3.56, 0.65), (3.72, 0.83), (3.85, 1.02), (3.96, 1.22), (4.03, 1.43), (4.07, 1.66), (4.09, 1.9), (4.08, 2.06), (4.06, 2.23), (4.02, 2.39), (3.97, 2.55), (3.9, 2.71), (3.82, 2.87), (3.73, 3.02), (3.62, 3.15), (3.51, 3.27), (3.39, 3.37), (3.26, 3.46), (3.12, 3.53), (2.97, 3.59), (3.11, 3.7), (3.18, 3.76), (3.24, 3.82), (3.3, 3.89), (3.35, 3.96), (3.39, 4.04), (3.44, 4.12), (3.47, 4.21), (3.5, 4.3), (3.52, 4.39), (3.54, 4.48), (3.55, 4.57), (3.55, 4.66), (3.54, 4.82), (3.51, 4.97), (3.46, 5.11), (3.39, 5.25), (3.3, 5.38), (3.19, 5.5), (3.06, 5.61), (2.93, 5.7), (2.79, 5.77), (2.64, 5.82), (2.48, 5.85), (2.32, 5.86), (2.15, 5.85), (1.99, 5.82), (1.84, 5.77), (1.7, 5.7), (1.56, 5.61), (1.43, 5.49), (1.31, 5.36), (1.22, 5.23), (1.14, 5.08), (1.08, 4.93), (1.05, 4.77), (1.03, 4.6), (0.78, 4.6), (0.79, 4.8), (0.83, 4.99), (0.9, 5.17), (0.99, 5.34), (1.1, 5.5), (1.24, 5.65), (1.39, 5.79), (1.55, 5.89), (1.73, 5.98), (1.91, 6.04), (2.1, 6.08), (2.31, 6.09), (2.51, 6.08), (2.71, 6.04), (2.89, 5.99), (3.06, 5.91), (3.22, 5.8), (3.37, 5.68), (3.51, 5.54), (3.61, 5.39), (3.7, 5.23), (3.76, 5.06), (3.8, 4.88), (3.81, 4.68), (3.8, 4.49), (3.76, 4.31), (3.7, 4.13), (3.62, 3.96), (3.51, 3.79), (3.38, 3.63), (3.53, 3.54), (3.66, 3.44), (3.78, 3.32), (3.89, 3.2), (4.0, 3.06), (4.09, 2.92), (4.17, 2.76), (4.23, 2.61), (4.29, 2.44), (4.32, 2.28), (4.34, 2.11), (4.35, 1.94)]]),

    '4': (3.92, [[(2.84, 0.0), (2.84, 0.73), (0.14, 0.73), (3.1, 6.08), (3.1, 0.99), (3.8, 0.99), (3.8, 0.73), (3.1, 0.73), (3.1, 0.0), (2.84, 0.0)], [(2.84, 0.99), (2.84, 5.16), (0.53, 0.99), (2.84, 0.99)]]),

    '5': (5.19, [[(4.17, 6.0), (4.17, 5.77), (1.12, 5.77), (0.9, 3.71), (1.0, 3.83), (1.11, 3.93), (1.22, 4.03), (1.35, 4.12), (1.48, 4.2), (1.62, 4.26), (1.77, 4.32), (1.92, 4.37), (2.08, 4.41), (2.23, 4.43), (2.39, 4.45), (2.55, 4.46), (2.86, 4.44), (3.15, 4.38), (3.43, 4.29), (3.69, 4.16), (3.94, 3.99), (4.17, 3.79), (4.37, 3.56), (4.54, 3.31), (4.67, 3.05), (4.76, 2.78), (4.81, 2.49), (4.83, 2.18), (4.81, 1.87), (4.76, 1.58), (4.67, 1.31), (4.54, 1.05), (4.37, 0.81), (4.16, 0.58), (3.93, 0.38), (3.69, 0.21), (3.43, 0.09), (3.15, -0.01), (2.86, -0.06), (2.55, -0.08), (2.3, -0.07), (2.06, -0.03), (1.82, 0.04), (1.6, 0.13), (1.38, 0.25), (1.16, 0.4), (0.97, 0.57), (0.8, 0.75), (0.65, 0.94), (0.53, 1.15), (0.43, 1.38), (0.36, 1.62), (0.61, 1.62), (0.68, 1.41), (0.78, 1.21), (0.89, 1.03), (1.02, 0.86), (1.17, 0.7), (1.34, 0.56), (1.53, 0.43), (1.72, 0.33), (1.92, 0.25), (2.12, 0.19), (2.33, 0.16), (2.55, 0.14), (2.83, 0.16), (3.08, 0.21), (3.33, 0.29), (3.56, 0.41), (3.78, 0.56), (3.98, 0.74), (4.16, 0.95), (4.31, 1.16), (4.43, 1.4), (4.51, 1.64), (4.56, 1.91), (4.58, 2.18), (4.56, 2.45), (4.51, 2.72), (4.43, 2.96), (4.31, 3.2), (4.16, 3.42), (3.98, 3.63), (3.78, 3.81), (3.56, 3.96), (3.33, 4.08), (3.08, 4.16), (2.83, 4.22), (2.55, 4.23), (2.39, 4.23), (2.23, 4.2), (2.07, 4.17), (1.92, 4.12), (1.76, 4.06), (1.62, 3.99), (1.47, 3.9), (1.34, 3.81), (1.21, 3.7), (1.1, 3.59), (0.99, 3.46), (0.89, 3.33), (0.61, 3.33), (0.89, 6.0), (4.17, 6.0)]]),

    '6': (5.05, [[(2.59, 4.44), (2.88, 4.42), (3.16, 4.36), (3.42, 4.27), (3.67, 4.14), (3.91, 3.97), (4.14, 3.76), (4.34, 3.53), (4.51, 3.28), (4.64, 3.02), (4.73, 2.74), (4.79, 2.45), (4.81, 2.15), (4.79, 1.85), (4.73, 1.56), (4.64, 1.29), (4.51, 1.03), (4.34, 0.79), (4.14, 0.56), (3.9, 0.36), (3.66, 0.2), (3.4, 0.07), (3.12, -0.02), (2.83, -0.08), (2.52, -0.1), (2.22, -0.08), (1.93, -0.02), (1.65, 0.07), (1.4, 0.2), (1.15, 0.36), (0.92, 0.56), (0.72, 0.79), (0.56, 1.03), (0.43, 1.28), (0.34, 1.55), (0.28, 1.84), (0.26, 2.14), (0.29, 2.45), (0.35, 2.76), (0.47, 3.06), (0.62, 3.37), (0.83, 3.68), (1.07, 3.99), (2.82, 6.0), (3.13, 6.0), (1.54, 4.18), (1.59, 4.22), (1.65, 4.25), (1.72, 4.28), (1.8, 4.31), (1.89, 4.34), (1.99, 4.36), (2.1, 4.39), (2.2, 4.41), (2.3, 4.42), (2.4, 4.43), (2.5, 4.44), (2.59, 4.44)], [(0.51, 2.16), (0.53, 1.88), (0.58, 1.63), (0.66, 1.38), (0.78, 1.15), (0.92, 0.93), (1.1, 0.72), (1.31, 0.54), (1.52, 0.39), (1.76, 0.28), (2.0, 0.19), (2.25, 0.14), (2.52, 0.13), (2.79, 0.14), (3.05, 0.19), (3.29, 0.28), (3.52, 0.39), (3.73, 0.54), (3.94, 0.72), (4.11, 0.93), (4.26, 1.15), (4.37, 1.38), (4.46, 1.63), (4.5, 1.89), (4.52, 2.16), (4.5, 2.43), (4.45, 2.69), (4.37, 2.94), (4.26, 3.18), (4.11, 3.4), (3.93, 3.61), (3.73, 3.79), (3.51, 3.95), (3.29, 4.06), (3.05, 4.15), (2.79, 4.2), (2.53, 4.22), (2.26, 4.2), (2.01, 4.15), (1.77, 4.06), (1.54, 3.94), (1.32, 3.79), (1.11, 3.6), (0.93, 3.39), (0.78, 3.17), (0.66, 2.94), (0.58, 2.69), (0.53, 2.43), (0.51, 2.16)]]),

    '7': (4.28, [[(0.16, 5.98), (4.12, 5.98), (1.03, 0.0), (0.74, 0.0), (3.7, 5.75), (0.16, 5.75), (0.16, 5.98)]]),

    '8': (4.55, [[(3.48, 4.87), (3.48, 4.76), (3.46, 4.66), (3.44, 4.56), (3.4, 4.46), (3.36, 4.36), (3.3, 4.26), (3.24, 4.17), (3.17, 4.09), (3.1, 4.01), (3.01, 3.94), (2.92, 3.88), (2.82, 3.82), (3.03, 3.76), (3.23, 3.67), (3.42, 3.57), (3.59, 3.44), (3.75, 3.29), (3.89, 3.11), (4.02, 2.93), (4.13, 2.73), (4.21, 2.53), (4.27, 2.33), (4.3, 2.12), (4.31, 1.9), (4.3, 1.63), (4.25, 1.38), (4.16, 1.13), (4.05, 0.9), (3.9, 0.68), (3.72, 0.48), (3.51, 0.3), (3.29, 0.15), (3.06, 0.04), (2.81, -0.05), (2.55, -0.1), (2.28, -0.11), (2.01, -0.1), (1.75, -0.05), (1.5, 0.04), (1.27, 0.15), (1.05, 0.3), (0.84, 0.48), (0.66, 0.69), (0.51, 0.91), (0.39, 1.14), (0.31, 1.38), (0.26, 1.64), (0.24, 1.9), (0.25, 2.11), (0.28, 2.32), (0.34, 2.52), (0.42, 2.71), (0.52, 2.9), (0.64, 3.08), (0.79, 3.25), (0.94, 3.4), (1.1, 3.53), (1.28, 3.64), (1.48, 3.73), (1.68, 3.81), (1.58, 3.86), (1.49, 3.92), (1.41, 3.99), (1.33, 4.07), (1.26, 4.15), (1.19, 4.25), (1.13, 4.35), (1.09, 4.45), (1.05, 4.55), (1.02, 4.66), (1.01, 4.76), (1.0, 4.87), (1.01, 5.04), (1.04, 5.19), (1.09, 5.34), (1.16, 5.48), (1.25, 5.61), (1.36, 5.73), (1.48, 5.84), (1.62, 5.92), (1.76, 5.99), (1.91, 6.04), (2.07, 6.07), (2.24, 6.08), (2.4, 6.07), (2.56, 6.04), (2.71, 5.99), (2.86, 5.92), (2.99, 5.84), (3.12, 5.73), (3.23, 5.61), (3.32, 5.48), (3.39, 5.34), (3.44, 5.19), (3.47, 5.04), (3.48, 4.87)], [(2.24, 5.86), (2.11, 5.85), (1.98, 5.82), (1.87, 5.78), (1.75, 5.73), (1.65, 5.65), (1.55, 5.56), (1.46, 5.46), (1.39, 5.36), (1.33, 5.25), (1.29, 5.13), (1.26, 5.01), (1.26, 4.88), (1.26, 4.75), (1.29, 4.63), (1.33, 4.51), (1.39, 4.4), (1.46, 4.3), (1.55, 4.2), (1.65, 4.11), (1.75, 4.03), (1.87, 3.98), (1.98, 3.94), (2.11, 3.91), (2.24, 3.9), (2.37, 3.91), (2.49, 3.94), (2.61, 3.98), (2.72, 4.03), (2.83, 4.11), (2.93, 4.2), (3.02, 4.3), (3.09, 4.4), (3.15, 4.51), (3.19, 4.63), (3.22, 4.75), (3.22, 4.88), (3.22, 5.01), (3.19, 5.13), (3.15, 5.25), (3.09, 5.36), (3.02, 5.46), (2.93, 5.56), (2.83, 5.65), (2.72, 5.73), (2.61, 5.78), (2.49, 5.82), (2.37, 5.85), (2.24, 5.86)], [(0.5, 1.89), (0.52, 1.66), (0.56, 1.43), (0.64, 1.22), (0.74, 1.02), (0.87, 0.82), (1.03, 0.64), (1.21, 0.48), (1.4, 0.35), (1.6, 0.25), (1.82, 0.18), (2.04, 0.13), (2.28, 0.12), (2.52, 0.13), (2.74, 0.18), (2.96, 0.25), (3.16, 0.35), (3.35, 0.48), (3.53, 0.64), (3.69, 0.82), (3.82, 1.02), (3.92, 1.22), (3.99, 1.43), (4.03, 1.66), (4.05, 1.9), (4.03, 2.13), (3.99, 2.36), (3.92, 2.57), (3.82, 2.78), (3.69, 2.97), (3.53, 3.15), (3.35, 3.31), (3.16, 3.45), (2.96, 3.55), (2.74, 3.62), (2.52, 3.67), (2.28, 3.68), (2.05, 3.67), (1.82, 3.62), (1.61, 3.55), (1.41, 3.44), (1.21, 3.31), (1.03, 3.15), (0.87, 2.97), (0.74, 2.77), (0.64, 2.57), (0.56, 2.35), (0.52, 2.13), (0.5, 1.89)]]),

    '9': (5.05, [[(2.44, 1.56), (2.15, 1.58), (1.87, 1.64), (1.61, 1.73), (1.36, 1.86), (1.12, 2.03), (0.89, 2.24), (0.69, 2.47), (0.52, 2.72), (0.39, 2.98), (0.3, 3.25), (0.24, 3.54), (0.22, 3.84), (0.24, 4.15), (0.3, 4.44), (0.39, 4.71), (0.52, 4.97), (0.69, 5.21), (0.9, 5.44), (1.13, 5.64), (1.37, 5.8), (1.64, 5.93), (1.91, 6.02), (2.2, 6.08), (2.51, 6.1), (2.81, 6.08), (3.1, 6.02), (3.38, 5.93), (3.64, 5.8), (3.88, 5.64), (4.11, 5.44), (4.31, 5.21), (4.47, 4.97), (4.6, 4.71), (4.69, 4.44), (4.75, 4.16), (4.77, 3.86), (4.75, 3.55), (4.68, 3.24), (4.57, 2.93), (4.41, 2.63), (4.21, 2.32), (3.96, 2.01), (2.21, 0.0), (1.9, 0.0), (3.49, 1.82), (3.44, 1.78), (3.38, 1.75), (3.31, 1.72), (3.23, 1.69), (3.14, 1.66), (3.04, 1.64), (2.94, 1.61), (2.83, 1.59), (2.73, 1.58), (2.63, 1.57), (2.54, 1.56), (2.44, 1.56)], [(4.52, 3.84), (4.5, 4.12), (4.45, 4.37), (4.37, 4.62), (4.26, 4.85), (4.11, 5.07), (3.93, 5.28), (3.72, 5.46), (3.51, 5.61), (3.28, 5.72), (3.03, 5.81), (2.78, 5.86), (2.51, 5.87), (2.24, 5.86), (1.98, 5.81), (1.74, 5.72), (1.51, 5.61), (1.3, 5.46), (1.1, 5.28), (0.92, 5.07), (0.77, 4.85), (0.66, 4.62), (0.58, 4.37), (0.53, 4.11), (0.51, 3.84), (0.53, 3.57), (0.58, 3.31), (0.66, 3.06), (0.77, 2.82), (0.92, 2.6), (1.1, 2.39), (1.3, 2.21), (1.52, 2.05), (1.75, 1.94), (1.99, 1.85), (2.24, 1.8), (2.5, 1.78), (2.77, 1.8), (3.02, 1.85), (3.27, 1.94), (3.5, 2.06), (3.71, 2.21), (3.92, 2.4), (4.1, 2.61), (4.25, 2.83), (4.37, 3.06), (4.45, 3.31), (4.5, 3.57), (4.52, 3.84)]]),

    ':': (1.9, [[(0.95, -0.06), (0.87, -0.05), (0.8, -0.03), (0.75, 0.01), (0.71, 0.05), (0.69, 0.12), (0.68, 0.19), (0.69, 0.27), (0.71, 0.33), (0.75, 0.38), (0.8, 0.41), (0.87, 0.43), (0.95, 0.44), (1.03, 0.43), (1.1, 0.41), (1.15, 0.38), (1.19, 0.33), (1.21, 0.27), (1.22, 0.19), (1.21, 0.12), (1.19, 0.05), (1.15, 0.01), (1.1, -0.03), (1.03, -0.05), (0.95, -0.06)], [(0.95, 2.09), (0.87, 2.09), (0.8, 2.12), (0.75, 2.15), (0.71, 2.2), (0.69, 2.26), (0.68, 2.34), (0.69, 2.41), (0.71, 2.47), (0.75, 2.52), (0.8, 2.56), (0.87, 2.58), (0.95, 2.58), (1.03, 2.58), (1.1, 2.56), (1.15, 2.52), (1.19, 2.47), (1.21, 2.41), (1.22, 2.34), (1.21, 2.26), (1.19, 2.2), (1.15, 2.15), (1.1, 2.12), (1.03, 2.09), (0.95, 2.09)]]),

    '=': (3.29, [[(2.89, 3.69), (0.4, 3.69), (0.4, 3.94), (2.89, 3.94), (2.89, 3.69)], [(2.89, 2.66), (0.4, 2.66), (0.4, 2.9), (2.89, 2.9), (2.89, 2.66)]]),

    '?': (5.17, [[(0.36, 4.09), (0.39, 4.37), (0.45, 4.64), (0.54, 4.89), (0.65, 5.13), (0.8, 5.34), (0.97, 5.54), (1.16, 5.71), (1.38, 5.85), (1.61, 5.96), (1.86, 6.03), (2.13, 6.08), (2.42, 6.1), (2.71, 6.08), (2.98, 6.03), (3.24, 5.95), (3.47, 5.84), (3.7, 5.69), (3.9, 5.51), (4.08, 5.31), (4.23, 5.1), (4.34, 4.88), (4.42, 4.65), (4.47, 4.41), (4.49, 4.16), (4.47, 3.9), (4.42, 3.65), (4.35, 3.4), (4.24, 3.16), (4.09, 2.92), (3.92, 2.68), (3.73, 2.51), (3.53, 2.37), (3.31, 2.26), (3.08, 2.18), (2.83, 2.12), (2.58, 2.09), (2.58, 0.77), (2.32, 0.77), (2.32, 2.32), (2.43, 2.32), (2.69, 2.33), (2.93, 2.38), (3.16, 2.45), (3.37, 2.55), (3.56, 2.69), (3.73, 2.85), (3.88, 3.03), (4.01, 3.22), (4.11, 3.43), (4.18, 3.65), (4.22, 3.88), (4.23, 4.12), (4.22, 4.36), (4.17, 4.58), (4.1, 4.8), (4.0, 5.0), (3.87, 5.19), (3.71, 5.36), (3.53, 5.51), (3.33, 5.64), (3.12, 5.74), (2.9, 5.81), (2.66, 5.85), (2.41, 5.86), (2.16, 5.85), (1.92, 5.81), (1.71, 5.74), (1.5, 5.65), (1.32, 5.53), (1.15, 5.38), (1.0, 5.21), (0.88, 5.02), (0.78, 4.82), (0.7, 4.59), (0.66, 4.35), (0.63, 4.09), (0.36, 4.09)], [(2.47, -0.06), (2.38, -0.05), (2.31, -0.03), (2.26, 0.01), (2.22, 0.05), (2.2, 0.12), (2.19, 0.19), (2.2, 0.27), (2.22, 0.33), (2.26, 0.38), (2.31, 0.41), (2.38, 0.43), (2.47, 0.44), (2.55, 0.43), (2.62, 0.41), (2.68, 0.38), (2.71, 0.33), (2.74, 0.27), (2.74, 0.19), (2.74, 0.12), (2.71, 0.05), (2.68, 0.01), (2.62, -0.03), (2.55, -0.05), (2.47, -0.06)]]),

    '@': (7.04, [[(3.58, -0.1), (3.46, -0.1), (3.05, -0.08), (2.67, -0.0), (2.3, 0.13), (1.95, 0.31), (1.62, 0.55), (1.31, 0.83), (1.03, 1.15), (0.8, 1.49), (0.63, 1.85), (0.5, 2.22), (0.43, 2.61), (0.4, 3.02), (0.43, 3.43), (0.5, 3.82), (0.63, 4.19), (0.81, 4.54), (1.04, 4.87), (1.32, 5.19), (1.64, 5.47), (1.97, 5.7), (2.33, 5.88), (2.71, 6.0), (3.11, 6.08), (3.53, 6.1), (3.95, 6.08), (4.34, 6.0), (4.72, 5.88), (5.08, 5.7), (5.41, 5.47), (5.73, 5.19), (6.01, 4.88), (6.23, 4.55), (6.41, 4.19), (6.54, 3.82), (6.61, 3.43), (6.64, 3.02), (6.61, 2.61), (6.54, 2.22), (6.41, 1.84), (6.24, 1.49), (6.01, 1.15), (5.74, 0.83), (5.42, 0.54), (5.09, 0.31), (4.74, 0.13), (4.37, -0.0), (3.98, -0.08), (3.58, -0.1)], [(6.38, 3.0), (6.35, 3.39), (6.28, 3.75), (6.17, 4.1), (6.0, 4.43), (5.8, 4.74), (5.54, 5.03), (5.25, 5.29), (4.94, 5.5), (4.62, 5.66), (4.27, 5.78), (3.91, 5.85), (3.52, 5.87), (3.14, 5.85), (2.78, 5.78), (2.43, 5.66), (2.1, 5.5), (1.79, 5.29), (1.5, 5.03), (1.25, 4.74), (1.04, 4.43), (0.87, 4.1), (0.76, 3.75), (0.69, 3.39), (0.66, 3.0), (0.69, 2.62), (0.76, 2.25), (0.87, 1.91), (1.04, 1.58), (1.25, 1.27), (1.5, 0.98), (1.79, 0.72), (2.1, 0.5), (2.43, 0.34), (2.77, 0.22), (3.14, 0.15), (3.52, 0.13), (3.9, 0.15), (4.27, 0.22), (4.61, 0.34), (4.94, 0.5), (5.25, 0.72), (5.54, 0.98), (5.79, 1.27), (6.0, 1.58), (6.17, 1.91), (6.28, 2.25), (6.35, 2.62), (6.38, 3.0)], [(5.41, 4.8), (5.41, 1.2), (5.15, 1.2), (5.15, 2.04), (5.06, 1.9), (4.96, 1.77), (4.85, 1.65), (4.73, 1.55), (4.6, 1.45), (4.46, 1.36), (4.31, 1.28), (4.16, 1.22), (4.0, 1.17), (3.84, 1.14), (3.68, 1.12), (3.52, 1.11), (3.26, 1.13), (3.02, 1.17), (2.79, 1.25), (2.57, 1.36), (2.37, 1.5), (2.18, 1.67), (2.0, 1.86), (1.86, 2.06), (1.76, 2.28), (1.68, 2.51), (1.63, 2.75), (1.62, 3.0), (1.63, 3.25), (1.68, 3.49), (1.76, 3.72), (1.86, 3.94), (2.0, 4.14), (2.18, 4.33), (2.37, 4.5), (2.57, 4.64), (2.79, 4.75), (3.02, 4.83), (3.26, 4.87), (3.52, 4.89), (3.68, 4.88), (3.84, 4.86), (4.0, 4.83), (4.16, 4.78), (4.31, 4.72), (4.46, 4.64), (4.6, 4.55), (4.73, 4.45), (4.85, 4.35), (4.96, 4.23), (5.06, 4.1), (5.15, 3.96), (5.15, 4.8), (5.41, 4.8)], [(1.87, 2.99), (1.89, 2.77), (1.93, 2.56), (2.0, 2.37), (2.09, 2.18), (2.21, 2.0), (2.36, 1.83), (2.53, 1.68), (2.71, 1.55), (2.9, 1.46), (3.1, 1.39), (3.31, 1.35), (3.53, 1.34), (3.75, 1.35), (3.96, 1.39), (4.16, 1.46), (4.35, 1.55), (4.52, 1.68), (4.69, 1.83), (4.83, 2.0), (4.95, 2.18), (5.05, 2.37), (5.11, 2.57), (5.15, 2.78), (5.17, 3.0), (5.15, 3.22), (5.11, 3.43), (5.05, 3.63), (4.95, 3.82), (4.83, 4.0), (4.68, 4.17), (4.52, 4.32), (4.34, 4.44), (4.15, 4.54), (3.96, 4.61), (3.75, 4.65), (3.53, 4.66), (3.31, 4.65), (3.1, 4.61), (2.9, 4.54), (2.71, 4.44), (2.53, 4.32), (2.36, 4.16), (2.21, 3.99), (2.09, 3.81), (2.0, 3.62), (1.93, 3.42), (1.89, 3.21), (1.87, 2.99)]]),

    'A': (6.47, [[(3.23, 6.14), (6.23, 0.0), (5.95, 0.0), (4.82, 2.29), (1.61, 2.29), (0.49, 0.0), (0.24, 0.0), (3.23, 6.14)], [(3.21, 5.59), (1.71, 2.52), (4.72, 2.52), (3.21, 5.59)]]),

    'B': (3.1, [[(0.6, 6.0), (0.86, 6.0), (1.02, 5.99), (1.18, 5.96), (1.33, 5.92), (1.47, 5.86), (1.61, 5.78), (1.73, 5.68), (1.84, 5.56), (1.92, 5.44), (1.99, 5.31), (2.04, 5.16), (2.07, 5.01), (2.08, 4.85), (2.07, 4.75), (2.06, 4.64), (2.03, 4.54), (1.99, 4.44), (1.94, 4.33), (1.88, 4.23), (1.82, 4.13), (1.75, 4.04), (1.67, 3.97), (1.59, 3.9), (1.51, 3.85), (1.42, 3.82), (1.62, 3.76), (1.81, 3.68), (1.99, 3.58), (2.15, 3.46), (2.31, 3.32), (2.45, 3.16), (2.57, 2.98), (2.67, 2.8), (2.75, 2.59), (2.81, 2.37), (2.84, 2.14), (2.86, 1.89), (2.84, 1.64), (2.79, 1.4), (2.71, 1.18), (2.6, 0.96), (2.45, 0.76), (2.27, 0.56), (2.07, 0.39), (1.86, 0.25), (1.63, 0.14), (1.38, 0.06), (1.13, 0.02), (0.86, 0.0), (0.6, 0.0), (0.6, 6.0)], [(0.86, 3.67), (0.86, 0.22), (0.92, 0.22), (1.14, 0.24), (1.36, 0.28), (1.56, 0.35), (1.75, 0.45), (1.94, 0.58), (2.11, 0.74), (2.26, 0.91), (2.39, 1.1), (2.48, 1.3), (2.55, 1.5), (2.59, 1.72), (2.61, 1.95), (2.59, 2.18), (2.55, 2.4), (2.48, 2.61), (2.39, 2.8), (2.26, 2.99), (2.11, 3.16), (1.94, 3.32), (1.76, 3.45), (1.57, 3.54), (1.36, 3.62), (1.15, 3.66), (0.92, 3.67), (0.86, 3.67)], [(0.86, 5.78), (0.86, 3.89), (0.92, 3.89), (1.04, 3.9), (1.15, 3.92), (1.26, 3.96), (1.36, 4.02), (1.46, 4.09), (1.56, 4.18), (1.64, 4.28), (1.71, 4.38), (1.76, 4.49), (1.8, 4.61), (1.82, 4.73), (1.83, 4.85), (1.82, 4.98), (1.8, 5.09), (1.76, 5.21), (1.71, 5.31), (1.64, 5.41), (1.56, 5.5), (1.47, 5.59), (1.37, 5.66), (1.26, 5.71), (1.15, 5.75), (1.04, 5.77), (0.92, 5.78), (0.86, 5.78)]]),

    'C': (5.58, [[(3.52, -0.09), (3.43, -0.09), (3.16, -0.08), (2.9, -0.04), (2.64, 0.02), (2.38, 0.1), (2.14, 0.21), (1.9, 0.34), (1.67, 0.5), (1.45, 0.66), (1.26, 0.85), (1.08, 1.05), (0.92, 1.26), (0.77, 1.49), (0.65, 1.73), (0.54, 1.98), (0.46, 2.23), (0.41, 2.49), (0.37, 2.75), (0.36, 3.02), (0.39, 3.43), (0.46, 3.82), (0.59, 4.2), (0.77, 4.55), (1.0, 4.89), (1.28, 5.2), (1.6, 5.48), (1.93, 5.71), (2.29, 5.89), (2.67, 6.02), (3.06, 6.09), (3.48, 6.12), (3.76, 6.11), (4.04, 6.07), (4.31, 6.01), (4.58, 5.92), (4.85, 5.81), (5.1, 5.67), (5.1, 5.38), (4.85, 5.53), (4.59, 5.66), (4.32, 5.76), (4.05, 5.83), (3.77, 5.87), (3.48, 5.89), (3.1, 5.86), (2.73, 5.79), (2.39, 5.68), (2.06, 5.51), (1.75, 5.3), (1.46, 5.04), (1.21, 4.75), (1.0, 4.44), (0.83, 4.12), (0.72, 3.77), (0.65, 3.4), (0.62, 3.02), (0.65, 2.64), (0.72, 2.27), (0.83, 1.92), (1.0, 1.59), (1.21, 1.28), (1.46, 0.99), (1.75, 0.73), (2.06, 0.52), (2.39, 0.36), (2.73, 0.24), (3.1, 0.17), (3.48, 0.14), (3.77, 0.16), (4.05, 0.2), (4.32, 0.27), (4.59, 0.37), (4.85, 0.5), (5.1, 0.66), (5.1, 0.36), (4.86, 0.22), (4.6, 0.11), (4.34, 0.02), (4.08, -0.04), (3.8, -0.08), (3.52, -0.09)]]),

    'D': (4.21, [[(0.6, 6.0), (0.86, 6.0), (1.29, 5.98), (1.69, 5.9), (2.07, 5.78), (2.42, 5.61), (2.73, 5.39), (3.02, 5.12), (3.28, 4.81), (3.48, 4.49), (3.64, 4.14), (3.76, 3.78), (3.83, 3.4), (3.85, 3.0), (3.83, 2.59), (3.76, 2.21), (3.64, 1.85), (3.48, 1.51), (3.28, 1.18), (3.03, 0.88), (2.74, 0.61), (2.42, 0.39), (2.08, 0.22), (1.7, 0.1), (1.29, 0.02), (0.86, 0.0), (0.6, 0.0), (0.6, 6.0)], [(0.92, 5.76), (0.86, 5.76), (0.86, 0.25), (0.92, 0.25), (1.3, 0.27), (1.65, 0.34), (1.98, 0.45), (2.29, 0.61), (2.58, 0.81), (2.84, 1.06), (3.06, 1.33), (3.25, 1.63), (3.4, 1.95), (3.5, 2.28), (3.56, 2.63), (3.58, 3.0), (3.56, 3.36), (3.5, 3.72), (3.4, 4.05), (3.25, 4.36), (3.06, 4.66), (2.84, 4.94), (2.58, 5.19), (2.29, 5.4), (1.98, 5.56), (1.65, 5.67), (1.3, 5.74), (0.92, 5.76)]]),

    'E': (2.95, [[(0.6, 6.0), (2.75, 6.0), (2.75, 5.77), (0.86, 5.77), (0.86, 2.5), (2.44, 2.5), (2.44, 2.27), (0.86, 2.27), (0.86, 0.23), (2.75, 0.23), (2.75, 0.0), (0.6, 0.0), (0.6, 6.0)]]),

    'F': (2.94, [[(0.6, 6.0), (2.74, 6.0), (2.74, 5.77), (0.86, 5.77), (0.86, 2.52), (2.42, 2.52), (2.42, 2.29), (0.86, 2.29), (0.86, 0.0), (0.6, 0.0), (0.6, 6.0)]]),

    'G': (5.54, [[(2.86, 2.29), (2.86, 2.52), (5.1, 2.52), (5.1, 0.35), (4.86, 0.22), (4.62, 0.11), (4.36, 0.02), (4.09, -0.04), (3.81, -0.08), (3.52, -0.09), (3.43, -0.09), (3.16, -0.08), (2.9, -0.04), (2.64, 0.02), (2.38, 0.1), (2.14, 0.21), (1.9, 0.34), (1.67, 0.5), (1.45, 0.66), (1.26, 0.85), (1.08, 1.05), (0.92, 1.26), (0.77, 1.49), (0.65, 1.73), (0.54, 1.98), (0.46, 2.23), (0.41, 2.49), (0.37, 2.75), (0.36, 3.02), (0.39, 3.43), (0.46, 3.82), (0.59, 4.2), (0.77, 4.55), (1.0, 4.89), (1.28, 5.2), (1.6, 5.48), (1.93, 5.71), (2.29, 5.89), (2.67, 6.02), (3.06, 6.09), (3.48, 6.12), (3.76, 6.11), (4.04, 6.07), (4.31, 6.01), (4.58, 5.92), (4.85, 5.81), (5.1, 5.67), (5.1, 5.38), (4.85, 5.53), (4.59, 5.66), (4.32, 5.76), (4.05, 5.83), (3.77, 5.87), (3.48, 5.89), (3.1, 5.86), (2.73, 5.79), (2.39, 5.68), (2.06, 5.51), (1.75, 5.3), (1.46, 5.04), (1.21, 4.75), (1.0, 4.44), (0.83, 4.12), (0.72, 3.77), (0.65, 3.4), (0.62, 3.02), (0.65, 2.64), (0.72, 2.27), (0.83, 1.92), (1.0, 1.59), (1.21, 1.28), (1.46, 0.99), (1.75, 0.73), (2.06, 0.52), (2.39, 0.36), (2.73, 0.24), (3.1, 0.17), (3.48, 0.14), (3.7, 0.15), (3.92, 0.18), (4.15, 0.23), (4.38, 0.29), (4.61, 0.38), (4.84, 0.48), (4.84, 2.29), (2.86, 2.29)]]),

    'H': (5.84, [[(4.98, 6.0), (5.24, 6.0), (5.24, 0.0), (4.98, 0.0), (4.98, 2.29), (0.86, 2.29), (0.86, 0.0), (0.6, 0.0), (0.6, 6.0), (0.86, 6.0), (0.86, 2.52), (4.98, 2.52), (4.98, 6.0)]]),

    'I': (1.54, [[(0.64, 6.0), (0.9, 6.0), (0.9, 0.0), (0.64, 0.0), (0.64, 6.0)]]),

    'J': (3.74, [[(1.39, 5.77), (1.39, 6.0), (3.14, 6.0), (3.14, 1.84), (3.12, 1.56), (3.08, 1.3), (3.02, 1.05), (2.92, 0.82), (2.81, 0.61), (2.66, 0.42), (2.49, 0.26), (2.31, 0.12), (2.11, 0.02), (1.9, -0.06), (1.66, -0.1), (1.42, -0.12), (1.34, -0.12), (1.13, -0.11), (0.92, -0.07), (0.72, -0.01), (0.53, 0.08), (0.34, 0.2), (0.16, 0.34), (0.16, 0.66), (0.33, 0.5), (0.52, 0.36), (0.71, 0.25), (0.92, 0.17), (1.14, 0.13), (1.37, 0.11), (1.59, 0.13), (1.8, 0.16), (2.0, 0.23), (2.17, 0.32), (2.33, 0.44), (2.47, 0.59), (2.59, 0.75), (2.69, 0.94), (2.77, 1.13), (2.83, 1.34), (2.86, 1.57), (2.87, 1.81), (2.87, 5.77), (1.39, 5.77)]]),

    'K': (4.58, [[(0.6, 6.0), (0.86, 6.0), (0.86, 3.8), (3.39, 6.0), (3.71, 6.0), (0.97, 3.61), (4.42, 0.0), (4.06, 0.0), (0.86, 3.34), (0.86, 0.0), (0.6, 0.0), (0.6, 6.0)]]),

    'L': (2.88, [[(0.86, 6.0), (0.86, 0.23), (2.72, 0.23), (2.72, 0.0), (0.6, 0.0), (0.6, 6.0), (0.86, 6.0)]]),

    'M': (7.35, [[(6.75, 6.0), (6.75, 0.0), (6.49, 0.0), (6.49, 5.69), (3.66, -0.11), (0.84, 5.69), (0.84, 0.0), (0.6, 0.0), (0.6, 6.0), (0.98, 6.0), (3.68, 0.46), (6.38, 6.0), (6.75, 6.0)]]),

    'N': (5.85, [[(5.02, 6.0), (5.25, 6.0), (5.25, -0.09), (0.83, 5.34), (0.83, 0.0), (0.6, 0.0), (0.6, 6.09), (5.02, 0.66), (5.02, 6.0)]]),

    'O': (6.96, [[(3.54, -0.1), (3.42, -0.1), (3.01, -0.08), (2.63, -0.0), (2.26, 0.13), (1.91, 0.31), (1.58, 0.55), (1.27, 0.83), (0.99, 1.15), (0.76, 1.49), (0.59, 1.85), (0.46, 2.22), (0.39, 2.61), (0.36, 3.02), (0.39, 3.43), (0.46, 3.82), (0.59, 4.19), (0.77, 4.54), (1.0, 4.87), (1.28, 5.19), (1.6, 5.47), (1.93, 5.7), (2.29, 5.88), (2.67, 6.0), (3.07, 6.08), (3.49, 6.1), (3.91, 6.08), (4.3, 6.0), (4.68, 5.88), (5.04, 5.7), (5.37, 5.47), (5.69, 5.19), (5.97, 4.88), (6.19, 4.55), (6.37, 4.19), (6.5, 3.82), (6.57, 3.43), (6.6, 3.02), (6.57, 2.61), (6.5, 2.22), (6.37, 1.84), (6.2, 1.49), (5.97, 1.15), (5.7, 0.83), (5.38, 0.54), (5.05, 0.31), (4.7, 0.13), (4.33, -0.0), (3.94, -0.08), (3.54, -0.1)], [(6.34, 3.0), (6.31, 3.39), (6.24, 3.75), (6.13, 4.1), (5.96, 4.43), (5.76, 4.74), (5.5, 5.03), (5.21, 5.29), (4.9, 5.5), (4.58, 5.66), (4.23, 5.78), (3.87, 5.85), (3.48, 5.87), (3.1, 5.85), (2.74, 5.78), (2.39, 5.66), (2.06, 5.5), (1.75, 5.29), (1.46, 5.03), (1.21, 4.74), (1.0, 4.43), (0.83, 4.1), (0.72, 3.75), (0.65, 3.39), (0.62, 3.0), (0.65, 2.62), (0.72, 2.25), (0.83, 1.91), (1.0, 1.58), (1.21, 1.27), (1.46, 0.98), (1.75, 0.72), (2.06, 0.5), (2.39, 0.34), (2.73, 0.22), (3.1, 0.15), (3.48, 0.13), (3.86, 0.15), (4.23, 0.22), (4.57, 0.34), (4.9, 0.5), (5.21, 0.72), (5.5, 0.98), (5.75, 1.27), (5.96, 1.58), (6.13, 1.91), (6.24, 2.25), (6.31, 2.62), (6.34, 3.0)]]),

    'P': (3.12, [[(0.59, 6.0), (0.86, 6.0), (1.13, 5.98), (1.38, 5.94), (1.63, 5.86), (1.86, 5.75), (2.07, 5.6), (2.27, 5.43), (2.45, 5.23), (2.6, 5.02), (2.71, 4.8), (2.79, 4.57), (2.84, 4.33), (2.86, 4.08), (2.84, 3.83), (2.79, 3.59), (2.71, 3.36), (2.59, 3.14), (2.44, 2.94), (2.25, 2.74), (2.05, 2.57), (1.84, 2.43), (1.62, 2.32), (1.39, 2.25), (1.16, 2.2), (0.92, 2.18), (0.86, 2.18), (0.86, 0.0), (0.59, 0.0), (0.59, 6.0)], [(0.86, 2.41), (0.92, 2.41), (1.14, 2.42), (1.35, 2.46), (1.55, 2.53), (1.74, 2.63), (1.92, 2.75), (2.09, 2.9), (2.24, 3.07), (2.37, 3.26), (2.47, 3.45), (2.54, 3.65), (2.58, 3.86), (2.59, 4.08), (2.58, 4.3), (2.54, 4.51), (2.46, 4.72), (2.37, 4.91), (2.24, 5.09), (2.08, 5.26), (1.91, 5.42), (1.73, 5.54), (1.54, 5.64), (1.34, 5.71), (1.13, 5.75), (0.92, 5.77), (0.86, 5.77), (0.86, 2.41)]]),

    'Q': (6.96, [[(6.6, 3.01), (6.59, 2.77), (6.56, 2.54), (6.52, 2.31), (6.45, 2.09), (6.37, 1.86), (6.27, 1.64), (6.15, 1.43), (6.02, 1.23), (5.88, 1.04), (5.73, 0.87), (5.56, 0.7), (5.38, 0.55), (6.03, -0.1), (5.68, -0.1), (5.18, 0.4), (4.93, 0.25), (4.66, 0.12), (4.39, 0.03), (4.11, -0.04), (3.82, -0.08), (3.52, -0.1), (3.43, -0.1), (3.16, -0.08), (2.9, -0.05), (2.64, 0.01), (2.38, 0.1), (2.14, 0.2), (1.9, 0.34), (1.67, 0.49), (1.45, 0.66), (1.26, 0.84), (1.08, 1.04), (0.92, 1.25), (0.77, 1.48), (0.65, 1.73), (0.54, 1.97), (0.46, 2.22), (0.41, 2.48), (0.37, 2.74), (0.36, 3.01), (0.39, 3.42), (0.46, 3.82), (0.59, 4.19), (0.77, 4.55), (1.0, 4.88), (1.28, 5.2), (1.6, 5.48), (1.93, 5.7), (2.29, 5.88), (2.67, 6.01), (3.07, 6.09), (3.49, 6.11), (3.91, 6.09), (4.3, 6.01), (4.68, 5.88), (5.04, 5.71), (5.37, 5.48), (5.69, 5.2), (5.97, 4.89), (6.19, 4.55), (6.37, 4.2), (6.5, 3.82), (6.57, 3.42), (6.6, 3.01)], [(3.48, 0.14), (3.75, 0.15), (4.01, 0.18), (4.27, 0.25), (4.52, 0.33), (4.77, 0.44), (5.01, 0.58), (3.62, 1.94), (3.97, 1.94), (5.2, 0.73), (5.37, 0.87), (5.52, 1.02), (5.66, 1.19), (5.79, 1.36), (5.91, 1.55), (6.02, 1.74), (6.12, 1.95), (6.2, 2.15), (6.26, 2.36), (6.3, 2.58), (6.33, 2.79), (6.34, 3.01), (6.31, 3.39), (6.24, 3.76), (6.13, 4.11), (5.96, 4.44), (5.76, 4.75), (5.5, 5.04), (5.21, 5.29), (4.9, 5.5), (4.58, 5.67), (4.23, 5.79), (3.87, 5.86), (3.48, 5.88), (3.1, 5.86), (2.74, 5.79), (2.39, 5.67), (2.06, 5.5), (1.75, 5.29), (1.46, 5.04), (1.21, 4.75), (1.0, 4.44), (0.83, 4.11), (0.72, 3.76), (0.65, 3.4), (0.62, 3.01), (0.65, 2.63), (0.72, 2.26), (0.83, 1.92), (1.0, 1.59), (1.21, 1.28), (1.46, 0.98), (1.75, 0.72), (2.06, 0.51), (2.39, 0.35), (2.73, 0.23), (3.1, 0.16), (3.48, 0.14)]]),

    'R': (3.26, [[(0.6, 6.0), (0.94, 6.0), (1.2, 5.98), (1.44, 5.94), (1.67, 5.86), (1.9, 5.75), (2.11, 5.6), (2.31, 5.43), (2.49, 5.23), (2.63, 5.02), (2.75, 4.81), (2.83, 4.58), (2.88, 4.34), (2.9, 4.08), (2.88, 3.83), (2.83, 3.59), (2.75, 3.36), (2.63, 3.15), (2.48, 2.94), (2.3, 2.74), (2.09, 2.57), (1.89, 2.43), (1.67, 2.32), (1.46, 2.24), (1.23, 2.19), (1.01, 2.18), (0.95, 2.18), (3.02, 0.0), (2.67, 0.0), (0.86, 1.9), (0.86, 0.0), (0.6, 0.0), (0.6, 6.0)], [(0.86, 2.41), (1.0, 2.41), (1.21, 2.42), (1.42, 2.46), (1.61, 2.53), (1.8, 2.63), (1.97, 2.75), (2.14, 2.9), (2.3, 3.07), (2.42, 3.26), (2.52, 3.45), (2.58, 3.65), (2.63, 3.86), (2.64, 4.08), (2.63, 4.3), (2.58, 4.51), (2.51, 4.72), (2.41, 4.91), (2.28, 5.09), (2.13, 5.26), (1.95, 5.42), (1.77, 5.54), (1.58, 5.64), (1.38, 5.71), (1.17, 5.75), (0.96, 5.77), (0.86, 5.77), (0.86, 2.41)]]),

    'S': (3.98, [[(0.86, 4.96), (0.86, 4.92), (0.88, 4.75), (0.93, 4.59), (1.0, 4.44), (1.11, 4.29), (1.25, 4.14), (1.42, 4.0), (1.51, 3.94), (1.59, 3.88), (1.68, 3.83), (1.77, 3.77), (1.87, 3.71), (1.96, 3.65), (2.06, 3.59), (2.16, 3.53), (2.26, 3.47), (2.36, 3.41), (2.46, 3.35), (2.56, 3.28), (2.66, 3.22), (2.76, 3.15), (2.85, 3.08), (2.94, 3.01), (3.03, 2.94), (3.11, 2.87), (3.19, 2.79), (3.26, 2.71), (3.33, 2.62), (3.39, 2.53), (3.45, 2.43), (3.51, 2.33), (3.56, 2.22), (3.59, 2.11), (3.62, 1.99), (3.65, 1.87), (3.66, 1.75), (3.66, 1.62), (3.66, 1.54), (3.65, 1.3), (3.61, 1.07), (3.54, 0.86), (3.43, 0.67), (3.31, 0.49), (3.15, 0.34), (2.97, 0.2), (2.78, 0.09), (2.57, 0.0), (2.35, -0.06), (2.12, -0.1), (1.87, -0.11), (1.55, -0.09), (1.26, -0.02), (0.98, 0.09), (0.74, 0.25), (0.52, 0.46), (0.32, 0.71), (0.32, 1.14), (0.39, 1.0), (0.48, 0.86), (0.58, 0.73), (0.68, 0.61), (0.8, 0.5), (0.93, 0.4), (1.07, 0.32), (1.22, 0.25), (1.39, 0.19), (1.56, 0.15), (1.74, 0.13), (1.94, 0.12), (2.13, 0.13), (2.32, 0.16), (2.5, 0.22), (2.66, 0.29), (2.82, 0.39), (2.98, 0.5), (3.11, 0.64), (3.22, 0.79), (3.31, 0.95), (3.37, 1.13), (3.4, 1.32), (3.42, 1.53), (3.42, 1.58), (3.41, 1.71), (3.39, 1.84), (3.36, 1.96), (3.32, 2.08), (3.27, 2.2), (3.21, 2.31), (3.14, 2.42), (3.06, 2.52), (2.97, 2.61), (2.88, 2.7), (2.79, 2.78), (2.69, 2.85), (2.58, 2.92), (2.47, 3.0), (2.36, 3.07), (2.25, 3.14), (2.13, 3.22), (2.01, 3.3), (1.89, 3.37), (1.77, 3.45), (1.65, 3.52), (1.54, 3.59), (1.43, 3.66), (1.33, 3.73), (1.23, 3.8), (1.13, 3.87), (1.04, 3.95), (0.96, 4.04), (0.88, 4.13), (0.81, 4.23), (0.74, 4.33), (0.69, 4.44), (0.65, 4.55), (0.62, 4.66), (0.61, 4.78), (0.6, 4.9), (0.6, 4.95), (0.61, 5.13), (0.64, 5.3), (0.69, 5.45), (0.76, 5.58), (0.85, 5.7), (0.96, 5.81), (1.08, 5.9), (1.22, 5.97), (1.36, 6.03), (1.51, 6.07), (1.68, 6.1), (1.85, 6.1), (2.08, 6.09), (2.3, 6.04), (2.51, 5.97), (2.69, 5.86), (2.86, 5.73), (3.02, 5.56), (3.02, 5.15), (2.95, 5.26), (2.88, 5.36), (2.8, 5.45), (2.71, 5.54), (2.62, 5.61), (2.52, 5.68), (2.41, 5.74), (2.3, 5.79), (2.18, 5.82), (2.06, 5.85), (1.94, 5.87), (1.81, 5.87), (1.68, 5.87), (1.56, 5.84), (1.45, 5.81), (1.34, 5.76), (1.24, 5.7), (1.14, 5.63), (1.06, 5.54), (0.99, 5.45), (0.93, 5.34), (0.89, 5.22), (0.87, 5.1), (0.86, 4.96)]]),

    'T': (3.34, [[(3.18, 6.0), (3.18, 5.77), (1.81, 5.77), (1.81, 0.0), (1.54, 0.0), (1.54, 5.77), (0.16, 5.77), (0.16, 6.0), (3.18, 6.0)]]),

    'U': (4.78, [[(2.43, -0.11), (2.35, -0.11), (2.11, -0.1), (1.89, -0.06), (1.67, 0.02), (1.47, 0.12), (1.28, 0.24), (1.11, 0.4), (0.95, 0.58), (0.83, 0.77), (0.73, 0.98), (0.66, 1.2), (0.61, 1.44), (0.6, 1.69), (0.6, 6.0), (0.86, 6.0), (0.86, 1.7), (0.88, 1.48), (0.91, 1.27), (0.97, 1.07), (1.06, 0.89), (1.17, 0.72), (1.3, 0.57), (1.46, 0.43), (1.62, 0.32), (1.8, 0.23), (1.98, 0.17), (2.18, 0.13), (2.39, 0.12), (2.6, 0.13), (2.8, 0.17), (2.99, 0.23), (3.16, 0.32), (3.32, 0.43), (3.48, 0.56), (3.61, 0.72), (3.72, 0.89), (3.8, 1.07), (3.86, 1.26), (3.9, 1.47), (3.91, 1.7), (3.91, 6.0), (4.18, 6.0), (4.18, 1.7), (4.16, 1.45), (4.12, 1.21), (4.05, 0.99), (3.95, 0.78), (3.82, 0.58), (3.67, 0.4), (3.49, 0.25), (3.3, 0.12), (3.1, 0.02), (2.89, -0.05), (2.67, -0.1), (2.43, -0.11)]]),

    'V': (6.29, [[(3.14, -0.14), (0.16, 6.0), (0.45, 6.0), (3.17, 0.44), (5.87, 6.0), (6.13, 6.0), (3.14, -0.14)]]),

    'W': (8.18, [[(2.79, -0.1), (0.16, 6.0), (0.46, 6.0), (2.83, 0.5), (3.94, 3.1), (2.7, 6.0), (2.99, 6.0), (4.1, 3.37), (5.25, 6.0), (5.47, 6.0), (4.22, 3.11), (5.36, 0.48), (7.78, 6.0), (8.0, 6.0), (5.34, -0.1), (4.06, 2.82), (2.79, -0.1)]]),

    'X': (3.86, [[(3.35, 6.0), (2.06, 3.36), (3.7, 0.0), (3.41, 0.0), (1.91, 3.08), (0.41, 0.0), (0.16, 0.0), (1.78, 3.35), (0.46, 6.0), (0.77, 6.0), (1.94, 3.62), (3.1, 6.0), (3.35, 6.0)]]),

    'Y': (4.19, [[(2.25, 0.0), (1.98, 0.0), (1.98, 2.4), (0.16, 6.0), (0.45, 6.0), (2.14, 2.68), (3.79, 6.0), (4.03, 6.0), (2.25, 2.4), (2.25, 0.0)]]),

    'Z': (3.42, [[(3.22, 0.23), (3.22, 0.0), (0.2, 0.0), (2.84, 5.77), (0.2, 5.77), (0.2, 6.0), (3.24, 6.0), (0.59, 0.23), (3.22, 0.23)]]),

    '[': (1.72, [[(0.84, 6.3), (0.84, -0.43), (1.6, -0.43), (1.6, -0.66), (0.58, -0.66), (0.58, 6.53), (1.6, 6.53), (1.6, 6.3), (0.84, 6.3)]]),

    ']': (1.72, [[(0.9, -0.43), (0.9, 6.3), (0.12, 6.3), (0.12, 6.53), (1.16, 6.53), (1.16, -0.66), (0.12, -0.66), (0.12, -0.43), (0.9, -0.43)]]),

    '_': (2.86, [[(2.66, 0.0), (0.2, 0.0), (0.2, 0.25), (2.66, 0.25), (2.66, 0.0)]]),

    'Ё': (3.03, [[(2.75, 5.77), (0.86, 5.77), (0.86, 2.5), (2.44, 2.5), (2.44, 2.27), (0.86, 2.27), (0.86, 0.23), (2.75, 0.23), (2.75, 0.0), (0.6, 0.0), (0.6, 6.0), (2.75, 6.0), (2.75, 5.77)], [(1.25, 6.87), (1.18, 6.88), (1.12, 6.9), (1.07, 6.93), (1.04, 6.97), (1.02, 7.02), (1.02, 7.09), (1.02, 7.15), (1.04, 7.21), (1.07, 7.25), (1.12, 7.28), (1.18, 7.3), (1.25, 7.3), (1.32, 7.3), (1.38, 7.28), (1.42, 7.25), (1.45, 7.21), (1.47, 7.15), (1.48, 7.09), (1.47, 7.02), (1.45, 6.97), (1.42, 6.93), (1.38, 6.9), (1.32, 6.88), (1.25, 6.87)], [(2.09, 6.87), (2.02, 6.88), (1.97, 6.9), (1.93, 6.93), (1.9, 6.97), (1.88, 7.02), (1.87, 7.09), (1.88, 7.15), (1.9, 7.21), (1.93, 7.25), (1.97, 7.28), (2.02, 7.3), (2.09, 7.3), (2.16, 7.3), (2.21, 7.28), (2.26, 7.25), (2.29, 7.21), (2.31, 7.15), (2.31, 7.09), (2.31, 7.02), (2.29, 6.97), (2.26, 6.93), (2.21, 6.9), (2.16, 6.88), (2.09, 6.87)]]),

    'А': (6.39, [[(3.19, 6.14), (6.19, 0.0), (5.91, 0.0), (4.78, 2.29), (1.57, 2.29), (0.45, 0.0), (0.2, 0.0), (3.19, 6.14)], [(3.17, 5.59), (1.67, 2.52), (4.68, 2.52), (3.17, 5.59)]]),

    'Б': (3.14, [[(0.6, 0.0), (0.6, 6.0), (2.52, 6.0), (2.52, 5.77), (0.86, 5.77), (0.86, 3.82), (0.94, 3.82), (1.18, 3.8), (1.42, 3.75), (1.65, 3.67), (1.87, 3.56), (2.08, 3.42), (2.28, 3.25), (2.46, 3.05), (2.6, 2.85), (2.72, 2.63), (2.8, 2.4), (2.85, 2.16), (2.86, 1.9), (2.85, 1.65), (2.8, 1.41), (2.71, 1.18), (2.6, 0.96), (2.45, 0.76), (2.26, 0.56), (2.06, 0.39), (1.84, 0.25), (1.61, 0.14), (1.38, 0.06), (1.13, 0.02), (0.86, 0.0), (0.6, 0.0)], [(0.86, 3.59), (0.86, 0.22), (0.93, 0.22), (1.14, 0.24), (1.35, 0.28), (1.55, 0.35), (1.74, 0.45), (1.92, 0.57), (2.09, 0.72), (2.25, 0.9), (2.37, 1.08), (2.47, 1.27), (2.54, 1.47), (2.59, 1.69), (2.6, 1.91), (2.59, 2.13), (2.55, 2.34), (2.48, 2.55), (2.38, 2.74), (2.26, 2.92), (2.11, 3.09), (1.94, 3.24), (1.76, 3.37), (1.57, 3.47), (1.37, 3.54), (1.15, 3.58), (0.93, 3.59), (0.86, 3.59)]]),

    'В': (3.14, [[(0.6, 6.0), (0.86, 6.0), (1.02, 5.99), (1.18, 5.96), (1.33, 5.92), (1.47, 5.86), (1.61, 5.78), (1.73, 5.68), (1.84, 5.56), (1.92, 5.44), (1.99, 5.31), (2.04, 5.16), (2.07, 5.01), (2.08, 4.85), (2.07, 4.75), (2.06, 4.64), (2.03, 4.54), (1.99, 4.44), (1.94, 4.33), (1.88, 4.23), (1.82, 4.13), (1.75, 4.04), (1.67, 3.97), (1.59, 3.9), (1.51, 3.85), (1.42, 3.82), (1.62, 3.76), (1.81, 3.68), (1.99, 3.58), (2.15, 3.46), (2.31, 3.32), (2.45, 3.16), (2.57, 2.98), (2.67, 2.8), (2.75, 2.59), (2.81, 2.37), (2.84, 2.14), (2.86, 1.89), (2.84, 1.64), (2.79, 1.4), (2.71, 1.18), (2.6, 0.96), (2.45, 0.76), (2.27, 0.56), (2.07, 0.39), (1.86, 0.25), (1.63, 0.14), (1.38, 0.06), (1.13, 0.02), (0.86, 0.0), (0.6, 0.0), (0.6, 6.0)], [(0.86, 3.67), (0.86, 0.22), (0.92, 0.22), (1.14, 0.24), (1.36, 0.28), (1.56, 0.35), (1.75, 0.45), (1.94, 0.58), (2.11, 0.74), (2.26, 0.91), (2.39, 1.1), (2.48, 1.3), (2.55, 1.5), (2.59, 1.72), (2.61, 1.95), (2.59, 2.18), (2.55, 2.4), (2.48, 2.61), (2.39, 2.8), (2.26, 2.99), (2.11, 3.16), (1.94, 3.32), (1.76, 3.45), (1.57, 3.54), (1.36, 3.62), (1.15, 3.66), (0.92, 3.67), (0.86, 3.67)], [(0.86, 5.78), (0.86, 3.89), (0.92, 3.89), (1.04, 3.9), (1.15, 3.92), (1.26, 3.96), (1.36, 4.02), (1.46, 4.09), (1.56, 4.18), (1.64, 4.28), (1.71, 4.38), (1.76, 4.49), (1.8, 4.61), (1.82, 4.73), (1.83, 4.85), (1.82, 4.98), (1.8, 5.09), (1.76, 5.21), (1.71, 5.31), (1.64, 5.41), (1.56, 5.5), (1.47, 5.59), (1.37, 5.66), (1.26, 5.71), (1.15, 5.75), (1.04, 5.77), (0.92, 5.78), (0.86, 5.78)]]),

    'Г': (2.94, [[(2.74, 5.77), (0.86, 5.77), (0.86, 0.0), (0.6, 0.0), (0.6, 6.0), (2.74, 6.0), (2.74, 5.77)]]),

    'Д': (7.16, [[(0.28, -0.78), (0.28, 0.23), (0.72, 0.23), (3.61, 6.14), (6.5, 0.23), (6.88, 0.23), (6.88, -0.78), (6.63, -0.78), (6.63, 0.0), (0.51, 0.0), (0.51, -0.78), (0.28, -0.78)], [(3.58, 5.58), (0.97, 0.23), (6.22, 0.23), (3.58, 5.58)]]),

    'Е': (2.95, [[(2.75, 5.77), (0.86, 5.77), (0.86, 2.5), (2.44, 2.5), (2.44, 2.27), (0.86, 2.27), (0.86, 0.23), (2.75, 0.23), (2.75, 0.0), (0.6, 0.0), (0.6, 6.0), (2.75, 6.0), (2.75, 5.77)]]),

    'Ж': (7.34, [[(3.54, 6.0), (3.8, 6.0), (3.8, 3.83), (5.79, 6.0), (6.09, 6.0), (3.9, 3.62), (7.14, 0.0), (6.82, 0.0), (3.8, 3.34), (3.8, 0.0), (3.54, 0.0), (3.54, 3.34), (0.54, 0.0), (0.2, 0.0), (3.46, 3.62), (1.26, 6.0), (1.55, 6.0), (3.54, 3.83), (3.54, 6.0)]]),

    'З': (4.28, [[(3.11, 4.9), (3.09, 4.69), (3.04, 4.49), (2.95, 4.31), (2.83, 4.14), (2.67, 4.0), (2.47, 3.86), (2.68, 3.8), (2.88, 3.72), (3.06, 3.61), (3.23, 3.48), (3.39, 3.32), (3.54, 3.14), (3.67, 2.94), (3.77, 2.74), (3.85, 2.54), (3.91, 2.32), (3.95, 2.1), (3.96, 1.88), (3.94, 1.61), (3.89, 1.36), (3.81, 1.12), (3.69, 0.9), (3.54, 0.68), (3.36, 0.48), (3.15, 0.3), (2.93, 0.16), (2.7, 0.04), (2.45, -0.04), (2.19, -0.09), (1.91, -0.1), (1.74, -0.1), (1.58, -0.08), (1.42, -0.05), (1.26, -0.0), (1.11, 0.05), (0.96, 0.12), (0.82, 0.21), (0.69, 0.3), (0.58, 0.4), (0.47, 0.51), (0.37, 0.63), (0.28, 0.76), (0.28, 1.21), (0.36, 1.05), (0.45, 0.91), (0.55, 0.77), (0.67, 0.65), (0.79, 0.53), (0.93, 0.43), (1.08, 0.34), (1.24, 0.26), (1.4, 0.2), (1.56, 0.16), (1.74, 0.14), (1.92, 0.13), (2.16, 0.14), (2.38, 0.19), (2.6, 0.26), (2.8, 0.36), (2.99, 0.49), (3.17, 0.65), (3.33, 0.83), (3.46, 1.02), (3.56, 1.22), (3.64, 1.44), (3.68, 1.66), (3.7, 1.9), (3.68, 2.14), (3.64, 2.37), (3.57, 2.58), (3.47, 2.79), (3.34, 2.98), (3.18, 3.17), (3.0, 3.33), (2.81, 3.47), (2.61, 3.57), (2.39, 3.64), (2.16, 3.69), (1.92, 3.7), (1.62, 3.7), (1.62, 3.93), (1.87, 3.93), (2.0, 3.94), (2.13, 3.96), (2.25, 4.0), (2.36, 4.06), (2.47, 4.13), (2.56, 4.22), (2.65, 4.32), (2.72, 4.42), (2.78, 4.53), (2.82, 4.65), (2.84, 4.77), (2.85, 4.9), (2.84, 5.03), (2.82, 5.16), (2.78, 5.28), (2.72, 5.39), (2.65, 5.49), (2.56, 5.59), (2.47, 5.67), (2.37, 5.75), (2.26, 5.8), (2.15, 5.84), (2.03, 5.86), (1.91, 5.87), (1.79, 5.87), (1.68, 5.85), (1.57, 5.83), (1.46, 5.79), (1.37, 5.74), (1.27, 5.69), (1.19, 5.62), (1.11, 5.55), (1.04, 5.48), (0.99, 5.39), (0.94, 5.3), (0.9, 5.21), (0.9, 5.62), (1.03, 5.77), (1.17, 5.89), (1.31, 5.98), (1.47, 6.05), (1.64, 6.09), (1.82, 6.1), (2.01, 6.09), (2.18, 6.06), (2.33, 6.02), (2.48, 5.95), (2.62, 5.86), (2.75, 5.75), (2.86, 5.63), (2.95, 5.5), (3.02, 5.36), (3.07, 5.22), (3.1, 5.07), (3.11, 4.9)]]),

    'И': (5.9, [[(5.3, 6.0), (5.3, 0.0), (5.03, 0.0), (5.03, 5.62), (0.85, 0.0), (0.6, 0.0), (0.6, 6.0), (0.86, 6.0), (0.86, 0.39), (5.03, 6.0), (5.3, 6.0)]]),

    'Й': (5.9, [[(3.82, 7.46), (4.05, 7.46), (4.04, 7.34), (4.01, 7.22), (3.97, 7.11), (3.91, 7.01), (3.84, 6.91), (3.75, 6.81), (3.65, 6.73), (3.55, 6.66), (3.44, 6.61), (3.32, 6.57), (3.21, 6.54), (3.08, 6.54), (3.02, 6.54), (2.89, 6.54), (2.77, 6.57), (2.66, 6.6), (2.55, 6.66), (2.45, 6.72), (2.35, 6.81), (2.27, 6.9), (2.19, 7.0), (2.14, 7.11), (2.1, 7.22), (2.07, 7.34), (2.06, 7.46), (2.28, 7.46), (2.29, 7.37), (2.32, 7.28), (2.35, 7.19), (2.4, 7.11), (2.46, 7.03), (2.53, 6.96), (2.6, 6.89), (2.68, 6.84), (2.77, 6.8), (2.86, 6.77), (2.95, 6.75), (3.04, 6.74), (3.14, 6.75), (3.23, 6.77), (3.32, 6.8), (3.4, 6.84), (3.48, 6.89), (3.56, 6.96), (3.63, 7.03), (3.69, 7.11), (3.74, 7.19), (3.77, 7.28), (3.8, 7.37), (3.82, 7.46)], [(5.3, 6.0), (5.3, 0.0), (5.03, 0.0), (5.03, 5.62), (0.85, 0.0), (0.6, 0.0), (0.6, 6.0), (0.86, 6.0), (0.86, 0.39), (5.03, 6.0), (5.3, 6.0)]]),

    'К': (4.62, [[(0.6, 6.0), (0.86, 6.0), (0.86, 3.8), (3.39, 6.0), (3.71, 6.0), (0.97, 3.61), (4.42, 0.0), (4.06, 0.0), (0.86, 3.34), (0.86, 0.0), (0.6, 0.0), (0.6, 6.0)]]),

    'Л': (6.37, [[(3.18, 6.14), (6.17, 0.0), (5.88, 0.0), (3.16, 5.56), (0.46, 0.0), (0.2, 0.0), (3.18, 6.14)]]),

    'М': (7.35, [[(6.75, 6.0), (6.75, 0.0), (6.49, 0.0), (6.49, 5.69), (3.66, -0.11), (0.84, 5.69), (0.84, 0.0), (0.6, 0.0), (0.6, 6.0), (0.98, 6.0), (3.68, 0.46), (6.38, 6.0), (6.75, 6.0)]]),

    'Н': (5.84, [[(4.98, 6.0), (5.24, 6.0), (5.24, 0.0), (4.98, 0.0), (4.98, 2.29), (0.86, 2.29), (0.86, 0.0), (0.6, 0.0), (0.6, 6.0), (0.86, 6.0), (0.86, 2.52), (4.98, 2.52), (4.98, 6.0)]]),

    'О': (7.04, [[(3.58, -0.1), (3.46, -0.1), (3.05, -0.07), (2.67, 0.01), (2.3, 0.14), (1.95, 0.32), (1.62, 0.55), (1.31, 0.84), (1.03, 1.16), (0.8, 1.5), (0.63, 1.85), (0.5, 2.23), (0.43, 2.62), (0.4, 3.03), (0.43, 3.44), (0.5, 3.83), (0.63, 4.2), (0.81, 4.55), (1.04, 4.88), (1.32, 5.2), (1.64, 5.48), (1.97, 5.7), (2.33, 5.88), (2.71, 6.01), (3.11, 6.09), (3.53, 6.11), (3.95, 6.09), (4.34, 6.01), (4.72, 5.88), (5.08, 5.71), (5.41, 5.48), (5.73, 5.2), (6.01, 4.89), (6.23, 4.55), (6.41, 4.2), (6.54, 3.83), (6.61, 3.44), (6.64, 3.03), (6.61, 2.62), (6.54, 2.22), (6.41, 1.85), (6.24, 1.49), (6.01, 1.16), (5.74, 0.84), (5.42, 0.55), (5.09, 0.32), (4.74, 0.14), (4.37, 0.01), (3.98, -0.07), (3.58, -0.1)], [(6.38, 3.01), (6.35, 3.4), (6.28, 3.76), (6.17, 4.11), (6.0, 4.44), (5.8, 4.75), (5.54, 5.04), (5.25, 5.29), (4.94, 5.5), (4.62, 5.67), (4.27, 5.79), (3.91, 5.86), (3.52, 5.88), (3.14, 5.86), (2.78, 5.79), (2.43, 5.67), (2.1, 5.5), (1.79, 5.29), (1.5, 5.04), (1.25, 4.75), (1.04, 4.44), (0.87, 4.11), (0.76, 3.76), (0.69, 3.4), (0.66, 3.01), (0.69, 2.63), (0.76, 2.26), (0.87, 1.92), (1.04, 1.59), (1.25, 1.28), (1.5, 0.98), (1.79, 0.72), (2.1, 0.51), (2.43, 0.35), (2.77, 0.23), (3.14, 0.16), (3.52, 0.14), (3.9, 0.16), (4.27, 0.23), (4.61, 0.35), (4.94, 0.51), (5.25, 0.72), (5.54, 0.98), (5.79, 1.28), (6.0, 1.59), (6.17, 1.92), (6.28, 2.26), (6.35, 2.63), (6.38, 3.01)]]),

    'П': (4.98, [[(0.6, 6.0), (4.38, 6.0), (4.38, 0.0), (4.11, 0.0), (4.11, 5.77), (0.86, 5.77), (0.86, 0.0), (0.6, 0.0), (0.6, 6.0)]]),

    'Р': (3.26, [[(0.6, 6.0), (0.86, 6.0), (1.13, 5.98), (1.39, 5.94), (1.63, 5.86), (1.86, 5.75), (2.08, 5.6), (2.28, 5.43), (2.46, 5.23), (2.6, 5.02), (2.72, 4.8), (2.8, 4.57), (2.85, 4.33), (2.86, 4.08), (2.85, 3.83), (2.8, 3.59), (2.71, 3.36), (2.6, 3.14), (2.44, 2.94), (2.26, 2.74), (2.06, 2.57), (1.84, 2.43), (1.62, 2.32), (1.4, 2.25), (1.17, 2.2), (0.93, 2.18), (0.86, 2.18), (0.86, 0.0), (0.6, 0.0), (0.6, 6.0)], [(0.86, 2.41), (0.93, 2.41), (1.15, 2.42), (1.36, 2.46), (1.56, 2.53), (1.75, 2.63), (1.93, 2.75), (2.1, 2.9), (2.25, 3.07), (2.38, 3.26), (2.48, 3.45), (2.54, 3.65), (2.59, 3.86), (2.6, 4.08), (2.59, 4.3), (2.54, 4.51), (2.47, 4.72), (2.37, 4.91), (2.25, 5.09), (2.09, 5.26), (1.92, 5.42), (1.74, 5.54), (1.55, 5.64), (1.35, 5.71), (1.14, 5.75), (0.93, 5.77), (0.86, 5.77), (0.86, 2.41)]]),

    'С': (5.42, [[(3.56, -0.09), (3.47, -0.09), (3.2, -0.08), (2.94, -0.04), (2.68, 0.02), (2.42, 0.1), (2.18, 0.21), (1.94, 0.34), (1.71, 0.5), (1.49, 0.66), (1.3, 0.85), (1.12, 1.05), (0.96, 1.26), (0.81, 1.49), (0.69, 1.73), (0.58, 1.98), (0.5, 2.23), (0.45, 2.49), (0.41, 2.75), (0.4, 3.02), (0.43, 3.43), (0.5, 3.82), (0.63, 4.2), (0.81, 4.55), (1.04, 4.89), (1.32, 5.2), (1.64, 5.48), (1.97, 5.71), (2.33, 5.89), (2.71, 6.02), (3.1, 6.09), (3.52, 6.12), (3.8, 6.11), (4.08, 6.07), (4.35, 6.01), (4.62, 5.92), (4.89, 5.81), (5.14, 5.67), (5.14, 5.38), (4.89, 5.53), (4.63, 5.66), (4.36, 5.76), (4.09, 5.83), (3.81, 5.87), (3.52, 5.89), (3.14, 5.86), (2.77, 5.79), (2.43, 5.68), (2.1, 5.51), (1.79, 5.3), (1.5, 5.04), (1.25, 4.75), (1.04, 4.44), (0.87, 4.12), (0.76, 3.77), (0.69, 3.4), (0.66, 3.02), (0.69, 2.64), (0.76, 2.27), (0.87, 1.92), (1.04, 1.59), (1.25, 1.28), (1.5, 0.99), (1.79, 0.73), (2.1, 0.52), (2.43, 0.36), (2.77, 0.24), (3.14, 0.17), (3.52, 0.14), (3.81, 0.16), (4.09, 0.2), (4.36, 0.27), (4.63, 0.37), (4.89, 0.5), (5.14, 0.66), (5.14, 0.36), (4.9, 0.22), (4.64, 0.11), (4.38, 0.02), (4.12, -0.04), (3.84, -0.08), (3.56, -0.09)]]),

    'Т': (3.42, [[(3.22, 6.0), (3.22, 5.77), (1.85, 5.77), (1.85, 0.0), (1.58, 0.0), (1.58, 5.77), (0.2, 5.77), (0.2, 6.0), (3.22, 6.0)]]),

    'У': (5.05, [[(4.85, 6.0), (2.0, 0.0), (1.75, 0.0), (2.44, 1.45), (0.2, 6.0), (0.49, 6.0), (2.58, 1.73), (4.6, 6.0), (4.85, 6.0)]]),

    'Ф': (6.78, [[(3.26, -0.2), (3.26, 0.28), (3.2, 0.28), (2.83, 0.3), (2.47, 0.37), (2.14, 0.48), (1.82, 0.64), (1.51, 0.85), (1.23, 1.1), (0.97, 1.38), (0.77, 1.68), (0.61, 1.99), (0.49, 2.32), (0.42, 2.66), (0.4, 3.02), (0.42, 3.38), (0.49, 3.73), (0.61, 4.05), (0.77, 4.36), (0.97, 4.66), (1.23, 4.93), (1.51, 5.18), (1.81, 5.38), (2.13, 5.54), (2.47, 5.65), (2.82, 5.71), (3.19, 5.74), (3.26, 5.74), (3.26, 6.2), (3.52, 6.2), (3.52, 5.74), (3.58, 5.74), (3.95, 5.71), (4.3, 5.64), (4.64, 5.53), (4.96, 5.37), (5.26, 5.17), (5.55, 4.92), (5.8, 4.63), (6.01, 4.34), (6.17, 4.03), (6.28, 3.7), (6.35, 3.36), (6.38, 3.0), (6.35, 2.64), (6.28, 2.3), (6.17, 1.98), (6.01, 1.66), (5.8, 1.37), (5.54, 1.09), (5.26, 0.84), (4.96, 0.64), (4.64, 0.48), (4.3, 0.37), (3.95, 0.3), (3.58, 0.28), (3.52, 0.28), (3.52, -0.2), (3.26, -0.2)], [(3.2, 0.5), (3.26, 0.5), (3.26, 5.52), (3.19, 5.52), (2.86, 5.5), (2.54, 5.44), (2.23, 5.33), (1.94, 5.19), (1.67, 5.0), (1.41, 4.78), (1.18, 4.52), (1.0, 4.25), (0.85, 3.96), (0.75, 3.66), (0.68, 3.34), (0.66, 3.01), (0.68, 2.68), (0.75, 2.36), (0.85, 2.06), (1.0, 1.77), (1.18, 1.5), (1.41, 1.24), (1.67, 1.02), (1.94, 0.83), (2.23, 0.68), (2.54, 0.58), (2.86, 0.52), (3.2, 0.5)], [(3.58, 5.52), (3.52, 5.52), (3.52, 0.5), (3.58, 0.5), (3.91, 0.52), (4.23, 0.58), (4.54, 0.68), (4.83, 0.83), (5.1, 1.01), (5.36, 1.24), (5.59, 1.5), (5.78, 1.77), (5.93, 2.05), (6.04, 2.35), (6.1, 2.67), (6.12, 3.0), (6.1, 3.33), (6.04, 3.65), (5.93, 3.95), (5.78, 4.24), (5.59, 4.51), (5.36, 4.77), (5.09, 5.0), (4.82, 5.19), (4.53, 5.33), (4.23, 5.44), (3.91, 5.5), (3.58, 5.52)]]),

    'Х': (3.94, [[(3.39, 6.0), (2.1, 3.36), (3.74, 0.0), (3.45, 0.0), (1.95, 3.08), (0.45, 0.0), (0.2, 0.0), (1.82, 3.35), (0.5, 6.0), (0.81, 6.0), (1.98, 3.62), (3.14, 6.0), (3.39, 6.0)]]),

    'Ц': (5.18, [[(4.75, 0.0), (0.6, 0.0), (0.6, 6.0), (0.86, 6.0), (0.86, 0.23), (4.1, 0.23), (4.1, 6.0), (4.37, 6.0), (4.37, 0.23), (4.98, 0.23), (4.98, -0.78), (4.75, -0.78), (4.75, 0.0)]]),

    'Ч': (4.66, [[(0.48, 4.04), (0.48, 6.0), (0.74, 6.0), (0.74, 4.1), (0.76, 3.88), (0.79, 3.68), (0.85, 3.49), (0.94, 3.3), (1.05, 3.13), (1.19, 2.97), (1.34, 2.83), (1.51, 2.71), (1.68, 2.62), (1.87, 2.56), (2.06, 2.52), (2.27, 2.5), (2.47, 2.52), (2.67, 2.56), (2.86, 2.62), (3.03, 2.71), (3.19, 2.83), (3.35, 2.97), (3.48, 3.13), (3.59, 3.3), (3.68, 3.49), (3.74, 3.68), (3.78, 3.88), (3.79, 4.1), (3.79, 6.0), (4.06, 6.0), (4.06, 0.0), (3.79, 0.0), (3.79, 3.25), (3.72, 3.11), (3.64, 2.98), (3.54, 2.86), (3.44, 2.75), (3.32, 2.64), (3.19, 2.55), (3.06, 2.46), (2.92, 2.39), (2.77, 2.34), (2.62, 2.3), (2.47, 2.28), (2.31, 2.27), (2.23, 2.27), (2.0, 2.29), (1.78, 2.33), (1.57, 2.41), (1.37, 2.51), (1.18, 2.64), (1.0, 2.8), (0.84, 2.99), (0.71, 3.18), (0.61, 3.38), (0.54, 3.59), (0.49, 3.81), (0.48, 4.04)]]),

    'Ш': (5.71, [[(5.11, 0.0), (0.6, 0.0), (0.6, 6.0), (0.86, 6.0), (0.86, 0.23), (2.73, 0.23), (2.73, 6.0), (2.98, 6.0), (2.98, 0.23), (4.85, 0.23), (4.85, 6.0), (5.11, 6.0), (5.11, 0.0)]]),

    'Щ': (5.94, [[(5.5, 0.0), (0.6, 0.0), (0.6, 6.0), (0.86, 6.0), (0.86, 0.23), (2.73, 0.23), (2.73, 6.0), (2.98, 6.0), (2.98, 0.23), (4.85, 0.23), (4.85, 6.0), (5.12, 6.0), (5.12, 0.23), (5.74, 0.23), (5.74, -0.78), (5.5, -0.78), (5.5, 0.0)]]),

    'Ъ': (3.74, [[(0.2, 5.77), (0.2, 6.0), (1.46, 6.0), (1.46, 3.66), (1.54, 3.66), (1.75, 3.64), (1.96, 3.6), (2.17, 3.52), (2.38, 3.41), (2.57, 3.28), (2.77, 3.11), (2.94, 2.93), (3.09, 2.73), (3.2, 2.52), (3.28, 2.3), (3.33, 2.07), (3.34, 1.83), (3.33, 1.59), (3.28, 1.36), (3.2, 1.14), (3.09, 0.93), (2.95, 0.74), (2.78, 0.55), (2.59, 0.38), (2.38, 0.24), (2.17, 0.14), (1.94, 0.06), (1.71, 0.02), (1.46, 0.0), (1.2, 0.0), (1.2, 5.77), (0.2, 5.77)], [(1.53, 3.42), (1.46, 3.42), (1.46, 0.23), (1.53, 0.23), (1.72, 0.25), (1.91, 0.29), (2.1, 0.35), (2.27, 0.45), (2.44, 0.57), (2.6, 0.71), (2.75, 0.88), (2.87, 1.05), (2.96, 1.23), (3.03, 1.42), (3.07, 1.62), (3.08, 1.83), (3.07, 2.04), (3.03, 2.24), (2.96, 2.43), (2.87, 2.61), (2.75, 2.78), (2.61, 2.95), (2.45, 3.09), (2.28, 3.21), (2.1, 3.31), (1.92, 3.37), (1.73, 3.41), (1.53, 3.42)]]),

    'Ы': (4.34, [[(3.47, 0.0), (3.47, 6.0), (3.74, 6.0), (3.74, 0.0), (3.47, 0.0)], [(0.6, 6.0), (0.86, 6.0), (0.86, 3.66), (0.94, 3.66), (1.15, 3.64), (1.36, 3.6), (1.57, 3.52), (1.78, 3.41), (1.97, 3.28), (2.17, 3.11), (2.34, 2.93), (2.49, 2.73), (2.6, 2.52), (2.68, 2.3), (2.73, 2.07), (2.74, 1.83), (2.73, 1.59), (2.68, 1.36), (2.6, 1.14), (2.49, 0.93), (2.35, 0.74), (2.18, 0.55), (1.99, 0.38), (1.78, 0.24), (1.57, 0.14), (1.34, 0.06), (1.11, 0.02), (0.86, 0.0), (0.6, 0.0), (0.6, 6.0)], [(0.93, 3.42), (0.86, 3.42), (0.86, 0.23), (0.93, 0.23), (1.12, 0.25), (1.31, 0.29), (1.5, 0.35), (1.67, 0.45), (1.84, 0.57), (2.0, 0.71), (2.15, 0.88), (2.27, 1.05), (2.36, 1.23), (2.43, 1.42), (2.47, 1.62), (2.48, 1.83), (2.47, 2.04), (2.43, 2.24), (2.36, 2.43), (2.27, 2.61), (2.15, 2.78), (2.01, 2.95), (1.85, 3.09), (1.68, 3.21), (1.5, 3.31), (1.32, 3.37), (1.13, 3.41), (0.93, 3.42)]]),

    'Ь': (3.14, [[(0.6, 6.0), (0.86, 6.0), (0.86, 3.66), (0.94, 3.66), (1.15, 3.64), (1.36, 3.6), (1.57, 3.52), (1.78, 3.41), (1.97, 3.28), (2.17, 3.11), (2.34, 2.93), (2.49, 2.73), (2.6, 2.52), (2.68, 2.3), (2.73, 2.07), (2.74, 1.83), (2.73, 1.59), (2.68, 1.36), (2.6, 1.14), (2.49, 0.93), (2.35, 0.74), (2.18, 0.55), (1.99, 0.38), (1.78, 0.24), (1.57, 0.14), (1.34, 0.06), (1.11, 0.02), (0.86, 0.0), (0.6, 0.0), (0.6, 6.0)], [(0.93, 3.42), (0.86, 3.42), (0.86, 0.23), (0.93, 0.23), (1.12, 0.25), (1.31, 0.29), (1.5, 0.35), (1.67, 0.45), (1.84, 0.57), (2.0, 0.71), (2.15, 0.88), (2.27, 1.05), (2.36, 1.23), (2.43, 1.42), (2.47, 1.62), (2.48, 1.83), (2.47, 2.04), (2.43, 2.24), (2.36, 2.43), (2.27, 2.61), (2.15, 2.78), (2.01, 2.95), (1.85, 3.09), (1.68, 3.21), (1.5, 3.31), (1.32, 3.37), (1.13, 3.41), (0.93, 3.42)]]),

    'Э': (5.42, [[(1.9, 6.1), (2.32, 6.08), (2.72, 6.0), (3.09, 5.88), (3.45, 5.7), (3.79, 5.47), (4.1, 5.19), (4.39, 4.87), (4.62, 4.54), (4.79, 4.19), (4.92, 3.82), (5.0, 3.43), (5.02, 3.02), (5.0, 2.61), (4.92, 2.22), (4.8, 1.85), (4.62, 1.49), (4.39, 1.15), (4.12, 0.83), (3.8, 0.55), (3.47, 0.31), (3.12, 0.13), (2.76, 0.0), (2.37, -0.08), (1.97, -0.1), (1.85, -0.1), (1.57, -0.09), (1.3, -0.05), (1.04, 0.01), (0.78, 0.1), (0.53, 0.21), (0.28, 0.34), (0.28, 0.64), (0.54, 0.48), (0.8, 0.36), (1.07, 0.26), (1.35, 0.18), (1.64, 0.14), (1.94, 0.13), (2.24, 0.15), (2.54, 0.2), (2.82, 0.28), (3.1, 0.41), (3.37, 0.56), (3.64, 0.75), (3.88, 0.97), (4.1, 1.2), (4.29, 1.45), (4.44, 1.71), (4.57, 1.99), (4.67, 2.29), (1.73, 2.29), (1.73, 2.52), (4.72, 2.52), (4.73, 2.6), (4.74, 2.69), (4.75, 2.77), (4.76, 2.85), (4.76, 2.92), (4.76, 3.0), (4.74, 3.39), (4.67, 3.75), (4.55, 4.1), (4.39, 4.43), (4.18, 4.74), (3.92, 5.03), (3.63, 5.29), (3.32, 5.5), (3.0, 5.66), (2.65, 5.78), (2.29, 5.85), (1.9, 5.87), (1.62, 5.86), (1.34, 5.82), (1.06, 5.74), (0.79, 5.64), (0.53, 5.52), (0.28, 5.36), (0.28, 5.65), (0.54, 5.79), (0.8, 5.9), (1.07, 5.99), (1.34, 6.05), (1.62, 6.09), (1.9, 6.1)]]),

    'Ю': (8.94, [[(0.6, 0.0), (0.6, 6.0), (0.86, 6.0), (0.86, 2.52), (2.34, 2.52), (2.32, 2.6), (2.31, 2.69), (2.31, 2.77), (2.3, 2.85), (2.3, 2.92), (2.3, 3.0), (2.32, 3.41), (2.4, 3.81), (2.53, 4.18), (2.7, 4.54), (2.93, 4.87), (3.22, 5.19), (3.53, 5.47), (3.87, 5.7), (4.23, 5.88), (4.6, 6.0), (5.0, 6.08), (5.42, 6.1), (5.83, 6.08), (6.23, 6.0), (6.61, 5.88), (6.96, 5.7), (7.3, 5.47), (7.62, 5.19), (7.9, 4.88), (8.13, 4.55), (8.31, 4.19), (8.43, 3.82), (8.51, 3.43), (8.54, 3.02), (8.51, 2.61), (8.43, 2.22), (8.31, 1.85), (8.13, 1.49), (7.9, 1.15), (7.62, 0.83), (7.31, 0.55), (6.98, 0.31), (6.63, 0.13), (6.26, 0.0), (5.88, -0.08), (5.47, -0.1), (5.35, -0.1), (5.01, -0.08), (4.69, -0.03), (4.37, 0.07), (4.07, 0.21), (3.77, 0.38), (3.49, 0.59), (3.23, 0.83), (3.0, 1.09), (2.8, 1.36), (2.63, 1.66), (2.49, 1.96), (2.38, 2.29), (0.86, 2.29), (0.86, 0.0), (0.6, 0.0)], [(8.27, 3.0), (8.25, 3.39), (8.18, 3.75), (8.06, 4.1), (7.9, 4.43), (7.69, 4.74), (7.43, 5.03), (7.14, 5.29), (6.83, 5.5), (6.5, 5.66), (6.16, 5.78), (5.79, 5.85), (5.41, 5.87), (5.03, 5.85), (4.66, 5.78), (4.32, 5.66), (3.99, 5.5), (3.68, 5.29), (3.4, 5.03), (3.14, 4.74), (2.93, 4.43), (2.77, 4.1), (2.65, 3.75), (2.58, 3.39), (2.56, 3.0), (2.58, 2.62), (2.65, 2.25), (2.77, 1.91), (2.93, 1.58), (3.14, 1.27), (3.4, 0.98), (3.69, 0.72), (4.0, 0.5), (4.32, 0.34), (4.67, 0.22), (5.03, 0.15), (5.41, 0.13), (5.79, 0.15), (6.16, 0.22), (6.5, 0.34), (6.83, 0.5), (7.14, 0.72), (7.43, 0.98), (7.69, 1.27), (7.9, 1.58), (8.06, 1.91), (8.18, 2.25), (8.25, 2.62), (8.27, 3.0)]]),

    'Я': (3.25, [[(2.3, 6.0), (2.65, 6.0), (2.65, 0.0), (2.39, 0.0), (2.39, 1.9), (0.58, 0.0), (0.28, 0.0), (2.34, 2.18), (2.24, 2.18), (2.01, 2.19), (1.79, 2.24), (1.57, 2.32), (1.36, 2.43), (1.15, 2.57), (0.95, 2.74), (0.77, 2.94), (0.62, 3.15), (0.5, 3.36), (0.42, 3.59), (0.37, 3.83), (0.35, 4.08), (0.37, 4.34), (0.42, 4.58), (0.5, 4.81), (0.61, 5.02), (0.76, 5.23), (0.94, 5.43), (1.14, 5.6), (1.35, 5.75), (1.57, 5.86), (1.81, 5.94), (2.05, 5.98), (2.3, 6.0)], [(2.25, 2.41), (2.39, 2.41), (2.39, 5.77), (2.29, 5.77), (2.07, 5.75), (1.87, 5.71), (1.67, 5.64), (1.48, 5.54), (1.29, 5.42), (1.12, 5.26), (0.96, 5.09), (0.84, 4.91), (0.74, 4.72), (0.66, 4.51), (0.62, 4.3), (0.61, 4.08), (0.62, 3.86), (0.66, 3.65), (0.73, 3.45), (0.83, 3.26), (0.95, 3.07), (1.1, 2.9), (1.27, 2.75), (1.45, 2.63), (1.64, 2.53), (1.83, 2.46), (2.04, 2.42), (2.25, 2.41)]]),

}



# GOST 2.304-81 Type A single-line source from Metrolog/Font.GOST2.304-81.
# Copyright (c) 2015-2016 Sergey S. Betke. Licensed under Apache License 2.0.
# https://github.com/Metrolog/Font.GOST2.304-81
# GOST 2.304-81 Type A single-line source (SIL? Apache-2.0), Sergey S. Betke
GOST_LINE_FONT = {
    ' ': (3.0, []),
    '.': (2.0, [[(0.8, 0.0), (0.8, 0.25)]]),
    ':': (2.0, [[(0.8, 0.6), (0.8, 0.85)], [(0.8, 2.0), (0.8, 2.25)]]),
    '!': (1.29, [[(0.64, 5.79), (0.64, 1.5)]]),
    '"': (2.14, [[(1.5, 5.79), (1.29, 4.93)], [(0.64, 5.79), (0.43, 4.93)]]),
    '#': (3.86, [[(1.29, 5.79), (1.29, 0.21)], [(0.64, 1.71), (3.21, 1.71)], [(0.64, 4.29), (3.21, 4.29)], [(2.57, 5.79), (2.57, 0.21)]]),
    '%': (7.29, [[(5.36, 5.79), (1.93, 0.21)], [(1.71, 3.64), (1.43, 3.68), (1.18, 3.79), (0.96, 3.96), (0.79, 4.17), (0.68, 4.43), (0.64, 4.71), (0.68, 4.99), (0.79, 5.25), (0.96, 5.47), (1.18, 5.64), (1.43, 5.75), (1.71, 5.79), (2.0, 5.75), (2.25, 5.64), (2.47, 5.47), (2.64, 5.25), (2.75, 4.99), (2.79, 4.71), (2.75, 4.43), (2.64, 4.17), (2.47, 3.96), (2.25, 3.79), (2.0, 3.68), (1.71, 3.64)], [(5.57, 0.21), (5.29, 0.25), (5.03, 0.36), (4.82, 0.53), (4.65, 0.74), (4.54, 1.0), (4.5, 1.28), (4.54, 1.56), (4.65, 1.82), (4.82, 2.04), (5.03, 2.21), (5.29, 2.32), (5.57, 2.36), (5.85, 2.32), (6.11, 2.21), (6.33, 2.04), (6.5, 1.82), (6.6, 1.56), (6.64, 1.28), (6.6, 1.0), (6.5, 0.74), (6.33, 0.53), (6.11, 0.36), (5.85, 0.25), (5.57, 0.21)]]),
    '&': (4.71, [[(4.07, 1.93), (3.7, 1.52), (3.39, 1.19), (3.15, 0.93), (2.98, 0.74), (2.87, 0.63), (2.84, 0.59), (2.71, 0.48), (2.57, 0.38), (2.42, 0.31), (2.27, 0.26), (2.1, 0.22), (1.93, 0.21), (1.59, 0.26), (1.28, 0.39), (1.02, 0.59), (0.82, 0.85), (0.69, 1.16), (0.64, 1.5), (0.65, 1.63), (0.66, 1.75), (0.69, 1.87), (0.72, 1.97), (0.77, 2.08), (0.83, 2.17), (2.42, 4.57), (2.46, 4.64), (2.5, 4.71), (2.53, 4.79), (2.55, 4.87), (2.57, 4.95), (2.57, 5.03), (2.54, 5.23), (2.47, 5.41), (2.35, 5.57), (2.2, 5.68), (2.02, 5.76), (1.82, 5.79), (1.62, 5.76), (1.44, 5.68), (1.29, 5.56), (1.17, 5.41), (1.1, 5.23), (1.07, 5.03), (1.08, 4.95), (1.09, 4.86), (1.12, 4.79), (1.15, 4.71), (1.19, 4.64), (1.23, 4.57), (4.07, 0.21)]]),
    "'": (1.29, [[(0.64, 5.79), (0.43, 4.93)]]),
    '(': (1.71, [[(1.07, -0.21), (0.94, 0.36), (0.83, 0.92), (0.75, 1.47), (0.69, 1.99), (0.65, 2.51), (0.64, 3.0), (0.65, 3.49), (0.69, 4.01), (0.75, 4.53), (0.83, 5.08), (0.94, 5.64), (1.07, 6.21)]]),
    ')': (1.71, [[(0.64, 6.21), (0.77, 5.64), (0.88, 5.08), (0.96, 4.53), (1.02, 4.01), (1.06, 3.49), (1.07, 3.0), (1.06, 2.51), (1.02, 1.99), (0.96, 1.47), (0.88, 0.92), (0.77, 0.36), (0.64, -0.21)]]),
    '*': (3.86, [[(1.07, 4.93), (2.79, 4.93)], [(1.5, 4.07), (2.36, 5.79)], [(1.5, 5.79), (2.36, 4.07)]]),
    '+': (3.0, [[(1.5, 3.21), (1.5, 1.07)], [(0.43, 2.14), (2.57, 2.14)]]),
    ',': (1.29, [[(0.64, 0.21), (0.43, -0.64)]]),
    '-': (3.0, [[(0.43, 2.14), (2.57, 2.14)]]),
    '/': (4.71, [[(4.07, 5.79), (0.64, 0.21)]]),
    '0': (3.86, [[(1.93, 0.21), (2.27, 0.26), (2.57, 0.39), (2.83, 0.59), (3.04, 0.85), (3.17, 1.16), (3.21, 1.5), (3.21, 4.5), (3.17, 4.84), (3.04, 5.15), (2.83, 5.41), (2.57, 5.61), (2.27, 5.74), (1.93, 5.79), (1.59, 5.74), (1.28, 5.61), (1.02, 5.41), (0.82, 5.15), (0.69, 4.84), (0.64, 4.5), (0.64, 1.5), (0.69, 1.16), (0.82, 0.85), (1.02, 0.59), (1.28, 0.39), (1.59, 0.26), (1.93, 0.21)]]),
    '1': (2.57, [[(0.64, 4.5), (1.92, 5.79), (1.93, 5.79), (1.93, 0.21), (1.92, 0.21)]]),
    '2': (3.86, [[(0.64, 0.21), (3.21, 0.21)], [(0.71, 4.93), (0.82, 5.15), (0.97, 5.36), (1.17, 5.53), (1.4, 5.67), (1.65, 5.75), (1.93, 5.79), (2.27, 5.74), (2.57, 5.61), (2.83, 5.41), (3.04, 5.15), (3.17, 4.84), (3.21, 4.5), (3.21, 4.38), (3.2, 4.27), (3.18, 4.16), (3.14, 4.06), (3.1, 3.95), (3.04, 3.86), (0.64, 0.22)]]),
    '3': (3.43, [[(0.64, 5.79), (1.29, 5.79), (1.63, 5.74), (1.93, 5.61), (2.19, 5.41), (2.39, 5.15), (2.53, 4.84), (2.57, 4.5), (2.54, 4.16), (2.45, 3.86), (2.3, 3.6), (2.1, 3.39), (1.83, 3.26), (1.5, 3.22)], [(1.5, 3.21), (1.86, 3.15), (2.17, 2.98), (2.43, 2.72), (2.62, 2.41), (2.74, 2.06), (2.79, 1.71), (2.73, 1.31), (2.58, 0.95), (2.35, 0.65), (2.04, 0.41), (1.69, 0.27), (1.29, 0.21), (0.64, 0.21)]]),
    '4': (3.86, [[(2.36, 2.79), (2.36, 0.21), (2.35, 0.21)], [(3.21, 1.5), (0.64, 1.5), (1.71, 5.79), (1.72, 5.79)]]),
    '5': (3.43, [[(1.5, 3.21), (1.86, 3.16), (2.17, 3.0), (2.42, 2.76), (2.62, 2.45), (2.74, 2.09), (2.79, 1.71), (2.74, 1.3), (2.61, 0.94), (2.4, 0.64), (2.11, 0.41), (1.75, 0.27), (1.34, 0.21), (0.64, 0.21)], [(2.79, 5.79), (0.64, 5.79), (0.64, 3.21), (1.5, 3.21)]]),
    '6': (3.86, [[(0.64, 3.21), (1.93, 3.21), (2.28, 3.16), (2.59, 3.0), (2.85, 2.75), (3.05, 2.45), (3.17, 2.09), (3.21, 1.71), (3.17, 1.34), (3.05, 0.99), (2.85, 0.68), (2.6, 0.43), (2.28, 0.27), (1.93, 0.21), (1.57, 0.27), (1.26, 0.43), (1.01, 0.68), (0.81, 0.98), (0.69, 1.34), (0.64, 1.71), (0.64, 3.43), (0.65, 3.53), (0.68, 3.66), (0.73, 3.81), (0.8, 3.97), (0.89, 4.15), (0.99, 4.36), (1.16, 4.63), (1.36, 4.9), (1.59, 5.16), (1.84, 5.4), (2.09, 5.62), (2.36, 5.79)]]),
    '7': (3.86, [[(0.64, 5.14), (0.64, 5.79), (3.21, 5.79), (1.93, 0.21)]]),
    '8': (4.29, [[(2.14, 0.21), (1.74, 0.27), (1.38, 0.41), (1.07, 0.65), (0.84, 0.95), (0.7, 1.31), (0.64, 1.71), (0.69, 2.12), (0.84, 2.48), (1.07, 2.79), (1.37, 3.02), (1.74, 3.16), (2.14, 3.21), (2.55, 3.16), (2.91, 3.01), (3.22, 2.78), (3.45, 2.48), (3.59, 2.12), (3.64, 1.71), (3.59, 1.31), (3.44, 0.95), (3.21, 0.64), (2.91, 0.41), (2.55, 0.27), (2.14, 0.21)], [(2.14, 3.21), (1.8, 3.26), (1.5, 3.39), (1.24, 3.59), (1.03, 3.85), (0.9, 4.16), (0.86, 4.5), (0.9, 4.84), (1.03, 5.15), (1.24, 5.41), (1.5, 5.61), (1.8, 5.74), (2.14, 5.79), (2.48, 5.74), (2.79, 5.61), (3.05, 5.41), (3.25, 5.15), (3.38, 4.84), (3.43, 4.5), (3.38, 4.16), (3.25, 3.85), (3.05, 3.59), (2.79, 3.39), (2.48, 3.26), (2.14, 3.21)]]),
    '9': (3.86, [[(3.21, 2.79), (1.93, 2.79), (1.57, 2.84), (1.26, 3.0), (1.01, 3.25), (0.81, 3.55), (0.69, 3.91), (0.64, 4.29), (0.69, 4.66), (0.81, 5.01), (1.0, 5.32), (1.26, 5.57), (1.57, 5.73), (1.93, 5.79), (2.28, 5.73), (2.59, 5.57), (2.85, 5.32), (3.05, 5.02), (3.17, 4.66), (3.21, 4.29), (3.21, 2.57), (3.2, 2.47), (3.18, 2.34), (3.13, 2.19), (3.06, 2.03), (2.97, 1.85), (2.86, 1.64), (2.7, 1.37), (2.5, 1.1), (2.27, 0.84), (2.02, 0.6), (1.76, 0.38), (1.5, 0.21)]]),
    '?': (3.43, [[(0.64, 5.35), (0.74, 5.48), (0.87, 5.59), (1.04, 5.68), (1.23, 5.74), (1.46, 5.77), (1.71, 5.79), (2.0, 5.75), (2.25, 5.64), (2.47, 5.47), (2.64, 5.25), (2.75, 5.0), (2.79, 4.71), (2.75, 4.44), (2.65, 4.2), (2.5, 3.99), (2.33, 3.81), (2.16, 3.64), (1.99, 3.49), (1.9, 3.39), (1.84, 3.29), (1.78, 3.18), (1.74, 3.06), (1.72, 2.92), (1.71, 2.79), (1.71, 1.5)]]),
    '@': (6.86, [[(4.93, 0.21), (5.28, 0.26), (5.58, 0.39), (5.84, 0.59), (6.04, 0.85), (6.17, 1.16), (6.21, 1.5), (6.21, 3.0), (6.18, 3.4), (6.1, 3.78), (5.97, 4.13), (5.81, 4.45), (5.61, 4.73), (5.4, 4.97), (5.16, 5.18), (4.88, 5.38), (4.56, 5.54), (4.21, 5.67), (3.83, 5.76), (3.43, 5.79), (3.02, 5.76), (2.64, 5.67), (2.29, 5.54), (1.98, 5.38), (1.7, 5.18), (1.46, 4.97), (1.25, 4.73), (1.05, 4.45), (0.89, 4.13), (0.76, 3.78), (0.67, 3.4), (0.64, 3.0), (0.64, 1.29), (0.67, 0.88), (0.76, 0.5), (0.89, 0.16), (1.05, -0.16), (1.25, -0.44), (1.46, -0.68), (1.7, -0.9), (1.98, -1.09), (2.29, -1.26), (2.64, -1.39), (3.02, -1.47), (3.43, -1.5)], [(4.93, 0.21), (4.81, 0.23), (4.71, 0.27), (4.63, 0.34), (4.56, 0.43), (4.52, 0.53), (4.5, 0.64), (4.5, 1.29)], [(3.43, 0.21), (3.42, 0.21), (3.14, 0.25), (2.89, 0.36), (2.67, 0.53), (2.5, 0.75), (2.4, 1.0), (2.36, 1.29), (2.36, 3.21), (2.39, 3.44), (2.47, 3.65), (2.61, 3.82), (2.78, 3.95), (2.99, 4.04), (3.21, 4.07), (4.5, 4.07), (4.5, 1.29), (4.46, 1.01), (4.35, 0.75), (4.19, 0.54), (3.97, 0.36), (3.72, 0.25), (3.43, 0.21)]]),
    'A': (4.29, [[(3.64, 0.21), (2.15, 5.79)], [(2.14, 5.79), (0.64, 0.21)], [(1.11, 1.93), (3.18, 1.93)]]),
    'B': (3.86, [[(0.64, 3.21), (1.71, 3.21), (2.05, 3.26), (2.36, 3.39), (2.62, 3.59), (2.82, 3.85), (2.95, 4.16), (3.0, 4.5), (2.95, 4.84), (2.82, 5.15), (2.62, 5.41), (2.36, 5.61), (2.06, 5.74), (1.71, 5.79), (0.64, 5.79), (0.64, 0.21), (1.71, 0.21), (2.12, 0.27), (2.48, 0.41), (2.78, 0.65), (3.01, 0.95), (3.16, 1.31), (3.21, 1.71), (3.16, 2.12), (3.02, 2.48), (2.79, 2.78), (2.48, 3.01), (2.12, 3.16), (1.71, 3.21)]]),
    'C': (3.43, [[(2.79, 5.79), (1.93, 5.79), (1.59, 5.74), (1.28, 5.61), (1.02, 5.41), (0.82, 5.15), (0.69, 4.84), (0.64, 4.5), (0.64, 1.5), (0.69, 1.16), (0.82, 0.86), (1.02, 0.6), (1.28, 0.39), (1.59, 0.26), (1.93, 0.21), (2.79, 0.21)]]),
    'D': (3.86, [[(3.21, 1.5), (3.17, 1.16), (3.04, 0.86), (2.83, 0.6), (2.57, 0.39), (2.27, 0.26), (1.93, 0.21), (0.64, 0.21), (0.64, 5.79), (1.93, 5.79), (2.27, 5.74), (2.57, 5.61), (2.83, 5.41), (3.04, 5.15), (3.17, 4.84), (3.21, 4.5), (3.21, 1.5)]]),
    'E': (3.43, [[(1.93, 3.21), (0.64, 3.21)], [(2.79, 5.79), (0.64, 5.79), (0.64, 0.21), (2.79, 0.21)]]),
    'F': (3.43, [[(2.79, 3.21), (0.64, 3.21)], [(2.79, 5.79), (0.64, 5.79), (0.64, 0.21)]]),
    'G': (3.86, [[(3.21, 5.79), (1.93, 5.79), (1.59, 5.74), (1.28, 5.61), (1.02, 5.41), (0.82, 5.15), (0.69, 4.84), (0.64, 4.5), (0.64, 1.5), (0.69, 1.16), (0.82, 0.85), (1.02, 0.59), (1.28, 0.39), (1.59, 0.26), (1.93, 0.21), (3.21, 0.21), (3.21, 3.21), (2.36, 3.21)]]),
    'H': (3.86, [[(0.64, 3.21), (3.21, 3.21)], [(3.21, 5.79), (3.21, 0.21)], [(0.64, 5.79), (0.64, 0.21)]]),
    'I': (1.29, [[(0.64, 5.79), (0.64, 0.21)]]),
    'J': (3.0, [[(0.64, 0.21), (1.07, 0.21), (1.42, 0.26), (1.72, 0.38), (1.98, 0.57), (2.18, 0.82), (2.31, 1.14), (2.36, 1.5), (2.36, 5.79)]]),
    'K': (3.86, [[(3.21, 0.21), (1.47, 3.46)], [(3.21, 5.79), (0.64, 2.36)], [(0.64, 5.79), (0.64, 0.21)]]),
    'L': (3.0, [[(2.36, 0.21), (0.64, 0.21), (0.64, 5.79)]]),
    'M': (4.71, [[(4.06, 5.79), (2.37, 2.79)], [(4.07, 0.21), (4.07, 5.79)], [(0.64, 0.21), (0.64, 5.79)], [(0.65, 5.79), (2.35, 2.79)]]),
    'N': (3.86, [[(3.21, 5.79), (3.21, 0.21)], [(0.64, 0.21), (0.64, 5.79)], [(0.65, 5.79), (3.21, 0.21)]]),
    'O': (3.86, [[(1.93, 0.21), (2.27, 0.26), (2.57, 0.39), (2.83, 0.59), (3.04, 0.85), (3.17, 1.16), (3.21, 1.5), (3.21, 4.5), (3.17, 4.84), (3.04, 5.15), (2.83, 5.41), (2.57, 5.61), (2.27, 5.74), (1.93, 5.79), (1.59, 5.74), (1.28, 5.61), (1.02, 5.41), (0.82, 5.15), (0.69, 4.84), (0.64, 4.5), (0.64, 1.5), (0.69, 1.16), (0.82, 0.85), (1.02, 0.59), (1.28, 0.39), (1.59, 0.26), (1.93, 0.21)]]),
    'P': (3.86, [[(0.64, 2.79), (1.71, 2.79), (2.12, 2.84), (2.49, 2.99), (2.79, 3.22), (3.02, 3.52), (3.16, 3.88), (3.21, 4.29), (3.16, 4.69), (3.01, 5.05), (2.78, 5.36), (2.48, 5.59), (2.12, 5.73), (1.71, 5.79), (0.64, 5.79), (0.64, 0.21)]]),
    'Q': (3.86, [[(1.93, 1.5), (3.64, 0.21)], [(1.93, 0.21), (2.27, 0.26), (2.57, 0.39), (2.83, 0.59), (3.04, 0.85), (3.17, 1.16), (3.21, 1.5), (3.21, 4.5), (3.17, 4.84), (3.04, 5.15), (2.83, 5.41), (2.57, 5.61), (2.27, 5.74), (1.93, 5.79), (1.59, 5.74), (1.28, 5.61), (1.02, 5.41), (0.82, 5.15), (0.69, 4.84), (0.64, 4.5), (0.64, 1.5), (0.69, 1.16), (0.82, 0.85), (1.02, 0.59), (1.28, 0.39), (1.59, 0.26), (1.93, 0.21)]]),
    'R': (3.86, [[(3.21, 0.21), (1.71, 2.79)], [(0.64, 2.79), (1.71, 2.79), (2.12, 2.84), (2.49, 2.99), (2.79, 3.22), (3.02, 3.52), (3.16, 3.88), (3.21, 4.29), (3.16, 4.69), (3.01, 5.05), (2.78, 5.36), (2.48, 5.59), (2.12, 5.73), (1.71, 5.79), (0.64, 5.79), (0.64, 0.21)]]),
    'S': (3.86, [[(0.64, 0.64), (0.83, 0.51), (1.03, 0.4), (1.24, 0.32), (1.46, 0.26), (1.69, 0.23), (1.93, 0.21), (2.27, 0.24), (2.58, 0.33), (2.84, 0.47), (3.04, 0.66), (3.17, 0.91), (3.21, 1.2), (3.2, 1.38), (3.17, 1.55), (3.12, 1.71), (3.04, 1.86), (2.95, 2.01), (2.83, 2.14), (0.97, 4.07), (0.87, 4.18), (0.79, 4.3), (0.72, 4.42), (0.68, 4.55), (0.65, 4.68), (0.64, 4.81), (0.69, 5.1), (0.82, 5.34), (1.03, 5.53), (1.29, 5.67), (1.59, 5.76), (1.93, 5.79), (2.17, 5.77), (2.4, 5.74), (2.62, 5.68), (2.83, 5.6), (3.03, 5.49), (3.21, 5.36)]]),
    'T': (3.86, [[(1.93, 0.21), (1.93, 5.79)], [(0.64, 5.79), (3.21, 5.79)]]),
    'U': (3.86, [[(0.64, 5.79), (0.64, 1.5), (0.69, 1.16), (0.82, 0.85), (1.02, 0.59), (1.28, 0.39), (1.59, 0.26), (1.93, 0.21), (2.27, 0.26), (2.57, 0.39), (2.83, 0.59), (3.04, 0.85), (3.17, 1.16), (3.21, 1.5), (3.21, 5.79)]]),
    'V': (4.29, [[(3.64, 5.79), (2.15, 0.21)], [(0.64, 5.79), (2.14, 0.21)]]),
    'W': (6.0, [[(3.0, 4.07), (4.28, 0.21)], [(5.36, 5.79), (4.29, 0.21)], [(0.64, 5.79), (1.71, 0.21)], [(1.72, 0.21), (3.0, 4.07)]]),
    'X': (4.29, [[(0.64, 0.21), (3.64, 5.79)], [(0.64, 5.79), (3.64, 0.21)]]),
    'Y': (4.29, [[(2.14, 0.21), (2.14, 3.0)], [(0.64, 5.79), (2.14, 3.0), (3.64, 5.79)]]),
    'Z': (3.86, [[(3.21, 0.21), (0.64, 0.21)], [(0.64, 5.79), (3.21, 5.79)], [(3.21, 5.78), (0.64, 0.22)]]),
    '[': (1.71, [[(1.07, 6.21), (0.64, 6.21), (0.64, -0.21), (1.07, -0.21)]]),
    ']': (1.71, [[(0.64, -0.21), (1.07, -0.21), (1.07, 6.21), (0.64, 6.21)]]),
    '_': (2.57, [[(0.0, -0.64), (2.57, -0.64)]]),
    'Ё': (3.43, [[(1.07, 6.64), (1.07, 6.65)], [(2.36, 6.64), (2.36, 6.65)], [(1.93, 3.21), (0.64, 3.21)], [(2.79, 5.79), (0.64, 5.79), (0.64, 0.21), (2.79, 0.21)]]),
    'А': (4.29, [[(3.64, 0.21), (2.15, 5.79)], [(2.14, 5.79), (0.64, 0.21)], [(1.11, 1.93), (3.18, 1.93)]]),
    'Б': (3.86, [[(0.64, 3.21), (1.71, 3.21), (2.12, 3.16), (2.49, 3.01), (2.79, 2.78), (3.02, 2.48), (3.16, 2.12), (3.21, 1.71), (3.16, 1.31), (3.01, 0.95), (2.78, 0.64), (2.48, 0.41), (2.12, 0.27), (1.71, 0.21), (0.64, 0.21), (0.64, 5.79), (2.79, 5.79)]]),
    'В': (3.86, [[(0.64, 3.21), (1.71, 3.21), (2.05, 3.26), (2.36, 3.39), (2.62, 3.59), (2.82, 3.85), (2.95, 4.16), (3.0, 4.5), (2.95, 4.84), (2.82, 5.15), (2.62, 5.41), (2.36, 5.61), (2.06, 5.74), (1.71, 5.79), (0.64, 5.79), (0.64, 0.21), (1.71, 0.21), (2.12, 0.27), (2.48, 0.41), (2.78, 0.65), (3.01, 0.95), (3.16, 1.31), (3.21, 1.71), (3.16, 2.12), (3.02, 2.48), (2.79, 2.78), (2.48, 3.01), (2.12, 3.16), (1.71, 3.21)]]),
    'Г': (3.43, [[(2.79, 5.79), (0.64, 5.79), (0.64, 0.21)]]),
    'Д': (4.29, [[(3.21, 0.21), (3.21, 5.79), (1.93, 5.79), (1.07, 0.21)], [(3.64, -0.21), (3.64, 0.21), (0.64, 0.21), (0.64, -0.21)]]),
    'Е': (3.43, [[(1.93, 3.21), (0.64, 3.21)], [(2.79, 5.79), (0.64, 5.79), (0.64, 0.21), (2.79, 0.21)]]),
    'Ж': (4.71, [[(4.07, 5.79), (2.57, 3.21), (4.07, 0.21)], [(0.64, 5.79), (2.14, 3.21), (0.64, 0.21)], [(2.36, 0.21), (2.36, 5.79)]]),
    'З': (3.86, [[(1.5, 3.21), (1.93, 3.21), (2.26, 3.26), (2.54, 3.39), (2.78, 3.6), (2.95, 3.86), (3.07, 4.17), (3.11, 4.5), (3.06, 4.84), (2.93, 5.15), (2.73, 5.41), (2.47, 5.61), (2.17, 5.74), (1.83, 5.79), (1.62, 5.78), (1.43, 5.75), (1.26, 5.71), (1.11, 5.64), (0.98, 5.56), (0.86, 5.46)], [(1.93, 3.21), (2.32, 3.16), (2.64, 3.01), (2.89, 2.78), (3.07, 2.48), (3.18, 2.12), (3.21, 1.71), (3.17, 1.31), (3.04, 0.94), (2.84, 0.64), (2.57, 0.41), (2.22, 0.27), (1.82, 0.21), (1.57, 0.23), (1.35, 0.26), (1.14, 0.32), (0.95, 0.4), (0.79, 0.51), (0.64, 0.64)]]),
    'И': (3.86, [[(3.21, 0.21), (3.21, 5.79)], [(0.64, 5.79), (0.64, 0.21)], [(0.65, 0.21), (3.21, 5.79)]]),
    'Й': (3.86, [[(1.5, 6.64), (2.36, 6.64)], [(3.21, 0.21), (3.21, 5.79)], [(0.64, 5.79), (0.64, 0.21)], [(0.65, 0.21), (3.21, 5.79)]]),
    'К': (3.86, [[(3.21, 0.21), (1.47, 3.46)], [(3.21, 5.79), (0.64, 2.36)], [(0.64, 5.79), (0.64, 0.21)]]),
    'Л': (3.86, [[(0.64, 0.21), (1.93, 5.79), (3.21, 5.79), (3.21, 0.21)]]),
    'М': (4.71, [[(4.06, 5.79), (2.37, 2.79)], [(4.07, 0.21), (4.07, 5.79)], [(0.64, 0.21), (0.64, 5.79)], [(0.65, 5.79), (2.35, 2.79)]]),
    'Н': (3.86, [[(0.64, 3.21), (3.21, 3.21)], [(3.21, 5.79), (3.21, 0.21)], [(0.64, 5.79), (0.64, 0.21)]]),
    'О': (3.86, [[(1.93, 0.21), (2.27, 0.26), (2.57, 0.39), (2.83, 0.59), (3.04, 0.85), (3.17, 1.16), (3.21, 1.5), (3.21, 4.5), (3.17, 4.84), (3.04, 5.15), (2.83, 5.41), (2.57, 5.61), (2.27, 5.74), (1.93, 5.79), (1.59, 5.74), (1.28, 5.61), (1.02, 5.41), (0.82, 5.15), (0.69, 4.84), (0.64, 4.5), (0.64, 1.5), (0.69, 1.16), (0.82, 0.85), (1.02, 0.59), (1.28, 0.39), (1.59, 0.26), (1.93, 0.21)]]),
    'П': (3.86, [[(0.64, 0.21), (0.64, 5.79), (3.21, 5.79), (3.21, 0.21)]]),
    'Р': (3.86, [[(0.64, 2.79), (1.71, 2.79), (2.12, 2.84), (2.49, 2.99), (2.79, 3.22), (3.02, 3.52), (3.16, 3.88), (3.21, 4.29), (3.16, 4.69), (3.01, 5.05), (2.78, 5.36), (2.48, 5.59), (2.12, 5.73), (1.71, 5.79), (0.64, 5.79), (0.64, 0.21)]]),
    'С': (3.43, [[(2.79, 5.79), (1.93, 5.79), (1.59, 5.74), (1.28, 5.61), (1.02, 5.41), (0.82, 5.15), (0.69, 4.84), (0.64, 4.5), (0.64, 1.5), (0.69, 1.16), (0.82, 0.86), (1.02, 0.6), (1.28, 0.39), (1.59, 0.26), (1.93, 0.21), (2.79, 0.21)]]),
    'Т': (3.86, [[(1.93, 0.21), (1.93, 5.79)], [(0.64, 5.79), (3.21, 5.79)]]),
    'У': (3.86, [[(1.07, 0.21), (2.14, 0.21), (2.42, 0.25), (2.68, 0.36), (2.9, 0.53), (3.07, 0.75), (3.18, 1.0), (3.21, 1.29), (3.21, 5.79)], [(3.21, 2.79), (2.14, 2.79), (1.78, 2.85), (1.43, 3.01), (1.12, 3.26), (0.87, 3.57), (0.7, 3.92), (0.64, 4.29), (0.64, 5.79)]]),
    'Ф': (5.57, [[(2.79, 0.21), (2.79, 5.79)], [(4.93, 3.21), (4.87, 2.76), (4.69, 2.35), (4.42, 2.01), (4.08, 1.74), (3.67, 1.56), (3.21, 1.5), (2.36, 1.5), (1.9, 1.56), (1.5, 1.74), (1.15, 2.01), (0.88, 2.35), (0.7, 2.76), (0.64, 3.21), (0.7, 3.67), (0.88, 4.08), (1.15, 4.42), (1.5, 4.69), (1.9, 4.87), (2.36, 4.93), (3.21, 4.93), (3.67, 4.87), (4.08, 4.69), (4.42, 4.42), (4.69, 4.08), (4.87, 3.67), (4.93, 3.21)]]),
    'Х': (4.29, [[(0.64, 0.21), (3.64, 5.79)], [(0.64, 5.79), (3.64, 0.21)]]),
    'Ц': (4.29, [[(3.21, 5.79), (3.21, 0.21)], [(0.64, 5.79), (0.64, 0.21), (3.64, 0.21), (3.64, -0.64)]]),
    'Ч': (3.86, [[(3.21, 5.79), (3.21, 0.21)], [(3.21, 2.79), (2.14, 2.79), (1.78, 2.85), (1.43, 3.01), (1.12, 3.26), (0.87, 3.57), (0.7, 3.92), (0.64, 4.29), (0.64, 5.79)]]),
    'Ш': (4.71, [[(2.36, 5.79), (2.36, 0.21)], [(0.64, 5.79), (0.64, 0.21), (4.07, 0.21), (4.07, 5.79)]]),
    'Щ': (5.14, [[(2.36, 5.79), (2.36, 0.21)], [(4.07, 5.79), (4.07, 0.21)], [(0.64, 5.79), (0.64, 0.21), (4.5, 0.21), (4.5, -0.64)]]),
    'Ъ': (4.71, [[(1.5, 3.21), (2.57, 3.21), (2.98, 3.16), (3.34, 3.01), (3.64, 2.78), (3.87, 2.48), (4.02, 2.12), (4.07, 1.71), (4.02, 1.31), (3.87, 0.95), (3.64, 0.64), (3.34, 0.41), (2.98, 0.27), (2.57, 0.21), (1.5, 0.21), (1.5, 5.79), (0.64, 5.79)]]),
    'Ы': (4.29, [[(3.64, 5.79), (3.64, 0.21)], [(0.64, 3.21), (1.29, 3.21), (1.69, 3.16), (2.06, 3.01), (2.36, 2.78), (2.59, 2.48), (2.73, 2.12), (2.79, 1.71), (2.73, 1.31), (2.59, 0.95), (2.35, 0.65), (2.05, 0.41), (1.69, 0.27), (1.29, 0.21), (0.64, 0.21), (0.64, 5.79)]]),
    'Ь': (3.86, [[(0.64, 3.21), (1.71, 3.21), (2.12, 3.16), (2.49, 3.01), (2.79, 2.78), (3.02, 2.48), (3.16, 2.12), (3.21, 1.71), (3.16, 1.31), (3.01, 0.95), (2.78, 0.64), (2.48, 0.41), (2.12, 0.27), (1.71, 0.21), (0.64, 0.21), (0.64, 5.79)]]),
    'Э': (3.86, [[(1.5, 3.21), (3.21, 3.21)], [(0.64, 5.79), (1.93, 5.79), (2.27, 5.74), (2.57, 5.61), (2.83, 5.41), (3.04, 5.15), (3.17, 4.84), (3.21, 4.5), (3.21, 1.5), (3.17, 1.16), (3.04, 0.86), (2.83, 0.6), (2.57, 0.39), (2.27, 0.26), (1.93, 0.21), (0.64, 0.21)]]),
    'Ю': (4.29, [[(1.5, 3.21), (0.64, 3.21)], [(0.64, 5.79), (0.64, 0.21)], [(2.57, 5.79), (2.85, 5.75), (3.11, 5.64), (3.33, 5.47), (3.5, 5.25), (3.6, 5.0), (3.64, 4.71), (3.64, 1.29), (3.6, 1.0), (3.5, 0.75), (3.33, 0.53), (3.11, 0.36), (2.85, 0.25), (2.57, 0.21), (2.29, 0.25), (2.03, 0.36), (1.82, 0.53), (1.65, 0.75), (1.54, 1.0), (1.5, 1.29), (1.5, 4.71), (1.54, 5.0), (1.65, 5.25), (1.82, 5.47), (2.03, 5.64), (2.29, 5.75), (2.57, 5.79)]]),
    'Я': (3.86, [[(0.64, 0.21), (2.14, 2.79)], [(3.21, 2.79), (2.14, 2.79), (1.73, 2.84), (1.37, 2.99), (1.07, 3.22), (0.84, 3.52), (0.69, 3.88), (0.64, 4.29), (0.7, 4.69), (0.84, 5.05), (1.08, 5.36), (1.38, 5.59), (1.74, 5.73), (2.14, 5.79), (3.21, 5.79), (3.21, 0.21)]]),
}



def _stroke_text(text, size=10.0, kern=0.0):
    """Однолинейный ГОСТ 2.304-81 Type A."""
    scale = size / 6.0
    out = []
    pen = 0.0
    space_adv = GOST_LINE_FONT.get(' ', (3.0, []))[0]
    for ch in text.upper():
        if ch == ' ':
            pen += space_adv + kern
            continue
        item = GOST_LINE_FONT.get(ch)
        if not item:
            pen += space_adv
            continue
        adv, paths = item
        for path in paths:
            out.append([Vector(((x + pen) * scale, y * scale, 0.0))
                        for (x, y) in path])
        pen += adv + kern
    xs = [p.x for g in out for p in g]
    if xs:
        cx = (min(xs) + max(xs)) * 0.5
        for g in out:
            for p in g:
                p.x -= cx
    return out


def _font_text(text, font_key='MONTSERRAT', size=10.0, kern=0.0):
    """Контуры Montserrat / Poiret One (SIL OFL 1.1)."""
    data = POIRET_FONT if font_key == 'POIRET' else MONTSERRAT_FONT
    scale = size / 6.0
    out = []
    pen = 0.0
    space_adv = 3.0
    for ch in text.upper():
        if ch == ' ':
            pen += space_adv + kern
            continue
        item = data.get(ch) or data.get('?')
        if not item:
            pen += space_adv
            continue
        adv, contours = item
        for c in contours:
            out.append([Vector(((x + pen) * scale, y * scale, 0.0))
                        for (x, y) in c])
        pen += adv + kern
    xs = [p.x for g in out for p in g]
    if xs:
        cx = (min(xs) + max(xs)) * 0.5
        for g in out:
            for p in g:
                p.x -= cx
    return out


def _poly_area(pts):
    s = 0.0
    n = len(pts)
    for i in range(n):
        p = pts[i]
        q = pts[(i + 1) % n]
        s += p.x * q.y - q.x * p.y
    return abs(s) * 0.5


def _bbox_pts(pts):
    xs = [p.x for p in pts]
    ys = [p.y for p in pts]
    return min(xs), max(xs), min(ys), max(ys)


def _fill_ratio(pts):
    x0, x1, y0, y1 = _bbox_pts(pts)
    box = (x1 - x0) * (y1 - y0)
    return (_poly_area(pts) / box) if box > 1e-9 else 0.0


def _path_step(pts):
    out = 0.0
    for i in range(len(pts) - 1):
        out += (pts[i + 1] - pts[i]).length
    return out


def _path_cum(pts):
    cum = [0.0]
    for i in range(len(pts) - 1):
        cum.append(cum[-1] + (pts[i + 1] - pts[i]).length)
    return cum


def _path_at(pts, cum, dist):
    total = cum[-1]
    if total <= 1e-9:
        return pts[0], Vector((1.0, 0.0, 0.0))
    dist = max(0.0, min(dist, total))
    import bisect
    i = bisect.bisect_right(cum, dist) - 1
    i = max(0, min(i, len(pts) - 2))
    seg = cum[i + 1] - cum[i]
    t = 0.0 if seg <= 1e-12 else (dist - cum[i]) / seg
    p = pts[i] + (pts[i + 1] - pts[i]) * t
    d = pts[i + 1] - pts[i]
    if d.length > 1e-9:
        d = d.normalized()
    else:
        d = Vector((1.0, 0.0, 0.0))
    return p, d


def _resample_closed(pts, n=1024):
    if not pts:
        return []
    loop = list(pts)
    if (loop[0] - loop[-1]).length > 1e-9:
        loop.append(loop[0])
    cum = _path_cum(loop)
    total = cum[-1]
    if total <= 1e-9:
        return list(pts)
    out = []
    for i in range(n):
        p, _d = _path_at(loop, cum, total * i / float(n))
        out.append(p)
    return out


def _top_baseline(points, need_len):
    """Верхнее ребро (если есть) или окно вокруг верхней точки."""
    n = len(points)
    if n < 2:
        return list(points)
    # длинное почти горизонтальное верхнее ребро
    best = None
    max_y = max(p.y for p in points)
    for i in range(n):
        p = points[i]
        q = points[(i + 1) % n]
        d = q - p
        ln = d.length
        if ln < 1e-6:
            continue
        if abs(d.y) > ln * 0.18:
            continue
        my = (p.y + q.y) * 0.5
        if my < max_y - max(1e-4, abs(max_y) * 0.05):
            continue
        if best is None or ln > best[0]:
            best = (ln, p, q)
    if best is not None and best[0] >= max(need_len * 0.8, 1e-6):
        p, q = best[1], best[2]
        if q.x < p.x:
            p, q = q, p
        return [p, q]

    loop = _resample_closed(points, 1024)
    if not loop:
        return []
    total = _path_step(loop + [loop[0]])
    win = min(total * 0.96, max(need_len * 1.2, total * 0.15))
    top_i = max(range(len(loop)), key=lambda i: loop[i].y)
    count = max(2, int(round(len(loop) * win / max(total, 1e-9))))
    out = []
    for k in range(count + 1):
        idx = (top_i - count // 2 + k) % len(loop)
        out.append(loop[idx])
    if out[-1].x < out[0].x:
        out.reverse()
    return out


class DRAFT_OT_engrave(Operator):
    bl_idname = "draft.engrave"
    bl_label = "Лазерная гравировка"
    bl_description = ("Текст под лазерную гравировку между двумя контурами "
                      "или вдоль одной линии реза. Контуром Montserrat / "
                      "Poiret One или тонкой штриховой линией")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        s = _settings(context)
        objs = [o for o in context.selected_objects
                if o.type in ('MESH', 'CURVE')]
        if not objs:
            self.report({'ERROR'},
                        "Выделите рамку (меш или кривая с двумя контурами)")
            return {'CANCELLED'}
        text = (s.engrave_text or "").strip()
        if not text:
            self.report({'ERROR'}, "Введите текст")
            return {'CANCELLED'}
        one = (s.engrave_mode == 'ONE')
        paths = _boundary_loops_any(objs)
        open_paths = [pts for pts, closed in paths if not closed]
        closed_paths = [pts for pts, closed in paths if closed]
        closed_paths.sort(key=_poly_area, reverse=True)
        if one:
            if open_paths:
                outer = max(open_paths, key=_path_step)
                inner = None
                open_line = True
            elif closed_paths:
                outer = closed_paths[0]
                inner = None
                open_line = False
            else:
                self.report({'ERROR'},
                            "Выделите линию или замкнутый контур")
                return {'CANCELLED'}
        else:
            if len(closed_paths) < 2:
                self.report({'ERROR'},
                            "Нужны два замкнутых контура (две линии)")
                return {'CANCELLED'}
            outer, inner = closed_paths[0], closed_paths[1]
            open_line = False

        if s.engrave_font == 'THIN':
            glyphs = _stroke_text(text, 10.0, float(s.engrave_kern))
        else:
            glyphs = _font_text(text, s.engrave_font, 10.0,
                                     float(s.engrave_kern))
        if not glyphs:
            self.report({'ERROR'}, "Не удалось получить контуры шрифта")
            return {'CANCELLED'}
        xs = [p.x for g in glyphs for p in g]
        ys = [p.y for g in glyphs for p in g]
        tx0, tx1 = min(xs), max(xs)
        ty0, ty1 = min(ys), max(ys)
        tw, th = tx1 - tx0, ty1 - ty0
        tcx, tcy = (tx0 + tx1) * 0.5, (ty0 + ty1) * 0.5
        z = min(p.z for p in outer)

        ox0, ox1, oy0, oy1 = _bbox_pts(outer)
        cx = (ox0 + ox1) * 0.5
        cy = (oy0 + oy1) * 0.5
        a_out = (ox1 - ox0) * 0.5
        b_out = (oy1 - oy0) * 0.5
        if inner is not None:
            ix0, ix1, iy0, iy1 = _bbox_pts(inner)
            a_in = (ix1 - ix0) * 0.5
            b_in = (iy1 - iy0) * 0.5
            fill_i = _fill_ratio(inner)
        else:
            a_in = b_in = 0.0
            fill_i = 0.0
        fill_o = _fill_ratio(outer)
        square = fill_o > 0.92 and fill_i > 0.92
        roundish = (not square) and len(outer) >= 16 and \
            (inner is None or len(inner) >= 16)

        out = []
        if one:
            size = max(1.0, float(s.engrave_size))
            gap = max(0.0, float(s.engrave_offset))
            if th <= 1e-6:
                self.report({'ERROR'}, "Пустой текст")
                return {'CANCELLED'}
            scl = size / th
            sign = 1.0 if s.engrave_side == 'OUTSIDE' else -1.0

            if open_line:
                path = list(outer)
                if len(path) > 1 and path[-1].x < path[0].x:
                    path.reverse()
            else:
                path = _top_baseline(outer, tw * scl)

            if len(path) < 2:
                self.report({'ERROR'}, "Не нашёл линию для текста")
                return {'CANCELLED'}
            cum = _path_cum(path)
            plen = cum[-1]
            if plen <= 1e-6:
                self.report({'ERROR'}, "Нулевая длина линии")
                return {'CANCELLED'}
            if tw * scl > plen * 0.95:
                scl = plen * 0.95 / tw if tw > 1e-9 else scl
            text_w = tw * scl
            actual_h = th * scl
            room = max(0.0, plen - text_w)
            start = room * 0.5 + float(s.engrave_shift) * room * 0.5
            off = gap + actual_h * 0.5

            for g in glyphs:
                loop = []
                for p in g:
                    dist = start + (p.x - tx0) * scl
                    base, tan = _path_at(path, cum, dist)
                    normal = Vector((-tan.y, tan.x, 0.0))
                    y = (p.y - tcy) * scl
                    loop.append(base + normal * (sign * off + y))
                out.append(loop)
        elif roundish:
            # эллипс/круг: текст по дуге, между контурами
            band = min(a_out - a_in, b_out - b_in)
            if band <= 0.2:
                self.report({'ERROR'}, "Слишком узкая полоса между контурами")
                return {'CANCELLED'}
            a_mid = (a_out + a_in) * 0.5
            b_mid = (b_out + b_in) * 0.5
            r_mean = (a_mid + b_mid) * 0.5
            scl = (band * 0.55 / th) if th > 0 else 1.0
            arc = r_mean * 2.0 * 0.9
            if tw * scl > arc:
                scl = arc / tw
            for g in glyphs:
                loop = []
                for p in g:
                    x = (p.x - tcx) * scl
                    y = (p.y - tcy) * scl
                    t = math.pi * 0.5 - x / r_mean
                    rr = 1.0 + (y / b_mid if b_mid > 1e-6 else 0.0)
                    loop.append(Vector((cx + a_mid * rr * math.cos(t),
                                        cy + b_mid * rr * math.sin(t), z)))
                out.append(loop)
        elif square:
            # квадрат/прямоугольник: прямая надпись в верхней полосе
            band = oy1 - iy1
            if band <= 0.2:
                band = abs(oy1 - iy1)
            if band <= 0.2:
                self.report({'ERROR'}, "Не нашёл полосу между линиями")
                return {'CANCELLED'}
            scl = (band * 0.55 / th) if th > 0 else 1.0
            maxw = (ox1 - ox0) * 0.8
            if tw * scl > maxw:
                scl = maxw / tw
            ccx = (ox0 + ox1) * 0.5
            ccy = (iy1 + oy1) * 0.5
            for g in glyphs:
                loop = []
                for p in g:
                    loop.append(Vector((ccx + (p.x - tcx) * scl,
                                        ccy + (p.y - tcy) * scl, z)))
                out.append(loop)
        else:
            # полигон (треугольник и т.п.): горизонтальный текст в полосе
            # у самого верхнего ребра (без наклона)
            best = None
            for i in range(len(outer)):
                p = outer[i]
                q = outer[(i + 1) % len(outer)]
                ln0 = (q - p).length
                if ln0 < 1e-6:
                    continue
                mid_y = (p.y + q.y) * 0.5
                cand = (mid_y, ln0, p, q)
                if best is None or mid_y > best[0] or \
                        (abs(mid_y - best[0]) < 1e-9 and ln0 > best[1]):
                    best = cand
            if best is None:
                self.report({'ERROR'}, "Не нашёл ребро рамки")
                return {'CANCELLED'}
            my, ln, p, q = best
            mx = (p.x + q.x) * 0.5
            y_in = None
            for i in range(len(inner)):
                a2 = inner[i]
                b2 = inner[(i + 1) % len(inner)]
                if (a2.x - mx) * (b2.x - mx) <= 0 and abs(b2.x - a2.x) > 1e-9:
                    t = (mx - a2.x) / (b2.x - a2.x)
                    yy = a2.y + (b2.y - a2.y) * t
                    y_in = yy if y_in is None else max(y_in, yy)
            if y_in is None:
                y_in = max(pt.y for pt in inner)
            band = my - y_in
            if band <= 0.2:
                band = oy1 - iy1
            if band <= 0.2:
                self.report({'ERROR'}, "Не нашёл полосу между линиями")
                return {'CANCELLED'}
            scl = (band * 0.55 / th) if th > 0 else 1.0
            maxw = ln * 0.8
            if tw * scl > maxw:
                scl = maxw / tw
            ccx = mx
            ccy = (my + y_in) * 0.5
            for g in glyphs:
                loop = []
                for pt in g:
                    x = (pt.x - tcx) * scl
                    y = (pt.y - tcy) * scl
                    loop.append(Vector((ccx + x, ccy + y, z)))
                out.append(loop)

        name = "Engrave_%s" % objs[0].name
        old = bpy.data.objects.get(name)
        if old is not None:
            bpy.data.objects.remove(old, do_unlink=True)
        cu = bpy.data.curves.new(name, 'CURVE')
        cu.dimensions = '3D'
        for loop in out:
            if len(loop) < 2:
                continue
            sp = cu.splines.new('POLY')
            sp.points.add(len(loop) - 1)
            for i, p in enumerate(loop):
                sp.points[i].co = (p.x, p.y, p.z, 1.0)
        ob = bpy.data.objects.new(name, cu)
        context.scene.collection.objects.link(ob)
        mode = "дуга" if roundish else "прямая"
        self.report({'INFO'}, "Надпись %s: линий %d (%s)"
                    % (name, len(out), mode))
        return {'FINISHED'}








def _font_label(prefs, key):
    if key == 'THIN':
        return _t(prefs, "Тонкая линия (ГОСТ)", "Thin line (GOST)")
    name = "Poiret One" if key == 'POIRET' else "Montserrat"
    return "%s (%s)" % (name, _t(prefs, "контуром", "contour"))


class DRAFT_MT_engrave_fonts(Menu):
    bl_idname = "DRAFT_MT_engrave_fonts"
    bl_label = "Шрифт гравировки"

    def draw(self, context):
        prefs = _prefs(context)
        layout = self.layout
        for key in ('MONTSERRAT', 'POIRET', 'THIN'):
            op = layout.operator("draft.engrave_set_font",
                                 text=_font_label(prefs, key))
            op.font = key


class DRAFT_OT_engrave_set_font(Operator):
    bl_idname = "draft.engrave_set_font"
    bl_label = "Шрифт гравировки"

    font: StringProperty()

    def execute(self, context):
        s = _settings(context)
        s.engrave_font = self.font
        return {'FINISHED'}


class DRAFT_OT_engrave_mode(Operator):
    bl_idname = "draft.engrave_mode"
    bl_label = "Режим гравировки"
    bl_description = ("Режим текста: между линиями (рабочий) или вдоль линии "
                      "(Beta, ещё дорабатывается)")

    mode: StringProperty()

    def execute(self, context):
        s = _settings(context)
        s.engrave_mode = self.mode
        return {'FINISHED'}


class DRAFT_OT_engrave_side(Operator):
    bl_idname = "draft.engrave_side"
    bl_label = "Сторона гравировки"
    bl_description = "Писать снаружи или внутри линии"

    side: StringProperty()

    def execute(self, context):
        s = _settings(context)
        s.engrave_side = self.side
        return {'FINISHED'}


class DRAFT_OT_outline(Operator):
    bl_idname = "draft.outline"
    bl_label = "Контур площадки"
    bl_description = ("Отдельная утилита: контур нижней площадки (плиты) по "
                      "силуэту модели. Не зависит от подложки")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        s = _settings(context)
        objs = [o for o in context.selected_objects if o.type == 'MESH'
                and not o.name.startswith("Backing_")]
        if not objs and context.active_object is not None and \
                context.active_object.type == 'MESH' and \
                not context.active_object.name.startswith("Backing_"):
            objs = [context.active_object]
        if not objs:
            self.report({'ERROR'}, "Выделите модель")
            return {'CANCELLED'}
        off = max(0.0, float(s.platform_offset))
        if s.platform_step == 'BOT':
            off = max(0.0, off - float(s.platform_inset))
        n_pts = max(20, int(s.outline_points))
        dg = context.evaluated_depsgraph_get()
        made = 0
        for ob in objs:
            x0, x1, y0, y1, z0, z1 = _obb_world(ob)
            maxdim = max(x1 - x0, y1 - y0)
            res = min(0.5, max(0.2, maxdim / 700.0))
            lv = max(res * 0.5, off)
            mask, gx0, gy0, mz0 = _backing_mask(ob, dg, res, lv)
            if not mask.any():
                continue
            dist = np.sqrt(_dt2d(mask)) * res
            loops = _backing_loops(dist <= lv)
            if not loops:
                continue
            loops.sort(key=len, reverse=True)
            pts = np.array([[gx0 + gx * res, gy0 + gy * res]
                            for (gy, gx) in loops[0]], np.float64)
            pts = _resample_loop(pts, n_pts)
            pts = _smooth_loop(pts, 2)
            name = "Outline_%s" % ob.name
            old = bpy.data.objects.get(name)
            if old is not None:
                bpy.data.objects.remove(old, do_unlink=True)
            cu = bpy.data.curves.new(name, 'CURVE')
            cu.dimensions = '3D'
            sp = cu.splines.new('POLY')
            sp.points.add(len(pts) - 1)
            zc = mz0 + 0.01
            for i in range(len(pts)):
                sp.points[i].co = (float(pts[i][0]), float(pts[i][1]),
                                   zc, 1.0)
            sp.use_cyclic_u = True
            cobj = bpy.data.objects.new(name, cu)
            context.scene.collection.objects.link(cobj)
            made += 1
        if not made:
            self.report({'ERROR'}, "Не удалось построить контур площадки")
            return {'CANCELLED'}
        self.report({'INFO'}, "Контуров площадки: %d" % made)
        return {'FINISHED'}


class DRAFT_OT_skirt_grow(Operator):
    bl_idname = "draft.skirt_grow"
    bl_label = "Наростить юбку"
    bl_description = "Опустить спинку модели вниз на заданную величину (жертвенная юбка)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        settings = _settings(context)
        obj = _mesh_target(self, context)
        if obj is None:
            return {'CANCELLED'}
        depth = float(settings.hf_base_extend)
        if depth <= 0:
            self.report({'ERROR'}, "Задайте «Удлинить дно» больше нуля")
            return {'CANCELLED'}
        try:
            result = _grow_skirt(obj, depth)
        except Exception as ex:
            self.report({'ERROR'}, "Юбка не наросла: %s" % ex)
            return {'CANCELLED'}
        if result is None:
            self.report({'WARNING'},
                        "Не нашёл плоскую спинку на самом низу — наращивать некуда")
            return {'CANCELLED'}
        n, z_back = result
        self.report({'INFO'},
                    "Юбка %.2f нарощена (спинка z=%.2f, %d вершин). "
                    "Срезать булеаном на %.2f выше нового низа." %
                    (depth, z_back, n, depth))
        return {'FINISHED'}


class DRAFT_OT_skirt_rebuild(Operator):
    bl_idname = "draft.skirt_rebuild"
    bl_label = "Пересчитать юбку"
    bl_description = ("Выделить все нижние точки в пределах юбки и покрасить их синим")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        settings = _settings(context)
        obj = _mesh_target(self, context)
        if obj is None:
            return {'CANCELLED'}
        me = obj.data
        if len(me.vertices) == 0:
            self.report({'ERROR'}, "В модели нет вершин")
            return {'CANCELLED'}
        depth = float(settings.hf_base_extend)
        if depth <= 0:
            self.report({'ERROR'}, "Задайте «Удлинить дно» больше нуля")
            return {'CANCELLED'}

        selected, zmin = _skirt_band_verts(obj, depth)
        band = zmin + depth

        # выделяем нижние точки (видно в Edit Mode)
        mask = np.zeros(len(me.vertices), np.int32)
        mask[selected] = 1
        me.vertices.foreach_set("select", mask)
        me.update()
        obj[SKIRT_EXT] = depth

        # пересчитываем раскраску: низ станет синим
        try:
            _recolor_analysis(obj, settings, context)
        except Exception as ex:
            self.report({'ERROR'}, "Раскраска не удалась: %s" % ex)
            return {'CANCELLED'}

        self.report({'INFO'},
                    "Юбка %.2f: выделено %d вершин ниже z=%.2f — они синие." %
                    (depth, len(selected), band))
        return {'FINISHED'}


_REMESH_MIN_VOXEL = 0.0005


class DRAFT_OT_remesh_target(Operator):
    bl_idname = "draft.remesh_target"
    bl_label = "Ремешнуть до цели"
    bl_description = ("Воксельный ремеш (как в самом Blender) до примерно "
                      "заданного числа вершин. Воксель подбирается пробой на "
                      "копии, сама модель ремешится один раз — без потери "
                      "мелких углублений повторными проходами")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        settings = _settings(context)
        obj = _mesh_target(self, context)
        if obj is None:
            return {'CANCELLED'}
        target = int(settings.remesh_target) * 1_000_000
        mode = obj.mode
        if mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        me = obj.data
        had_analysis = bool(me.color_attributes.get(ANALYSIS_ATTR))
        try:
            areas = np.empty(len(me.polygons), np.float32)
            me.polygons.foreach_get("area", areas)
            area = float(areas.sum())
        except Exception:
            area = 0.0
            for p in me.polygons:
                area += p.area
        if area <= 1e-9:
            self.report({'ERROR'}, "Пустая сетка")
            return {'CANCELLED'}

        # 1) быстрая проба на копии: оцениваем воксель под нужное число вершин
        probe_me = me.copy()
        probe = bpy.data.objects.new("_draft_probe", probe_me)
        context.scene.collection.objects.link(probe)
        s_probe = max(0.004, math.sqrt(area / 150000.0))
        sel_save = list(context.selected_objects)
        act_save = context.view_layer.objects.active
        size = s_probe
        probe_data = probe_me
        try:
            bpy.ops.object.select_all(action='DESELECT')
            probe.select_set(True)
            context.view_layer.objects.active = probe
            probe_me.remesh_voxel_size = s_probe
            probe_me.remesh_voxel_adaptivity = 0.0
            bpy.ops.object.voxel_remesh()
            probe_data = probe.data
            n_probe = len(probe_data.vertices)
            if n_probe > 0:
                size = s_probe * math.sqrt(float(n_probe) / target)
        except Exception:
            size = float(me.remesh_voxel_size) or 0.5
        finally:
            bpy.data.objects.remove(probe, do_unlink=True)
            seen = set()
            for m in (probe_me, probe_data):
                if m is None or m in seen:
                    continue
                seen.add(m)
                try:
                    if m.users == 0:
                        bpy.data.meshes.remove(m)
                except Exception:
                    pass
            for o in sel_save:
                try:
                    o.select_set(True)
                except Exception:
                    pass
            context.view_layer.objects.active = act_save
        size = min(max(size, _REMESH_MIN_VOXEL), 2.0)

        # 2) сама модель: до трёх проходов от исходной сетки
        src = me.copy()
        src.name = me.name + "_src"
        after = len(obj.data.vertices)
        try:
            bpy.ops.object.select_all(action='DESELECT')
            obj.select_set(True)
            context.view_layer.objects.active = obj
            for attempt in range(3):
                if attempt:
                    old = obj.data
                    obj.data = src.copy()
                    if old.users == 0:
                        bpy.data.meshes.remove(old)
                obj.data.remesh_voxel_size = size
                obj.data.remesh_voxel_adaptivity = 0.0
                bpy.ops.object.voxel_remesh()
                after = len(obj.data.vertices)
                if after <= 0:
                    break
                if abs(after - target) <= 0.10 * target:
                    break
                size = min(max(size * math.sqrt(float(after) / target),
                               _REMESH_MIN_VOXEL), 2.0)
        except Exception as ex:
            self.report({'ERROR'}, "Ремеш не удался: %s" % ex)
            return {'CANCELLED'}
        finally:
            if src.users == 0:
                bpy.data.meshes.remove(src)
            for o in sel_save:
                try:
                    o.select_set(True)
                except Exception:
                    pass
            context.view_layer.objects.active = act_save
            if mode != 'OBJECT':
                bpy.ops.object.mode_set(mode=mode)
        extra = ""
        if had_analysis:
            if len(obj.data.polygons) <= AUTO_MAX_FACES:
                try:
                    _recolor_analysis(obj, settings, context)
                    extra = " Анализ обновлён."
                except Exception:
                    extra = " Анализ не удалось обновить."
            else:
                extra = " Анализ не обновлён: тяжёлая сетка."
        self.report({'INFO'},
                    "Ремеш до %d млн: получилось %d вершин (воксель %.4f).%s" %
                    (int(settings.remesh_target), after,
                     float(obj.data.remesh_voxel_size), extra))
        return {'FINISHED'}


def _simplify_cleanup(obj, weld=True):
    """Сварка дублей и удаление мусора (частая проблема GLB/FBX)."""
    me = obj.data
    raw = len(me.vertices)
    if not len(me.polygons):
        return raw, raw
    bm = bmesh.new()
    try:
        bm.from_mesh(me)
        if weld and len(bm.verts):
            dim = max(obj.dimensions.x, obj.dimensions.y, obj.dimensions.z, 1e-6)
            dist = max(1e-6, dim * 1e-6)
            bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=dist)
        # висячие вершины и рёбра
        loose_v = [v for v in bm.verts if not v.link_faces]
        if loose_v:
            bmesh.ops.delete(bm, geom=loose_v, context='VERTS')
        loose_e = [e for e in bm.edges if not e.link_faces]
        if loose_e:
            bmesh.ops.delete(bm, geom=loose_e, context='EDGES')
        bm.to_mesh(me)
    finally:
        bm.free()
    me.update()
    return raw, len(me.vertices)


class DRAFT_OT_simplify(Operator):
    bl_idname = "draft.simplify"
    bl_label = "Упростить"
    bl_description = "Упростить модель до заданного числа вершин модификатором Decimate"
    bl_options = {'REGISTER', 'UNDO'}

    def _decimate(self, obj, ratio):
        mod = obj.modifiers.new("Draft Simplify", 'DECIMATE')
        mod.decimate_type = 'COLLAPSE'
        mod.ratio = max(1e-6, min(1.0, ratio))
        mod.use_collapse_triangulate = True
        try:
            bpy.ops.object.modifier_apply(modifier=mod.name)
        except Exception:
            if mod.name in obj.modifiers:
                obj.modifiers.remove(mod)
            raise

    def execute(self, context):
        settings = _settings(context)
        obj = _mesh_target(self, context)
        if obj is None:
            return {'CANCELLED'}
        me = obj.data
        raw = len(me.vertices)
        had_analysis = bool(me.color_attributes.get(ANALYSIS_ATTR))
        target = int(float(settings.simplify_target) * 1_000_000)
        mode = obj.mode
        sel_save = list(context.selected_objects)
        act_save = context.view_layer.objects.active
        if mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        try:
            bpy.ops.object.select_all(action='DESELECT')
            obj.select_set(True)
            context.view_layer.objects.active = obj
            _raw, before = _simplify_cleanup(obj, weld=True)
            if before <= target:
                self.report({'INFO'},
                            "Уже %d вершин — упрощать не нужно." % before)
                return {'FINISHED'}
            self._decimate(obj, target / float(before))
            _r2, after = _simplify_cleanup(obj, weld=False)
            # второй проход нужен, если Decimate промахнулся по вершинам
            if after > target * 1.10 and after > 0:
                self._decimate(obj, target / float(after))
                _r3, after = _simplify_cleanup(obj, weld=False)
        except Exception as ex:
            self.report({'ERROR'}, "Упрощение не удалось: %s" % ex)
            return {'CANCELLED'}
        finally:
            for o in sel_save:
                try:
                    o.select_set(True)
                except Exception:
                    pass
            context.view_layer.objects.active = act_save
            if mode != 'OBJECT':
                bpy.ops.object.mode_set(mode=mode)
        extra = ""
        if had_analysis:
            if len(obj.data.polygons) <= AUTO_MAX_FACES:
                try:
                    _recolor_analysis(obj, settings, context)
                    extra = " Анализ обновлён."
                except Exception:
                    extra = " Анализ не удалось обновить."
            else:
                extra = " Анализ не обновлён: тяжёлая сетка."
        welded = max(0, raw - before)
        self.report({'INFO'},
                    "Упрощено: %d -> %d вершин (сварено дублей/мусора: %d).%s" %
                    (raw, after, welded, extra))
        return {'FINISHED'}


class DRAFT_OT_smooth_red(Operator):
    bl_idname = "draft.smooth_red"
    bl_label = "Сгладить красные"
    bl_description = "Сгладить вершины красных граней (аналог прохода Smooth); при ухудшении откатывает"
    bl_options = {'REGISTER', 'UNDO'}

    def _smooth_all(self, obj, me, context):
        """Мягкий проход по всей модели, кроме дна: убирает «прыщи» после
        децимации, когда помеченных граней нет."""
        was_sculpt = obj.mode == 'SCULPT'
        saved = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", saved)
        co = saved.reshape(-1, 3)
        zmin = float(co[:, 2].min())
        idx = np.nonzero(co[:, 2] > zmin + 1e-3)[0]
        if not len(idx):
            self.report({'INFO'}, "Сглаживать нечего")
            return {'FINISHED'}
        nor0 = _mesh_face_normals(me)
        total_area = float(_mesh_face_areas(me).sum())
        if was_sculpt:
            bpy.ops.object.mode_set(mode='OBJECT')
        flips = None
        try:
            for attempt, factor in enumerate((0.5, 0.3, 0.15)):
                if attempt:
                    me.vertices.foreach_set("co", saved)
                    me.update()
                _laplacian_smooth(me, idx, factor, clamp=0.6)
                nor1 = _mesh_face_normals(me)
                area1 = _mesh_face_areas(me)
                flips = np.einsum('ij,ij->i', nor0, nor1) < 0.0
                if float(area1[flips].sum()) <= max(total_area * 1e-4, 1e-9):
                    break
            else:
                me.vertices.foreach_set("co", saved)
                me.update()
                self.report({'ERROR'},
                            "Сглаживание отменилось: грани выворачиваются")
                return {'CANCELLED'}
            bad = np.nonzero(flips)[0]
            if len(bad):
                bm = bmesh.new()
                try:
                    bm.from_mesh(me)
                    bm.faces.ensure_lookup_table()
                    nf = len(bm.faces)
                    bmesh.ops.reverse_faces(
                        bm, faces=[bm.faces[int(i)] for i in bad if i < nf])
                    bm.to_mesh(me)
                finally:
                    bm.free()
            me.update()
        finally:
            if was_sculpt and obj.mode != 'SCULPT':
                bpy.ops.object.mode_set(mode='SCULPT')
        self.report({'INFO'},
                    "Помеченных граней нет — мягко сгладил всю модель "
                    "(можно повторить или отменить Ctrl+Z)")
        return {'FINISHED'}

    def execute(self, context):
        settings = _settings(context)
        obj = _mesh_target(self, context)
        if obj is None:
            return {'CANCELLED'}
        me = obj.data
        attr = me.color_attributes.get(ANALYSIS_ATTR)
        if attr is None:
            self.report({'ERROR'}, "Сначала нажмите «Показать/обновить»")
            return {'CANCELLED'}

        n_polys = len(me.polygons)
        # атрибут может быть и в домене вершин (POINT), и старый угловой (CORNER)
        n_data = len(attr.data)
        cols = np.empty(n_data * 4, np.float32)
        attr.data.foreach_get("color", cols)
        cols = cols.reshape(-1, 4)
        is_red = (cols[:, 0] > 0.8) & (cols[:, 1] < 0.2) & (cols[:, 2] < 0.2)
        if not is_red.any():
            # помеченных нет (например, после децимации остались «прыщи») —
            # мягко проходим по всей модели, кроме дна
            return self._smooth_all(obj, me, context)

        if attr.domain == 'POINT':
            red_verts = np.nonzero(is_red)[0]
        else:
            loop_verts = np.empty(len(me.loops), np.int32)
            me.loops.foreach_get("vertex_index", loop_verts)
            red_verts = np.unique(loop_verts[is_red])

        # считаем красные ГРАНИ по кэшу анализа (та же единица, что и после)
        state = _analysis_state
        if state.get('obj') == obj.name and \
                len(state.get('face_colors', ())) == n_polys:
            fc = state['face_colors']
            red_before = int(np.sum((fc[:, 0] > 0.8) & (fc[:, 1] < 0.2) &
                                    (fc[:, 2] < 0.2)))
        else:
            red_before = len(red_verts)

        was_sculpt = obj.mode == 'SCULPT'
        saved = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", saved)
        if was_sculpt:
            bpy.ops.object.mode_set(mode='OBJECT')

        smoothed = 0
        try:
            bm = bmesh.new()
            bm.from_mesh(me)
            bm.verts.ensure_lookup_table()
            core = set()
            for i in red_verts:
                try:
                    core.add(bm.verts[int(i)])
                except Exception:
                    pass
            ring = set(core)
            frontier = set(core)
            for _ in range(2):
                nxt = set()
                for v in frontier:
                    for e in v.link_edges:
                        w = e.other_vert(v)
                        if w not in ring:
                            nxt.add(w)
                ring |= nxt
                frontier = nxt
            movable_idx = [v.index for v in (ring - frontier)]
            bm.free()
            bm = None
            if not movable_idx:
                self.report({'INFO'}, "Нечего сглаживать")
                return {'FINISHED'}

            # Сглаживание свободных вершин может вытянуть тонкие грани в
            # иглы и вывернуть их — в Solid они рисуются чёрными. Шаг
            # ограничиваем, а в конце пересчитываем нормали наружу.
            nor0 = _mesh_face_normals(me)
            total_area = float(_mesh_face_areas(me).sum())
            chosen = 0.0
            for attempt, factor in enumerate((0.5, 0.25, 0.12)):
                if attempt:
                    me.vertices.foreach_set("co", saved)
                    me.update()
                for _ in range(2):
                    _laplacian_smooth(me, movable_idx, factor, clamp=0.5)
                nor1 = _mesh_face_normals(me)
                area1 = _mesh_face_areas(me)
                flips = np.einsum('ij,ij->i', nor0, nor1) < 0.0
                flip_area = float(area1[flips].sum())
                allowed = max(total_area * 1e-4, 1e-9)
                if flip_area <= allowed:
                    chosen = factor
                    break
            if not chosen:
                me.vertices.foreach_set("co", saved)
                me.update()
                self.report({'ERROR'},
                            "Сглаживание отменено: грани выворачиваются")
                return {'CANCELLED'}
            # точечно разворачиваем только вывернутые грани: глобальный
            # пересчёт нормалей на открытой сетке может навредить
            bad = np.nonzero(flips)[0]
            if len(bad):
                bm2 = bmesh.new()
                try:
                    bm2.from_mesh(me)
                    bm2.faces.ensure_lookup_table()
                    nf = len(bm2.faces)
                    bmesh.ops.reverse_faces(
                        bm2, faces=[bm2.faces[int(i)] for i in bad if i < nf])
                    bm2.to_mesh(me)
                finally:
                    bm2.free()
            smoothed = len(movable_idx)
            me.update()
        finally:
            if was_sculpt and obj.mode != 'SCULPT':
                bpy.ops.object.mode_set(mode='SCULPT')

        try:
            red_after = _recolor_analysis(obj, settings, context)[0]
        except Exception:
            red_after = red_before

        reverted = red_after > red_before
        if reverted:
            me.vertices.foreach_set("co", saved)
            me.update()
            try:
                red_after = _recolor_analysis(obj, settings, context)[0]
            except Exception:
                red_after = red_before

        msg = "Сглажено %d вершин: красных было %d, стало %d." % (
            smoothed, red_before, red_after)
        if reverted:
            msg += " Стало хуже — откатил, попробуйте кистью вручную."
        self.report({'INFO'}, msg)
        return {'FINISHED'}


# ===========================================================================
#  5. Панель «Брехильда»: настраиваемые вкладки и кнопки
# ===========================================================================

_ITEM_DEFS = (
    ('hf', "Пересборка", "Rebuild"),
    ('print3d', "3D-Print", "3D-Print"),
    ('remesh', "Ремеш", "Remesh"),
    ('simplify', "Упростить", "Simplify"),
    ('analysis', "Анализ", "Analysis"),
    ('backing', "Подложка", "Backing"),
    ('skirt', "Юбка", "Skirt"),
    ('flat', "Плоское дно", "Flat bottom"),
    ('key', "Ключ", "Key"),
    ('dimensions', "Размеры", "Dimensions"),
    ('engrave', "Лазерная гравировка", "Laser engraving"),
    ('colors', "Цвета", "Colors"),
    ('tabs', "N-панель", "N-Panel"),
    ('mold', "Переименовать", "Rename"),
    ('quick', "Q-меню", "Q menu"),
    ('loc', "Позиция", "Location"),
    ('rot', "Поворот", "Rotation"),
    ('scale', "Масштаб", "Scale"),
    ('modifiers', "Модификаторы", "Modifiers"),
)

# Незаконченные/нестабильные части аддона. В UI к названию добавляется
# «(Beta)», чтобы было честно и понятно, что часть поведения может меняться.
# Цвета, N-панель и Q-меню уже рабочие — их Beta-метки убраны.
_BETA_ITEMS = {'engrave', 'mold'}


_ITEM_HAS_PARAMS = {
    'hf': True, 'print3d': False, 'remesh': True, 'simplify': True,
    'analysis': True, 'backing': True, 'skirt': True, 'flat': True,
    'key': True, 'dimensions': True, 'engrave': True, 'colors': False,
    'tabs': False, 'mold': False, 'quick': False,
    'loc': False, 'rot': False, 'scale': False, 'modifiers': False,
}


_ITEM_HINTS = {
    'hf': (
        "Пересобрать рельеф в heightfield с гарантированным уклоном стенок: "
        "убирает поднутрения и слишком крутые участки. Создаёт копию имя_HF, "
        "оригинал не трогает.",
        "Rebuild the relief as a heightfield with a guaranteed wall angle: "
        "removes undercuts and too-steep areas. Creates an имя_HF copy, original untouched."),
    'print3d': (
        "Инструменты 3D-Print: «Поднутрение» (Hollow) и «Сделать развёртываемой» "
        "(Make Manifold) — без переключения вкладки.",
        "3D-Print tools: Hollow and Make Manifold without switching tabs."),
    'remesh': (
        "Воксельный ремеш до целевого числа вершин: подбирает воксель и "
        "пересобирает сетку от исходной, а не от результата предыдущего прохода.",
        "Voxel remesh to a target vertex count: picks the voxel size and rebuilds "
        "from the original mesh, not from the previous pass."),
    'simplify': (
        "Упростить сетку модификатором Decimate до заданного числа вершин.",
        "Simplify the mesh with Decimate down to a target vertex count."),
    'analysis': (
        "Анализ проходимости фрезы: раскрашивает уклоны и поднутрения, проверяет "
        "шаровую, плоскую, конусную и V-фрезу. Автообновление после правок в скульпте.",
        "Cutter reach analysis: colours slopes and undercuts, checks ball, flat, "
        "taper and V cutters. Auto-updates after sculpt edits."),
    'backing': (
        "Подложка под модель с объёмными надписями Extruder и названия, сторонами "
        "С/Ю/В/З, щелями 4.6/3.5 и параметрами плиты.",
        "Backing plate with raised Extruder/name labels, N/S/E/W sides, 4.6/3.5 gaps "
        "and plate parameters."),
    'skirt': (
        "Жертвенная юбка: нарастить/пересчитать низ и контур площадки, чтобы "
        "скульпт не портил рабочее дно.",
        "Sacrificial skirt: grow/rebuild the bottom and platform outline so "
        "sculpting does not damage the working floor."),
    'flat': (
        "Опустить и выровнять низ модели на заданный процент — плоское дно для "
        "печати и базирования.",
        "Lower and flatten the bottom by a percentage — a flat base for printing "
        "and mounting."),
    'key': (
        "Ключ для опалубки: контур с кольцом, мостиком, толщиной и отступом. "
        "«Кривые по петлям» строят кривые по краям ключа.",
        "Mold alignment key: contour with ring, bridge, thickness and offset. "
        "Loop curves build curves along the key edges."),
    'dimensions': (
        "Подписи размеров модели: Ш/В/Г, текст в геометрии. Режим размерных линий "
        "временно скрыт. Галочка «Объём, воск и гипс» добавляет к подписи объём "
        "полости или модели, объём/массу воска и гипс с водой; плотности и "
        "проценты гипса/воды задаются в раскрытых параметрах. Для полых шкатулок "
        "объём считается как разность со сплошной внешней копией, если она есть "
        "в сцене.",
        "Model dimension labels: W/H/D, as geometry. Dimension lines are temporarily "
        "hidden. The Volume, wax and gypsum checkbox adds cavity/model volume, wax "
        "volume and mass, and gypsum with water to the label; densities and "
        "gypsum/water percentages are in the expanded settings. For hollow boxes "
        "the volume is the difference to a solid outer copy, when one is present "
        "in the scene."),
    'engrave': (
        "Beta: уверенно работает текст между двумя линиями; режим «Вдоль линии» "
        "ещё дорабатывается. Контурные шрифты Montserrat/Poiret One и "
        "однолинейный ГОСТ, кернинг, сдвиг, сторона.",
        "Beta: text between two lines is the reliable mode; Along line is still "
        "being finished. Outline fonts Montserrat/Poiret One and single-line GOST, "
        "kerning, shift, side."),
    'colors': (
        "Палитра цветов, прозрачность и сброс: быстро различать модели, опалубки "
        "и заготовки в большой сцене.",
        "Palette, opacity and reset: quickly tell models, molds and blanks apart "
        "in a busy scene."),
    'tabs': (
        "Свои вкладки N-панели: распределить модули, задать порядок, скрыть и "
        "показать вкладки — включая панели других аддонов.",
        "Custom N-panel tabs: arrange modules, set order, hide/show tabs — "
        "including other add-ons' panels."),
    'mold': (
        "Beta: автоопределение и обучение переименованиям ещё дорабатываются. "
        "Для надёжности выбери класс вручную и нажми «Переименовать выбранные». "
        "«Создать папки» и «Распределить по папкам» — отдельными кнопками.",
        "Beta: auto-classification and rename training are still in progress. "
        "For reliability, pick the class manually and press Rename selected. "
        "Create folders and Distribute to folders are separate buttons."),
    'quick': (
        "Быстрое меню на Q: избранные операции, свойства и меню. Список "
        "настраивается в N-панели; подсказки горячих клавиш Bool Tool в Q "
        "скрыты, сами сочетания продолжают работать.",
        "Quick Q menu: favourite operators, properties and menus. Configure in "
        "the N-panel; Bool Tool shortcut hints are hidden in Q, the actual "
        "shortcuts still work."),
    'loc': (
        "Позиция активного объекта (X/Y/Z), как во вкладке «Элемент».",
        "Active object's location (X/Y/Z), like in the Item tab."),
    'rot': (
        "Поворот активного объекта с учётом выбранного режима вращения.",
        "Active object's rotation, respecting the current rotation mode."),
    'scale': (
        "Масштаб активного объекта (X/Y/Z).",
        "Active object's scale (X/Y/Z)."),
    'modifiers': (
        "Только три кнопки, без текстовых предупреждений и списков. «Применить "
        "модификаторы» и «Применить трансформации» подсвечиваются синим, когда "
        "есть что применить, и работают с каждым выделенным мешем по отдельности. "
        "«Пивот → центр масс» переносит начало координат каждого меша в центр "
        "масс его геометрии.",
        "Just three buttons, no text warnings or lists. Apply modifiers and Apply "
        "transforms light up blue when there is something to apply and work on "
        "each selected mesh individually. Pivot to center of mass moves each mesh "
        "origin to its own geometry center."),
}


def _info_exec(self, context):
    return {'FINISHED'}


_INFO_OPS = []
_INFO_OP_BY_ITEM = {}
for _iid, _ru, _en in _ITEM_DEFS:
    _hru, _hen = _ITEM_HINTS.get(_iid, ("", ""))
    _cls = type(
        "DRAFT_OT_info_%s" % _iid, (Operator,), {
            "__module__": __name__,
            "bl_idname": "draft.info_%s" % _iid,
            "bl_label": _en,
            "bl_description": _hru,
            "execute": _info_exec,
        })
    _INFO_OPS.append(_cls)
    _INFO_OP_BY_ITEM[_iid] = _cls


def _refresh_info_descriptions(prefs):
    for iid, cls in _INFO_OP_BY_ITEM.items():
        ru, en = _ITEM_HINTS.get(iid, ("", ""))
        try:
            cls.bl_description = _t(prefs, ru, en)
        except Exception:
            pass



def _layout_changed(self, context):
    try:
        for win in bpy.context.window_manager.windows:
            for area in win.screen.areas:
                area.tag_redraw()
    except Exception:
        pass


def _language_changed(self, context):
    try:
        for t in self.tabs:
            if t.name in ("Моя вкладка", "My tab"):
                t.name = _t_stored(self, "Моя вкладка", "My tab")
            elif t.name in ("Новая вкладка", "New tab"):
                t.name = _t_stored(self, "Новая вкладка", "New tab")
            elif t.name in ("Вкладки", "Tabs", "N-панель", "N-Panel"):
                t.name = _t_stored(self, "N-панель", "N-Panel")
    except Exception:
        pass
    _refresh_info_descriptions(self)
    _layout_changed(self, context)


class BrekkaTab(PropertyGroup):
    tab_id: StringProperty(default="tab1")
    name: StringProperty(default="Вкладка")
    visible: BoolProperty(default=True, update=_layout_changed)
    collapsed: BoolProperty(default=False, update=_layout_changed)


class BrekkaMoldClass(PropertyGroup):
    code: StringProperty(
        name="Префикс", default="NEW",
        description="Короткий код класса. С него начинается имя: MDL_..., FW_..., KOSTI_...")
    name: StringProperty(name="Название", default="Новый класс")
    letters: BoolProperty(
        name="Буквы", default=True,
        description="Добавлять в имя букву A/B/C. Нужно, когда в проекте несколько одинаковых частей: FW_A, FW_B. Для MDL обычно выключено")
    folder: BoolProperty(
        name="Папка", default=True,
        description="Создавать отдельную папку класса внутри папки проекта. Если выключено, объект останется в папке проекта")
    color: BoolProperty(
        name="Цвет папки", default=True,
        description="Красить папку класса в цвет модели. Если выключено, цвет папки можно задать вручную")
    visible: BoolProperty(
        name="Показывать", default=True,
        description="Скрыть класс из анализа и из ручных кнопок. Примеры при этом сохраняются")
    builtin: BoolProperty(name="Встроенный", default=False)
    order: IntProperty(default=0)


def _quick_use_q_changed(self, context):
    try:
        _quick_refresh_keymap()
    except Exception:
        pass


_QK_SLOT_ITEMS = [('0', "—", "Не показывать")] + [
    (str(i), str(i), "Слот %d" % i) for i in range(1, 13)]


def _qk_slot_changed(self, context):
    try:
        if self.slot == '0':
            return
        prefs = _prefs(context)
        for e in prefs.qk_items:
            if e.context == self.context and e.key == self.key:
                continue
            if e.context == self.context and e.slot == self.slot:
                e.slot = '0'
    except Exception:
        pass


class BrekkaQItem(PropertyGroup):
    context: StringProperty(default="mesh_edit")
    key: StringProperty(default="")
    original: StringProperty(default="")
    nickname: StringProperty(name="Ник", default="")
    slot: EnumProperty(name="Слот", items=_QK_SLOT_ITEMS, default='0',
                       update=_qk_slot_changed)
    order: IntProperty(default=0)
    visible: BoolProperty(default=True)


class BrekkaPreferences(AddonPreferences):
    bl_idname = __name__

    language: EnumProperty(
        name="Language",
        items=(('RU', "Русский", "Russian"),
               ('EN', "English", "English")),
        default='RU', update=_language_changed)

    tabs: CollectionProperty(type=BrekkaTab)
    hidden_tabs: StringProperty(default="")
    mold_classes: CollectionProperty(type=BrekkaMoldClass)
    mold_classes_ready: BoolProperty(default=False)
    quick_crease_added: BoolProperty(default=False)
    quick_reload_added: BoolProperty(default=False)
    area_keymap_healed: BoolProperty(default=False)
    extra_keymap_healed: BoolProperty(default=False)
    qk_items: CollectionProperty(type=BrekkaQItem)
    qk_second_col: BoolProperty(name="Вторая колонка", default=True)
    qk_ui_ctx: StringProperty(default="mesh_edit")

    item_hf_visible: BoolProperty(name="Пересборка", default=True, update=_layout_changed)
    item_hf_params: BoolProperty(name="Параметры", default=False, update=_layout_changed)
    item_hf_order: IntProperty(default=0, update=_layout_changed)
    item_hf_tab: StringProperty(name="Вкладка", default="tab1", update=_layout_changed)
    item_print3d_visible: BoolProperty(name="3D-Print", default=True, update=_layout_changed)
    item_print3d_params: BoolProperty(name="Параметры", default=False, update=_layout_changed)
    item_print3d_order: IntProperty(default=1, update=_layout_changed)
    item_print3d_tab: StringProperty(name="Вкладка", default="tab1", update=_layout_changed)
    item_remesh_visible: BoolProperty(name="Ремеш", default=True, update=_layout_changed)
    item_remesh_params: BoolProperty(name="Параметры", default=False, update=_layout_changed)
    item_remesh_order: IntProperty(default=2, update=_layout_changed)
    item_remesh_tab: StringProperty(name="Вкладка", default="tab1", update=_layout_changed)
    item_simplify_visible: BoolProperty(name="Упростить", default=True, update=_layout_changed)
    item_simplify_params: BoolProperty(name="Параметры", default=False, update=_layout_changed)
    item_simplify_order: IntProperty(default=3, update=_layout_changed)
    item_simplify_tab: StringProperty(name="Вкладка", default="tab1", update=_layout_changed)
    item_analysis_visible: BoolProperty(name="Анализ", default=True, update=_layout_changed)
    item_analysis_params: BoolProperty(name="Параметры", default=False, update=_layout_changed)
    item_analysis_order: IntProperty(default=4, update=_layout_changed)
    item_analysis_tab: StringProperty(name="Вкладка", default="tab1", update=_layout_changed)
    item_backing_visible: BoolProperty(name="Подложка", default=True, update=_layout_changed)
    item_backing_params: BoolProperty(name="Параметры", default=False, update=_layout_changed)
    item_backing_order: IntProperty(default=5, update=_layout_changed)
    item_backing_tab: StringProperty(name="Вкладка", default="tab1", update=_layout_changed)
    item_skirt_visible: BoolProperty(name="Юбка", default=True, update=_layout_changed)
    item_skirt_params: BoolProperty(name="Параметры", default=False, update=_layout_changed)
    item_skirt_order: IntProperty(default=6, update=_layout_changed)
    item_skirt_tab: StringProperty(name="Вкладка", default="tab1", update=_layout_changed)
    item_flat_visible: BoolProperty(name="Плоское дно", default=True, update=_layout_changed)
    item_flat_params: BoolProperty(name="Параметры", default=False, update=_layout_changed)
    item_flat_order: IntProperty(default=7, update=_layout_changed)
    item_flat_tab: StringProperty(name="Вкладка", default="tab1", update=_layout_changed)
    item_key_visible: BoolProperty(name="Ключ", default=True, update=_layout_changed)
    item_key_params: BoolProperty(name="Параметры", default=False, update=_layout_changed)
    item_key_order: IntProperty(default=8, update=_layout_changed)
    item_key_tab: StringProperty(name="Вкладка", default="tab1", update=_layout_changed)
    item_dimensions_visible: BoolProperty(name="Размеры", default=True, update=_layout_changed)
    item_dimensions_params: BoolProperty(name="Параметры", default=False, update=_layout_changed)
    item_dimensions_order: IntProperty(default=9, update=_layout_changed)
    item_dimensions_tab: StringProperty(name="Вкладка", default="tab1", update=_layout_changed)
    item_engrave_visible: BoolProperty(name="Лазерная гравировка", default=True, update=_layout_changed)
    item_engrave_params: BoolProperty(name="Параметры", default=False, update=_layout_changed)
    item_engrave_order: IntProperty(default=10, update=_layout_changed)
    item_engrave_tab: StringProperty(name="Вкладка", default="tab1", update=_layout_changed)
    item_colors_visible: BoolProperty(name="Цвета", default=True, update=_layout_changed)
    item_colors_params: BoolProperty(name="Параметры", default=False, update=_layout_changed)
    item_colors_order: IntProperty(default=11, update=_layout_changed)
    item_colors_tab: StringProperty(name="Вкладка", default="tab1", update=_layout_changed)
    item_tabs_visible: BoolProperty(name="Вкладки", default=True, update=_layout_changed)
    item_tabs_params: BoolProperty(name="Параметры", default=False, update=_layout_changed)
    item_tabs_order: IntProperty(default=12, update=_layout_changed)
    item_tabs_tab: StringProperty(name="Вкладка", default="tab1", update=_layout_changed)
    item_mold_visible: BoolProperty(name="Переименовать", default=True, update=_layout_changed)
    item_mold_params: BoolProperty(name="Параметры", default=False, update=_layout_changed)
    item_mold_order: IntProperty(default=13, update=_layout_changed)
    item_mold_tab: StringProperty(name="Вкладка", default="tab1", update=_layout_changed)
    item_quick_visible: BoolProperty(name="Q-меню", default=True, update=_layout_changed)
    item_quick_params: BoolProperty(name="Параметры", default=False, update=_layout_changed)
    item_quick_order: IntProperty(default=14, update=_layout_changed)
    item_quick_tab: StringProperty(name="Вкладка", default="tab1", update=_layout_changed)
    item_loc_visible: BoolProperty(name="Позиция", default=True, update=_layout_changed)
    item_loc_params: BoolProperty(name="Параметры", default=False, update=_layout_changed)
    item_loc_order: IntProperty(default=15, update=_layout_changed)
    item_loc_tab: StringProperty(name="Вкладка", default="tab1", update=_layout_changed)
    item_rot_visible: BoolProperty(name="Поворот", default=True, update=_layout_changed)
    item_rot_params: BoolProperty(name="Параметры", default=False, update=_layout_changed)
    item_rot_order: IntProperty(default=16, update=_layout_changed)
    item_rot_tab: StringProperty(name="Вкладка", default="tab1", update=_layout_changed)
    item_scale_visible: BoolProperty(name="Масштаб", default=True, update=_layout_changed)
    item_scale_params: BoolProperty(name="Параметры", default=False, update=_layout_changed)
    item_scale_order: IntProperty(default=17, update=_layout_changed)
    item_scale_tab: StringProperty(name="Вкладка", default="tab1", update=_layout_changed)
    item_modifiers_visible: BoolProperty(name="Модификаторы", default=True, update=_layout_changed)
    item_modifiers_params: BoolProperty(name="Параметры", default=False, update=_layout_changed)
    item_modifiers_order: IntProperty(default=18, update=_layout_changed)
    item_modifiers_tab: StringProperty(name="Вкладка", default="tab1", update=_layout_changed)
    item_hf_notitle: BoolProperty(name="Без названия", description="Скрыть заголовок блока в панели Brekhilda", default=False, update=_layout_changed)
    item_print3d_notitle: BoolProperty(name="Без названия", description="Скрыть заголовок блока в панели Brekhilda", default=False, update=_layout_changed)
    item_remesh_notitle: BoolProperty(name="Без названия", description="Скрыть заголовок блока в панели Brekhilda", default=False, update=_layout_changed)
    item_simplify_notitle: BoolProperty(name="Без названия", description="Скрыть заголовок блока в панели Brekhilda", default=False, update=_layout_changed)
    item_analysis_notitle: BoolProperty(name="Без названия", description="Скрыть заголовок блока в панели Brekhilda", default=False, update=_layout_changed)
    item_backing_notitle: BoolProperty(name="Без названия", description="Скрыть заголовок блока в панели Brekhilda", default=False, update=_layout_changed)
    item_skirt_notitle: BoolProperty(name="Без названия", description="Скрыть заголовок блока в панели Brekhilda", default=False, update=_layout_changed)
    item_flat_notitle: BoolProperty(name="Без названия", description="Скрыть заголовок блока в панели Brekhilda", default=False, update=_layout_changed)
    item_key_notitle: BoolProperty(name="Без названия", description="Скрыть заголовок блока в панели Brekhilda", default=False, update=_layout_changed)
    item_dimensions_notitle: BoolProperty(name="Без названия", description="Скрыть заголовок блока в панели Brekhilda", default=False, update=_layout_changed)
    item_engrave_notitle: BoolProperty(name="Без названия", description="Скрыть заголовок блока в панели Brekhilda", default=False, update=_layout_changed)
    item_colors_notitle: BoolProperty(name="Без названия", description="Скрыть заголовок блока в панели Brekhilda", default=False, update=_layout_changed)
    item_tabs_notitle: BoolProperty(name="Без названия", description="Скрыть заголовок блока в панели Brekhilda", default=False, update=_layout_changed)
    item_mold_notitle: BoolProperty(name="Без названия", description="Скрыть заголовок блока в панели Brekhilda", default=False, update=_layout_changed)
    item_quick_notitle: BoolProperty(name="Без названия", description="Скрыть заголовок блока в панели Brekhilda", default=False, update=_layout_changed)
    item_loc_notitle: BoolProperty(name="Без названия", description="Скрыть заголовок блока в панели Brekhilda", default=False, update=_layout_changed)
    item_rot_notitle: BoolProperty(name="Без названия", description="Скрыть заголовок блока в панели Brekhilda", default=False, update=_layout_changed)
    item_scale_notitle: BoolProperty(name="Без названия", description="Скрыть заголовок блока в панели Brekhilda", default=False, update=_layout_changed)
    item_modifiers_notitle: BoolProperty(name="Без названия", description="Скрыть заголовок блока в панели Brekhilda", default=False, update=_layout_changed)



class _FakeTab:
    def __init__(self, tid, name):
        self.tab_id = tid
        self.name = name
        self.visible = True
        self.collapsed = False


class _FallbackPrefs:
    pass


_FALLBACK = _FallbackPrefs()
_FALLBACK.language = 'RU'
_FALLBACK.tabs = [_FakeTab('tab1', "Моя вкладка")]
_FALLBACK.hidden_tabs = ""
_FALLBACK.mold_classes = []
_FALLBACK.mold_classes_ready = True
_FALLBACK.quick_crease_added = True
_FALLBACK.quick_reload_added = True
for _iid, _ru, _en in _ITEM_DEFS:
    setattr(_FALLBACK, "item_%s_visible" % _iid, True)
    setattr(_FALLBACK, "item_%s_tab" % _iid, 'tab1')
    setattr(_FALLBACK, "item_%s_params" % _iid, False)
    setattr(_FALLBACK, "item_%s_notitle" % _iid, False)


def _prefs(context):
    try:
        addon = context.preferences.addons.get(__name__)
        if addon is not None and addon.preferences is not None:
            return addon.preferences
    except Exception:
        pass
    return _FALLBACK


def _ensure_mold_classes(prefs):
    if prefs is None or prefs is _FALLBACK:
        return
    if getattr(prefs, "mold_classes_ready", False):
        return
    defaults = (
        ("MDL", "MDL", False, True, True),
        ("FW", "FW", True, True, True),
        ("BP", "BP", False, True, True),
        ("BOOL", "BOOL", True, True, True),
        ("PRT", "PRT", True, True, True),
        ("MFW", "mFW", True, True, True),
        ("BAK", "Бэкап", True, True, True),
    )
    for order, (code, name, letters, folder, color) in enumerate(defaults):
        c = prefs.mold_classes.add()
        c.code = code
        c.name = name
        c.letters = letters
        c.folder = folder
        c.color = color
        c.visible = True
        c.builtin = True
        c.order = order
    prefs.mold_classes_ready = True


def _ensure_tabs(prefs):
    if prefs is None or prefs is _FALLBACK:
        return
    try:
        _ensure_mold_classes(prefs)
        if len(prefs.tabs) == 0:
            t1 = prefs.tabs.add()
            t1.tab_id = "tab1"
            t1.name = _t_stored(prefs, "Моя вкладка", "My tab")
            t1.visible = True
            t1.collapsed = False
            for iid, _ru, _en in _ITEM_DEFS:
                setattr(prefs, "item_%s_tab" % iid, "tab1")
            t2 = prefs.tabs.add()
            t2.tab_id = "tab2"
            t2.name = _t_stored(prefs, "N-панель", "N-Panel")
            t2.visible = True
            t2.collapsed = True
            prefs.item_tabs_tab = "tab2"
        # Не пересоздавать вкладку N-панель, если пользователь её удалил.
        ids = {t.tab_id for t in prefs.tabs}
        first = prefs.tabs[0].tab_id if len(prefs.tabs) else "tab1"
        for iid, _ru, _en in _ITEM_DEFS:
            cur = getattr(prefs, "item_%s_tab" % iid, "")
            if cur not in ids:
                setattr(prefs, "item_%s_tab" % iid, first)
        # Убрать рудиментарную вкладку Q и перенести строку Q в N-панель.
        for i in range(len(prefs.tabs) - 1, -1, -1):
            t = prefs.tabs[i]
            nm = (t.name or "").strip().lower()
            if nm in ("q- меню", "q-меню", "q menu", "q-menu"):
                if getattr(prefs, "item_quick_tab", "") == t.tab_id:
                    target = prefs.tabs[1].tab_id if len(prefs.tabs) > 1 else (
                        prefs.tabs[0].tab_id if len(prefs.tabs) else "tab1")
                    prefs.item_quick_tab = target
                prefs.tabs.remove(i)
    except Exception:
        pass


def _ensure_engrave_settings():
    for sc in bpy.data.scenes:
        s = getattr(sc, "draft_fix", None)
        if s is None:
            continue
        try:
            if getattr(s, "engrave_mode", "") not in ("TWO", "ONE"):
                s.engrave_mode = "TWO"
            if getattr(s, "engrave_side", "") not in ("OUTSIDE", "INSIDE"):
                s.engrave_side = "OUTSIDE"
            if getattr(s, "engrave_font", "") not in (
                    "MONTSERRAT", "POIRET", "THIN"):
                s.engrave_font = "MONTSERRAT"
        except Exception:
            pass


def _init_layout():
    try:
        # Keyconfigs загружаются уже после register(), поэтому старую битую
        # карту Sculpt лечим здесь, на первом отложенном тике.
        _heal_sculpt_keymap()
        addon = bpy.context.preferences.addons.get(__name__)
        if addon is not None and addon.preferences is not None:
            _ensure_tabs(addon.preferences)
            _refresh_info_descriptions(addon.preferences)
            _ensure_engrave_settings()
            _heal_area_keymap(addon.preferences)
            _heal_extra_keymap(addon.preferences)
        for sc in bpy.data.scenes:
            _migrate_dim_text_default(sc)
        # Однократно применяем скрытые вкладки при загрузке/старте.
        # Постоянного таймера и периодической перерисовки здесь больше нет.
        _restore_hidden()
        for win in bpy.context.window_manager.windows:
            for area in win.screen.areas:
                area.tag_redraw()
    except Exception:
        pass
    return None


def _t(prefs, ru, en):
    if getattr(prefs, "language", 'RU') == 'EN':
        return en + "\u200b"
    return ru


def _item_ui_name(prefs, iid, ru, en):
    name = _t(prefs, ru, en)
    if iid in _BETA_ITEMS:
        return name + " (Beta)"
    return name


def _t_stored(prefs, ru, en):
    return en if getattr(prefs, "language", 'RU') == 'EN' else ru


def _tab_title(prefs, tab):
    name = tab.name
    for ru, en in (("Моя вкладка", "My tab"),
                   ("Новая вкладка", "New tab"),
                   ("Вкладки", "Tabs"),
                   ("N-панель", "N-Panel")):
        if name in (ru, en):
            return _t(prefs, ru, en)
    return name


def _side_buttons(row, s, prop, target, prefs):
    for side, ru, en in (('N', "С", "N"), ('S', "Ю", "S"),
                         ('E', "В", "E"), ('W', "З", "W")):
        op = row.operator("draft.label_side", text=_t(prefs, ru, en),
                          depress=(getattr(s, prop) == side))
        op.side = side
        op.target = target


def _draw_cutters(box, s, prefs):
    row = box.row(align=True)
    row.scale_y = 1.5
    for kind, ru, en, opname in (
            ('BALL', "Шар", "Ball", "draft.cutter_ball"),
            ('FLAT', "Плоск", "Flat", "draft.cutter_flat"),
            ('TAPER', "Конус", "Taper", "draft.cutter_taper"),
            ('V', "V", "V", "draft.cutter_v")):
        row.operator(opname, text=_t(prefs, ru, en),
                     depress=(s.cutter_type == kind))
    row.prop(s, "analysis_diameter", text="Ø", slider=True)


def _draw_hf(box, s, context, params, prefs):
    if params:
        col = box.column(align=True)
        col.prop(s, "wall_angle", text=_t(prefs, "Угол стены", "Wall angle"))
        col.prop(s, "hf_resolution", text=_t(prefs, "Шаг сетки", "Grid step"))
        col.prop(s, "hf_smooth_iters", text=_t(prefs, "Сглаживание кромки", "Edge smoothing"))
        col.prop(s, "hf_keep_original", text=_t(prefs, "Оставить оригинал", "Keep original"))
    row = box.row()
    row.scale_y = 1.5
    row.operator("draft.heightfield", text=_t(prefs, "Пересобрать", "Rebuild"),
                 depress=True)


def _print3d_scale_warning(obj):
    """Вернуть текст предупреждения, если масштаб/габариты модели подозрительны."""
    if obj is None or getattr(obj, "type", None) != 'MESH':
        return ""
    try:
        dims = [float(v) for v in obj.dimensions]
        scale = [float(v) for v in obj.scale]
    except Exception:
        return ""
    if any(abs(v - 1.0) > 1e-4 for v in scale):
        return (_t(None, "Масштаб не применён (%.2f×%.2f×%.2f). "
                         "Примените Ctrl+A → Scale.",
                   "Scale not applied (%.2f×%.2f×%.2f). "
                   "Apply Ctrl+A → Scale.") % (scale[0], scale[1], scale[2]))
    positive = [d for d in dims if d > 1e-9]
    if not positive:
        return ""
    mx = max(positive)
    mn = min(positive)
    if mx > 0.5:
        return (_t(None, "Габариты %.2f×%.2f×%.2f м — слишком крупно для печати. "
                         "Проверьте масштаб/единицы.",
                   "Size %.2f×%.2f×%.2f m is too large for printing. "
                   "Check scale/units.") % (dims[0], dims[1], dims[2]))
    if mn < 0.002:
        return (_t(None, "Габариты %.3f×%.3f×%.3f м — слишком мелко. "
                         "Проверьте масштаб/единицы.",
                   "Size %.3f×%.3f×%.3f m is too small. "
                   "Check scale/units.") % (dims[0], dims[1], dims[2]))
    return ""


class DRAFT_OT_print3d_hollow(Operator):
    bl_idname = "draft.print3d_hollow"
    bl_label = "Поднутрение"
    bl_description = ("Открыть штатный диалог Hollow (значения по умолчанию "
                      "Blender). Hollow — неразрушающий модификатор: чтобы "
                      "изменить сам меш, нажмите «Применить»")
    bl_options = {'REGISTER', 'UNDO'}

    def _check(self, context):
        obj = _mesh_target(self, context)
        if obj is None:
            return None
        warn = _print3d_scale_warning(obj)
        if warn:
            # Одноразовое предупреждение при нажатии, без постоянной
            # аннотации в N-панели. Не блокирует диалог.
            self.report({'WARNING'}, warn)
        return obj

    def invoke(self, context, event):
        if self._check(context) is None:
            return {'CANCELLED'}
        try:
            # Без offset/voxel_size — Blender показывает свои значения
            # по умолчанию (1.0 м / 1.0 м), как штатный оператор.
            return bpy.ops.mesh.print3d_hollow('INVOKE_DEFAULT')
        except Exception as ex:
            self.report({'ERROR'}, str(ex))
            return {'CANCELLED'}

    def execute(self, context):
        if self._check(context) is None:
            return {'CANCELLED'}
        try:
            result = bpy.ops.mesh.print3d_hollow('EXEC_DEFAULT')
            if result == {'FINISHED'}:
                self.report({'INFO'},
                            "Hollow создан модификатором — нажмите «Применить» "
                            "в модификаторах, чтобы изменить меш")
            return result
        except Exception as ex:
            self.report({'ERROR'}, str(ex))
            return {'CANCELLED'}


def _draw_print3d(box, s, context, params, prefs):
    if 'print3d_hollow' in dir(bpy.ops.mesh):
        col = box.column(align=True)
        col.operator("draft.print3d_hollow", text=_t(prefs, "Поднутрение", "Hollow"))
        col.operator("mesh.print3d_clean_non_manifold",
                     text=_t(prefs, "Сделать развёртываемой", "Make manifold"))
    else:
        box.label(text=_t(prefs, "Включите аддон 3D-Print", "Enable 3D-Print add-on"))


def _draw_remesh(box, s, context, params, prefs):
    if params:
        row = box.row(align=True)
        row.prop(s, "remesh_target", text=_t(prefs, "Цель, млн", "Target, M"))
        row.operator("draft.remesh_target", text=_t(prefs, "Ремеш", "Remesh"))
    else:
        box.operator("draft.remesh_target", text=_t(prefs, "Ремеш", "Remesh"))


def _draw_simplify(box, s, context, params, prefs):
    if params:
        row = box.row(align=True)
        row.prop(s, "simplify_target", text=_t(prefs, "До, млн", "To, M"))
        row.operator("draft.simplify", text=_t(prefs, "Упростить", "Simplify"))
    else:
        box.operator("draft.simplify", text=_t(prefs, "Упростить", "Simplify"))


def _draw_analysis(box, s, context, params, prefs):
    row = box.row()
    row.scale_y = 1.6
    row.operator("draft.analyze", text=_t(prefs, "Анализ", "Analyze"), depress=True)
    _draw_cutters(box, s, prefs)
    if params:
        if s.cutter_type == 'TAPER':
            box.prop(s, "taper_angle", text=_t(prefs, "Угол конуса", "Taper angle"))
        box.prop(s, "check_draft", text=_t(prefs, "Проверка уклона", "Draft check"))
        box.prop(s, "check_tool", text=_t(prefs, "Проверка фрезы", "Tool check"))
        box.prop(s, "analysis_auto", text=_t(prefs, "Автообновление", "Auto update"))
        obj = context.active_object
        if obj and obj.type == 'MESH' and \
                len(obj.data.polygons) > AUTO_MAX_FACES:
            box.label(text=_t(prefs, "Авто выключено: тяжёлая сетка",
                              "Auto off: heavy mesh"))
    row = box.row(align=True)
    row.operator("draft.analyze_hide", text=_t(prefs, "Скрыть", "Hide"))
    row.operator("draft.zoom_red", text=_t(prefs, "Найти", "Find"))
    row.operator("draft.smooth_red", text=_t(prefs, "Сгладить", "Smooth"))


def _draw_backing(box, s, context, params, prefs):
    if params:
        col = box.column(align=True)
        col.prop(s, "backing_offset", text=_t(prefs, "Отступ", "Offset"))
        col.prop(s, "backing_thickness", text=_t(prefs, "Толщина", "Thickness"))
        col.prop(s, "backing_bottom_th", text=_t(prefs, "Низ", "Bottom"))
        col.prop(s, "backing_bottom_inset", text=_t(prefs, "Уступ", "Inset"))
        col.prop(s, "backing_rim", text=_t(prefs, "Борт", "Rim"))
        box.separator()
    split = box.split(factor=0.42)
    split.prop(s, "backing_label", text="Extruder")
    _side_buttons(split.row(align=True), s, "side_extruder", 'extruder', prefs)
    split = box.split(factor=0.42)
    if bpy.app.version >= (5, 0, 0):
        split.prop(s, "backing_label_text", text="",
                   placeholder=_t(prefs, "введи слово", "enter word"))
    else:
        split.prop(s, "backing_label_text", text="")
    _side_buttons(split.row(align=True), s, "side_name", 'name', prefs)
    row = box.row(align=True)
    row.label(text=_t(prefs, "Щель", "Gap"))
    row.prop(s, "gap46", text="4.6")
    row.prop(s, "gap35", text="3.5")
    if params:
        box.prop(s, "label_margin", text=_t(prefs, "Отступ букв", "Label margin"))
        box.prop(s, "backing_label_extrude", text=_t(prefs, "Выступ", "Extrude"))
    row = box.row()
    row.scale_y = 1.3
    row.operator("draft.backing", text=_t(prefs, "Создать подложку", "Create backing"))


def _draw_skirt(box, s, context, params, prefs):
    row = box.row(align=True)
    row.operator("draft.skirt_grow", text=_t(prefs, "Наростить", "Grow"))
    row.operator("draft.skirt_rebuild", text=_t(prefs, "Пересчитать", "Rebuild"))
    box.operator("draft.outline", text=_t(prefs, "Контур площадки", "Platform outline"))
    if params:
        col = box.column(align=True)
        col.prop(s, "hf_base_extend", text=_t(prefs, "Удлинить дно", "Extend bottom"))
        row = col.row(align=True)
        row.label(text=_t(prefs, "Ступень", "Step"))
        row.prop(s, "platform_step", expand=True)
        col.prop(s, "platform_offset", text=_t(prefs, "Отступ", "Offset"))
        if s.platform_step == 'BOT':
            col.prop(s, "platform_inset", text=_t(prefs, "Уступ", "Inset"))
        col.prop(s, "outline_points", text=_t(prefs, "Точек", "Points"))


def _draw_flat(box, s, context, params, prefs):
    if params:
        box.prop(s, "flat_percent", text=_t(prefs, "Дно, %", "Bottom, %"),
                 slider=True)
    box.operator("draft.flatten_bottom", text=_t(prefs, "Плоское дно", "Flat bottom"))


def _draw_key(box, s, context, params, prefs):
    if params:
        col = box.column(align=True)
        col.prop(s, "key_offset", text=_t(prefs, "Отступ, мм", "Offset, mm"))
        col.prop(s, "key_height", text=_t(prefs, "Толщина, мм", "Thickness, mm"))
        col.prop(s, "key_overlap", text=_t(prefs, "Внутрь, мм", "Into model, mm"))
        col.prop(s, "key_ring_off", text=_t(prefs, "Кольцо, мм", "Ring, mm"))
        col.prop(s, "key_bridge", text=_t(prefs, "Мостик, мм", "Bridge, mm"))
    box.operator("draft.make_key", text=_t(prefs, "Создать ключ", "Create key"))
    box.operator("draft.loop_curves", text=_t(prefs, "Кривые по петлям", "Loop curves"))


def _draw_dimensions(box, s, context, params, prefs):
    if params:
        box.prop(s, "dim_text_size", text=_t(prefs, "Размер текста", "Text size"))
        box.prop(s, "dim_ignore_key",
                 text=_t(prefs, "Игнорировать ключ", "Ignore key"))
        if s.dim_volumes:
            box.prop(s, "dim_wax_density",
                     text=_t(prefs, "Плотность воска, г/мл", "Wax density, g/ml"))
            box.prop(s, "dim_gypsum_density",
                     text=_t(prefs, "Плотность гипса, г/мл", "Gypsum density, g/ml"))
            box.prop(s, "dim_gypsum_percent",
                     text=_t(prefs, "Гипс, % смеси", "Gypsum, % mix"))
            box.prop(s, "dim_water_percent",
                     text=_t(prefs, "Вода, % смеси", "Water, % mix"))
    box.prop(s, "dim_volumes",
             text=_t(prefs, "Объём, воск и гипс", "Volume, wax and gypsum"))
    box.operator("draft.dimensions", text=_t(prefs, "Подписать размеры", "Add dimensions"))


def _draw_engrave(box, s, context, params, prefs):
    if params:
        box.prop(s, "engrave_text", text=_t(prefs, "Текст", "Text"))
        row = box.row(align=True)
        op = row.operator("draft.engrave_mode",
                          text=_t(prefs, "Между линиями", "Between lines"),
                          depress=(s.engrave_mode == 'TWO'))
        op.mode = 'TWO'
        op = row.operator("draft.engrave_mode",
                          text=_t(prefs, "Вдоль линии (Beta)", "Along line (Beta)"),
                          depress=(s.engrave_mode == 'ONE'))
        op.mode = 'ONE'
        box.menu("DRAFT_MT_engrave_fonts",
                 text=_font_label(prefs, s.engrave_font))
        box.prop(s, "engrave_kern", text=_t(prefs, "Кернинг", "Kerning"),
                 slider=True)
        if s.engrave_mode == 'ONE':
            box.prop(s, "engrave_shift",
                     text=_t(prefs, "Сдвиг вдоль линии",
                             "Shift along line"), slider=True)
            row = box.row(align=True)
            op = row.operator("draft.engrave_side",
                              text=_t(prefs, "Снаружи", "Outside"),
                              depress=(s.engrave_side == 'OUTSIDE'))
            op.side = 'OUTSIDE'
            op = row.operator("draft.engrave_side",
                              text=_t(prefs, "Внутри", "Inside"),
                              depress=(s.engrave_side == 'INSIDE'))
            op.side = 'INSIDE'
            box.prop(s, "engrave_size", text=_t(prefs, "Размер, мм", "Size, mm"))
            box.prop(s, "engrave_offset", text=_t(prefs, "Отступ, мм", "Offset, mm"))
    box.operator("draft.engrave", text=_t(prefs, "Гравировать", "Engrave"))


def _draw_colors(box, s, context, params, prefs):
    if any(_palette_key(it.color) not in _SWATCH_CACHE for it in s.palette):
        _schedule_swatches()
    row = box.row(align=True)
    for i, it in enumerate(s.palette):
        icon = _SWATCH_CACHE.get(_palette_key(it.color))
        if icon:
            op = row.operator("draft.set_color", text="", icon_value=icon)
        else:
            op = row.operator("draft.set_color", text="", icon='COLOR')
        op.index = i
    row.operator("draft.add_color", text="", icon='ADD')
    row.menu("DRAFT_MT_remove_color", text="", icon='REMOVE')
    box.operator("draft.clear_color", text=_t(prefs, "Сбросить цвет", "Clear color"))
    box.prop(s, "obj_alpha", text=_t(prefs, "Прозрачность", "Opacity"), slider=True)


def _draw_no_active_object(box, prefs):
    box.label(text=_t(prefs, "Нет активного объекта", "No active object"), icon='INFO')


def _draw_axis_fields(box, obj, prop_name, labels):
    row = box.row(align=True)
    for idx, label in enumerate(labels):
        row.prop(obj, prop_name, index=idx, text=label)


def _draw_loc(box, s, context, params, prefs):
    obj = getattr(context, "active_object", None)
    if obj is None or not hasattr(obj, "location"):
        _draw_no_active_object(box, prefs)
        return
    _draw_axis_fields(box, obj, "location", ("X", "Y", "Z"))


def _draw_rot(box, s, context, params, prefs):
    obj = getattr(context, "active_object", None)
    if obj is None or not hasattr(obj, "rotation_mode"):
        _draw_no_active_object(box, prefs)
        return
    mode = getattr(obj, "rotation_mode", 'XYZ')
    box.prop(obj, "rotation_mode", text="")
    if mode == 'QUATERNION':
        row = box.row(align=True)
        row.prop(obj, "rotation_quaternion", index=0, text="W")
        row.prop(obj, "rotation_quaternion", index=1, text="X")
        row = box.row(align=True)
        row.prop(obj, "rotation_quaternion", index=2, text="Y")
        row.prop(obj, "rotation_quaternion", index=3, text="Z")
    elif mode == 'AXIS_ANGLE':
        row = box.row(align=True)
        row.prop(obj, "rotation_axis_angle", index=0,
                 text=_t(prefs, "Угол", "Angle"))
        row.prop(obj, "rotation_axis_angle", index=1, text="X")
        row = box.row(align=True)
        row.prop(obj, "rotation_axis_angle", index=2, text="Y")
        row.prop(obj, "rotation_axis_angle", index=3, text="Z")
    else:
        _draw_axis_fields(box, obj, "rotation_euler", ("X", "Y", "Z"))


def _draw_scale(box, s, context, params, prefs):
    obj = getattr(context, "active_object", None)
    if obj is None or not hasattr(obj, "scale"):
        _draw_no_active_object(box, prefs)
        return
    _draw_axis_fields(box, obj, "scale", ("X", "Y", "Z"))


def _selected_mesh_objects(context):
    """Выделенные меши; если списка выделения нет — активный меш."""
    objects = []
    seen = set()
    for obj in list(getattr(context, "selected_objects", None) or []):
        if getattr(obj, "type", None) == 'MESH' and obj not in seen:
            seen.add(obj)
            objects.append(obj)
    if not objects:
        active = getattr(context, "active_object", None)
        if active is not None and getattr(active, "type", None) == 'MESH':
            objects.append(active)
    return objects


def _restore_object_selection(context, selected, active, mode):
    """Вернуть исходные выделение, активный объект и режим после пакетной операции."""
    try:
        bpy.ops.object.select_all(action='DESELECT')
    except Exception:
        pass
    for item in selected:
        try:
            item.select_set(True)
        except Exception:
            pass
    try:
        context.view_layer.objects.active = active
    except Exception:
        pass
    if mode != 'OBJECT':
        try:
            bpy.ops.object.mode_set(mode=mode)
        except Exception:
            pass


def _unapplied_transform_parts(obj):
    """Вернуть неприменённые трансформации объекта: 'scale' и/или 'rotation'.

    Положение (location) намеренно не считается: перенос объекта — это его
    размещение в сцене, а не недособранная трансформация. «Применить
    трансформации» меняет только поворот и масштаб, поэтому положение и
    выставленный пивот не сбрасываются.
    """
    parts = []
    try:
        if any(abs(float(value) - 1.0) > 1e-6 for value in obj.scale):
            parts.append("scale")
    except Exception:
        pass
    try:
        mode = getattr(obj, "rotation_mode", "XYZ")
        if mode == "QUATERNION":
            quat = obj.rotation_quaternion
            if (abs(abs(float(quat[0])) - 1.0) > 1e-6 or
                    any(abs(float(quat[i])) > 1e-6 for i in (1, 2, 3))):
                parts.append("rotation")
        elif mode == "AXIS_ANGLE":
            angle = float(obj.rotation_axis_angle[0])
            if abs(math.remainder(angle, 2.0 * math.pi)) > 1e-6:
                parts.append("rotation")
        else:
            if any(abs(math.remainder(float(value), 2.0 * math.pi)) > 1e-6
                   for value in obj.rotation_euler):
                parts.append("rotation")
    except Exception:
        pass
    return parts


def _transform_parts_text(parts, prefs):
    if "scale" in parts and "rotation" in parts:
        return _t(prefs, "масштаб и поворот", "scale and rotation")
    if "rotation" in parts:
        return _t(prefs, "поворот", "rotation")
    return _t(prefs, "масштаб", "scale")


def _draw_modifiers(box, s, context, params, prefs):
    targets = _selected_mesh_objects(context)
    mod_items = [(obj, modifier) for obj in targets for modifier in obj.modifiers]
    trans_items = []
    for obj in targets:
        parts = _unapplied_transform_parts(obj)
        if parts:
            trans_items.append((obj, parts))
    actions = box.column(align=True)
    apply_modifiers_row = actions.row(align=True)
    apply_modifiers_row.enabled = bool(mod_items)
    apply_modifiers_row.operator(
        "draft.apply_all_modifiers",
        text=_t(prefs, "Применить модификаторы", "Apply modifiers"),
        icon='MODIFIER',
        depress=bool(mod_items))
    apply_transforms_row = actions.row(align=True)
    apply_transforms_row.enabled = bool(trans_items)
    apply_transforms_row.operator(
        "draft.apply_transforms",
        text=_t(prefs, "Применить трансформации", "Apply transforms"),
        icon='ORIENTATION_GLOBAL',
        depress=bool(trans_items))
    pivot_row = actions.row(align=True)
    pivot_row.enabled = bool(targets)
    pivot_row.operator("draft.origin_to_mass",
                       text=_t(prefs, "Пивот → центр масс",
                               "Pivot → center of mass"),
                       icon='OBJECT_ORIGIN')


class DRAFT_OT_apply_all_modifiers(Operator):
    bl_idname = "draft.apply_all_modifiers"
    bl_label = "Применить модификаторы"
    bl_description = ("Применить все модификаторы выделенных мешей по порядку стека")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        targets = [obj for obj in _selected_mesh_objects(context) if len(obj.modifiers)]
        if not targets:
            self.report({'INFO'}, "Модификаторов нет — применять нечего")
            return {'CANCELLED'}
        sel_save = list(getattr(context, "selected_objects", None) or [])
        act_save = context.view_layer.objects.active
        mode = act_save.mode if act_save is not None else 'OBJECT'
        applied = 0
        total = 0
        errors = []
        try:
            if mode != 'OBJECT':
                bpy.ops.object.mode_set(mode='OBJECT')
            for obj in targets:
                names = [modifier.name for modifier in obj.modifiers]
                total += len(names)
                bpy.ops.object.select_all(action='DESELECT')
                obj.select_set(True)
                context.view_layer.objects.active = obj
                for name in names:
                    if name not in obj.modifiers:
                        continue
                    try:
                        result = bpy.ops.object.modifier_apply(modifier=name)
                    except Exception as ex:
                        errors.append("%s → «%s»: %s" % (obj.name, name, ex))
                        break
                    if 'FINISHED' not in result:
                        errors.append("%s → «%s»: оператор вернул %s"
                                      % (obj.name, name, sorted(result)))
                        break
                    applied += 1
        except Exception as ex:
            errors.append(str(ex))
        finally:
            _restore_object_selection(context, sel_save, act_save, mode)
        if errors:
            self.report({'ERROR'}, "Применено %d из %d. Ошибки: %s"
                        % (applied, total, "; ".join(errors[:2])))
            return {'FINISHED'} if applied else {'CANCELLED'}
        self.report({'INFO'}, "Применено модификаторов: %d" % applied)
        return {'FINISHED'}


class DRAFT_OT_apply_transforms(Operator):
    bl_idname = "draft.apply_transforms"
    bl_label = "Применить трансформации"
    bl_description = ("Применить поворот и масштаб каждого выделенного меша, "
                      "не сбрасывая его положение")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        targets = []
        for obj in _selected_mesh_objects(context):
            parts = _unapplied_transform_parts(obj)
            if parts:
                targets.append((obj, parts))
        if not targets:
            self.report({'INFO'}, "Неприменённых трансформаций нет")
            return {'CANCELLED'}
        sel_save = list(getattr(context, "selected_objects", None) or [])
        act_save = context.view_layer.objects.active
        mode = act_save.mode if act_save is not None else 'OBJECT'
        done = 0
        used_parts = set()
        errors = []
        try:
            if mode != 'OBJECT':
                bpy.ops.object.mode_set(mode='OBJECT')
            for obj, parts in targets:
                bpy.ops.object.select_all(action='DESELECT')
                obj.select_set(True)
                context.view_layer.objects.active = obj
                try:
                    result = bpy.ops.object.transform_apply(
                        location=False,
                        rotation=('rotation' in parts),
                        scale=('scale' in parts))
                except Exception as ex:
                    errors.append("%s: %s" % (obj.name, ex))
                    continue
                if 'FINISHED' not in result:
                    errors.append("%s: оператор вернул %s" % (obj.name, sorted(result)))
                    continue
                done += 1
                used_parts.update(parts)
        except Exception as ex:
            errors.append(str(ex))
        finally:
            _restore_object_selection(context, sel_save, act_save, mode)
        if errors:
            self.report({'ERROR'}, "Применено объектов: %d из %d. Ошибки: %s"
                        % (done, len(targets), "; ".join(errors[:2])))
            return {'FINISHED'} if done else {'CANCELLED'}
        if len(targets) == 1:
            message = "Применены трансформации: %s." % _transform_parts_text(
                targets[0][1], _prefs(context))
        else:
            message = "Применены трансформации: объектов — %d (%s)." % (
                done, _transform_parts_text(sorted(used_parts), _prefs(context)))
        self.report({'INFO'}, message)
        return {'FINISHED'}


class DRAFT_OT_origin_to_mass(Operator):
    bl_idname = "draft.origin_to_mass"
    bl_label = "Пивот → центр масс"
    bl_description = ("Перенести начало координат (пивот) каждого выделенного меша в центр "
                      "масс геометрии: сначала по объёму, при невозможности — по площади поверхности")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        targets = _selected_mesh_objects(context)
        if not targets:
            self.report({'ERROR'}, "Выделите меш-модель")
            return {'CANCELLED'}
        sel_save = list(getattr(context, "selected_objects", None) or [])
        act_save = context.view_layer.objects.active
        mode = act_save.mode if act_save is not None else 'OBJECT'
        done = 0
        used_labels = set()
        errors = []
        try:
            if mode != 'OBJECT':
                bpy.ops.object.mode_set(mode='OBJECT')
            for obj in targets:
                mesh = obj.data
                if not len(mesh.vertices) or not len(mesh.polygons):
                    errors.append("%s: нет геометрии для расчёта" % obj.name)
                    continue
                bpy.ops.object.select_all(action='DESELECT')
                obj.select_set(True)
                context.view_layer.objects.active = obj
                object_errors = []
                used = ""
                for kind, label in (
                        ('ORIGIN_CENTER_OF_VOLUME', "по объёму"),
                        ('ORIGIN_CENTER_OF_MASS', "по площади поверхности")):
                    try:
                        result = bpy.ops.object.origin_set(type=kind, center='MEDIAN')
                    except Exception as ex:
                        object_errors.append("%s: %s" % (label, ex))
                        continue
                    if 'FINISHED' not in result:
                        object_errors.append("%s: %s" % (label, sorted(result)))
                        continue
                    location = [float(value) for value in obj.location]
                    if not all(math.isfinite(value) for value in location):
                        object_errors.append("%s: получена нечисловая координата" % label)
                        continue
                    used = label
                    break
                if used:
                    done += 1
                    used_labels.add(used)
                else:
                    errors.append("%s: %s" % (
                        obj.name, "; ".join(object_errors) or "неизвестная ошибка"))
        except Exception as ex:
            errors.append(str(ex))
        finally:
            _restore_object_selection(context, sel_save, act_save, mode)
        if errors:
            self.report({'ERROR'}, "Пивот перенесён: объектов — %d из %d. Ошибки: %s"
                        % (done, len(targets), "; ".join(errors[:2])))
            return {'FINISHED'} if done else {'CANCELLED'}
        if done == 1 and len(targets) == 1:
            self.report({'INFO'}, "Пивот перенесён в центр масс (%s)."
                        % next(iter(used_labels)))
        else:
            self.report({'INFO'}, "Пивот перенесён в центр масс: объектов — %d." % done)
        return {'FINISHED'}


_HIDDEN_TABS = {}


_CATS_CACHE = {}
_CATS_TIME = 0.0


def _panel_cats(force=False):
    global _CATS_CACHE, _CATS_TIME
    now = time.time()
    if not force and _CATS_CACHE and now - _CATS_TIME < 1.5:
        return _CATS_CACHE
    cats = {}
    for cls in bpy.types.Panel.__subclasses__():
        try:
            if getattr(cls, "bl_space_type", "") != 'VIEW_3D':
                continue
            if getattr(cls, "bl_region_type", "") != 'UI':
                continue
            if not getattr(cls, "is_registered", False):
                continue
            if getattr(cls, "__module__", "").startswith(__name__):
                continue
            cat = getattr(cls, "bl_category", "")
            if not cat or cat in ("Item", "Brekhilda"):
                continue
            cats.setdefault(cat, []).append(cls)
        except Exception:
            pass
    for cat in _HIDDEN_TABS:
        cats.setdefault(cat, [])
    _CATS_CACHE = cats
    _CATS_TIME = now
    return cats


_CAT_PAIRS = (
    ("Item", "Элемент"),
    ("Tool", "Инструмент"),
    ("View", "Вид"),
    ("Animation", "Анимация"),
    ("Edit", "Правка"),
)


def _cat_label(prefs, cat):
    for en, ru in _CAT_PAIRS:
        if cat in (en, ru):
            return _t(prefs, ru, en)
    return cat


def _save_hidden(prefs):
    try:
        prefs.hidden_tabs = json.dumps(sorted(_HIDDEN_TABS.keys()))
    except Exception:
        pass


def _hide_tab(cat, prefs=None, persist=True):
    if not cat or cat in _HIDDEN_TABS:
        return
    classes = _panel_cats(force=True).get(cat, [])
    if not classes:
        return
    hidden = []
    for cls in classes:
        try:
            bpy.utils.unregister_class(cls)
            hidden.append(cls)
        except Exception:
            pass
    _HIDDEN_TABS[cat] = hidden
    try:
        global _CATS_TIME
        _CATS_TIME = 0.0
    except Exception:
        pass
    if persist and prefs is not None:
        _save_hidden(prefs)


def _show_tab(cat, prefs=None, persist=True):
    global _CATS_TIME
    _CATS_TIME = 0.0
    classes = _HIDDEN_TABS.pop(cat, [])
    for cls in classes:
        try:
            bpy.utils.register_class(cls)
        except Exception:
            pass
    if persist and prefs is not None:
        _save_hidden(prefs)


def _restore_hidden():
    try:
        addon = bpy.context.preferences.addons.get(__name__)
        if addon is None or addon.preferences is None:
            return None
        prefs = addon.preferences
        raw = prefs.hidden_tabs
        changed = False
        for cat in (json.loads(raw) if raw else []):
            cat = str(cat)
            was_hidden = cat in _HIDDEN_TABS
            _hide_tab(cat, prefs, persist=False)
            if not was_hidden and cat in _HIDDEN_TABS:
                changed = True
        # Раньше здесь каждые 1.5 с принудительно перерисовывались все окна —
        # на тяжёлой сцене это давало постоянные подлагивания. Теперь
        # перерисовываем только если реально что-то скрыли.
        if changed:
            for win in bpy.context.window_manager.windows:
                for area in win.screen.areas:
                    area.tag_redraw()
    except Exception:
        pass
    return None


def _restore_all_hidden():
    for cat in list(_HIDDEN_TABS.keys()):
        _show_tab(cat, None, persist=False)
    _HIDDEN_TABS.clear()


def _draw_tabs_item(box, s, context, params, prefs):
    cats = _panel_cats()
    if not cats:
        box.label(text=_t(prefs, "Нет вкладок", "No tabs"))
        return
    col = box.column(align=True)
    for cat in sorted(cats.keys()):
        is_hidden = cat in _HIDDEN_TABS
        op = col.operator("draft.toggle_tab", text=_cat_label(prefs, cat),
                          depress=not is_hidden)
        op.category = cat
    lock = col.row(align=True)
    lock.enabled = False
    lop = lock.operator(
        "draft.toggle_tab",
        text=_t(prefs, "Элемент (нельзя скрыть)", "Item (locked)"))
    lop.category = "Item"


class DRAFT_OT_toggle_tab(Operator):
    bl_idname = "draft.toggle_tab"
    bl_label = "Скрыть/показать вкладку"
    bl_description = "Скрыть или показать вкладку N-панели (в том числе чужого аддона)"

    category: StringProperty()

    def execute(self, context):
        prefs = _prefs(context)
        if self.category in _HIDDEN_TABS:
            _show_tab(self.category, prefs)
        else:
            _hide_tab(self.category, prefs)
        return {'FINISHED'}




def _draw_mold(box, s, context, params, prefs):
    try:
        _ensure_mold_classes(prefs)
    except Exception:
        pass
    ns = _MN
    if not ns:
        box.label(text=_t(prefs, "Переименовать не загружен", "Rename is not loaded"),
                  icon='ERROR')
        return
    try:
        model = ns.get("load_model")()
    except Exception:
        model = None
    if model is None:
        box.label(text=_t(prefs, "Модель не найдена", "Model missing"),
                  icon='ERROR')
        return

    scene = context.scene
    row = box.row(align=True)
    row.scale_y = 1.45
    txt = (_t(prefs, "Разметить и переименовать", "Classify & rename")
           if getattr(scene, "mn_auto_rename", True)
           else _t(prefs, "Разметить", "Classify"))
    op = row.operator("brekhilda.mn_classify_rules", text=txt)
    op.scope = 'VISIBLE'
    row = box.row(align=True)
    op = row.operator("brekhilda.mn_classify_rules",
                      text=_t(prefs, "Только выбранные", "Selected only"),
                      icon='RESTRICT_SELECT_OFF')
    op.scope = 'SELECTED'

    classes = [c for c in getattr(prefs, "mold_classes", []) if c.visible]
    if classes:
        box.separator()
        box.label(text=_t(prefs, "Класс вручную:", "Manual class:"), icon='HAND')
        row = box.row(align=True)
        for i, c in enumerate(classes):
            if i and i % 4 == 0:
                row = box.row(align=True)
            op = row.operator("brekhilda.mn_force_custom", text=c.code)
            op.code = c.code

    box.separator()
    row = box.row(align=True)
    op = row.operator("brekhilda.mn_rename",
                      text=_t(prefs, "Переименовать выбранные",
                              "Rename selected"))
    op.scope = 'SELECTED'
    row = box.row(align=True)
    row.operator("brekhilda.mn_create_folders",
                 text=_t(prefs, "Создать папки", "Create folders"))
    row.operator("brekhilda.mn_distribute_folders",
                 text=_t(prefs, "Распределить по папкам",
                         "Distribute to folders"))

    objs = [o for o in context.selected_objects
            if o.type == 'MESH' and o.get("mn_class")]
    for o in objs[:4]:
        box.label(text="%s  %4.0f%%  %s" % (
            str(o.get("mn_class")), float(o.get("mn_conf", 0.0)) * 100.0,
            o.name[:24]), icon='MESH_DATA')


class DRAFT_OT_mn_settings(Operator):
    bl_idname = "brekhilda.mn_settings"
    bl_label = "Настройки переименования"
    bl_description = "Открыть углублённые настройки переименования"
    bl_options = {'REGISTER'}

    def execute(self, context):
        bpy.ops.wm.call_panel(name="DRAFT_PT_mold_settings", keep_open=True)
        return {'FINISHED'}


class DRAFT_PT_mold_settings(Panel):
    bl_label = "Переименовать (Beta)"
    bl_idname = "DRAFT_PT_mold_settings"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'WINDOW'
    bl_ui_units_x = 32

    def draw(self, context):
        layout = self.layout
        prefs = _prefs(context)
        scene = context.scene
        ns = _MN
        if not ns:
            layout.label(text=_t(prefs, "Переименовать не загружен",
                                 "Rename is not loaded"), icon='ERROR')
            return
        try:
            model = ns.get("load_model")()
        except Exception:
            model = None
        if model is None:
            layout.label(text=_t(prefs, "Модель не найдена", "Model missing"),
                         icon='ERROR')
            return

        box = layout.box()
        box.label(text=_t(prefs, "Данные", "Data"), icon='INFO')
        row = box.row(align=True)
        row.label(text=_t(prefs, "Правил: ", "Rules: ") + str(MOLD_RULE_COUNT),
                  icon='NODETREE')
        try:
            extra = max(0, len(model["Xtrain"]) - int(model["n_train"]))
            row.label(text=_t(prefs, "Память: ", "Memory: ") + str(extra),
                      icon='BOOKMARKS')
        except Exception:
            pass
        try:
            nlog = ns["log_count"]()
            row.label(text=_t(prefs, "Журнал: ", "Log: ") + str(nlog),
                      icon='TEXT')
        except Exception:
            pass

        try:
            _ensure_mold_classes(prefs)
        except Exception:
            pass
        box = layout.box()
        box.label(text=_t(prefs, "Классы", "Classes"), icon='OUTLINER_COLLECTION')
        box.label(text=_t(prefs, "Глаз — скрыть класс, минус — удалить",
                          "Eye hides class, minus removes it"))
        try:
            import numpy as _np
            ytr = _np.asarray(model.get("ytrain", []), dtype=int)
            mclasses = list(model.get("classes", []))
            counts = {}
            for idx, code in enumerate(mclasses):
                counts[str(code)] = int((ytr == idx).sum())
        except Exception:
            counts = {}
        rule_counts = {"FW": 4, "PRT": 1, "MDL": 1, "BP": 1, "BOOL": 1}
        grid = box.grid_flow(row_major=True, columns=8,
                             even_columns=True, even_rows=True, align=True)
        grid.label(text=_t(prefs, "Префикс", "Prefix"))
        grid.label(text=_t(prefs, "Буквы", "Letters"))
        grid.label(text=_t(prefs, "Папка", "Folder"))
        grid.label(text=_t(prefs, "Цвет", "Color"))
        grid.operator("brekhilda.mn_examples_info",
                      text=_t(prefs, "Примеры", "Examples"), emboss=False)
        grid.operator("brekhilda.mn_rules_info",
                      text=_t(prefs, "Правила", "Rules"), emboss=False)
        grid.label(text=_t(prefs, "Удалить", "Delete"))
        grid.label(text=_t(prefs, "Показ", "Show"))
        for c in getattr(prefs, "mold_classes", []):
            grid.prop(c, "code", text="")
            grid.prop(c, "letters", text="")
            grid.prop(c, "folder", text="")
            grid.prop(c, "color", text="")
            grid.operator("brekhilda.mn_examples_info",
                          text=str(counts.get(c.code, 0)), emboss=False)
            grid.operator("brekhilda.mn_rules_info",
                          text=str(rule_counts.get(c.code, 0)), emboss=False)
            op = grid.operator("brekhilda.mn_remove_class", text="-")
            op.code = c.code
            op = grid.operator(
                "brekhilda.mn_toggle_class", text="",
                icon='HIDE_OFF' if c.visible else 'HIDE_ON',
                emboss=False)
            op.code = c.code

        box.operator("brekhilda.mn_add_class",
                     text=_t(prefs, "+ Класс", "+ Class"), icon='ADD')

        objs = [o for o in context.selected_objects
                if o.type == 'MESH' and o.get("mn_class")]
        if objs:
            counts = {}
            for o in objs:
                k = str(o.get("mn_class"))
                counts[k] = counts.get(k, 0) + 1
            box.label(text=_t(prefs, "Выделено: ", "Selected: ") +
                      ", ".join("%s:%d" % (k, v) for k, v in sorted(counts.items())))
            for o in objs[:6]:
                box.label(text="%s  %4.0f%%  %s" % (
                    str(o.get("mn_class")),
                    float(o.get("mn_conf", 0.0)) * 100.0,
                    o.name[:28]), icon='MESH_DATA')

        box = layout.box()
        box.label(text=_t(prefs, "Настройки имён", "Naming settings"), icon='SETTINGS')
        col = box.column(align=True)
        col.prop(scene, "mn_auto_rename",
                 text=_t(prefs, "Сразу переименовывать", "Auto rename"))
        col.prop(scene, "mn_use_existing",
                 text=_t(prefs, "Использовать имена объектов", "Use object names"))
        col.prop(scene, "mn_auto_color",
                 text=_t(prefs, "Красить папки под фигурку", "Color folders"))
        col.prop(scene, "mn_translit_folders",
                 text=_t(prefs, "Папки проектов транслитом", "Translit folders"))
        col.prop(scene, "mn_split_folders",
                 text=_t(prefs, "Подпапки по классам (FW, MDL…)",
                         "Class subfolders (FW, MDL…)"))

        row = box.row(align=True)
        for mode, ru, en in (("DOC", "По документу", "By document"),
                             ("KEEP", "По объекту", "By object")):
            op = row.operator("brekhilda.mn_set_naming",
                              text=_t(prefs, ru, en),
                              depress=(getattr(scene, "mn_naming", "DOC") == mode))
            op.mode = mode
        row.prop(scene, "mn_threshold",
                 text=_t(prefs, "Порог", "Threshold"), slider=True)

        box = layout.box()
        box.label(text=_t(prefs, "Действия", "Actions"), icon='TOOL_SETTINGS')
        row = box.row(align=True)
        row.operator("brekhilda.mn_learn_existing",
                     text=_t(prefs, "Обучить на имеющихся", "Learn existing"),
                     icon='BOOKMARKS')
        row.operator("brekhilda.mn_paint_folders",
                     text=_t(prefs, "Красить папки", "Paint folders"),
                     icon='COLOR')
        row = box.row(align=True)
        op = row.operator("brekhilda.mn_rename",
                          text=_t(prefs, "Переименовать выбранные", "Rename selected"))
        op.scope = 'SELECTED'
        op = row.operator("brekhilda.mn_rename",
                          text=_t(prefs, "Переименовать всё", "Rename all"))
        op.scope = 'ALL'
        row = box.row(align=True)
        row.operator("brekhilda.mn_undo_rename",
                     text=_t(prefs, "Отменить", "Undo"),
                     icon='LOOP_BACK')
        row.operator("brekhilda.mn_export_corrections",
                     text=_t(prefs, "Экспорт", "Export"),
                     icon='FILE_TICK')
        row.operator("brekhilda.mn_clear_marks",
                     text=_t(prefs, "Сбросить", "Clear"),
                     icon='X')


# ===========================================================================
#  Q-меню: пресеты, порядок, скрытие, складка и пометка рёбер
# ===========================================================================

_QUICK_ITEMS = (
    ("crease", "Складка на ребре", "Edge crease"),
    ("mark_sharp", "Пометка рёбер: Sharp", "Edge mark: Sharp"),
    ("mark_seam", "Пометка рёбер: Seam", "Edge mark: Seam"),
    ("bool_difference", "Difference", "Difference"),
    ("bool_union", "Union", "Union"),
    ("face_orientation", "Ориентация граней", "Face orientation"),
    ("statistics", "Отображать статистику", "Statistics"),
    ("stl_import", "Импорт STL", "STL import"),
    ("reload_scripts", "Перезагрузить скрипты", "Reload scripts"),
)
_QUICK_ITEM_IDS = tuple(x[0] for x in _QUICK_ITEMS)
_QUICK_DATA = {}
_QUICK_GUARD = False
_QUICK_KM = []
_QK_STD_DISABLED = []
_QK_GRAB_PTR = 0
_QK_EDIT = {}
_QK_INLINE = False
_QK_ROW_CTX = ""
_QK_ROW_KEY = ""
_QK_ROW_LABEL = ""
_QK_RED_X_B64 = "iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAYAAABzenr0AAAAwUlEQVR4nO2WSwrEMAxDEx2uh+7lUuhiFiW2JTsQGKJdWkV6/Zm2dnS0Wd06Ma5r/Ez3bfoiRTmINs3WmXIrB22zwBrVu8D6MTtoPXM21PLNcnsmzHspVT8igNlm6wrVcgqAhciU0wARRLb89bEA31I3VBhcUAGicHVqQgXwSjIjGxkA5StYDjCCEhUC1XJlTpQAhlNegUC13FqzEFhRXoHoSrFXnt2L1eWer/RH1MUhw/rRNguzg8wbzmhVztF/6wHUkYq1IRg7qgAAAABJRU5ErkJggg=="
_QK_PREVIEWS = None
_QK_RED_X_ID = 0


def _quick_path():
    try:
        base = bpy.utils.user_resource('CONFIG')
    except Exception:
        base = os.path.expanduser("~")
    return os.path.join(base, "Brekhilda_quick.json")


def _quick_default():
    all_ids = set(_QUICK_ITEM_IDS)
    specs = (
        ("Рабочий", all_ids),
        ("Складка и рёбра", {"crease", "mark_sharp", "mark_seam"}),
        ("3D-печать", {"bool_difference", "bool_union", "stl_import",
                       "face_orientation", "statistics", "crease"}),
        ("Мини", {"crease", "mark_sharp", "bool_difference", "bool_union"}),
    )
    presets = []
    for name, visible in specs:
        presets.append({"name": name, "items": [
            {"id": iid, "visible": iid in visible} for iid in _QUICK_ITEM_IDS]})
    return {"active": presets[0]["name"], "presets": presets}


def _quick_normalize(raw):
    presets = []
    if isinstance(raw, dict):
        for p in raw.get("presets", []):
            if not isinstance(p, dict):
                continue
            name = str(p.get("name") or "Пресет")
            items = []
            seen = set()
            for it in p.get("items", []):
                if not isinstance(it, dict):
                    continue
                iid = str(it.get("id", ""))
                if iid in _QUICK_ITEM_IDS and iid not in seen:
                    items.append({"id": iid, "visible": bool(it.get("visible", True))})
                    seen.add(iid)
            for iid in _QUICK_ITEM_IDS:
                if iid not in seen:
                    items.append({"id": iid, "visible": False})
            presets.append({"name": name, "items": items})
    if not presets:
        return _quick_default()
    active = str(raw.get("active") or "") if isinstance(raw, dict) else ""
    names = [p["name"] for p in presets]
    if active not in names:
        active = names[0]
    return {"active": active, "presets": presets}


def _quick_load():
    global _QUICK_DATA
    if _QUICK_DATA:
        return _QUICK_DATA
    raw = None
    try:
        p = _quick_path()
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                raw = json.load(f)
    except Exception:
        raw = None
    _QUICK_DATA = _quick_normalize(raw) if raw else _quick_default()
    return _QUICK_DATA


def _quick_save():
    try:
        data = _quick_load()
        p = _quick_path()
        d = os.path.dirname(p)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception as ex:
        print("Brekhilda quick save failed:", ex)


def _quick_presets():
    return _quick_load().get("presets", [])


def _quick_active():
    data = _quick_load()
    for p in data.get("presets", []):
        if p.get("name") == data.get("active"):
            return p
    presets = data.get("presets", [])
    if not presets:
        data.update(_quick_default())
        presets = data["presets"]
    data["active"] = presets[0]["name"]
    return presets[0]


def _quick_item_label(iid, prefs):
    for _iid, ru, en in _QUICK_ITEMS:
        if _iid == iid:
            return _t(prefs, ru, en)
    return iid


def _quick_unique_name(base):
    names = {p.get("name") for p in _quick_presets()}
    if base not in names:
        return base
    i = 2
    while "%s %d" % (base, i) in names:
        i += 1
    return "%s %d" % (base, i)


def _quick_redraw():
    try:
        for area in bpy.context.screen.areas:
            area.tag_redraw()
    except Exception:
        pass


class DRAFT_OT_quick_preset_add(Operator):
    bl_idname = "brekhilda.quick_preset_add"
    bl_label = "Новый пресет"
    bl_description = "Создать пресет на основе текущего"
    bl_options = {'REGISTER'}

    name: StringProperty(name="Название", default="Новый пресет")

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=260)

    def execute(self, context):
        data = _quick_load()
        active = _quick_active()
        name = _quick_unique_name((self.name or "Пресет").strip())
        data["presets"].append({"name": name, "items": [
            dict(x) for x in active.get("items", [])]})
        data["active"] = name
        _quick_save()
        _quick_redraw()
        self.report({'INFO'}, "Пресет создан: %s" % name)
        return {'FINISHED'}


class DRAFT_OT_quick_preset_duplicate(Operator):
    bl_idname = "brekhilda.quick_preset_duplicate"
    bl_label = "Дублировать пресет"
    bl_description = "Создать копию текущего пресета"
    bl_options = {'REGISTER'}

    def execute(self, context):
        data = _quick_load()
        active = _quick_active()
        name = _quick_unique_name(active["name"] + " копия")
        data["presets"].append({"name": name, "items": [
            dict(x) for x in active.get("items", [])]})
        data["active"] = name
        _quick_save()
        _quick_redraw()
        self.report({'INFO'}, "Пресет создан: %s" % name)
        return {'FINISHED'}


class DRAFT_OT_quick_preset_rename(Operator):
    bl_idname = "brekhilda.quick_preset_rename"
    bl_label = "Переименовать пресет"
    bl_description = "Переименовать текущий пресет"
    bl_options = {'REGISTER'}

    name: StringProperty(name="Название", default="")

    def invoke(self, context, event):
        active = _quick_active()
        self.name = active.get("name", "")
        return context.window_manager.invoke_props_dialog(self, width=260)

    def execute(self, context):
        data = _quick_load()
        active = _quick_active()
        name = (self.name or "").strip()
        if not name:
            return {'CANCELLED'}
        others = {p.get("name") for p in data["presets"] if p is not active}
        if name in others:
            self.report({'WARNING'}, "Такой пресет уже есть")
            return {'CANCELLED'}
        active["name"] = name
        data["active"] = name
        _quick_save()
        _quick_redraw()
        return {'FINISHED'}


class DRAFT_OT_quick_preset_delete(Operator):
    bl_idname = "brekhilda.quick_preset_delete"
    bl_label = "Удалить пресет"
    bl_description = "Удалить текущий пресет"
    bl_options = {'REGISTER'}

    def execute(self, context):
        data = _quick_load()
        active = _quick_active()
        if len(data["presets"]) <= 1:
            self.report({'WARNING'}, "Нельзя удалить единственный пресет")
            return {'CANCELLED'}
        data["presets"] = [p for p in data["presets"] if p is not active]
        data["active"] = data["presets"][0]["name"]
        _quick_save()
        _quick_redraw()
        return {'FINISHED'}


class DRAFT_OT_quick_preset_activate(Operator):
    bl_idname = "brekhilda.quick_preset_activate"
    bl_label = "Выбрать пресет"
    bl_description = "Сделать пресет активным для Q-меню"
    bl_options = {'REGISTER'}

    name: StringProperty(default="")

    def execute(self, context):
        data = _quick_load()
        names = [p.get("name") for p in data["presets"]]
        if self.name not in names:
            return {'CANCELLED'}
        data["active"] = self.name
        _quick_save()
        _quick_redraw()
        return {'FINISHED'}


class DRAFT_OT_quick_toggle_item(Operator):
    bl_idname = "brekhilda.quick_toggle_item"
    bl_label = "Скрыть/показать элемент"
    bl_description = "Скрыть элемент Q-меню или вернуть его"
    bl_options = {'REGISTER'}

    item_id: StringProperty(default="")

    def execute(self, context):
        active = _quick_active()
        for it in active.get("items", []):
            if it.get("id") == self.item_id:
                it["visible"] = not bool(it.get("visible", True))
                _quick_save()
                _quick_redraw()
                return {'FINISHED'}
        return {'CANCELLED'}


class DRAFT_OT_quick_move_item(Operator):
    bl_idname = "brekhilda.quick_move_item"
    bl_label = "Переместить элемент"
    bl_description = "Переместить элемент Q-меню вверх или вниз"
    bl_options = {'REGISTER'}

    item_id: StringProperty(default="")
    direction: IntProperty(default=-1)

    def execute(self, context):
        active = _quick_active()
        items = active.get("items", [])
        idx = None
        for i, it in enumerate(items):
            if it.get("id") == self.item_id:
                idx = i
                break
        if idx is None:
            return {'CANCELLED'}
        j = idx + (1 if self.direction > 0 else -1)
        if j < 0 or j >= len(items):
            return {'CANCELLED'}
        items[idx], items[j] = items[j], items[idx]
        _quick_save()
        _quick_redraw()
        return {'FINISHED'}


class DRAFT_OT_quick_open(Operator):
    bl_idname = "brekhilda.quick_open"
    bl_label = "Открыть Q-меню"
    bl_description = "Открыть быстрое меню"
    bl_options = {'REGISTER'}

    def execute(self, context):
        bpy.ops.wm.call_menu(name="BREKHILDA_MT_quick")
        return {'FINISHED'}


class DRAFT_OT_quick_settings(Operator):
    bl_idname = "brekhilda.quick_settings"
    bl_label = "Настройки Q-меню"
    bl_description = "Пресеты, порядок и скрытие элементов Q-меню"
    bl_options = {'REGISTER'}

    def execute(self, context):
        bpy.ops.wm.call_panel(name="DRAFT_PT_quick_settings", keep_open=True)
        return {'FINISHED'}


# --- рёбра: складка и пометка ------------------------------------------------

def _quick_active_mesh(context):
    obj = getattr(context, "active_object", None)
    if obj is not None and obj.type == 'MESH':
        return obj
    return None


def _quick_read_crease(context):
    obj = _quick_active_mesh(context)
    if obj is None:
        return None
    me = obj.data
    vals = []
    try:
        # Не строить bmesh и не перебирать все рёбра, если ничего не выделено.
        if int(getattr(me, "total_edge_sel", 0) or 0) <= 0:
            return None
    except Exception:
        pass
    try:
        if context.mode == 'EDIT_MESH':
            bm = bmesh.from_edit_mesh(me)
            layer = bm.edges.layers.float.get("crease_edge")
            if layer is not None:
                vals = [float(e[layer]) for e in bm.edges if e.select]
            bm.free()
        else:
            me.edge_creases_ensure()
            creases = me.edge_creases
            vals = [float(creases.data[i].value)
                    for i, e in enumerate(me.edges) if e.select]
    except Exception:
        vals = []
    if not vals:
        return None
    return sum(vals) / float(len(vals))


def _quick_write_crease(context, value):
    obj = _quick_active_mesh(context)
    if obj is None:
        return 0
    me = obj.data
    value = max(0.0, min(1.0, float(value)))
    count = 0
    try:
        if context.mode == 'EDIT_MESH':
            bm = bmesh.from_edit_mesh(me)
            layer = bm.edges.layers.float.get("crease_edge")
            if layer is None:
                layer = bm.edges.layers.float.new("crease_edge")
            for e in bm.edges:
                if e.select:
                    e[layer] = value
                    count += 1
            bmesh.update_edit_mesh(me)
            bm.free()
        else:
            me.edge_creases_ensure()
            creases = me.edge_creases
            for i, e in enumerate(me.edges):
                if e.select:
                    creases.data[i].value = value
                    count += 1
            me.update()
    except Exception:
        return 0
    return count


def _quick_sync_crease(context):
    global _QUICK_GUARD
    try:
        val = _quick_read_crease(context)
        if val is None:
            return
        _QUICK_GUARD = True
        try:
            context.scene.quick_crease = round(float(val), 4)
        finally:
            _QUICK_GUARD = False
    except Exception:
        _QUICK_GUARD = False


def _quick_crease_changed(self, context):
    global _QUICK_GUARD
    if _QUICK_GUARD:
        return
    try:
        _quick_write_crease(context, self.quick_crease)
    except Exception:
        pass


def _quick_apply_marks(context, kind, mark):
    obj = _quick_active_mesh(context)
    if obj is None:
        return 0
    me = obj.data
    count = 0
    try:
        if context.mode == 'EDIT_MESH':
            bm = bmesh.from_edit_mesh(me)
            for e in bm.edges:
                if not e.select:
                    continue
                if kind == 'SHARP':
                    e.smooth = not mark
                else:
                    e.seam = mark
                count += 1
            bmesh.update_edit_mesh(me)
            bm.free()
        else:
            for e in me.edges:
                if not e.select:
                    continue
                if kind == 'SHARP':
                    e.use_edge_sharp = mark
                else:
                    e.use_seam = mark
                count += 1
            me.update()
    except Exception:
        return 0
    return count


class DRAFT_OT_quick_edge_mark(Operator):
    bl_idname = "brekhilda.quick_edge_mark"
    bl_label = "Пометка рёбер"
    bl_description = "Пометить или снять пометку с выделенных рёбер"
    bl_options = {'REGISTER', 'UNDO'}

    kind: EnumProperty(
        name="Тип", default='SHARP',
        items=(('SHARP', "Sharp", "Sharp edges"),
               ('SEAM', "Seam", "UV seams")))
    state: EnumProperty(
        name="Состояние", default='MARK',
        items=(('MARK', "Пометить", "Mark"),
               ('CLEAR', "Снять", "Clear")))

    def execute(self, context):
        mark = self.state == 'MARK'
        n = _quick_apply_marks(context, self.kind, mark)
        if n == 0:
            self.report({'WARNING'}, "Нет выделенных рёбер")
            return {'CANCELLED'}
        self.report({'INFO'}, "Рёбер: %d" % n)
        return {'FINISHED'}


# --- само Q-меню -------------------------------------------------------------

def _qk_enum_identifier(rna_prop, value):
    """Преобразовать сохранённое в Избранном число enum в identifier.

    Blender хранит у enum-свойства значение пункта (item.value), а не его
    индекс. Для asset_library_type это критично: значение 3 — это ESSENTIALS,
    а третий элемент списка — уже ONLINE_ESSENTIALS. Раньше путались индексы
    и значения, из-за чего кисти из Избранного не активировались.
    """
    try:
        items = list(rna_prop.enum_items)
    except Exception:
        return value
    try:
        v = int(value)
    except Exception:
        return value
    for item in items:
        try:
            if int(getattr(item, "value", -999999)) == v:
                return item.identifier
        except Exception:
            continue
    if 0 <= v < len(items):
        return items[v].identifier
    return value


def _qk_set_op_props(op, props, rna_type=None):
    for k, v in (props or {}).items():
        try:
            rna_prop = None
            try:
                if rna_type is not None:
                    rna_prop = rna_type.properties.get(k)
                else:
                    rna_prop = op.rna_type.properties.get(k)
            except Exception:
                rna_prop = None
            if (rna_prop is not None and rna_prop.type == 'ENUM'
                    and isinstance(v, int)):
                v = _qk_enum_identifier(rna_prop, v)
            setattr(op, k, v)
        except Exception:
            pass


def _qk_call_std(item, context=None):
    try:
        pyid = _qk_py_op(item.get("op_id", ""))
        if not pyid:
            return False
        mod, name = pyid.split(".", 1)
        modops = getattr(bpy.ops, mod, None)
        if modops is None or not hasattr(modops, name):
            return False
        op = getattr(modops, name)
        rna_type = None
        try:
            rna_type = op.get_rna_type()
        except Exception:
            rna_type = None
        kwargs = {}
        for k, v in (item.get("props") or {}).items():
            rp = None
            try:
                rp = rna_type.properties.get(k) if rna_type is not None else None
            except Exception:
                rp = None
            if rp is not None and rp.type == 'ENUM' and isinstance(v, int):
                v = _qk_enum_identifier(rp, v)
            kwargs[k] = v
        op(**kwargs)
        return True
    except Exception:
        return False


class DRAFT_OT_qk_nick(Operator):
    bl_idname = "brekhilda.qk_nick"
    bl_label = "Ник кнопки"
    bl_description = "Короткое имя кнопки в Q-меню; пусто — оригинальное название"
    bl_options = {'REGISTER'}

    context_key: StringProperty(default="mesh_edit")
    item_key: StringProperty(default="")
    nickname: StringProperty(name="Ник", default="")

    def invoke(self, context, event):
        prefs = _prefs(context)
        for e in prefs.qk_items:
            if e.context == self.context_key and e.key == self.item_key:
                self.nickname = e.nickname
                break
        return context.window_manager.invoke_props_dialog(self, width=300)

    def execute(self, context):
        prefs = _prefs(context)
        for e in prefs.qk_items:
            if e.context == self.context_key and e.key == self.item_key:
                e.nickname = self.nickname.strip()
                _qk_save_userpref()
                _quick_redraw()
                return {'FINISHED'}
        return {'CANCELLED'}


class DRAFT_OT_qk_run(Operator):
    bl_idname = "brekhilda.qk_run"
    bl_label = "Выполнить кнопку Q"
    bl_description = "Выполнить выбранную кнопку Избранного"
    bl_options = {'REGISTER'}

    context_key: StringProperty(default="mesh_edit")
    item_key: StringProperty(default="")

    def execute(self, context):
        for x in _qk_collect(self.context_key):
            if x["key"] == self.item_key:
                _qk_call_std(x["std"], context)
                _quick_redraw()
                return {'FINISHED'}
        return {'CANCELLED'}


class DRAFT_OT_qk_bool_auto(Operator):
    """Обёртка для Bool Tool-операций в Q-меню.

    У исходных object.boolean_auto_union/difference есть привязка Shift Ctrl
    Numpad +/-. Blender автоматически рисует её рядом с кнопкой оператора.
    У этой обёртки привязки нет, поэтому подсказка клавиш не отображается,
    а действие выполняет тот же оператор Bool Tool.
    """

    bl_idname = "draft.qk_bool_auto"
    bl_label = "Boolean"
    bl_description = "Auto Boolean operation from the Q menu (Union / Difference)"
    bl_options = {'REGISTER'}

    mode: EnumProperty(
        items=(('UNION', "Union", "Auto Boolean Union"),
               ('DIFFERENCE', "Difference", "Auto Boolean Difference")),
        default='UNION')
    flip: BoolProperty(default=False)

    def _run(self, context, invoke):
        name = ("boolean_auto_union" if self.mode == 'UNION'
                else "boolean_auto_difference")
        op = getattr(bpy.ops.object, name, None)
        if op is None:
            self.report({'ERROR'}, "Bool Tool is not installed or disabled")
            return {'CANCELLED'}
        try:
            if invoke:
                return op('INVOKE_DEFAULT', flip=self.flip)
            return op(flip=self.flip)
        except Exception as ex:
            self.report({'ERROR'}, str(ex))
            return {'CANCELLED'}

    def invoke(self, context, event):
        if len(context.selected_objects) < 2:
            self.report({'WARNING'},
                        "Boolean operator needs at least two selected objects")
            return {'CANCELLED'}
        return self._run(context, True)

    def execute(self, context):
        return self._run(context, False)


def _qk_draw_item(layout, item, label, context, run_ctx=None, run_key=None):
    typ = item.get("type")
    try:
        if typ == 2:
            bool_wrap = _QK_BOOL_WRAP.get(item.get("op_id", ""))
            if bool_wrap:
                mode, name = bool_wrap
                if not hasattr(getattr(bpy.ops, "object", None), name):
                    return False
                op = layout.operator("draft.qk_bool_auto", text=label)
                op.mode = mode
                try:
                    props = item.get("props") or {}
                    if props.get("flip"):
                        op.flip = True
                except Exception:
                    pass
                return True
            pyid = _qk_py_op(item.get("op_id", ""))
            if not pyid:
                return False
            mod, name = pyid.split(".", 1)
            if not hasattr(getattr(bpy.ops, mod, None), name):
                return False
            op = layout.operator(pyid, text=label)
            rna_type = None
            try:
                rna_type = getattr(getattr(bpy.ops, mod), name).get_rna_type()
            except Exception:
                rna_type = None
            _qk_set_op_props(op, item.get("props"), rna_type)
            return True
        if typ == 4:
            target = _qk_prop_target(context, item.get("path", ""))
            if target is None:
                return False
            pid = item.get("prop_id", "")
            if not pid:
                return False
            if pid == "quick_crease":
                layout.prop(target, pid, text=label, slider=True, icon='BLANK1')
            else:
                layout.prop(target, pid, text=label, icon='BLANK1')
            return True
        if typ == 3:
            mt = item.get("mt", "")
            if mt:
                layout.menu(mt, text=label)
                return True
        if typ == 1:
            layout.separator()
            return True
    except Exception:
        pass
    return False


def _qk_draw_menu(layout, menu, context, cfg):
    hidden = set(cfg.get("hidden", []))
    labels = cfg.get("labels", {})
    seps = set(cfg.get("sep", []))
    pairs = cfg.get("pairs", [])
    tokens = []
    prev_sep = False
    for it in menu.get("items", []):
        key = it.get("key")
        typ = it.get("type")
        if typ == 1:
            if key not in hidden and not prev_sep:
                tokens.append(("sep", None, ""))
                prev_sep = True
            continue
        if key in hidden:
            continue
        if key in seps and not prev_sep:
            tokens.append(("sep", None, ""))
            prev_sep = True
        tokens.append(("item", it, labels.get(key, it.get("name", ""))))
        prev_sep = False
    pair_map = {}
    for p in pairs:
        if isinstance(p, list) and len(p) == 2:
            pair_map[p[0]] = p
            pair_map[p[1]] = p
    used = set()
    for kind, it, label in tokens:
        if kind == "sep":
            layout.separator()
            continue
        key = it.get("key")
        if key in used:
            continue
        group = pair_map.get(key)
        if group:
            members = [g for g in group if g not in hidden]
            present = []
            for g in members:
                tok = next((t for t in tokens
                            if t[0] == "item" and t[1].get("key") == g), None)
                if tok is not None:
                    present.append((g, tok))
            if len(present) == 2:
                row = layout.row(align=True)
                for g, tok in present:
                    _qk_draw_item(row, tok[1],
                                  labels.get(g, tok[1].get("name", "")), context)
                    used.add(g)
                continue
        _qk_draw_item(layout, it, label, context)
        used.add(key)


class BREKHILDA_MT_quick(Menu):
    bl_idname = "BREKHILDA_MT_quick"
    bl_label = "Избранное"

    def draw(self, context):
        layout = self.layout
        prefs = _prefs(context)
        try:
            _qk_sync_items()
        except Exception:
            pass
        try:
            _quick_sync_crease(context)
        except Exception:
            pass
        _qk_draw_slots(layout, context, prefs)



# --- настройки и пресеты -----------------------------------------------------

# --- чтение/перестановка стандартного Quick Favorites -----------------------

import ctypes as _qk_ctypes

_QK_OFFSET = None


class _QK_ListBase(_qk_ctypes.Structure):
    _fields_ = [("first", _qk_ctypes.c_void_p), ("last", _qk_ctypes.c_void_p)]


class _QK_Menu(_qk_ctypes.Structure):
    _fields_ = [
        ("next", _qk_ctypes.c_void_p), ("prev", _qk_ctypes.c_void_p),
        ("space_type", _qk_ctypes.c_int8), ("_pad0", _qk_ctypes.c_int8 * 7),
        ("context", _qk_ctypes.c_char * 64), ("items", _QK_ListBase),
    ]


class _QK_Item(_qk_ctypes.Structure):
    _fields_ = [
        ("next", _qk_ctypes.c_void_p), ("prev", _qk_ctypes.c_void_p),
        ("ui_name", _qk_ctypes.c_char * 64), ("type", _qk_ctypes.c_int8),
        ("_pad0", _qk_ctypes.c_int8 * 7),
    ]


class _QK_ItemOp(_qk_ctypes.Structure):
    _fields_ = [
        ("item", _QK_Item), ("op_idname", _qk_ctypes.c_char * 64),
        ("prop", _qk_ctypes.c_void_p), ("op_prop_enum", _qk_ctypes.c_char * 64),
        ("opcontext", _qk_ctypes.c_int8), ("_pad0", _qk_ctypes.c_int8 * 7),
    ]


class _QK_ItemMenu(_qk_ctypes.Structure):
    _fields_ = [("item", _QK_Item), ("mt_idname", _qk_ctypes.c_char * 64)]


class _QK_ItemProp(_qk_ctypes.Structure):
    _fields_ = [
        ("item", _QK_Item), ("context_data_path", _qk_ctypes.c_char * 256),
        ("prop_id", _qk_ctypes.c_char * 64), ("prop_index", _qk_ctypes.c_int),
        ("_pad0", _qk_ctypes.c_int8 * 4),
    ]


_QK_OP_NAMES = {
    "TRANSFORM_OT_edge_crease": "Складка на ребре",
    "MESH_OT_mark_seam": "Пометка шва",
    "MESH_OT_mark_sharp": "Пометка острых рёбер",
    "MESH_OT_looptools_relax": "Расслабить",
    "SCRIPT_OT_reload": "Перезагрузить скрипты",
    "OBJECT_OT_boolean_auto_difference": "Difference",
    "OBJECT_OT_boolean_auto_union": "Union",
    "WM_OT_stl_export": "Экспорт STL",
    "WM_OT_stl_import": "Импорт STL",
}
# В Q-меню Bool Tool-операции показывали свои горячие клавиши
# (Shift Ctrl Numpad +/-). Для них рисуем обёртку без привязки к keymap:
# подсказка клавиш исчезает, а само действие остаётся тем же.
_QK_BOOL_WRAP = {
    "OBJECT_OT_boolean_auto_union": ("UNION", "boolean_auto_union"),
    "OBJECT_OT_boolean_auto_difference": ("DIFFERENCE", "boolean_auto_difference"),
}
_QK_PROP_NAMES = {
    "show_stats": "Статистика",
    "show_face_orientation": "Ориентация граней",
    "show_extra_edge_length": "Длина ребра",
    "quick_crease": "Складка",
}
# Короткие подписи для свойств, которые Blender сам добавляет в Избранное
# с сырым путём (scene.tool_settings.use_snap и т.п.). Это только отображение:
# в Quick Favorites и в qk_items ничего не переименовывается.
_QK_PRETTY = {
    "use_proportional_edit": "Пропорц.",
    "use_proportional_edit_objects": "Пропорц. (объекты)",
    "show_extra_edge_length": "Длина ребра",
    "show_face_orientation": "Ориентация граней",
    "show_stats": "Статистика",
    "quick_crease": "Складка",
    "use_snap": "Привязка",
}
_QK_CTX_NAMES = {
    "mesh_edit": "Редактирование",
    "objectmode": "Объект",
    "sculpt_mode": "Скульптура",
    "edit_armature": "Арматура",
    "pose_mode": "Поза",
}
_QK_SPACE_NAMES = {1: "3D-окно", 21: "Верхняя панель", 4: "Свойства"}


def _qk_readable(addr, size=1):
    if not addr:
        return False
    if not hasattr(_qk_ctypes, "windll"):
        return True
    try:
        from ctypes import wintypes
        class _MBI(_qk_ctypes.Structure):
            _fields_ = [("BaseAddress", _qk_ctypes.c_void_p),
                        ("AllocationBase", _qk_ctypes.c_void_p),
                        ("AllocationProtect", wintypes.DWORD),
                        ("PartitionId", wintypes.WORD),
                        ("RegionSize", _qk_ctypes.c_size_t),
                        ("State", wintypes.DWORD),
                        ("Protect", wintypes.DWORD),
                        ("Type", wintypes.DWORD)]
        k32 = _qk_ctypes.windll.kernel32
        k32.VirtualQuery.argtypes = [_qk_ctypes.c_void_p, _qk_ctypes.POINTER(_MBI), _qk_ctypes.c_size_t]
        k32.VirtualQuery.restype = _qk_ctypes.c_size_t
        mbi = _MBI()
        if not k32.VirtualQuery(_qk_ctypes.c_void_p(addr), _qk_ctypes.byref(mbi), _qk_ctypes.sizeof(mbi)):
            return False
        if mbi.State != 0x1000 or (mbi.Protect & 0x100) or (mbi.Protect & 0x01):
            return False
        return addr >= mbi.BaseAddress and addr + size <= mbi.BaseAddress + mbi.RegionSize
    except Exception:
        return False


def _qk_validate(lb):
    try:
        if not lb.first or not lb.last:
            return False
        node = lb.first
        n = 0
        while node and n < 30:
            if not _qk_readable(node, 100):
                return False
            um = _QK_Menu.from_address(node)
            if not (1 <= um.space_type <= 64):
                return False
            ctx = bytes(um.context).split(b"\0")[0]
            if not ctx or not all(32 <= c < 127 for c in ctx):
                return False
            if not _qk_readable(um.items.first, 100):
                return False
            if node == lb.last:
                return True
            node = um.next
            n += 1
        return False
    except Exception:
        return False


def _qk_scan():
    if os.name != "nt":
        return None
    try:
        addr = bpy.context.preferences.as_pointer()
        for off in range(8000, 14000, 8):
            lb = _QK_ListBase.from_address(addr + off)
            if not lb.first or not lb.last:
                continue
            if _qk_validate(lb):
                return off
    except Exception:
        pass
    return None


def _qk_offset():
    global _QK_OFFSET
    if _QK_OFFSET is not None:
        return _QK_OFFSET
    ver = (bpy.app.version[0], bpy.app.version[1])
    known = {(4, 5): 10032, (5, 0): 10032, (5, 1): 10032, (5, 3): 10800}
    if ver in known:
        _QK_OFFSET = known[ver]
        return _QK_OFFSET
    _QK_OFFSET = _qk_scan()
    return _QK_OFFSET


class _QK_IDPropData(_qk_ctypes.Structure):
    _fields_ = [("pointer", _qk_ctypes.c_void_p), ("group", _QK_ListBase),
                ("children_map", _qk_ctypes.c_void_p),
                ("val", _qk_ctypes.c_int), ("val2", _qk_ctypes.c_int)]


class _QK_IDProp(_qk_ctypes.Structure):
    _fields_ = [("next", _qk_ctypes.c_void_p), ("prev", _qk_ctypes.c_void_p),
                ("type", _qk_ctypes.c_int8), ("subtype", _qk_ctypes.c_int8),
                ("flag", _qk_ctypes.c_int16), ("name", _qk_ctypes.c_char * 64),
                ("_pad0", _qk_ctypes.c_int8 * 4), ("data", _QK_IDPropData),
                ("len", _qk_ctypes.c_int), ("totallen", _qk_ctypes.c_int),
                ("ui_data", _qk_ctypes.c_void_p)]


def _qk_idprop_value(prop_ptr):
    try:
        p = _QK_IDProp.from_address(prop_ptr)
        if p.type == 1:
            return int(p.data.val)
        if p.type == 10:
            return bool(p.data.val)
        if p.type == 2:
            return _qk_ctypes.c_float.from_buffer_copy(
                _qk_ctypes.c_int(p.data.val)).value
        if p.type == 0:
            return _qk_ctypes.string_at(p.data.pointer).decode("utf-8", "replace")
    except Exception:
        pass
    return None


def _qk_op_props(prop_ptr):
    out = {}
    try:
        if not prop_ptr:
            return out
        root = _QK_IDProp.from_address(prop_ptr)
        child_ptr = root.data.group.first
        while child_ptr:
            child = _QK_IDProp.from_address(child_ptr)
            name = bytes(child.name).split(b"\0")[0].decode("utf-8", "replace")
            val = _qk_idprop_value(child_ptr)
            if name:
                out[name] = val
            child_ptr = child.next
    except Exception:
        pass
    return out


def _qk_item_name(ptr, base):
    try:
        name = bytes(base.ui_name).split(b"\0")[0].decode("utf-8", "replace")
    except Exception:
        name = ""
    if name:
        return name
    if base.type == 2:
        op = _QK_ItemOp.from_address(ptr)
        oid = bytes(op.op_idname).split(b"\0")[0].decode("ascii", "replace")
        return _QK_OP_NAMES.get(oid, oid or "оператор")
    if base.type == 3:
        mt = _QK_ItemMenu.from_address(ptr)
        mid = bytes(mt.mt_idname).split(b"\0")[0].decode("ascii", "replace")
        return mid or "меню"
    if base.type == 4:
        pr = _QK_ItemProp.from_address(ptr)
        pid = bytes(pr.prop_id).split(b"\0")[0].decode("ascii", "replace")
        path = bytes(pr.context_data_path).split(b"\0")[0].decode("ascii", "replace")
        if pid == "quick_crease":
            return "Складка"
        return _QK_PROP_NAMES.get(pid, "%s.%s" % (path, pid) if path else pid or "свойство")
    if base.type == 1:
        return "—"
    return "?"


def _qk_py_op(op_idname):
    if "_OT_" in op_idname:
        mod, name = op_idname.split("_OT_", 1)
        return mod.lower() + "." + name
    return ""


def _qk_op_display(op_idname, fallback=""):
    try:
        pyid = _qk_py_op(op_idname)
        if not pyid:
            return fallback
        mod, name = pyid.split(".", 1)
        op = getattr(getattr(bpy.ops, mod, None), name, None)
        if op is None:
            return fallback
        nm = op.get_rna_type().name
        if nm and nm != op_idname:
            return nm
    except Exception:
        pass
    return fallback


_QK_RAW_LABEL_RE = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)+$")


def _qk_looks_raw_label(text):
    """Похоже ли название на служебный путь/id, а не на подпись для человека."""
    text = (text or "").strip()
    if not text:
        return False
    return bool(_QK_RAW_LABEL_RE.match(text)) or "_OT_" in text or "_MT_" in text


def _qk_prop_display(path, prop_id, fallback=""):
    """Подпись свойства для Q: словарь → имя из RNA → аккуратный запасной вариант.

    Важно: это только отображаемое имя. Данные Quick Favorites и ключи
    qk_items не меняются.
    """
    prop_id = str(prop_id or "")
    if prop_id in _QK_PRETTY:
        return _QK_PRETTY[prop_id]
    fallback = str(fallback or "").strip()
    if fallback and not _qk_looks_raw_label(fallback):
        return fallback
    try:
        target = _qk_prop_target(bpy.context, path)
        prop = target.bl_rna.properties.get(prop_id) if target is not None else None
        nm = getattr(prop, "name", "") if prop is not None else ""
        if nm and not _qk_looks_raw_label(nm) and nm != prop_id:
            return nm
    except Exception:
        pass
    nice = prop_id.replace("_", " ").strip()
    if nice:
        return nice[0].upper() + nice[1:]
    return "Свойство"


def _qk_op_label(op_idname, fallback=""):
    fallback = str(fallback or "").strip()
    if fallback and fallback != op_idname and not _qk_looks_raw_label(fallback):
        return fallback
    return _qk_op_display(op_idname, fallback or op_idname)


def _qk_menu_display(menu_idname, fallback=""):
    fallback = str(fallback or "").strip()
    if fallback and not _qk_looks_raw_label(fallback):
        return fallback
    txt = str(menu_idname or fallback or "")
    for prefix in ("TOPBAR_MT_", "VIEW3D_MT_", "SCREEN_MT_", "MESH_MT_",
                   "OBJECT_MT_", "NODE_MT_"):
        if txt.startswith(prefix):
            txt = txt[len(prefix):]
            break
    txt = txt.replace("_MT_", " ").replace("_", " ").strip()
    return txt[:1].upper() + txt[1:] if txt else "Меню"


def _qk_entry_label(item):
    """Единая безопасная подпись для элемента Избранного (без сырых путей)."""
    try:
        typ = item.get("type")
        fallback = item.get("display") or item.get("name") or ""
        if typ == 4:
            return _qk_prop_display(item.get("path", ""),
                                    item.get("prop_id", ""), fallback)
        if typ == 2:
            return _qk_op_label(item.get("op_id", ""), fallback)
        if typ == 3:
            return _qk_menu_display(item.get("mt", ""), fallback)
        if typ == 1:
            return "—"
        return fallback or "?"
    except Exception:
        return item.get("display") or item.get("name") or "?"


def _qk_menus():
    try:
        off = _qk_offset()
        if off is None:
            return []
        addr = bpy.context.preferences.as_pointer()
        lb = _QK_ListBase.from_address(addr + off)
        out = []
        node = lb.first
        n = 0
        while node and n < 40:
            um = _QK_Menu.from_address(node)
            ctx = bytes(um.context).split(b"\0")[0].decode("ascii", "replace")
            space = int(um.space_type)
            items = []
            it = um.items.first
            k = 0
            used = {}
            while it and k < 80:
                base = _QK_Item.from_address(it)
                typ = int(base.type)
                name = _qk_item_name(it, base)
                entry = {"ptr": it, "type": typ, "name": name}
                if typ == 2:
                    op = _QK_ItemOp.from_address(it)
                    oid = bytes(op.op_idname).split(b"\0")[0].decode("ascii", "replace")
                    entry["op_id"] = oid
                    entry["props"] = _qk_op_props(op.prop)
                    base_key = "op|%s|%s" % (oid, name)
                elif typ == 4:
                    pr = _QK_ItemProp.from_address(it)
                    path = bytes(pr.context_data_path).split(b"\0")[0].decode("ascii", "replace")
                    pid = bytes(pr.prop_id).split(b"\0")[0].decode("ascii", "replace")
                    entry["path"] = path
                    entry["prop_id"] = pid
                    entry["prop_index"] = int(pr.prop_index)
                    base_key = "prop|%s|%s|%d" % (path, pid, int(pr.prop_index))
                elif typ == 3:
                    mt = _QK_ItemMenu.from_address(it)
                    mid = bytes(mt.mt_idname).split(b"\0")[0].decode("ascii", "replace")
                    entry["mt"] = mid
                    base_key = "menu|%s|%s" % (mid, name)
                elif typ == 1:
                    base_key = "sep|%d" % k
                else:
                    base_key = "other|%d" % k
                cnt = used.get(base_key, 0)
                used[base_key] = cnt + 1
                entry["key"] = base_key if cnt == 0 else "%s#%d" % (base_key, cnt)
                entry["display"] = _qk_entry_label(entry)
                items.append(entry)
                it = base.next
                k += 1
            out.append({"ptr": node, "space": space, "context": ctx,
                        "items": items,
                        "label": "%s · %s" % (
                            _QK_SPACE_NAMES.get(space, "Область %d" % space),
                            _QK_CTX_NAMES.get(ctx, ctx))})
            node = um.next
            n += 1
        def _ord(m):
            return (0 if m["context"] == "mesh_edit" else
                    1 if m["context"] == "objectmode" and m["space"] == 1 else
                    2 if m["context"] == "sculpt_mode" else 3)
        out.sort(key=_ord)
        return out
    except Exception:
        return []


def _qk_move(ptr, direction):
    try:
        off = _qk_offset()
        if off is None:
            return False
        addr = bpy.context.preferences.as_pointer()
        lb = _QK_ListBase.from_address(addr + off)
        node = lb.first
        while node:
            um = _QK_Menu.from_address(node)
            item = um.items.first
            prev = None
            while item:
                if item == ptr:
                    other = (prev if direction < 0 else _QK_Item.from_address(item).next)
                    if not other:
                        return False
                    a, b = (other, item) if direction < 0 else (item, other)
                    A = _QK_Item.from_address(a)
                    B = _QK_Item.from_address(b)
                    P = A.prev
                    N = B.next
                    A.prev = b
                    A.next = N
                    if N:
                        _QK_Item.from_address(N).prev = a
                    B.prev = P
                    B.next = a
                    if P:
                        _QK_Item.from_address(P).next = b
                    else:
                        um.items.first = b
                    if not N:
                        um.items.last = a
                    return True
                prev = item
                item = _QK_Item.from_address(item).next
            node = um.next
    except Exception:
        pass
    return False


def _qk_save_userpref():
    try:
        bpy.ops.wm.save_userpref()
    except Exception:
        pass


_QK_LAYOUT_PATH = None
_QK_LAYOUT = None
_QK_MODE_MAP = {
    'OBJECT': 'objectmode', 'EDIT_MESH': 'mesh_edit', 'SCULPT': 'sculpt_mode',
    'EDIT_CURVE': 'curve_edit', 'EDIT_ARMATURE': 'edit_armature',
    'POSE': 'pose_mode', 'EDIT_TEXT': 'text_edit',
}


def _qk_current_ctx(context=None):
    try:
        mode = getattr(context, "mode", None) if context is not None else None
        if not mode:
            mode = bpy.context.mode
        return _QK_MODE_MAP.get(mode, 'objectmode')
    except Exception:
        return 'objectmode'


def _qk_menu_key(menu):
    return "%d:%s" % (int(menu["space"]), menu["context"])


def _qk_layout_file():
    global _QK_LAYOUT_PATH
    if _QK_LAYOUT_PATH is None:
        try:
            base = bpy.utils.user_resource('CONFIG')
        except Exception:
            base = os.path.expanduser("~")
        _QK_LAYOUT_PATH = os.path.join(base, "Brekhilda_qmenu.json")
    return _QK_LAYOUT_PATH


def _qk_default_layout(menus=None):
    menus = menus if menus is not None else _qk_menus()
    out = {"ui_menu": "", "menus": {}}
    for m in menus:
        key = _qk_menu_key(m)
        cfg = {"hidden": [], "labels": {}, "pairs": [], "sep": []}
        out["menus"][key] = cfg
        by_name = {}
        by_op = {}
        for it in m["items"]:
            by_name.setdefault(it.get("name", ""), []).append(it["key"])
            if it.get("op_id"):
                by_op.setdefault(it["op_id"], []).append(it["key"])
        def _one(lst):
            return lst[0] if lst else None
        if key == "1:mesh_edit":
            for it in m["items"]:
                if it.get("op_id") == "TRANSFORM_OT_edge_crease":
                    cfg["hidden"].append(it["key"])
            sp = _one(by_op.get("MESH_OT_looptools_space"))
            if sp:
                cfg["labels"][sp] = "Space"
            pm = _one(by_name.get("Пометить шов"))
            oc = _one(by_name.get("Очистить шов"))
            rl = _one(by_name.get("Расслабить"))
            if pm:
                cfg["labels"][pm] = "+ шов"
            if oc:
                cfg["labels"][oc] = "- шов"
            if rl and sp:
                cfg["pairs"].append([rl, sp])
            if pm and oc:
                cfg["pairs"].append([pm, oc])
            for it in m["items"]:
                if it.get("name") == "Ориентация граней":
                    cfg["sep"].append(it["key"])
                    break
        elif key == "1:objectmode":
            df = _one(by_op.get("OBJECT_OT_boolean_auto_difference"))
            un = _one(by_op.get("OBJECT_OT_boolean_auto_union"))
            if df and un:
                cfg["pairs"].append([df, un])
            for it in m["items"]:
                if it.get("name") == "Ориентация граней":
                    cfg["sep"].append(it["key"])
                    break
    ctx = _qk_current_ctx()
    for m in menus:
        if m["space"] == 1 and m["context"] == ctx:
            out["ui_menu"] = _qk_menu_key(m)
            break
    if not out["ui_menu"] and menus:
        out["ui_menu"] = _qk_menu_key(menus[0])
    return out


def _qk_layout():
    global _QK_LAYOUT
    if _QK_LAYOUT is not None:
        return _QK_LAYOUT
    raw = None
    try:
        p = _qk_layout_file()
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                raw = json.load(f)
    except Exception:
        raw = None
    if isinstance(raw, dict) and isinstance(raw.get("menus"), dict):
        data = raw
        data.setdefault("ui_menu", "")
        for m in _qk_menus():
            key = _qk_menu_key(m)
            cfg = data["menus"].setdefault(key, {})
            for name in ("hidden", "sep", "pairs", "pair"):
                if not isinstance(cfg.get(name), list):
                    cfg[name] = []
            if not isinstance(cfg.get("labels"), dict):
                cfg["labels"] = {}
            if not cfg["pairs"] and cfg["pair"]:
                # миграция старого формата: ключи, каждый со следующей кнопкой
                names = {it.get("key"): it.get("name", "") for it in m["items"]}
                ops = {it.get("key"): it.get("op_id", "") for it in m["items"]}
                order = [it.get("key") for it in m["items"]]
                partner = {
                    "Пометить шов": "Очистить шов", "Очистить шов": "Пометить шов",
                    "Расслабить": "Space", "Difference": "Union", "Union": "Difference",
                }
                used = set()
                for k in cfg["pair"]:
                    if k in used:
                        continue
                    nm = names.get(k, "")
                    want = partner.get(nm, "")
                    target = None
                    if nm == "Расслабить":
                        for kk in order:
                            if ops.get(kk) == "MESH_OT_looptools_space":
                                target = kk
                                break
                    if target is None and want:
                        for kk, nn in names.items():
                            if nn == want and kk != k:
                                target = kk
                                break
                    if target is None:
                        try:
                            idx = order.index(k)
                            target = order[idx + 1] if idx + 1 < len(order) else None
                        except Exception:
                            target = None
                    if target and target != k and target not in used:
                        cfg["pairs"].append([k, target])
                        used.add(k)
                        used.add(target)
                cfg["pair"] = []
    else:
        data = _qk_default_layout()
    _QK_LAYOUT = data
    return data


def _qk_save_layout():
    try:
        data = _qk_layout()
        p = _qk_layout_file()
        d = os.path.dirname(p)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception as ex:
        print("Brekhilda Q layout save failed:", ex)


def _qk_cfg(menu_key):
    data = _qk_layout()
    cfg = data.get("menus", {}).setdefault(menu_key, {})
    for name in ("hidden", "pair", "sep", "pairs"):
        if not isinstance(cfg.get(name), list):
            cfg[name] = []
    if not isinstance(cfg.get("labels"), dict):
        cfg["labels"] = {}
    return cfg


def _qk_unlink(ptr):
    try:
        off = _qk_offset()
        if off is None:
            return False
        addr = bpy.context.preferences.as_pointer()
        lb = _QK_ListBase.from_address(addr + off)
        node = lb.first
        while node:
            um = _QK_Menu.from_address(node)
            it = um.items.first
            while it:
                if it == ptr:
                    A = _QK_Item.from_address(it)
                    P = A.prev
                    N = A.next
                    if P:
                        _QK_Item.from_address(P).next = N
                    else:
                        um.items.first = N
                    if N:
                        _QK_Item.from_address(N).prev = P
                    else:
                        um.items.last = P
                    return True
                it = _QK_Item.from_address(it).next
            node = um.next
    except Exception:
        pass
    return False


def _qk_prop_target(context, path):
    try:
        parts = str(path).split(".")
        if parts[0] == "scene":
            obj = context.scene
        elif parts[0] == "space_data":
            obj = getattr(context, "space_data", None)
        else:
            obj = getattr(context, parts[0], None)
        for p in parts[1:]:
            obj = getattr(obj, p, None)
            if obj is None:
                break
        return obj
    except Exception:
        return None


_QK_ALLOCS = []


def _qk_malloc(size):
    # Добавление в стандартное Избранное через память проверено на Windows.
    # На других ОС оставляем старый способ: правый клик по ползунку.
    if os.name != "nt":
        return None
    try:
        lib = _qk_ctypes.CDLL("ucrtbase.dll")
        lib.malloc.argtypes = [_qk_ctypes.c_size_t]
        lib.malloc.restype = _qk_ctypes.c_void_p
        ptr = lib.malloc(size)
        if ptr:
            _QK_ALLOCS.append(ptr)
        return ptr
    except Exception:
        return None


def _qk_add_prop(menu, ui_name, data_path, prop_id, prop_index=0):
    try:
        if menu is None:
            return False
        size = _qk_ctypes.sizeof(_QK_ItemProp)
        ptr = _qk_malloc(size)
        if not ptr:
            return False
        _qk_ctypes.memset(ptr, 0, size)
        pr = _QK_ItemProp.from_address(ptr)
        pr.item.ui_name = ui_name.encode("utf-8")
        pr.item.type = 4
        pr.context_data_path = data_path.encode("ascii")
        pr.prop_id = prop_id.encode("ascii")
        pr.prop_index = int(prop_index)
        um = _QK_Menu.from_address(menu)
        last = um.items.last
        pr.item.prev = last
        pr.item.next = 0
        if last:
            _qk_ctypes.c_void_p.from_address(last).value = ptr
        else:
            um.items.first = ptr
        um.items.last = ptr
        return True
    except Exception:
        return False


def _qk_has_prop(prop_id):
    try:
        for m in _qk_menus():
            for it in m["items"]:
                if it["type"] != 4:
                    continue
                pr = _QK_ItemProp.from_address(it["ptr"])
                pid = bytes(pr.prop_id).split(b"\0")[0].decode("ascii", "replace")
                if pid == prop_id:
                    return True
    except Exception:
        pass
    return False


def _qk_menu_has_prop(menu_ptr, prop_id):
    try:
        um = _QK_Menu.from_address(menu_ptr)
        it = um.items.first
        k = 0
        while it and k < 100:
            base = _QK_Item.from_address(it)
            if base.type == 4:
                pr = _QK_ItemProp.from_address(it)
                pid = bytes(pr.prop_id).split(b"\0")[0].decode("ascii", "replace")
                if pid == prop_id:
                    return True
            it = base.next
            k += 1
    except Exception:
        pass
    return False


def _qk_ensure_crease_favorite():
    try:
        prefs = _prefs(bpy.context)
        if _qk_has_prop("quick_crease"):
            prefs.quick_crease_added = True
    except Exception:
        pass


def _qk_menu_has_op(menu_ptr, op_idname):
    try:
        um = _QK_Menu.from_address(menu_ptr)
        it = um.items.first
        k = 0
        while it and k < 100:
            base = _QK_Item.from_address(it)
            if base.type == 2:
                op = _QK_ItemOp.from_address(it)
                oid = bytes(op.op_idname).split(b"\0")[0].decode("ascii", "replace")
                if oid == op_idname:
                    return True
            it = base.next
            k += 1
    except Exception:
        pass
    return False


def _qk_add_op(menu, ui_name, op_idname):
    try:
        if menu is None:
            return False
        size = _qk_ctypes.sizeof(_QK_ItemOp)
        ptr = _qk_malloc(size)
        if not ptr:
            return False
        _qk_ctypes.memset(ptr, 0, size)
        op = _QK_ItemOp.from_address(ptr)
        op.item.ui_name = ui_name.encode("utf-8")
        op.item.type = 2
        op.op_idname = op_idname.encode("ascii")
        op.prop = 0
        um = _QK_Menu.from_address(menu)
        last = um.items.last
        op.item.prev = last
        op.item.next = 0
        if last:
            _qk_ctypes.c_void_p.from_address(last).value = ptr
        else:
            um.items.first = ptr
        um.items.last = ptr
        return True
    except Exception:
        return False


def _qk_convert_reload_items():
    count = 0
    try:
        for m in _qk_menus():
            if m["space"] != 1 or m["context"] not in ("mesh_edit", "objectmode"):
                continue
            for it in m["items"]:
                if it["type"] != 2:
                    continue
                op = _QK_ItemOp.from_address(it["ptr"])
                oid = bytes(op.op_idname).split(b"\0")[0].decode("ascii", "replace")
                if oid == "SCRIPT_OT_reload":
                    op.op_idname = b"BREKHILDA_OT_reload_self"
                    op.item.ui_name = "Перезагрузить Brekhilda".encode("utf-8")
                    count += 1
    except Exception:
        pass
    return count


def _qk_ensure_reload_favorite():
    try:
        prefs = _prefs(bpy.context)
        if getattr(prefs, "quick_reload_added", False):
            return
        changed = _qk_convert_reload_items()
        if changed:
            prefs.quick_reload_added = True
            _qk_save_userpref()
    except Exception as ex:
        print("Brekhilda reload favorite failed:", ex)


def _capture_addon_prefs():
    try:
        prefs = _prefs(bpy.context)
        data = {
            "language": getattr(prefs, "language", "RU"),
            "hidden_tabs": getattr(prefs, "hidden_tabs", ""),
            "tabs": [],
            "items": {},
            "classes": [],
            "ready": bool(getattr(prefs, "mold_classes_ready", False)),
            "crease_added": bool(getattr(prefs, "quick_crease_added", False)),
            "reload_added": bool(getattr(prefs, "quick_reload_added", False)),
            "qk_items": [],
            "qk_second_col": bool(getattr(prefs, "qk_second_col", True)),
            "qk_ui_ctx": str(getattr(prefs, "qk_ui_ctx", "mesh_edit")),
        }
        for e in getattr(prefs, "qk_items", []):
            data["qk_items"].append({
                "context": e.context, "key": e.key,
                "original": e.original, "nickname": e.nickname,
                "slot": e.slot, "order": int(e.order),
                "visible": bool(e.visible),
            })
        for t in getattr(prefs, "tabs", []):
            data["tabs"].append({
                "tab_id": t.tab_id, "name": t.name,
                "visible": bool(t.visible), "collapsed": bool(t.collapsed)})
        for iid, _ru, _en in _ITEM_DEFS:
            data["items"][iid] = {
                "visible": bool(getattr(prefs, "item_%s_visible" % iid, True)),
                "params": bool(getattr(prefs, "item_%s_params" % iid, False)),
                "notitle": bool(getattr(prefs, "item_%s_notitle" % iid, False)),
                "order": int(getattr(prefs, "item_%s_order" % iid, 0)),
                "tab": str(getattr(prefs, "item_%s_tab" % iid, "tab1")),
            }
        for c in getattr(prefs, "mold_classes", []):
            data["classes"].append({
                "code": c.code, "name": c.name, "letters": bool(c.letters),
                "folder": bool(c.folder), "color": bool(c.color),
                "visible": bool(c.visible), "builtin": bool(c.builtin),
                "order": int(c.order),
            })
        return data
    except Exception as ex:
        print("Brekhilda prefs capture failed:", ex)
        return None


def _restore_addon_prefs(data):
    if not data:
        return
    try:
        prefs = _prefs(bpy.context)
        prefs.language = data.get("language", "RU")
        prefs.hidden_tabs = data.get("hidden_tabs", "")
        while len(prefs.tabs):
            prefs.tabs.remove(0)
        for t in data.get("tabs", []):
            nt = prefs.tabs.add()
            nt.tab_id = t["tab_id"]
            nt.name = t["name"]
            nt.visible = t["visible"]
            nt.collapsed = t["collapsed"]
        for iid, vals in data.get("items", {}).items():
            for prop, key in (("visible", "visible"), ("params", "params"),
                              ("notitle", "notitle"), ("order", "order"),
                              ("tab", "tab")):
                try:
                    setattr(prefs, "item_%s_%s" % (iid, prop), vals[key])
                except Exception:
                    pass
        while len(prefs.mold_classes):
            prefs.mold_classes.remove(0)
        for c in data.get("classes", []):
            nc = prefs.mold_classes.add()
            nc.code = c["code"]
            nc.name = c["name"]
            nc.letters = c["letters"]
            nc.folder = c["folder"]
            nc.color = c["color"]
            nc.visible = c["visible"]
            nc.builtin = c["builtin"]
            nc.order = c["order"]
        prefs.mold_classes_ready = data.get("ready", True)
        prefs.quick_crease_added = data.get("crease_added", True)
        prefs.quick_reload_added = data.get("reload_added", True)
        while len(prefs.qk_items):
            prefs.qk_items.remove(0)
        for e in data.get("qk_items", []):
            ne = prefs.qk_items.add()
            ne.context = e.get("context", "mesh_edit")
            ne.key = e.get("key", "")
            ne.original = e.get("original", "")
            ne.nickname = e.get("nickname", "")
            ne.slot = e.get("slot", '0')
            ne.order = int(e.get("order", 0))
            ne.visible = bool(e.get("visible", True))
        prefs.qk_second_col = data.get("qk_second_col", True)
        prefs.qk_ui_ctx = data.get("qk_ui_ctx", "mesh_edit")
        try:
            bpy.ops.wm.save_userpref()
        except Exception:
            pass
    except Exception as ex:
        print("Brekhilda prefs restore failed:", ex)


def _state_path():
    try:
        return os.path.join(bpy.utils.user_resource('CONFIG'), "Brekhilda_state.json")
    except Exception:
        return ""


def _state_save():
    try:
        data = _capture_addon_prefs()
        path = _state_path()
        if not data or not path:
            return
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        os.replace(tmp, path)
    except Exception:
        pass


def _state_load():
    try:
        path = _state_path()
        if not path or not os.path.exists(path):
            return
        prefs = _prefs(bpy.context)
        if prefs is None or prefs is _FALLBACK:
            return
        if len(getattr(prefs, "tabs", [])) != 0:
            return
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if data:
            _restore_addon_prefs(data)
    except Exception:
        pass


def _self_reload_ready_timer():
    try:
        bpy.ops.brekhilda.reload_ready()
    except Exception:
        pass
    return None


def _self_reload_timer():
    backup = _capture_addon_prefs()
    try:
        import addon_utils
        modname = __name__
        addon_utils.disable(modname, default_set=True)
        addon_utils.enable(modname, default_set=True)
        _restore_addon_prefs(backup)
        try:
            if bpy.app.timers.is_registered(_self_reload_ready_timer):
                bpy.app.timers.unregister(_self_reload_ready_timer)
            bpy.app.timers.register(_self_reload_ready_timer, first_interval=0.45)
        except Exception:
            pass
    except Exception as ex:
        print("Brekhilda self reload failed:", ex)
    return None


class DRAFT_OT_reload_ready(Operator):
    bl_idname = "brekhilda.reload_ready"
    bl_label = "Готово"
    bl_description = "Показать уведомление о завершении перезагрузки аддона"
    bl_options = {'REGISTER'}

    def execute(self, context):
        self.report({'INFO'}, "Готово: Brekhilda перезагружена")
        return {'FINISHED'}


class DRAFT_OT_reload_self(Operator):
    bl_idname = "brekhilda.reload_self"
    bl_label = "Перезагрузить Brekhilda"
    bl_description = "Перезагрузить только Brekhilda, не трогая другие аддоны и не вызывая Reload Scripts"
    bl_options = {'REGISTER'}

    def execute(self, context):
        try:
            if bpy.app.timers.is_registered(_self_reload_timer):
                bpy.app.timers.unregister(_self_reload_timer)
            bpy.app.timers.register(_self_reload_timer, first_interval=0.15)
            self.report({'INFO'}, "Brekhilda перезагружается...")
        except Exception as ex:
            self.report({'ERROR'}, "Не удалось перезагрузить: %s" % ex)
            return {'CANCELLED'}
        return {'FINISHED'}


class DRAFT_OT_qk_select_menu(Operator):
    bl_idname = "brekhilda.qk_select_menu"
    bl_label = "Выбрать меню"
    bl_description = "Показать список кнопок выбранного 3D-окна"
    bl_options = {'REGISTER'}

    menu_key: StringProperty(default="")

    def execute(self, context):
        data = _qk_layout()
        data["ui_menu"] = self.menu_key
        _qk_save_layout()
        _quick_redraw()
        return {'FINISHED'}


class DRAFT_OT_qk_option(Operator):
    bl_idname = "brekhilda.qk_option"
    bl_label = "Настройка кнопки"
    bl_description = "Скрыть, объединить в строку или поставить черту"
    bl_options = {'REGISTER'}

    menu_key: StringProperty(default="")
    item_key: StringProperty(default="")
    option: EnumProperty(
        name="Опция", default='HIDE',
        items=(('HIDE', "Скрыть", "Скрыть кнопку"),
               ('PAIR', "В строку", "Объединить со следующей"),
               ('SEP', "Черта", "Черта перед кнопкой")))

    def execute(self, context):
        cfg = _qk_cfg(self.menu_key)
        if self.option == 'PAIR':
            pairs = cfg.setdefault("pairs", [])
            for p in list(pairs):
                if self.item_key in p:
                    pairs.remove(p)
                    _qk_save_layout()
                    _quick_redraw()
                    return {'FINISHED'}
            menu = None
            for m in _qk_menus():
                if _qk_menu_key(m) == self.menu_key:
                    menu = m
                    break
            if menu is None:
                return {'CANCELLED'}
            keys = [it.get("key") for it in menu.get("items", [])
                    if it.get("type") != 1]
            try:
                idx = keys.index(self.item_key)
            except Exception:
                return {'CANCELLED'}
            if idx + 1 >= len(keys):
                return {'CANCELLED'}
            other = keys[idx + 1]
            for p in list(pairs):
                if self.item_key in p or other in p:
                    pairs.remove(p)
            pairs.append([self.item_key, other])
            _qk_save_layout()
            _quick_redraw()
            return {'FINISHED'}
        field = {'HIDE': 'hidden', 'SEP': 'sep'}[self.option]
        arr = cfg.get(field, [])
        if self.item_key in arr:
            arr.remove(self.item_key)
        else:
            arr.append(self.item_key)
        cfg[field] = arr
        _qk_save_layout()
        _quick_redraw()
        return {'FINISHED'}


class DRAFT_OT_qk_label(Operator):
    bl_idname = "brekhilda.qk_label"
    bl_label = "Название кнопки"
    bl_description = "Задать короткое название кнопки в Q-меню"
    bl_options = {'REGISTER'}

    menu_key: StringProperty(default="")
    item_key: StringProperty(default="")
    original: StringProperty(default="")
    name: StringProperty(name="Название", default="")

    def invoke(self, context, event):
        cfg = _qk_cfg(self.menu_key)
        self.name = cfg.get("labels", {}).get(self.item_key, self.original)
        return context.window_manager.invoke_props_dialog(self, width=260)

    def execute(self, context):
        cfg = _qk_cfg(self.menu_key)
        labels = cfg.setdefault("labels", {})
        name = (self.name or "").strip()
        if not name or name == self.original:
            labels.pop(self.item_key, None)
        else:
            labels[self.item_key] = name
        _qk_save_layout()
        _quick_redraw()
        return {'FINISHED'}


class DRAFT_OT_qk_remove(Operator):
    bl_idname = "brekhilda.qk_remove"
    bl_label = "Убрать из Избранного"
    bl_description = "Убрать кнопку из стандартного Избранного"
    bl_options = {'REGISTER'}

    item_ptr: StringProperty(default="")

    def execute(self, context):
        try:
            ptr = int(self.item_ptr, 16)
        except Exception:
            return {'CANCELLED'}
        if _qk_unlink(ptr):
            _qk_save_userpref()
            _quick_redraw()
            return {'FINISHED'}
        return {'CANCELLED'}


class DRAFT_OT_qk_drag(Operator):
    bl_idname = "brekhilda.qk_drag"
    bl_label = "Перетащить"
    bl_description = "Потянуть вверх или вниз, чтобы переставить кнопку"
    bl_options = {'REGISTER'}

    item_ptr: StringProperty(default="")

    def invoke(self, context, event):
        try:
            self._ptr = int(self.item_ptr, 16)
        except Exception:
            return {'CANCELLED'}
        self._start_y = int(event.mouse_y)
        self._moved = 0
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def _redraw(self, context):
        _quick_redraw()
        try:
            if context.region is not None:
                context.region.tag_redraw()
        except Exception:
            pass

    def modal(self, context, event):
        if event.type == 'MOUSEMOVE':
            dy = int(event.mouse_y) - self._start_y
            steps = int(dy / 22.0)
            while steps > self._moved:
                if _qk_move(self._ptr, -1):
                    self._moved += 1
                else:
                    break
            while steps < self._moved:
                if _qk_move(self._ptr, 1):
                    self._moved -= 1
                else:
                    break
            self._redraw(context)
            return {'RUNNING_MODAL'}
        if event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
            _qk_save_userpref()
            self._redraw(context)
            return {'FINISHED'}
        if event.type in {'ESC', 'RIGHTMOUSE'}:
            _qk_save_userpref()
            self._redraw(context)
            return {'FINISHED'}
        return {'RUNNING_MODAL'}


class DRAFT_OT_qk_add_crease(Operator):
    bl_idname = "brekhilda.qk_add_crease"
    bl_label = "Добавить складку в Q"
    bl_description = "Добавить ползунок складки в стандартное Избранное"
    bl_options = {'REGISTER'}

    def execute(self, context):
        added = False
        try:
            for m in _qk_menus():
                if m["space"] == 1 and m["context"] in ("mesh_edit", "objectmode"):
                    if not _qk_menu_has_prop(m["ptr"], "quick_crease"):
                        if _qk_add_prop(m["ptr"], "Складка", "scene",
                                        "quick_crease", 0):
                            added = True
        except Exception:
            pass
        prefs = _prefs(context)
        prefs.quick_crease_added = True
        if added:
            _qk_save_userpref()
            _quick_redraw()
            self.report({'INFO'}, "Складка добавлена в Избранное")
        return {'FINISHED'}


class DRAFT_OT_qk_move_edge(Operator):
    bl_idname = "brekhilda.qk_move_edge"
    bl_label = "Переместить кнопку Q"
    bl_description = "Переместить кнопку в начало или конец списка"
    bl_options = {'REGISTER'}

    edge: EnumProperty(name="Куда", default='TOP',
                       items=(('TOP', "В начало", "В начало"),
                              ('BOTTOM', "В конец", "В конец")))

    def execute(self, context):
        ptr = _QK_GRAB_PTR
        if not ptr:
            return {'CANCELLED'}
        moved = False
        while _qk_move(ptr, -1 if self.edge == 'TOP' else 1):
            moved = True
        if moved:
            _qk_save_userpref()
            _quick_redraw()
        return {'FINISHED'}


class DRAFT_MT_qk_grab(Menu):
    bl_idname = "DRAFT_MT_qk_grab"
    bl_label = "Переместить"

    def draw(self, context):
        layout = self.layout
        ptr = "0x%x" % _QK_GRAB_PTR
        for text, direction in (("Наверх", -1), ("Вниз", 1)):
            op = layout.operator("brekhilda.qk_move", text=text)
            op.item_ptr = ptr
            op.direction = direction
        for text, edge in (("В начало", 'TOP'), ("В конец", 'BOTTOM')):
            op = layout.operator("brekhilda.qk_move_edge", text=text)
            op.edge = edge


class DRAFT_OT_qk_edit(Operator):
    bl_idname = "brekhilda.qk_edit"
    bl_label = "Настройки кнопки"
    bl_description = "Переименовать, скрыть, объединить, поставить черту, переместить или убрать"
    bl_options = {'REGISTER'}

    menu_key: StringProperty(default="")
    item_ptr: StringProperty(default="")
    item_key: StringProperty(default="")
    original: StringProperty(default="")

    def execute(self, context):
        global _QK_GRAB_PTR, _QK_EDIT
        try:
            _QK_GRAB_PTR = int(self.item_ptr, 16)
        except Exception:
            _QK_GRAB_PTR = 0
        _QK_EDIT = {
            "menu_key": self.menu_key,
            "item_ptr": self.item_ptr,
            "item_key": self.item_key,
            "original": self.original,
        }
        try:
            bpy.ops.wm.call_menu(name="DRAFT_MT_qk_item")
        except Exception:
            pass
        return {'FINISHED'}


class DRAFT_MT_qk_item(Menu):
    bl_idname = "DRAFT_MT_qk_item"
    bl_label = "Кнопка"

    def draw(self, context):
        layout = self.layout
        d = _QK_EDIT
        key = d.get("item_key", "")
        original = d.get("original", "")
        menu_key = d.get("menu_key", "")
        ptr = d.get("item_ptr", "")
        cfg = _qk_cfg(menu_key)
        labels = cfg.get("labels", {})
        alias = labels.get(key, "")
        layout.label(text=("%s  →  %s" % (original, alias)) if alias else original)

        op = layout.operator("brekhilda.qk_label", text="Переименовать…")
        op.menu_key = menu_key
        op.item_key = key
        op.original = original

        hidden = key in set(cfg.get("hidden", []))
        op = layout.operator("brekhilda.qk_option",
                             text="Показать" if hidden else "Скрыть")
        op.menu_key = menu_key
        op.item_key = key
        op.option = 'HIDE'

        pairs = cfg.get("pairs", [])
        paired = any(isinstance(p, list) and key in p for p in pairs)
        op = layout.operator("brekhilda.qk_option",
                             text="В одну строку",
                             depress=paired)
        op.menu_key = menu_key
        op.item_key = key
        op.option = 'PAIR'

        seps = set(cfg.get("sep", []))
        op = layout.operator("brekhilda.qk_option", text="Черта перед кнопкой",
                             depress=(key in seps))
        op.menu_key = menu_key
        op.item_key = key
        op.option = 'SEP'

        layout.separator()
        for text, direction in (("Переместить вверх", -1),
                                ("Переместить вниз", 1)):
            op = layout.operator("brekhilda.qk_move", text=text)
            op.item_ptr = ptr
            op.direction = direction
        for text, edge in (("В начало", 'TOP'), ("В конец", 'BOTTOM')):
            op = layout.operator("brekhilda.qk_move_edge", text=text)
            op.edge = edge

        layout.separator()
        op = layout.operator("brekhilda.qk_remove",
                             text="Убрать из Избранного", icon='TRASH')
        op.item_ptr = ptr


class DRAFT_OT_qk_move(Operator):
    bl_idname = "brekhilda.qk_move"
    bl_label = "Переместить кнопку Q"
    bl_description = "Переместить кнопку стандартного Избранного выше или ниже"
    bl_options = {'REGISTER'}

    item_ptr: StringProperty(default="")
    direction: IntProperty(default=-1)

    def execute(self, context):
        try:
            ptr = int(self.item_ptr, 16)
        except Exception:
            return {'CANCELLED'}
        if _qk_move(ptr, self.direction):
            _qk_save_userpref()
            _quick_redraw()
            return {'FINISHED'}
        return {'CANCELLED'}


class DRAFT_OT_quick_crease_read(Operator):
    bl_idname = "brekhilda.quick_crease_read"
    bl_label = "Считать складку"
    bl_description = "Взять складку с выделенных рёбер в ползунок"
    bl_options = {'REGISTER'}

    def execute(self, context):
        _quick_sync_crease(context)
        return {'FINISHED'}


def _qk_pretty_item(it):
    """Подставить безопасную подпись, не меняя сам элемент Избранного."""
    try:
        it["display"] = _qk_entry_label(it)
    except Exception:
        pass
    return it


def _qk_collect_raw(ctx):
    out = []
    for m in _qk_menus():
        if m.get("context") != ctx or m.get("space") not in (1, 21, 4):
            continue
        mk = _qk_menu_key(m)
        for it in m.get("items", []):
            out.append({"key": mk + "||" + it.get("key", ""),
                        "item_key": it.get("key", ""),
                        "std": _qk_pretty_item(it), "menu_key": mk})
    return out


def _qk_collect(ctx):
    out = _qk_collect_raw(ctx)
    if not out and ctx == "sculpt_mode":
        out = _qk_collect_raw("objectmode")
    return out


def _qk_legacy_slots(ctx, std_items):
    """Перенос старой раскладки (пары/подписи/скрытие) в слоты."""
    slots = {}
    nicks = {}
    try:
        cfg_cache = {}
        hidden = set()
        labels = {}
        pair_groups = []
        for it in std_items:
            mk = it["menu_key"]
            if mk not in cfg_cache:
                cfg_cache[mk] = _qk_cfg(mk)
            cfg = cfg_cache[mk]
            ik = it["item_key"]
            if ik in set(cfg.get("hidden", [])):
                hidden.add(it["key"])
            nm = cfg.get("labels", {}).get(ik, "")
            if nm:
                nicks[it["key"]] = nm
        for mk, cfg in cfg_cache.items():
            for pair in cfg.get("pairs", []):
                if not isinstance(pair, list):
                    continue
                members = []
                for k in pair:
                    full = mk + "||" + k
                    if any(x["key"] == full for x in std_items):
                        members.append(full)
                if len(members) >= 2:
                    pair_groups.append(members)
        used = set()
        used_slots = set()
        left_row = 1
        right_row = 1

        def _take(slot):
            used_slots.add(slot)

        def _free_left():
            nonlocal left_row
            while left_row <= 6 and (left_row in used_slots or (left_row + 6) in used_slots):
                left_row += 1
            return left_row if left_row <= 6 else 0

        def _free_right():
            nonlocal right_row
            while right_row <= 6 and (right_row + 6) in used_slots:
                right_row += 1
            return (right_row + 6) if right_row <= 6 else 0

        for it in std_items:
            key = it["key"]
            if key in used:
                continue
            if key in hidden:
                slots[key] = 0
                used.add(key)
                continue
            grp = None
            for g in pair_groups:
                if key in g and not any(x in used for x in g):
                    grp = g
                    break
            if grp:
                row = _free_left()
                rslot = (row + 6) if (row and (row + 6) not in used_slots) else 0
                if row and rslot:
                    slots[grp[0]] = row
                    slots[grp[1]] = rslot
                    _take(row)
                    _take(rslot)
                    used.add(grp[0])
                    used.add(grp[1])
                else:
                    for member in grp[:2]:
                        ls = _free_left()
                        if ls:
                            slots[member] = ls
                            _take(ls)
                        else:
                            rs = _free_right()
                            slots[member] = rs
                            if rs:
                                _take(rs)
                        used.add(member)
            else:
                ls = _free_left()
                if ls:
                    slots[key] = ls
                    _take(ls)
                else:
                    rs = _free_right()
                    slots[key] = rs
                    if rs:
                        _take(rs)
                used.add(key)
    except Exception:
        slots = {}
        nicks = {}
    if not slots:
        left, right = 1, 7
        for it in std_items:
            if left <= 6:
                slots[it["key"]] = left
                left += 1
            elif right <= 12:
                slots[it["key"]] = right
                right += 1
            else:
                slots[it["key"]] = 0
    return {"slot": slots, "nick": nicks}


def _qk_sync_items():
    prefs = _prefs(bpy.context)
    if prefs is None or prefs is _FALLBACK:
        return
    menus = _qk_menus()
    if not menus:
        return
    # Собираем Избранное по контекстам (Object, Edit, Sculpt, ...), а не
    # только по двум старым. Раньше sculpt_mode не синхронизировался: в
    # qk_items оставались устаревшие строки, и Q в Sculpt был пустым.
    groups = {}
    for m in menus:
        if m.get("space") not in (1, 21, 4):
            continue
        ctx = m.get("context") or "objectmode"
        bucket = groups.setdefault(ctx, {})
        mk = _qk_menu_key(m)
        for it in m.get("items", []):
            key = mk + "||" + it.get("key", "")
            bucket.setdefault(key, it)
    coll = prefs.qk_items
    for ctx, items_map in groups.items():
        std = [{"key": key, "std": it} for key, it in items_map.items()]
        if not std:
            continue
        had_existing = any(e.context == ctx for e in coll)
        std_keys = set(items_map)
        for i in range(len(coll) - 1, -1, -1):
            e = coll[i]
            if e.context == ctx and e.key not in std_keys:
                coll.remove(i)
        existing = {e.key: e for e in coll if e.context == ctx}
        if not existing and not had_existing:
            legacy = _qk_legacy_slots(ctx, std)
            rows = []
            for i, it in enumerate(std):
                e = coll.add()
                e.context = ctx
                e.key = it["key"]
                e.original = it["std"].get("display") or it["std"].get("name", "")
                e.nickname = legacy["nick"].get(it["key"], "")
                sv = int(legacy["slot"].get(it["key"], 0))
                e.visible = sv != 0
                e.order = sv if sv else 1000 + i
                rows.append(e)
            rows.sort(key=lambda x: x.order)
            for i, e in enumerate(rows):
                e.order = i
            continue
        # Старые данные 0.9.4/0.9.5: слоты → порядок/видимость.
        if existing and all(e.order == 0 for e in existing.values()) and any(
                e.slot != '0' for e in existing.values()):
            for e in existing.values():
                try:
                    sv = int(e.slot)
                except Exception:
                    sv = 0
                e.visible = True
                e.order = sv if sv else 1000
        max_order = max([e.order for e in existing.values()] or [-1])
        for it in std:
            e = existing.get(it["key"])
            if e is not None:
                e.original = it["std"].get("display") or it["std"].get("name", "")
                continue
            e = coll.add()
            e.context = ctx
            e.key = it["key"]
            e.original = it["std"].get("display") or it["std"].get("name", "")
            e.nickname = ""
            e.visible = True
            max_order += 1
            e.order = max_order
        rows = [e for e in coll if e.context == ctx]
        rows.sort(key=lambda x: (x.order, x.key))
        for i, e in enumerate(rows):
            e.order = i


def _qk_slot_map(ctx, prefs):
    out = {}
    for e in prefs.qk_items:
        if e.context == ctx and e.slot != '0':
            try:
                s = int(e.slot)
            except Exception:
                continue
            if s not in out:
                out[s] = e
    return out


def _qk_view_pairs(ctx, prefs, skip_sep=False):
    """Строки qk_items, которым соответствует реальный пункт Избранного."""
    std = _qk_collect(ctx)
    by_key = {x["key"]: x for x in std}
    rows = [e for e in prefs.qk_items if e.context == ctx]
    rows.sort(key=lambda e: (e.order, e.key))
    pairs = []
    for e in rows:
        x = by_key.get(e.key)
        if x is None:
            continue
        if skip_sep and x["std"].get("type") == 1:
            continue
        pairs.append((e, x))
    return std, rows, pairs


def _qk_view(ctx, prefs, skip_sep=False):
    """Вернуть строки для режима, с запасным показом Object-избранного в Sculpt.

    Fallback срабатывает только когда в режиме действительно нет ни одного
    соответствующего пункта (а не когда устарели строки qk_items).
    """
    std, rows, pairs = _qk_view_pairs(ctx, prefs, skip_sep)
    if not pairs and ctx == "sculpt_mode":
        ctx = "objectmode"
        std, rows, pairs = _qk_view_pairs(ctx, prefs, skip_sep)
    return ctx, std, rows, pairs


def _qk_draw_slots(layout, context, prefs):
    try:
        layout.operator_context = 'INVOKE_DEFAULT'
    except Exception:
        pass
    ctx, std, rows, pairs = _qk_view(_qk_current_ctx(context), prefs)
    # Если все скульптурные кнопки выключены, Q не должен оставаться пустым:
    # показываем Object-избранное, как и в исходном fallback. Редактор Q при
    # этом продолжает показывать скрытые строки Sculpt, чтобы их можно было
    # вернуть.
    if ctx == "sculpt_mode" and not any(e.visible for e, _x in pairs):
        ctx = "objectmode"
        std, rows, pairs = _qk_view_pairs(ctx, prefs)
    drew = False
    for e, x in pairs:
        if not e.visible:
            continue
        label = x["std"].get("display") or x["std"].get("name", "") or e.original
        if _qk_draw_item(layout, x["std"], label, context, run_ctx=ctx, run_key=e.key):
            drew = True
    if not drew:
        layout.label(text=_t(prefs, "Нет включённых кнопок — открой шестерёнку Q-меню",
                             "No enabled buttons — open the Q gear"), icon='INFO')


class DRAFT_OT_qk_set_ctx(Operator):
    bl_idname = "brekhilda.qk_set_ctx"
    bl_label = "Контекст Q"
    bl_options = {'REGISTER'}

    context_key: StringProperty(default="mesh_edit")

    def execute(self, context):
        prefs = _prefs(context)
        if prefs is not None:
            prefs.qk_ui_ctx = self.context_key
        _quick_redraw()
        return {'FINISHED'}


class DRAFT_OT_qk_shift(Operator):
    bl_idname = "brekhilda.qk_shift"
    bl_label = "Переставить кнопку Q"
    bl_description = "Поменять местами с соседней кнопкой в Избранном"
    bl_options = {'REGISTER'}

    context_key: StringProperty(default="mesh_edit")
    item_key: StringProperty(default="")
    direction: IntProperty(default=-1)

    def execute(self, context):
        prefs = _prefs(context)
        if prefs is None:
            return {'CANCELLED'}
        rows = [e for e in prefs.qk_items if e.context == self.context_key]
        rows.sort(key=lambda e: (e.order, e.key))
        idx = -1
        for i, e in enumerate(rows):
            if e.key == self.item_key:
                idx = i
                break
        if idx < 0:
            return {'CANCELLED'}
        j = idx + self.direction
        # Скрытые кнопки не видны в Q, поэтому для видимой строки ищем
        # ближайшую видимую в нужном направлении. Иначе стрелка меняет
        # порядок с невидимой строкой, и в Q ничего не меняется.
        if rows[idx].visible:
            while 0 <= j < len(rows) and not rows[j].visible:
                j += self.direction
        if j < 0 or j >= len(rows):
            return {'CANCELLED'}
        # Меняем местами строки, а потом заново нумеруем порядок.
        # Так перестановка работает, даже если в старых данных order совпадал.
        rows[idx], rows[j] = rows[j], rows[idx]
        for i, e in enumerate(rows):
            e.order = i
        _qk_save_userpref()
        _quick_redraw()
        return {'FINISHED'}


class DRAFT_OT_qk_toggle(Operator):
    bl_idname = "brekhilda.qk_toggle"
    bl_label = "Включить/выключить кнопку Q"
    bl_description = "Показать/скрыть кнопку в Q; ПКМ — убрать из Избранного"
    bl_options = {'REGISTER'}

    context_key: StringProperty(default="mesh_edit")
    item_key: StringProperty(default="")

    def execute(self, context):
        prefs = _prefs(context)
        if prefs is None:
            return {'CANCELLED'}
        for e in prefs.qk_items:
            if e.context == self.context_key and e.key == self.item_key:
                e.visible = not e.visible
                _qk_save_userpref()
                _quick_redraw()
                return {'FINISHED'}
        return {'CANCELLED'}


def _qk_red_x_icon():
    global _QK_PREVIEWS, _QK_RED_X_ID
    if _QK_RED_X_ID:
        return _QK_RED_X_ID
    try:
        import tempfile, os, base64
        path = os.path.join(tempfile.gettempdir(), "brekhilda_red_x_32.png")
        if not os.path.exists(path):
            with open(path, "wb") as f:
                f.write(base64.b64decode(_QK_RED_X_B64))
        if _QK_PREVIEWS is None:
            _QK_PREVIEWS = bpy.utils.previews.new()
        if "red_x" not in _QK_PREVIEWS:
            _QK_PREVIEWS.load("red_x", path, 'IMAGE')
        _QK_RED_X_ID = _QK_PREVIEWS["red_x"].icon_id
    except Exception:
        _QK_RED_X_ID = 0
    return _QK_RED_X_ID


class DRAFT_OT_qk_remove_std(Operator):
    bl_idname = "brekhilda.qk_remove_std"
    bl_label = "Убрать из Избранного"
    bl_description = "Удалить кнопку из стандартного Избранного Blender"
    bl_options = {'REGISTER'}

    context_key: StringProperty(default="mesh_edit")
    item_key: StringProperty(default="")

    def execute(self, context):
        for x in _qk_collect(self.context_key):
            if x["key"] != self.item_key:
                continue
            if _qk_unlink(x["std"]["ptr"]):
                try:
                    _qk_sync_items()
                except Exception:
                    pass
                _qk_save_userpref()
                _quick_redraw()
                return {'FINISHED'}
        return {'CANCELLED'}


class DRAFT_MT_qk_row(Menu):
    bl_idname = "DRAFT_MT_qk_row"
    bl_label = "Кнопка Q"

    def draw(self, context):
        layout = self.layout
        layout.label(text=_QK_ROW_LABEL or "Кнопка")
        op = layout.operator("brekhilda.qk_remove_std",
                             text="Убрать из Избранного", icon='TRASH')
        op.context_key = _QK_ROW_CTX
        op.item_key = _QK_ROW_KEY


def _qk_draw_editor(layout, context, prefs):
    _qk_sync_items()
    ctx, std, rows, pairs = _qk_view(_qk_current_ctx(context), prefs, True)
    if not pairs:
        layout.label(text=_t(prefs, "В этом режиме нет кнопок Избранного",
                             "No favorites in this mode"), icon='INFO')
        return
    for e, x in pairs:
        row = layout.row(align=True)
        op = row.operator("brekhilda.qk_toggle",
                          text=x["std"].get("display") or x["std"].get("name", ""),
                          depress=bool(e.visible))
        op.context_key = ctx
        op.item_key = e.key
        op = row.operator("brekhilda.qk_shift", text="", icon='TRIA_UP')
        op.context_key = ctx
        op.item_key = e.key
        op.direction = -1
        op = row.operator("brekhilda.qk_shift", text="", icon='TRIA_DOWN')
        op.context_key = ctx
        op.item_key = e.key
        op.direction = 1
        _xid = _qk_red_x_icon()
        if _xid:
            op = row.operator("brekhilda.qk_remove_std", text="", icon_value=_xid)
        else:
            op = row.operator("brekhilda.qk_remove_std", text="×", emboss=False)
        op.context_key = ctx
        op.item_key = e.key
    if not _qk_has_prop("quick_crease"):
        layout.operator("brekhilda.qk_add_crease",
                        text=_t(prefs, "Добавить складку в Избранное", "Add crease to favorites"),
                        icon='ADD')


class DRAFT_PT_quick_menu(Panel):
    bl_label = "Избранное"
    bl_idname = "DRAFT_PT_quick_menu"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'WINDOW'
    bl_ui_units_x = 15

    def draw(self, context):
        layout = self.layout
        prefs = _prefs(context)
        try:
            _qk_sync_items()
        except Exception:
            pass
        try:
            _quick_sync_crease(context)
        except Exception:
            pass
        _qk_draw_slots(layout, context, prefs)


class DRAFT_PT_quick_settings(Panel):
    bl_label = "Q-меню"
    bl_idname = "DRAFT_PT_quick_settings"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'WINDOW'
    bl_ui_units_x = 26

    def draw(self, context):
        _qk_draw_editor(self.layout, context, _prefs(context))


def _draw_quick(box, s, context, params, prefs):
    _qk_draw_editor(box, context, prefs)


_ITEM_DRAW = {
    'hf': _draw_hf,
    'print3d': _draw_print3d,
    'remesh': _draw_remesh,
    'simplify': _draw_simplify,
    'analysis': _draw_analysis,
    'backing': _draw_backing,
    'skirt': _draw_skirt,
    'flat': _draw_flat,
    'key': _draw_key,
    'dimensions': _draw_dimensions,
    'engrave': _draw_engrave,
    'colors': _draw_colors,
    'tabs': _draw_tabs_item,
    'mold': _draw_mold,
    'quick': _draw_quick,
    'loc': _draw_loc,
    'rot': _draw_rot,
    'scale': _draw_scale,
    'modifiers': _draw_modifiers,
}


_ITEM_TAB_MENU = ""


class DRAFT_OT_item_tab(Operator):
    bl_idname = "draft.item_tab"
    bl_label = "Вкладка кнопки"
    bl_description = "Выбрать вкладку для этой кнопки"

    item: StringProperty()

    def invoke(self, context, event):
        global _ITEM_TAB_MENU
        _ITEM_TAB_MENU = self.item
        bpy.ops.wm.call_menu(name="DRAFT_MT_item_tabs")
        return {'FINISHED'}


class DRAFT_MT_item_tabs(Menu):
    bl_idname = "DRAFT_MT_item_tabs"
    bl_label = "Вкладка"

    def draw(self, context):
        prefs = _prefs(context)
        layout = self.layout
        for t in prefs.tabs:
            op = layout.operator("draft.assign_item_tab",
                                 text=_tab_title(prefs, t))
            op.item = _ITEM_TAB_MENU
            op.tab = t.tab_id


class DRAFT_OT_assign_item_tab(Operator):
    bl_idname = "draft.assign_item_tab"
    bl_label = "Назначить вкладку"

    item: StringProperty()
    tab: StringProperty()

    def execute(self, context):
        prefs = _prefs(context)
        if prefs is _FALLBACK:
            return {'CANCELLED'}
        try:
            setattr(prefs, "item_%s_tab" % self.item, self.tab)
            for t in prefs.tabs:
                if t.tab_id == self.tab:
                    if not t.visible:
                        t.visible = True
                    break
        except Exception:
            pass
        return {'FINISHED'}


class DRAFT_OT_move_item(Operator):
    bl_idname = "draft.move_item"
    bl_label = "Переместить кнопку"

    item: StringProperty()
    delta: IntProperty()

    def execute(self, context):
        prefs = _prefs(context)
        if prefs is _FALLBACK:
            return {'CANCELLED'}
        tab = getattr(prefs, "item_%s_tab" % self.item, "")
        items = [iid for iid, _ru, _en in _ITEM_DEFS
                 if getattr(prefs, "item_%s_tab" % iid, "") == tab]
        items.sort(key=lambda x: getattr(prefs, "item_%s_order" % x, 0))
        if self.item not in items:
            return {'CANCELLED'}
        i = items.index(self.item)
        j = i + self.delta
        if j < 0 or j >= len(items):
            return {'CANCELLED'}
        other = items[j]
        oi = getattr(prefs, "item_%s_order" % self.item, 0)
        oj = getattr(prefs, "item_%s_order" % other, 0)
        setattr(prefs, "item_%s_order" % self.item, oj)
        setattr(prefs, "item_%s_order" % other, oi)
        return {'FINISHED'}


class DRAFT_OT_add_tab(Operator):
    bl_idname = "draft.add_tab"
    bl_label = "Добавить вкладку"

    def execute(self, context):
        prefs = _prefs(context)
        if prefs is _FALLBACK:
            return {'CANCELLED'}
        _ensure_tabs(prefs)
        n = len(prefs.tabs) + 1
        used = {t.tab_id for t in prefs.tabs}
        tid = "tab%d" % n
        while tid in used:
            n += 1
            tid = "tab%d" % n
        t = prefs.tabs.add()
        t.tab_id = tid
        t.name = _t_stored(prefs, "Новая вкладка", "New tab")
        t.visible = True
        t.collapsed = False
        return {'FINISHED'}


class DRAFT_OT_remove_tab(Operator):
    bl_idname = "draft.remove_tab"
    bl_label = "Удалить вкладку"

    tab_id: StringProperty()

    def execute(self, context):
        prefs = _prefs(context)
        if prefs is _FALLBACK or len(prefs.tabs) <= 1:
            return {'CANCELLED'}
        idx = -1
        for i, t in enumerate(prefs.tabs):
            if t.tab_id == self.tab_id:
                idx = i
                break
        if idx < 0:
            return {'CANCELLED'}
        first = None
        for t in prefs.tabs:
            if t.tab_id != self.tab_id:
                first = t
                break
        if first is None:
            return {'CANCELLED'}
        for iid, _ru, _en in _ITEM_DEFS:
            if getattr(prefs, "item_%s_tab" % iid) == self.tab_id:
                setattr(prefs, "item_%s_tab" % iid, first.tab_id)
        prefs.tabs.remove(idx)
        return {'FINISHED'}


class DRAFT_OT_collapse_tab(Operator):
    bl_idname = "draft.collapse_tab"
    bl_label = "Свернуть вкладку"

    tab_id: StringProperty()

    def execute(self, context):
        prefs = _prefs(context)
        for t in prefs.tabs:
            if t.tab_id == self.tab_id:
                t.collapsed = not t.collapsed
                break
        return {'FINISHED'}


class DRAFT_PT_panel(Panel):
    bl_label = ""
    bl_idname = "DRAFT_PT_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Brekhilda"

    def draw_header(self, context):
        self.layout.label(text="Brekhilda 0.9.50")

    def draw_header_preset(self, context):
        row = self.layout.row(align=True)
        row.alignment = 'RIGHT'
        row.operator("brekhilda.reload_self", text="", icon='FILE_REFRESH',
                     emboss=False)
        row.operator("draft.ui_settings", text="", icon='PREFERENCES',
                     emboss=False)

    def draw(self, context):
        try:
            self._draw(context)
        except Exception as ex:
            self.layout.label(text="Brekhilda: panel error")
            self.layout.label(text=str(ex)[:120])
            import traceback
            traceback.print_exc()

    def _draw(self, context):
        s = _settings(context)
        prefs = _prefs(context)
        layout = self.layout
        layout.use_property_split = False
        layout.use_property_decorate = False

        for t in prefs.tabs:
            if not bool(t.visible):
                continue
            head = layout.box()
            row = head.row(align=True)
            op = row.operator(
                "draft.collapse_tab", text="",
                icon='TRIA_RIGHT' if bool(t.collapsed) else 'TRIA_DOWN',
                emboss=False)
            op.tab_id = t.tab_id
            row.label(text=_tab_title(prefs, t) or _t(prefs, "Вкладка", "Tab"))
            if bool(t.collapsed):
                continue
            tab_items = []
            for iid, ru, en in _ITEM_DEFS:
                if not bool(getattr(prefs, "item_%s_visible" % iid, True)):
                    continue
                if getattr(prefs, "item_%s_tab" % iid, '') != t.tab_id:
                    continue
                tab_items.append((getattr(prefs, "item_%s_order" % iid, 0),
                                  iid, ru, en))
            tab_items.sort(key=lambda x: x[0])
            for _o, iid, ru, en in tab_items:
                ibox = layout.box()
                if not bool(getattr(prefs, "item_%s_notitle" % iid, False)):
                    row = ibox.row(align=True)
                    row.operator("draft.info_%s" % iid,
                                 text=_item_ui_name(prefs, iid, ru, en),
                                 emboss=False)
                    if iid == 'mold':
                        row.operator("brekhilda.mn_settings", text="",
                                     icon='PREFERENCES', emboss=False)
                fn = _ITEM_DRAW.get(iid)
                if fn is not None:
                    p = (bool(getattr(prefs, "item_%s_params" % iid, False))
                         if _ITEM_HAS_PARAMS.get(iid, False) else False)
                    fn(ibox, s, context, p, prefs)


class DRAFT_OT_ui_settings(Operator):
    bl_idname = "draft.ui_settings"
    bl_label = "Brekhilda Settings"
    bl_description = "Tabs, buttons and panel order"

    def execute(self, context):
        bpy.ops.wm.call_panel(name="DRAFT_PT_settings", keep_open=True)
        return {'FINISHED'}


def _settings_columns(layout):
    row = layout.row(align=True)
    s1 = row.split(factor=0.10)
    c1 = s1.column(align=True)
    rest = s1.column(align=True)
    s2 = rest.split(factor=0.2889)
    c2 = s2.column(align=True)
    rest2 = s2.column(align=True)
    s3 = rest2.split(factor=0.1406)
    c3 = s3.column(align=True)
    rest3 = s3.column(align=True)
    s4 = rest3.split(factor=0.2909)
    c4 = s4.column(align=True)
    rest4 = s4.column(align=True)
    s5 = rest4.split(factor=0.3590)
    c5 = s5.column(align=True)
    c6 = s5.column(align=True)
    return c1, c2, c3, c4, c5, c6


def _draw_settings_item(cols, prefs, iid, ru, en):
    c1, c2, c3, c4, c5, c6 = cols

    arow = c1.row(align=True)
    arow.alignment = 'CENTER'
    up = arow.operator("draft.move_item", text="↑")
    up.item = iid
    up.delta = -1
    down = arow.operator("draft.move_item", text="↓")
    down.item = iid
    down.delta = 1

    nrow = c2.row(align=True)
    nrow.alignment = 'CENTER'
    nrow.operator("draft.info_%s" % iid,
                  text=_item_ui_name(prefs, iid, ru, en),
                  emboss=False)

    srow = c3.row(align=True)
    srow.alignment = 'CENTER'
    srow.prop(prefs, "item_%s_visible" % iid, text="")

    trow = c4.row(align=True)
    trow.alignment = 'CENTER'
    trow.prop(prefs, "item_%s_notitle" % iid, text="")

    prow = c5.row(align=True)
    prow.alignment = 'CENTER'
    if _ITEM_HAS_PARAMS.get(iid, False):
        prow.prop(prefs, "item_%s_params" % iid, text="")

    tid = getattr(prefs, "item_%s_tab" % iid, "")
    tab_obj = next((t for t in prefs.tabs if t.tab_id == tid), None)
    tname = _tab_title(prefs, tab_obj) if tab_obj else "—"
    tabrow = c6.row(align=True)
    tabrow.alignment = 'CENTER'
    op = tabrow.operator("draft.item_tab", text=tname)
    op.item = iid


class DRAFT_PT_settings(Panel):
    bl_label = "Brekhilda Settings"
    bl_idname = "DRAFT_PT_settings"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'WINDOW'
    bl_ui_units_x = 30

    def draw(self, context):
        try:
            prefs = _prefs(context)
            layout = self.layout
            layout.scale_y = 0.9
            layout.prop(prefs, "language", text=_t(prefs, "Язык", "Language"))
            layout.separator()
            layout.label(text=_t(prefs, "Вкладки", "Tabs"))
            for t in prefs.tabs:
                row = layout.row(align=True)
                row.prop(t, "visible", text="")
                row.prop(t, "name", text="")
                if len(prefs.tabs) > 1:
                    op = row.operator("draft.remove_tab", text="×")
                    op.tab_id = t.tab_id
            layout.operator("draft.add_tab",
                            text=_t(prefs, "+ Вкладка", "+ Tab"))
            layout.separator()
            h1, h2, h3, h4, h5, h6 = _settings_columns(layout)
            hr = h1.row(align=True)
            hr.alignment = 'CENTER'
            hr.label(text="↑↓")
            hr = h2.row(align=True)
            hr.alignment = 'CENTER'
            hr.label(text=_t(prefs, "Название", "Name"))
            hr = h3.row(align=True)
            hr.alignment = 'CENTER'
            hr.label(text=_t(prefs, "Показ", "Show"))
            hr = h4.row(align=True)
            hr.alignment = 'CENTER'
            hr.label(text=_t(prefs, "Без названия", "No title"))
            hr = h5.row(align=True)
            hr.alignment = 'CENTER'
            hr.label(text=_t(prefs, "Параметры", "Params"))
            hr = h6.row(align=True)
            hr.alignment = 'CENTER'
            hr.label(text=_t(prefs, "Вкладка", "Tab"))

            groups = {}
            for entry in _ITEM_DEFS:
                tid = getattr(prefs, "item_%s_tab" % entry[0], "")
                groups.setdefault(tid, []).append(entry)

            for t in prefs.tabs:
                entries = groups.pop(t.tab_id, [])
                if not entries:
                    continue
                entries.sort(key=lambda x: getattr(
                    prefs, "item_%s_order" % x[0], 0))
                layout.separator(factor=0.4)
                grow = layout.row(align=True)
                grow.label(text=_tab_title(prefs, t))
                grow.label(text="─" * 44)
                for iid, ru, en in entries:
                    _draw_settings_item(
                        _settings_columns(layout), prefs, iid, ru, en)

            for tid, entries in groups.items():
                if not entries:
                    continue
                layout.separator(factor=0.4)
                grow = layout.row(align=True)
                grow.label(text="—")
                grow.label(text="─" * 44)
                for iid, ru, en in entries:
                    _draw_settings_item(
                        _settings_columns(layout), prefs, iid, ru, en)
        except Exception:
            import traceback
            traceback.print_exc()
            self.layout.label(text="Settings error")


# ===========================================================================
#  6. Регистрация
# ===========================================================================

def _mn_paint_object_folders(obj):
    try:
        if not getattr(bpy.context.scene, "mn_auto_color", True):
            return
        ns = _MN
        fn = ns.get("paint_project") if ns else None
        if fn is not None:
            fn(obj)
    except Exception:
        pass


class DRAFT_OT_set_color(Operator):
    bl_idname = "draft.set_color"
    bl_label = "Цвет объекта"
    bl_description = "Покрасить выделенные объекты в цвет из палитры"
    bl_options = {'REGISTER', 'UNDO'}

    index: IntProperty(default=0)

    def execute(self, context):
        s = _settings(context)
        if not (0 <= self.index < len(s.palette)):
            return {'CANCELLED'}
        col = tuple(s.palette[self.index].color)
        objs = list(context.selected_objects)
        if not objs and context.active_object:
            objs = [context.active_object]
        done = 0
        for obj in objs:
            try:
                obj.color = col
                _mn_paint_object_folders(obj)
                done += 1
            except Exception:
                pass
        try:
            for area in context.screen.areas:
                if area.type != 'VIEW_3D':
                    continue
                for space in area.spaces:
                    if space.type == 'VIEW_3D':
                        space.shading.color_type = 'OBJECT'
        except Exception:
            pass
        if done:
            self.report({'INFO'}, "Цвет назначен: %d" % done)
        else:
            self.report({'WARNING'}, "Выделите объекты")
        return {'FINISHED'}


class DRAFT_OT_add_color(Operator):
    bl_idname = "draft.add_color"
    bl_label = "Добавить цвет"
    bl_description = "Добавить новый цвет в палитру"
    bl_options = {'REGISTER', 'UNDO'}

    color: FloatVectorProperty(
        name="Цвет",
        subtype='COLOR',
        size=4,
        min=0.0, max=1.0,
        default=(0.2, 0.5, 0.9, 1.0),
    )

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=220)

    def draw(self, context):
        self.layout.prop(self, "color", text="")

    def execute(self, context):
        s = _settings(context)
        it = s.palette.add()
        it.color = self.color
        _build_swatches(s)
        return {'FINISHED'}


def _key_loop(ob, dg, off, ring_off=1.0, bridge_w=2.0):
    """Контур ключа: основная пластина с отступом + кольцо с мостиком."""
    x0, x1, y0, y1, z0, z1 = _obb_world(ob)
    maxdim = max(x1 - x0, y1 - y0)
    res = min(0.5, max(0.2, maxdim / 700.0))
    mask, gx0, gy0, mz0 = _backing_mask(ob, dg, res, 0.0)
    if not mask.any():
        return None
    dist = np.sqrt(_dt2d(~mask)) * res
    loops = []
    inside = None
    for cur_off in (float(off), float(off) * 0.5, 0.0):
        inside = dist >= max(cur_off, res * 0.5)
        loops = _backing_loops(inside)
        if loops:
            break
    if not loops or inside is None:
        return None
    holes = []
    try:
        h, w = mask.shape
        for loop in _backing_loops(~mask):
            if any(iy <= 0 or iy >= h or ix <= 0 or ix >= w
                   for (iy, ix) in loop):
                continue
            hp = np.array([[gx0 + gx * res, gy0 + gy * res]
                           for (gy, gx) in loop], np.float64)
            if len(hp) < 6:
                continue
            cx = float(hp[:, 0].mean())
            cy = float(hp[:, 1].mean())
            r = float(np.sqrt((hp[:, 0] - cx) ** 2 +
                              (hp[:, 1] - cy) ** 2).max())
            max_r = max(3.0, min(12.0, maxdim * 0.08))
            if 0.0 < r <= max_r:
                holes.append((cx, cy, r))
    except Exception:
        holes = []
    combined = inside.copy()
    ys, xs = np.nonzero(inside)
    if len(xs):
        pcx = gx0 + float(xs.mean()) * res
        pcy = gy0 + float(ys.mean()) * res
    else:
        pcx = pcy = 0.0
    h, w = mask.shape
    yy, xx = np.mgrid[0:h, 0:w]
    for (hx, hy, hr) in holes:
        r = hr + max(0.0, float(ring_off))
        cxi = (hx - gx0) / res
        cyi = (hy - gy0) / res
        ri = r / res
        combined |= ((xx - cxi) ** 2 + (yy - cyi) ** 2) <= ri * ri
        dx = pcx - hx
        dy = pcy - hy
        l2 = dx * dx + dy * dy
        if l2 > 1e-9:
            px = gx0 + xx * res
            py = gy0 + yy * res
            t = ((px - hx) * dx + (py - hy) * dy) / l2
            np.clip(t, 0.0, 1.0, out=t)
            ddx = px - (hx + t * dx)
            ddy = py - (hy + t * dy)
            half = max(0.1, float(bridge_w)) * 0.5
            combined |= (ddx * ddx + ddy * ddy) <= half * half
    loops = _backing_loops(combined)
    if not loops:
        return None
    loops.sort(key=len, reverse=True)
    pts = np.array([[gx0 + gx * res, gy0 + gy * res]
                    for (gy, gx) in loops[0]], np.float64)
    pts = _resample_loop(pts, 160)
    pts = _smooth_loop(pts, 3)
    return pts, mz0


class DRAFT_OT_make_key(Operator):
    bl_idname = "draft.make_key"
    bl_label = "Создать ключ"
    bl_description = ("Плоский ключ по силуэту: заливка, экструзия, "
                      "энгон и инсет, без шипов")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        s = _settings(context)
        objs = [o for o in context.selected_objects if o.type == 'MESH'
                and not o.name.startswith(("Backing_", "Key_", "KeyCurve_"))]
        if not objs and context.active_object is not None and \
                context.active_object.type == 'MESH' and \
                not context.active_object.name.startswith(("Backing_", "Key_")):
            objs = [context.active_object]
        if not objs:
            self.report({'ERROR'}, "Выделите модель")
            return {'CANCELLED'}
        off = max(0.0, float(s.key_offset))
        height = max(0.2, float(s.key_height))
        overlap = max(0.0, float(s.key_overlap))
        dg = context.evaluated_depsgraph_get()
        made = 0
        for ob in objs:
            try:
                res = _key_loop(ob, dg, off, float(s.key_ring_off), float(s.key_bridge))
            except Exception:
                res = None
            if res is None:
                continue
            pts, z0 = res
            ztop = z0 + overlap
            nm_plate = "Key_%s" % ob.name
            nm_curve = "KeyCurve_%s" % ob.name
            for nm in (nm_plate, nm_curve, nm_curve + "_B"):
                old = bpy.data.objects.get(nm)
                if old is not None:
                    bpy.data.objects.remove(old, do_unlink=True)
            try:
                bm = bmesh.new()
                vs = [bm.verts.new((float(x), float(y), ztop))
                      for x, y in pts]
                top = bm.faces.new(vs)
                ret = bmesh.ops.extrude_face_region(bm, geom=[top])
                nv = [e for e in ret['geom']
                      if isinstance(e, bmesh.types.BMVert)]
                bmesh.ops.translate(bm, verts=nv, vec=(0.0, 0.0, -height))
                bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
                me = bpy.data.meshes.new(nm_plate)
                bm.to_mesh(me)
                bm.free()
                ko = bpy.data.objects.new(nm_plate, me)
                context.scene.collection.objects.link(ko)
                for cname, cz in ((nm_curve, ztop),
                                  (nm_curve + "_B", ztop - height)):
                    cu = bpy.data.curves.new(cname, 'CURVE')
                    cu.dimensions = '3D'
                    sp = cu.splines.new('POLY')
                    sp.points.add(len(pts) - 1)
                    for i in range(len(pts)):
                        sp.points[i].co = (float(pts[i][0]),
                                           float(pts[i][1]), cz, 1.0)
                    sp.use_cyclic_u = True
                    co = bpy.data.objects.new(cname, cu)
                    context.scene.collection.objects.link(co)
                try:
                    ob["draft_key_rise"] = max(0.0, height - overlap)
                    ob["draft_key_height"] = height
                    ob["draft_key_overlap"] = overlap
                    ob["draft_key_object"] = nm_plate
                except Exception:
                    pass
                made += 1
            except Exception:
                pass
        if not made:
            self.report({'ERROR'}, "Не удалось построить ключ")
            return {'CANCELLED'}
        self.report({'INFO'}, "Ключей создано: %d" % made)
        return {'FINISHED'}


class DRAFT_OT_flatten_bottom(Operator):
    bl_idname = "draft.flatten_bottom"
    bl_label = "Плоское дно"
    bl_description = "Опустить и выровнять нижнюю часть модели в плоскости"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        s = _settings(context)
        pct = max(1, min(90, int(s.flat_percent))) / 100.0
        objs = [o for o in context.selected_objects if o.type == 'MESH']
        if not objs and context.active_object and \
                context.active_object.type == 'MESH':
            objs = [context.active_object]
        done = 0
        for obj in objs:
            try:
                mw = obj.matrix_world
                inv = mw.inverted()
                verts = obj.data.vertices
                zs = [(mw @ v.co).z for v in verts]
                if not len(zs):
                    continue
                zmin = min(zs)
                zmax = max(zs)
                if zmax - zmin < 1e-9:
                    continue
                thr = zmin + (zmax - zmin) * pct
                for v, z in zip(verts, zs):
                    if z <= thr + 1e-9:
                        w = mw @ v.co
                        w.z = zmin
                        v.co = inv @ w
                obj.data.update()
                done += 1
            except Exception:
                pass
        if done:
            self.report({'INFO'}, "Дно выровнено: %d" % done)
        else:
            self.report({'WARNING'}, "Выделите меш-модель")
        return {'FINISHED'}


class DRAFT_OT_loop_curves(Operator):
    bl_idname = "draft.loop_curves"
    bl_label = "Кривые по петлям"
    bl_description = "Создать кривые по контуру плоских верхней и нижней граней"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        objs = [o for o in context.selected_objects if o.type == 'MESH']
        if not objs and context.active_object is not None and \
                context.active_object.type == 'MESH':
            objs = [context.active_object]
        if not objs:
            self.report({'ERROR'}, "Выделите меш")
            return {'CANCELLED'}
        made = 0
        for obj in objs:
            prefix = "LoopCurve_%s" % obj.name
            for nm in list(bpy.data.objects.keys()):
                if nm.startswith(prefix):
                    bpy.data.objects.remove(bpy.data.objects[nm],
                                            do_unlink=True)
            bm = bmesh.new()
            bm.from_mesh(obj.data)
            idx = 0
            for f in bm.faces:
                try:
                    if len(f.verts) < 5:
                        continue
                    if abs(float(f.normal.z)) < 0.9:
                        continue
                    pts = [obj.matrix_world @ v.co for v in f.verts]
                    zc = sum(p.z for p in pts) / len(pts)
                    name = "%s_%d" % (prefix, idx)
                    cu = bpy.data.curves.new(name, 'CURVE')
                    cu.dimensions = '3D'
                    sp = cu.splines.new('POLY')
                    sp.points.add(len(pts) - 1)
                    for i, pnt in enumerate(pts):
                        sp.points[i].co = (pnt.x, pnt.y, zc, 1.0)
                    sp.use_cyclic_u = True
                    co = bpy.data.objects.new(name, cu)
                    context.scene.collection.objects.link(co)
                    idx += 1
                    made += 1
                except Exception:
                    pass
            bm.free()
        if not made:
            self.report({'ERROR'}, "Не нашёл плоских петель")
            return {'CANCELLED'}
        self.report({'INFO'}, "Кривых создано: %d" % made)
        return {'FINISHED'}


class DRAFT_OT_mold_paint(Operator):
    bl_idname = "brekhilda.mn_paint_folders"
    bl_label = "Красить папки"
    bl_description = "Покрасить папку проекта и её подпапки в цвет выбранных фигурок"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        ns = _MN
        fn = ns.get("paint_project") if ns else None
        if fn is None:
            self.report({'ERROR'}, "MoldNamer не загружен")
            return {'CANCELLED'}
        objs = [o for o in context.selected_objects if o.type == 'MESH']
        if not objs and context.active_object is not None and \
                context.active_object.type == 'MESH':
            objs = [context.active_object]
        if not objs:
            self.report({'WARNING'}, "Выделите меши")
            return {'CANCELLED'}
        done = 0
        for o in objs:
            try:
                fn(o)
                done += 1
            except Exception:
                pass
        _redraw_all()
        self.report({'INFO'}, "Папок покрашено: %d" % done)
        return {'FINISHED' if done else 'CANCELLED'}


class DRAFT_OT_mold_learn(Operator):
    bl_idname = "brekhilda.mn_learn_existing"
    bl_label = "Обучить на имеющихся"
    bl_description = "Добавить геометрию выделенных объектов в память по их классу/префиксу"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        ns = _MN
        fn = ns.get("_mn_learn_sample") if ns else None
        if fn is None:
            self.report({'ERROR'}, "MoldNamer не загружен")
            return {'CANCELLED'}
        objs = [o for o in context.selected_objects if o.type == 'MESH']
        if not objs:
            objs = [o for o in context.scene.objects if o.type == 'MESH']
        prefixes = (
            ("PRT_", "PRT"), ("MFW_", "MFW"), ("FW_", "FW"),
            ("MDL_", "MDL"), ("BP_", "BP"), ("BOOL_", "BOOL"),
            ("BAK_", "BAK"),
        )
        done = 0
        for obj in objs:
            cls = obj.get("mn_class")
            if not cls:
                up = obj.name.upper()
                for pref, code in prefixes:
                    if up.startswith(pref):
                        cls = code
                        break
            if not cls:
                continue
            try:
                obj["mn_class"] = cls
                obj["mn_conf"] = max(float(obj.get("mn_conf", 0.0)), 1.0)
                fn(obj, cls)
                done += 1
            except Exception:
                pass
        _redraw_all()
        self.report({'INFO'}, "В память добавлено: %d" % done)
        return {'FINISHED' if done else 'CANCELLED'}


MOLD_RULES_VERSION = 1
MOLD_RULE_COUNT = 8


def _bk_scan30(obj, mdl_max=0.0, mdl_tris=0):
    me = obj.data
    me.calc_loop_triangles()
    tris = len(me.loop_triangles)
    verts = len(me.vertices)
    bm = bmesh.new()
    try:
        bm.from_mesh(me)
        try:
            dim = max(obj.dimensions.x, obj.dimensions.y, obj.dimensions.z, 1e-6)
            bmesh.ops.remove_doubles(bm, verts=list(bm.verts),
                                     dist=max(1e-6, dim * 1e-6))
        except Exception:
            pass
        bm.transform(obj.matrix_world)
        bm.normal_update()
        bm.faces.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        area = 0.0
        flat = 0.0
        bottom = 0.0
        zmin = min((v.co.z for v in bm.verts), default=0.0)
        zmax = max((v.co.z for v in bm.verts), default=0.0)
        zspan = max(zmax - zmin, 1e-9)
        for f in bm.faces:
            a = f.calc_area()
            area += a
            n = f.normal
            if max(abs(n.x), abs(n.y), abs(n.z)) > 0.9:
                flat += a
                if (f.calc_center_median().z - zmin) < zspan * 0.06:
                    bottom += a
        vol = abs(bm.calc_volume(signed=False))
        edge_total = len(bm.edges)
        boundary = sum(1 for e in bm.edges if len(e.link_faces) == 1)
        nonmanifold = sum(1 for e in bm.edges if len(e.link_faces) > 2)
        seen = set()
        islands = 0
        for f in bm.faces:
            if f in seen:
                continue
            islands += 1
            stack = [f]
            seen.add(f)
            while stack:
                cur = stack.pop()
                for e in cur.edges:
                    for nf in e.link_faces:
                        if nf not in seen:
                            seen.add(nf)
                            stack.append(nf)
        sharp_area = 0.0
        for e in bm.edges:
            if len(e.link_faces) == 2:
                try:
                    angle = e.calc_face_angle(0.0)
                except Exception:
                    angle = 0.0
                if angle > 0.785:
                    sharp_area += e.link_faces[0].calc_area() * 0.5
        under_area = sum(f.calc_area() for f in bm.faces if f.normal.z < -0.2)
    finally:
        bm.free()
    dims = obj.dimensions
    maxdim = max(dims.x, dims.y, dims.z)
    flat_ratio = flat / area if area > 0 else 0.0
    bottom_ratio = bottom / area if area > 0 else 0.0
    shell = (2.0 * vol / area) if area > 0 else 0.0
    cyl = (min(dims.x, dims.y) / max(dims.x, dims.y, 1e-9))
    size_rel = (maxdim / mdl_max) if mdl_max > 0 else 1.0
    poly_rel = (tris / float(mdl_tris)) if mdl_tris > 0 else 1.0
    gap = max(0.0, (maxdim - mdl_max) * 0.5) if mdl_max > 0 else 0.0
    extra = [float(tris), flat_ratio, bottom_ratio, shell,
             boundary / float(edge_total or 1),
             nonmanifold / float(edge_total or 1), cyl,
             size_rel, poly_rel, gap,
             float(islands), sharp_area / float(area or 1.0),
             under_area / float(area or 1.0)]
    feats20 = list(obj.get("mn_feats") or [])
    feats20 = (feats20 + [0.0] * 20)[:20]
    obj["mn_feats30"] = feats20 + extra
    return {"tris": tris, "verts": verts, "dims": dims, "maxdim": maxdim,
            "flat": flat_ratio, "bottom": bottom_ratio, "shell": shell,
            "boundary": boundary / float(edge_total or 1), "cyl": cyl,
            "size_rel": size_rel, "poly_rel": poly_rel, "gap": gap,
            "islands": islands, "sharp": sharp_area / float(area or 1.0),
            "undercut": under_area / float(area or 1.0)}


def _bk_apply_rules(objs):
    objs = [o for o in objs if o.type == 'MESH']
    mdls = [o for o in objs if str(o.get("mn_class", "")) == "MDL"]
    if mdls:
        mdl_max = max(max(o.dimensions) for o in mdls)
        mdl_tris = max((len(o.data.polygons) for o in mdls), default=0)
    else:
        mdl_max = max((max(o.dimensions) for o in objs), default=0.0)
        mdl_tris = max((len(o.data.polygons) for o in objs), default=0)
    changed = 0
    for obj in objs:
        cls0 = str(obj.get("mn_class", ""))
        if cls0 in ("BOOL", "BP"):
            continue
        f = _bk_scan30(obj, mdl_max, mdl_tris)
        cls = None
        conf = 0.0
        rule = ""
        complex_model = (f["islands"] >= 4 or f["sharp"] >= 0.10)
        # FW: тонкая стенка/фланец/плоскости/втулка
        if not complex_model and f["shell"] <= 2.4 and f["flat"] >= 0.12:
            cls, conf, rule = "FW", 0.97, "fw_thin_flat"
        elif not complex_model and f["flat"] >= 0.50 and f["shell"] <= 6.0:
            cls, conf, rule = "FW", 0.94, "fw_flat_plate"
        elif (not complex_model and f["cyl"] >= 0.85 and f["flat"] >= 0.15
              and f["shell"] >= 2.0
              and max(f["dims"]) / max(sorted(f["dims"])[1], 1e-9) >= 1.15):
            cls, conf, rule = "FW", 0.90, "fw_bushing"
        elif (not complex_model and f["size_rel"] >= 1.0
              and 2.0 <= f["gap"] <= 6.0
              and f["shell"] <= 5.0 and f["flat"] >= 0.08):
            cls, conf, rule = "FW", 0.88, "fw_around_mdl"
        # PRT: заметно меньше основной модели
        elif (f["size_rel"] <= 0.40 and f["poly_rel"] <= 0.50
              and f["tris"] < 200000):
            cls, conf, rule = "PRT", 0.82, "part_smaller_than_mdl"
        # MDL: высокополигональная или открытая скульптура
        elif (f["tris"] >= 200000
              or (f["boundary"] > 0.25 and f["flat"] < 0.12)
              or f["sharp"] >= 0.10):
            cls, conf, rule = "MDL", 0.90, "mdl_highpoly_or_open"
        if cls and cls != cls0:
            obj["mn_class"] = cls
            obj["mn_conf"] = conf
            obj["mn_rule"] = rule
            changed += 1
    return changed


class DRAFT_OT_mold_classify_rules(Operator):
    bl_idname = "brekhilda.mn_classify_rules"
    bl_label = "Разметить по правилам"
    bl_description = ("Beta: автоматически разметить и применить правила "
                      "FW/PRT/MDL. Надёжнее — вручную выбрать класс кнопками "
                      "ниже и нажать «Переименовать выбранные»")
    bl_options = {'REGISTER', 'UNDO'}

    scope: StringProperty(default='VISIBLE')

    def execute(self, context):
        ns = _MN
        if not ns:
            self.report({'ERROR'}, "MoldNamer не загружен")
            return {'CANCELLED'}
        scene = context.scene
        old_auto = bool(getattr(scene, "mn_auto_rename", True))
        try:
            scene.mn_auto_rename = False
            bpy.ops.brekhilda.mn_classify(scope=self.scope)
        finally:
            scene.mn_auto_rename = old_auto
        objs = ([o for o in context.scene.objects if o.type == 'MESH']
                if self.scope == 'VISIBLE'
                else [o for o in context.selected_objects if o.type == 'MESH'])
        changed = _bk_apply_rules(objs)
        try:
            visible = {c.code for c in getattr(_prefs(context), "mold_classes", [])
                       if c.visible}
            if visible:
                for obj in objs:
                    cls = str(obj.get("mn_class", ""))
                    if cls and cls not in visible:
                        obj.pop("mn_class", None)
                        obj.pop("mn_conf", None)
                        obj["mn_rule"] = "hidden_class"
        except Exception:
            pass
        renamed = 0
        if old_auto:
            try:
                bpy.ops.brekhilda.mn_rename(
                    scope='ALL' if self.scope == 'VISIBLE' else 'SELECTED',
                    only_confident=True,
                )
                renamed = len(scene.get("mn_undo", []))
            except Exception:
                pass
        self.report({'INFO'},
                    "Готово. Правил: %d; изменено: %d; переименовано: %d" %
                    (MOLD_RULE_COUNT, changed, renamed))
        return {'FINISHED'}


class DRAFT_OT_mold_add_class(Operator):
    bl_idname = "brekhilda.mn_add_class"
    bl_label = "Добавить класс"
    bl_description = "Создать новый класс переименования"
    bl_options = {'REGISTER', 'UNDO'}

    code: StringProperty(name="Префикс", default="")
    letters: BoolProperty(name="Буквы A/B", default=True)
    folder: BoolProperty(name="Создавать папку", default=True)
    color: BoolProperty(name="Красить папку", default=True)

    def invoke(self, context, event):
        if not self.code:
            self.code = "CLASS"
        return context.window_manager.invoke_props_dialog(self, width=260)

    def execute(self, context):
        prefs = _prefs(context)
        if prefs is _FALLBACK:
            return {'CANCELLED'}
        _ensure_mold_classes(prefs)
        code = re.sub(r"[^A-Za-z0-9_]+", "_", self.code).strip("_").upper()
        if not code:
            code = "CLASS"
        used = {c.code for c in prefs.mold_classes}
        base_code = code
        i = 2
        while code in used:
            code = "%s_%d" % (base_code, i)
            i += 1
        c = prefs.mold_classes.add()
        c.code = code
        c.name = code
        c.letters = bool(self.letters)
        c.folder = bool(self.folder)
        c.color = bool(self.color)
        c.visible = True
        c.builtin = False
        c.order = len(prefs.mold_classes)
        _redraw_all()
        self.report({'INFO'}, "Класс добавлен: %s" % code)
        return {'FINISHED'}


class DRAFT_OT_mold_remove_class(Operator):
    bl_idname = "brekhilda.mn_remove_class"
    bl_label = "Удалить класс"
    bl_description = "Удалить класс и его примеры из памяти"
    bl_options = {'REGISTER', 'UNDO'}

    code: StringProperty(default="")

    def execute(self, context):
        prefs = _prefs(context)
        if prefs is _FALLBACK:
            return {'CANCELLED'}
        idx = None
        for i, c in enumerate(prefs.mold_classes):
            if c.code == self.code:
                idx = i
                break
        if idx is None:
            return {'CANCELLED'}
        prefs.mold_classes.remove(idx)
        try:
            if os.path.exists(_MN_MEMORY_PATH):
                import json as _json
                with open(_MN_MEMORY_PATH, encoding="utf-8") as f:
                    data = _json.load(f)
                data = [x for x in data if str(x.get("class")) != self.code]
                with open(_MN_MEMORY_PATH, "w", encoding="utf-8") as f:
                    _json.dump(data, f, ensure_ascii=False)
        except Exception:
            pass
        _redraw_all()
        self.report({'INFO'}, "Класс удалён: %s" % self.code)
        return {'FINISHED'}


class DRAFT_OT_mold_force_custom(Operator):
    bl_idname = "brekhilda.mn_force_custom"
    bl_label = "Назначить класс"
    bl_description = ("Ручной режим: назначить класс выделенным мешам. "
                      "Если включено «Сразу переименовывать» — сразу переименует "
                      "и разложит по папкам")
    bl_options = {'REGISTER', 'UNDO'}

    code: StringProperty(default="")

    def execute(self, context):
        ns = _MN
        if not ns:
            self.report({'ERROR'}, "Переименовать не загружен")
            return {'CANCELLED'}
        prefs = _prefs(context)
        item = None
        for c in getattr(prefs, "mold_classes", []):
            if c.code == self.code:
                item = c
                break
        if item is None:
            self.report({'ERROR'}, "Класс не найден")
            return {'CANCELLED'}
        objs = [o for o in context.selected_objects if o.type == 'MESH']
        if not objs and context.active_object is not None and \
                context.active_object.type == 'MESH':
            objs = [context.active_object]
        if not objs:
            self.report({'WARNING'}, "Выделите меши")
            return {'CANCELLED'}
        scene = context.scene
        auto = bool(getattr(scene, "mn_auto_rename", True))
        use_existing = bool(getattr(scene, "mn_use_existing", True))
        auto_color = bool(getattr(scene, "mn_auto_color", True))
        prefix = {"MFW": "mFW"}.get(self.code, self.code)
        taken = {o.name for o in bpy.data.objects}
        done = []
        for i, obj in enumerate(objs):
            obj["mn_class"] = self.code
            obj["mn_conf"] = 1.0
            try:
                ns["_mn_learn_sample"](obj, self.code)
            except Exception:
                pass
            if not auto:
                continue
            base = ns["context_name_for"](obj)
            if use_existing and ns["_mn_good_object_name"](obj.name):
                base = ns["_mn_existing_name"](obj.name)
            maxb = max(5, 13 - len(prefix) - (2 if item.letters else 0))
            base = ns["_mn_shorten_name"](base, maxb)
            if item.letters:
                new = "%s_%s_%s" % (prefix, base, ns["letter_for"](i))
            else:
                new = "%s_%s" % (prefix, base)
            taken.discard(obj.name)
            new = ns["unique_name"](new, taken)
            taken.add(new)
            old_obj = obj.name
            old_data = obj.data.name if obj.data else ""
            old_colls = [c.name for c in obj.users_collection]
            proj = ns["project_collection"](obj)
            if item.folder and proj is not None and \
                    bool(getattr(scene, "mn_split_folders", True)):
                abbr = ns["project_abbr"](proj)
                full = "%s_%s" % (prefix, abbr) if abbr else prefix
                coll = ns["ensure_child"](proj, full, None, role=self.code)
                ns["move_to_collection"](obj, coll)
                if item.color and auto_color:
                    try:
                        coll.color_tag = ns["nearest_tag"](ns["object_rgb"](obj))
                    except Exception:
                        pass
            if item.color and auto_color:
                try:
                    ns["paint_project"](obj)
                except Exception:
                    pass
            obj.name = new
            if obj.data and obj.data.users == 1:
                obj.data.name = new
            done.append((new, old_obj, old_data, old_colls))
        if done:
            try:
                hist = list(scene.get("mn_undo", []))
                hist.extend([list(x) for x in done])
                scene["mn_undo"] = hist
            except Exception:
                pass
        self.report({'INFO'}, "Класс %s: %d" % (self.code, len(objs)))
        return {'FINISHED'}


def _mn_source_objects(context):
    """Выделенные меши, а если ничего не выделено — все видимые меши сцены."""
    sel = [o for o in context.selected_objects if o.type == 'MESH']
    if sel:
        return sel
    out = []
    for o in context.scene.objects:
        if o.type != 'MESH':
            continue
        try:
            if o.visible_get():
                out.append(o)
        except Exception:
            out.append(o)
    return out


def _mn_folder_parent(obj):
    """Папка-родитель для операций с папками.

    Обычно это коллекция проекта (первого уровня). Если объект лежит в
    стандартной Collection, тоже используем её как папку, а сокращение берём
    из имени документа — иначе кнопки не работали бы в простых сценах.
    """
    ns = _MN
    try:
        proj = ns["project_collection"](obj)
    except Exception:
        proj = None
    if proj is not None:
        try:
            return proj, str(ns["project_abbr"](proj))
        except Exception:
            return proj, ""
    try:
        near = ns["nearest_collection"](obj)
        root = bpy.context.scene.collection
        # Если объект уже лежит в подпапке класса (FW_..., MDL_...) под
        # стандартной Collection, поднимаемся к самой Collection.
        try:
            pm = ns["_parent_map"]()
            ours = ns["OUR_SUBCOLLECTIONS"]
            while (near is not None and near != root
                   and (near.get("mn_role") in ours or near.name in ours)):
                near = pm.get(near)
        except Exception:
            pass
        if near is not None and near != root:
            try:
                abbr = ns["abbreviate"](ns["clean_name"](ns["doc_stem"]()))
            except Exception:
                abbr = ""
            return near, abbr
    except Exception:
        pass
    return None, ""


def _mn_class_folder(parent, abbr, cls, backup=False):
    ns = _MN
    if parent is None:
        return None
    if not bool(getattr(bpy.context.scene, "mn_split_folders", True)):
        return parent
    name = "Backup" if backup else {"MFW": "FW", "BAK": "Backup"}.get(cls, cls)
    full = "%s_%s" % (name, abbr) if abbr else name
    color = "COLOR_08" if name == "Backup" else None
    return ns["ensure_child"](parent, full, color, role=name)


class DRAFT_OT_mn_create_folders(Operator):
    bl_idname = "brekhilda.mn_create_folders"
    bl_label = "Создать папки"
    bl_description = ("Создать подпапки классов (FW, MDL, BP, …) в папках "
                      "проектов. Объекты не перемещаются и не переименовываются.")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        ns = _MN
        if not ns:
            self.report({'ERROR'}, "Переименовать не загружен")
            return {'CANCELLED'}
        scene = context.scene
        if not bool(getattr(scene, "mn_split_folders", True)):
            self.report({'INFO'},
                        "Режим «всё в одной папке»: подпапки не создаются")
            return {'FINISHED'}
        objs = _mn_source_objects(context)
        if not objs:
            self.report({'WARNING'}, "В сцене нет мешей")
            return {'CANCELLED'}
        prefs = _prefs(context)
        try:
            _ensure_mold_classes(prefs)
        except Exception:
            pass
        codes = [str(c.code) for c in getattr(prefs, "mold_classes", [])
                 if bool(c.visible)]
        if not codes:
            # Если настройки ещё не загрузились — создаём стандартный набор.
            codes = ["FW", "MDL", "BP", "BOOL", "MFW", "PRT", "BAK"]

        # Сокращения и транслит — как при переименовании.
        projects = []
        for obj in objs:
            try:
                proj = ns["project_collection"](obj)
            except Exception:
                proj = None
            if proj is not None and proj not in projects:
                projects.append(proj)
        try:
            ns["assign_abbrs"](projects)
            if bool(getattr(scene, "mn_translit_folders", True)):
                ns["translit_projects"](projects)
        except Exception:
            pass

        parents = []
        for obj in objs:
            parent, abbr = _mn_folder_parent(obj)
            if parent is not None and all(parent != p for p, _a in parents):
                parents.append((parent, abbr))
        if not parents:
            self.report({'WARNING'},
                        "Не найдено папок проектов — объекты лежат в корне сцены")
            return {'CANCELLED'}

        created = 0
        for parent, abbr in parents:
            for code in codes:
                full = ("%s_%s" % ({"MFW": "FW", "BAK": "Backup"}.get(code, code),
                                    abbr) if abbr else
                        {"MFW": "FW", "BAK": "Backup"}.get(code, code))
                role = {"MFW": "FW", "BAK": "Backup"}.get(code, code)
                existed = any(
                    (ch.get("mn_role") == role or ch.name == full)
                    for ch in parent.children)
                color = "COLOR_08" if role == "Backup" else None
                ns["ensure_child"](parent, full, color, role=role)
                if not existed:
                    created += 1
        self.report({'INFO'},
                    "Папок создано: %d; проектов: %d" % (created, len(parents)))
        return {'FINISHED'}


class DRAFT_OT_mn_distribute_folders(Operator):
    bl_idname = "brekhilda.mn_distribute_folders"
    bl_label = "Распределить по папкам"
    bl_description = ("Разложить уже размеченные объекты по папкам классов "
                      "(FW, MDL, BP, …) без переименования. Если выделены "
                      "объекты — только выделенные, иначе все видимые.")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        ns = _MN
        if not ns:
            self.report({'ERROR'}, "Переименовать не загружен")
            return {'CANCELLED'}
        scene = context.scene
        objs = _mn_source_objects(context)
        if not objs:
            self.report({'WARNING'}, "В сцене нет мешей")
            return {'CANCELLED'}
        try:
            projects = []
            for obj in objs:
                proj = ns["project_collection"](obj)
                if proj is not None and proj not in projects:
                    projects.append(proj)
            ns["assign_abbrs"](projects)
            if bool(getattr(scene, "mn_translit_folders", True)):
                ns["translit_projects"](projects)
        except Exception:
            pass

        moved = skipped = no_class = no_parent = 0
        auto_color = bool(getattr(scene, "mn_auto_color", True))
        for obj in objs:
            cls = obj.get("mn_class")
            if not cls:
                no_class += 1
                continue
            parent, abbr = _mn_folder_parent(obj)
            if parent is None:
                no_parent += 1
                continue
            backup = False
            try:
                backup = bool(ns["is_backup_object"](obj))
            except Exception:
                pass
            if backup and str(cls) != "MDL":
                cls = "BAK"
                obj["mn_class"] = "BAK"
            target = _mn_class_folder(parent, abbr, str(cls), backup)
            if target is not None and ns["move_to_collection"](obj, target):
                moved += 1
                if auto_color:
                    try:
                        ns["paint_project"](obj)
                    except Exception:
                        pass
            else:
                skipped += 1
        self.report({'INFO'},
                    "Разложено: %d; уже на месте/пропущено: %d; без класса: %d"
                    % (moved, skipped, no_class))
        if moved == 0 and no_class:
            self.report({'WARNING'},
                        "Сначала разметьте объекты (кнопка «Разметить» или класс вручную)")
        return {'FINISHED'}


class DRAFT_OT_mold_toggle_class(Operator):
    bl_idname = "brekhilda.mn_toggle_class"
    bl_label = "Скрыть/показать класс"
    bl_description = "Скрыть класс из анализа или вернуть его"
    bl_options = {'REGISTER'}

    code: StringProperty(default="")

    def execute(self, context):
        prefs = _prefs(context)
        for c in getattr(prefs, "mold_classes", []):
            if c.code == self.code:
                c.visible = not c.visible
                _redraw_all()
                return {'FINISHED'}
        return {'CANCELLED'}


class DRAFT_OT_mold_examples_info(Operator):
    bl_idname = "brekhilda.mn_examples_info"
    bl_label = "Примеры"
    bl_description = "Сколько примеров этого класса сохранено в kNN-памяти"
    bl_options = {'REGISTER'}

    def execute(self, context):
        return {'FINISHED'}


class DRAFT_OT_mold_rules_info(Operator):
    bl_idname = "brekhilda.mn_rules_info"
    bl_label = "Правила"
    bl_description = "Сколько встроенных правил участвует в определении этого класса"
    bl_options = {'REGISTER'}

    def execute(self, context):
        return {'FINISHED'}


_classes = (
    DRAFT_PaletteColor,
    DraftFixSettings,
    DRAFT_OT_heightfield,
    DRAFT_OT_analyze,
    DRAFT_OT_analyze_hide,
    DRAFT_OT_zoom_red,
    DRAFT_OT_backing,
    DRAFT_OT_set_color,
    DRAFT_OT_mold_paint,
    DRAFT_OT_mold_learn,
    DRAFT_OT_mold_classify_rules,
    DRAFT_OT_mold_add_class,
    DRAFT_OT_mold_remove_class,
    DRAFT_OT_mold_force_custom,
    DRAFT_OT_mn_create_folders,
    DRAFT_OT_mn_distribute_folders,
    DRAFT_OT_mold_toggle_class,
    DRAFT_OT_mold_examples_info,
    DRAFT_OT_mold_rules_info,
    DRAFT_OT_add_color,
    DRAFT_OT_remove_color,
    DRAFT_OT_set_alpha,
    DRAFT_OT_clear_color,
    DRAFT_OT_flatten_bottom,
    DRAFT_OT_make_key,
    DRAFT_OT_loop_curves,
    BrekkaTab,
    BrekkaMoldClass,
    BrekkaQItem,
    BrekkaPreferences,
    DRAFT_OT_add_tab,
    DRAFT_OT_remove_tab,
    DRAFT_OT_collapse_tab,
    DRAFT_OT_toggle_tab,
    DRAFT_OT_item_tab,
    DRAFT_MT_item_tabs,
    DRAFT_OT_assign_item_tab,
    DRAFT_OT_move_item,
    DRAFT_OT_ui_settings,
    DRAFT_PT_settings,
    DRAFT_MT_remove_color,
    DRAFT_OT_toggle,
    DRAFT_OT_label_side,
    DRAFT_OT_dimensions,
    DRAFT_OT_outline,
    DRAFT_OT_engrave,
    DRAFT_MT_engrave_fonts,
    DRAFT_OT_engrave_set_font,
    DRAFT_OT_engrave_mode,
    DRAFT_OT_engrave_side,
    DRAFT_OT_cutter_ball,
    DRAFT_OT_cutter_flat,
    DRAFT_OT_cutter_v,
    DRAFT_OT_cutter_taper,
    DRAFT_OT_skirt_grow,
    DRAFT_OT_skirt_rebuild,
    DRAFT_OT_remesh_target,
    DRAFT_OT_print3d_hollow,
    DRAFT_OT_apply_all_modifiers,
    DRAFT_OT_apply_transforms,
    DRAFT_OT_origin_to_mass,
    DRAFT_OT_simplify,
    DRAFT_OT_smooth_red,
    DRAFT_OT_mn_settings,
    DRAFT_PT_mold_settings,
    BREKHILDA_MT_quick,
    DRAFT_PT_quick_settings,
    DRAFT_PT_quick_menu,
    DRAFT_OT_quick_settings,
    DRAFT_OT_quick_edge_mark,
    DRAFT_OT_quick_crease_read,
    DRAFT_OT_qk_move,
    DRAFT_OT_qk_edit,
    DRAFT_OT_qk_set_ctx,
    DRAFT_OT_qk_shift,
    DRAFT_OT_qk_toggle,
    DRAFT_OT_qk_remove_std,
    DRAFT_OT_qk_run,
    DRAFT_OT_qk_bool_auto,
    DRAFT_MT_qk_row,
    DRAFT_MT_qk_item,
    DRAFT_OT_qk_move_edge,
    DRAFT_MT_qk_grab,
    DRAFT_OT_qk_drag,
    DRAFT_OT_qk_add_crease,
    DRAFT_OT_qk_select_menu,
    DRAFT_OT_qk_option,
    DRAFT_OT_qk_label,
    DRAFT_OT_qk_remove,
    DRAFT_OT_reload_self,
    DRAFT_OT_reload_ready,
    DRAFT_PT_panel,
    *_INFO_OPS,
)


_QKM_GUARD_MENUS = frozenset((
    "SCREEN_MT_user_menu", "BREKHILDA_MT_quick", "DRAFT_PT_quick_menu"))
_USERPREF_BACKUP_DONE = False


def _backup_userpref_once():
    """Один раз за сессию сохранить копию userpref перед правкой клавиш."""
    global _USERPREF_BACKUP_DONE
    if _USERPREF_BACKUP_DONE or bpy.app.background:
        return
    _USERPREF_BACKUP_DONE = True
    try:
        cfg = bpy.utils.user_resource('CONFIG', create=False)
        if not cfg:
            return
        src = os.path.join(cfg, "userpref.blend")
        dst = os.path.join(cfg, "userpref.brekhilda-backup.blend")
        if not os.path.isfile(src) or os.path.exists(dst):
            return
        import shutil
        shutil.copy2(src, dst)
        print("Brekhilda: резервная копия настроек: %s" % dst)
    except Exception:
        pass


def _keymap_guard_signature(kmi):
    try:
        prop_name = getattr(kmi.properties, "name", "")
    except Exception:
        prop_name = ""
    return (kmi.type, kmi.value, bool(kmi.any), bool(kmi.shift), bool(kmi.ctrl),
            bool(kmi.alt), bool(kmi.oskey), getattr(kmi, "key_modifier", "NONE"),
            kmi.idname, prop_name)


def _keymap_guard_own(sig):
    return (sig[0] == 'Q' and sig[1] == 'PRESS' and not any(sig[2:7])
            and sig[8] in ("wm.call_menu", "wm.call_panel")
            and sig[9] in _QKM_GUARD_MENUS)


def _keymap_guard_snapshot():
    """Снимок активных пользовательских привязок до нашей операции."""
    try:
        kcs = bpy.context.window_manager.keyconfigs
        uk = getattr(kcs, "user", None)
        if uk is None:
            return None
        snap = {}
        for km in uk.keymaps:
            for kmi in km.keymap_items:
                if not kmi.active:
                    continue
                sig = _keymap_guard_signature(kmi)
                if _keymap_guard_own(sig):
                    continue
                key = (km.name,) + sig
                snap[key] = snap.get(key, 0) + 1
        return snap
    except Exception:
        return None


def _keymap_guard_restore(snap):
    """Вернуть всё, что было активно до операции и стало неактивно не нами."""
    if not snap:
        return 0
    try:
        kcs = bpy.context.window_manager.keyconfigs
        uk = getattr(kcs, "user", None)
        if uk is None:
            return 0
        current = {}
        items = []
        for km in uk.keymaps:
            for kmi in km.keymap_items:
                sig = _keymap_guard_signature(kmi)
                if _keymap_guard_own(sig):
                    continue
                key = (km.name,) + sig
                if kmi.active:
                    current[key] = current.get(key, 0) + 1
                items.append((key, kmi))
        need = {}
        for key, before in snap.items():
            missing = before - current.get(key, 0)
            if missing > 0:
                need[key] = missing
        restored = []
        for key, kmi in items:
            if need.get(key, 0) <= 0:
                continue
            try:
                kmi.active = True
                need[key] -= 1
                restored.append(key[1:])
            except Exception:
                pass
        if restored:
            sample = ", ".join("%s:%s" % (sig[0], sig[8]) for sig in restored[:4])
            print("Brekhilda: защита клавиш вернула %d привязк(и): %s"
                  % (len(restored), sample))
        return len(restored)
    except Exception:
        return 0


def _guarded_keymap(fn):
    def wrapper(*args, **kwargs):
        snap = _keymap_guard_snapshot()
        try:
            return fn(*args, **kwargs)
        finally:
            _keymap_guard_restore(snap)
    wrapper.__name__ = getattr(fn, "__name__", "guarded")
    wrapper.__doc__ = getattr(fn, "__doc__", None)
    return wrapper


def _quick_remove_keymap():
    """Убрать только наши Q-привязки и вернуть стандартные Q.

    Старый вариант обходил ВСЕ keymap'ы и падал при выходе из Blender на
    невалидном элементе. Теперь снимаем только то, что добавили сами.
    """
    for km, kmi in list(_QUICK_KM):
        try:
            km.keymap_items.remove(kmi)
        except Exception:
            pass
    _QUICK_KM.clear()
    for kmi, active in list(_QK_STD_DISABLED):
        try:
            kmi.active = active
        except Exception:
            pass
    _QK_STD_DISABLED.clear()

@_guarded_keymap
def _quick_refresh_keymap():
    _backup_userpref_once()
    _quick_remove_keymap()
    try:
        wm = bpy.context.window_manager
        kcs = getattr(wm, "keyconfigs", None)
        if kcs is None:
            return
        addon_kc = kcs.addon
        user_kc = kcs.user

        # В 0.9.x мы создавали пользовательскую карту Window только с Q.
        # Такая карта может заменить стандартную Window-карту целиком, из-за
        # чего пропадают Ctrl+S и служебный таймер отчётов (синяя полоска).
        # Удаляем её, если в ней нет ничего, кроме нашего Q, и переносим Q
        # в addon-карту Window — стандартные сочетания остаются на месте.
        try:
            if user_kc is not None:
                for _kc in (user_kc, addon_kc):
                    if _kc is None:
                        continue
                    ukm = _kc.keymaps.get("Window")
                    if ukm is None:
                        continue
                    only_ours = True
                    for ukmi in list(ukm.keymap_items):
                        try:
                            pn = getattr(ukmi.properties, "name", "")
                            ok = (ukmi.type == 'Q' and ukmi.value == 'PRESS'
                                  and not (ukmi.ctrl or ukmi.shift or ukmi.alt)
                                  and pn == "BREKHILDA_MT_quick")
                        except Exception:
                            ok = False
                        if not ok:
                            only_ours = False
                            break
                    if only_ours:
                        _kc.keymaps.remove(ukm)
        except Exception as ex:
            print("Brekhilda Q user-window cleanup failed:", ex)

        def _ensure(kc, km_name, space_type, menu_name):
            if kc is None:
                return
            km = kc.keymaps.get(km_name)
            if km is None:
                km = kc.keymaps.new(name=km_name, space_type=space_type,
                                    region_type='WINDOW')
            for kmi in km.keymap_items:
                try:
                    if (kmi.type == 'Q' and kmi.value == 'PRESS'
                            and not (kmi.ctrl or kmi.shift or kmi.alt)
                            and getattr(kmi.properties, "name", "") == menu_name):
                        return
                except Exception:
                    pass
            kmi = km.keymap_items.new("wm.call_menu", 'Q', 'PRESS')
            kmi.properties.name = menu_name
            _QUICK_KM.append((km, kmi))

        def _ensure_panel(kc, km_name, space_type, panel_name):
            if kc is None:
                return
            km = kc.keymaps.get(km_name)
            if km is None:
                km = kc.keymaps.new(name=km_name, space_type=space_type,
                                    region_type='WINDOW')
            for kmi in km.keymap_items:
                try:
                    if (kmi.type == 'Q' and kmi.value == 'PRESS'
                            and not (kmi.ctrl or kmi.shift or kmi.alt)
                            and kmi.idname == "wm.call_panel"
                            and getattr(kmi.properties, "name", "") == panel_name):
                        return
                except Exception:
                    pass
            kmi = km.keymap_items.new("wm.call_panel", 'Q', 'PRESS')
            kmi.properties.name = panel_name
            try:
                kmi.properties.keep_open = False
            except Exception:
                pass
            _QUICK_KM.append((km, kmi))

        # Отключить стандартное Q в Window и Sculpt — иначе оно перехватывает
        # нажатие раньше нашего Q-меню.
        for kc in (kcs.default, kcs.user, kcs.addon):
            if kc is None:
                continue
            for km_name in ("Window", "Sculpt"):
                km = kc.keymaps.get(km_name)
                if km is None:
                    continue
                for kmi in list(km.keymap_items):
                    try:
                        if (kmi.type == 'Q' and kmi.value == 'PRESS'
                                and not (kmi.ctrl or kmi.shift or kmi.alt)
                                and getattr(kmi.properties, "name", "") == "SCREEN_MT_user_menu"):
                            _QK_STD_DISABLED.append((kmi, bool(kmi.active)))
                            kmi.active = False
                    except Exception:
                        pass
        # Q во всех областях, включая Sculpt — наше меню.
        # Q вешаем в default-карту Window (и 3D View): addon/user-карта Window
        # в 5.3 не срабатывала для Q и/или подменяла стандартные Window-items.
        # Default-карта уже содержит Ctrl+S и info.reports_display_update —
        # добавляем к ней только Q, стандартный Q отключаем выше.
        _ensure(kcs.default, "Window", 'EMPTY', "BREKHILDA_MT_quick")
        _ensure(addon_kc, "3D View", 'VIEW_3D', "BREKHILDA_MT_quick")
        # Sculpt Q не трогаем: остаётся стандартное из настроек пользователя.
        kcs.update()
        # update() может снова скопировать addon-Q в пользовательскую Window-карту.
        # Если там снова только наш Q — убираем её и обновляем карты ещё раз,
        # чтобы стандартные Window-items (Ctrl+S, таймер отчётов) остались.
        try:
            if user_kc is not None:
                ukm = user_kc.keymaps.get("Window")
                if ukm is not None:
                    only_ours = True
                    for ukmi in list(ukm.keymap_items):
                        try:
                            pn = getattr(ukmi.properties, "name", "")
                            ok = (ukmi.type == 'Q' and ukmi.value == 'PRESS'
                                  and not (ukmi.ctrl or ukmi.shift or ukmi.alt)
                                  and pn == "BREKHILDA_MT_quick")
                        except Exception:
                            ok = False
                        if not ok:
                            only_ours = False
                            break
                    if only_ours:
                        user_kc.keymaps.remove(ukm)
                        kcs.update()
        except Exception as ex:
            print("Brekhilda Q post-update cleanup failed:", ex)
        # Если пользовательская Window-карта уже существует (после update она
        # содержит полный набор стандартных Window-items), добавляем Q и туда:
        # именно её использует активная раскладка "Blender user".
        try:
            if user_kc is not None and user_kc.keymaps.get("Window") is not None:
                _ensure(user_kc, "Window", 'EMPTY', "BREKHILDA_MT_quick")
        except Exception as ex:
            print("Brekhilda Q user-window add failed:", ex)
    except Exception as ex:
        print("Brekhilda Q keymap failed:", ex)


def _sculpt_keymap_broken():
    """Вернуть пользовательскую карту Sculpt, если она осталась без LMB-кисти.

    Старые эксперименты с Q-меню могли сохранить в профиле карту Sculpt,
    состоящую только из стандартного Q. В таком случае мышь в Sculpt не
    запускает brush_stroke (при этом остальное в Blender работает).
    """
    try:
        kcs = bpy.context.window_manager.keyconfigs
        uk = kcs.user
        if uk is None:
            return None
        km = uk.keymaps.get("Sculpt")
        if km is None:
            return None
        items = list(km.keymap_items)
        if not items:
            return None
        for kmi in items:
            try:
                if (kmi.type == 'LEFTMOUSE'
                        and kmi.idname == 'sculpt.brush_stroke'):
                    return None
            except Exception:
                pass
        if all(kmi.type == 'Q' for kmi in items):
            return km
    except Exception:
        pass
    return None


@_guarded_keymap
def _heal_sculpt_keymap():
    """Восстановить стандартную пользовательскую карту Sculpt.

    keymap_restore работает только с контекстом конкретной карты, поэтому
    вызываем его через temp_override. В background-режиме Sculpt-карта пуста,
    поэтому починка должна выполняться в обычном (GUI) запуске Blender.
    """
    km = _sculpt_keymap_broken()
    if km is None:
        return
    try:
        with bpy.context.temp_override(keymap=km):
            bpy.ops.preferences.keymap_restore()
        bpy.context.window_manager.keyconfigs.update()
        try:
            bpy.ops.wm.save_userpref()
        except Exception:
            pass
        print("Brekhilda: восстановлена пользовательская карта Sculpt")
    except Exception as ex:
        print("Brekhilda Sculpt keymap heal failed:", ex)


@_guarded_keymap
def _heal_area_keymap(prefs):
    """Вернуть базовые привязки изменения областей, если обе выключены.

    В профиле могут остаться выключенными screen.area_split и базовый
    screen.area_move — тогда нельзя делить области и тянуть их границы.
    Трогаем только случай, когда выключены обе привязки сразу, и только
    один раз на профиль (area_keymap_healed).
    """
    try:
        if prefs is None or getattr(prefs, "area_keymap_healed", False):
            return False
        if bpy.app.background:
            return False
        kcs = bpy.context.window_manager.keyconfigs
        uk = getattr(kcs, "user", None)
        if uk is None:
            return False
        km = uk.keymaps.get("Screen Editing")
        if km is None:
            return False
        split_item = None
        move_item = None
        for kmi in km.keymap_items:
            try:
                if (kmi.idname == 'screen.area_split'
                        and kmi.type == 'ACTIONZONE_AREA'
                        and kmi.value == 'ANY'
                        and not kmi.ctrl and not kmi.shift and not kmi.alt):
                    split_item = kmi
                elif (kmi.idname == 'screen.area_move'
                        and kmi.type == 'LEFTMOUSE'
                        and kmi.value == 'PRESS'
                        and not kmi.ctrl and not kmi.shift and not kmi.alt):
                    move_item = kmi
            except Exception:
                pass
        if split_item is None or move_item is None:
            return False
        if split_item.active or move_item.active:
            # Уже не тот сломанный случай (или пользователь оставил один вариант
            # включённым). Запоминаем это, чтобы больше не вмешиваться в выбор.
            prefs.area_keymap_healed = True
            try:
                bpy.ops.wm.save_userpref()
            except Exception:
                pass
            return False
        split_item.active = True
        move_item.active = True
        kcs.update()
        prefs.area_keymap_healed = True
        try:
            bpy.ops.wm.save_userpref()
        except Exception:
            pass
        print("Brekhilda: восстановлены привязки изменения областей")
        return True
    except Exception as ex:
        print("Brekhilda area keymap heal failed:", ex)
    return False


@_guarded_keymap
def _heal_extra_keymap(prefs):
    """Одноразово вернуть два стандартных шортката, если они выключены."""
    try:
        if prefs is None or getattr(prefs, "extra_keymap_healed", False):
            return False
        if bpy.app.background:
            return False
        kcs = bpy.context.window_manager.keyconfigs
        uk = getattr(kcs, "user", None)
        if uk is None:
            return False
        wanted = (
            ("User Interface", "ui.view_item_focus", "NUMPAD_PERIOD",
             False, False, False),
            ("Paint Vertex Selection (Weight, Vertex)", "paint.vert_select_linked", "L",
             True, False, False),
        )
        changed = []
        for map_name, idname, key_type, ctrl, shift, alt in wanted:
            km = uk.keymaps.get(map_name)
            if km is None:
                continue
            for kmi in list(km.keymap_items):
                try:
                    if (kmi.idname == idname and kmi.type == key_type
                            and kmi.value == 'PRESS'
                            and bool(kmi.ctrl) == ctrl and bool(kmi.shift) == shift
                            and bool(kmi.alt) == alt and not kmi.active):
                        kmi.active = True
                        changed.append(idname)
                        break
                except Exception:
                    pass
        prefs.extra_keymap_healed = True
        if changed:
            kcs.update()
        try:
            bpy.ops.wm.save_userpref()
        except Exception:
            pass
        if changed:
            print("Brekhilda: восстановлены стандартные привязки: %s"
                  % ", ".join(changed))
        return bool(changed)
    except Exception as ex:
        print("Brekhilda extra keymap heal failed:", ex)
    return False


def register():
    for cls in _classes:
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
    for cls in _classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.draft_fix = bpy.props.PointerProperty(type=DraftFixSettings)
    try:
        _ensure_mold_classes(_prefs(bpy.context))
    except Exception:
        pass
    try:
        _state_load()
    except Exception:
        pass
    try:
        bpy.types.Scene.quick_crease = FloatProperty(
            name="Складка на ребре",
            description="Складка выделенных рёбер для быстрого меню Q",
            default=0.0, min=0.0, max=1.0, subtype='FACTOR',
            update=_quick_crease_changed)
        _quick_refresh_keymap()
        _qk_ensure_crease_favorite()
        _qk_ensure_reload_favorite()
    except Exception as ex:
        print("Brekhilda Q init failed:", ex)
    global _SWATCHES
    try:
        _SWATCHES = bpy.utils.previews.new()
        _SWATCH_CACHE.clear()
    except Exception:
        pass
    try:
        _ensure_palette(bpy.context.scene.draft_fix)
    except Exception:
        pass
    try:
        _mn_init()
        _mn_scene_register()
        _mn_register()
    except Exception as ex:
        print("Brekhilda MoldNamer init failed:", ex)
    _schedule_swatches()
    if _on_file_load not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_on_file_load)
    try:
        if not bpy.app.timers.is_registered(_init_layout):
            bpy.app.timers.register(_init_layout, first_interval=0.3)
    except Exception:
        pass



def unregister():
    try:
        _state_save()
    except Exception:
        pass
    # Превью-иконки не удаляем: при Reload Scripts UI может ещё держать их id.
    _stop_analysis_tick()
    _restore_all_hidden()
    for fn in (_init_layout, _deferred_swatches):
        try:
            if bpy.app.timers.is_registered(fn):
                bpy.app.timers.unregister(fn)
        except Exception:
            pass
    if _on_file_load in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_on_file_load)
    try:
        _mn_unregister()
        _mn_scene_unregister()
    except Exception:
        pass
    try:
        _quick_remove_keymap()
        _quick_save()
    except Exception:
        pass
    try:
        if hasattr(bpy.types.Scene, "quick_crease"):
            del bpy.types.Scene.quick_crease
    except Exception:
        pass
    for cls in reversed(_classes):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
    if hasattr(bpy.types.Scene, "draft_fix"):
        del bpy.types.Scene.draft_fix

# ===========================================================================
#  MoldNamer backend (embedded; no separate add-on / model file)
# ===========================================================================
_MN_NAME_HELPERS = r"""
import json as _mn_json

_MN_MEMORY_PATH = r"X:\Tool\MoldNamer\incremental.json"


def _mn_learn_sample(obj, cls):
    try:
        model = load_model()
        if not model:
            return
        classes = model["classes"]
        if cls not in classes:
            classes.append(cls)
        feats = obj.get("mn_feats")
        if not feats:
            tri = object_triangles(obj)
            if tri is None or len(tri) < 4:
                return
            feats = core.features_from_triangles(tri)
        x = (np.asarray(feats, dtype=np.float64) - model["mean"]) / model["std"]
        model["Xtrain"] = np.vstack([model["Xtrain"], x.reshape(1, -1)])
        model["ytrain"] = np.append(model["ytrain"], classes.index(cls))
        data = []
        try:
            if os.path.exists(_MN_MEMORY_PATH):
                with open(_MN_MEMORY_PATH, encoding="utf-8") as f:
                    data = _mn_json.load(f)
        except Exception:
            data = []
        data.append({"class": cls, "x": [float(v) for v in x]})
        data = data[-2000:]
        os.makedirs(os.path.dirname(_MN_MEMORY_PATH), exist_ok=True)
        with open(_MN_MEMORY_PATH, "w", encoding="utf-8") as f:
            _mn_json.dump(data, f, ensure_ascii=False)
    except Exception as ex:
        print("Brekhilda MoldNamer learn failed:", ex)


_MN_GENERIC_NAMES = {
    "cube", "куб", "kub", "box", "sphere", "сфера", "cylinder", "цилиндр",
    "plane", "плоскость", "ring", "кольцо", "circle", "окружность",
    "object", "объект", "mesh", "сетка", "empty", "пустышка",
    "collection", "коллекция", "model", "модель", "part", "деталь",
    "solid", "body", "shape", "форма",
}


def _mn_existing_name(name):
    s = str(name)
    up = s.upper()
    for p in ("DONE_", "DONE ", "DONE-", "DONE."):
        if up.startswith(p):
            s = s[len(p):]
            break
    for p in KNOWN_PREFIXES:
        if s.startswith(p):
            s = s[len(p):]
            break
    s = clean_name(s)
    s = re.sub(r"[._ ]\d+$", "", s)
    s = translit(s)
    return s.strip("_")


def _mn_good_object_name(name):
    s = _mn_existing_name(name)
    if len(s) < 3:
        return False
    low = s.lower()
    base = re.sub(r"[._ ]?\d+$", "", low)
    if low in _MN_GENERIC_NAMES or base in _MN_GENERIC_NAMES:
        return False
    if re.fullmatch(r"[\d._ -]+", s):
        return False
    return True


def _mn_base_limit(cls):
    return {"MDL": 9, "BP": 10, "FW": 8, "MFW": 7,
            "BOOL": 6, "BAK": 7, "PRT": 7}.get(str(cls), 9)


def _mn_shorten_name(name, max_len=9):
    s = str(name).strip("_")
    parts = [p for p in re.split(r"[_\s-]+", s) if p]
    if not parts:
        return s[:max_len]
    out = parts[0]
    if len(parts) > 1:
        out += "_" + parts[1][:2]
    if len(out) > max_len:
        out = out[:max_len].rstrip("_")
    return out or s[:max_len]
"""

_MN_CORE_B64 = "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"
_MN_BACKEND_B64 = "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"
_MN_MODEL_B64 = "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"

_MN_CORE_SRC = zlib.decompress(base64.b64decode(_MN_CORE_B64)).decode("utf-8").lstrip("\ufeff")
_MN_BACKEND_SRC = zlib.decompress(base64.b64decode(_MN_BACKEND_B64)).decode("utf-8").lstrip("\ufeff")
_MN_BACKEND_SRC = _MN_BACKEND_SRC.replace(
    '            if self.only_confident and obj.get("mn_conf", 0.0) < threshold:\n'
    '                skipped += 1\n'
    '                continue',
    '            if self.only_confident and obj.get("mn_conf", 0.0) < threshold:\n'
    '                skipped += 1\n'
    '                if auto_color:\n'
    '                    paint_project(obj)\n'
    '                continue',
)

_MN_MEMORY_PATH = r"X:\Tool\MoldNamer\incremental.json"

_MN = {}
_MN_OPERATORS = []
_MN_MODEL_CACHE = None


def _mn_load_model():
    global _MN_MODEL_CACHE
    if _MN_MODEL_CACHE is not None:
        return _MN_MODEL_CACHE
    try:
        raw = zlib.decompress(base64.b64decode(_MN_MODEL_B64))
        data = np.load(io.BytesIO(raw), allow_pickle=False)
        _MN_MODEL_CACHE = {
            "classes": [str(c) for c in data["classes"]],
            "mean": data["mean"],
            "std": data["std"],
            "W": data["W"],
            "b": data["b"],
            "Xtrain": data["Xtrain"],
            "ytrain": data["ytrain"].astype(int),
            "cv_accuracy": float(data["cv_accuracy"]),
            "n_train": int(data["n_train"]),
        }
        try:
            if os.path.exists(_MN_MEMORY_PATH):
                with open(_MN_MEMORY_PATH, encoding="utf-8") as f:
                    extra = json.load(f)
                classes = _MN_MODEL_CACHE["classes"]
                xs, ys = [], []
                for item in extra[-2000:]:
                    cls = item.get("class")
                    x = item.get("x")
                    if cls and x and len(x) == 20:
                        if cls not in classes:
                            classes.append(cls)
                        xs.append(x)
                        ys.append(classes.index(cls))
                if xs:
                    _MN_MODEL_CACHE["Xtrain"] = np.vstack([
                        _MN_MODEL_CACHE["Xtrain"],
                        np.asarray(xs, dtype=np.float64),
                    ])
                    _MN_MODEL_CACHE["ytrain"] = np.concatenate([
                        _MN_MODEL_CACHE["ytrain"],
                        np.asarray(ys, dtype=int),
                    ])
        except Exception as ex:
            print("Brekhilda MoldNamer memory load failed:", ex)
        return _MN_MODEL_CACHE
    except Exception as ex:
        print("Brekhilda MoldNamer model load failed:", ex)
        return None


def _mn_init():
    """Execute the embedded core/backend without registering its old UI."""
    global _MN, _MN_OPERATORS
    if _MN:
        return
    core_ns = {"__name__": "brekhilda_mold_core", "__package__": None}
    exec(compile(_MN_CORE_SRC, "<brekhilda_mold_core>", "exec"), core_ns)
    core_obj = types.SimpleNamespace(**{
        k: v for k, v in core_ns.items() if not k.startswith("__")
    })
    back_ns = {
        "__name__": "brekhilda_mold_backend",
        "__package__": None, "__file__": __file__,
        "bpy": bpy, "np": np, "os": os, "re": re,
    }
    src = _MN_NAME_HELPERS + "\n" + _MN_BACKEND_SRC
    src = src.replace(
        '            base = context_name_for(obj)\n',
        '            base = context_name_for(obj)\n'
        '            if getattr(context.scene, "mn_use_existing", True) and _mn_good_object_name(obj.name):\n'
        '                base = _mn_existing_name(obj.name)\n'
        '            base = _mn_shorten_name(base, _mn_base_limit(cls))\n',
        1,
    )
    src = src.replace(
        '                if context.scene.mn_naming == "KEEP":\n'
        '                    new = f"{prefix}_{strip_prefix(obj.name)}"',
        '                if context.scene.mn_naming == "KEEP":\n'
        '                    new = f"{prefix}_{_mn_shorten_name(_mn_existing_name(obj.name), _mn_base_limit(cls))}"',
        1,
    )
    src = src.replace(
        '"MFW": "mFW", "MDL": "MDL", "BOOL": "BOOL", "BAK": "BAK",',
        '"MFW": "mFW", "MDL": "MDL", "BOOL": "BOOL", "BAK": "BAK", "PRT": "PRT",',
        1,
    )
    src = src.replace(
        '"MDL_", "BOOL_", "BAK_",',
        '"MDL_", "BOOL_", "BAK_", "PRT_",',
        1,
    )
    src = src.replace(
        'OUR_SUBCOLLECTIONS = {"FW", "MDL", "BP", "BOOL", "mFW", "Backup"}',
        'OUR_SUBCOLLECTIONS = {"FW", "MDL", "BP", "BOOL", "mFW", "Backup", "PRT"}',
        1,
    )
    src = src.replace(
        '"MFW": "COLOR_04", "BOOL": "COLOR_01", "BAK": "COLOR_08",',
        '"MFW": "COLOR_04", "BOOL": "COLOR_01", "BAK": "COLOR_08", "PRT": "COLOR_02",',
        1,
    )
    src = src.replace(
        '            ("BOOL", "BOOL — булева заготовка", "Куб/объект для булевых операций"),\n'
        '            ("BAK", "BAK — бекап", "Старая версия; уедет в папку бекапов проекта"),',
        '            ("BOOL", "BOOL — булева заготовка", "Куб/объект для булевых операций"),\n'
        '            ("PRT", "PRT — деталь", "Уши, короны, петли и другие отдельные детали"),\n'
        '            ("BAK", "BAK — бекап", "Старая версия; уедет в папку бекапов проекта"),',
        1,
    )
    src = src.replace(
        'letters = cls in ("FW", "MFW", "BOOL", "BAK")',
        'letters = cls in ("FW", "MFW", "BOOL", "BAK", "PRT")',
        1,
    )
    src = src.replace(
        '    p = 0.5 * p + 0.5 * pk\n',
        '    if len(p) < len(pk):\n'
        '        p = np.pad(p, (0, len(pk) - len(p)))\n'
        '    p = 0.5 * p + 0.5 * pk\n',
        1,
    )
    src = src.replace(
        '            obj["mn_class"] = self.cls\n'
        '            obj["mn_conf"] = 1.0',
        '            obj["mn_class"] = self.cls\n'
        '            obj["mn_conf"] = 1.0\n'
        '            _mn_learn_sample(obj, self.cls)',
        1,
    )
    exec(compile(src, "<brekhilda_mold_backend>", "exec"), back_ns)
    # Режим «всё в одной папке с именованием»: при выключенной галочке
    # mn_split_folders переименование и распределение не создают подпапки
    # классов, а кладут объекты в корень папки проекта.
    _orig_sub = back_ns.get("sub_collection")
    _orig_bak = back_ns.get("backup_collection")

    def _sub_collection_mode(obj, cls):
        try:
            if not bool(getattr(bpy.context.scene, "mn_split_folders", True)):
                return back_ns["project_collection"](obj)
        except Exception:
            pass
        return _orig_sub(obj, cls) if _orig_sub is not None else None

    def _backup_collection_mode(obj):
        try:
            if not bool(getattr(bpy.context.scene, "mn_split_folders", True)):
                return back_ns["project_collection"](obj)
        except Exception:
            pass
        return _orig_bak(obj) if _orig_bak is not None else None

    back_ns["sub_collection"] = _sub_collection_mode
    back_ns["backup_collection"] = _backup_collection_mode
    back_ns["core"] = core_obj
    back_ns["load_model"] = _mn_load_model
    _MN = back_ns
    _MN_OPERATORS = [
        v for v in back_ns.values()
        if isinstance(v, type) and issubclass(v, bpy.types.Operator)
    ]


def _mn_register():
    for cls in _MN_OPERATORS:
        try:
            bpy.utils.register_class(cls)
        except Exception as ex:
            print("Brekhilda MoldNamer operator register failed:", cls, ex)


def _mn_unregister():
    for cls in reversed(_MN_OPERATORS):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass


def _mn_scene_register():
    bpy.types.Scene.mn_threshold = FloatProperty(
        name="Порог уверенности",
        description="Ниже этого значения объект не переименовывается",
        default=0.6, min=0.0, max=1.0,
    )
    bpy.types.Scene.mn_auto_rename = BoolProperty(
        name="Сразу переименовывать",
        description="После разметки сразу применять имена",
        default=True,
    )
    bpy.types.Scene.mn_use_existing = BoolProperty(
        name="Использовать имена объектов",
        description="Если у объекта уже есть осмысленное имя — брать его за основу",
        default=True,
    )
    bpy.types.Scene.mn_auto_color = BoolProperty(
        name="Красить папку под фигурку",
        description="Подобрать цвет папки по цвету объекта",
        default=True,
    )
    bpy.types.Scene.mn_translit_folders = BoolProperty(
        name="Папки проектов транслитом",
        description="Переименовывать коллекции проектов в латиницу",
        default=True,
    )
    bpy.types.Scene.mn_split_folders = BoolProperty(
        name="Подпапки по классам",
        description=("Вкл: FW, MDL, BP и другие классы лежат в отдельных подпапках "
                     "проекта. Выкл: всё хранится в одной папке проекта, а класс "
                     "остаётся в имени объекта (FW_..., MDL_...)."),
        default=True,
    )
    bpy.types.Scene.mn_naming = EnumProperty(
        name="Схема имён",
        items=[
            ("DOC", "По документу", "MDL_Сигара -> MDL_Sigara"),
            ("KEEP", "По имени объекта", "MDL_[текущее имя]"),
        ],
        default="DOC",
    )


def _mn_scene_unregister():
    for name in ("mn_threshold", "mn_naming", "mn_auto_rename",
                 "mn_auto_color", "mn_translit_folders", "mn_use_existing",
                 "mn_split_folders"):
        try:
            if hasattr(bpy.types.Scene, name):
                delattr(bpy.types.Scene, name)
        except Exception:
            pass
