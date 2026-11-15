#!/usr/bin/env python3
"""
Leaf/Frond Creator

Selection order: one or more example leaves, the stem, then guide lines.
Or select one group that holds them, in that order (document order).
The stem is the first selected object (after at least one example) that
every later object touches with one of its ends. Those later objects are
the guides.

Each guide gives, from where it touches the stem, a length and a shape: the
direction of the guide at every point along it, measured against the stem.
A straight guide is just an angle; a curved guide bends the leaf to follow
it. Guides on each side of the stem are keyframes for that side: length and
shape blend linearly along the stem between them, and past the first or
last guide they keep that guide's values.

Examples are drawn upright with the base at the bottom. A leaf copies the
example whose height is closest to the wanted length (by ratio), stretched
along its length only, so its width stays the same. Its base is bent to lie
on the stem: for a satin column the bottom ends of both rails land on the
stem, and so does the lower end of any single line that starts at the base
(a center line). The base ends sit on the stem as far apart as they are in
the example, and leaves sit base to base along the whole stem, plus a gap.
Length variation (%) makes each leaf randomly up to that much longer or
shorter than the guides say.

Output: one group "frond" just under the stem, holding a group "leaf n" per
leaf, numbered in stem order.
"""
import copy
import math
import random

import numpy as np
import inkex
from inkex import EffectExtension, Group, PathElement, ShapeElement, Transform
from inkex.paths import CubicSuperPath

TOUCH_MM = 2.0      # a guide end this close to the stem touches it
STEP_MM = 0.05      # stem sampling step


def flatten(sp, n=24):
    """Points along one superpath subpath."""
    pts = [np.array(sp[0][1], float)]
    for a, b in zip(sp, sp[1:]):
        p0, p1, p2, p3 = (np.array(v, float) for v in (a[1], a[2], b[0], b[1]))
        for t in np.linspace(0, 1, n + 1)[1:]:
            m = 1 - t
            pts.append(m ** 3 * p0 + 3 * m * m * t * p1 + 3 * m * t * t * p2 + t ** 3 * p3)
    return np.array(pts)


def page_csp(el):
    return [[[list(map(float, p)) for p in node] for node in sp]
            for sp in el.path.to_absolute().transform(el.composed_transform()).to_superpath()]


class Stem:
    """Arc-length lookup of points and tangents along the stem."""

    def __init__(self, csp, step):
        sp = max(csp, key=lambda s: np.sum(np.linalg.norm(np.diff(flatten(s), axis=0), axis=1)))
        pts = flatten(sp, 200)
        keep = [pts[0]]
        for p in pts[1:]:
            if np.linalg.norm(p - keep[-1]) > 1e-9:
                keep.append(p)
        self.pts = np.array(keep)
        seg = np.linalg.norm(np.diff(self.pts, axis=0), axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(seg)])
        self.length = float(self.s[-1])
        self.step = step

    def point(self, s):
        s = min(max(s, 0.0), self.length)
        return np.array([np.interp(s, self.s, self.pts[:, 0]), np.interp(s, self.s, self.pts[:, 1])])

    def point_ext(self, s):
        """Like point, but runs straight on past either end."""
        if s < 0:
            return self.point(0) + self.tangent(0) * s
        if s > self.length:
            return self.point(self.length) + self.tangent(self.length) * (s - self.length)
        return self.point(s)

    def tangent(self, s):
        h = self.step
        a, b = max(0.0, min(s - h, self.length - 2 * h)), min(self.length, max(s + h, 2 * h))
        d = self.point(b) - self.point(a)
        n = np.linalg.norm(d)
        return d / n if n > 1e-12 else np.array([1.0, 0.0])

    def nearest(self, p):
        """(distance, arc position) of the stem point nearest p."""
        a, b = self.pts[:-1], self.pts[1:]
        ab = b - a
        t = np.clip(np.einsum('ij,ij->i', p - a, ab) / np.maximum(np.einsum('ij,ij->i', ab, ab), 1e-24), 0, 1)
        q = a + ab * t[:, None]
        d = np.linalg.norm(q - p, axis=1)
        i = int(np.argmin(d))
        return float(d[i]), float(self.s[i] + t[i] * np.linalg.norm(ab[i]))


SHAPE_N = 64        # samples along a guide's shape


def guide_shape(pts, t):
    """Length and directions (angles to the stem tangent t, at SHAPE_N even
    steps along the guide) of a guide polyline starting at the stem."""
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    length = float(cum[-1])
    at = np.linspace(0, length, SHAPE_N + 1)
    rs = np.column_stack([np.interp(at, cum, pts[:, 0]), np.interp(at, cum, pts[:, 1])])
    d = np.diff(rs, axis=0)
    ang = np.unwrap(np.arctan2(t[0] * d[:, 1] - t[1] * d[:, 0], d @ t))
    return length, ang


class Spine:
    """A leaf's center path, built from a length and the angles along it,
    starting at base and turned from the stem tangent t."""

    def __init__(self, base, t, length, ang):
        self.length = length
        self.t = t
        self.ang = ang
        self.mid = (np.arange(SHAPE_N) + 0.5) / SHAPE_N
        steps = np.array([rotate(t, a) for a in ang]) * (length / SHAPE_N)
        self.pts = np.vstack([base, base + np.cumsum(steps, axis=0)])
        self.at_t = np.linspace(0, 1, SHAPE_N + 1)
        self.turn = float(ang.max() - ang.min())

    def direction(self, f):
        return rotate(self.t, float(np.interp(f, self.mid, self.ang)))

    def point(self, f):
        if f < 0:
            return self.pts[0] + self.direction(0) * f * self.length
        if f > 1:
            return self.pts[-1] + self.direction(1) * (f - 1) * self.length
        return np.array([np.interp(f, self.at_t, self.pts[:, 0]), np.interp(f, self.at_t, self.pts[:, 1])])


def split_cubic(p0, p1, p2, p3, n):
    """Cut one cubic into n equal-t pieces: list of (c1, c2, end)."""
    out = []
    pts = [np.array(v, float) for v in (p0, p1, p2, p3)]
    for i in range(n, 0, -1):
        t = 1.0 / i
        a, b, c, d = pts
        ab, bc, cd = a + (b - a) * t, b + (c - b) * t, c + (d - c) * t
        abc, bcd = ab + (bc - ab) * t, bc + (cd - bc) * t
        m = abc + (bcd - abc) * t
        out.append((ab, abc, m))
        pts = [m, bcd, cd, d]
    return out


def smooth(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def rotate(v, a):
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


class Example:
    """One example leaf, measured in page coordinates."""

    def __init__(self, el):
        self.el = el
        self.paths = [d for d in ([el] if not isinstance(el, Group) else el.descendants())
                      if isinstance(d, ShapeElement) and not isinstance(d, Group)
                      and d.TAG not in ('text', 'tspan', 'image', 'use', 'flowRoot')]
        if not self.paths:
            raise inkex.AbortExtension(f"Example {el.get_id()} has no paths in it.")
        self.csp = {id(p): page_csp(p) for p in self.paths}
        allpts = np.vstack([flatten(sp) for c in self.csp.values() for sp in c])
        self.bottom = float(allpts[:, 1].max())
        self.length = self.bottom - float(allpts[:, 1].min())
        if self.length <= 1e-9:
            raise inkex.AbortExtension(f"Example {el.get_id()} has no height.")

        # Base ends: the lower end of each satin rail, then of any single line
        # that starts close to the bottom.
        rails, singles = [], []
        for p in self.paths:
            c = self.csp[id(p)]
            satin = p.get('{http://inkstitch.org/namespace}satin_column') or p.get('satin_column') or ''
            if str(satin).lower() == 'true' and len(c) >= 2:
                lens = [np.sum(np.linalg.norm(np.diff(flatten(sp), axis=0), axis=1)) for sp in c]
                rails += [(p, i) for i in sorted(range(len(c)), key=lambda i: -lens[i])[:2]]
            elif len(c) == 1 and not self.closed(c[0]):
                singles.append((p, 0))
        self.snap = {}   # (id(path), subpath index) -> (end index, its height above the bottom)
        for p, i in rails:
            self.add_snap(p, i)
        xs = [self.csp[id(p)][i][e][1][0] for (pid, i), (e, _) in self.snap.items()
              for p in self.paths if id(p) == pid]
        ends = [np.array(self.csp[id(p)][i][e][1]) for (pid, i), (e, _) in self.snap.items()
                for p in self.paths if id(p) == pid]
        if len(xs) >= 2:
            self.width = max(xs) - min(xs)
            self.cx = (max(xs) + min(xs)) / 2
            lo, hi = ends[int(np.argmin(xs))], ends[int(np.argmax(xs))]
            self.base_len = float(np.linalg.norm(hi - lo))
        else:
            band = allpts[allpts[:, 1] >= self.bottom - 0.05 * self.length]
            self.width = float(band[:, 0].max() - band[:, 0].min())
            self.cx = float(band[:, 0].max() + band[:, 0].min()) / 2
        self.width = max(self.width, 0.02 * self.length)
        # How far apart the base ends sit on the stem: their distance in the example.
        self.base_len = max(getattr(self, 'base_len', self.width), self.width)
        near = max(self.width, 0.05 * self.length)
        for p, i in singles:
            sp = self.csp[id(p)][i]
            if self.bottom - max(sp[0][1][1], sp[-1][1][1]) <= near:
                self.add_snap(p, i)

    @staticmethod
    def closed(sp):
        return np.linalg.norm(np.array(sp[0][1]) - np.array(sp[-1][1])) < 1e-6

    def add_snap(self, p, i):
        sp = self.csp[id(p)][i]
        e = 0 if sp[0][1][1] >= sp[-1][1][1] else len(sp) - 1
        self.snap[(id(p), i)] = (e, self.bottom - sp[e][1][1])


class LeafFrondCreator(EffectExtension):
    def add_arguments(self, pars):
        pars.add_argument("--gap", type=float, default=0.0)
        pars.add_argument("--length_var", type=float, default=0.0)
        pars.add_argument("--delete_guides", type=inkex.Boolean, default=False)

    def effect(self):
        sel = list(self.svg.selection.values())
        # One group selected: its contents, in document order, are the selection.
        if len(sel) == 1 and isinstance(sel[0], Group):
            sel = [c for c in sel[0] if isinstance(c, ShapeElement) and not self.earlier_output(c)]
        tol = self.svg.unittouu(f'{TOUCH_MM}mm')
        found = None
        for k in range(1, len(sel) - 1):
            if not isinstance(sel[k], PathElement):
                continue
            stem = Stem(page_csp(sel[k]), self.svg.unittouu(f'{STEP_MM}mm'))
            guides = []
            for g in sel[k + 1:]:
                if not isinstance(g, PathElement):
                    break
                c = page_csp(g)
                ends = [np.array(c[0][0][1]), np.array(c[-1][-1][1])]
                hits = [stem.nearest(e) for e in ends]
                j = 0 if hits[0][0] <= hits[1][0] else 1
                if hits[j][0] > tol:
                    break
                pts = np.vstack([flatten(sp) for sp in c])
                if j == 1:
                    pts = pts[::-1]
                guides.append((hits[j][1], pts))
            else:
                found = (k, stem, guides)
                break
        if found is None:
            raise inkex.AbortExtension(
                "Select one or more example leaves, then the stem, then the guide lines that "
                "touch the stem (in that order), or one group holding them in that order. No selected path is touched by all the "
                "objects selected after it.")
        k, stem, guide_ends = found
        examples = [Example(e) for e in sel[:k]]

        # Keyframes per side: (arc position, length, angles along the guide).
        sides = {1: [], -1: []}
        for s, pts in guide_ends:
            t = stem.tangent(s)
            length, ang = guide_shape(pts, t)
            if length <= 1e-9:
                continue
            chord = pts[-1] - pts[0]
            side = t[0] * chord[1] - t[1] * chord[0]
            if abs(side) < 1e-9:
                continue
            sides[1 if side > 0 else -1].append((s, length, ang))

        gap = self.svg.unittouu(f'{self.options.gap}mm')
        placed = []
        for side, keys in sides.items():
            if not keys:
                continue
            keys.sort(key=lambda q: q[0])
            ks = np.array([q[0] for q in keys])
            kl = np.array([q[1] for q in keys])
            ka = np.array([q[2] for q in keys])

            def at(s, factor):
                l = float(np.interp(s, ks, kl)) * factor
                ang = np.array([np.interp(s, ks, ka[:, i]) for i in range(SHAPE_N)])
                ex = min(examples, key=lambda e: abs(math.log(l / e.length)))
                return l, ang, ex, 0.0, ex.base_len

            var = max(0.0, min(self.options.length_var, 90.0)) / 100
            start = 0.0
            while True:
                factor = 1 + random.uniform(-var, var)
                span = at(start, factor)[4]
                for _ in range(4):
                    span = at(start + span / 2, factor)[4]
                center = start + span / 2
                if start + span > stem.length + 1e-9:
                    break
                placed.append((center,) + at(center, factor)[:4])
                start += span + gap

        if not placed:
            raise inkex.AbortExtension("The stem is too short for even one leaf.")
        placed.sort(key=lambda q: q[0])

        stem_el = sel[k]
        parent = stem_el.getparent()
        to_parent = -parent.composed_transform()
        frond = Group()
        frond.set('id', self.svg.get_unique_id('frond'))
        frond.label = 'frond'
        stem_el.addprevious(frond)
        for n, (s, length, ang, ex, sin) in enumerate(placed, 1):
            frond.append(self.make_leaf(n, ex, stem, s, length, ang, to_parent))
        if self.options.delete_guides:
            for g in sel[k + 1:]:
                g.getparent().remove(g)

    @staticmethod
    def earlier_output(el):
        """A "frond" group of "leaf n" groups made by an earlier run."""
        return (isinstance(el, Group) and el.label == 'frond' and len(el) > 0
                and all(isinstance(c, Group) and (c.label or '').startswith('leaf ') for c in el))

    def make_leaf(self, n, ex, stem, sc, length, ang, to_parent):
        t = stem.tangent(sc)
        base = stem.point(sc)
        spine = Spine(base, t, length, ang)
        d0 = spine.direction(0)
        r0 = np.array([-d0[1], d0[0]])
        k = length / ex.length
        fade = max(2 * ex.width, 0.15 * length)
        # Base ends go along the stem as far apart as in the example.
        along = (ex.base_len / ex.width) * (1.0 if float(np.dot(t, r0)) >= 0 else -1.0)

        def warp(p, snap_v0):
            u = p[0] - ex.cx
            v = ex.bottom - p[1]
            if snap_v0 is not None:
                v = v - snap_v0 * (1 - smooth((v - snap_v0) / max(ex.width, 0.15 * ex.length)))
            v *= k
            f = v / length
            d = spine.direction(min(max(f, 0.0), 1.0))
            bent = spine.point(f) + u * np.array([-d[1], d[0]])
            straight = base + u * r0
            on_stem = stem.point_ext(sc + u * along)
            return bent + (on_stem - straight) * (1 - smooth(v / fade))

        # A bent leaf needs more nodes to follow its curve; every segment of a
        # path gets the same number of pieces, so satin rails stay matched.
        pieces_per = 8 if spine.turn > math.radians(1) else 0

        eps = 1e-4 * ex.length

        def map_point(anchor, pt, snap_v0):
            """Warp a handle by the local slope at its node, so handles stay true."""
            a = np.array(anchor)
            fa = warp(a, snap_v0)
            if pt is anchor:
                return fa
            jx = (warp(a + [eps, 0], snap_v0) - fa) / eps
            jy = (warp(a + [0, eps], snap_v0) - fa) / eps
            off = np.array(pt) - a
            return fa + jx * off[0] + jy * off[1]

        if isinstance(ex.el, Group):
            leaf = copy.deepcopy(ex.el)
            leaf.pop('transform', None)
        else:
            leaf = Group()
            leaf.append(copy.deepcopy(ex.el))
        leaf.label = f'leaf {n}'
        if isinstance(ex.el, Group):
            src = [e for e in ex.el.iter() if isinstance(e, inkex.BaseElement)][1:]
            dst = [e for e in leaf.iter() if isinstance(e, inkex.BaseElement)][1:]
        else:
            src, dst = [ex.el], [leaf[0]]
        leaf.set('id', self.svg.get_unique_id('leaf'))
        pscale = math.sqrt(abs(to_parent.a * to_parent.d - to_parent.b * to_parent.c))

        for s_el, d_el in zip(src, dst):
            d_el.set('id', self.svg.get_unique_id((s_el.get_id() or 'el').rstrip('0123456789') or 'el'))
            if isinstance(d_el, Group) or not any(s_el is p for p in ex.paths):
                d_el.pop('transform', None)
                continue
            csp = ex.csp[id(s_el)]
            if pieces_per:
                span = max(abs(a[1][1] - b[1][1]) for sp in csp for a, b in zip(sp, sp[1:])) \
                    if any(len(sp) > 1 for sp in csp) else 0
                cuts = max(1, math.ceil(span / (ex.length / pieces_per)))
                if cuts > 1:
                    new_csp = []
                    for sp in csp:
                        nsp = [[list(sp[0][0]), list(sp[0][1]), list(sp[0][2])]]
                        for a, b in zip(sp, sp[1:]):
                            for c1, c2, e in split_cubic(a[1], a[2], b[0], b[1], cuts):
                                nsp[-1][2] = list(c1)
                                nsp.append([list(c2), list(e), list(e)])
                            nsp[-1][2] = list(b[2])
                        new_csp.append(nsp)
                    snaps = {}
                    for i, sp in enumerate(csp):
                        sn = ex.snap.get((id(s_el), i))
                        if sn:
                            snaps[i] = (0 if sn[0] == 0 else len(new_csp[i]) - 1, sn[1])
                    csp = new_csp
                else:
                    snaps = {i: ex.snap[(id(s_el), i)] for i in range(len(csp)) if (id(s_el), i) in ex.snap}
            else:
                snaps = {i: ex.snap[(id(s_el), i)] for i in range(len(csp)) if (id(s_el), i) in ex.snap}
            out = []
            for i, sp in enumerate(csp):
                snap = snaps.get(i)
                new_sp = []
                for j, node in enumerate(sp):
                    v0 = snap[1] if snap else None
                    pts = [map_point(node[1], node[q], v0) if q != 1 else map_point(node[1], node[1], v0)
                           for q in range(3)]
                    if snap and j == snap[0]:
                        # Exactly on the stem.
                        _, s_on = stem.nearest(pts[1])
                        shift = stem.point(s_on) - pts[1]
                        pts = [q + shift for q in pts]
                    new_sp.append([list(to_parent.apply_to_point((float(q[0]), float(q[1])))) for q in pts])
                out.append(new_sp)
            new = PathElement() if not isinstance(d_el, PathElement) else d_el
            if new is not d_el:
                for key, val in d_el.attrib.items():
                    if key not in ('x', 'y', 'width', 'height', 'cx', 'cy', 'r', 'rx', 'ry',
                                   'x1', 'y1', 'x2', 'y2', 'points'):
                        new.set(key, val)
                d_el.getparent().replace(d_el, new)
            obj = CubicSuperPath.__new__(CubicSuperPath)
            list.__init__(obj, out)
            new.path = obj.to_path()
            new.pop('transform', None)
            # Keep the drawn stroke width now that its transform is gone.
            st = s_el.composed_transform()
            escale = math.sqrt(abs(st.a * st.d - st.b * st.c)) * pscale
            sw = new.style.get('stroke-width')
            if sw and abs(escale - 1) > 1e-9:
                try:
                    try:
                        width = float(sw)          # plain number: already user units
                    except ValueError:
                        width = self.svg.unittouu(sw)
                    new.style['stroke-width'] = f'{width * escale:.6g}'
                except Exception:
                    pass
            for key in ('transform-center-x', 'transform-center-y'):
                new.pop(key, None)
        return leaf


if __name__ == "__main__":
    LeafFrondCreator().run()
