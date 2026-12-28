#!/usr/bin/env python3

import argparse
import base64
import hashlib
import io
import json
import math
import os
import re
import struct
import sys
from pathlib import Path
from urllib.parse import unquote
import numpy as np
from PIL import Image

COMP = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

SUPPORTED_MAT_EXT = {
    "KHR_materials_ior",
    "KHR_materials_transmission",
    "KHR_materials_volume",
    "KHR_materials_emissive_strength",
    "KHR_texture_transform",
}

LUMENS_PER_WATT = 683.0

GEOMETRY_DIR = ".pbrt_geometry"
TEXTURES_DIR = ".pbrt_textures"

_warned = set()


def warn(msg):
    if msg not in _warned:
        _warned.add(msg)
        print("warning: " + msg, file=sys.stderr)


def n(x):
    return f"{float(x):.7g}"


def pf(name, v):
    return f'"float {name}" {n(v)}'


def pb(name, v):
    return f'"bool {name}" {"true" if v else "false"}'


def ps(name, v):
    return f'"string {name}" "{v}"'


def ptex(name, t):
    return f'"texture {name}" "{t}"'


def prgb(name, v):
    return f'"rgb {name}" [ {n(v[0])} {n(v[1])} {n(v[2])} ]'


def pp3(name, v):
    return f'"point3 {name}" [ {n(v[0])} {n(v[1])} {n(v[2])} ]'


def sanitize(s):
    return re.sub(r"[^A-Za-z0-9_]+", "_", s or "").strip("_")


def srgb_to_lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def to_u8(a):
    return (np.clip(a, 0, 1) * 255.0 + 0.5).astype(np.uint8)


class Gltf:
    def __init__(self, path):
        self.path = path
        data = open(path, "rb").read()
        binchunk = None
        if data[:4] == b"glTF":
            off = 12
            self.j = None
            while off < len(data):
                clen, ctype = struct.unpack_from("<II", data, off)
                off += 8
                chunk = data[off : off + clen]
                off += clen
                if ctype == 0x4E4F534A:
                    self.j = json.loads(chunk.decode("utf-8"))
                elif ctype == 0x004E4942 and binchunk is None:
                    binchunk = chunk
            if self.j is None:
                raise ValueError("GLB has no JSON chunk")
        else:  # tolerate plain .gltf
            self.j = json.loads(data.decode("utf-8"))

        for ext in self.j.get("extensionsRequired", []):
            if ext in ("KHR_draco_mesh_compression", "EXT_meshopt_compression"):
                raise SystemExit(
                    f"{ext} is required by this file and is not supported here. "
                    "Decompress first, e.g.  npx @gltf-transform/cli copy in.glb out.glb"
                )

        self.buffers = []
        for b in self.j.get("buffers", []):
            uri = b.get("uri")
            if uri is None:
                self.buffers.append(binchunk)
            elif uri.startswith("data:"):
                self.buffers.append(base64.b64decode(uri.split(",", 1)[1]))
            else:
                p = os.path.join(os.path.dirname(os.path.abspath(path)), unquote(uri))
                self.buffers.append(open(p, "rb").read())

    def view_bytes(self, i):
        bv = self.j["bufferViews"][i]
        buf = self.buffers[bv["buffer"]]
        off = bv.get("byteOffset", 0)
        return buf[off : off + bv["byteLength"]]

    def accessor(self, i):
        a = self.j["accessors"][i]
        if "sparse" in a:
            warn("sparse accessors are not supported (ignored)")
        ct = COMP[a["componentType"]]
        dt = np.dtype(ct).newbyteorder("<")
        nc = NCOMP[a["type"]]
        count = a["count"]
        if "bufferView" in a:
            bv = self.j["bufferViews"][a["bufferView"]]
            buf = self.buffers[bv["buffer"]]
            off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
            stride = bv.get("byteStride") or dt.itemsize * nc
            arr = np.ndarray(
                (count, nc),
                dtype=dt,
                buffer=buf,
                offset=off,
                strides=(stride, dt.itemsize),
            ).copy()
        else:
            arr = np.zeros((count, nc), dtype=dt)
        if a.get("normalized"):
            if ct == np.int8:
                arr = np.maximum(arr / 127.0, -1.0)
            elif ct == np.int16:
                arr = np.maximum(arr / 32767.0, -1.0)
            elif ct == np.uint8:
                arr = arr / 255.0
            elif ct == np.uint16:
                arr = arr / 65535.0
        return arr

    def image_rgba(self, src):
        im = self.j["images"][src]
        if "bufferView" in im:
            raw = self.view_bytes(im["bufferView"])
        else:
            uri = im["uri"]
            if uri.startswith("data:"):
                raw = base64.b64decode(uri.split(",", 1)[1])
            else:
                p = os.path.join(
                    os.path.dirname(os.path.abspath(self.path)), unquote(uri)
                )
                raw = open(p, "rb").read()
        img = Image.open(io.BytesIO(raw))
        img.load()
        return np.asarray(img.convert("RGBA"), dtype=np.float32) / 255.0


def node_local(nd):
    if "matrix" in nd:
        return np.array(nd["matrix"], dtype=np.float64).reshape(4, 4).T
    t = nd.get("translation", [0, 0, 0])
    x, y, z, w = nd.get("rotation", [0, 0, 0, 1])
    s = nd.get("scale", [1, 1, 1])
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    M = np.eye(4)
    M[:3, :3] = R @ np.diag(s)
    M[:3, 3] = t
    return M


def triangulate(idx, mode):
    if mode == 4:
        return idx[: len(idx) // 3 * 3].reshape(-1, 3)
    if mode == 5 and len(idx) >= 3:
        a, b, c = idx[:-2], idx[1:-1], idx[2:]
        odd = (np.arange(len(a)) % 2) == 1
        return np.stack([a, np.where(odd, c, b), np.where(odd, b, c)], 1)
    if mode == 6 and len(idx) >= 3:
        return np.stack([np.full(len(idx) - 2, idx[0]), idx[1:-1], idx[2:]], 1)
    return None


def write_ply(path, P, N, UV, tris):
    props = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if N is not None:
        props += [("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4")]
    if UV is not None:
        props += [("u", "<f4"), ("v", "<f4")]
    v = np.empty(len(P), dtype=props)
    v["x"], v["y"], v["z"] = P[:, 0], P[:, 1], P[:, 2]
    if N is not None:
        v["nx"], v["ny"], v["nz"] = N[:, 0], N[:, 1], N[:, 2]
    if UV is not None:
        v["u"], v["v"] = UV[:, 0], UV[:, 1]
    f = np.empty(len(tris), dtype=[("n", "u1"), ("i", "<i4", (3,))])
    f["n"] = 3
    f["i"] = tris
    hdr = ["ply", "format binary_little_endian 1.0", f"element vertex {len(P)}"]
    hdr += [f"property float {p[0]}" for p in props]
    hdr += [
        f"element face {len(tris)}",
        "property list uchar int vertex_indices",
        "end_header",
    ]
    with open(path, "wb") as fh:
        fh.write(("\n".join(hdr) + "\n").encode("ascii"))
        fh.write(v.tobytes())
        fh.write(f.tobytes())


def weld_ids(P):
    """Vertex ids after merging vertices at identical positions (UV / normal seams)."""
    diag = float(np.linalg.norm(P.max(0) - P.min(0)))
    q = np.round(P / max(diag * 1e-7, 1e-12)).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    return np.asarray(inv).reshape(-1)


def is_closed_oriented(t):
    """True if every directed edge occurs once and its reverse occurs once
    (watertight, manifold, consistently oriented)."""
    ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])
    t = t[ok]
    if len(t) == 0:
        return False
    nv = int(t.max()) + 1
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]).astype(np.int64)
    fwd = e[:, 0] * nv + e[:, 1]
    rev = e[:, 1] * nv + e[:, 0]
    return len(np.unique(fwd)) == len(fwd) and bool(np.isin(rev, fwd).all())


def signed_volume(P, tris):
    a, b, c = P[tris[:, 0]], P[tris[:, 1]], P[tris[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def solidify(P, N, UV, tris, thickness):
    """Turn an open, consistently oriented sheet into a closed thin shell so it can
    hold an absorbing medium. Returns (P, N, UV, tris), or None if not possible."""
    ids = weld_ids(P)
    t = ids[tris]
    ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])
    tris, t = tris[ok], t[ok]
    if len(t) == 0:
        return None
    edges = [(int(f[k]), int(f[(k + 1) % 3])) for f in t for k in range(3)]
    present = set(edges)
    if len(present) != len(edges):  # non-manifold or inconsistent winding
        return None

    fn = np.cross(P[tris[:, 1]] - P[tris[:, 0]], P[tris[:, 2]] - P[tris[:, 0]])
    vn = np.zeros((int(ids.max()) + 1, 3))
    for k in range(3):
        np.add.at(vn, t[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-30)

    if N is None:
        N = vn[ids]
    elif np.mean(np.einsum("ij,ij->i", fn, N[tris].sum(1)) < 0) > 0.5:
        N = -N
    if UV is None:
        UV = np.zeros((len(P), 2))

    nv = len(P)
    back = P - vn[ids] * thickness
    out_P, out_N, out_UV = [P, back], [N, -N], [UV, UV]
    out_tris = [tris, tris[:, [0, 2, 1]] + nv]

    # side walls along the boundary, with their own flat normals
    base = 2 * nv
    for i, (x, y) in enumerate(edges):
        if (y, x) in present:
            continue
        f, k = divmod(i, 3)
        a, b = tris[f, k], tris[f, (k + 1) % 3]
        q = np.array([P[b], P[a], back[a], back[b]])
        side = np.cross(q[1] - q[0], q[2] - q[0])
        side /= max(np.linalg.norm(side), 1e-30)
        out_P.append(q)
        out_N.append(np.tile(side, (4, 1)))
        out_UV.append(UV[[b, a, a, b]])
        out_tris.append(np.array([[0, 1, 2], [0, 2, 3]]) + base)
        base += 4

    return tuple(np.concatenate(v) for v in (out_P, out_N, out_UV, out_tris))


class Assets:
    def __init__(self, g, outdir):
        self.g, self.outdir = g, outdir
        self.img_cache, self.file_cache, self.tex_names = {}, {}, {}
        self.tex_lines = []

    def _source(self, tex_index):
        tex = self.g.j["textures"][tex_index]
        src = tex.get("source")
        if src is None:
            for e in ("EXT_texture_webp", "EXT_texture_avif", "KHR_texture_basisu"):
                src = tex.get("extensions", {}).get(e, {}).get("source")
                if src is not None:
                    break
        return src

    def array(self, info):
        if info.get("texCoord", 0) != 0:
            warn("texCoord != 0 is not supported (using UV set 0)")
        src = self._source(info["index"])
        if src is None:
            warn("texture without a decodable source image (ignored)")
            return None, None
        if src not in self.img_cache:
            try:
                self.img_cache[src] = self.g.image_rgba(src)
            except Exception as e:  # noqa
                warn(f"could not decode image {src}: {e}")
                self.img_cache[src] = None
        return src, self.img_cache[src]

    def xform(self, info):
        t = info.get("extensions", {}).get("KHR_texture_transform")
        if not t:
            return (1.0, 1.0, 0.0, 0.0)
        if t.get("rotation", 0.0) != 0.0:
            warn("KHR_texture_transform rotation is not supported (ignored)")
        ou, ov = t.get("offset", [0, 0])
        su, sv = t.get("scale", [1, 1])
        return (su, sv, ou, 1.0 - sv - ov)

    def wrap(self, info):
        tex = self.g.j["textures"][info["index"]]
        if "sampler" in tex:
            s = self.g.j["samplers"][tex["sampler"]]
            ws, wt = s.get("wrapS", 10497), s.get("wrapT", 10497)
            if ws == 33071 and wt == 33071:
                return "clamp"
            if 33648 in (ws, wt):
                warn("MIRRORED_REPEAT texture wrapping is not supported (using repeat)")
            elif ws != wt:
                warn("different wrapS / wrapT modes are not supported (using repeat)")
        return "repeat"

    def _save(self, key, make, kind):
        if key in self.file_cache:
            return self.file_cache[key]
        h = hashlib.md5(repr(key).encode()).hexdigest()[:10]
        rel = f"{TEXTURES_DIR}/{kind}_{h}.png"
        arr = make()
        if arr.ndim == 2:
            Image.fromarray(arr.astype(np.uint16)).save(
                self.outdir / rel
            )  # 16-bit gray
        else:
            Image.fromarray(arr).save(self.outdir / rel)
        self.file_cache[key] = rel
        return rel

    def _declare(self, kind, rel, xf, wrap):
        key = (kind, rel, xf, wrap)
        if key not in self.tex_names:
            name = f"tex{len(self.tex_names)}"
            params = [
                ps("filename", rel),
                ps("wrap", wrap),
                pf("uscale", xf[0]),
                pf("vscale", xf[1]),
                pf("udelta", xf[2]),
                pf("vdelta", xf[3]),
            ]
            if kind == "float":
                params.append(ps("encoding", "linear"))
            self.tex_lines.append(
                f'Texture "{name}" "{kind}" "imagemap" ' + " ".join(params)
            )
            self.tex_names[key] = name
        return self.tex_names[key]

    def color_texture(self, info, factor):
        """sRGB colour texture, with factor baked in. Returns texture name or None."""
        if info is None:
            return None
        src, arr = self.array(info)
        if arr is None:
            return None
        f = tuple(round(float(c), 6) for c in factor[:3])

        def make():
            rgb = arr[..., :3]
            if f != (1.0, 1.0, 1.0):
                rgb = lin_to_srgb(srgb_to_lin(rgb) * np.array(f, np.float32))
            return to_u8(rgb)

        rel = self._save(("color", src, f), make, "color")
        return self._declare("spectrum", rel, self.xform(info), self.wrap(info))

    def scalar_texture(self, info, channel, fn, tag):
        """Single linear channel -> fn(channel) -> 16-bit gray float texture."""
        src, arr = self.array(info)
        if arr is None:
            return None
        rel = self._save(
            ("gray", src, channel, tag),
            lambda: np.clip(fn(arr[..., channel]) * 65535.0 + 0.5, 0, 65535),
            "gray",
        )
        return self._declare("float", rel, self.xform(info), self.wrap(info))

    def normal_map(self, info):
        if info is None:
            return None
        src, arr = self.array(info)
        if arr is None:
            return None
        if info.get("extensions", {}).get("KHR_texture_transform"):
            warn(
                "KHR_texture_transform on normal maps is not supported by pbrt (ignored)"
            )
        scale = float(info.get("scale", 1.0))

        def make():
            rgb = arr[..., :3]
            if scale != 1.0:
                v = rgb * 2 - 1
                v[..., :2] *= scale
                v /= np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)
                rgb = v * 0.5 + 0.5
            return to_u8(rgb)

        return self._save(("normal", src, scale), make, "normal")

    def emissive_image(self, info, tint):
        """sRGB emissive image multiplied by tint (components <= 1)."""
        src, arr = self.array(info)
        if arr is None:
            return None
        if info.get("extensions", {}).get("KHR_texture_transform"):
            warn(
                "KHR_texture_transform on emissive textures is not supported (ignored)"
            )
        t = tuple(round(float(c), 6) for c in tint)
        return self._save(
            ("emit", src, t),
            lambda: to_u8(
                lin_to_srgb(srgb_to_lin(arr[..., :3]) * np.array(t, np.float32))
            ),
            "emit",
        )


class Converter:
    def __init__(self, g, outdir, args):
        self.g, self.out, self.a = g, outdir, args
        self.assets = Assets(g, outdir)
        self.mat_lines, self.light_lines, self.geom_lines = [], [], []
        self.mat_cache = {}
        self.bbox = [np.full(3, np.inf), np.full(3, -np.inf)]
        self.cameras = []
        self.mesh_count = 0
        self.has_media = False
        self._emitted = []
        self.glass_prims = []

    def walk(self):
        j = self.g.j
        nodes = j.get("nodes", [])
        if j.get("scenes"):
            roots = j["scenes"][j.get("scene", 0)].get("nodes", [])
        else:
            kids = {c for nd in nodes for c in nd.get("children", [])}
            roots = [i for i in range(len(nodes)) if i not in kids]

        def rec(i, parent):
            nd = nodes[i]
            W = parent @ node_local(nd)
            yield i, nd, W
            for c in nd.get("children", []):
                yield from rec(c, W)

        for r in roots:
            yield from rec(r, np.eye(4))

    def scene_diag(self):
        lo, hi = self.bbox
        if np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)):
            return float(np.linalg.norm(hi - lo))
        return 1.0

    def emit_material(self, name, mtype, params):
        self._emitted.append(mtype)
        self.mat_lines.append(
            f'MakeNamedMaterial "{name}" "string type" "{mtype}"'
            + "".join("\n    " + p for p in params)
        )
        return name

    def amount_param(self, info, ch, factor):
        if info is not None:
            t = self.assets.scalar_texture(
                info, ch, lambda a: a * factor, ("amt", factor)
            )
            if t:
                return ptex("amount", t)
        return pf("amount", min(max(factor, 0.0), 1.0))

    def rough_param(self, info, factor):
        """glTF roughness -> pbrt alpha (alpha = roughness^2, so remaproughness is off)."""
        if info is not None:
            t = self.assets.scalar_texture(
                info, 1, lambda a: (a * factor) ** 2, ("alpha", factor)
            )
            if t:
                return ptex("roughness", t)
        return pf("roughness", factor**2)

    def medium_for(self, name, ext, transmissive):
        """KHR_materials_volume -> absorbing homogeneous medium (sigma_a = -ln(c)/d)."""
        vol = ext.get("KHR_materials_volume")
        if not vol or not transmissive:
            return None
        d = vol.get("attenuationDistance", math.inf)
        col = vol.get("attenuationColor", [1, 1, 1])
        if math.isinf(d) or d <= 0:
            return None
        sig = [-math.log(max(c, 1e-4)) / d for c in col]
        if not any(sig):
            return None
        if (
            vol.get("thicknessFactor", 0.0) == 0.0
            and "thicknessTexture" not in vol
            and not self.a.force_volume
        ):
            warn(
                f"material {name}: KHR_materials_volume has thicknessFactor 0 (thin-walled "
                "per spec), so attenuation is skipped. Use --force-volume if the mesh is "
                "actually a solid."
            )
            return None
        return sig

    def tint_for(self, pbr, base):
        """Linear RGB transmission tint: baseColorFactor times the average of
        baseColorTexture (a homogeneous medium cannot vary over the surface)."""
        tint = np.array(base[:3], dtype=np.float64)
        info = pbr.get("baseColorTexture")
        if info is not None:
            _, arr = self.assets.array(info)
            if arr is not None:
                tint *= srgb_to_lin(arr[..., :3]).reshape(-1, 3).mean(0)
                warn("textured glass tint is averaged to a single uniform color")
        tint = np.clip(tint, 1e-4, 1.0)
        return tint if np.any(tint < 0.999) else None

    def glass_medium(self, label, mi, P, N, UV, tris):
        """Absorbing medium for one glass mesh: base color tint plus volume
        attenuation. Open sheets are thickened so the medium is enclosed."""
        tint, vol_sig = mi["tint"], mi["medium"]
        if tint is None and vol_sig is None:
            return None, P, N, UV, tris

        ids = weld_ids(P)
        depth = None
        if is_closed_oriented(ids[tris]):
            cr = np.cross(P[tris[:, 1]] - P[tris[:, 0]], P[tris[:, 2]] - P[tris[:, 0]])
            area = 0.5 * np.linalg.norm(cr, axis=1).sum()
            volume = abs(signed_volume(P - P.mean(0), tris))
            # 2V/A equals the thickness of a flat pane
            depth = 2.0 * volume / max(area, 1e-30)
        elif vol_sig is None:  # tint only: may be a thin sheet
            thickness = self.a.sheet_thickness or 0.002 * float(
                np.linalg.norm(P.max(0) - P.min(0))
            )
            shell = solidify(P, N, UV, tris, thickness) if thickness > 0 else None
            if shell is not None:
                P, N, UV, tris = shell
                depth = thickness
                warn(f"{label}: open glass mesh thickened by {thickness:g} to hold tint")

        else:  # a solid with holes: keep its attenuation, never thicken it
            warn(f"{label}: mesh is not watertight, attenuation kept but may leak")

        sig = np.zeros(3)
        tint_depth = self.a.tint_depth or depth
        if tint is not None and tint_depth:
            sig += -np.log(tint) / tint_depth
        elif tint is not None:
            warn(f"{label}: base color tint skipped (set --tint-depth to force it)")
        if vol_sig is not None:
            sig += vol_sig
        if not np.any(sig):
            return None, P, N, UV, tris

        mname = f"{mi['name']}_vol{self.mesh_count}"
        self.mat_lines.append(
            f'MakeNamedMedium "{mname}" "string type" "homogeneous" '
            + prgb("sigma_a", sig)
            + " "
            + prgb("sigma_s", [0, 0, 0])
            + " "
            + pf("scale", 1)
            + " "
            + pf("g", 0)
        )
        self.has_media = True
        return mname, P, N, UV, tris

    def alpha_param(self, m, pbr, base):
        mode = m.get("alphaMode", "OPAQUE")
        if mode == "OPAQUE":
            return None
        cutoff = float(m.get("alphaCutoff", 0.5))
        a0 = float(base[3])
        info = pbr.get("baseColorTexture")
        if info is not None:
            if mode == "MASK":
                fn = lambda a: (a * a0 >= cutoff).astype(np.float32)  # noqa: E731
            else:
                fn = lambda a: a * a0  # noqa: E731
            t = self.assets.scalar_texture(info, 3, fn, ("alphamask", mode, a0, cutoff))
            if t:
                return ptex("alpha", t)
        v = a0 if mode == "BLEND" else (1.0 if a0 >= cutoff else 0.0)
        return None if v >= 1.0 else pf("alpha", v)

    def emission(self, m):
        ef = m.get("emissiveFactor", [0, 0, 0])
        if not any(ef):
            return None
        ext = m.get("extensions", {})
        strength = (
            ext.get("KHR_materials_emissive_strength", {}).get("emissiveStrength", 1.0)
            * self.a.emissive_scale
        )
        two = pb("twosided", m.get("doubleSided", False))
        info = m.get("emissiveTexture")
        if info is not None:
            mx = max(ef)
            rel = self.assets.emissive_image(info, [c / mx for c in ef])
            if rel:
                return (
                    'AreaLightSource "diffuse" '
                    + ps("filename", rel)
                    + " "
                    + pf("scale", mx * strength)
                    + " "
                    + two
                )
        return (
            'AreaLightSource "diffuse" '
            + prgb("L", [c * strength for c in ef])
            + " "
            + two
        )

    def material(self, midx):
        if midx in self.mat_cache:
            return self.mat_cache[midx]
        m = self.g.j["materials"][midx] if midx is not None else {}
        ext = m.get("extensions", {})
        for e in ext:
            if e not in SUPPORTED_MAT_EXT:
                warn(f"material extension {e} is not supported (ignored)")
        pbr = m.get("pbrMetallicRoughness", {})
        base = list(pbr.get("baseColorFactor", [1, 1, 1, 1]))
        metallic = float(pbr.get("metallicFactor", 1.0))
        rough = float(pbr.get("roughnessFactor", 1.0))
        mr = pbr.get("metallicRoughnessTexture")
        ior = max(1.0, float(ext.get("KHR_materials_ior", {}).get("ior", 1.5)))
        tr = ext.get("KHR_materials_transmission", {})
        tfac, ttex = (
            float(tr.get("transmissionFactor", 0.0)),
            tr.get("transmissionTexture"),
        )
        name = f"mat{midx if midx is not None else 'default'}_{sanitize(m.get('name'))}".rstrip(
            "_"
        )

        ov = self.a.glass_override.get((m.get("name") or "").lower())
        if ov is not None:  # user forced this material to be smooth glass
            tfac, ttex, metallic, mr, rough = 1.0, None, 0.0, None, 0.0
            if ov > 0:
                ior = ov
        self._emitted = []

        nm = self.assets.normal_map(m.get("normalTexture"))
        nmp = [ps("normalmap", nm)] if nm else []
        bt = self.assets.color_texture(pbr.get("baseColorTexture"), base)
        refl = ptex("reflectance", bt) if bt else prgb("reflectance", base[:3])
        rp = self.rough_param(mr, rough)

        need_glass = tfac > 0 or ttex is not None
        need_metal = metallic > 0 or mr is not None
        need_diel = metallic < 1 or mr is not None
        final = None

        fully_glass = tfac >= 1.0 and ttex is None and metallic == 0 and mr is None
        if fully_glass:
            final = self.emit_material(
                f"{name}_glass",
                "dielectric",
                [pf("eta", ior), rp, pb("remaproughness", False)] + nmp,
            )
        elif need_diel:
            if self.a.opaque_model == "diffuse":
                diel = self.emit_material(f"{name}_opaque", "diffuse", [refl] + nmp)
            else:
                diel = self.emit_material(
                    f"{name}_opaque",
                    "coateddiffuse",
                    [refl, rp, pf("eta", ior), pb("remaproughness", False)] + nmp,
                )
            if need_glass:
                glass = self.emit_material(
                    f"{name}_glass",
                    "dielectric",
                    [pf("eta", ior), rp, pb("remaproughness", False)] + nmp,
                )
                diel = self.emit_material(
                    f"{name}_diel",
                    "mix",
                    [
                        f'"string materials" [ "{diel}" "{glass}" ]',
                        self.amount_param(ttex, 0, tfac),
                    ],
                )
            final = diel
        if need_metal:
            metal = self.emit_material(
                f"{name}_metal",
                "conductor",
                [refl, rp, pb("remaproughness", False)] + nmp,
            )
            if final is None:
                final = metal
            else:
                final = self.emit_material(
                    f"{name}_mix",
                    "mix",
                    [
                        f'"string materials" [ "{final}" "{metal}" ]',
                        self.amount_param(mr, 2, metallic),
                    ],
                )

        info = dict(
            name=final,
            alpha=None if ov is not None else self.alpha_param(m, pbr, base),
            tint=self.tint_for(pbr, base) if need_glass else None,
            emission=self.emission(m),
            medium=self.medium_for(name, ext, need_glass),
            glass=need_glass,
            ior=ior,
        )
        self.mat_cache[midx] = info

        vol = ext.get("KHR_materials_volume")
        src = (
            f"baseColor={[round(c, 3) for c in base[:3]]} metallic={metallic:g} "
            f"roughness={rough:g} ior={ior:g} transmission={tfac:g}"
            + (" (tex)" if ttex else "")
            + (
                f" alpha={m.get('alphaMode')}"
                if m.get("alphaMode", "OPAQUE") != "OPAQUE"
                else ""
            )
            + (
                f" volume(thickness={vol.get('thicknessFactor', 0)}, "
                f"dist={vol.get('attenuationDistance', 'inf')}, "
                f"color={vol.get('attenuationColor', [1, 1, 1])})"
                if vol
                else ""
            )
            + (" [--glass override]" if ov is not None else "")
        )
        print(
            f"material {midx} '{m.get('name')}': {src}\n    -> pbrt: "
            + "+".join(self._emitted)
            + (" + tint" if info["tint"] is not None else "")
        )
        if not need_glass and re.search(
            r"water|glass|liquid|ice|crystal", m.get("name") or "", re.I
        ):
            warn(
                f"material '{m.get('name')}' looks like glass/water but has no "
                "KHR_materials_transmission, so it is rendered OPAQUE. If it should be "
                f'transparent, pass  --glass "{m.get("name")}=<ior>".'
            )
        return info

    def fix_orientation(self, label, P, N, tris):
        """pbrt takes 'inside' from the surface normal: refraction (eta vs 1/eta) and the
        MediumInterface depend on it. Make winding and normals point outward."""
        ids = weld_ids(P)
        if not is_closed_oriented(ids[tris]):
            warn(
                f"{label}: transmissive mesh is not closed / consistently oriented. "
                "Refraction and media need a watertight mesh with outward normals; "
                "orientation was NOT checked or fixed."
            )
            return tris, N
        Pc = P - P.mean(0)
        if signed_volume(Pc, tris) < 0:
            tris = tris[:, [0, 2, 1]]
            warn(f"{label}: triangle winding pointed inward - flipped")
        if N is not None:
            Ng = np.cross(
                Pc[tris[:, 1]] - Pc[tris[:, 0]], Pc[tris[:, 2]] - Pc[tris[:, 0]]
            )
            s = np.einsum("ij,ij->i", Ng, N[tris].sum(1))
            frac = float(np.mean(s < 0))
            if frac > 0.5:
                N = -N
                warn(f"{label}: vertex normals pointed inward - flipped")
            elif frac > 0.05:
                warn(
                    f"{label}: {frac:.0%} of faces have normals disagreeing with the "
                    "winding; inside/outside may be wrong in places"
                )
        return tris, N

    def check_nesting(self):
        g = self.glass_prims
        tol = 1e-6 * self.scene_diag()
        for i, (la, loa, hia, ia) in enumerate(g):
            for j, (lb, lob, hib, ib) in enumerate(g):
                if i == j:
                    continue
                same = np.allclose(loa, lob) and np.allclose(hia, hib)
                if not same and np.all(loa >= lob - tol) and np.all(hia <= hib + tol):
                    warn(
                        f"nested dielectrics: {la} (ior {ia:g}) lies inside the bounding box "
                        f"of {lb} (ior {ib:g}). pbrt treats every dielectric as sitting in "
                        f"vacuum. If it really is inside, approximate by setting the inner "
                        f"eta to {ia / ib:.4g} (= {ia:g}/{ib:g}) and giving the inner shape "
                        f'MediumInterface "<inner medium>" "<outer medium or empty>".'
                    )

    def primitive(self, nidx, midx_mesh, pidx, prim, W):
        if "KHR_draco_mesh_compression" in prim.get(
            "extensions", {}
        ) or "EXT_meshopt_compression" in prim.get("extensions", {}):
            raise SystemExit(
                "Compressed meshes are not supported; decompress with gltf-transform first."
            )
        attrs = prim.get("attributes", {})
        if "POSITION" not in attrs:
            return
        if any(k.startswith("COLOR_") for k in attrs):
            warn("vertex colors (COLOR_0) are ignored")
        if "JOINTS_0" in attrs or "targets" in prim:
            warn("skinning / morph targets are ignored (bind pose is exported)")
        P = self.g.accessor(attrs["POSITION"]).astype(np.float64)
        Nrm = (
            self.g.accessor(attrs["NORMAL"]).astype(np.float64)
            if "NORMAL" in attrs
            else None
        )
        UV = (
            self.g.accessor(attrs["TEXCOORD_0"]).astype(np.float64)
            if "TEXCOORD_0" in attrs
            else None
        )
        idx = (
            self.g.accessor(prim["indices"]).reshape(-1).astype(np.int64)
            if "indices" in prim
            else np.arange(len(P))
        )
        tris = triangulate(idx, prim.get("mode", 4))
        if tris is None or len(tris) == 0:
            warn("non-triangle primitives (points/lines) are skipped")
            return

        M3 = W[:3, :3]
        Pw = P @ M3.T + W[:3, 3]
        det = np.linalg.det(M3)
        if abs(det) < 1e-18:
            return
        if Nrm is not None:
            Nw = Nrm @ np.linalg.inv(M3)  # inverse-transpose
            Nw /= np.maximum(np.linalg.norm(Nw, axis=1, keepdims=True), 1e-12)
            Nrm = Nw
        if det < 0:  # mirrored node -> keep CCW winding
            tris = tris[:, [0, 2, 1]]
        if UV is not None:
            UV = UV.copy()
            UV[:, 1] = 1.0 - UV[:, 1]  # glTF V is top-down, pbrt flips internally

        mi = self.material(prim.get("material"))
        label = f"node {nidx} mesh {midx_mesh} prim {pidx} ({mi['name']})"
        if mi["glass"]:
            if not self.a.no_fix_normals:
                tris, Nrm = self.fix_orientation(label, Pw, Nrm, tris)
            self.glass_prims.append((label, Pw.min(0), Pw.max(0), mi["ior"]))

        medium = None
        if mi["glass"]:
            medium, Pw, Nrm, UV, tris = self.glass_medium(
                label, mi, Pw, Nrm, UV, tris
            )

        self.bbox[0] = np.minimum(self.bbox[0], Pw.min(0))
        self.bbox[1] = np.maximum(self.bbox[1], Pw.max(0))

        rel = f"{GEOMETRY_DIR}/n{nidx}_m{midx_mesh}_p{pidx}.ply"
        write_ply(self.out / rel, Pw, Nrm, UV, tris)
        self.mesh_count += 1

        lines = ["AttributeBegin"]
        if mi["emission"]:
            lines.append("  " + mi["emission"])
        if medium:
            lines.append(f'  MediumInterface "{medium}" ""')  # "inside" "outside"
        lines.append(f'  NamedMaterial "{mi["name"]}"')
        shape = f'  Shape "plymesh" {ps("filename", rel)}'
        if mi["alpha"]:
            shape += " " + mi["alpha"]
        lines += [shape, "AttributeEnd"]
        self.geom_lines += lines

    def light(self, ldef, W):
        ltype = ldef["type"]
        col = ldef.get("color", [1, 1, 1])
        s = float(ldef.get("intensity", 1.0)) * self.a.light_scale
        if self.a.photometric:
            # glTF: candela (point/spot) and lux (directional) -> pbrt: W/sr and W/m^2
            s /= LUMENS_PER_WATT
        rgb = [c * s for c in col]
        pos = W[:3, 3]
        d = -W[:3, 2]  # glTF lights shine along local -Z
        d = d / np.linalg.norm(d)
        if ltype == "point":
            r = self.a.light_radius
            if r > 0:
                Lrad = [c / (math.pi * r * r) for c in rgb]
                self.light_lines += [
                    "AttributeBegin",
                    f"  Translate {n(pos[0])} {n(pos[1])} {n(pos[2])}",
                    '  Material "diffuse" "rgb reflectance" [ 0 0 0 ]',
                    '  AreaLightSource "diffuse" ' + prgb("L", Lrad),
                    f'  Shape "sphere" {pf("radius", r)}',
                    "AttributeEnd",
                ]
            else:
                self.light_lines.append(
                    'LightSource "point" ' + prgb("I", rgb) + " " + pp3("from", pos)
                )
        elif ltype == "spot":
            if self.a.light_radius > 0:
                warn(
                    "--light-radius only applies to point lights; spot lights stay delta"
                )
            sp = ldef.get("spot", {})
            outer = float(sp.get("outerConeAngle", math.pi / 4))
            inner = float(sp.get("innerConeAngle", 0.0))
            self.light_lines.append(
                'LightSource "spot" '
                + prgb("I", rgb)
                + " "
                + pp3("from", pos)
                + " "
                + pp3("to", pos + d)
                + " "
                + pf("coneangle", math.degrees(outer))
                + " "
                + pf("conedeltaangle", math.degrees(max(outer - inner, 0.0)))
            )
        elif ltype == "directional":
            # pbrt: "from - to" points towards the light, so the light travels along d
            self.light_lines.append(
                'LightSource "distant" '
                + prgb("L", rgb)
                + " "
                + pp3("from", pos)
                + " "
                + pp3("to", pos + d)
            )
        else:
            warn(f"unknown light type {ltype}")

    def camera_block(self):
        a = self.a
        if self.cameras:
            ci = min(a.camera, len(self.cameras) - 1)
            cdef, W = self.cameras[ci]
            pos = W[:3, 3]
            z = W[:3, 2] / np.linalg.norm(W[:3, 2])
            up = W[:3, 1] / np.linalg.norm(W[:3, 1])
            look = pos - z
        else:
            warn("no camera in file: generating one that frames the scene")
            lo, hi = self.bbox
            c = (lo + hi) / 2 if np.all(np.isfinite(lo)) else np.zeros(3)
            size = float(np.max(hi - lo)) if np.all(np.isfinite(lo)) else 1.0
            pos, look, up = c + np.array([0, 0, 1.6 * size]), c, np.array([0, 1, 0])
            cdef = {"type": "perspective", "perspective": {"yfov": math.radians(45)}}

        if a.height:
            aspect = a.width / a.height
        elif cdef["type"] == "perspective" and "aspectRatio" in cdef.get(
            "perspective", {}
        ):
            aspect = cdef["perspective"]["aspectRatio"]
        elif cdef["type"] == "orthographic":
            o = cdef["orthographic"]
            aspect = o["xmag"] / o["ymag"]
        else:
            aspect = 16 / 9
        w, h = a.width, a.height or max(1, round(a.width / aspect))

        if cdef["type"] == "perspective":
            yfov = cdef["perspective"]["yfov"]
            # pbrt's fov spans the shorter image axis
            fov = yfov if aspect >= 1 else 2 * math.atan(aspect * math.tan(yfov / 2))
            cam = f'Camera "perspective" {pf("fov", math.degrees(fov))}'
        else:
            ym = cdef["orthographic"]["ymag"]
            xm = ym * aspect
            cam = f'Camera "orthographic" "float screenwindow" [ {n(-xm)} {n(xm)} {n(-ym)} {n(ym)} ]'

        if a.integrator == "sppm":
            radius = a.radius if a.radius else 0.01 * self.scene_diag()
            integ = [
                "# SPPM: the number of iterations is the sampler's pixelsamples",
                f'Integrator "sppm" "integer maxdepth" [ {a.maxdepth} ] '
                f'"integer photonsperiteration" [ {a.photons} ] "float radius" [ {n(radius)} ]',
            ]
            if self.has_media:
                warn(
                    "SPPM ignores participating media: volume attenuation will not appear"
                )
        else:
            integ = [f'Integrator "volpath" "integer maxdepth" [ {a.maxdepth} ]']

        hdr = (
            [
                "Scale -1 1 1",
                f"LookAt {n(pos[0])} {n(pos[1])} {n(pos[2])}  {n(look[0])} {n(look[1])} {n(look[2])}  "
                f"{n(up[0])} {n(up[1])} {n(up[2])}",
                cam,
                f'Film "rgb" "integer xresolution" [ {w} ] "integer yresolution" [ {h} ] '
                f'"string filename" "render.exr" "bool savefp16" false',
                'PixelFilter "box" "float xradius" [ 0.5 ] "float yradius" [ 0.5 ]',
                f'Sampler "zsobol" "integer pixelsamples" [ {a.spp} ]',
            ]
            + integ
            + ["WorldBegin"]
        )
        return hdr

    def run(self):
        j = self.g.j
        ldefs = j.get("extensions", {}).get("KHR_lights_punctual", {}).get("lights", [])
        cams = j.get("cameras", [])
        for i, nd, W in self.walk():
            if "camera" in nd:
                self.cameras.append((cams[nd["camera"]], W))
            li = nd.get("extensions", {}).get("KHR_lights_punctual", {}).get("light")
            if li is not None:
                self.light(ldefs[li], W)
            if "mesh" in nd:
                mesh = j["meshes"][nd["mesh"]]
                for pi, prim in enumerate(mesh["primitives"]):
                    self.primitive(i, nd["mesh"], pi, prim, W)

        if self.a.ambient > 0:
            self.light_lines.append(
                'LightSource "infinite" ' + prgb("L", [self.a.ambient] * 3)
            )
        if self.a.envmap:
            self.light_lines.append(
                'LightSource "infinite" ' + ps("filename", self.a.envmap)
            )
        if not self.light_lines and not any(
            m.get("emission") for m in self.mat_cache.values()
        ):
            warn(
                "scene has no lights and no emissive materials: the render will be black"
            )

        self.check_nesting()

        out_file = os.path.splitext(os.path.basename(self.a.input))[0] + ".pbrt"
        text = self.camera_block()
        text += ["", "# textures"] + self.assets.tex_lines
        text += ["", "# materials and media"] + self.mat_lines
        text += ["", "# lights"] + self.light_lines
        text += ["", "# geometry"] + self.geom_lines
        (self.out / out_file).write_text("\n".join(text) + "\n")
        print(f"wrote {self.out / out_file}")


def main():
    ap = argparse.ArgumentParser(description="Convert a .glb to a pbrt-v4 scene")
    ap.add_argument("input", help=".glb/.gltf file, or a folder containing them")
    ap.add_argument("outdir", nargs="?")
    ap.add_argument("--outdir", dest="outdir_opt", metavar="DIR")
    ap.add_argument(
        "--camera", type=int, default=0, help="index of glTF camera (in scene order)"
    )
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument(
        "--height", type=int, default=0, help="0 = derive from camera aspect ratio"
    )
    ap.add_argument(
        "--spp",
        type=int,
        default=256,
        help="samples per pixel (volpath) or number of iterations (sppm)",
    )
    ap.add_argument("--maxdepth", type=int, default=32)
    ap.add_argument(
        "--integrator",
        choices=["volpath", "sppm"],
        default="volpath",
        help="volpath = unbiased path tracer with media; sppm = photon mapping (no media)",
    )
    ap.add_argument(
        "--photons", type=int, default=1000000, help="SPPM photons per iteration"
    )
    ap.add_argument(
        "--radius",
        type=float,
        default=0.0,
        help="SPPM initial gather radius (0 = 1%% of the scene bounding-box diagonal)",
    )
    ap.add_argument(
        "--light-scale",
        type=float,
        default=1.0,
        help="multiplier for KHR_lights_punctual intensities (use it to calibrate "
        "against a Cycles render)",
    )
    ap.add_argument(
        "--no-photometric",
        dest="photometric",
        action="store_false",
        help="do NOT divide light intensities by 683 (glTF cd/lux -> pbrt W/sr, W/m^2)",
    )
    ap.add_argument(
        "--light-radius",
        type=float,
        default=0.0,
        help="replace point lights by a Lambertian sphere of this radius with the same "
        "intensity (0 = delta point light). Required for caustics in a path tracer.",
    )
    ap.add_argument("--emissive-scale", type=float, default=1.0)
    ap.add_argument(
        "--ambient", type=float, default=0.0, help="constant white environment radiance"
    )
    ap.add_argument(
        "--envmap", help="environment map (.exr/.png) to add as infinite light"
    )
    ap.add_argument(
        "--opaque-model",
        choices=["diffuse", "coated"],
        default="diffuse",
        help="BSDF for the non-metal opaque base: Lambertian 'diffuse' (default) or "
        "'coateddiffuse' (diffuse under a specular dielectric coat, like glTF's layering). "
        "Note coateddiffuse is NOT Lambertian even at roughness 1.",
    )
    ap.add_argument(
        "--force-volume",
        action="store_true",
        help="emit media even when KHR_materials_volume thicknessFactor is 0",
    )
    ap.add_argument(
        "--glass",
        action="append",
        default=[],
        metavar="NAME[=IOR]",
        help="force the glTF material with this name to smooth dielectric glass "
        "(e.g. --glass Water=1.33); repeatable. Use when the glTF has no "
        "KHR_materials_transmission for a material that should be transparent.",
    )
    ap.add_argument(
        "--tint-depth",
        type=float,
        default=0.0,
        help="distance through glass at which the transmitted color equals the base "
        "color (0 = the mesh's own estimated thickness); larger = paler tint",
    )
    ap.add_argument(
        "--sheet-thickness",
        type=float,
        default=0.0,
        help="thickness given to open tinted glass sheets "
        "(0 = 0.2%% of the mesh bounding-box diagonal)",
    )
    ap.add_argument(
        "--no-fix-normals",
        action="store_true",
        help="do not flip inward-facing winding / normals on transmissive meshes",
    )
    args = ap.parse_args()
    args.glass_override = {}
    for g_ in args.glass:
        nm_, _, v_ = g_.partition("=")
        args.glass_override[nm_.strip().lower()] = float(v_) if v_ else 0.0

    if bool(args.outdir) == bool(args.outdir_opt):
        ap.error("give the output folder once: OUTDIR or --outdir DIR")
    out = Path(args.outdir or args.outdir_opt)

    src = Path(args.input)
    if src.is_dir():
        found = sorted(
            f for f in src.iterdir() if f.suffix.lower() in (".glb", ".gltf")
        )
        if len(found) != 1:
            names = ", ".join(f.name for f in found) or "none"
            ap.error(f"expected one .glb/.gltf in {src}, found: {names}")
        args.input = str(found[0])
    elif not src.is_file():
        ap.error(f"input not found: {src}")
    (out / GEOMETRY_DIR).mkdir(parents=True, exist_ok=True)
    (out / TEXTURES_DIR).mkdir(parents=True, exist_ok=True)
    Converter(Gltf(args.input), out, args).run()


if __name__ == "__main__":
    main()
