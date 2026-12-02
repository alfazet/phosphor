#!/usr/bin/env python3
"""
gltf2pbrt.py - convert glTF 2.0 (.gltf / .glb) to a PBRT v4 scene file.

Requires: numpy. Optional: Pillow (needed for any texture export, since PBRT v4
cannot read JPEG and several channels must be split/baked).

Usage:
    python gltf2pbrt.py scene.glb -o out/scene.pbrt --width 1280 --spp 64

Conversion notes
  * Node hierarchy is baked into world-space triangle meshes.
  * Handedness: glTF is right-handed, PBRT left-handed. The camera transform
    includes a z flip so the rendered image matches what a glTF viewer shows.
  * Materials: dielectric part -> "coateddiffuse", metal part -> "conductor",
    blended with "mix" when metallic is fractional or textured.
    glTF roughness (perceptual) is squared to PBRT alpha ("remaproughness" false).
  * Textures: base color (sRGB, factor baked), metallic-roughness (split),
    normal map, alpha (BLEND / MASK), emissive texture (image area light),
    transmission texture, KHR_texture_transform (offset/scale via PBRT mapping;
    rotation, and any transform on normal/emissive maps, baked into mesh UVs).
  * KHR_materials_transmission / ior / volume thickness: "thindielectric" (or
    "dielectric" when thickness > 0) mixed with the base material. PBRT
    dielectrics are uncolored, so base-color tint and volume attenuation are ignored.
  * Lights (KHR_lights_punctual): point, spot, directional. Photometric units
    are divided by 683 (lm/W); tune with --light-scale.
  * Not supported (warned or ignored): skins, morph targets, vertex colors,
    occlusion maps, volume attenuation, transmission tint, TEXCOORD_1+.
"""

import argparse
import base64
import io
import json
import math
import os
import re
import struct
import sys
import urllib.parse

import numpy as np

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None

COMPONENT = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
NORM_DIV = {np.int8: 127.0, np.uint8: 255.0, np.int16: 32767.0, np.uint16: 65535.0}
LUMEN_PER_WATT = 683.0

_warned = set()


def warn(msg):
    if msg not in _warned:
        _warned.add(msg)
        print("warning: " + msg, file=sys.stderr)


# --------------------------------------------------------------------------- #
# formatting helpers
# --------------------------------------------------------------------------- #
def num(x):
    s = "%.9g" % float(x)
    return "0" if s in ("-0", "nan", "inf", "-inf") else s


def fvec(values):
    return "[ " + " ".join(num(v) for v in values) + " ]"


def big_floats(arr, per_line=12):
    flat = np.asarray(arr, dtype=np.float64).ravel()
    lines = []
    for i in range(0, len(flat), per_line):
        lines.append(" ".join(num(v) for v in flat[i:i + per_line]))
    return "[\n    " + "\n    ".join(lines) + "\n  ]"


def big_ints(arr, per_line=15):
    flat = np.asarray(arr, dtype=np.int64).ravel()
    lines = []
    for i in range(0, len(flat), per_line):
        lines.append(" ".join(str(int(v)) for v in flat[i:i + per_line]))
    return "[\n    " + "\n    ".join(lines) + "\n  ]"


def q(s):
    return '"' + str(s).replace("\\", "\\\\").replace('"', '\\"') + '"'


def safe_comment(s):
    return re.sub(r"[^A-Za-z0-9_.\- ]", "_", str(s))


def pbrt_matrix(m):
    """PBRT 'Transform' takes 16 numbers in column-major order."""
    return fvec(np.asarray(m, dtype=np.float64).T.ravel())


def srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def texcoord_index(tref):
    ext = (tref.get("extensions") or {}).get("KHR_texture_transform") or {}
    return ext.get("texCoord", tref.get("texCoord", 0))


def texture_matrix(tref):
    """3x3 matrix of KHR_texture_transform in glTF UV space (v down): T * R * S."""
    if not tref:
        return np.eye(3)
    ext = (tref.get("extensions") or {}).get("KHR_texture_transform")
    if not ext:
        return np.eye(3)
    ox, oy = [float(v) for v in ext.get("offset", [0.0, 0.0])]
    rot = float(ext.get("rotation", 0.0))
    sx, sy = [float(v) for v in ext.get("scale", [1.0, 1.0])]
    c, sn = math.cos(rot), math.sin(rot)
    T = np.array([[1, 0, ox], [0, 1, oy], [0, 0, 1]], dtype=np.float64)
    R = np.array([[c, sn, 0], [-sn, c, 0], [0, 0, 1]], dtype=np.float64)
    S = np.array([[sx, 0, 0], [0, sy, 0], [0, 0, 1]], dtype=np.float64)
    return T @ R @ S


# --------------------------------------------------------------------------- #
# glTF loading
# --------------------------------------------------------------------------- #
class Asset:
    def __init__(self, path):
        self.path = path
        self.base = os.path.dirname(os.path.abspath(path))
        with open(path, "rb") as f:
            data = f.read()
        self.glb_bin = None
        if data[:4] == b"glTF":
            _, version, length = struct.unpack_from("<4sII", data, 0)
            if version != 2:
                raise ValueError("Only GLB version 2 is supported")
            off = 12
            end = min(length, len(data))
            doc = None
            while off + 8 <= end:
                clen, ctype = struct.unpack_from("<II", data, off)
                off += 8
                chunk = data[off:off + clen]
                off += clen
                if ctype == 0x4E4F534A and doc is None:
                    doc = json.loads(chunk.decode("utf-8"))
                elif ctype == 0x004E4942 and self.glb_bin is None:
                    self.glb_bin = chunk
            if doc is None:
                raise ValueError("GLB has no JSON chunk")
            self.doc = doc
        else:
            self.doc = json.loads(data.decode("utf-8-sig"))
        ver = self.doc.get("asset", {}).get("version", "2.0")
        if not str(ver).startswith("2"):
            raise ValueError("Only glTF 2.x is supported (found %s)" % ver)
        self._buffers = {}

    def read_uri(self, uri):
        if uri.startswith("data:"):
            header, _, payload = uri.partition(",")
            if ";base64" in header:
                return base64.b64decode(payload)
            return urllib.parse.unquote_to_bytes(payload)
        with open(os.path.join(self.base, urllib.parse.unquote(uri)), "rb") as f:
            return f.read()

    def buffer(self, i):
        if i not in self._buffers:
            b = self.doc["buffers"][i]
            if "uri" in b:
                data = self.read_uri(b["uri"])
            elif i == 0 and self.glb_bin is not None:
                data = self.glb_bin
            else:
                raise ValueError("Buffer %d has no data" % i)
            self._buffers[i] = data
        return self._buffers[i]

    def view_bytes(self, view_index):
        view = self.doc["bufferViews"][view_index]
        buf = self.buffer(view["buffer"])
        o = view.get("byteOffset", 0)
        return bytes(buf[o:o + view["byteLength"]])

    def accessor(self, idx):
        """Returns an (count, ncomp) array (float32 if normalized)."""
        doc = self.doc
        acc = doc["accessors"][idx]
        dtype = COMPONENT[acc["componentType"]]
        size = np.dtype(dtype).itemsize
        n = NCOMP[acc["type"]]
        count = acc["count"]
        dt = np.dtype(dtype).newbyteorder("<")
        if "bufferView" in acc:
            view = doc["bufferViews"][acc["bufferView"]]
            buf = self.buffer(view["buffer"])
            start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
            stride = view.get("byteStride") or n * size
            if count == 0:
                arr = np.zeros((0, n), dtype=dt)
            else:
                arr = np.ndarray((count, n), dtype=dt, buffer=buf, offset=start,
                                 strides=(stride, size)).copy()
        else:
            arr = np.zeros((count, n), dtype=dt)
        sp = acc.get("sparse")
        if sp:
            ic = sp["count"]
            iv = doc["bufferViews"][sp["indices"]["bufferView"]]
            ib = self.buffer(iv["buffer"])
            ioff = iv.get("byteOffset", 0) + sp["indices"].get("byteOffset", 0)
            idt = np.dtype(COMPONENT[sp["indices"]["componentType"]]).newbyteorder("<")
            indices = np.frombuffer(ib, dtype=idt, count=ic, offset=ioff).astype(np.int64)
            vv = doc["bufferViews"][sp["values"]["bufferView"]]
            vb = self.buffer(vv["buffer"])
            voff = vv.get("byteOffset", 0) + sp["values"].get("byteOffset", 0)
            values = np.frombuffer(vb, dtype=dt, count=ic * n, offset=voff).reshape(ic, n)
            arr[indices] = values
        if acc.get("normalized") and dtype in NORM_DIV:
            arr = arr.astype(np.float32) / np.float32(NORM_DIV[dtype])
            if dtype in (np.int8, np.int16):
                arr = np.maximum(arr, -1.0)
        return arr


# --------------------------------------------------------------------------- #
# transforms
# --------------------------------------------------------------------------- #
def node_matrix(node):
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    t = node.get("translation", [0.0, 0.0, 0.0])
    x, y, z, w = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    s = node.get("scale", [1.0, 1.0, 1.0])
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    M = np.eye(4)
    M[:3, :3] = R * np.array(s, dtype=np.float64)
    M[:3, 3] = t
    return M


def normalize(v, fallback=(0.0, 0.0, -1.0)):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else np.array(fallback, dtype=np.float64)


def prim_triangles(idx, mode):
    if mode == 4:
        n = (len(idx) // 3) * 3
        return idx[:n].reshape(-1, 3)
    if len(idx) < 3:
        return np.zeros((0, 3), dtype=np.int64)
    if mode == 5:
        t = np.stack([idx[:-2], idx[1:-1], idx[2:]], axis=1)
        odd = (np.arange(len(t)) % 2) == 1
        t[odd] = t[odd][:, [1, 0, 2]]
        return t
    if mode == 6:
        return np.stack([np.full(len(idx) - 2, idx[0]), idx[1:-1], idx[2:]], axis=1)
    return np.zeros((0, 3), dtype=np.int64)


# --------------------------------------------------------------------------- #
# converter
# --------------------------------------------------------------------------- #
class Converter:
    def __init__(self, asset, out_path, args):
        self.asset = asset
        self.doc = asset.doc
        self.args = args
        self.out_path = out_path
        self.out_dir = os.path.dirname(os.path.abspath(out_path))
        self.stem = os.path.splitext(os.path.basename(out_path))[0]
        self.tex_dir_name = self.stem + "_textures"
        self.tex_dir = os.path.join(self.out_dir, self.tex_dir_name)

        self.texture_lines = []
        self.material_lines = []
        self.material_cache = {}
        self.texture_cache = {}
        self.file_cache = {}
        self.image_cache = {}
        self.export_counter = 0
        self.tex_name_counter = 0

        self.shapes = []
        self.lights = []
        self.cameras = []
        self.bbox_min = np.array([np.inf] * 3)
        self.bbox_max = np.array([-np.inf] * 3)
        self.has_emissive = False
        self._bake_inv = np.eye(3)

    # ------------------------------ images -------------------------------- #
    def load_image(self, i):
        if i in self.image_cache:
            return self.image_cache[i]
        img = None
        if Image is None:
            warn("Pillow not installed: textures are ignored (pip install pillow)")
        else:
            try:
                info = self.doc["images"][i]
                if "uri" in info:
                    data = self.asset.read_uri(info["uri"])
                else:
                    data = self.asset.view_bytes(info["bufferView"])
                img = Image.open(io.BytesIO(data))
                img.load()
            except Exception as e:  # noqa
                warn("could not load image %d: %s" % (i, e))
                img = None
        self.image_cache[i] = img
        return img

    def save_png(self, pil_img, tag):
        os.makedirs(self.tex_dir, exist_ok=True)
        self.export_counter += 1
        name = "%s_%d.png" % (tag, self.export_counter)
        pil_img.save(os.path.join(self.tex_dir, name), format="PNG")
        return self.tex_dir_name + "/" + name

    def export_image(self, img_i, kind, param=None):
        key = (img_i, kind, param)
        if key in self.file_cache:
            return self.file_cache[key]
        img = self.load_image(img_i)
        result = None
        if img is not None:
            tag = "img%d_%s" % (img_i, kind)
            if kind == "color":
                if param == (1.0, 1.0, 1.0):
                    out = img.convert("RGB")
                else:
                    a = np.asarray(img.convert("RGB"), dtype=np.float64) / 255.0
                    lin = srgb_to_linear(a) * np.array(param, dtype=np.float64)
                    out = Image.fromarray(
                        np.clip(np.rint(linear_to_srgb(lin) * 255.0), 0, 255).astype(np.uint8))
                result = self.save_png(out, tag)
            elif kind == "normal":
                result = self.save_png(img.convert("RGB"), tag)
            elif kind in ("rough", "metal", "trans"):
                a = np.asarray(img.convert("RGB"), dtype=np.float64) / 255.0
                ch = a[..., {"trans": 0, "rough": 1, "metal": 2}[kind]]
                if kind == "rough":
                    ch = ch * ch
                out = Image.fromarray(np.clip(np.rint(ch * 255.0), 0, 255).astype(np.uint8))
                result = self.save_png(out, tag)
            elif kind == "alpha":
                factor, mode, cutoff = param
                a = np.asarray(img.convert("RGBA"), dtype=np.float64)[..., 3] / 255.0 * factor
                if mode == "MASK":
                    a = np.where(a >= cutoff, 1.0, 0.0)
                if np.all(a >= 0.999999):
                    result = None
                else:
                    out = Image.fromarray(np.clip(np.rint(a * 255.0), 0, 255).astype(np.uint8))
                    result = self.save_png(out, tag)
        self.file_cache[key] = result
        return result

    def tex_source(self, tex_index):
        tex = self.doc["textures"][tex_index]
        src = tex.get("source")
        if src is None:
            for ext in tex.get("extensions", {}).values():
                if isinstance(ext, dict) and "source" in ext:
                    src = ext["source"]
                    break
        return src, tex.get("sampler")

    def wrap_mode(self, sampler_i):
        if sampler_i is None:
            return "repeat"
        s = self.doc.get("samplers", [])[sampler_i]
        return "clamp" if s.get("wrapS", 10497) == 33071 else "repeat"

    def new_tex_name(self):
        self.tex_name_counter += 1
        return "tex_%d" % self.tex_name_counter

    def check_texcoord(self, tref):
        if texcoord_index(tref) != 0:
            warn("TEXCOORD_%d is not supported; TEXCOORD_0 is used" % texcoord_index(tref))

    def mapping_for(self, tref):
        """PBRT UV-mapping parameters for a texture, relative to the (possibly
        pre-transformed) mesh UVs. PBRT mappings only support scale + offset."""
        M = texture_matrix(tref) @ self._bake_inv
        if (abs(M[0, 1]) > 1e-9 or abs(M[1, 0]) > 1e-9
                or abs(M[2, 0]) > 1e-9 or abs(M[2, 1]) > 1e-9):
            warn("KHR_texture_transform rotation differs between this material's textures; "
                 "only scale/offset is applied to some of them")
        sx, sy, ox, oy = M[0, 0], M[1, 1], M[0, 2], M[1, 2]
        if (abs(sx - 1) < 1e-9 and abs(sy - 1) < 1e-9 and abs(ox) < 1e-9 and abs(oy) < 1e-9):
            return ""
        # mesh uv is (u, 1-v) and PBRT flips t after mapping:
        #   v' = sy*v + oy  ->  t = sy*V + (1 - sy - oy)   with V = 1 - v
        return (' "float uscale" %s "float vscale" %s "float udelta" %s "float vdelta" %s'
                % (num(sx), num(sy), num(ox), num(1.0 - sy - oy)))

    def imagemap(self, ttype, filename, encoding, wrap, mapping=""):
        name = self.new_tex_name()
        self.texture_lines.append(
            'Texture %s %s "imagemap" "string filename" %s "string encoding" %s '
            '"string wrap" %s "string filter" "bilinear"%s'
            % (q(name), q(ttype), q(filename), q(encoding), q(wrap), mapping))
        return name

    def color_texture(self, tref, factor):
        if tref is None:
            return None
        self.check_texcoord(tref)
        src, samp = self.tex_source(tref["index"])
        if src is None:
            return None
        factor = tuple(float(f) for f in factor)
        fname = self.export_image(src, "color", factor)
        if fname is None:
            return None
        mapping = self.mapping_for(tref)
        key = ("ctex", fname, self.wrap_mode(samp), mapping)
        if key not in self.texture_cache:
            self.texture_cache[key] = self.imagemap(
                "spectrum", fname, "sRGB", self.wrap_mode(samp), mapping)
        return self.texture_cache[key]

    def float_texture(self, tref, kind, scale):
        if tref is None:
            return None
        self.check_texcoord(tref)
        src, samp = self.tex_source(tref["index"])
        if src is None:
            return None
        fname = self.export_image(src, kind)
        if fname is None:
            return None
        mapping = self.mapping_for(tref)
        wrap = self.wrap_mode(samp)
        key = ("ftex", fname, wrap, mapping, round(scale, 9))
        if key not in self.texture_cache:
            base_key = ("ftexbase", fname, wrap, mapping)
            if base_key not in self.texture_cache:
                self.texture_cache[base_key] = self.imagemap("float", fname, "linear", wrap, mapping)
            base = self.texture_cache[base_key]
            if abs(scale - 1.0) < 1e-12:
                self.texture_cache[key] = base
            else:
                name = self.new_tex_name()
                self.texture_lines.append(
                    'Texture %s "float" "scale" "texture tex" %s "float scale" %s'
                    % (q(name), q(base), num(scale)))
                self.texture_cache[key] = name
        return self.texture_cache[key]

    def alpha_texture(self, tref, factor, mode, cutoff):
        if tref is None:
            return None
        src, samp = self.tex_source(tref["index"])
        if src is None:
            return None
        fname = self.export_image(src, "alpha", (float(factor), mode, float(cutoff)))
        if fname is None:
            return None
        mapping = self.mapping_for(tref)
        key = ("atex", fname, self.wrap_mode(samp), mapping)
        if key not in self.texture_cache:
            self.texture_cache[key] = self.imagemap(
                "float", fname, "linear", self.wrap_mode(samp), mapping)
        return self.texture_cache[key]

    # ----------------------------- materials ------------------------------ #
    def build_material(self, idx):
        if idx in self.material_cache:
            return self.material_cache[idx]
        mats = self.doc.get("materials", [])
        m = mats[idx] if idx is not None else {}
        label = "default" if idx is None else str(idx)
        name = "mat_" + label
        exts = m.get("extensions", {})
        pbr = m.get("pbrMetallicRoughness", {})
        bcf = [float(v) for v in pbr.get("baseColorFactor", [1, 1, 1, 1])]
        metal = min(max(float(pbr.get("metallicFactor", 1.0)), 0.0), 1.0)
        rough = min(max(float(pbr.get("roughnessFactor", 1.0)), 0.0), 1.0)
        bct = pbr.get("baseColorTexture")
        mrt = pbr.get("metallicRoughnessTexture")
        nrm = m.get("normalTexture")
        alpha_mode = m.get("alphaMode", "OPAQUE")
        cutoff = float(m.get("alphaCutoff", 0.5))
        if nrm and abs(float(nrm.get("scale", 1.0)) - 1.0) > 1e-9:
            warn("normalTexture.scale is not supported (ignored)")

        # --- transmission / ior / volume -----------------------------------
        t_ext = exts.get("KHR_materials_transmission") or {}
        trans = min(max(float(t_ext.get("transmissionFactor", 0.0)), 0.0), 1.0)
        trans_ref = t_ext.get("transmissionTexture")
        ior_ext = exts.get("KHR_materials_ior") or {}
        ior_given = "ior" in ior_ext
        ior = max(float(ior_ext.get("ior", 1.5)), 1.0)
        vol = exts.get("KHR_materials_volume") or {}
        thick = float(vol.get("thicknessFactor", 0.0))
        if "attenuationDistance" in vol:
            warn("KHR_materials_volume attenuation is not supported (material %s)" % label)

        # --- emission --------------------------------------------------------
        emissive = [float(v) for v in m.get("emissiveFactor", [0, 0, 0])]
        strength = float(exts.get("KHR_materials_emissive_strength", {}).get("emissiveStrength", 1.0))
        emits = any(v > 0 for v in emissive)
        emt = m.get("emissiveTexture") if emits else None

        # --- UV transform strategy ------------------------------------------
        # Normal maps and emissive images are looked up with the mesh UVs in
        # PBRT (no mapping parameters), so their KHR_texture_transform is baked
        # into the mesh UVs. Other textures use PBRT's scale/offset mapping,
        # compensated for whatever was baked.
        def is_id(M):
            return np.allclose(M, np.eye(3), atol=1e-9)

        def rotated(M):
            return abs(M[0, 1]) > 1e-9 or abs(M[1, 0]) > 1e-9

        fixed = [t for t in (nrm, emt) if t]
        mapped = [t for t in (bct, mrt, trans_ref if trans > 1e-3 else None) if t]
        B = np.eye(3)
        for t in fixed:
            M = texture_matrix(t)
            if not is_id(M):
                B = M
                break
        else:
            for t in mapped:
                M = texture_matrix(t)
                if rotated(M):
                    B = M
                    break
        try:
            self._bake_inv = np.linalg.inv(B)
        except np.linalg.LinAlgError:
            warn("singular KHR_texture_transform in material %s ignored" % label)
            B = np.eye(3)
            self._bake_inv = np.eye(3)
        for t in fixed:
            if not np.allclose(texture_matrix(t), B, atol=1e-9):
                warn("normal/emissive texture transform differs from the other texture "
                     "transforms of material %s; it is ignored" % label)
        uv_bake = None if is_id(B) else B

        # --- base colour -----------------------------------------------------
        color_tex = self.color_texture(bct, bcf[:3])
        if color_tex:
            refl = '"texture reflectance" %s' % q(color_tex)
        else:
            refl = '"rgb reflectance" %s' % fvec(bcf[:3])

        # roughness (glTF perceptual -> PBRT alpha = r^2)
        rough_tex = self.float_texture(mrt, "rough", rough * rough)
        if rough_tex:
            rough_p = '"texture roughness" %s' % q(rough_tex)
        else:
            rough_p = '"float roughness" %s' % num(rough * rough)
        common = '%s %s "bool remaproughness" false' % (refl, rough_p)

        normalmap = ""
        if nrm:
            self.check_texcoord(nrm)
            src, _ = self.tex_source(nrm["index"])
            fname = self.export_image(src, "normal") if src is not None else None
            if fname:
                normalmap = ' "string normalmap" %s' % q(fname)

        metal_tex = self.float_texture(mrt, "metal", metal) if metal > 1e-3 else None
        trans_tex = (self.float_texture(trans_ref, "trans", trans)
                     if (trans_ref is not None and trans > 1e-3) else None)
        need_metal = metal_tex is not None or metal > 1e-3
        pure_metal = metal_tex is None and metal >= 1.0 - 1e-3
        use_trans = (trans_tex is not None or trans > 1e-3) and not pure_metal

        def make(nm, typ, extra=""):
            self.material_lines.append(
                'MakeNamedMaterial %s "string type" %s %s%s%s'
                % (q(nm), q(typ), common, normalmap, extra))

        def make_glass(nm):
            if thick > 0.0:
                params = '%s "float eta" %s "bool remaproughness" false' % (rough_p, num(ior))
                typ = "dielectric"
            else:
                params = '"float eta" %s' % num(ior)  # thin-walled, as glTF without volume
                typ = "thindielectric"
            self.material_lines.append(
                'MakeNamedMaterial %s "string type" %s %s%s' % (q(nm), q(typ), params, normalmap))

        def make_mix(nm, a, b, amount):
            self.material_lines.append(
                'MakeNamedMaterial %s "string type" "mix" "string materials" [ %s %s ] %s'
                % (q(nm), q(a), q(b), amount))

        eta_extra = ' "float eta" %s' % num(ior) if ior_given else ""
        self.material_lines.append("# glTF material %s %s" % (label, safe_comment(m.get("name", ""))))

        def build_dielectric(tgt):
            if not use_trans:
                make(tgt, "coateddiffuse", eta_extra)
                return
            if color_tex or any(c < 0.999 for c in bcf[:3]):
                warn("material %s: transmission is not tinted by base color "
                     "(PBRT dielectrics are uncolored)" % label)
            if thick <= 0.0 and (mrt is not None or rough > 0.05):
                warn("material %s: roughness is ignored for thin-walled transmission" % label)
            if trans_tex is None and trans >= 1.0 - 1e-3:
                make_glass(tgt)
                return
            make_glass(name + "_glass")
            make(name + "_coat", "coateddiffuse", eta_extra)
            if trans_tex:
                amount = '"texture amount" %s' % q(trans_tex)
            else:
                amount = '"float amount" %s' % num(trans)
            make_mix(tgt, name + "_coat", name + "_glass", amount)

        if pure_metal:
            make(name, "conductor")
        elif not need_metal:
            build_dielectric(name)
        else:
            build_dielectric(name + "_dielectric")
            make(name + "_metal", "conductor")
            if metal_tex:
                amount = '"texture amount" %s' % q(metal_tex)
            else:
                amount = '"float amount" %s' % num(metal)
            make_mix(name, name + "_dielectric", name + "_metal", amount)

        # --- alpha (shape parameter) ----------------------------------------
        alpha_param = ""
        if alpha_mode in ("MASK", "BLEND"):
            a_tex = self.alpha_texture(bct, bcf[3], alpha_mode, cutoff) if bct else None
            if a_tex:
                alpha_param = ' "texture alpha" %s' % q(a_tex)
            elif not bct:
                a = bcf[3]
                if alpha_mode == "MASK":
                    a = 1.0 if a >= cutoff else 0.0
                if a < 1.0:
                    alpha_param = ' "float alpha" %s' % num(a)
            else:
                a = bcf[3]
                if alpha_mode == "MASK":
                    a = 1.0 if a >= cutoff else 0.0
                if a < 1.0 and Image is None:
                    alpha_param = ' "float alpha" %s' % num(a)

        # --- emission ----------------------------------------------------------
        emission = None
        emission_img = None
        if emits:
            s = strength * self.args.emissive_scale
            emission = [v * s for v in emissive]
            self.has_emissive = True
            if emt:
                self.check_texcoord(emt)
                src, _ = self.tex_source(emt["index"])
                fname = (self.export_image(src, "color", tuple(emissive))
                         if src is not None else None)
                if fname:
                    emission_img = (fname, s)

        info = {
            "name": name,
            "alpha": alpha_param,
            "emission": emission,
            "emission_img": emission_img,
            "twosided": bool(m.get("doubleSided", False)),
            "uv_bake": uv_bake,
        }
        self.material_cache[idx] = info
        return info

    # ----------------------------- traversal ------------------------------ #
    def convert_scene(self):
        doc = self.doc
        nodes = doc.get("nodes", [])
        scenes = doc.get("scenes", [])
        if scenes:
            si = self.args.scene if self.args.scene is not None else doc.get("scene", 0)
            roots = scenes[si].get("nodes", [])
        else:
            children = set()
            for n in nodes:
                children.update(n.get("children", []))
            roots = [i for i in range(len(nodes)) if i not in children]
        for r in roots:
            self.visit(r, np.eye(4), set())

    def visit(self, ni, parent, stack):
        if ni in stack:
            warn("cycle in node graph at node %d" % ni)
            return
        node = self.doc["nodes"][ni]
        world = parent @ node_matrix(node)
        if "mesh" in node:
            self.emit_mesh(node["mesh"], world, node)
        if "camera" in node:
            self.cameras.append((world, self.doc["cameras"][node["camera"]]))
        lext = node.get("extensions", {}).get("KHR_lights_punctual")
        if lext is not None:
            lights = self.doc.get("extensions", {}).get("KHR_lights_punctual", {}).get("lights", [])
            if lext.get("light", -1) < len(lights):
                self.emit_light(lights[lext["light"]], world)
        if "skin" in node:
            warn("skins are not supported; meshes are exported in bind pose")
        stack = stack | {ni}
        for c in node.get("children", []):
            self.visit(c, world, stack)

    def emit_light(self, light, world):
        color = [float(v) for v in light.get("color", [1, 1, 1])]
        inten = float(light.get("intensity", 1.0)) / LUMEN_PER_WATT * self.args.light_scale
        rgb = fvec([c * inten for c in color])
        pos = world[:3, 3]
        direction = normalize(-world[:3, 2])
        kind = light.get("type")
        if kind == "point":
            self.lights.append('LightSource "point" "rgb I" %s "point3 from" %s' % (rgb, fvec(pos)))
        elif kind == "spot":
            spot = light.get("spot", {})
            outer = float(spot.get("outerConeAngle", math.pi / 4))
            inner = float(spot.get("innerConeAngle", 0.0))
            self.lights.append(
                'LightSource "spot" "rgb I" %s "point3 from" %s "point3 to" %s '
                '"float coneangle" %s "float conedeltaangle" %s'
                % (rgb, fvec(pos), fvec(pos + direction), num(math.degrees(outer)),
                   num(max(math.degrees(outer - inner), 0.0))))
        elif kind == "directional":
            self.lights.append(
                'LightSource "distant" "rgb L" %s "point3 from" [ 0 0 0 ] "point3 to" %s'
                % (rgb, fvec(direction)))
        else:
            warn("unknown light type %r" % kind)

    def emit_mesh(self, mi, world, node):
        mesh = self.doc["meshes"][mi]
        if mesh.get("weights") or node.get("weights"):
            warn("morph target weights are ignored")
        M3 = world[:3, :3]
        det = np.linalg.det(M3)
        if abs(det) < 1e-18:
            warn("node with singular transform skipped")
            return
        inv_t = np.linalg.inv(M3).T
        flip = det < 0
        for pi, prim in enumerate(mesh.get("primitives", [])):
            mode = prim.get("mode", 4)
            if mode not in (4, 5, 6):
                warn("primitive mode %d (points/lines) skipped" % mode)
                continue
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                continue
            P = self.asset.accessor(attrs["POSITION"]).astype(np.float64)
            nv = len(P)
            if "indices" in prim:
                idx = self.asset.accessor(prim["indices"])[:, 0].astype(np.int64)
            else:
                idx = np.arange(nv, dtype=np.int64)
            tris = prim_triangles(idx, mode)
            if len(tris) == 0:
                continue
            if tris.min() < 0 or tris.max() >= nv:
                warn("primitive %d of mesh %d has out-of-range indices; skipped" % (pi, mi))
                continue
            Pw = P @ M3.T + world[:3, 3]
            self.bbox_min = np.minimum(self.bbox_min, Pw.min(axis=0))
            self.bbox_max = np.maximum(self.bbox_max, Pw.max(axis=0))
            if flip:
                tris = tris[:, [0, 2, 1]]

            Nw = None
            if "NORMAL" in attrs:
                N = self.asset.accessor(attrs["NORMAL"]).astype(np.float64)
                Nw = N @ inv_t.T
                ln = np.linalg.norm(Nw, axis=1, keepdims=True)
                ln[ln < 1e-12] = 1.0
                Nw = Nw / ln
            mat = self.build_material(prim.get("material"))
            UV = None
            if "TEXCOORD_0" in attrs:
                UV = self.asset.accessor(attrs["TEXCOORD_0"]).astype(np.float64).copy()
                if mat["uv_bake"] is not None:  # KHR_texture_transform baked into UVs
                    h = np.concatenate([UV, np.ones((len(UV), 1))], axis=1) @ mat["uv_bake"].T
                    UV = h[:, :2].copy()
                UV[:, 1] = 1.0 - UV[:, 1]  # PBRT imagemap flips t internally

            parts = ["Shape \"trianglemesh\"",
                     "  \"integer indices\" " + big_ints(tris),
                     "  \"point3 P\" " + big_floats(Pw)]
            if Nw is not None:
                parts.append("  \"normal N\" " + big_floats(Nw))
            if UV is not None:
                parts.append("  \"point2 uv\" " + big_floats(UV, 12))
            shape = "\n".join(parts) + mat["alpha"]

            block = ["AttributeBegin"]
            if mat["emission"] is not None:
                tw = ' "bool twosided" true' if mat["twosided"] else ""
                if mat["emission_img"] is not None and UV is not None:
                    fname, sc = mat["emission_img"]
                    block.append('  AreaLightSource "diffuse" "string filename" %s "float scale" %s%s'
                                 % (q(fname), num(sc), tw))
                else:
                    if mat["emission_img"] is not None:
                        warn("emissive texture needs TEXCOORD_0; using emissiveFactor only")
                    block.append('  AreaLightSource "diffuse" "rgb L" %s%s'
                                 % (fvec(mat["emission"]), tw))
            block.append("  NamedMaterial %s" % q(mat["name"]))
            block.append("  " + shape.replace("\n", "\n  "))
            block.append("AttributeEnd")
            self.shapes.append("\n".join(block))

    # ------------------------------- output ------------------------------- #
    def camera_block(self):
        args = self.args
        c2w = None
        cam = None
        if self.cameras:
            ci = args.camera
            if ci < 0 or ci >= len(self.cameras):
                raise ValueError("--camera %d out of range (scene has %d camera(s))"
                                 % (ci, len(self.cameras)))
            c2w, cam = self.cameras[ci]
            c2w = c2w.copy()
            for j in range(3):
                c2w[:3, j] = normalize(c2w[:3, j], fallback=np.eye(3)[j])
            c2w[3, :] = [0, 0, 0, 1]
        else:
            warn("no camera in file; using a default camera framing the scene")
            if np.all(np.isfinite(self.bbox_min)):
                c = 0.5 * (self.bbox_min + self.bbox_max)
                r = 0.5 * np.linalg.norm(self.bbox_max - self.bbox_min)
            else:
                c, r = np.zeros(3), 1.0
            r = max(r, 1e-6)
            fov = 45.0
            d = 1.1 * r / math.sin(math.radians(fov / 2.0))
            c2w = np.eye(4)
            c2w[:3, 3] = c + np.array([0.0, 0.0, d])
            cam = {"type": "perspective",
                   "perspective": {"yfov": math.radians(fov), "aspectRatio": args.width / args.height}}

        w2c = np.diag([1.0, 1.0, -1.0, 1.0]) @ np.linalg.inv(c2w)

        if cam.get("type") == "orthographic":
            o = cam["orthographic"]
            xmag, ymag = float(o["xmag"]), float(o["ymag"])
            aspect = xmag / ymag
            cam_line = 'Camera "orthographic" "float screenwindow" %s' % fvec([-xmag, xmag, -ymag, ymag])
        else:
            p = cam["perspective"]
            yfov = float(p["yfov"])
            aspect = float(p.get("aspectRatio") or (args.width / args.height))
            if aspect >= 1.0:
                fov = math.degrees(yfov)
            else:
                fov = math.degrees(2.0 * math.atan(aspect * math.tan(yfov / 2.0)))
            cam_line = 'Camera "perspective" "float fov" %s' % num(fov)

        xres = args.width
        yres = max(1, int(round(xres / aspect)))
        lines = [
            "Transform " + pbrt_matrix(w2c),
            cam_line,
            'Film "rgb" "integer xresolution" %d "integer yresolution" %d "string filename" %s'
            % (xres, yres, q(self.stem + ".exr")),
            'Sampler "zsobol" "integer pixelsamples" %d' % args.spp,
            'Integrator "path" "integer maxdepth" %d' % args.maxdepth,
        ]
        return "\n".join(lines)

    def write(self):
        self.convert_scene()
        cam = self.camera_block()
        out = ["# Generated by gltf2pbrt.py from %s" % safe_comment(os.path.basename(self.asset.path)),
               "# glTF (right-handed, Y-up) -> PBRT v4; camera includes a z flip so the image is not mirrored.",
               cam, "", "WorldBegin", ""]
        lights = list(self.lights)
        if not lights and not self.has_emissive and not self.args.no_default_light:
            warn("no lights in scene; adding a uniform infinite light (use --no-default-light to disable)")
            lights.append('LightSource "infinite" "rgb L" [ 1 1 1 ]')
        out += lights + [""]
        out += self.texture_lines + [""]
        out += self.material_lines + [""]
        out += self.shapes
        os.makedirs(self.out_dir, exist_ok=True)
        with open(self.out_path, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(out) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Convert glTF 2.0 / GLB to a PBRT v4 scene.")
    ap.add_argument("input", help=".gltf or .glb file")
    ap.add_argument("-o", "--output", help="output .pbrt path (default: next to input)")
    ap.add_argument("--width", type=int, default=1280, help="film x resolution (default 1280)")
    ap.add_argument("--height", type=int, default=720,
                    help="only used for aspect ratio when the camera defines none (default 720)")
    ap.add_argument("--spp", type=int, default=64, help="pixel samples (default 64)")
    ap.add_argument("--maxdepth", type=int, default=5, help="path integrator max depth (default 5)")
    ap.add_argument("--camera", type=int, default=0, help="index of the camera to use (default 0)")
    ap.add_argument("--scene", type=int, default=None, help="glTF scene index (default: file default)")
    ap.add_argument("--light-scale", type=float, default=1.0,
                    help="multiplier on punctual lights after the 1/683 unit conversion")
    ap.add_argument("--emissive-scale", type=float, default=1.0, help="multiplier on emissive materials")
    ap.add_argument("--no-default-light", action="store_true",
                    help="do not add an infinite light when the scene has none")
    args = ap.parse_args(argv)

    if args.width < 1 or args.height < 1 or args.spp < 1:
        ap.error("--width, --height and --spp must be positive")
    out = args.output or os.path.splitext(args.input)[0] + ".pbrt"
    asset = Asset(args.input)
    conv = Converter(asset, out, args)
    conv.write()
    print("wrote %s (%d shape(s), %d light(s))" % (out, len(conv.shapes), len(conv.lights)),
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())