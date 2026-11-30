# render_caustics.py
# Usage:
#   blender -b -P render_caustics.py -- model.glb output.png [samples] [width] [height]
#
# Optional environment variables:
#   DEVICE=CPU        force CPU rendering (default: AUTO = GPU if a matching one works)
#   CAUSTICS=0        disable shadow caustics
#   LIGHT_MULT=50     multiply the power of every light from the file
#   DENOISE=1         enable denoising

import os
import sys
import time
import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
if len(argv) < 2:
    raise SystemExit("Usage: blender -b -P render_caustics.py -- model.glb output.png [samples] [width] [height]")

model_path = os.path.abspath(argv[0])
out_path = os.path.abspath(argv[1])
samples = int(argv[2]) if len(argv) > 2 else 4096
res_x = int(argv[3]) if len(argv) > 3 else 1024
res_y = int(argv[4]) if len(argv) > 4 else 1024

device_mode = os.environ.get("DEVICE", "AUTO").upper()
use_caustics = os.environ.get("CAUSTICS", "1") != "0"
light_mult = float(os.environ.get("LIGHT_MULT", "1"))
use_denoise = os.environ.get("DENOISE", "0") == "1"

if not os.path.isfile(model_path):
    raise FileNotFoundError(f"Model not found: {model_path}")
os.makedirs(os.path.dirname(out_path), exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
bpy.ops.import_scene.gltf(filepath=model_path)

cams = [o for o in scene.objects if o.type == "CAMERA"]
if not cams:
    raise RuntimeError("No camera found in the glTF/GLB file.")
scene.camera = cams[0]

lights = [o for o in scene.objects if o.type == "LIGHT"]
if not lights:
    print("WARNING: no lights in the file, the render will be black", flush=True)
for o in lights:
    if light_mult != 1.0:
        o.data.energy *= light_mult
    print(f"Light: {o.name} type={o.data.type} energy={o.data.energy:.2f}W "
          f"radius={getattr(o.data, 'shadow_soft_size', 'n/a')}", flush=True)


def is_water(obj):
    if obj.type != "MESH":
        return False
    for slot in obj.material_slots:
        tree = getattr(slot.material, "node_tree", None) if slot.material else None
        if tree is None:
            continue
        for n in tree.nodes:
            if n.type != "BSDF_PRINCIPLED":
                continue
            for name in ("Transmission Weight", "Transmission"):
                s = n.inputs.get(name)
                if s is not None:
                    if s.default_value > 0.5:
                        return True
                    break
    return False


scene.render.engine = "CYCLES"
cy = scene.cycles
cy.samples = samples
cy.use_adaptive_sampling = True
cy.max_bounces = 32
cy.diffuse_bounces = 8
cy.glossy_bounces = 16
cy.transmission_bounces = 32
cy.volume_bounces = 8
cy.transparent_max_bounces = 32
cy.caustics_reflective = True
cy.caustics_refractive = True
cy.blur_glossy = 0.0
cy.sample_clamp_direct = 0.0
cy.sample_clamp_indirect = 0.0
cy.use_denoising = use_denoise

# Shadow caustics: lights = caustic lights, transmissive mesh = caster, other meshes = receivers
if use_caustics:
    try:
        for o in scene.objects:
            if o.type == "LIGHT":
                o.data.cycles.is_caustics_light = True
            elif o.type == "MESH":
                water = is_water(o)
                o.cycles.is_caustics_caster = water
                o.cycles.is_caustics_receiver = not water
                if water:
                    print(f"Caustic caster: {o.name}", flush=True)
    except Exception as e:
        print("Shadow caustics not available:", e, flush=True)
else:
    print("Shadow caustics disabled (CAUSTICS=0)", flush=True)

# ---------- Device ----------
# Only a device whose own type matches the backend is used (the old code accepted any
# non-CPU device, so an AMD card could be paired with the CUDA backend and render black).
# Metal is skipped: shadow caustics are not supported there.
cy.device = "CPU"
if device_mode != "CPU":
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for t in ("OPTIX", "CUDA", "HIP", "ONEAPI"):
        try:
            prefs.compute_device_type = t
            prefs.get_devices()
        except Exception:
            continue
        matching = [d for d in prefs.devices if d.type == t]
        print(f"Backend {t}: devices = {[(d.name, d.type) for d in prefs.devices]}", flush=True)
        if matching:
            for d in prefs.devices:
                d.use = d.type == t
            cy.device = "GPU"
            print("Using GPU backend:", t, [d.name for d in matching], flush=True)
            break
if cy.device == "CPU":
    print("Rendering on CPU", flush=True)

scene.render.resolution_x = res_x
scene.render.resolution_y = res_y
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.filepath = out_path

# ---------- Progress / time ----------
start = [0.0]

def fmt(s):
    s = int(s)
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"

def on_init(*_):
    start[0] = time.time()
    print(f"[00:00:00] Render started: {res_x}x{res_y}, {samples} samples", flush=True)

def on_stats(*args):
    info = " ".join(str(a) for a in args if isinstance(a, str))
    print(f"[{fmt(time.time() - start[0])}] {info}", flush=True)

def on_complete(*_):
    print(f"[{fmt(time.time() - start[0])}] Render finished", flush=True)

def on_cancel(*_):
    print(f"[{fmt(time.time() - start[0])}] Render cancelled", flush=True)

bpy.app.handlers.render_init.append(on_init)
bpy.app.handlers.render_complete.append(on_complete)
bpy.app.handlers.render_cancel.append(on_cancel)
if hasattr(bpy.app.handlers, "render_stats"):
    bpy.app.handlers.render_stats.append(on_stats)

t0 = time.time()
bpy.ops.render.render(write_still=True)
print(f"Saved: {out_path} | Total time: {fmt(time.time() - t0)}", flush=True)

# ---------- Output check ----------
try:
    img = bpy.data.images.load(out_path)
    buf = np.empty(len(img.pixels), dtype=np.float32)
    img.pixels.foreach_get(buf)
    rgb = buf.reshape(-1, 4)[:, :3]
    print(f"Output pixels: mean={rgb.mean():.5f} max={rgb.max():.5f} "
          f"non-black={100.0 * float((rgb.max(axis=1) > 0.002).mean()):.1f}%", flush=True)
    if rgb.max() < 0.002:
        print("Output is fully black. Try: DEVICE=CPU CAUSTICS=0 LIGHT_MULT=50", flush=True)
except Exception as e:
    print("Output check failed:", e, flush=True)
