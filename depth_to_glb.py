"""
depth_to_glb.py

Turns a single photo into a real, textured 3D mesh using monocular depth
estimation (Depth-Anything-V2) — fully local, no external API, no Meshy.

This produces a "2.5D relief": actual 3D geometry with correct depth/shape
for everything visible in the photo, viewed from that camera angle. It can't
invent the back of the head or occluded geometry (no single photo can, without
a generative model) — but the front-facing shape is real reconstructed depth,
not a texture painted on a flat plane.

The output GLB is an UNSKINNED static mesh (geometry + texture only). Load it
into photo-relief-rig.html, which auto-rigs it onto a 22-bone humanoid skeleton
and applies the same Idle/Walk/Run/Shoot animation clips used elsewhere.

INSTALL:
    pip install torch transformers pillow numpy trimesh

USAGE:
    python depth_to_glb.py photo.jpg character.glb
    python depth_to_glb.py photo.jpg character.glb --resolution 160 --depth-scale 0.35
    python depth_to_glb.py photo.jpg character.glb --invert-depth   # if the relief looks inside-out
    python depth_to_glb.py photo.jpg character.glb --fg-percentile 25  # trims more background

If the mesh looks like a cave instead of a bump, add --invert-depth and rerun —
depth model sign conventions aren't 100% consistent across checkpoints.
"""

import argparse
import numpy as np
from PIL import Image
from transformers import pipeline
import trimesh


def parse_args():
    p = argparse.ArgumentParser(description="Photo -> textured 3D relief mesh (GLB)")
    p.add_argument("image_path", help="Input photo (jpg/png)")
    p.add_argument("output_path", help="Output .glb path")
    p.add_argument("--model", default="depth-anything/Depth-Anything-V2-Small-hf",
                   help="HF depth-estimation model id")
    p.add_argument("--resolution", type=int, default=160,
                   help="Max grid dimension (higher = more detail, slower, bigger file)")
    p.add_argument("--depth-scale", type=float, default=0.35,
                   help="Meters of relief protrusion at max depth")
    p.add_argument("--target-height", type=float, default=1.85,
                   help="Meters — scales output to match the rig in photo-relief-rig.html")
    p.add_argument("--fg-percentile", type=float, default=20.0,
                   help="Percent of farthest pixels treated as background and cut out")
    p.add_argument("--invert-depth", action="store_true",
                   help="Flip depth direction if the relief comes out inside-out")
    return p.parse_args()


def main():
    args = parse_args()

    print(f"Loading photo: {args.image_path}")
    image = Image.open(args.image_path).convert("RGB")
    orig_w, orig_h = image.size

    print(f"Running depth estimation ({args.model})… (first run downloads the model, ~100MB)")
    depth_estimator = pipeline("depth-estimation", model=args.model)
    depth_result = depth_estimator(image)
    depth_img = depth_result["depth"]  # PIL Image, grayscale depth visualization

    # Downsample to a manageable grid, preserving aspect ratio
    scale = args.resolution / max(orig_w, orig_h)
    grid_w = max(2, int(round(orig_w * scale)))
    grid_h = max(2, int(round(orig_h * scale)))
    print(f"Building {grid_w}x{grid_h} grid ({grid_w * grid_h} vertices)…")

    color_small = image.resize((grid_w, grid_h), Image.LANCZOS)
    depth_small = depth_img.resize((grid_w, grid_h), Image.BILINEAR)

    color_arr = np.asarray(color_small).astype(np.float32) / 255.0        # (h, w, 3)
    depth_arr = np.asarray(depth_small).astype(np.float32)
    if depth_arr.ndim == 3:
        depth_arr = depth_arr[..., 0]
    depth_arr = (depth_arr - depth_arr.min()) / max(depth_arr.max() - depth_arr.min(), 1e-6)
    if args.invert_depth:
        depth_arr = 1.0 - depth_arr

    # Foreground mask: this depth model convention treats HIGHER value as CLOSER
    # to the camera, so background (far away) pixels have low depth values.
    threshold = np.percentile(depth_arr, args.fg_percentile)
    fg_mask = depth_arr >= threshold

    # World-space positions. x/y scaled so the masked subject spans target-height
    # meters top-to-bottom; z comes from depth, scaled by --depth-scale.
    ys_fg, xs_fg = np.where(fg_mask)
    if len(ys_fg) == 0:
        raise SystemExit("No foreground pixels found — try a lower --fg-percentile.")
    subj_h_px = ys_fg.max() - ys_fg.min() + 1
    px_to_m = args.target_height / subj_h_px

    xs, ys = np.meshgrid(np.arange(grid_w), np.arange(grid_h))
    world_x = (xs - grid_w / 2.0) * px_to_m
    world_y = (grid_h - 1 - ys) * px_to_m  # flip so image-top = higher y (character's head up)
    world_z = depth_arr * args.depth_scale

    positions = np.stack([world_x, world_y, world_z], axis=-1).reshape(-1, 3)
    uvs = np.stack([xs / (grid_w - 1), 1.0 - ys / (grid_h - 1)], axis=-1).reshape(-1, 2)

    # Build triangles for each quad, skipping any quad touching a background pixel
    faces = []

    def vidx(gx, gy):
        return gy * grid_w + gx

    for gy in range(grid_h - 1):
        for gx in range(grid_w - 1):
            if not (fg_mask[gy, gx] and fg_mask[gy, gx + 1] and
                    fg_mask[gy + 1, gx] and fg_mask[gy + 1, gx + 1]):
                continue
            a, b, c, d = vidx(gx, gy), vidx(gx + 1, gy), vidx(gx, gy + 1), vidx(gx + 1, gy + 1)
            faces.append([a, c, b])
            faces.append([b, c, d])

    if not faces:
        raise SystemExit("Masking removed the entire mesh — try a higher --fg-percentile.")

    faces = np.array(faces)
    print(f"{len(faces)} triangles after background masking.")

    # Trimesh will drop unused vertices automatically on export, so we don't
    # need to compact the vertex list ourselves.
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray((color_arr * 255).astype(np.uint8)),
        roughnessFactor=0.85,
        metallicFactor=0.0,
    )
    visual = trimesh.visual.TextureVisuals(uv=uvs, material=material)
    mesh = trimesh.Trimesh(vertices=positions, faces=faces, visual=visual, process=False)
    mesh.remove_unreferenced_vertices()

    mesh.export(args.output_path)
    print(f"Saved {args.output_path} — {len(mesh.vertices)} verts, {len(mesh.faces)} faces.")
    print("Load this into photo-relief-rig.html to auto-rig it and animate it.")


if __name__ == "__main__":
    main()
