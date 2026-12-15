"""
Blender side of cow_mesh_regions.py: renders the Holstein mesh with per-vertex colours.

    blender -b -P cow_mesh_render.py -- --glb MESH.glb --dump DIR             # verts.npy + faces.npy (world coords)
    blender -b -P cow_mesh_render.py -- --glb MESH.glb --colors C.npy --out PREFIX [--views side,front34,rear34]

C.npy: [n_verts, 3] RGB in 0..1 (vertex order of the imported mesh). Writes PREFIX_<view>.png (RGBA, transparent
background), Workbench engine with studio light, orthographic camera.
"""

import sys
import argparse
import bpy
import mathutils
import numpy as np

# view: (camera direction, ortho scale, (width, height) ratio[, centre]); without a centre the camera looks at the
# middle of the mesh
VIEWS = {
    "side": ((0, -1, 0), 1.12, (3, 2)),
    "front34": ((0.75, -0.75, 0.35), 1.0, (1, 1)),
    "rear34": ((-0.75, -0.75, 0.35), 1.0, (1, 1)),
    "front": ((1, 0, 0.05), 0.75, (1, 1)),
    "top": ((0, 0, 1), 1.12, (3, 2)),
    # head close-ups (centre, ortho scale 0.4): image pixel (u, v) of a res x res render = world
    # x = -0.45 + 0.4 u / res (side: z = 0.17 - 0.4 v / res; top: y = 0.2 - 0.4 v / res)
    "headside": ((0, -1, 0), 0.4, (1, 1), (-0.25, 0, -0.03)),
    "headtop": ((0, 0, 1), 0.4, (1, 1), (-0.25, 0, -0.03)),
    "headfront": ((1, 0, 0), 0.4, (1, 1), (-0.25, 0, -0.03)),
}


def dump(mesh, vertices: np.ndarray, folder: str):
    """Saves the vertices and the triangles of the mesh."""
    faces = [list(polygon.vertices) for polygon in mesh.polygons]
    np.save(f"{folder}/verts.npy", vertices)
    np.save(f"{folder}/faces.npy", np.array([face for face in faces if len(face) == 3]))
    quads = [face for face in faces if len(face) != 3]
    print("dumped", vertices.shape, len(faces), "faces,", len(quads), "non-triangles")


def set_colors(mesh, colors: np.ndarray):
    """Replaces the mesh's colour attributes with one per-vertex colour attribute."""
    for attribute in list(mesh.color_attributes):
        mesh.color_attributes.remove(attribute)
    attribute = mesh.color_attributes.new("region", "FLOAT_COLOR", "POINT")
    rgba = np.concatenate([colors, np.ones((len(colors), 1), np.float32)], 1)
    attribute.data.foreach_set("color", rgba.ravel())
    mesh.color_attributes.active_color = attribute


def subdivide(obj, mesh, levels: int):
    """Smooths the low-poly mesh.

    The asset is a 13k-vertex game mesh: the UV-seam duplicates (same position) are merged so the subdivision
    does not tear, the normals smoothed and the mesh subdivided; the vertex colours are interpolated over the
    new vertices.
    """
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=1e-5)
    bpy.ops.object.mode_set(mode="OBJECT")
    for polygon in mesh.polygons:
        polygon.use_smooth = True
    modifier = obj.modifiers.new("subsurf", "SUBSURF")
    modifier.levels = modifier.render_levels = levels
    modifier.uv_smooth = "NONE"


def setup_scene(texture: bool):
    """Workbench engine, studio light, transparent PNG output; returns the scene."""
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    shading = scene.display.shading
    shading.light = "STUDIO"
    if texture:
        shading.color_type = "TEXTURE"
    else:
        shading.color_type = "VERTEX"
    shading.show_specular_highlight = False
    shading.show_object_outline = False
    scene.view_settings.view_transform = "Standard"
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    return scene


def render_views(scene, vertices: np.ndarray, views: list[str], resolution: int, out: str):
    """Renders the views with an orthographic camera to <out>_<view>.png."""
    camera = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera.data.type = "ORTHO"
    lo = vertices.min(0)
    hi = vertices.max(0)
    mesh_center = mathutils.Vector(((lo + hi) / 2).tolist())

    for name in views:
        direction, scale, (ratio_width, ratio_height) = VIEWS[name][:3]
        if len(VIEWS[name]) > 3:
            center = mathutils.Vector(VIEWS[name][3])
        else:
            center = mesh_center
        scene.render.resolution_x = resolution
        scene.render.resolution_y = int(resolution * ratio_height / ratio_width)

        direction = mathutils.Vector(direction).normalized()
        camera.location = center + 3 * direction
        # -Z of the camera looks at the cow, its Y axis follows world z (straight top view: no rotation)
        if name in ("top", "headtop"):
            camera.rotation_euler = (0, 0, 0)
        else:
            camera.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
        camera.data.ortho_scale = scale

        scene.render.filepath = f"{out}_{name}.png"
        bpy.ops.render.render(write_still=True)
        print("rendered", scene.render.filepath)


if __name__ == "__main__":
    # Blender passes the script's own arguments after "--"
    if "--" in sys.argv:
        argv = sys.argv[sys.argv.index("--") + 1:]
    else:
        argv = []
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--glb", required=True)
    parser.add_argument("--dump")
    parser.add_argument("--colors")
    parser.add_argument("--out")
    parser.add_argument("--views", default="side,front34,rear34")
    parser.add_argument("--res", type=int, default=1000)
    parser.add_argument("--texture", action="store_true", help="the asset's own texture instead of --colors (landmark check)")
    parser.add_argument("--subdiv", type=int, default=2, help="Catmull-Clark levels at render time (0 = the raw low-poly mesh)")
    args = parser.parse_args(argv)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=args.glb)
    obj = [scene_object for scene_object in bpy.data.objects if scene_object.type == "MESH"][0]
    mesh = obj.data
    vertices = np.array([tuple(obj.matrix_world @ vertex.co) for vertex in mesh.vertices])

    if args.dump:
        dump(mesh, vertices, args.dump)
        sys.exit(0)

    if args.colors:
        colors = np.load(args.colors).astype(np.float32)
    else:
        colors = np.ones((len(vertices), 3), np.float32)
    assert len(colors) == len(vertices), (len(colors), len(vertices))
    set_colors(mesh, colors)
    if args.subdiv:
        subdivide(obj, mesh, args.subdiv)

    scene = setup_scene(args.texture)
    render_views(scene, vertices, args.views.split(","), args.res, args.out)
