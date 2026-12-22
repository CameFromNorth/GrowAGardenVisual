import bpy, math, numpy as np
from mathutils import Vector
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene; s.render.engine = 'CYCLES'; c = s.cycles
    c.device = 'CPU'; c.samples = 24; c.use_adaptive_sampling = True; c.adaptive_threshold = .04; c.adaptive_min_samples = 8
    c.use_denoising = True; c.denoiser = 'OPENIMAGEDENOISE'; c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'; c.denoising_prefilter = 'FAST'; c.denoising_quality = 'FAST'
    c.max_bounces = 4; c.diffuse_bounces = 2; c.glossy_bounces = 2; c.transmission_bounces = 2; c.transparent_max_bounces = 6
    c.caustics_reflective = c.caustics_refractive = False; c.sample_clamp_indirect = 4; c.use_light_tree = False
    s.render.use_persistent_data = True; s.render.resolution_x = 1080; s.render.resolution_y = 1920; s.render.fps = 12
    s.view_settings.view_transform = 'AgX'; s.view_settings.look = 'AgX - Medium High Contrast'
    s.render.image_settings.file_format = 'PNG'
    w = bpy.data.worlds.new('dunya'); s.world = w; w.use_nodes = True
    w.node_tree.nodes['Background'].inputs[0].default_value = (.10, .13, .19, 1); w.node_tree.nodes['Background'].inputs[1].default_value = .55
    return s
def link(o): bpy.context.collection.objects.link(o); return o
def aim(o, target): o.rotation_euler = (Vector(target) - o.location).to_track_quat('-Z', 'Y').to_euler()
def area(name, loc, target, size, power, color, spread=None):
    l = bpy.data.lights.new(name, 'AREA'); l.size = size; l.energy = power; l.color = color
    if spread: l.spread = spread
    o = link(bpy.data.objects.new(name, l)); o.location = loc; aim(o, target); return o
def camera(loc, target, lens=50, f=2.8, focus=None):
    c = bpy.data.cameras.new('kamera'); c.lens = lens; c.sensor_fit = 'VERTICAL'; c.sensor_height = 36
    o = link(bpy.data.objects.new('kamera', c)); o.location = loc; aim(o, target)
    c.dof.use_dof = True; c.dof.aperture_fstop = f; c.dof.focus_distance = (Vector(focus or target) - o.location).length
    bpy.context.scene.camera = o; return o
def lights(k=1.0):
    return [area('ana', (-3.4, -3.6, 5.2), (0, 0, .9), 1.5, 420 * k, (1, .80, .56)),
            area('dolgu', (4.2, -4.0, 2.4), (0, 0, 1), 3.0, 80 * k, (.62, .76, 1)),
            area('arka', (2.5, 1.5, 4.5), (0, -.2, 1.0), 1.0, 230 * k, (1, .72, .45), 1.9)]
def plane(name, w, h, mat, loc=(0, 0, 0), rot=(0, 0, 0)):
    me = bpy.data.meshes.new(name); me.from_pydata([(-w / 2, -h / 2, 0), (w / 2, -h / 2, 0), (w / 2, h / 2, 0), (-w / 2, h / 2, 0)], [], [(0, 1, 2, 3)])
    me.uv_layers.new(); me.materials.append(mat)
    o = link(bpy.data.objects.new(name, me)); o.location = loc; o.rotation_euler = rot; return o
def render(path, pct=100):
    s = bpy.context.scene; s.render.resolution_percentage = pct; s.render.filepath = path; bpy.ops.render.render(write_still=True)
