"""Malzemeler: parmak izli plastilin, boyali karton, ahsap, cam goz, pamuk..."""
import bpy
class N:
    def __init__(s, name):
        s.m = bpy.data.materials.new(name); s.m.use_nodes = True
        s.t = s.m.node_tree; s.t.nodes.clear()
        s.out = s.t.nodes.new('ShaderNodeOutputMaterial')
    def n(s, typ, inp=None, **attrs):
        x = s.t.nodes.new('ShaderNode' + typ)
        for k, v in attrs.items(): setattr(x, k, v)
        for k, v in (inp or {}).items(): s.set(x.inputs[k], v)
        return x
    def set(s, sock, v):
        if isinstance(v, bpy.types.NodeSocket): s.t.links.new(v, sock)
        elif isinstance(v, bpy.types.Node): s.t.links.new(v.outputs[0], sock)
        else: sock.default_value = v
    def math(s, op, a, b=0.0, c=None):
        x = s.t.nodes.new('ShaderNodeMath'); x.operation = op
        s.set(x.inputs[0], a); s.set(x.inputs[1], b)
        if c is not None: s.set(x.inputs[2], c)
        return x.outputs[0]
    def vm(s, op, a, b=(0, 0, 0)):
        x = s.t.nodes.new('ShaderNodeVectorMath'); x.operation = op
        s.set(x.inputs[0], a); s.set(x.inputs[1], b)
        return x.outputs['Value'] if op in ('LENGTH', 'DOT_PRODUCT', 'DISTANCE') else x.outputs[0]
    def mix(s, f, a, b, mode='MIX'):
        x = s.t.nodes.new('ShaderNodeMix'); x.data_type = 'RGBA'; x.blend_type = mode
        s.set(x.inputs[0], f); s.set(x.inputs[6], a); s.set(x.inputs[7], b); return x.outputs[2]
    def ramp(s, f, stops):
        x = s.t.nodes.new('ShaderNodeValToRGB'); s.set(x.inputs[0], f); e = x.color_ramp.elements
        while len(e) < len(stops): e.new(0.5)
        for el, (p, c) in zip(e, stops): el.position = p; el.color = c if len(c) == 4 else (*c, 1)
        return x.outputs[0]
    def smooth(s, v, a, b):
        x = s.t.nodes.new('ShaderNodeMapRange'); x.interpolation_type = 'SMOOTHSTEP'
        s.set(x.inputs[0], v); x.inputs[1].default_value = a; x.inputs[2].default_value = b
        return x.outputs[0]
    def shader(s, sh): s.t.links.new(sh.outputs[0], s.out.inputs['Surface']); return s.m

def hexc(h):
    h = h.lstrip('#'); c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4 for x in c) + (1,)

TEX = 'out/tex/'; KIL_H = float(open(TEX + 'kil_h.txt').read()); KIL_U = 1.6
def _img(s, path, data=False, **kw):
    x = s.n('TexImage', **kw); x.image = bpy.data.images.load(TEX + path, check_existing=True)
    if data: x.image.colorspace_settings.name = 'Non-Color'
    return x
_c = {}
def clay(color, name=None, dirt=None, rough=.5, sss=.10, wet=0., fp=1.):
    """parmak izli plastilin (doku onceden uretildi, kutu izdusumu)"""
    key = (color, dirt, rough, sss, wet, fp)
    if key in _c: return _c[key]
    s = N(name or 'kil_' + color.strip('#')); col = hexc(color); tc = s.n('TexCoord').outputs['Object']
    take = s.n('Attribute', attribute_type='OBJECT', attribute_name='take').outputs['Fac']
    v = s.vm('ADD', tc, s.n('CombineXYZ', {0: take, 1: s.math('MULTIPLY', take, 2.3), 2: s.math('MULTIPLY', take, 1.7)}))
    v = s.n('Mapping', {'Vector': v, 'Scale': (1 / KIL_U,) * 3, 'Rotation': (.35, .2, .5)}).outputs[0]
    hi = _img(s, 'kil_h.png', True, projection='BOX', projection_blend=.25); s.set(hi.inputs[0], v)
    ci = _img(s, 'kil_c.png', True, projection='BOX', projection_blend=.25); s.set(ci.inputs[0], v); ch = s.n('SeparateColor', {0: ci.outputs[0]})
    bump = s.n('Bump', {'Height': hi.outputs[0], 'Strength': fp, 'Distance': KIL_H * 1.15})
    dark = tuple(c * .66 for c in col[:3]) + (1,); lite = tuple(min(1, c * 1.22 + .014) for c in col[:3]) + (1,)
    c = s.mix(ch.outputs[0], dark, lite); c = s.mix(s.math('MULTIPLY', ch.outputs[2], .22), c, dark)
    dr = hexc(dirt) if dirt else tuple(x * .4 for x in col[:3]) + (1,)
    c = s.mix(s.math('MULTIPLY', ch.outputs[1], .5), c, dr)
    b = s.n('BsdfPrincipled', {'Base Color': c, 'Roughness': s.math('ADD', s.math('MULTIPLY', ch.outputs[0], .14), rough - .07), 'Normal': bump, 'Specular IOR Level': .42,
                               'Subsurface Weight': sss, 'Subsurface Scale': .05, 'Coat Weight': wet, 'Coat Roughness': .12})
    b.inputs['Subsurface Radius'].default_value = (1., .45, .3)
    _c[key] = s.shader(b); return _c[key]

def tex(name, rough=.8, bump=.03, tint=None, strength=.6, emit=0.):
    """UV'li goruntu dokusu + _h yuksekligi"""
    s = N(name); uv = s.n('TexCoord').outputs['UV']; im = _img(s, name + '.png'); s.set(im.inputs[0], uv); h = _img(s, name + '_h.png', True); s.set(h.inputs[0], uv)
    c = im.outputs[0] if not tint else s.mix(1., im.outputs[0], hexc(tint), 'MULTIPLY')
    b = s.n('BsdfPrincipled', {'Base Color': c, 'Roughness': rough, 'Normal': s.n('Bump', {'Height': h.outputs[0], 'Strength': strength, 'Distance': bump})})
    return s.shader(b)

def eye(iris='#c9b53a', rim='#5d7a2a', pupil=0.5):
    s = N('goz'); tc = s.n('TexCoord').outputs['Object']; xyz = s.n('SeparateXYZ', {0: tc})
    x, z = xyz.outputs[0], xyz.outputs[2]
    r = s.math('SQRT', s.math('ADD', s.math('MULTIPLY', x, x), s.math('MULTIPLY', z, z)))
    pw = s.n('Attribute', attribute_type='OBJECT', attribute_name='pupil').outputs['Fac']
    px = s.math('DIVIDE', x, s.math('ADD', s.math('MULTIPLY', pw, .55), .12))
    pr = s.math('SQRT', s.math('ADD', s.math('MULTIPLY', px, px), s.math('MULTIPLY', z, z)))
    streak = s.n('TexNoise', {'Vector': tc, 'Scale': 14., 'Detail': 3.}).outputs[0]
    ir = s.mix(s.smooth(s.math('ADD', r, s.math('MULTIPLY', streak, .25)), .3, .95), hexc(iris), hexc(rim))
    c = s.mix(s.smooth(pr, .60, .66), (.004, .004, .005, 1), ir)
    c = s.mix(s.smooth(r, .84, .9), c, (.012, .009, .007, 1))
    b = s.n('BsdfPrincipled', {'Base Color': c, 'Roughness': .06, 'Coat Weight': 1., 'Coat Roughness': .02, 'Specular IOR Level': .7})
    return s.shader(b)

def flat(color, rough=.6, metal=0., name='duz', emit=0.):
    s = N(name); c = hexc(color)
    return s.shader(s.n('BsdfPrincipled', {'Base Color': c, 'Roughness': rough, 'Metallic': metal, 'Emission Color': c, 'Emission Strength': emit}))

def wood(color='#8a5a33', dark='#4a2b16', scale=1.0, axis='x', planks=0.0, name='ahsap', rough=.5):
    s = N(name); tc = s.n('TexCoord').outputs['Object']
    st = {'x': (.35, 5, 5), 'z': (5, 5, .35), 'y': (5, .35, 5)}[axis]
    m = s.n('Mapping', {'Vector': tc, 'Scale': tuple(q * scale for q in st)})
    vec = m.outputs[0]; gap = None
    if planks:
        o = {'x': 1, 'z': 0, 'y': 0}[axis]
        q = s.math('DIVIDE', s.n('SeparateXYZ', {0: tc}).outputs[o], planks); fl = s.math('FLOOR', q); fr = s.math('FRACT', q)
        vec = s.vm('ADD', vec, s.n('CombineXYZ', {0: s.math('MULTIPLY', fl, 7.3), 1: s.math('MULTIPLY', fl, 3.1)}))
        gap = s.smooth(s.math('MINIMUM', fr, s.math('SUBTRACT', 1., fr)), .0, .025)
    n1 = s.n('TexNoise', {'Vector': vec, 'Scale': 1.6, 'Detail': 6., 'Roughness': .6, 'Distortion': 1.1}).outputs[0]
    n2 = s.n('TexNoise', {'Vector': vec, 'Scale': 14., 'Detail': 3.}).outputs[0]
    f = s.math('ADD', s.math('MULTIPLY', n1, .8), s.math('MULTIPLY', n2, .25))
    c = s.ramp(f, [(.33, hexc(dark)), (.52, hexc(color)), (.72, tuple(min(1, x * 1.35) for x in hexc(color)[:3]))])
    h = f
    if gap is not None: c = s.mix(gap, (.012, .007, .004, 1), c); h = s.math('ADD', f, s.math('MULTIPLY', gap, .6))
    b = s.n('BsdfPrincipled', {'Base Color': c, 'Roughness': s.math('ADD', s.math('MULTIPLY', n2, .25), rough - .1), 'Normal': s.n('Bump', {'Height': h, 'Strength': .5, 'Distance': .03})})
    return s.shader(b)

def paint(c1, c2, name='boya', scale=1.0, gz=None):
    """firca izli boyali karton; gz=(z0,z1) dikey gecis"""
    s = N(name); tc = s.n('TexCoord').outputs['Object']
    w = s.n('TexNoise', {'Vector': tc, 'Scale': 1.1 * scale, 'Detail': 2.})
    m = s.n('Mapping', {'Vector': s.vm('ADD', tc, w.outputs[1]), 'Scale': (1.2 * scale, 1.2 * scale, 9 * scale), 'Rotation': (0, .5, 0)})
    br = s.n('TexNoise', {'Vector': m, 'Scale': 2.2, 'Detail': 5., 'Roughness': .62}).outputs[0]
    f = s.smooth(br, .3, .7)
    if gz:
        z = s.n('SeparateXYZ', {0: tc}).outputs[2]
        g = s.math('ADD', s.smooth(z, gz[0], gz[1]), s.math('MULTIPLY', s.math('SUBTRACT', br, .5), .9)); f = s.smooth(g, .1, .9)
    c = s.mix(f, hexc(c1), hexc(c2))
    b = s.n('BsdfPrincipled', {'Base Color': c, 'Roughness': .82, 'Normal': s.n('Bump', {'Height': br, 'Strength': .45, 'Distance': .05})})
    return s.shader(b)

def image(path, rough=.8, name='kagit', bump=.25, emit=0.):
    s = N(name); im = s.n('TexImage', interpolation='Cubic'); im.image = bpy.data.images.load(path, check_existing=True)
    s.set(im.inputs[0], s.n('TexCoord').outputs['UV'])
    tc = s.n('TexCoord').outputs['Object']
    n = s.n('TexNoise', {'Vector': tc, 'Scale': 18., 'Detail': 5.}).outputs[0]
    b = s.n('BsdfPrincipled', {'Base Color': im.outputs[0], 'Roughness': rough, 'Normal': s.n('Bump', {'Height': n, 'Strength': bump, 'Distance': .03})})
    return s.shader(b)

def cotton():
    s = N('pamuk'); tc = s.n('TexCoord').outputs['Object']
    n = s.n('TexNoise', {'Vector': tc, 'Scale': 16., 'Detail': 8., 'Roughness': .8, 'Distortion': 1.5}).outputs[0]
    b = s.n('BsdfPrincipled', {'Base Color': (.86, .85, .82, 1), 'Roughness': 1., 'Sheen Weight': .6, 'Subsurface Weight': .4, 'Subsurface Scale': .1,
                               'Normal': s.n('Bump', {'Height': n, 'Strength': 1., 'Distance': .12})})
    lw = s.n('LayerWeight', {'Blend': .35}).outputs[1]
    a = s.math('SUBTRACT', 1., s.smooth(s.math('ADD', lw, s.math('MULTIPLY', s.math('SUBTRACT', n, .5), 1.4)), .45, .95))
    mx = s.n('MixShader', {0: a, 1: s.n('BsdfTransparent'), 2: b})
    return s.shader(mx)
