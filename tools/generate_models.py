"""Deterministically build the twenty-eight Lost Bots GLB assets in Blender.

Usage:
    blender -b --python tools/generate_models.py -- --output assets/models

The Rust loader has no API dependencies on this script. `BotBody` remains the
only tintable material. Every exported file is checked by a standalone GLB
validator before generation is reported as successful.
"""
import argparse
import json
import math
from pathlib import Path
import struct
import sys

import bpy
from mathutils import Vector

TAU = math.tau
EXPECTED = {
    "bot_hauler.glb", "bot_miner.glb", "bot_deep_miner.glb",
    "bot_researcher.glb", "bot_blocker.glb", "bot_climber.glb",
    "bot_floater.glb", "bot_bomber.glb", "launchpad.glb", "starship_s4.glb",
    "ramp_wedge.glb", "bridge_deck.glb", "tunnel_arch.glb",
    "landmark_tidal_beacon.glb", "landmark_geothermal.glb",
    "landmark_solar_obelisk.glb", "landmark_aether_spire.glb",
    "landmark_cryo_prism.glb",
    "portal_gate.glb", "energy_gate.glb", "pressure_plate.glb",
    "hazard_trap.glb", "holo_arrow.glb", "orbital_satellite.glb",
    "starship_pad.glb", "asteroid_rock.glb", "drop_pod_pad.glb",
    "orbital_station.glb",
}


def reset():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    for mat in list(bpy.data.materials):
        bpy.data.materials.remove(mat)


def material(name, color, metallic=0.0, roughness=0.45, emission=None, strength=1.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    p = mat.node_tree.nodes.get('Principled BSDF')
    p.inputs['Base Color'].default_value = (*color, 1.0)
    p.inputs['Metallic'].default_value = metallic
    p.inputs['Roughness'].default_value = roughness
    if emission:
        p.inputs['Emission Color'].default_value = (*emission, 1.0)
        p.inputs['Emission Strength'].default_value = strength
    return mat


def palette():
    return {
        'body': material('BotBody', (0.22, 0.48, 0.58), 0.55, 0.3),
        'dark': material('Graphite', (0.018, 0.028, 0.04), 0.75, 0.28),
        'metal': material('Titanium', (0.26, 0.34, 0.39), 0.82, 0.24),
        'light': material('Ceramic', (0.64, 0.72, 0.74), 0.35, 0.32),
        'cyan': material('IonCyan', (0.02, 0.25, 0.32), 0.2, 0.2, (0.02, 0.85, 1.0), 4.0),
        'amber': material('SolarAmber', (0.35, 0.12, 0.015), 0.25, 0.25, (1.0, 0.30, 0.025), 3.5),
        'coral': material('ThermalCoral', (0.35, 0.025, 0.015), 0.2, 0.3, (1.0, 0.07, 0.025), 3.5),
        'cobalt': material('CobaltSolar', (0.008, 0.025, 0.16), 0.65, 0.18),
        'rubber': material('RubberTreads', (0.008, 0.010, 0.014), 0.05, 0.82),
        'obsidian': material('ObsidianVisor', (0.004, 0.009, 0.018), 0.42, 0.08),
        'ceramic': material('HeroCeramic', (0.82, 0.88, 0.91), 0.18, 0.24),
        'gunmetal': material('GunmetalJoints', (0.055, 0.075, 0.095), 0.78, 0.35),
        'tungsten': material('Tungsten', (0.30, 0.34, 0.38), 0.88, 0.22),
        'hero_cobalt': material('ExplorerCobalt', (0.015, 0.075, 0.55), 0.52, 0.22),
        'orange': material('HazardOrange', (0.95, 0.16, 0.012), 0.28, 0.26),
        'yellow': material('SafetyYellow', (1.0, 0.62, 0.015), 0.24, 0.25),
        'emerald': material('GrappleEmerald', (0.012, 0.48, 0.29), 0.42, 0.24),
        'sky': material('FlightSkyCyan', (0.015, 0.48, 0.68), 0.40, 0.22),
        'crimson': material('BomberCrimson', (0.72, 0.018, 0.025), 0.35, 0.24),
    }


def finish(obj, name, mat, bevel=0.0, smooth=False):
    obj.name = name
    obj.data.materials.append(mat)
    if bevel:
        mod = obj.modifiers.new('Machined edge radii', 'BEVEL')
        mod.width = bevel
        mod.segments = 3 if bevel > 0.012 else 2
    if smooth:
        for poly in obj.data.polygons:
            poly.use_smooth = True
        mod = obj.modifiers.new('Area weighted normals', 'WEIGHTED_NORMAL')
        mod.keep_sharp = True
        mod.weight = 40
    return obj


def box(name, loc, size, mat, bevel=0.012, rot=None):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    obj = bpy.context.object
    obj.dimensions = size
    if rot:
        obj.rotation_euler = rot
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return finish(obj, name, mat, bevel, True)


def cyl(name, loc, radius, depth, mat, vertices=24, rot=None, bevel=0.006):
    bpy.ops.mesh.primitive_cylinder_add(vertices=vertices, radius=radius, depth=depth, location=loc)
    obj = bpy.context.object
    if rot:
        obj.rotation_euler = rot
    return finish(obj, name, mat, bevel, True)


def cone(name, loc, r1, r2, depth, mat, vertices=24, rot=None, bevel=0.004):
    bpy.ops.mesh.primitive_cone_add(vertices=vertices, radius1=r1, radius2=r2, depth=depth, location=loc)
    obj = bpy.context.object
    if rot:
        obj.rotation_euler = rot
    return finish(obj, name, mat, bevel, True)


def sphere(name, loc, scale, mat, segments=24, ring_count=12):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=segments, ring_count=ring_count, radius=1, location=loc)
    obj = bpy.context.object
    obj.scale = scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return finish(obj, name, mat, 0, True)


def torus(name, loc, major, minor, mat, rot=None):
    bpy.ops.mesh.primitive_torus_add(major_radius=major, minor_radius=minor,
        major_segments=48, minor_segments=8, location=loc)
    obj = bpy.context.object
    if rot:
        obj.rotation_euler = rot
    return finish(obj, name, mat, 0, True)


def mesh_obj(name, verts, faces, mat, bevel=0.008):
    data = bpy.data.meshes.new(name)
    data.from_pydata(verts, [], faces)
    data.update()
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    return finish(obj, name, mat, bevel, True)


def ring(name, loc, outer, inner, depth, mat, sides=8, rot=None):
    verts = []
    for z in (-depth / 2, depth / 2):
        for radius in (outer, inner):
            for i in range(sides):
                a = TAU * i / sides + math.pi / sides
                verts.append((radius * math.cos(a), radius * math.sin(a), z))
    faces = []
    for i in range(sides):
        j = (i + 1) % sides
        faces.extend([(i, j, sides + j, sides + i),
                      (2 * sides + i, 3 * sides + i, 3 * sides + j, 2 * sides + j),
                      (i, 2 * sides + i, 2 * sides + j, j),
                      (sides + i, sides + j, 3 * sides + j, 3 * sides + i)])
    obj = mesh_obj(name, verts, faces, mat, 0.008)
    obj.location = loc
    if rot:
        obj.rotation_euler = rot
    return obj


def panel_grid(px, pz, y, rows=3, cols=2):
    for r in range(rows):
        for c in range(cols):
            box('Inset armor tile', (px + c * 0.065, y, pz - r * 0.065),
                (0.052, 0.012, 0.052), P['metal'], 0.005)


def leg(side, hip, foot, radius=0.048):
    h = Vector(hip)
    f = Vector(foot)
    mid = (h + f) / 2
    direction = f - h
    obj = cyl('Jointed leg', mid, radius, direction.length, P['metal'], 16)
    obj.rotation_euler = direction.to_track_quat('Z', 'Y').to_euler()
    sphere('Shoulder bearing', hip, (radius * 1.5,) * 3, P['dark'])
    sphere('Foot shoe', foot, (radius * 1.65, radius * 1.65, radius), P['dark'])
    box('Shin light', (mid.x, mid.y - radius * 0.9, mid.z), (0.018, 0.012, direction.z * 0.42), P['cyan'], 0.003)


def common_greebles(width, y, z, count=5):
    for i in range(count):
        x = (i - (count - 1) / 2) * width / max(1, count - 1)
        box('Armor fastener', (x, y, z), (0.012, 0.012, 0.012), P['light'], 0.002)


def rod(name, start, end, radius, mat, vertices=16):
    a = Vector(start)
    b = Vector(end)
    direction = b - a
    obj = cyl(name, (a + b) / 2, radius, direction.length, mat, vertices=vertices)
    obj.rotation_euler = direction.to_track_quat('Z', 'Y').to_euler()
    return obj


def build_blocker():
    # Broad sentinel: overlapping armor, barrier pylons, and hydraulic outriggers.
    box('Tinted sentinel chassis', (0, 0, 0.40), (0.48, 0.34, 0.29), P['body'], 0.055)
    box('Graphite lower armor', (0, 0.015, 0.25), (0.58, 0.40, 0.16), P['dark'], 0.035)
    box('Titanium brow armor', (0, -0.18, 0.47), (0.42, 0.08, 0.12), P['metal'], 0.025)
    box('Sentinel optic', (0, -0.227, 0.48), (0.24, 0.018, 0.035), P['amber'], 0.005)
    box('Recessed chest vent cavity', (0, -0.181, 0.34), (0.31, 0.026, 0.13), P['dark'], 0.008)
    box('Chest vent ion slit', (0, -0.198, 0.34), (0.24, 0.009, 0.095), P['cyan'], 0.003)
    for z in (0.295, 0.325, 0.355, 0.385):
        box('Recessed chest vent rib', (0, -0.207, z), (0.27, 0.014, 0.012),
            P['metal'], 0.003)
    for s in (-1, 1):
        for y in (-0.13, 0.13):
            leg(s, (s * 0.25, y, 0.27), (s * 0.34, y * 1.25, 0.05), 0.052)
            rod('Outrigger hydraulic piston', (s * 0.24, y, 0.25),
                (s * 0.37, y * 1.38, 0.065), 0.025, P['metal'], vertices=16)
            rod('Outrigger graphite sleeve', (s * 0.25, y, 0.24),
                (s * 0.32, y * 1.22, 0.13), 0.037, P['dark'], vertices=16)
            box('Heavy deployable foot pad', (s * 0.37, y * 1.38, 0.03),
                (0.17, 0.18, 0.06), P['dark'], 0.015)
            box('Foot pad titanium shoe', (s * 0.37, y * 1.38, 0.058),
                (0.12, 0.13, 0.018), P['metal'], 0.005)
            box('Foot pad amber marker', (s * 0.405, y * 1.38 - 0.092, 0.035),
                (0.065, 0.009, 0.018), P['amber'], 0.002)
        box('Shield wing spar', (s * 0.32, -0.15, 0.43), (0.20, 0.10, 0.12),
            P['metal'], 0.018, rot=(0, 0, s * 0.18))
        box('Armored shoulder shield pylon', (s * 0.29, -0.08, 0.57),
            (0.16, 0.17, 0.22), P['metal'], 0.025,
            rot=(0, s * -0.12, s * 0.16))
        box('Shield pylon dark inset', (s * 0.37, -0.12, 0.59),
            (0.045, 0.12, 0.15), P['dark'], 0.01,
            rot=(0, s * -0.12, s * 0.16))
        box('Deployed energy shield', (s * 0.40, -0.25, 0.43), (0.17, 0.065, 0.48),
            P['body'], 0.025, rot=(0, s * -0.12, s * 0.16))
        for z in (0.20, 0.66):
            box('Shield amber edge', (s * 0.40, -0.288, z), (0.15, 0.012, 0.018),
                P['amber'], 0.003, rot=(0, s * -0.12, s * 0.16))
        box('Shield amber outer edge', (s * 0.475, -0.27, 0.43), (0.018, 0.012, 0.43),
            P['amber'], 0.003, rot=(0, s * -0.12, s * 0.16))
        emitter_mat = P['amber'] if s < 0 else P['cyan']
        torus('Barrier emitter housing', (s * 0.40, -0.31, 0.43), 0.061, 0.012,
              P['dark'], rot=(math.pi / 2, 0, 0))
        torus('Barrier amber cyan emitter', (s * 0.40, -0.323, 0.43), 0.046, 0.008,
              emitter_mat, rot=(math.pi / 2, 0, 0))
        cyl('Barrier emitter lens', (s * 0.40, -0.323, 0.43), 0.032, 0.012,
            emitter_mat, vertices=24, rot=(math.pi / 2, 0, 0))
    cyl('Beacon mast armored base', (0, 0.11, 0.565), 0.065, 0.07, P['dark'], vertices=16)
    cyl('Dorsal beacon mast', (0, 0.11, 0.69), 0.028, 0.28, P['metal'], vertices=12)
    for s in (-1, 1):
        rod('Beacon mast protective stay', (s * 0.042, 0.11, 0.59),
            (s * 0.025, 0.11, 0.75), 0.009, P['metal'], vertices=12)
    for z in (0.61, 0.75):
        torus('Beacon amber collar', (0, 0.11, z), 0.038, 0.009, P['amber'])
    sphere('Dorsal beacon', (0, 0.11, 0.85), (0.045, 0.045, 0.065), P['amber'])


def build_climber():
    # Light recon frame with wide visor, mag-pad claws, and rear cable winch.
    sphere('Tinted climber chassis', (0, 0, 0.38), (0.18, 0.16, 0.20), P['body'])
    box('Climber titanium belly', (0, 0.015, 0.27), (0.27, 0.25, 0.10), P['metal'], 0.025)
    box('Wide IonCyan recon visor', (0, -0.153, 0.43), (0.34, 0.035, 0.075), P['cyan'], 0.018)
    for s in (-1, 1):
        cyl('Brow headlamp housing', (s * 0.105, -0.174, 0.487), 0.032, 0.025,
            P['metal'], vertices=20, rot=(math.pi / 2, 0, 0))
        cyl('Twin brow headlamp lens', (s * 0.105, -0.189, 0.487), 0.023, 0.009,
            P['cyan'], vertices=20, rot=(math.pi / 2, 0, 0))
        leg(s, (s * 0.11, 0.025, 0.29), (s * 0.22, 0.09, 0.05), 0.030)
        rod('Articulated magnetic grapple upper arm', (s * 0.16, -0.10, 0.40),
            (s * 0.27, -0.27, 0.47), 0.032, P['metal'])
        sphere('Grappling shoulder bearing', (s * 0.16, -0.10, 0.40), (0.047,) * 3, P['dark'])
        sphere('Grappling elbow', (s * 0.27, -0.27, 0.47), (0.052,) * 3, P['dark'])
        cyl('Elbow cyan joint cap', (s * 0.31, -0.27, 0.47), 0.027, 0.012,
            P['cyan'], vertices=16, rot=(0, math.pi / 2, 0))
        rod('Grappling forearm', (s * 0.27, -0.27, 0.47),
            (s * 0.22, -0.40, 0.35), 0.027, P['metal'])
        rod('Grappling secondary actuator', (s * 0.18, -0.20, 0.43),
            (s * 0.23, -0.36, 0.36), 0.014, P['dark'], vertices=12)
        for prong in (-1, 1):
            rod('Grappling hook tine', (s * 0.22, -0.40, 0.35),
                (s * 0.22 + prong * 0.055, -0.45, 0.30), 0.014, P['metal'], vertices=12)
        box('Claw mag-pad housing', (s * 0.22, -0.405, 0.35), (0.085, 0.042, 0.055),
            P['dark'], 0.008, rot=(0.65, 0, 0))
        box('Glowing cyan magnetic pad', (s * 0.22, -0.43, 0.335), (0.068, 0.018, 0.040),
            P['cyan'], 0.005, rot=(0.65, 0, 0))
        box('Claw cyan sensor', (s * 0.24, -0.34, 0.40), (0.025, 0.07, 0.018), P['cyan'], 0.003)
    box('Rear winch backpack harness', (0, 0.19, 0.39), (0.28, 0.13, 0.21), P['dark'], 0.025)
    cyl('Rear cable-winch drum', (0, 0.275, 0.41), 0.075, 0.22, P['metal'],
        vertices=24, rot=(0, math.pi / 2, 0))
    for x in (-0.12, 0.12):
        cyl('Winch drum end flange', (x, 0.275, 0.41), 0.092, 0.018, P['dark'],
            vertices=24, rot=(0, math.pi / 2, 0))
        torus('Winch cyan status ring', (x * 1.09, 0.275, 0.41), 0.065, 0.007,
              P['cyan'], rot=(0, math.pi / 2, 0))
    for x in (-0.055, 0, 0.055):
        torus('Winch cable wrap', (x, 0.275, 0.41), 0.077, 0.008,
              P['dark'], rot=(0, math.pi / 2, 0))
    for s in (-1, 1):
        rod('Winch harness upright', (s * 0.14, 0.14, 0.29),
            (s * 0.14, 0.23, 0.55), 0.015, P['metal'], vertices=12)
    rod('Winch harness crown', (-0.14, 0.23, 0.55), (0.14, 0.23, 0.55),
        0.015, P['metal'], vertices=12)

    # Twin dorsal spools feed visibly braided guides to the grapple harness.
    for s in (-1, 1):
        x = s * 0.058
        cyl('Sculpted Titanium grappling-winch spool', (x, 0.275, 0.495), 0.038, 0.078,
            P['metal'], vertices=24, rot=(0, math.pi / 2, 0))
        for flange in (-1, 1):
            cyl('Winch spool beveled end flange', (x + flange * 0.044, 0.275, 0.495),
                0.047, 0.012, P['metal'], vertices=24,
                rot=(0, math.pi / 2, 0), bevel=0.003)
        for wrap in (-0.022, 0, 0.022):
            torus('Braided cable Graphite wrap', (x + wrap, 0.275, 0.495), 0.040, 0.006,
                  P['dark'], rot=(0, math.pi / 2, 0))
        path = [(x, 0.25, 0.49), (s * 0.15, 0.19, 0.51),
                (s * 0.15, -0.035, 0.44), (s * 0.16, -0.10, 0.40)]
        for a, b in zip(path, path[1:]):
            for strand in (-1, 1):
                offset = (strand * 0.005, 0, strand * 0.004)
                start = tuple(a[i] + offset[i] for i in range(3))
                end = tuple(b[i] + offset[i] for i in range(3))
                rod('Twin braided Graphite cable guide', start, end, 0.006,
                    P['dark'], vertices=10)
    cyl('IonCyan magnetic-anchor capacitor core', (0, 0.343, 0.41), 0.047, 0.024,
        P['cyan'], vertices=32, rot=(math.pi / 2, 0, 0), bevel=0.004)
    torus('Titanium capacitor core bezel', (0, 0.343, 0.41), 0.054, 0.008,
          P['metal'], rot=(math.pi / 2, 0, 0))
    for x in (-0.025, 0, 0.025):
        box('Capacitor core segmented heat-sink', (x, 0.359, 0.41),
            (0.008, 0.010, 0.065), P['dark'], 0.002)

    # A machined brow and two optic bezels sharpen the original recon face.
    brow = [(-0.15, -0.184, 0.510), (0.15, -0.184, 0.510),
            (0.15, -0.184, 0.530), (0, -0.194, 0.548), (-0.15, -0.184, 0.530),
            (-0.15, -0.145, 0.510), (0.15, -0.145, 0.510),
            (0.15, -0.145, 0.530), (0, -0.145, 0.548), (-0.15, -0.145, 0.530)]
    mesh_obj('Beveled Titanium visor brow', brow,
             [(0, 1, 2, 3, 4), (5, 9, 8, 7, 6), (0, 5, 6, 1),
              (1, 6, 7, 2), (2, 7, 8, 3), (3, 8, 9, 4), (4, 9, 5, 0)],
             P['metal'], 0.004)
    for s in (-1, 1):
        torus('Titanium cliff-scanner optic bezel', (s * 0.105, -0.198, 0.487),
              0.029, 0.005, P['metal'], rot=(math.pi / 2, 0, 0))
        box('Chest SolarAmber harness safety latch', (s * 0.065, -0.163, 0.325),
            (0.045, 0.018, 0.028), P['amber'], 0.005)
        box('Shoulder SolarAmber safety latch', (s * 0.16, -0.125, 0.40),
            (0.027, 0.035, 0.025), P['amber'], 0.004)

        knee = (s * 0.182, 0.0575, 0.17)
        cyl('Graphite knee joint cap', knee, 0.036, 0.018, P['dark'],
            vertices=20, rot=(0, math.pi / 2, 0))
        cyl('Knee cap Titanium pivot bolt', (s * 0.194, 0.0575, 0.17), 0.012, 0.008,
            P['metal'], vertices=6, rot=(0, math.pi / 2, 0), bevel=0.002)
        cyl('Graphite articulated elbow cap', (s * 0.316, -0.27, 0.47), 0.033, 0.012,
            P['dark'], vertices=20, rot=(0, math.pi / 2, 0))

        # Grounded piton teeth and forward claw serrations stay within the tracks.
        box('Titanium foot crampon sole', (s * 0.22, 0.09, 0.0375),
            (0.085, 0.11, 0.025), P['metal'], 0.005)
        for tooth in (-1, 0, 1):
            cone('Serrated Titanium foot piton', (s * 0.22 + tooth * 0.025, 0.035, 0.0325),
                 0.003, 0.012, 0.025, P['metal'], vertices=8, bevel=0.001)
            cone('Serrated Titanium claw piton', (s * 0.22 + tooth * 0.035, -0.45, 0.30),
                 0.003, 0.010, 0.020, P['metal'], vertices=8,
                 rot=(-math.pi / 2, 0, 0), bevel=0.001)


def build_floater():
    # Ceramic aerial chassis with shrouded fans and compact aero surfaces.
    # Hull and outriggers remain below the glTF p.y > 0.50 rotor cutoff.
    sphere('Tinted streamlined hull', (0, -0.02, 0.39), (0.23, 0.32, 0.11), P['body'])
    sphere('Ceramic dorsal fairing', (0, 0.03, 0.44), (0.18, 0.25, 0.06), P['light'])
    box('IonCyan flight visor', (0, -0.285, 0.42), (0.24, 0.035, 0.045), P['cyan'], 0.012)
    brow = [(-0.125, -0.318, 0.450), (0.125, -0.318, 0.450),
            (0.125, -0.318, 0.466), (0, -0.326, 0.482), (-0.125, -0.318, 0.466),
            (-0.125, -0.284, 0.450), (0.125, -0.284, 0.450),
            (0.125, -0.284, 0.466), (0, -0.292, 0.482), (-0.125, -0.284, 0.466)]
    mesh_obj('Sculpted Titanium visor brow hood', brow,
             [(0, 1, 2, 3, 4), (5, 9, 8, 7, 6), (0, 5, 6, 1),
              (1, 6, 7, 2), (2, 7, 8, 3), (3, 8, 9, 4), (4, 9, 5, 0)],
             P['metal'], 0.004)
    for s in (-1, 1):
        rod('Rotor outrigger', (s * 0.13, 0.07, 0.44),
            (s * 0.31, 0.09, 0.48), 0.020, P['light'])
        # All spinning geometry stays above the glTF p.y > 0.50 threshold.
        torus('Tilt-rotor ceramic ring', (s * 0.34, 0.09, 0.57), 0.16, 0.026, P['light'])
        torus('Ducted-fan stator outer shroud', (s * 0.34, 0.09, 0.57), 0.151, 0.014, P['dark'])
        torus('IonCyan rotor rim', (s * 0.34, 0.09, 0.57), 0.125, 0.010, P['cyan'])
        torus('IonCyan ducted intake ring', (s * 0.34, 0.09, 0.546), 0.137, 0.006, P['cyan'])
        cyl('IonCyan rotor hub', (s * 0.34, 0.09, 0.57), 0.045, 0.055, P['cyan'], vertices=24)
        ring('Beveled Titanium pitch-control collar', (s * 0.34, 0.09, 0.570), 0.055, 0.040, 0.016,
             P['metal'], sides=16)
        for a in (0, math.pi / 2):
            box('Rotor blade', (s * 0.34, 0.09, 0.57), (0.21, 0.025, 0.012),
                P['metal'], 0.004, rot=(0, 0, a))
            for end in (-1, 1):
                dx = 0.130 * math.cos(a) * end
                dy = 0.130 * math.sin(a) * end
                box('Titanium rotor blade tip winglet', (s * 0.34 + dx, 0.09 + dy, 0.580),
                    (0.034, 0.018, 0.008), P['metal'], 0.003, rot=(0, end * s * 0.35, a))
        # A fixed ventral shroud and four struts remain below the rotor shader cutoff.
        torus('Sculpted Titanium shrouded coaxial stabilizer ring',
              (s * 0.34, 0.09, 0.480), 0.174, 0.010, P['metal'])
        torus('Graphite stabilizer ring inner bevel',
              (s * 0.34, 0.09, 0.480), 0.158, 0.004, P['dark'])
        for a in (0, math.pi / 2, math.pi, 3 * math.pi / 2):
            radial = Vector((math.cos(a), math.sin(a), 0))
            rod('Titanium coaxial shroud stabilizer strut',
                Vector((s * 0.34, 0.09, 0.480)) + radial * 0.105,
                Vector((s * 0.34, 0.09, 0.480)) + radial * 0.174,
                0.006, P['metal'], vertices=10)
        torus('Side intake dark housing', (s * 0.205, -0.035, 0.38), 0.082, 0.016,
              P['dark'], rot=(0, math.pi / 2, 0))
        torus('Side glowing cyan vent ring', (s * 0.222, -0.035, 0.38), 0.063, 0.009,
              P['cyan'], rot=(0, math.pi / 2, 0))
        mesh_obj('Angled aero stabilizer winglet', [
            (s * 0.15, 0.12, 0.38), (s * 0.43, 0.25, 0.34),
            (s * 0.45, 0.34, 0.32), (s * 0.17, 0.22, 0.34),
            (s * 0.15, 0.12, 0.40), (s * 0.43, 0.25, 0.36),
            (s * 0.45, 0.34, 0.34), (s * 0.17, 0.22, 0.36)],
            [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1),
             (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)], P['light'], 0.004)
        mesh_obj('Rear stabilizer fin', [(s * 0.08, 0.20, 0.40), (s * 0.28, 0.37, 0.43),
                 (s * 0.26, 0.38, 0.23), (s * 0.08, 0.23, 0.29)],
                 [(0, 1, 2, 3)], P['light'], 0.008)
        box('Graphite lateral micro-stabilizer gyro pod', (s * 0.215, 0.115, 0.405),
            (0.045, 0.105, 0.065), P['dark'], 0.014, rot=(0, 0, s * 0.15))
        box('IonCyan gyro balance LED', (s * 0.240, 0.100, 0.415),
            (0.009, 0.052, 0.012), P['cyan'], 0.003)
        cyl('Gyro pod Titanium pivot', (s * 0.215, 0.115, 0.443), 0.022, 0.030,
            P['metal'], vertices=16)
    for s in (-1, 1):
        rod('Shock-absorber landing strut', (s * 0.10, 0.02, 0.29),
            (s * 0.17, 0.05, 0.055), 0.022, P['metal'])
        rod('Shock-absorber dark sleeve', (s * 0.11, 0.025, 0.25),
            (s * 0.15, 0.045, 0.12), 0.032, P['dark'], vertices=16)
        for z, x, y in ((0.13, 0.147, 0.044), (0.16, 0.142, 0.041), (0.19, 0.136, 0.038)):
            torus('Landing shock spring coil', (s * x, y, z), 0.030, 0.006, P['metal'])
        box('Graphite landing-skid shock damper', (s * 0.17, -0.015, 0.060),
            (0.048, 0.075, 0.055), P['dark'], 0.010, rot=(0.28, 0, 0))
        box('Shock-absorber landing skid', (s * 0.17, 0.05, 0.0175),
            (0.055, 0.21, 0.035), P['dark'], 0.008)
        box('Skid titanium wear strip', (s * 0.17, 0.05, 0.038),
            (0.037, 0.15, 0.009), P['metal'], 0.003)


def build_bomber():
    # Heavy demolition crawler with caged plasma and reinforced blast gear.
    box('Tinted demolition chassis', (0, -0.03, 0.38), (0.47, 0.36, 0.29), P['body'], 0.05)
    box('Graphite belly armor', (0, 0.0, 0.24), (0.58, 0.43, 0.15), P['dark'], 0.035)
    box('Bomber face plate', (0, -0.225, 0.41), (0.36, 0.07, 0.16), P['dark'], 0.025)
    box('Bomber thermal optic', (0, -0.267, 0.43), (0.22, 0.018, 0.04), P['coral'], 0.005)
    for s in (-1, 1):
        for y in (-0.14, 0.13):
            leg(s, (s * 0.25, y, 0.27), (s * 0.34, y * 1.25, 0.05), 0.054)
            box('Reinforced blast boot', (s * 0.34, y * 1.38, 0.025),
                (0.18, 0.20, 0.05), P['metal'], 0.012)
            box('Blast boot graphite sole', (s * 0.34, y * 1.38, 0.012),
                (0.19, 0.21, 0.024), P['dark'], 0.005)
            box('Blast boot hazard marker', (s * 0.34, y * 1.38 - 0.104, 0.03),
                (0.10, 0.009, 0.018), P['amber'], 0.002)
    cyl('Volatile plasma core', (0, 0.30, 0.52), 0.17, 0.46, P['coral'], vertices=32, bevel=0.012)
    for z in (0.31, 0.40, 0.52, 0.64, 0.73):
        torus('Ribbed metallic containment rib', (0, 0.30, z), 0.19, 0.022, P['metal'])
        torus('Containment rib dark inset', (0, 0.30, z), 0.190, 0.009, P['dark'])
    for a in TAU * 0 / 6, TAU * 1 / 6, TAU * 2 / 6, TAU * 3 / 6, TAU * 4 / 6, TAU * 5 / 6:
        box('Containment cage upright', (0.19 * math.cos(a), 0.30 + 0.19 * math.sin(a), 0.52),
            (0.025, 0.025, 0.48), P['metal'], 0.004, rot=(0, 0, a))
    for i, a in enumerate((math.pi / 4, 3 * math.pi / 4, 5 * math.pi / 4, 7 * math.pi / 4)):
        x, y = 0.265 * math.cos(a), 0.30 + 0.265 * math.sin(a)
        box('Angled hazard warning fin', (x, y, 0.53), (0.16, 0.032, 0.27),
            P['dark'], 0.006, rot=(0, 0.18 * (-1) ** i, a))
        tip_mat = P['amber'] if i % 2 == 0 else P['coral']
        box('Hazard fin warning tip', (0.325 * math.cos(a), 0.30 + 0.325 * math.sin(a), 0.635),
            (0.065, 0.035, 0.055), tip_mat, 0.005, rot=(0, 0, a))
    sphere('Plasma core crown', (0, 0.30, 0.77), (0.12, 0.12, 0.055), P['coral'])
    for s in (-1, 1):
        rod('Rear pressure pipe elbow', (s * 0.12, 0.15, 0.34),
            (s * 0.12, 0.49, 0.34), 0.032, P['dark'], vertices=16)
        rod('Rear pressure-relief vent pipe', (s * 0.12, 0.49, 0.34),
            (s * 0.12, 0.49, 0.47), 0.032, P['metal'], vertices=16)
        rod('Pressure pipe armored sleeve', (s * 0.12, 0.49, 0.37),
            (s * 0.12, 0.49, 0.43), 0.043, P['dark'], vertices=16)
        torus('Pressure vent coral outlet', (s * 0.12, 0.49, 0.475), 0.036, 0.008,
              P['coral'])


def build_hauler():
    # Broad cargo quadruped: low silhouette, two chunky containers.
    box('Tinted cargo spine', (0, 0, 0.32), (0.38, 0.39, 0.19), P['body'], 0.045)
    box('Belly chassis', (0, 0.015, 0.22), (0.48, 0.29, 0.11), P['dark'], 0.03)
    for s in (-1, 1):
        x = s * 0.245
        box('Cargo pod', (x, 0, 0.37), (0.17, 0.39, 0.26), P['body'], 0.035)
        box('Pod inset', (x + s * 0.083, 0, 0.37), (0.018, 0.27, 0.15), P['metal'], 0.008)
        box('Pod status', (x + s * 0.095, 0, 0.40), (0.012, 0.17, 0.025), P['amber'], 0.004)
        for y in (-0.13, 0.13):
            leg(s, (x, y, 0.25), (s * 0.30, y * 1.35, 0.055), 0.035)
            # Recessed wheel and tread cowls stay inside the original side tracks.
            cyl('Graphite armored side wheel', (s * 0.300, y, 0.120), 0.065, 0.035,
                P['dark'], vertices=24, rot=(0, math.pi / 2, 0))
            torus('Graphite tread cowl rim', (s * 0.320, y, 0.120), 0.068, 0.009,
                  P['dark'], rot=(0, math.pi / 2, 0))
            box('Graphite armored tread cowl', (s * 0.324, y, 0.160),
                (0.022, 0.135, 0.055), P['dark'], 0.010)
            for tread in (-0.040, 0, 0.040):
                box('Recessed Graphite tread block', (s * 0.320, y + tread, 0.056),
                    (0.030, 0.028, 0.016), P['dark'], 0.003)
    box('Front bumper', (0, -0.225, 0.28), (0.32, 0.055, 0.10), P['metal'], 0.018)
    for z in (0.245, 0.320):
        box('Beveled SolarAmber front safety bumper bar', (0, -0.260, z),
            (0.34, 0.018, 0.022), P['amber'], 0.005)
    for x in (-0.11, 0.11):
        cyl('Headlamp', (x, -0.257, 0.30), 0.028, 0.018, P['amber'], rot=(math.pi / 2, 0, 0))
    rod('Articulated welding upper arm', (0.20, -0.16, 0.40),
        (0.30, -0.31, 0.34), 0.034, P['metal'])
    sphere('Welding elbow', (0.30, -0.31, 0.34), (0.048,) * 3, P['dark'])
    rod('Articulated welding forearm', (0.30, -0.31, 0.34),
        (0.20, -0.45, 0.25), 0.029, P['metal'])
    rod('Sculpted Titanium builder-arm hydraulic piston', (0.17, -0.18, 0.415),
        (0.27, -0.34, 0.355), 0.012, P['metal'], vertices=16)
    rod('Graphite hydraulic piston sleeve', (0.17, -0.18, 0.415),
        (0.225, -0.265, 0.380), 0.019, P['dark'], vertices=16)
    sphere('Hydraulic arm shoulder bearing', (0.17, -0.18, 0.415), (0.025,) * 3, P['dark'])
    rod('Titanium forearm hydraulic piston', (0.32, -0.30, 0.365),
        (0.22, -0.44, 0.265), 0.010, P['metal'], vertices=16)
    rod('Graphite forearm damper sleeve', (0.32, -0.30, 0.365),
        (0.275, -0.36, 0.325), 0.016, P['dark'], vertices=16)
    cyl('Welding torch nozzle', (0.20, -0.48, 0.245), 0.045, 0.10, P['dark'],
        rot=(math.pi / 2, 0, 0))
    cone('IonCyan welding emitter', (0.20, -0.545, 0.245), 0.032, 0.008, 0.055, P['cyan'],
         vertices=20, rot=(-math.pi / 2, 0, 0))
    # Compact dorsal gantry and cargo rails frame the twin construction pods.
    for s in (-1, 1):
        for y in (-0.13, 0.18):
            rod('Micro-gantry upright', (s * 0.24, y, 0.49),
                (s * 0.24, y, 0.64), 0.018, P['metal'], vertices=12)
            sphere('Gantry hinge', (s * 0.24, y, 0.50), (0.026,) * 3, P['dark'])
        rod('Cargo rack longitudinal rail', (s * 0.24, -0.15, 0.65),
            (s * 0.24, 0.20, 0.65), 0.018, P['metal'], vertices=12)
        box('Rack amber marker', (s * 0.24, 0.17, 0.674),
            (0.035, 0.055, 0.012), P['amber'], 0.003)
    for y in (-0.13, 0.18):
        rod('Micro-gantry cross arch', (-0.24, y, 0.64),
            (0.24, y, 0.64), 0.020, P['metal'], vertices=12)
    box('Gantry central cargo clamp', (0, 0.025, 0.655),
        (0.10, 0.20, 0.035), P['dark'], 0.008)
    cyl('Dorsal IonCyan material-fabricator holo-emitter core', (0, 0.025, 0.610),
        0.042, 0.070, P['cyan'], vertices=24, bevel=0.004)
    for s in (-1, 1):
        rod('Titanium holo-emitter guard rail', (s * 0.057, -0.055, 0.575),
            (s * 0.057, 0.105, 0.575), 0.006, P['metal'], vertices=10)
        for y in (-0.055, 0.105):
            rod('Holo-emitter guard-rail upright', (s * 0.057, y, 0.575),
                (s * 0.057, y, 0.645), 0.006, P['metal'], vertices=10)
    for z in (0.27, 0.31, 0.35, 0.39, 0.43):
        box('Rear heat-vent louver', (0, 0.207, z), (0.27, 0.018, 0.014),
            P['metal'], 0.003, rot=(-0.25, 0, 0))
    for s in (-1, 1):
        rod('Front stabilizer fork mount', (s * 0.13, -0.20, 0.29),
            (s * 0.14, -0.40, 0.20), 0.023, P['metal'], vertices=12)
        box('Front stabilizer fork', (s * 0.14, -0.45, 0.18),
            (0.055, 0.16, 0.035), P['dark'], 0.008,
            rot=(0.18, 0, 0))
        box('Stabilizer fork toe', (s * 0.14, -0.515, 0.185),
            (0.065, 0.035, 0.025), P['metal'], 0.005)
    common_greebles(0.25, 0.20, 0.32, 4)


def build_miner():
    # Compact agile miner with an external drill and asymmetrical tool head.
    sphere('Tinted rounded chassis', (0, 0, 0.34), (0.22, 0.19, 0.18), P['body'])
    box('Armored face', (0, -0.17, 0.37), (0.30, 0.09, 0.13), P['metal'], 0.025)
    box('Visor', (0, -0.224, 0.40), (0.20, 0.015, 0.035), P['cyan'], 0.008)
    for s in (-1, 1):
        leg(s, (s * 0.15, 0.02, 0.28), (s * 0.25, 0.06, 0.055), 0.042)
        cyl('Hip actuator', (s * 0.22, 0.07, 0.27), 0.05, 0.09, P['dark'], rot=(0, math.pi / 2, 0))
    cyl('Drill motor', (0, -0.27, 0.29), 0.11, 0.20, P['dark'], rot=(math.pi / 2, 0, 0))
    cone('Rotary plasma drill tip', (0, -0.43, 0.29), 0.115, 0.004, 0.28, P['light'],
         vertices=32, rot=(-math.pi / 2, 0, 0))
    for y, radius in ((-0.325, 0.105), (-0.405, 0.075), (-0.48, 0.042)):
        torus('SolarAmber rotary drill ring', (0, y, 0.29), radius, 0.012, P['amber'],
              rot=(math.pi / 2, 0, 0))
    for a in (0, math.pi / 2, math.pi, 3 * math.pi / 2):
        x, z = 0.09 * math.cos(a), 0.09 * math.sin(a)
        box('Drill plasma flute', (x, -0.37, 0.29 + z), (0.022, 0.23, 0.022), P['metal'], 0.004,
            rot=(0, a, 0))
    box('Backpack', (0, 0.19, 0.38), (0.23, 0.11, 0.20), P['dark'], 0.025)
    box('Armored brow visor guard', (0, -0.229, 0.435), (0.26, 0.035, 0.035),
        P['dark'], 0.009)
    for s in (-1, 1):
        box('Visor guard side cheek', (s * 0.135, -0.207, 0.40),
            (0.025, 0.055, 0.09), P['metal'], 0.007)
        rod('Shoulder hydraulic strut', (s * 0.16, -0.075, 0.38),
            (s * 0.085, -0.215, 0.29), 0.020, P['metal'], vertices=12)
        rod('Hydraulic graphite sleeve', (s * 0.13, -0.12, 0.355),
            (s * 0.10, -0.17, 0.325), 0.027, P['dark'], vertices=12)
        sphere('Strut chassis bearing', (s * 0.16, -0.075, 0.38),
            (0.030,) * 3, P['dark'])
        box('Plasma intake vent housing', (s * 0.205, 0.015, 0.36),
            (0.018, 0.13, 0.11), P['metal'], 0.006)
        for z in (0.325, 0.36, 0.395):
            box('Glowing plasma intake vent', (s * 0.217, 0.015, z),
                (0.009, 0.095, 0.014), P['cyan'], 0.002)

    # A segmented roll-cage arch and low hazard beacon crown the cab.
    cage = [(-0.18, -0.09, 0.35), (-0.17, -0.09, 0.46),
            (-0.10, -0.09, 0.515), (0, -0.09, 0.525),
            (0.10, -0.09, 0.515), (0.17, -0.09, 0.46),
            (0.18, -0.09, 0.35)]
    for a, b in zip(cage, cage[1:]):
        rod('Sculpted Titanium cab roll-cage arch', a, b, 0.016, P['metal'], vertices=16)
    for s in (-1, 1):
        sphere('Roll-cage armored hinge', (s * 0.18, -0.09, 0.35), (0.025,) * 3, P['dark'])
        rod('Roll-cage rear brace', (s * 0.18, -0.09, 0.46),
            (s * 0.13, 0.12, 0.50), 0.012, P['metal'], vertices=12)
    cyl('Beacon armored roof socket', (0, -0.09, 0.522), 0.027, 0.018,
        P['dark'], vertices=20)
    sphere('SolarAmber roof hazard beacon', (0, -0.09, 0.532), (0.022, 0.030, 0.010), P['amber'])

    # Paired hydraulic rams and bolted collar hardware flank the drill housing.
    ring('Beveled Titanium drill-chuck collar', (0, -0.355, 0.29), 0.116, 0.094, 0.018,
         P['metal'], sides=16, rot=(math.pi / 2, 0, 0))
    for i in range(8):
        a = TAU * i / 8
        x, z = 0.105 * math.cos(a), 0.105 * math.sin(a)
        cyl('Beveled drill-chuck collar bolt', (x, -0.369, 0.29 + z), 0.009, 0.012,
            P['metal'], vertices=6, rot=(math.pi / 2, 0, 0), bevel=0.002)
    for s in (-1, 1):
        rod('Twin drill stabilizer piston', (s * 0.15, -0.18, 0.34),
            (s * 0.14, -0.36, 0.255), 0.018, P['metal'], vertices=16)
        rod('Graphite drill recoil damper', (s * 0.15, -0.18, 0.225),
            (s * 0.14, -0.35, 0.215), 0.025, P['dark'], vertices=16)
        sphere('Stabilizer ball mount', (s * 0.15, -0.18, 0.34), (0.026,) * 3, P['dark'])
        for a, mat in ((0.25, P['coral']), (math.pi - 0.25, P['amber'])):
            x, z = 0.091 * math.cos(a), 0.091 * math.sin(a)
            box('Glowing drill-heat vent', (x, -0.374, 0.29 + z),
                (0.018, 0.012, 0.035), mat, 0.003, rot=(0, a, 0))

    # Curved fender flares and exposed suspension occupy the original side tracks.
    for s in (-1, 1):
        x = s * 0.255
        cyl('Bogie graphite wheel', (x, 0.06, 0.12), 0.070, 0.045,
            P['dark'], vertices=24, rot=(0, math.pi / 2, 0))
        torus('Titanium bogie fender flare', (s * 0.279, 0.06, 0.12), 0.080, 0.012,
              P['metal'], rot=(0, math.pi / 2, 0))
        for y in (-0.025, 0.025, 0.075, 0.125):
            box('Bogie tread block', (x, y, 0.050), (0.052, 0.022, 0.018),
                P['metal'], 0.004, rot=(0.25, 0, 0))
        rod('Graphite bogie suspension strut', (s * 0.19, 0.02, 0.28),
            (x, 0.06, 0.12), 0.018, P['dark'], vertices=16)
        sphere('Bogie suspension pivot', (x, 0.06, 0.12), (0.025, 0.035, 0.035), P['metal'])

    # Rear-visible ion cell with individually machined cooling ribs.
    box('Dorsal IonCyan battery pack', (0, 0.244, 0.39), (0.13, 0.024, 0.11),
        P['cyan'], 0.008)
    for x in (-0.05, -0.03, -0.01, 0.01, 0.03, 0.05):
        box('Titanium battery cooling rib', (x, 0.250, 0.39), (0.007, 0.010, 0.105),
            P['metal'], 0.002)
    for x in (-0.08, -0.04, 0.0, 0.04, 0.08):
        box('Dorsal heat-sink fin', (x, 0.18, 0.515), (0.014, 0.15, 0.075),
            P['metal'], 0.003)
    box('Heat-sink fin base', (0, 0.18, 0.482), (0.21, 0.13, 0.018),
        P['dark'], 0.004)


def build_deep_miner():
    # Heavy excavation platform dominated by a ventral plasma auger and roll cage.
    box('Heavy tinted shell', (0, 0.035, 0.39), (0.40, 0.38, 0.25), P['body'], 0.065)
    box('Lower armored chassis', (0, 0.015, 0.25), (0.50, 0.37, 0.14), P['dark'], 0.035)
    for s in (-1, 1):
        box('Side excavation bank', (s * 0.27, 0.05, 0.38), (0.13, 0.31, 0.24), P['metal'], 0.03)
        box('Side luminous seam', (s * 0.342, 0.05, 0.41), (0.015, 0.23, 0.035), P['amber'], 0.004)
        for y in (-0.13, 0.10, 0.20):
            leg(s, (s * 0.25, y, 0.26), (s * 0.32, y * 1.35, 0.05), 0.047)
        rod('Roll cage side rail', (s * 0.24, -0.15, 0.50),
            (s * 0.24, 0.24, 0.61), 0.025, P['metal'])
        rod('Roll cage front upright', (s * 0.24, -0.15, 0.30),
            (s * 0.24, -0.15, 0.55), 0.025, P['metal'])
    rod('Roll cage crown', (-0.24, -0.15, 0.55), (0.24, -0.15, 0.55), 0.026, P['metal'])
    rod('Roll cage dorsal spine', (0, -0.15, 0.61), (0, 0.25, 0.6499), 0.025, P['metal'])
    cyl('Central auger motor', (0, -0.22, 0.24), 0.145, 0.22, P['dark'],
        vertices=32, rot=(math.pi / 2, 0, 0))
    cone('Heavy ventral auger cone', (0, -0.43, 0.24), 0.155, 0.003, 0.34, P['metal'],
         vertices=32, rot=(-math.pi / 2, 0, 0))
    for y, radius in ((-0.30, 0.145), (-0.38, 0.115), (-0.46, 0.078), (-0.53, 0.042)):
        torus('SolarAmber auger plasma coil', (0, y, 0.24), radius, 0.014, P['amber'],
              rot=(math.pi / 2, 0, 0))
    for a in (0, math.pi / 2, math.pi, 3 * math.pi / 2):
        x, z = 0.12 * math.cos(a), 0.12 * math.sin(a)
        box('Auger titanium flute', (x, -0.40, 0.24 + z), (0.025, 0.27, 0.025), P['metal'], 0.004,
            rot=(0, a, 0))
    box('Roof instrument', (0, 0.04, 0.56), (0.24, 0.20, 0.07), P['metal'], 0.02)
    box('Roof scanner', (0, -0.04, 0.61), (0.13, 0.07, 0.025), P['cyan'], 0.007)

    # Seismic outriggers stay inside the original leg and tread envelope.
    for s in (-1, 1):
        rod('Titanium seismic-dampener outrigger', (s * 0.24, 0.13, 0.27),
            (s * 0.35, 0.14, 0.085), 0.032, P['metal'], vertices=24)
        rod('Outrigger hydraulic damper piston', (s * 0.265, 0.105, 0.24),
            (s * 0.345, 0.115, 0.11), 0.017, P['dark'], vertices=16)
        box('Outrigger stabilizer foot', (s * 0.35, 0.14, 0.04),
            (0.07, 0.13, 0.05), P['dark'], 0.010)
        torus('Outrigger Titanium foot bearing', (s * 0.35, 0.14, 0.055),
              0.035, 0.008, P['metal'])
        sphere('Outrigger pivot knuckle', (s * 0.25, 0.13, 0.27), (0.042,) * 3, P['metal'])

    # Compact dorsal sonar array with two sculpted Titanium dish ears.
    box('Sonar array armored saddle', (0, 0.10, 0.605), (0.19, 0.11, 0.05),
        P['dark'], 0.012)
    cyl('IonCyan subterranean sonar core', (0, 0.10, 0.609), 0.025, 0.14,
        P['cyan'], vertices=32, rot=(0, math.pi / 2, 0), bevel=0.004)
    for s in (-1, 1):
        cyl('Sonar core Titanium collar', (s * 0.065, 0.10, 0.609), 0.034, 0.025,
            P['metal'], vertices=32, rot=(0, math.pi / 2, 0), bevel=0.004)
        torus('Sonar core signal ring', (s * 0.080, 0.10, 0.609),
              0.028, 0.005, P['cyan'], rot=(0, math.pi / 2, 0))
        cone('Titanium sonar dish ear', (s * 0.12, 0.10, 0.587), 0.050, 0.018, 0.04,
             P['metal'], vertices=32, rot=(0, s * math.pi / 2, 0), bevel=0.004)
        torus('Sonar dish machined lip', (s * 0.14, 0.10, 0.587),
              0.043, 0.007, P['metal'], rot=(0, math.pi / 2, 0))
        cyl('Dish ear IonCyan receiver', (s * 0.142, 0.10, 0.587), 0.022, 0.012,
            P['cyan'], vertices=24, rot=(0, math.pi / 2, 0), bevel=0.003)

    # Four amber guards bracket, but never alter, the original auger and coils.
    ring('Auger collar hazard bumper race', (0, -0.275, 0.24), 0.184, 0.158, 0.026,
         P['amber'], sides=8, rot=(math.pi / 2, 0, 0))
    torus('Auger collar bumper Titanium race', (0, -0.275, 0.24),
          0.184, 0.006, P['metal'], rot=(math.pi / 2, 0, 0))
    for a in (0, math.pi / 2, math.pi, 3 * math.pi / 2):
        x, z = 0.168 * math.cos(a), 0.24 + 0.168 * math.sin(a)
        box('Beveled SolarAmber auger hazard guard', (x, -0.275, z),
            (0.052, 0.042, 0.032), P['amber'], 0.006, rot=(0, a, 0))

    # Recessed side-pod panels and eight individually beveled cooling louvers.
    for s in (-1, 1):
        box('Graphite cooling-louver recessed panel', (s * 0.340, 0.07, 0.35),
            (0.014, 0.20, 0.17), P['dark'], 0.005)
        for z in (0.295, 0.335, 0.375, 0.415):
            box('Sculpted Graphite cooling louver', (s * 0.350, 0.07, z),
                (0.014, 0.16, 0.012), P['dark'], 0.003, rot=(0, s * 0.20, 0))
    common_greebles(0.27, -0.165, 0.43, 5)


def build_researcher():
    # Sleek sensor dome, paired optics, and an articulated armored tripod.
    cyl('Pelvis', (0, 0, 0.29), 0.13, 0.18, P['dark'], vertices=12)
    sphere('Tinted sensor thorax', (0, 0, 0.43), (0.19, 0.15, 0.17), P['body'])
    sphere('Sleek domed sensor head', (0, -0.015, 0.54), (0.22, 0.18, 0.16), P['light'])
    box('Domed optics recess', (0, -0.165, 0.54), (0.28, 0.035, 0.085), P['dark'], 0.025)
    for s in (-1, 1):
        cyl('Twin IonCyan optic lens', (s * 0.078, -0.190, 0.54), 0.038, 0.025,
            P['cyan'], vertices=24, rot=(math.pi / 2, 0, 0))
        leg(s, (s * 0.10, -0.015, 0.28), (s * 0.25, -0.13, 0.05), 0.032)
        rod('Upper leg armor', (s * 0.105, -0.015, 0.29),
            (s * 0.20, -0.075, 0.17), 0.043, P['metal'])
        rod('Foreleg armor', (s * 0.20, -0.075, 0.17),
            (s * 0.25, -0.13, 0.06), 0.035, P['light'])
    leg(0, (0, 0.08, 0.28), (0, 0.27, 0.05), 0.032)
    rod('Rear leg armor', (0, 0.09, 0.29), (0, 0.24, 0.06), 0.04, P['metal'])
    cyl('Compact telemetry antenna', (0, 0.07, 0.70), 0.012, 0.19, P['metal'], vertices=12)
    torus('Telemetry antenna collar', (0, 0.07, 0.65), 0.022, 0.006, P['amber'])
    sphere('Telemetry beacon', (0, 0.07, 0.80), (0.018, 0.018, 0.025), P['cyan'])

    # Sculpted brow and machined optic bezels preserve the original sightlines.
    brow = [(-0.14, -0.202, 0.578), (0.14, -0.202, 0.578),
            (0.14, -0.202, 0.596), (0, -0.214, 0.615), (-0.14, -0.202, 0.596),
            (-0.14, -0.158, 0.578), (0.14, -0.158, 0.578),
            (0.14, -0.158, 0.596), (0, -0.158, 0.615), (-0.14, -0.158, 0.596)]
    mesh_obj('Sculpted Titanium visor brow hood', brow,
             [(0, 1, 2, 3, 4), (5, 9, 8, 7, 6), (0, 5, 6, 1),
              (1, 6, 7, 2), (2, 7, 8, 3), (3, 8, 9, 4), (4, 9, 5, 0)],
             P['metal'], 0.004)
    for s in (-1, 1):
        torus('Beveled Titanium optic lens bezel', (s * 0.078, -0.204, 0.54),
              0.044, 0.007, P['metal'], rot=(math.pi / 2, 0, 0))
    cyl('Rangefinder micro-lens housing', (0, -0.207, 0.54), 0.019, 0.020,
        P['metal'], vertices=20, rot=(math.pi / 2, 0, 0), bevel=0.003)
    cyl('Central SolarAmber rangefinder micro-lens', (0, -0.219, 0.54), 0.011, 0.008,
        P['amber'], vertices=20, rot=(math.pi / 2, 0, 0), bevel=0.002)

    # Compact survey sensors sit inside the tripod's original lateral footprint.
    for s in (-1, 1):
        box('Ceramic shoulder sensor pod', (s * 0.21, 0, 0.44),
            (0.060, 0.12, 0.10), P['light'], 0.018)
        box('Titanium shoulder sensor cap', (s * 0.237, 0, 0.44),
            (0.025, 0.09, 0.07), P['metal'], 0.008)
        for side in (-1, 1):
            box('Shoulder pod SolarAmber trim chevron',
                (s * 0.21 + side * 0.013, -0.065, 0.45),
                (0.034, 0.012, 0.009), P['amber'], 0.002,
                rot=(0, side * 0.48, 0))
    box('Recessed chest core gauge socket', (0, -0.143, 0.39),
        (0.11, 0.025, 0.055), P['dark'], 0.009)
    box('Recessed IonCyan chest core gauge', (0, -0.158, 0.39),
        (0.075, 0.010, 0.025), P['cyan'], 0.004)

    box('Dorsal survey backpack chassis', (0, 0.16, 0.44),
        (0.20, 0.09, 0.18), P['dark'], 0.022)
    for s in (-1, 1):
        box('Twin Titanium survey heat-sink fin', (s * 0.065, 0.18, 0.48),
            (0.018, 0.10, 0.13), P['metal'], 0.004,
            rot=(0, s * 0.12, 0))
    cyl('IonCyan dorsal power cell cylinder', (0, 0.218, 0.44), 0.043, 0.14,
        P['cyan'], vertices=24, bevel=0.005)
    for z in (0.385, 0.495):
        torus('Titanium power cell end collar', (0, 0.218, z), 0.044, 0.006, P['metal'])

    # Articulation balls and armored pads occupy the original foot centers.
    for point in ((0.20, -0.075, 0.17), (-0.20, -0.075, 0.17), (0, 0.165, 0.175)):
        sphere('Graphite knee articulation sphere', point, (0.038,) * 3, P['dark'])
    for foot in ((0.25, -0.13, 0.03), (-0.25, -0.13, 0.03), (0, 0.27, 0.03)):
        box('Beveled Titanium armored footpad', foot, (0.105, 0.105, 0.03),
            P['metal'], 0.007)
    rod('Secondary swept Titanium comms whip', (0.045, 0.075, 0.60),
        (0.075, 0.09, 0.77), 0.007, P['metal'], vertices=12)
    sphere('Secondary comms whip SolarAmber tip', (0.075, 0.09, 0.775),
           (0.010, 0.010, 0.012), P['amber'])


def hero_taper(name, z0, z1, bottom, top, depth, mat, y=0.0, bevel=0.012):
    verts = [(-bottom / 2, y - depth / 2, z0), (bottom / 2, y - depth / 2, z0),
             (bottom / 2, y + depth / 2, z0), (-bottom / 2, y + depth / 2, z0),
             (-top / 2, y - depth / 2, z1), (top / 2, y - depth / 2, z1),
             (top / 2, y + depth / 2, z1), (-top / 2, y + depth / 2, z1)]
    return mesh_obj(name, verts, [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
                  (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], mat, bevel)


def build_hero_bot_chassis(accent='hero_cobalt', eye=(0.02, 0.90, 1.0), wide=False):
    """Shared M132 chassis: Blender -Y is forward, boot soles are exactly Z=0."""
    led = material('RoleLED', eye, 0.15, 0.16, eye, 5.0)
    # Independent left/right legs: every vertex below 0.28 is outside |X|=0.06.
    for s in (-1, 1):
        x = s * (0.155 if wide else 0.15)
        boot_x = s * (0.18 if wide else 0.15)
        sphere('Hero hip bearing', (x, 0.015, 0.27), (0.040, 0.040, 0.040), P['gunmetal'])
        rod('Sculpted thigh armor', (x, 0.01, 0.255), (x, -0.005, 0.17),
            0.041, P[accent] if wide else P['ceramic'], vertices=20)
        sphere('Hero knee joint', (x, -0.008, 0.16), (0.039, 0.039, 0.039), P['gunmetal'])
        cyl('Hero knee cap', (x + s * 0.030, -0.012, 0.16), 0.029, 0.018,
            P[accent], vertices=20, rot=(0, math.pi / 2, 0), bevel=0.003)
        rod('Hero shin piston', (x - s * 0.026, 0.036, 0.145),
            (x - s * 0.026, 0.025, 0.065), 0.012, P['tungsten'], vertices=12)
        rod('Hero shin actuator sleeve', (x - s * 0.026, 0.036, 0.14),
            (x - s * 0.026, 0.031, 0.10), 0.018, P['gunmetal'], vertices=12)
        box('Chamfered rover boot', (boot_x, -0.035, 0.052),
            (0.155 if wide else 0.14, 0.205, 0.085), P['ceramic'], 0.018)
        box('Rubber boot sole', (boot_x, -0.035, 0.015), (0.16, 0.215, 0.030),
            P['rubber'], 0.006)
        for i in range(5):
            box('Dark rubber tread', (boot_x, -0.120 + i * 0.043, 0.008),
                (0.165 if wide else 0.15, 0.024, 0.016), P['rubber'], 0.002)
        box('Boot toe armor', (boot_x, -0.137, 0.060), (0.125, 0.035, 0.052),
            P[accent], 0.008)

    # Compact waist and tapered ceramic breastplate remain between the limb masks.
    cyl('Gunmetal waist joint', (0, 0, 0.30), 0.125, 0.04, P['gunmetal'], vertices=24)
    hero_taper('Tapered ceramic chest armor', 0.31, 0.61, 0.29, 0.40, 0.22, P['ceramic'])
    box('Recessed power-core socket', (0, -0.123, 0.455), (0.13, 0.025, 0.13),
        P['gunmetal'], 0.018)
    cyl('Recessed glowing chest power core', (0, -0.141, 0.455), 0.043, 0.016,
        led, vertices=32, rot=(math.pi / 2, 0, 0), bevel=0.004)
    torus('Power-core metal bezel', (0, -0.148, 0.455), 0.052, 0.008,
          P['tungsten'], rot=(math.pi / 2, 0, 0))
    for s in (-1, 1):
        box('Cobalt chest stripe', (s * 0.125, -0.119, 0.535), (0.035, 0.014, 0.11),
            P[accent], 0.004, rot=(0, s * -0.16, 0))
        for i in range(4):
            box('Side radiator rib', (s * 0.184, 0.01, 0.36 + i * 0.048),
                (0.022, 0.13, 0.015), P['gunmetal'], 0.003)

    # Rear utility module: dark silhouette, role-color rails, and a rear-mounted
    # vertical cell that clears the specialized cargo/grapple/power attachments.
    box('Rear utility backpack', (0, 0.155, 0.46), (0.27, 0.13, 0.25),
        P['gunmetal'], 0.025)
    box('Backpack gunmetal cover', (0, 0.225, 0.49), (0.20, 0.025, 0.15),
        P['gunmetal'], 0.012)
    box('Rear power-cell socket', (0, 0.385, 0.49), (0.074, 0.018, 0.17),
        P['gunmetal'], 0.010)
    box('Power-cell gunmetal stand-off', (0, 0.315, 0.49), (0.060, 0.15, 0.12),
        P['gunmetal'], 0.008)
    box('Glowing vertical power-cell core bar', (0, 0.397, 0.49), (0.042, 0.012, 0.14),
        led, 0.005)
    for s in (-1, 1):
        box('Backpack role-accent side trim', (s * 0.117, 0.345, 0.49),
            (0.014, 0.035, 0.19), P[accent], 0.004)
        cyl('Micro-thruster nozzle', (s * 0.083, 0.305, 0.345), 0.043, 0.13,
            P['tungsten'], vertices=20, rot=(math.pi / 2, 0, 0), bevel=0.004)
        torus('Glowing micro-thruster exhaust ring', (s * 0.083, 0.388, 0.345),
              0.034, 0.009, led, rot=(math.pi / 2, 0, 0))
        cyl('Thruster role LED heart', (s * 0.083, 0.389, 0.345), 0.015, 0.008,
            led, vertices=20, rot=(math.pi / 2, 0, 0), bevel=0.002)

    # Arms begin at |X|=0.22 and stay clear of the torso and leg animation regions.
    for s in (-1, 1):
        x = s * 0.28
        sphere('Rounded accent shoulder pauldron', (x, 0, 0.535), (0.067, 0.075, 0.050), P[accent])
        sphere('Shoulder joint', (x, 0, 0.515), (0.043, 0.043, 0.043), P['gunmetal'])
        rod('Gunmetal bicep cylinder', (x, 0, 0.51), (x, -0.005, 0.41),
            0.034, P['gunmetal'], vertices=20)
        sphere('Elbow articulation', (x, -0.008, 0.40), (0.039, 0.039, 0.039), P['tungsten'])
        rod('Armored forearm', (x, -0.012, 0.385), (x, -0.025, 0.285),
            0.041, P['ceramic'], vertices=20)
        cyl('Forearm accent cuff', (x, -0.023, 0.30), 0.044, 0.035,
            P[accent], vertices=20, bevel=0.004)
        box('Explorer hand palm', (x, -0.032, 0.255), (0.075, 0.065, 0.05),
            P['gunmetal'], 0.012)
        for prong in (-1, 1):
            rod('Dual-prong explorer finger', (x + prong * 0.024, -0.04, 0.245),
                (x + prong * 0.028, -0.065, 0.215), 0.012, P['tungsten'], vertices=10)

    # Oversized 32-segment helmet with a fixed obsidian visor and expressive LEDs.
    sphere('High-segment ceramic helmet dome', (0, 0, 0.80), (0.218, 0.177, 0.16), P['ceramic'],
           segments=32, ring_count=16)
    # A thick curved ribbon follows the dome from crown to rear, remaining a
    # strong role-color identifier in both top-down and rear three-quarter views.
    crest_steps = 24
    crest_verts = []
    for lift in (0.002, 0.008):
        for i in range(crest_steps + 1):
            y = -0.035 + (0.174 + 0.035) * i / crest_steps
            for x in (-0.0575, 0.0575):
                z = 0.80 + (0.16 + lift) * math.sqrt(max(
                    0.0, 1.0 - (x / 0.218) ** 2 - (y / 0.177) ** 2))
                crest_verts.append((x, y, z))
    crest_faces = []
    layer_size = (crest_steps + 1) * 2
    for i in range(crest_steps):
        a = i * 2
        b = a + 2
        crest_faces.extend([(a, b, b + 1, a + 1),
                            (layer_size + a + 1, layer_size + b + 1,
                             layer_size + b, layer_size + a),
                            (a, layer_size + a, layer_size + b, b),
                            (a + 1, b + 1, layer_size + b + 1, layer_size + a + 1)])
    crest_faces.extend([(0, 1, layer_size + 1, layer_size),
                        (crest_steps * 2, layer_size + crest_steps * 2,
                         layer_size + crest_steps * 2 + 1, crest_steps * 2 + 1)])
    mesh_obj('Bold role-color helmet crown racing stripe', crest_verts, crest_faces,
             P[accent], 0.002)
    sphere('Recessed glossy obsidian visor', (0, -0.164, 0.805), (0.177, 0.030, 0.088), P['obsidian'])
    box('Helmet visor brow', (0, -0.177, 0.884), (0.27, 0.035, 0.026), P[accent], 0.008)
    for s in (-1, 1):
        sphere('Bright expressive LED eye', (s * 0.067, -0.192, 0.81),
               (0.037, 0.012, 0.020), led)
        cyl('Side comm ear-pod', (s * 0.211, 0, 0.80), 0.052, 0.032,
            P['gunmetal'], vertices=24, rot=(0, math.pi / 2, 0), bevel=0.005)
        cyl('Ear-pod accent inset', (s * 0.230, 0, 0.80), 0.028, 0.010,
            P[accent], vertices=20, rot=(0, math.pi / 2, 0), bevel=0.002)
    rod('Sleek rear-swept antenna', (0.11, 0.10, 0.90), (0.15, 0.18, 1.02),
        0.008, P['tungsten'], vertices=10)
    sphere('Glowing antenna tip', (0.15, 0.18, 1.02), (0.014, 0.014, 0.018), led)


def build_hero_researcher():
    build_hero_bot_chassis('hero_cobalt', (0.02, 0.90, 1.0))
    cyl('Sensor-dish pedestal', (0, 0.245, 0.57), 0.025, 0.13, P['tungsten'])
    cone('Ceramic sensor dish', (0, 0.26, 0.63), 0.10, 0.025, 0.045,
         P['ceramic'], vertices=32, rot=(math.pi / 2, 0, 0), bevel=0.003)
    torus('Sensor-dish cobalt lip', (0, 0.285, 0.63), 0.087, 0.007,
          P['hero_cobalt'], rot=(math.pi / 2, 0, 0))
    sphere('Dish cyan receiver', (0, 0.305, 0.63), (0.022, 0.012, 0.022), P['cyan'])
    rod('Secondary survey antenna', (-0.11, 0.08, 0.89), (-0.14, 0.16, 1.01),
        0.006, P['tungsten'], vertices=10)
    sphere('Secondary antenna tip', (-0.14, 0.16, 1.01), (0.012,) * 3, P['cyan'])


def build_hero_blocker():
    build_hero_bot_chassis('orange', (1.0, 0.40, 0.035), wide=True)
    box('Heavy forward riot shield', (0, -0.265, 0.43), (0.38, 0.055, 0.43),
        P['orange'], 0.025)
    box('Shield dark inset', (0, -0.298, 0.43), (0.30, 0.018, 0.32), P['gunmetal'], 0.012)
    for i in range(5):
        box('Amber hazard stripe', (-0.12 + i * 0.06, -0.311, 0.43), (0.032, 0.012, 0.30),
            P['yellow'], 0.003, rot=(0, -0.32, 0))
    box('Shield glowing emergency slit', (0, -0.318, 0.43), (0.22, 0.012, 0.035), P['amber'], 0.004)
    for s in (-1, 1):
        rod('Shield forward grip', (s * 0.15, -0.18, 0.34), (s * 0.15, -0.27, 0.34),
            0.018, P['tungsten'])
        cyl('Shoulder beacon base', (s * 0.28, 0, 0.62), 0.035, 0.035, P['gunmetal'])
        sphere('Dual flashing amber beacon', (s * 0.28, 0, 0.655), (0.035, 0.035, 0.045), P['amber'])


def build_hero_hauler():
    build_hero_bot_chassis('yellow', (1.0, 0.72, 0.08))
    box('Safety-yellow industrial brow', (0, -0.184, 0.885), (0.30, 0.045, 0.045), P['yellow'], 0.008)
    # Right-arm plasma welder with an articulated torch and cyan emitter.
    rod('Welder hydraulic link', (0.28, -0.03, 0.36), (0.28, -0.17, 0.28),
        0.018, P['tungsten'])
    cyl('Plasma-welder body', (0.28, -0.16, 0.255), 0.047, 0.15,
        P['gunmetal'], vertices=20, rot=(math.pi / 2, 0, 0), bevel=0.006)
    cone('Plasma-welder nozzle', (0.28, -0.275, 0.255), 0.037, 0.015, 0.09,
         P['tungsten'], vertices=20, rot=(-math.pi / 2, 0, 0), bevel=0.003)
    sphere('Plasma welding arc', (0.28, -0.327, 0.255), (0.018, 0.026, 0.018), P['cyan'])
    for i in range(3):
        box('Stacked bridge-plank cassette', (0, 0.27, 0.39 + i * 0.085),
            (0.34, 0.10, 0.065), P['gunmetal'], 0.009)
        box('Holographic plank guide', (0, 0.326, 0.39 + i * 0.085),
            (0.27, 0.010, 0.018), P['cyan'], 0.003)


def build_hero_miner():
    build_hero_bot_chassis('orange', (1.0, 0.25, 0.04), wide=True)
    # Crimson bull-bar protects the helmet without hiding the LED eyes.
    for s in (-1, 1):
        rod('Bull-bar side guard', (s * 0.16, -0.17, 0.70), (s * 0.18, -0.19, 0.90),
            0.018, P['crimson'])
        box('Hydraulic shoulder plate', (s * 0.29, 0.015, 0.55), (0.15, 0.17, 0.05),
            P['crimson'], 0.014, rot=(0, s * -0.15, 0))
    rod('Bull-bar lower rail', (-0.17, -0.19, 0.71), (0.17, -0.19, 0.71), 0.017, P['crimson'])
    # Heavy twin tungsten augers replace the right exploration hand.
    cyl('Dual-auger motor', (0.28, -0.16, 0.29), 0.075, 0.16,
        P['gunmetal'], vertices=24, rot=(math.pi / 2, 0, 0))
    for s in (-1, 1):
        x = 0.28 + s * 0.043
        cone('Tungsten dual drill blade', (x, -0.32, 0.29), 0.035, 0.003, 0.25,
             P['tungsten'], vertices=20, rot=(-math.pi / 2, 0, 0), bevel=0.002)
        for y in (-0.24, -0.31, -0.38):
            torus('Auger crimson heat coil', (x, y, 0.29), 0.027, 0.005,
                  P['orange'], rot=(math.pi / 2, 0, 0))


def build_hero_deep_miner():
    build_hero_bot_chassis('orange', (1.0, 0.58, 0.04))
    box('Bright amber headlamp brow', (0, -0.19, 0.885), (0.22, 0.035, 0.032), P['amber'], 0.006)
    # Angled rotary cutter/pick on the right arm.
    rod('Plasma-cutter handle', (0.28, -0.04, 0.29), (0.28, -0.22, 0.34), 0.026, P['gunmetal'])
    cyl('Rotary cutter hub', (0.28, -0.24, 0.35), 0.065, 0.07,
        P['tungsten'], vertices=24, rot=(math.pi / 2, 0, 0))
    cone('Rotary plasma pick', (0.28, -0.38, 0.35), 0.055, 0.003, 0.25,
         P['tungsten'], vertices=20, rot=(-math.pi / 2, 0, 0), bevel=0.002)
    torus('Cutter amber plasma ring', (0.28, -0.29, 0.35), 0.052, 0.009, P['amber'],
          rot=(math.pi / 2, 0, 0))
    box('Ore-core collector pack', (0, 0.27, 0.48), (0.25, 0.12, 0.20), P['gunmetal'], 0.018)
    for i, (x, z) in enumerate(((-0.07, 0.45), (0.0, 0.51), (0.07, 0.44))):
        sphere('Glowing collected ore core', (x, 0.345, z), (0.045, 0.030, 0.045),
               P['amber'] if i != 1 else P['coral'])


def build_hero_climber():
    build_hero_bot_chassis('emerald', (0.05, 1.0, 0.62))
    box('Articulated grapple backpack', (0, 0.26, 0.48), (0.28, 0.15, 0.22), P['emerald'], 0.025)
    for s in (-1, 1):
        cyl('Grapple spool', (s * 0.09, 0.35, 0.50), 0.055, 0.07,
            P['gunmetal'], vertices=24, rot=(0, math.pi / 2, 0))
        torus('Grapple teal status ring', (s * 0.13, 0.35, 0.50), 0.040, 0.007,
              P['cyan'], rot=(0, math.pi / 2, 0))
        rod('Grapple feed cable', (s * 0.09, 0.34, 0.52), (s * 0.22, 0.10, 0.54),
            0.009, P['rubber'])
        # Forearm ice picks and forward-facing serrations.
        rod('Ice-pick climbing claw', (s * 0.28, -0.06, 0.28), (s * 0.28, -0.25, 0.23),
            0.018, P['tungsten'])
        cone('Ice-pick pointed tip', (s * 0.28, -0.29, 0.22), 0.025, 0.002, 0.10,
             P['tungsten'], vertices=16, rot=(-math.pi / 2, 0, 0), bevel=0.001)
        x = s * 0.15
        for toe in (-1, 0, 1):
            cone('Crampon boot spike', (x + toe * 0.035, -0.145, 0.025),
                 0.011, 0.001, 0.05, P['tungsten'], vertices=10,
                 rot=(math.pi / 2, 0, 0), bevel=0.001)
    box('Helmet headlamp', (0, -0.19, 0.89), (0.11, 0.03, 0.035), P['amber'], 0.006)


def build_hero_floater():
    build_hero_bot_chassis('sky', (0.03, 0.85, 1.0))
    for s in (-1, 1):
        mesh_obj('Sleek aerodynamic flight fin', [
            (s * 0.13, 0.12, 0.77), (s * 0.39, 0.28, 0.73),
            (s * 0.43, 0.34, 0.60), (s * 0.16, 0.22, 0.66),
            (s * 0.13, 0.12, 0.79), (s * 0.39, 0.28, 0.75),
            (s * 0.43, 0.34, 0.62), (s * 0.16, 0.22, 0.68)],
            [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
             (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], P['sky'], 0.004)
        # Two overhead ducted rotors; all moving blades are above glTF Y=0.80.
        rod('Quad-rotor support mast', (s * 0.13, 0.06, 0.58), (s * 0.27, 0.03, 0.88),
            0.018, P['tungsten'])
        torus('Overhead rotor shroud', (s * 0.27, 0.03, 0.92), 0.15, 0.014, P['ceramic'])
        torus('Sky-cyan rotor intake', (s * 0.27, 0.03, 0.925), 0.125, 0.006, P['cyan'])
        cyl('Quad-rotor hub', (s * 0.27, 0.03, 0.92), 0.032, 0.05, P['gunmetal'])
        for a in (0, math.pi / 2):
            box('Twin overhead rotor blade', (s * 0.27, 0.03, 0.92), (0.23, 0.025, 0.012),
                P['tungsten'], 0.004, rot=(0, 0, a))
            box('Rotor accent tip', (s * 0.27 + 0.105 * math.cos(a),
                 0.03 + 0.105 * math.sin(a), 0.92), (0.025, 0.028, 0.014), P['sky'],
                 0.003, rot=(0, 0, a))


def build_hero_bomber():
    build_hero_bot_chassis('crimson', (1.0, 0.22, 0.025))
    # Caged pulsing canister is visible on the chest and backed by a second core.
    cyl('Plasma canister', (0, -0.175, 0.48), 0.075, 0.20, P['coral'], vertices=32,
        rot=(math.pi / 2, 0, 0), bevel=0.008)
    for y in (-0.25, -0.10):
        torus('Plasma canister containment ring', (0, y, 0.48), 0.080, 0.012,
              P['tungsten'], rot=(math.pi / 2, 0, 0))
    for s in (-1, 1):
        rod('Canister protective cage', (s * 0.085, -0.27, 0.38), (s * 0.085, -0.27, 0.58),
            0.010, P['gunmetal'])
    box('Rear plasma reserve', (0, 0.27, 0.48), (0.18, 0.12, 0.20), P['crimson'], 0.025)
    sphere('Rear pulsing core', (0, 0.345, 0.48), (0.065, 0.025, 0.065), P['coral'])
    # High-visibility helmet hazard flashes and a tall glowing strobe.
    for i in range(5):
        box('Helmet hazard stripe', (-0.12 + i * 0.06, -0.183, 0.89),
            (0.028, 0.022, 0.035), P['yellow'], 0.003, rot=(0, -0.30, 0))
    cyl('Warning strobe mast', (0, 0.08, 0.91), 0.022, 0.10, P['gunmetal'])
    sphere('Tall glowing warning strobe', (0, 0.08, 0.995), (0.035, 0.035, 0.055), P['amber'])


def build_pod():
    # Orbital Drop Pod: articulated heat shields, twin dampers, and a forward hatch.
    ring('Beveled octagonal Graphite base ring', (0, 0, 0.10), 0.50, 0.29, 0.14,
         P['dark'], sides=8)
    ring('Titanium base-ring upper bevel', (0, 0, 0.175), 0.47, 0.34, 0.025,
         P['metal'], sides=8)
    for i in range(4):
        a = i * TAU / 4 + math.pi / 4
        radial = (math.cos(a), math.sin(a))
        tangent = (-radial[1], radial[0])
        hip = (0.27 * radial[0], 0.27 * radial[1], 0.30)
        foot = (0.45 * radial[0], 0.45 * radial[1], 0.055)
        rod('Angled Titanium landing shock strut', hip, foot, 0.035, P['metal'])
        sphere('Shock-strut articulation bearing', hip, (0.052,) * 3, P['dark'])
        damper_hip = (hip[0] + tangent[0] * 0.065, hip[1] + tangent[1] * 0.065, 0.285)
        damper_foot = (foot[0] + tangent[0] * 0.045, foot[1] + tangent[1] * 0.045, 0.06)
        rod('Secondary hydraulic damper piston', damper_hip, damper_foot,
            0.016, P['metal'], vertices=12)
        sleeve_end = tuple((Vector(damper_hip) * 0.58 + Vector(damper_foot) * 0.42))
        rod('Secondary graphite damper sleeve', damper_hip, sleeve_end,
            0.024, P['dark'], vertices=12)
        sphere('Damper upper ball joint', damper_hip, (0.026,) * 3, P['metal'])
        box('Titanium landing shock foot pad', foot, (0.16, 0.13, 0.05),
            P['metal'], 0.009, rot=(0, 0, a))
        for offset in (-0.045, 0.0, 0.045):
            tread = (foot[0] + radial[0] * offset, foot[1] + radial[1] * offset, 0.025)
            box('Graphite foot-pad tread rib', tread, (0.018, 0.14, 0.012),
                P['dark'], 0.002, rot=(0, 0, a))
        box('SolarAmber foot-pad marker',
            (0.47 * radial[0], 0.47 * radial[1], 0.083),
            (0.075, 0.022, 0.008), P['amber'], 0.002, rot=(0, 0, a))

        # Each trapezoidal petal splays outward and carries a ceramic ablative tip.
        def petal_point(radius, tangent_offset, z):
            return (radius * radial[0] + tangent_offset * tangent[0],
                    radius * radial[1] + tangent_offset * tangent[1], z)
        verts = [petal_point(0.23, -0.085, 0.37), petal_point(0.23, 0.085, 0.37),
                 petal_point(0.48, -0.15, 0.17), petal_point(0.48, 0.15, 0.17),
                 petal_point(0.23, -0.085, 0.40), petal_point(0.23, 0.085, 0.40),
                 petal_point(0.48, -0.15, 0.21), petal_point(0.48, 0.15, 0.21)]
        petal = mesh_obj('Splayed BotBody orbital heat-shield petal', verts,
            [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4),
             (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)], P['body'], 0.008)
        petal.data.materials.append(P['light'])
        petal.data.polygons[3].material_index = 1
        rod('Ceramic petal outer edge', petal_point(0.48, -0.14, 0.22),
            petal_point(0.48, 0.14, 0.22), 0.014, P['light'], vertices=12)
        for side in (-1, 1):
            rod('Sculpted Titanium heat-shield structural rib',
                petal_point(0.25, side * 0.052, 0.407),
                petal_point(0.465, side * 0.12, 0.219), 0.009, P['metal'], vertices=10)

    cone('Central pressurized capsule', (0, 0, 0.59), 0.245, 0.17, 0.66,
         P['body'], vertices=16, bevel=0.016)
    sphere('Pressurized capsule crown', (0, 0, 0.92), (0.17, 0.17, 0.12), P['metal'])
    for z, radius in ((0.34, 0.24), (0.68, 0.20), (0.84, 0.17)):
        torus('Capsule pressure reinforcement', (0, 0, z), radius, 0.012, P['dark'])

    # Four cardinal RCS pods each carry opposed micro-nozzles at the shoulder.
    for i in range(4):
        a = i * TAU / 4
        radial = Vector((math.cos(a), math.sin(a), 0))
        tangent = Vector((-math.sin(a), math.cos(a), 0))
        center = radial * 0.205 + Vector((0, 0, 0.78))
        box('Graphite RCS attitude-thruster pod', center, (0.09, 0.07, 0.07),
            P['dark'], 0.012, rot=(0, 0, a))
        for side in (-1, 1):
            start = center + tangent * side * 0.025
            end = center + tangent * side * 0.052
            rod('Micro Titanium RCS nozzle', start, end, 0.010, P['metal'], vertices=10)

    # A recessed telemetry band sits proud of the crown without hiding its shell.
    torus('Graphite crown telemetry-ring recess', (0, 0, 0.90), 0.177, 0.014, P['dark'])
    torus('Recessed IonCyan orbital telemetry ring', (0, 0, 0.90), 0.181, 0.006, P['cyan'])

    # Blender -Y exports to glTF +Z, facing the bots' march direction.
    box('Recessed deployment hatch bay', (0, -0.225, 0.46), (0.31, 0.065, 0.25),
        P['dark'], 0.018)
    box('Glowing IonCyan deployment hatch', (0, -0.265, 0.46), (0.21, 0.018, 0.14),
        P['cyan'], 0.008)
    for z in (0.325, 0.595):
        box('SolarAmber hatch warning strip', (0, -0.267, z), (0.31, 0.018, 0.025),
            P['amber'], 0.004)
    for x in (-0.145, 0.145):
        box('SolarAmber hatch side warning', (x, -0.267, 0.46), (0.025, 0.018, 0.27),
            P['amber'], 0.004)
    for x in (-0.07, 0.07):
        box('Hatch central cyan rib', (x, -0.278, 0.46), (0.012, 0.008, 0.12),
            P['cyan'], 0.002)
    for x in (-0.17, 0.17):
        for z in (0.39, 0.53):
            cyl('Titanium deployment-hatch hinge knuckle', (x, -0.267, z),
                0.018, 0.055, P['metal'], vertices=16)
    box('Overhead boarding floodlight housing', (0, -0.267, 0.655),
        (0.28, 0.055, 0.045), P['dark'], 0.009)
    box('IonCyan overhead boarding floodlight bar', (0, -0.296, 0.645),
        (0.23, 0.012, 0.018), P['cyan'], 0.003)

    for x in (-0.105, 0.105):
        rod('Slender Titanium telemetry antenna', (x, 0.075, 0.96), (x, 0.075, 1.25),
            0.011, P['metal'], vertices=12)
        sphere('Telemetry antenna joint', (x, 0.075, 1.00), (0.022,) * 3, P['dark'])
        sphere('SolarAmber twin antenna tip beacon', (x, 0.075, 1.26),
               (0.018, 0.018, 0.020), P['amber'])
    cyl('Apex beacon cap base', (0, 0, 1.015), 0.055, 0.09, P['dark'], vertices=16)
    cone('Glowing SolarAmber apex beacon cap', (0, 0, 1.10), 0.052, 0.018, 0.12,
         P['amber'], vertices=16, bevel=0.004)


def build_ship():
    # Hero delta fuselage with armored wings, canted fins, and gimbaled ion bells.
    sphere('Tinted streamlined fuselage', (0, 0.01, 0.30), (0.115, 0.40, 0.105), P['body'])
    cone('Tapered nose', (0, -0.40, 0.30), 0.105, 0.012, 0.18, P['metal'],
         vertices=24, rot=(-math.pi / 2, 0, 0))
    sphere('Wraparound IonCyan bridge canopy', (0, -0.235, 0.365), (0.108, 0.145, 0.047), P['cyan'])
    box('Canopy graphite lower seal', (0, -0.235, 0.337), (0.15, 0.22, 0.018), P['dark'], 0.008)
    for y in (-0.285, -0.185):
        canopy_points = [(-0.097, y, 0.374), (-0.052, y, 0.405),
                         (0, y, 0.416), (0.052, y, 0.405), (0.097, y, 0.374)]
        for start, end in zip(canopy_points, canopy_points[1:]):
            rod('Curved Titanium canopy frame mullion', start, end,
                0.005, P['metal'], vertices=10)
    cyl('Ventral docking-radar chin sensor housing', (0, -0.454, 0.249),
        0.030, 0.035, P['metal'], vertices=20, rot=(math.pi / 2, 0, 0))
    sphere('Forward ventral SolarAmber docking-radar chin sensor',
           (0, -0.475, 0.249), (0.022, 0.010, 0.016), P['amber'])
    for y, height in ((-0.055, 0.085), (0.075, 0.105), (0.205, 0.075)):
        verts = [(-0.012, y - 0.055, 0.385), (-0.012, y + 0.055, 0.385),
                 (-0.012, y + 0.025, 0.385 + height),
                 (0.012, y - 0.055, 0.385), (0.012, y + 0.055, 0.385),
                 (0.012, y + 0.025, 0.385 + height)]
        mesh_obj('Sculpted dorsal spine fin', verts,
                 [(0, 1, 2), (5, 4, 3), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)],
                 P['metal'], 0.005)
    for y in (0.015, 0.080, 0.145, 0.210):
        box('Segmented dorsal radiator recess', (0, y, 0.409),
            (0.115, 0.044, 0.012), P['dark'], 0.003)
        for s in (-1, 1):
            box('Segmented Titanium dorsal heat-radiator louver',
                (s * 0.031, y, 0.418), (0.046, 0.032, 0.012),
                P['metal'], 0.003, rot=(0.18, 0, 0))
    for s in (-1, 1):
        outline = [(s * 0.07, 0.12, 0.25), (s * 0.35, 0.30, 0.14),
                   (s * 0.35, -0.19, 0.22), (s * 0.07, -0.30, 0.25)]
        wing = [(x, y, z - 0.011) for x, y, z in outline]
        wing += [(x, y, z + 0.011) for x, y, z in outline]
        mesh_obj('Thick beveled swept delta-wing prism', wing,
            [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
             (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], P['metal'], 0.010)
        rod('Titanium leading-edge intake cowl',
            (s * 0.075, -0.292, 0.255), (s * 0.347, 0.292, 0.153),
            0.016, P['metal'], vertices=16)
        rod('Recessed IonCyan wing-root energy channel',
            (s * 0.083, -0.20, 0.266), (s * 0.083, 0.10, 0.265),
            0.008, P['cyan'], vertices=10)
        rod('Graphite trailing-edge flap',
            (s * 0.085, 0.122, 0.254), (s * 0.335, 0.298, 0.147),
            0.013, P['dark'], vertices=12)
        box('Wingtip navigation', (s * 0.337, 0.28, 0.15), (0.027, 0.085, 0.022),
            P['cyan'] if s < 0 else P['amber'], 0.006)
        cyl('Twin side fuel pod', (s * 0.175, 0.055, 0.235), 0.052, 0.29, P['body'],
            vertices=24, rot=(math.pi / 2, 0, 0))
        for y in (-0.055, 0.165):
            torus('Titanium fuel pod clamp', (s * 0.175, y, 0.235), 0.053, 0.010, P['metal'],
                  rot=(math.pi / 2, 0, 0))
        rod('Fuel pod titanium mount', (s * 0.09, 0.04, 0.27), (s * 0.175, 0.04, 0.235),
            0.018, P['metal'])

        # Canted Ceramic tail fins expose a Titanium leading edge and amber tip.
        fin = [(s * 0.08, 0.20, 0.385), (s * 0.08, 0.30, 0.385),
               (s * 0.22, 0.33, 0.50), (s * 0.21, 0.21, 0.50)]
        verts = [(x, y - 0.009, z) for x, y, z in fin]
        verts += [(x, y + 0.009, z) for x, y, z in fin]
        mesh_obj('Canted Ceramic vertical tail stabilizer', verts,
            [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
             (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], P['light'], 0.005)
        rod('Titanium tail-fin leading edge',
            (s * 0.083, 0.195, 0.39), (s * 0.214, 0.21, 0.498),
            0.007, P['metal'], vertices=10)
        sphere('SolarAmber tail tip beacon', (s * 0.215, 0.27, 0.505),
               (0.012, 0.018, 0.009), P['amber'])

        cyl('Engine nacelle', (s * 0.115, 0.29, 0.27), 0.061, 0.22, P['dark'],
            rot=(math.pi / 2, 0, 0))
        cone('Ion engine bell', (s * 0.115, 0.405, 0.27), 0.078, 0.047, 0.14, P['metal'],
             rot=(math.pi / 2, 0, 0))
        torus('Titanium aft thruster gimbal ring', (s * 0.115, 0.355, 0.27),
              0.073, 0.009, P['metal'], rot=(math.pi / 2, 0, 0))
        torus('Titanium nozzle gimbal ring', (s * 0.115, 0.458, 0.27),
              0.077, 0.007, P['metal'], rot=(math.pi / 2, 0, 0))
        for a in (0, math.pi / 2, math.pi, 3 * math.pi / 2):
            rod('Thruster gimbal actuator linkage',
                (s * 0.115 + 0.068 * math.cos(a), 0.355, 0.27 + 0.068 * math.sin(a)),
                (s * 0.115 + 0.074 * math.cos(a), 0.451, 0.27 + 0.074 * math.sin(a)),
                0.006, P['metal'], vertices=8)
        torus('IonCyan engine lip', (s * 0.115, 0.478, 0.27), 0.061, 0.012, P['cyan'],
              rot=(math.pi / 2, 0, 0))
        cyl('Recessed IonCyan thruster core', (s * 0.115, 0.466, 0.27), 0.044, 0.009, P['cyan'],
            rot=(math.pi / 2, 0, 0))
        cone('Glowing plasma exhaust cone', (s * 0.115, 0.565, 0.27), 0.038, 0.004, 0.17, P['cyan'],
             vertices=24, rot=(-math.pi / 2, 0, 0))
    box('Dorsal stripe', (0, 0.07, 0.405), (0.022, 0.25, 0.012), P['light'], 0.003)
    for hip, knee, foot in (((0, -0.24, 0.25), (0, -0.30, 0.12), (0, -0.34, 0.035)),
                            ((-0.10, 0.18, 0.24), (-0.19, 0.27, 0.12), (-0.24, 0.24, 0.035)),
                            ((0.10, 0.18, 0.24), (0.19, 0.27, 0.12), (0.24, 0.24, 0.035))):
        rod('Articulated landing upper strut', hip, knee, 0.025, P['metal'])
        sphere('Landing gear hinge', knee, (0.035,) * 3, P['dark'])
        rod('Articulated landing lower strut', knee, foot, 0.022, P['metal'])
        box('Titanium landing gear pad', foot, (0.09, 0.11, 0.035), P['metal'], 0.008)


def build_ramp():
    # Single-tile rising ramp with machined treads, lit curbs, and corner jacks.
    verts = [(-0.46, -0.45, 0.02), (0.46, -0.45, 0.02), (-0.46, 0.45, 0.02),
             (0.46, 0.45, 0.02), (-0.46, -0.45, 0.18), (0.46, -0.45, 0.18),
             (-0.46, 0.45, 0.40), (0.46, 0.45, 0.40)]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6),
             (0, 2, 6, 4), (1, 5, 7, 3)]
    mesh_obj('Ramp graphite wedge', verts, faces, P['dark'], 0.018)
    incline = math.atan2(0.22, 0.9)
    for s in (-1, 1):
        box('Graphite armored side guard', (s * 0.42, 0.02, 0.29), (0.075, 0.88, 0.13), P['dark'], 0.012,
            rot=(incline, 0, 0))
        box('Titanium safety curb rail', (s * 0.415, 0, 0.338), (0.05, 0.84, 0.03), P['metal'], 0.006,
            rot=(incline, 0, 0))
        box('Recessed curb rail housing', (s * 0.355, 0, 0.325), (0.052, 0.86, 0.035), P['dark'], 0.006,
            rot=(incline, 0, 0))
        for i in range(9):
            y = -0.38 + i * 0.095
            surface = 0.18 + (y + 0.45) / 0.9 * 0.22
            box('IonCyan recessed step-guide strip', (s * 0.355, y, surface + 0.057),
                (0.026, 0.058, 0.014), P['cyan'], 0.003, rot=(incline, 0, 0))
        for y in (-0.39, 0.39):
            surface = 0.18 + (y + 0.45) / 0.9 * 0.22
            box('Hydraulic leveling jack foot pad', (s * 0.40, y, 0.035),
                (0.12, 0.11, 0.03), P['dark'], 0.009)
            cyl('Graphite hydraulic leveling jack', (s * 0.40, y, surface * 0.5 + 0.025),
                0.031, surface - 0.005, P['dark'], vertices=16, bevel=0.005)
            box('Titanium anchor bracket bolt cap', (s * 0.40, y, surface + 0.079),
                (0.055, 0.045, 0.014), P['metal'], 0.003, rot=(incline, 0, 0))
            cone('SolarAmber corner edge-marker bollard', (s * 0.385, y, surface + 0.04),
                0.023, 0.016, 0.055, P['amber'], vertices=16, bevel=0.003)
    for i in range(17):
        y = -0.39 + i * 0.049
        surface = 0.18 + (y + 0.45) / 0.9 * 0.22
        box('Graphite anti-slip tread shadow seat', (0, y, surface + 0.009), (0.64, 0.040, 0.018),
            P['dark'], 0.003, rot=(incline, 0, 0))
        for x in (-0.21, 0, 0.21):
            box('Titanium sculpted anti-slip deck tread rib', (x, y, surface + 0.027),
                (0.17, 0.036, 0.026), P['metal'], 0.004, rot=(incline, 0, 0))
    box('Ramp end stop', (0, 0.43, 0.43), (0.76, 0.05, 0.07), P['metal'], 0.012)


def build_bridge():
    # Sculptural modular causeway with exposed cross-truss structure and lit rails.
    box('Graphite causeway deck', (0, 0, 0.15), (0.96, 0.96, 0.08), P['dark'], 0.012)
    for i in range(9):
        y = -0.40 + i * 0.10
        box('Graphite deck rib', (0, y, 0.198), (0.80, 0.045, 0.035), P['dark'], 0.005)
        box('Titanium under-deck cross-truss rib', (0, y, 0.070), (0.82, 0.032, 0.030),
            P['metal'], 0.005)
        for s in (-1, 1):
            box('Titanium truss gusset plate', (s * 0.385, y, 0.087), (0.075, 0.072, 0.052),
                P['metal'], 0.007, rot=(0, s * 0.18, 0))
            cyl('Truss gusset rivet', (s * 0.405, y, 0.105), 0.012, 0.012,
                P['dark'], vertices=12, rot=(0, math.pi / 2, 0), bevel=0.002)
    for s in (-1, 1):
        box('IonCyan deck edge guide', (s * 0.33, 0, 0.205), (0.026, 0.90, 0.018), P['cyan'], 0.004)
        for i, y in enumerate((-0.36, -0.18, 0, 0.18, 0.36)):
            for edge in (-1, 1):
                box('SolarAmber deck-edge alignment chevron',
                    (s * 0.375, y + edge * 0.014, 0.207), (0.070, 0.014, 0.014),
                    P['amber'], 0.003, rot=(0, 0, edge * 0.55))
        box('Titanium truss lower chord', (s * 0.45, 0, 0.28), (0.045, 0.96, 0.045), P['metal'], 0.008)
        box('Titanium truss handrail', (s * 0.45, 0, 0.52), (0.055, 0.96, 0.055), P['metal'], 0.008)
        rod('Twin lateral IonCyan safety-rail conduit', (s * 0.45, -0.43, 0.465),
            (s * 0.45, 0.43, 0.465), 0.010, P['cyan'], vertices=16)
        for y in (-0.40, 0, 0.40):
            box('Titanium truss upright', (s * 0.45, y, 0.40), (0.05, 0.05, 0.27), P['metal'], 0.007)
        for y in (-0.24, 0.24):
            rod('Titanium safety-rail stanchion', (s * 0.45, y, 0.215),
                (s * 0.45, y, 0.49), 0.016, P['metal'], vertices=16)
            box('Conduit Titanium mounting saddle', (s * 0.45, y, 0.465), (0.038, 0.040, 0.030),
                P['metal'], 0.005)
        for i, y in enumerate((-0.40, -0.20, 0, 0.20)):
            low = (s * 0.45, y, 0.28)
            high = (s * 0.45, y + 0.20, 0.52)
            if i % 2:
                low, high = high, low
            rod('Tension-truss diagonal strut', low, high, 0.018, P['metal'], vertices=12)
        for y in (-0.36, -0.12, 0.12, 0.36):
            rod('Underside cross-bracing rib', (-0.39, y, 0.035), (0.39, y, 0.105),
                0.014, P['metal'], vertices=12)
            rod('Underside crossing brace', (-0.39, y, 0.105), (0.39, y, 0.035),
                0.014, P['metal'], vertices=12)
    for s in (-1, 1):
        box('Chamfered end-approach lip', (0, s * 0.45, 0.115), (0.88, 0.06, 0.035),
            P['metal'], 0.012, rot=(s * 0.35, 0, 0))
        box('Beveled Graphite expansion-joint plate', (0, s * 0.425, 0.202), (0.86, 0.085, 0.018),
            P['dark'], 0.006)
        for x in (-0.35, 0.35):
            cyl('Expansion-joint titanium fastener', (x, s * 0.425, 0.214), 0.013, 0.008,
                P['metal'], vertices=12, bevel=0.002)
    box('Underside cross support', (0, 0, 0.055), (0.80, 0.10, 0.07), P['metal'], 0.010)


def build_arch():
    # Reinforced mining portal with exposed conduits and recessed crown work lights.
    for s in (-1, 1):
        box('Beveled threshold anchor plate', (s * 0.36, 0, 0.025), (0.26, 0.58, 0.05),
            P['dark'], 0.012)
        box('Portal graphite foot', (s * 0.36, 0, 0.09), (0.20, 0.48, 0.14), P['dark'], 0.020)
        box('Portal heavy graphite rib', (s * 0.36, 0, 0.54), (0.18, 0.38, 0.90), P['dark'], 0.025)
        box('Titanium side buttress', (s * 0.425, 0.11, 0.34), (0.10, 0.18, 0.55), P['metal'], 0.022,
            rot=(0, s * -0.08, 0))
        for z in (0.24, 0.48, 0.72, 0.94):
            box('Buttress armored bolt plate', (s * 0.44, -0.015, z), (0.05, 0.24, 0.055),
                P['metal'], 0.006)
        for x in (0.32, 0.40):
            rod('Twin portal-leg conduit pipe', (s * x, -0.215, 0.13), (s * x, -0.215, 0.83),
                0.014, P['metal'], vertices=12)
        for z in (0.25, 0.55, 0.79):
            box('Conduit clamp saddle', (s * 0.36, -0.215, z), (0.13, 0.035, 0.026),
                P['dark'], 0.004)
        rod('Outer bulkhead gusset rib', (s * 0.45, 0.19, 0.52), (s * 0.27, 0.19, 1.13),
            0.025, P['metal'], vertices=12)
        rod('Lower bulkhead gusset brace', (s * 0.45, 0.19, 0.18), (s * 0.42, 0.19, 0.67),
            0.022, P['metal'], vertices=12)
    # Semi-circular crown lies in X/Z plane.
    for i in range(9):
        a = math.pi * i / 8
        x, z = 0.36 * math.cos(a), 0.96 + 0.25 * math.sin(a)
        box('Graphite portal crown rib', (x, 0, z), (0.17, 0.40, 0.17), P['dark'], 0.022,
            rot=(0, -a + math.pi / 2, 0))
        radial = Vector((math.cos(a), 0, math.sin(a)))
        plate = Vector((x, 0, z)) + radial * 0.076
        box('Titanium radial keystone crown plate', plate, (0.135, 0.43, 0.038), P['metal'], 0.005,
            rot=(0, -a + math.pi / 2, 0))
    for a in (math.pi / 6, math.pi * 1 / 3, math.pi * 2 / 5,
              math.pi * 3 / 5, math.pi * 2 / 3, math.pi * 5 / 6):
        x, z = 0.36 * math.cos(a), 0.96 + 0.25 * math.sin(a)
        cyl('Beveled titanium hydraulic rock-anchor bolt', (x, -0.224, z), 0.024, 0.035,
            P['metal'], vertices=12, rot=(math.pi / 2, 0, 0), bevel=0.004)
    box('Portal keystone armor', (0, -0.22, 1.23), (0.24, 0.055, 0.15), P['metal'], 0.015)
    box('SolarAmber overhead work light', (0, -0.255, 1.19), (0.48, 0.025, 0.045), P['amber'], 0.006)
    for face in (-1, 1):
        cyl('SolarAmber portal clearance beacon housing', (0, face * 0.247, 1.26), 0.038, 0.018,
            P['dark'], vertices=16, rot=(math.pi / 2, 0, 0), bevel=0.003)
        sphere('SolarAmber overhead clearance warning beacon', (0, face * 0.259, 1.26),
               (0.027, 0.012, 0.027), P['amber'])
    for s in (-1, 1):
        box('Recessed inner-wall guidance housing', (s * 0.269, 0, 0.14), (0.018, 0.45, 0.04),
            P['dark'], 0.003)
        box('Recessed IonCyan interior walkway guidance strip', (s * 0.26, 0, 0.14), (0.009, 0.43, 0.022),
            P['cyan'], 0.002)
        box('Work light mounting bracket', (s * 0.27, -0.22, 1.19), (0.07, 0.08, 0.09), P['metal'], 0.008)
    box('Recessed crown lamp housing', (0, -0.06, 1.135), (0.40, 0.20, 0.035), P['dark'], 0.008)
    for s in (-1, 1):
        box('IonCyan crown work-lamp strip', (s * 0.105, -0.06, 1.113), (0.14, 0.17, 0.012),
            P['cyan'], 0.003)


def build_beacon():
    # Coastal telemetry spire: an octagonal seawall, open lattice, and lantern.
    cyl('Graphite octagonal seawall plinth', (0, 0, 0.09), 0.52, 0.18,
        P['dark'], vertices=8, bevel=0.018)
    ring('Titanium seawall cap', (0, 0, 0.185), 0.48, 0.34, 0.035,
         P['metal'], sides=8)
    for i in range(4):
        a = i * TAU / 4 + math.pi / 4
        radial = Vector((math.cos(a), math.sin(a), 0))
        foot = radial * 0.43 + Vector((0, 0, 0.035))
        shoulder = radial * 0.27 + Vector((0, 0, 0.48))
        rod('Angled Titanium anchor buttress', foot, shoulder, 0.042, P['metal'], vertices=12)
        box('Titanium anchor foot', foot, (0.20, 0.14, 0.07), P['metal'], 0.012,
            rot=(0, 0, a))
        sphere('Buttress upper bearing', shoulder, (0.055,) * 3, P['dark'])

    # Eight tapered chords and crossed braces leave the ion spine exposed.
    levels = ((0.20, 0.255), (0.55, 0.215), (0.90, 0.175), (1.28, 0.135))
    for level in range(len(levels) - 1):
        z0, r0 = levels[level]
        z1, r1 = levels[level + 1]
        for i in range(8):
            a0 = i * TAU / 8
            a1 = (i + 1) * TAU / 8
            p0 = (r0 * math.cos(a0), r0 * math.sin(a0), z0)
            p1 = (r1 * math.cos(a0), r1 * math.sin(a0), z1)
            q0 = (r0 * math.cos(a1), r0 * math.sin(a1), z0)
            q1 = (r1 * math.cos(a1), r1 * math.sin(a1), z1)
            rod('Titanium tapered lattice chord', p0, p1, 0.018, P['metal'], vertices=10)
            rod('Titanium crossing lattice brace', p0, q1, 0.012, P['metal'], vertices=8)
    cyl('IonCyan telemetry spine', (0, 0, 0.74), 0.065, 1.08, P['cyan'], vertices=16)
    for z, radius in ((0.52, 0.235), (0.86, 0.198), (1.18, 0.158)):
        torus('IonCyan telemetry ring collar', (0, 0, z), radius, 0.014, P['cyan'])
        ring('Titanium collar bearing', (0, 0, z - 0.022), radius + 0.018,
             radius - 0.012, 0.025, P['metal'], sides=24)

    cone('Lantern rotating housing base', (0, 0, 1.34), 0.23, 0.17, 0.13,
         P['dark'], vertices=8, bevel=0.008)
    sphere('Glowing IonCyan lantern crystal', (0, 0, 1.52), (0.12, 0.12, 0.17), P['cyan'])
    for i in range(8):
        a = i * TAU / 8
        box('Ceramic protective crown fin',
            (0.185 * math.cos(a), 0.185 * math.sin(a), 1.50),
            (0.035, 0.085, 0.31), P['light'], 0.008, rot=(0, 0, a))
    ring('Ceramic lantern crown', (0, 0, 1.68), 0.20, 0.13, 0.055,
         P['light'], sides=8)
    cone('Titanium lantern roof', (0, 0, 1.76), 0.15, 0.035, 0.12,
         P['metal'], vertices=8, bevel=0.005)
    for s in (-1, 1):
        rod('Twin comms rod', (s * 0.19, 0.055, 1.40),
            (s * 0.19, 0.055, 1.96), 0.012, P['metal'], vertices=10)
        sphere('Twin comms rod IonCyan tip', (s * 0.19, 0.055, 1.97),
               (0.022, 0.022, 0.035), P['cyan'])


def build_geothermal():
    # Basalt-anchored hex harvester with a slotted, incandescent pressure stack.
    cyl('Heavy hex Graphite basalt foundation', (0, 0, 0.10), 0.54, 0.20,
        P['dark'], vertices=6, bevel=0.022)
    ring('Titanium foundation hex rim', (0, 0, 0.215), 0.48, 0.30, 0.055,
         P['metal'], sides=6)
    for i in range(6):
        a = i * TAU / 6
        box('Graphite basalt anchor',
            (0.49 * math.cos(a), 0.49 * math.sin(a), 0.075),
            (0.20, 0.16, 0.15), P['dark'], 0.018, rot=(0, 0, a))

        # Broad fins carry three raised heat-sink ribs on their outer faces.
        radial = Vector((math.cos(a), math.sin(a), 0))
        center = radial * 0.39 + Vector((0, 0, 0.43))
        box('Titanium heat-sink fin', center, (0.25, 0.075, 0.40),
            P['metal'], 0.012, rot=(0, 0, a))
        for z in (0.29, 0.43, 0.57):
            rib = radial * 0.53 + Vector((0, 0, z))
            box('Titanium heat-sink rib', rib, (0.065, 0.115, 0.035),
                P['metal'], 0.006, rot=(0, 0, a))

    # A split magma core remains visible through six tall shell slots.
    cone('SolarAmber lower magma core', (0, 0, 0.49), 0.205, 0.175, 0.56,
         P['amber'], vertices=32, bevel=0.004)
    cone('ThermalCoral upper magma core', (0, 0, 0.89), 0.175, 0.135, 0.32,
         P['coral'], vertices=32, bevel=0.004)

    # Curved sector plates form a pressure shell rather than hiding the core.
    for i in range(6):
        a = i * TAU / 6
        verts = []
        for z, outer, inner in ((0.25, 0.315, 0.245), (1.08, 0.235, 0.175)):
            for radius in (outer, inner):
                for da in (-0.31, 0.31):
                    verts.append((radius * math.cos(a + da),
                                  radius * math.sin(a + da), z))
        faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
                 (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        mesh_obj('Slotted Graphite pressure chimney shell', verts, faces,
                 P['dark'], bevel=0.008)
        for da in (-0.31, 0.31):
            rod('Titanium chimney slot lip',
                (0.315 * math.cos(a + da), 0.315 * math.sin(a + da), 0.25),
                (0.235 * math.cos(a + da), 0.235 * math.sin(a + da), 1.08),
                0.014, P['metal'], vertices=10)

    for z, radius in ((0.28, 0.31), (0.72, 0.265), (1.09, 0.235)):
        torus('Titanium pressure stack collar', (0, 0, z), radius, 0.022, P['metal'])

    # Each manifold is a segmented smooth arc with articulated elbow joints.
    for s in (-1, 1):
        points = [(s * 0.34, 0.08, 0.30), (s * 0.50, 0.08, 0.38),
                  (s * 0.55, 0.08, 0.62), (s * 0.48, 0.08, 0.88),
                  (s * 0.30, 0.08, 1.03)]
        for start, end in zip(points, points[1:]):
            rod('Twin curved Titanium exhaust manifold', start, end,
                0.045, P['metal'], vertices=16)
        for point in points[1:-1]:
            sphere('Exhaust manifold elbow joint', point, (0.052,) * 3, P['metal'])
        cone('ThermalCoral manifold exhaust nozzle', points[-1], 0.065, 0.045, 0.13,
             P['coral'], vertices=20, rot=(0, s * -0.35, 0))

    torus('Titanium thermal vent crown', (0, 0, 1.13), 0.22, 0.035, P['metal'])
    torus('Glowing SolarAmber thermal vent collar', (0, 0, 1.17), 0.18, 0.025, P['amber'])
    cyl('ThermalCoral vent throat', (0, 0, 1.15), 0.135, 0.055, P['coral'], vertices=32)


def build_solar_obelisk():
    # Arid solar obelisk: a stepped desert dais, amber energy spine, and crown.
    cyl('Heavy stepped Graphite desert plinth', (0, 0, 0.09), 0.50, 0.18,
        P['dark'], vertices=8, bevel=0.018)
    ring('Graphite plinth upper step', (0, 0, 0.155), 0.45, 0.29, 0.055,
         P['dark'], sides=8)
    ring('Titanium rim cap', (0, 0, 0.19), 0.47, 0.31, 0.025,
         P['metal'], sides=8)
    for i in range(4):
        a = i * TAU / 4 + math.pi / 4
        radial = Vector((math.cos(a), math.sin(a), 0))
        foot = radial * 0.42 + Vector((0, 0, 0.035))
        shoulder = radial * 0.27 + Vector((0, 0, 0.34))
        rod('Angled Titanium corner anchor pylon', foot, shoulder,
            0.038, P['metal'], vertices=12)
        box('Titanium anchor pylon foot', foot, (0.19, 0.13, 0.065),
            P['metal'], 0.012, rot=(0, 0, a))
        sphere('Obelisk anchor bearing', shoulder, (0.048,) * 3, P['dark'])

    cone('Tapered Graphite obelisk shaft', (0, 0, 0.775), 0.26, 0.13, 1.15,
         P['dark'], vertices=8, bevel=0.008)
    for i in range(4):
        a = i * TAU / 4 + math.pi / 8
        radial0 = Vector((math.cos(a), math.sin(a), 0))
        radial1 = radial0
        start = radial0 * 0.254 + Vector((0, 0, 0.24))
        end = radial1 * 0.14 + Vector((0, 0, 1.30))
        rod('Recessed graphite energy channel', start, end,
            0.022, P['dark'], vertices=8)
        rod('SolarAmber vertical energy rib',
            start + radial0 * 0.009, end + radial1 * 0.009,
            0.010, P['amber'], vertices=8)
    for z, radius in ((0.48, 0.228), (0.86, 0.185), (1.22, 0.145)):
        ring('Titanium obelisk collar ring', (0, 0, z), radius + 0.025,
             radius - 0.008, 0.035, P['metal'], sides=8)

    cone('Obelisk crown lower socket', (0, 0, 1.40), 0.20, 0.15, 0.10,
         P['dark'], vertices=8, bevel=0.008)
    ring('Titanium crown socket rim', (0, 0, 1.44), 0.18, 0.12, 0.035,
         P['metal'], sides=8)
    for i in range(4):
        a = i * TAU / 4
        radial = Vector((math.cos(a), math.sin(a), 0))
        points = [radial * 0.16 + Vector((0, 0, 1.43)),
                  radial * 0.24 + Vector((0, 0, 1.59)),
                  radial * 0.20 + Vector((0, 0, 1.77)),
                  radial * 0.14 + Vector((0, 0, 1.85))]
        for start, end in zip(points, points[1:]):
            rod('Curved Titanium crown prong', start, end,
                0.024, P['metal'], vertices=12)
        for point in points[1:-1]:
            sphere('Crown prong elbow', point, (0.032,) * 3, P['metal'])

    verts = [(0, 0, 1.47)]
    verts += [(0.12 * math.cos(i * TAU / 6),
               0.12 * math.sin(i * TAU / 6), 1.60) for i in range(6)]
    verts += [(0, 0, 1.74)]
    faces = []
    for i in range(6):
        j = (i + 1) % 6
        faces.extend([(0, 1 + j, 1 + i), (1 + i, 1 + j, 7)])
    mesh_obj('Levitating faceted SolarAmber crystal core', verts, faces,
             P['amber'], bevel=0.003)
    torus('IonCyan inner crystal ring', (0, 0, 1.60), 0.145, 0.012, P['cyan'])


def build_aether_spire():
    # Terran observatory: a ceramic dais, levitating resonance rings, and harmonic crown.
    cyl('Graphite octagonal observatory plinth', (0, 0, 0.09), 0.48, 0.18,
        P['dark'], vertices=8, bevel=0.016)
    ring('Ceramic terraced observatory deck', (0, 0, 0.155), 0.44, 0.25, 0.05,
         P['light'], sides=8)
    ring('Titanium observatory bevel trim', (0, 0, 0.19), 0.465, 0.32, 0.02,
         P['metal'], sides=8)
    for i in range(3):
        a = i * TAU / 3 + math.pi / 6
        radial = Vector((math.cos(a), math.sin(a), 0))
        foot = radial * 0.405 + Vector((0, 0, 0.04))
        shoulder = radial * 0.235 + Vector((0, 0, 0.37))
        rod('Swept Titanium tripod buttress', foot, shoulder,
            0.032, P['metal'], vertices=12)
        box('Titanium plinth anchor', foot, (0.16, 0.11, 0.055), P['metal'], 0.01,
            rot=(0, 0, a))
        sphere('Tripod mast bearing', shoulder, (0.042,) * 3, P['dark'])

    cone('Fluted Ceramic central relay mast', (0, 0, 0.825), 0.15, 0.068, 1.25,
         P['light'], vertices=12, bevel=0.005)
    for i in range(6):
        a = i * TAU / 6
        radial = Vector((math.cos(a), math.sin(a), 0))
        rod('Titanium relay mast flute', radial * 0.148 + Vector((0, 0, 0.22)),
            radial * 0.07 + Vector((0, 0, 1.43)), 0.009, P['metal'], vertices=8)
    for i in range(3):
        a = i * TAU / 3
        radial = Vector((math.cos(a), math.sin(a), 0))
        rod('Slender Titanium resonance guide rail', radial * 0.275 + Vector((0, 0, 0.24)),
            radial * 0.275 + Vector((0, 0, 1.34)), 0.008, P['metal'], vertices=8)
    for z, radius in ((0.52, 0.26), (0.88, 0.21), (1.24, 0.16)):
        torus('Floating IonCyan resonance torus', (0, 0, z), radius, 0.012, P['cyan'])
        for i in range(3):
            a = i * TAU / 3
            radial = Vector((math.cos(a), math.sin(a), 0))
            rod('Titanium ring guide connector', radial * (radius + 0.012) + Vector((0, 0, z)),
                radial * 0.275 + Vector((0, 0, z)), 0.005, P['metal'], vertices=6)

    cone('Titanium harmonic dish base', (0, 0, 1.51), 0.19, 0.11, 0.08,
         P['metal'], vertices=16, bevel=0.005)
    for i in range(3):
        a = i * TAU / 3
        radial = Vector((math.cos(a), math.sin(a), 0))
        center = radial * 0.17 + Vector((0, 0, 1.65))
        box('Angled Ceramic petal reflector', center, (0.15, 0.045, 0.30),
            P['light'], 0.012, rot=(0, -0.38, a))
        rod('Titanium petal reflector lip',
            radial * 0.245 + Vector((0, 0, 1.79)),
            radial * 0.19 + Vector((0, 0, 1.52)), 0.009, P['metal'], vertices=8)
    sphere('Harmonic orb IonCyan outer core', (0, 0, 1.66), (0.095, 0.095, 0.095), P['cyan'])
    sphere('Harmonic orb SolarAmber inner core', (0, 0, 1.70), (0.052, 0.052, 0.052), P['amber'])
    torus('Titanium harmonic orb gimbal', (0, 0, 1.66), 0.115, 0.008, P['metal'])
    rod('Fine Titanium telemetry needle', (0, 0, 1.72), (0, 0, 1.96),
        0.006, P['metal'], vertices=8)
    sphere('Telemetry needle IonCyan tip', (0, 0, 1.955), (0.013, 0.013, 0.022), P['cyan'])


def build_cryo_prism():
    # Cryogenic observatory: a frosted hex dais, clustered prism spires, and an aurora crown.
    cyl('Heavy hexagonal Graphite cryo-foundation', (0, 0, 0.09), 0.49, 0.18,
        P['dark'], vertices=6, bevel=0.018)
    ring('Frosted Ceramic cryo-foundation deck', (0, 0, 0.155), 0.46, 0.27, 0.05,
         P['light'], sides=6)
    ring('Recessed IonCyan cryogenic cooling ring', (0, 0, 0.19), 0.405, 0.345, 0.018,
         P['cyan'], sides=48)
    for i in range(6):
        a = i * TAU / 6
        radial = Vector((math.cos(a), math.sin(a), 0))
        foot = radial * 0.425 + Vector((0, 0, 0.035))
        shoulder = radial * 0.245 + Vector((0, 0, 0.34))
        rod('Angled Titanium frost-clamp buttress', foot, shoulder, 0.035, P['metal'], vertices=12)
        box('Titanium frost-clamp anchor shoe', foot, (0.17, 0.12, 0.06),
            P['metal'], 0.01, rot=(0, 0, a))
        sphere('Frost-clamp articulation bearing', shoulder, (0.046,) * 3, P['dark'])
        box('Ceramic buttress frost inset', radial * 0.35 + Vector((0, 0, 0.17)),
            (0.11, 0.045, 0.09), P['light'], 0.008, rot=(0, 0.48, a))

    # Three fused hexagonal sections expose a luminous core inside the ceramic prism.
    cone('Lower IonCyan hexagonal cryo-prism', (0, 0, 0.525), 0.22, 0.17, 0.65,
         P['cyan'], vertices=6, bevel=0.005)
    cone('Frosted Ceramic central prism shaft', (0, 0, 1.10), 0.17, 0.105, 0.50,
         P['light'], vertices=6, bevel=0.004)
    cone('IonCyan prism apex facet', (0, 0, 1.50), 0.105, 0.018, 0.30,
         P['cyan'], vertices=6, bevel=0.003)
    for i in range(6):
        a = i * TAU / 6
        radial = Vector((math.cos(a), math.sin(a), 0))
        rod('Titanium prism edge rail', radial * 0.215 + Vector((0, 0, 0.23)),
            radial * 0.105 + Vector((0, 0, 1.30)), 0.009, P['metal'], vertices=8)
    for z, radius in ((0.31, 0.235), (1.27, 0.14)):
        ring('Titanium prism containment collar', (0, 0, z), radius + 0.018,
             radius - 0.008, 0.035, P['metal'], sides=6)
        torus('IonCyan collar seal', (0, 0, z + 0.020), radius, 0.007, P['cyan'])

    # Unequal leaning crystals read as a natural cluster rather than a symmetrical spire.
    for i, (a, height, lean) in enumerate(((0.25, 0.83, 0.12), (2.35, 0.78, 0.16), (4.35, 0.73, 0.10))):
        base = Vector((0.205 * math.cos(a), 0.205 * math.sin(a), 0.22))
        direction = Vector((lean * math.cos(a + 0.35), lean * math.sin(a + 0.35), height))
        tip = base + direction
        obj = cone('Asymmetric faceted cryo sub-spire', (base + tip) / 2,
                   0.105 - i * 0.008, 0.012, direction.length,
                   P['cyan'] if i != 1 else P['light'], vertices=6, bevel=0.004)
        obj.rotation_euler = direction.to_track_quat('Z', 'Y').to_euler()
        for z in (0.45, 0.92):
            t = (z - base.z) / direction.z
            center = base + direction * t
            radius = 0.09 - i * 0.007 - t * 0.065
            collar = torus('Titanium sub-spire containment collar', center,
                           max(radius, 0.035), 0.012, P['metal'])
            collar.rotation_euler = direction.to_track_quat('Z', 'Y').to_euler()
            seal = torus('IonCyan sub-spire collar seal', center + direction.normalized() * 0.009,
                         max(radius, 0.035), 0.006, P['cyan'])
            seal.rotation_euler = collar.rotation_euler

    # Three open arcs cradle the levitating resonator without hiding its facets.
    for i in range(3):
        a = i * TAU / 3
        radial = Vector((math.cos(a), math.sin(a), 0))
        points = [radial * 0.27 + Vector((0, 0, 1.40)),
                  radial * 0.37 + Vector((0, 0, 1.56)),
                  radial * 0.31 + Vector((0, 0, 1.78)),
                  radial * 0.17 + Vector((0, 0, 1.92)),
                  radial * 0.075 + Vector((0, 0, 1.86))]
        for start, end in zip(points, points[1:]):
            rod('Slender curved Titanium collector vane', start, end, 0.016, P['metal'], vertices=12)
        for point in points[1:-1]:
            sphere('Collector vane machined elbow', point, (0.021,) * 3, P['metal'])
    torus('Crisp frost-halo resonator ring', (0, 0, 1.50), 0.265, 0.011, P['cyan'])
    sphere('Levitating IonCyan aurora resonator orb', (0, 0, 1.76), (0.11, 0.11, 0.11), P['cyan'])
    sphere('Aurora resonator ceramic heart', (0, 0, 1.775), (0.052, 0.052, 0.052), P['light'])
    torus('Titanium resonator equatorial gimbal', (0, 0, 1.76), 0.13, 0.008, P['metal'])


def build_portal_gate():
    # Octagonal stargate with eight articulated locks and twin base stabilizers.
    for s in (-1, 1):
        box('Gate pylon foot', (s * 0.34, 0, 0.055), (0.24, 0.34, 0.11), P['dark'], 0.02)
        box('Gate base pylon', (s * 0.34, 0, 0.32), (0.17, 0.24, 0.58), P['metal'], 0.025)
        box('Pylon ion conduit', (s * 0.34, -0.13, 0.34), (0.035, 0.018, 0.38), P['cyan'], 0.005)
        rod('Angled base stabilizer', (s * 0.30, 0.08, 0.20), (s * 0.53, 0.20, 0.045),
            0.026, P['metal'])
        sphere('Stabilizer articulation joint', (s * 0.30, 0.08, 0.20), (0.04,) * 3, P['dark'])
        box('Titanium stabilizer foot', (s * 0.53, 0.20, 0.025), (0.16, 0.20, 0.05),
            P['metal'], 0.01, rot=(0, s * 0.12, 0))
    ring('Octagonal graphite chassis', (0, 0, 0.72), 0.46, 0.32, 0.17, P['dark'],
         rot=(math.pi / 2, 0, 0))
    ring('Octagonal titanium face', (0, -0.105, 0.72), 0.44, 0.335, 0.055, P['metal'],
         rot=(math.pi / 2, 0, 0))
    ring('IonCyan energy ring', (0, -0.15, 0.72), 0.315, 0.275, 0.025, P['cyan'],
         rot=(math.pi / 2, 0, 0))
    torus('Crisp inner IonCyan plasma conduit', (0, -0.18, 0.72), 0.248, 0.016, P['cyan'],
          rot=(math.pi / 2, 0, 0))
    for i in range(8):
        a = i * TAU / 8 + math.pi / 8
        x, z = 0.405 * math.cos(a), 0.72 + 0.405 * math.sin(a)
        sphere('Chevron lock articulation hinge', (x, -0.145, z), (0.032,) * 3, P['dark'])
        box('Titanium chevron lock node', (x, -0.18, z), (0.105, 0.055, 0.07), P['metal'],
            0.009, rot=(0, -a - math.pi / 2, 0))
        for side in (-1, 1):
            tx, tz = -math.sin(a) * side * 0.026, math.cos(a) * side * 0.026
            box('SolarAmber chevron lock insert', (x + tx, -0.214, z + tz),
                (0.075, 0.018, 0.022), P['amber'], 0.004,
                rot=(0, -a - math.pi / 2 + side * 0.48, 0))
        rib_x, rib_z = 0.455 * math.cos(a), 0.72 + 0.455 * math.sin(a)
        box('Sculpted outer Titanium chevron armor rib', (rib_x, -0.12, rib_z),
            (0.11, 0.045, 0.028), P['metal'], 0.006,
            rot=(0, -a - math.pi / 2, 0))

    # Six recessed stabilizer nodes punctuate the inner phase-seal annulus.
    for i in range(6):
        a = i * TAU / 6
        x, z = 0.296 * math.cos(a), 0.72 + 0.296 * math.sin(a)
        cyl('Recessed phase-stabilizer socket', (x, -0.166, z), 0.026, 0.025,
            P['dark'], vertices=20, rot=(math.pi / 2, 0, 0), bevel=0.004)
        cyl('IonCyan phase-stabilizer node', (x, -0.181, z), 0.015, 0.008,
            P['cyan'], vertices=20, rot=(math.pi / 2, 0, 0), bevel=0.002)

    for s in (-1, 1):
        box('Heavy Graphite capacitor pylon', (s * 0.43, 0.02, 0.24),
            (0.11, 0.22, 0.30), P['dark'], 0.018)
        box('Capacitor pylon Titanium crown', (s * 0.43, 0.02, 0.395),
            (0.095, 0.18, 0.025), P['metal'], 0.006)
        for z in (0.14, 0.20, 0.26, 0.32):
            box('Capacitor SolarAmber charge bar', (s * 0.43, -0.096, z),
                (0.065, 0.014, 0.022), P['amber'], 0.004)

    box('Crisp Ceramic crown keystone', (0, -0.10, 1.15),
        (0.14, 0.13, 0.07), P['light'], 0.012)
    rod('Titanium crown telemetry spire', (0, -0.10, 1.18),
        (0, -0.10, 1.32), 0.013, P['metal'], vertices=12)
    cone('Titanium telemetry spire tip', (0, -0.10, 1.335), 0.018, 0.003, 0.05,
         P['metal'], vertices=12, bevel=0.002)


def build_energy_gate():
    # Twin armored emitters with machined bases, capacitor coils, and ion links.
    for s in (-1, 1):
        x = s * 0.30
        box('Chamfered anchor plinth', (x, 0, 0.06), (0.28, 0.38, 0.12),
            P['dark'], 0.026)
        box('Titanium plinth cap', (x, 0, 0.135), (0.21, 0.29, 0.05),
            P['metal'], 0.014)
        box('Armored emitter', (x, 0, 0.45), (0.18, 0.22, 0.62), P['metal'], 0.026)
        box('Emitter graphite inset', (x, -0.12, 0.45), (0.12, 0.035, 0.48),
            P['dark'], 0.010)
        rod('Diagonal rear brace strut', (x, 0.12, 0.17),
            (x + s * 0.09, 0.16, 0.67), 0.023, P['metal'], vertices=12)
        sphere('Rear brace anchor', (x, 0.12, 0.17), (0.036,) * 3, P['dark'])
        for z in (0.23, 0.32, 0.41, 0.50, 0.59):
            torus('Ribbed induction coil', (x, 0, z), 0.105, 0.013, P['metal'])
        box('Crisp IonCyan plasma emitter rail', (x + s * 0.052, -0.145, 0.45),
            (0.018, 0.022, 0.43), P['cyan'], 0.003)
        box('ThermalCoral emitter rail', (x - s * 0.052, -0.145, 0.45),
            (0.014, 0.018, 0.43), P['coral'], 0.003)
        for z in (0.25, 0.68):
            sphere('Capacitor node', (x, -0.15, z), (0.044, 0.026, 0.044), P['cyan'])
        cone('Emitter crown', (x, 0, 0.83), 0.10, 0.06, 0.12, P['dark'], vertices=8)

        # Recessed plasma nodes terminate exactly on the original opening faces.
        for z in (0.30, 0.58):
            ring('Recessed inner-pylon emitter socket', (x - s * 0.083, 0, z),
                 0.048, 0.032, 0.014, P['dark'], sides=12,
                 rot=(0, math.pi / 2, 0))
            cyl('Recessed IonCyan plasma-field emitter', (x - s * 0.0855, 0, z),
                0.031, 0.009, P['cyan'], vertices=24,
                rot=(0, math.pi / 2, 0), bevel=0.002)
            for a in (0, math.pi / 2, math.pi, 3 * math.pi / 2):
                cyl('Emitter socket Titanium fastener',
                    (x - s * 0.086, 0.039 * math.cos(a), z + 0.039 * math.sin(a)),
                    0.005, 0.006, P['metal'], vertices=8,
                    rot=(0, math.pi / 2, 0), bevel=0.001)

        # Layered armor fins remain inside the rear-brace width envelope.
        for z in (0.25, 0.37, 0.49, 0.61):
            box('Sculpted Titanium transformer fin', (s * 0.385, 0.055, z),
                (0.026, 0.082, 0.10), P['metal'], 0.005,
                rot=(0.12 * s, 0, 0))
            for y in (0.014, 0.096):
                box('Transformer fin machined edge rail', (s * 0.392, y, z),
                    (0.018, 0.012, 0.11), P['metal'], 0.003)

        cyl('Pylon crown beacon socket', (x, 0.02, 0.955), 0.040, 0.04,
            P['metal'], vertices=24, bevel=0.005)
        torus('Beacon crown Titanium seal', (x, 0.02, 0.98),
              0.034, 0.006, P['metal'])
        cyl('SolarAmber overhead status beacon', (x, 0.02, 0.9775), 0.028, 0.045,
            P['amber'], vertices=24, bevel=0.004)
        for y in (-0.105, 0.105):
            cyl('Heavy beveled Graphite floor anchor bolt', (x, y, 0.1775),
                0.034, 0.035, P['dark'], vertices=6, bevel=0.004)
    box('Upper capacitor bridge', (0, 0.01, 0.91), (0.48, 0.17, 0.12),
        P['metal'], 0.022)
    box('Bridge graphite inset', (0, -0.083, 0.91), (0.30, 0.025, 0.055),
        P['dark'], 0.008)
    box('Bridge IonCyan bus', (0, -0.10, 0.91), (0.25, 0.012, 0.018),
        P['cyan'], 0.003)
    for s in (-1, 1):
        box('Amber warning tip', (s * 0.205, -0.015, 0.985),
            (0.07, 0.14, 0.035), P['amber'], 0.006)
    for z in (0.34, 0.62):
        box('Horizontal plasma laser bar', (0, 0.01, z), (0.43, 0.026, 0.022),
            P['cyan'], 0.004)
        box('Laser bar graphite housing', (0, 0.035, z), (0.45, 0.025, 0.04),
            P['dark'], 0.005)
    for obj in bpy.context.scene.objects:
        obj.location.y += 0.025


def build_pressure_plate():
    # Low-profile sculptural pad with hydraulic corner loads and recessed contact rings.
    cyl('Pressure plate foundation', (0, 0, 0.022), 0.48, 0.044,
        P['dark'], vertices=8, bevel=0.010)
    ring('Heavy beveled outer bezel', (0, 0, 0.060), 0.48, 0.365, 0.072,
         P['metal'], sides=8)
    cyl('Recessed lower tread plate', (0, 0, 0.048), 0.375, 0.026,
        P['dark'], vertices=8, bevel=0.006)
    cyl('Raised ceramic tread insert', (0, 0, 0.067), 0.305, 0.020,
        P['light'], vertices=8, bevel=0.005)
    for i in range(4):
        a = i * TAU / 4 + math.pi / 4
        x, y = 0.35 * math.cos(a), 0.35 * math.sin(a)
        cyl('Titanium hydraulic load-cell corner piston', (x, y, 0.078), 0.042, 0.096,
            P['metal'], vertices=20, bevel=0.007)
        cyl('Graphite piston compression sleeve', (x, y, 0.104), 0.034, 0.036,
            P['dark'], vertices=20, bevel=0.005)
        cyl('Machined piston collar', (x, y, 0.126), 0.030, 0.018,
            P['metal'], vertices=20, bevel=0.004)
        torus('Piston hydraulic pressure seal', (x, y, 0.090), 0.042, 0.005, P['amber'])
    for major, z, mat in ((0.325, 0.091, P['cyan']), (0.355, 0.099, P['amber'])):
        torus('Recessed concentric sensor seat', (0, 0, z - 0.010), major, 0.017, P['dark'])
        torus('Dual-ring contact sensor', (0, 0, z), major, 0.012 if mat == P['cyan'] else 0.007, mat)
    for y in (-0.18, -0.09, 0, 0.09, 0.18):
        for x in (-0.16, 0, 0.16):
            box('Beveled Graphite anti-slip diamond tread bar', (x, y, 0.083),
                (0.18, 0.026, 0.012), P['dark'], 0.003,
                rot=(0, 0, 0.55 if x <= 0 else -0.55))
    for i in range(4):
        a = i * TAU / 4
        x, y = 0.425 * math.cos(a), 0.425 * math.sin(a)
        cyl('Perimeter conduit fitting', (x, y, 0.083), 0.029, 0.070,
            P['metal'], vertices=12, rot=(0, 0, a), bevel=0.004)
        cyl('Conduit glowing seal', (x, y, 0.121), 0.016, 0.008,
            P['cyan'], vertices=12, bevel=0.002)
        a += math.pi / 4
        x, y = 0.415 * math.cos(a), 0.415 * math.sin(a)
        cyl('Tie-down bolt recessed socket', (x, y, 0.111), 0.022, 0.014,
            P['dark'], vertices=16, bevel=0.003)
        cyl('Machined corner tie-down bolt', (x, y, 0.126), 0.014, 0.016,
            P['metal'], vertices=12, bevel=0.003)
        box('Tie-down bolt hex drive slot', (x, y, 0.134), (0.017, 0.003, 0.002),
            P['dark'], 0.0005, rot=(0, 0, a))


def build_hazard_trap():
    # Low hexagonal thermal trap with an inward iris and caged corner pylons.
    cyl('Beveled hexagonal base', (0, 0, 0.035), 0.48, 0.07,
        P['dark'], vertices=6, bevel=0.014)
    ring('Titanium hexagonal base ring', (0, 0, 0.080), 0.47, 0.31, 0.050,
         P['metal'], sides=6)
    ring('Recessed thermal core seat', (0, 0, 0.100), 0.25, 0.14, 0.035,
         P['dark'], sides=32)

    # Recessed dual-frequency induction coils beneath the iris blades.
    for major, z, minor, mat in ((0.185, 0.116, 0.009, P['coral']),
                                 (0.215, 0.108, 0.007, P['amber'])):
        torus('Recessed induction coil dark channel', (0, 0, z - 0.006),
              major, minor + 0.006, P['dark'])
        torus('Recessed concentric induction coil', (0, 0, z), major, minor, mat)
    cyl('Central hazard emitter throat', (0, 0, 0.120), 0.105, 0.040,
        P['dark'], vertices=48, bevel=0.006)
    cyl('ThermalCoral emitter throat', (0, 0, 0.142), 0.076, 0.014,
        P['coral'], vertices=40, bevel=0.003)
    cyl('SolarAmber central iris aperture', (0, 0, 0.150), 0.039, 0.008,
        P['amber'], vertices=32, bevel=0.002)

    # Six overlapping segmented blades form a partially closed graphite iris.
    for i in range(6):
        a = i * TAU / 6
        verts = [(0.072, -0.038, 0.151), (0.177, -0.055, 0.137),
                 (0.177, 0.055, 0.137), (0.072, 0.038, 0.151),
                 (0.073, -0.034, 0.160), (0.174, -0.050, 0.148),
                 (0.174, 0.050, 0.148), (0.073, 0.034, 0.160)]
        faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
                 (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        blade = mesh_obj('Segmented Graphite iris shutter blade', verts, faces,
                         P['dark'], 0.003)
        blade.rotation_euler.z = a
        rivet = (0.157 * math.cos(a + 0.27), 0.157 * math.sin(a + 0.27), 0.158)
        cyl('Iris blade titanium pivot', rivet, 0.008, 0.009, P['metal'],
            vertices=12, bevel=0.0015)

    # Four inward-leaning discharge electrodes with insulated sleeves and arcs.
    for i in range(4):
        a = i * TAU / 4 + math.pi / 4
        radial = Vector((math.cos(a), math.sin(a), 0))
        tangent = Vector((-math.sin(a), math.cos(a), 0))
        foot = radial * 0.335 + Vector((0, 0, 0.112))
        tip = radial * 0.155 + Vector((0, 0, 0.238))
        rod('Titanium plasma-arc discharge electrode', foot, tip, 0.016,
            P['metal'], vertices=20)
        sleeve_end = foot * 0.45 + tip * 0.55
        rod('Graphite electrode insulation sleeve', foot, sleeve_end, 0.022,
            P['dark'], vertices=20)
        for offset in (-0.014, 0.014):
            ring_center = foot * 0.63 + tip * 0.37
            bead = ring_center + tangent * offset
            sphere('Electrode ceramic arc insulator', bead,
                   (0.010, 0.010, 0.010), P['light'])
        sphere('IonCyan discharge electrode tip', tip + radial * -0.008,
               (0.019, 0.019, 0.014), P['cyan'])
        arc_end = radial * 0.090 + Vector((0, 0, 0.176)) + tangent * 0.018
        rod('Discharge plasma arc', tip, arc_end, 0.004, P['cyan'], vertices=8)

    # Four compact warning pylons remain inside the original hex footprint.
    for i in range(4):
        a = i * TAU / 4 + math.pi / 4
        radial = Vector((math.cos(a), math.sin(a), 0))
        center = radial * 0.355
        box('SolarAmber corner caution pylon', (center.x, center.y, 0.155),
            (0.050, 0.050, 0.135), P['amber'], 0.007, rot=(0, 0, a))
        for x in (-0.034, 0.034):
            for y in (-0.034, 0.034):
                p = center + Vector((x * math.cos(a) - y * math.sin(a),
                                     x * math.sin(a) + y * math.cos(a), 0))
                rod('Titanium pylon protective cage upright',
                    p + Vector((0, 0, 0.087)), p + Vector((0, 0, 0.272)),
                    0.005, P['metal'], vertices=8)
        for z in (0.096, 0.272):
            cage = ring('Titanium pylon protective cage', (center.x, center.y, z),
                        0.045, 0.038, 0.009, P['metal'], sides=4, rot=(0, 0, a + math.pi / 4))
        cyl('Caution pylon graphite cap', (center.x, center.y, 0.272), 0.027, 0.012,
            P['dark'], vertices=12, bevel=0.002)
        box('Caution pylon upper warning slit',
            (center.x - radial.x * 0.026, center.y - radial.y * 0.026, 0.205),
            (0.035, 0.006, 0.012), P['light'], 0.001, rot=(0, 0, a))


def build_holo_arrow():
    # Crisp layered chevron pointing Blender -Y (glTF +Z after export).
    def layered(name, outline, z, thickness, mat, bevel=0.006):
        verts = [(x, y, level) for level in (z, z + thickness) for x, y in outline]
        count = len(outline)
        faces = [tuple(reversed(range(count))), tuple(range(count, count * 2))]
        faces += [(i, (i + 1) % count, (i + 1) % count + count, i + count) for i in range(count)]
        return mesh_obj(name, verts, faces, mat, bevel)

    def chevron(name, scale, z, thickness, mat, bevel=0.006):
        outline = [(-0.47, 0.23), (0, -0.46), (0.47, 0.23),
                   (0.47, 0.06), (0, -0.27), (-0.47, 0.06)]
        return layered(name, [(x * scale, y * scale) for x, y in outline],
                       z, thickness, mat, bevel)

    chevron('Beveled Titanium outer chevron frame', 1.0, 0.0, 0.10, P['metal'], 0.008)
    chevron('SolarAmber outer energy layer', 0.83, 0.105, 0.025, P['amber'])
    chevron('BotBody middle energy layer', 0.60, 0.135, 0.020, P['body'])
    chevron('Bright IonCyan inner energy core', 0.38, 0.158, 0.018, P['cyan'], 0.004)
    for s in (-1, 1):
        # Deep Graphite structural ribs bracket the luminous central core.
        layered('Beveled Graphite core-flanking structural rib',
                [(s * 0.078, -0.255), (s * 0.235, -0.105),
                 (s * 0.355, 0.025), (s * 0.330, 0.043),
                 (s * 0.212, -0.079), (s * 0.060, -0.218)],
                0.158, 0.014, P['dark'], 0.003)
        layered('Titanium rib dorsal reinforcement',
                [(s * 0.115, -0.236), (s * 0.225, -0.112),
                 (s * 0.326, 0.016), (s * 0.318, 0.025),
                 (s * 0.216, -0.091)],
                0.173, 0.006, P['metal'], 0.0015)

        # Sculpted lateral phase-projector pod follows each swept wing.
        start = Vector((s * 0.265, 0.085, 0.112))
        end = Vector((s * 0.405, 0.170, 0.112))
        direction = (end - start).normalized()
        rotation = direction.to_track_quat('Z', 'Y').to_euler()
        rod('Titanium lateral phase-projector emitter pod', start, end, 0.026,
            P['metal'], vertices=24)
        for t, major, minor, mat in ((0.12, 0.028, 0.005, P['dark']),
                                     (0.48, 0.029, 0.004, P['cyan']),
                                     (0.78, 0.028, 0.005, P['dark']),
                                     (1.02, 0.030, 0.004, P['amber'])):
            center = start.lerp(end, t)
            torus('Phase-projector pod induction collar', center, major, minor,
                  mat, rot=rotation)
        sphere('Phase-projector pod aft capacitor',
               (start.x, start.y, start.z), (0.030, 0.030, 0.026), P['dark'])
        lens = end + direction * 0.012
        cyl('IonCyan phase-projector emitter lens', lens, 0.019, 0.012,
            P['cyan'], vertices=24, rot=rotation, bevel=0.002)

        # Four micro prisms total are seated directly on the leading edges.
        for t in (0.40, 0.72):
            point = Vector((0, -0.46, 0)).lerp(Vector((s * 0.47, 0.23, 0)), t)
            edge_direction = Vector((s * 0.47, 0.69, 0)).normalized()
            center = point + Vector((0, 0, 0.126))
            cyl('Micro holo-prism graphite socket', center, 0.014, 0.014,
                P['dark'], vertices=12,
                rot=edge_direction.to_track_quat('Z', 'Y').to_euler(), bevel=0.002)
            cone('IonCyan directional holo-projector prism',
                 center + edge_direction * 0.013, 0.010, 0.002, 0.030,
                 P['cyan'], vertices=6,
                 rot=edge_direction.to_track_quat('Z', 'Y').to_euler(), bevel=0.001)

        layered('Swept Titanium stabilizer fin',
                [(s * 0.30, 0.20), (s * 0.46, 0.29), (s * 0.42, 0.06), (s * 0.24, -0.06)],
                0.025, 0.045, P['metal'], 0.004)
        layered('IonCyan stabilizer fin emitter',
                [(s * 0.31, 0.19), (s * 0.44, 0.25), (s * 0.415, 0.09), (s * 0.27, 0.005)],
                0.075, 0.012, P['cyan'], 0.002)
    cone('Beacon forward dark housing', (0, -0.40, 0.075), 0.055, 0.028, 0.08,
         P['dark'], vertices=16, rot=(math.pi / 2, 0, 0), bevel=0.003)
    cone('Pointed IonCyan forward beacon tip', (0, -0.43, 0.075), 0.032, 0.002, 0.09,
         P['cyan'], vertices=20, rot=(math.pi / 2, 0, 0), bevel=0.002)


def build_orbital_satellite():
    # Octagonal thermal bus with machined caps and exposed corner longerons.
    cyl('SolarAmber thermal-foil satellite bus', (0, 0, 0.35), 0.235, 0.42,
        P['amber'], vertices=8, bevel=0.008)
    for z in (0.135, 0.565):
        cyl('Titanium octagonal bus end cap', (0, 0, z), 0.245, 0.035,
            P['metal'], vertices=8, bevel=0.005)
    for i in range(8):
        a = i * TAU / 8 + math.pi / 8
        x, y = 0.226 * math.cos(a), 0.226 * math.sin(a)
        rod('Titanium bus corner strut', (x, y, 0.19), (x, y, 0.51),
            0.012, P['metal'], vertices=8)

    # Wide three-segment swept arrays, each with a dark frame and cell bus bars.
    for s in (-1, 1):
        rod('Titanium solar-array truss boom', (s * 0.20, 0, 0.35),
            (s * 0.53, 0.025, 0.35), 0.028, P['metal'], vertices=12)
        rod('Twin boom diagonal truss', (s * 0.28, -0.055, 0.29),
            (s * 0.49, 0.055, 0.39), 0.014, P['metal'], vertices=10)
        box('Graphite array root hinge', (s * 0.45, 0.02, 0.35),
            (0.15, 0.14, 0.07), P['dark'], 0.009)
        for j in range(3):
            x = s * (0.56 + j * 0.24)
            y = 0.02 + j * 0.065
            box('Graphite swept solar-cell frame', (x, y, 0.35),
                (0.215, 0.56, 0.026), P['dark'], 0.004)
            cell_mat = P['cyan'] if j == 1 else P['cobalt']
            box('Segmented cobalt IonCyan solar panel', (x, y, 0.367),
                (0.185, 0.515, 0.012), cell_mat, 0.002)
            for rail in (-0.285, 0.285):
                box('Graphite longitudinal array rail', (x, y + rail, 0.35),
                    (0.215, 0.025, 0.038), P['dark'], 0.003)
            for cell in (-0.17, 0, 0.17):
                box('Fine Titanium solar-cell divider', (x, y + cell, 0.375),
                    (0.18, 0.009, 0.006), P['metal'], 0.001)
        box('Graphite outer array tip rail', (s * 1.15, 0.15, 0.35),
            (0.025, 0.59, 0.04), P['dark'], 0.003)

    # Dual parabolic ceramic dishes look along the local vertical axis.
    def dish(name, vertex_z, radius, depth, upward):
        verts = []
        rings = 5
        segments = 48
        for ring_index in range(rings):
            r = radius * ring_index / (rings - 1)
            z = vertex_z + (depth * (r / radius) ** 2 if upward else -depth * (r / radius) ** 2)
            verts.extend((r * math.cos(TAU * i / segments),
                          r * math.sin(TAU * i / segments), z) for i in range(segments))
        faces = []
        for ring_index in range(rings - 1):
            for i in range(segments):
                j = (i + 1) % segments
                a = ring_index * segments
                b = (ring_index + 1) * segments
                faces.append((a + i, a + j, b + j, b + i))
        return mesh_obj(name, verts, faces, P['light'], 0.002)

    dish('Ceramic nadir parabolic telemetry dish', 0.12, 0.15, 0.11, False)
    torus('Titanium nadir dish rim', (0, 0, 0.01), 0.15, 0.008, P['metal'])
    dish('Ceramic zenith high-gain parabolic dish', 0.575, 0.18, 0.075, True)
    torus('Titanium high-gain dish lip', (0, 0, 0.65), 0.18, 0.009, P['metal'])
    rod('High-gain dish feed horn rod', (0, 0, 0.61), (0, 0, 0.82),
        0.012, P['metal'], vertices=12)
    cone('IonCyan feed horn', (0, 0, 0.835), 0.026, 0.009, 0.05,
         P['cyan'], vertices=16)

    cyl('Graphite aft ion-thruster housing', (0, 0.26, 0.35), 0.13, 0.12,
        P['dark'], vertices=24, rot=(math.pi / 2, 0, 0))
    torus('Glowing IonCyan aft thruster ring', (0, 0.325, 0.35), 0.105, 0.014,
          P['cyan'], rot=(math.pi / 2, 0, 0))
    cyl('Recessed aft ion plasma', (0, 0.325, 0.35), 0.075, 0.012,
        P['cyan'], vertices=24, rot=(math.pi / 2, 0, 0))
    cyl('Fore telemetry lens housing', (0, -0.255, 0.35), 0.075, 0.08,
        P['metal'], vertices=24, rot=(math.pi / 2, 0, 0))
    cyl('Fore IonCyan telemetry sensor lens', (0, -0.30, 0.35), 0.052, 0.015,
        P['cyan'], vertices=24, rot=(math.pi / 2, 0, 0))


def build_drop_pod_pad():
    # Ultra-low hex impact collar: the lifted pod feet land inside its clamps.
    cyl('Heavy beveled hexagonal Graphite impact-plate base', (0, 0, 0.016),
        0.53, 0.032, P['dark'], vertices=6, bevel=0.008)
    ring('Sculpted Titanium perimeter anchor ring', (0, 0, 0.042),
         0.52, 0.39, 0.012, P['metal'], sides=6)
    ring('Recessed SolarAmber landing-zone perimeter beacon', (0, 0, 0.048),
         0.470, 0.440, 0.002, P['amber'], sides=96)
    box('Crisp IonCyan forward deployment threshold bar', (0, -0.46, 0.048),
        (0.22, 0.018, 0.002), P['cyan'], 0.0005)

    # Six cleats hug the hex perimeter; four tangential clamps clear the feet.
    for i in range(6):
        a = i * TAU / 6
        box('Beveled Titanium soil-clamp perimeter cleat',
            (0.49 * math.cos(a), 0.49 * math.sin(a), 0.0535),
            (0.10, 0.026, 0.023), P['metal'], 0.004, rot=(0, 0, a))
    for i in range(4):
        a = i * TAU / 4 + math.pi / 4
        radial = Vector((math.cos(a), math.sin(a), 0))
        tangent = Vector((-math.sin(a), math.cos(a), 0))
        center = radial * 0.465 + tangent * 0.105
        box('Titanium corner tie-down foot clamp',
            (center.x, center.y, 0.056), (0.12, 0.035, 0.018),
            P['metal'], 0.003, rot=(0, 0, a))



def build_starship_pad():
    # Grounded octagonal deck: the Starship gear clears the raised perimeter.
    cyl('Heavy beveled Graphite blast-pad foundation', (0, 0, 0.0225),
        0.48, 0.045, P['dark'], vertices=8, bevel=0.006)
    ring('Sculpted Titanium octagonal perimeter ring', (0, 0, 0.055),
         0.47, 0.34, 0.024, P['metal'], sides=8)
    for i in range(8):
        a = TAU * i / 8 + math.pi / 8
        box('Beveled Titanium radial deck rib',
            (0.405 * math.cos(a), 0.405 * math.sin(a), 0.063),
            (0.105, 0.026, 0.012), P['metal'], 0.003, rot=(0, 0, a))

    # A recessed central grate carries six louvers and a fine guidance halo.
    cyl('Central recessed Graphite blast-deflector grate', (0, 0, 0.052),
        0.30, 0.016, P['dark'], vertices=48, bevel=0.003)
    for i in range(6):
        a = TAU * i / 6
        box('Titanium radial blast-deflector louver',
            (0.145 * math.cos(a), 0.145 * math.sin(a), 0.063),
            (0.18, 0.026, 0.010), P['metal'], 0.002,
            rot=(0, 0.16, a))
    torus('Recessed IonCyan guidance ring', (0, 0, 0.061), 0.26, 0.004, P['cyan'])

    for i in range(4):
        a = i * TAU / 4 + math.pi / 4
        x, y = 0.39 * math.cos(a), 0.39 * math.sin(a)
        cyl('Titanium perimeter beacon stanchion', (x, y, 0.065),
            0.018, 0.030, P['metal'], vertices=12, bevel=0.003)
        sphere('SolarAmber or IonCyan landing strobe', (x, y, 0.082),
               (0.012, 0.012, 0.008), P['amber'] if i % 2 == 0 else P['cyan'])

    for i in range(4):
        a = i * TAU / 4
        outline = [(-0.070, -0.015), (0, 0.020), (0.070, -0.015),
                   (0.070, 0.005), (0, 0.040), (-0.070, 0.005)]
        verts = [(x, y, z) for z in (0.073, 0.081) for x, y in outline]
        chevron = mesh_obj('SolarAmber cardinal caution chevron', verts,
            [(0, 5, 4, 3, 2, 1), (6, 7, 8, 9, 10, 11),
             (0, 1, 7, 6), (1, 2, 8, 7), (2, 3, 9, 8),
             (3, 4, 10, 9), (4, 5, 11, 10), (5, 0, 6, 11)],
            P['amber'], 0.0015)
        chevron.location = (0.405 * math.cos(a), 0.405 * math.sin(a), 0)
        chevron.rotation_euler.z = a


def build_shepherd_asteroid():
    # A faceted proto-moon with layered trigonometric crater and ridge relief.
    bpy.ops.mesh.primitive_ico_sphere_add(
        subdivisions=4, radius=0.45, location=(0, 0, 0.48))
    obj = bpy.context.object
    for vertex in obj.data.vertices:
        direction = vertex.co.normalized()
        x, y, z = direction
        relief = (1.0
            + 0.09 * math.sin(5.3 * x + 2.1 * y) * math.cos(4.7 * z - 1.3 * y)
            + 0.045 * math.sin(11.0 * y - 3.0 * z + 0.8)
            + 0.020 * math.cos(19.0 * x + 17.0 * z))
        vertex.co = direction * (0.45 * relief)
    obj.data.update()
    finish(obj, 'Graphite regolith proto-moon', P['dark'])
    for key in ('metal', 'light', 'cyan'):
        obj.data.materials.append(P[key])
    frost_a = Vector((0.82, -0.41, 0.39)).normalized()
    frost_b = Vector((-0.36, 0.88, 0.30)).normalized()
    for polygon in obj.data.polygons:
        direction = polygon.center.normalized()
        vein = (math.sin(9.0 * direction.x + 4.0 * direction.z)
            + math.sin(8.0 * direction.y - 5.0 * direction.x)
            + math.sin(7.0 * direction.z + 3.0 * direction.y))
        pocket = max(direction.dot(frost_a), direction.dot(frost_b))
        crystal = math.sin(23.0 * direction.x + 19.0 * direction.y - 17.0 * direction.z)
        material_index = 0
        if vein > 1.15:
            material_index = 1
        if pocket > 0.94 and crystal > -0.25:
            material_index = 2
        if pocket > 0.975 and crystal > 0.45:
            material_index = 3
        polygon.material_index = material_index
        polygon.use_smooth = False


def build_orbital_station():
    # Rescue centrifuge: a grounded spindle, wide habitation ring and truss wings.
    cyl('Graphite ventral docking keel', (0, 0, 0.035), 0.19, 0.07,
        P['dark'], vertices=32, bevel=0.008)
    cyl('Sculpted Titanium central docking spindle', (0, 0, 0.48), 0.115, 0.86,
        P['metal'], vertices=32, bevel=0.008)
    for z, radius in ((0.12, 0.16), (0.30, 0.14), (0.70, 0.14), (0.88, 0.13)):
        cyl('Graphite spindle armored collar', (0, 0, z), radius, 0.075,
            P['dark'], vertices=24, bevel=0.006)
    torus('SolarAmber ventral docking bay ring', (0, 0, 0.10), 0.19, 0.018, P['amber'])
    cyl('Recessed SolarAmber docking bay throat', (0, 0, 0.075), 0.105, 0.018,
        P['amber'], vertices=32, bevel=0.003)
    cyl('Zenith Graphite comms antenna base', (0, 0, 0.94), 0.085, 0.10,
        P['dark'], vertices=24, bevel=0.005)
    rod('Zenith IonCyan comms antenna spire', (0, 0, 0.96), (0, 0, 1.02),
        0.012, P['cyan'], vertices=12)
    sphere('IonCyan antenna zenith beacon', (0, 0, 1.025), (0.022,) * 3, P['cyan'])

    torus('Wide Ceramic centrifuge habitation torus', (0, 0, 0.50), 0.78, 0.11, P['light'])
    torus('Titanium centrifuge dorsal armor rail', (0, 0, 0.535), 0.80, 0.035, P['metal'])
    for i in range(12):
        a = i * TAU / 12
        x, y = 0.887 * math.cos(a), 0.887 * math.sin(a)
        box('Titanium viewport window recess', (x, y, 0.50),
            (0.030, 0.095, 0.135), P['dark'], 0.004, rot=(0, 0, a))
        box('IonCyan habitation viewport strip', (x * 1.008, y * 1.008, 0.50),
            (0.018, 0.067, 0.105), P['cyan'], 0.003, rot=(0, 0, a))
    for i in range(4):
        a = i * TAU / 4 + math.pi / 4
        x, y = 0.37 * math.cos(a), 0.37 * math.sin(a)
        box('Heavy Titanium radial spoke tunnel', (x, y, 0.50),
            (0.58, 0.105, 0.105), P['metal'], 0.012, rot=(0, 0, a))
        rod('Graphite spoke tunnel lower conduit',
            (0.15 * math.cos(a), 0.15 * math.sin(a), 0.44),
            (0.67 * math.cos(a), 0.67 * math.sin(a), 0.44),
            0.018, P['dark'], vertices=12)

    # Opposed radiator wings reach a 2.1-unit overall diameter at two heights.
    for side, z in ((1, 0.25), (-1, 0.75)):
        box('Graphite solar radiator truss spine', (side * 0.58, 0, z),
            (0.84, 0.12, 0.045), P['dark'], 0.006)
        for y in (-0.072, 0.072):
            rod('Titanium radiator truss longeron', (side * 0.16, y, z),
                (side * 1.02, y, z), 0.014, P['metal'], vertices=12)
        for x in (0.28, 0.46, 0.64, 0.82, 0.98):
            rod('Titanium radiator truss brace', (side * x, -0.072, z),
                (side * (x + 0.10), 0.072, z), 0.009, P['metal'], vertices=8)
        box('IonCyan solar radiator face', (side * 0.60, 0, z + 0.027),
            (0.66, 0.105, 0.012), P['cyan'], 0.002)


BUILDERS = {
    'bot_hauler.glb': build_hero_hauler,
    'bot_miner.glb': build_hero_miner,
    'bot_deep_miner.glb': build_hero_deep_miner,
    'bot_researcher.glb': build_hero_researcher,
    'bot_blocker.glb': build_hero_blocker,
    'bot_climber.glb': build_hero_climber,
    'bot_floater.glb': build_hero_floater,
    'bot_bomber.glb': build_hero_bomber,
    'launchpad.glb': build_pod,
    'starship_s4.glb': build_ship,
    'ramp_wedge.glb': build_ramp,
    'bridge_deck.glb': build_bridge,
    'tunnel_arch.glb': build_arch,
    'landmark_tidal_beacon.glb': build_beacon,
    'landmark_geothermal.glb': build_geothermal,
    'landmark_solar_obelisk.glb': build_solar_obelisk,
    'landmark_aether_spire.glb': build_aether_spire,
    'landmark_cryo_prism.glb': build_cryo_prism,
    'portal_gate.glb': build_portal_gate,
    'energy_gate.glb': build_energy_gate,
    'pressure_plate.glb': build_pressure_plate,
    'hazard_trap.glb': build_hazard_trap,
    'holo_arrow.glb': build_holo_arrow,
    'orbital_satellite.glb': build_orbital_satellite,
    'starship_pad.glb': build_starship_pad,
    'asteroid_rock.glb': build_shepherd_asteroid,
    'drop_pod_pad.glb': build_drop_pod_pad,
    'orbital_station.glb': build_orbital_station,
}


def ensure_box_uvs(obj):
    """Replace a mesh's active UVs with normalized object-space box projection."""
    if obj.type != 'MESH' or not obj.data.vertices:
        return
    mesh = obj.data
    lower = [min(v.co[axis] for v in mesh.vertices) for axis in range(3)]
    extent = [max(v.co[axis] for v in mesh.vertices) - lower[axis] for axis in range(3)]
    extent = [max(value, 1e-6) for value in extent]
    uv_layer = mesh.uv_layers.active or mesh.uv_layers.new(name='BoxUV')
    uv_layer.name = 'BoxUV'
    for polygon in mesh.polygons:
        normal = polygon.normal
        axis = max(range(3), key=lambda index: abs(normal[index]))
        u_axis, v_axis = ((1, 2), (0, 2), (0, 1))[axis]
        for loop_index in polygon.loop_indices:
            vertex = mesh.vertices[mesh.loops[loop_index].vertex_index]
            uv_layer.data[loop_index].uv = (
                (vertex.co[u_axis] - lower[u_axis]) / extent[u_axis],
                (vertex.co[v_axis] - lower[v_axis]) / extent[v_axis],
            )
    mesh.uv_layers.active = uv_layer
    mesh.update()


def export_asset(filename):
    reset()
    global P
    P = palette()
    BUILDERS[filename]()
    bpy.ops.object.select_all(action='SELECT')
    bpy.context.view_layer.objects.active = bpy.context.selected_objects[0]
    # One mesh with material primitives avoids hundreds of scene nodes while
    # retaining per-part normals, UV-free material colors and emission.
    bpy.ops.object.join()
    bpy.context.object.name = filename.removesuffix('.glb')
    for modifier in list(bpy.context.object.modifiers):
        bpy.ops.object.modifier_apply(modifier=modifier.name)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    ground = min(v.co.z for v in bpy.context.object.data.vertices)
    for vertex in bpy.context.object.data.vertices:
        vertex.co.z -= ground
    bpy.context.object.data.update()
    bpy.context.object.select_set(True)
    return bpy.context.object


def validate_glb(path):
    """Strict chunk/accessor/index checks matching the engine's requirements."""
    data = path.read_bytes()
    assert len(data) >= 20 and data[:4] == b'glTF'
    version, declared = struct.unpack_from('<II', data, 4)
    assert version == 2 and declared == len(data)
    offset = 12
    root = binary = None
    while offset < len(data):
        length, kind = struct.unpack_from('<II', data, offset)
        offset += 8
        chunk = data[offset:offset + length]
        assert len(chunk) == length
        if kind == 0x4E4F534A:
            root = json.loads(chunk)
        elif kind == 0x004E4942:
            binary = chunk
        offset += length
    assert root is not None and binary is not None
    component_sizes = {5121: 1, 5123: 2, 5125: 4, 5126: 4}
    component_counts = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}
    vertices = triangles = 0
    bounds_min = [math.inf] * 3
    bounds_max = [-math.inf] * 3
    for mesh in root.get('meshes', []):
        for prim in mesh['primitives']:
            pos_index = prim['attributes']['POSITION']
            pos = root['accessors'][pos_index]
            assert pos['type'] == 'VEC3' and pos['componentType'] == 5126
            for axis in range(3):
                bounds_min[axis] = min(bounds_min[axis], pos['min'][axis])
                bounds_max[axis] = max(bounds_max[axis], pos['max'][axis])
            vertices += pos['count']
            for attr_index in prim['attributes'].values():
                acc = root['accessors'][attr_index]
                view = root['bufferViews'][acc['bufferView']]
                size = component_sizes[acc['componentType']] * component_counts[acc['type']]
                stride = view.get('byteStride', size)
                start = view.get('byteOffset', 0) + acc.get('byteOffset', 0)
                assert start + (acc['count'] - 1) * stride + size <= len(binary)
                if acc['componentType'] == 5126:
                    for i in range(acc['count']):
                        vals = struct.unpack_from('<' + 'f' * component_counts[acc['type']], binary,
                                                  start + i * stride)
                        assert all(math.isfinite(v) for v in vals)
            if 'indices' in prim:
                acc = root['accessors'][prim['indices']]
                assert acc['componentType'] in (5121, 5123, 5125)
                view = root['bufferViews'][acc['bufferView']]
                size = component_sizes[acc['componentType']]
                start = view.get('byteOffset', 0) + acc.get('byteOffset', 0)
                fmt = {5121: 'B', 5123: 'H', 5125: 'I'}[acc['componentType']]
                values = [struct.unpack_from('<' + fmt, binary, start + i * size)[0]
                          for i in range(acc['count'])]
                assert acc['count'] % 3 == 0 and max(values) < vertices
                triangles += acc['count'] // 3
    assert vertices and triangles
    assert bounds_min[1] >= -0.0001, f'{path.name} is not grounded: min Y={bounds_min[1]}'
    assert bounds_min[1] <= 0.0001, f'{path.name} is not exactly grounded: min Y={bounds_min[1]}'
    return {'vertices': vertices, 'triangles': triangles,
            'dimensions_glb_xyz': [round(bounds_max[k] - bounds_min[k], 4) for k in range(3)],
            'min_glb_xyz': [round(v, 4) for v in bounds_min],
            'materials': len(root.get('materials', [])), 'bytes': len(data)}


def main():
    args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--only', nargs='+', choices=sorted(name for name in EXPECTED if name.startswith('bot_')))
    options = parser.parse_args(args)
    selected = set(options.only) if options.only else EXPECTED
    output = options.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    actual = {p.name for p in output.glob('*.glb')}
    assert actual <= EXPECTED, f'Unexpected GLBs: {actual - EXPECTED}'
    for filename in sorted(selected):
        obj = export_asset(filename)
        ensure_box_uvs(obj)
        path = output / filename
        bpy.ops.export_scene.gltf(filepath=str(path), export_format='GLB',
            use_selection=True, export_apply=True, export_yup=True,
            export_animations=False, export_cameras=False, export_lights=False)
        report = validate_glb(path)
        print('VALIDATED', filename, json.dumps(report), flush=True)
    print(f'Generated and validated {len(selected)} assets in {output}', flush=True)


if __name__ == '__main__':
    main()
