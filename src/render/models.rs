//! Pure-Rust glTF 2.0 Binary (`.glb`) loader & instanced GPU model library.
//!
//! Loads the 28 Blender-authored low-poly 3D assets from `assets/models/*.glb`
//! (zero extra Cargo crates — uses `serde_json` + standard binary parsing)
//! into ONE merged vertex buffer (`MeshVertex`) + ONE merged index buffer so
//! every building, bot, starship stage, road, and bridge draws in a single
//! instanced `wgpu` call sharing `entity.wgsl`, HDR bloom, and era lighting.
//!
//! Vertex encoding into `MeshVertex`:
//! - `color`: linear RGB material `baseColorFactor` (already linear in glTF 2.0!)
//! - `emissive`: scalar emissive strength (`KHR_materials_emissive_strength`,
//!   or 1.0 when `emissiveFactor` is non-zero); `entity.wgsl` multiplies
//!   `i.color * i.emissive` for full-color HDR bloom glow.
//! - `aux`: fixed-color bit plus quantized metallic/roughness factors, marked
//!   by bit 15 for Blender assets. Legacy cubes use 0.0 or 1.0 only.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use bytemuck::cast_slice;
use glam::Vec3;
use serde::Deserialize;
use wgpu::util::DeviceExt;

use crate::voxel::mesher::MeshVertex;

pub const MAX_MODEL_INSTANCES: usize = 8_192;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(usize)]
pub enum ModelId {
    BotHauler = 0,
    BotMiner,
    BotDeepMiner,
    BotResearcher,
    BotBlocker,
    BotClimber,
    BotFloater,
    BotBomber,
    DropPod,
    DropPodPad,
    Spaceship,
    RampWedge,
    BridgeDeck,
    TunnelArch,
    TidalBeacon,
    GeothermalVent,
    PortalGate,
    EnergyGate,
    PressurePlate,
    HazardTrap,
    HoloArrow,
    SolarObelisk,
    AetherSpire,
    CryoPrism,
    OrbitalSatellite,
    StarshipPad,
    ShepherdAsteroid,
    OrbitalStation,
}

impl ModelId {
    pub const ALL: [ModelId; 28] = [
        Self::BotHauler, Self::BotMiner, Self::BotDeepMiner, Self::BotResearcher,
        Self::BotBlocker, Self::BotClimber, Self::BotFloater, Self::BotBomber,
        Self::DropPod, Self::DropPodPad, Self::Spaceship, Self::RampWedge, Self::BridgeDeck,
        Self::TunnelArch, Self::TidalBeacon, Self::GeothermalVent,
        Self::PortalGate, Self::EnergyGate, Self::PressurePlate, Self::HazardTrap,
        Self::HoloArrow, Self::SolarObelisk, Self::AetherSpire, Self::CryoPrism,
        Self::OrbitalSatellite, Self::StarshipPad, Self::ShepherdAsteroid,
        Self::OrbitalStation,
    ];

    pub fn filename(self) -> &'static str {
        match self {
            Self::BotHauler => "bot_hauler.glb",
            Self::BotMiner => "bot_miner.glb",
            Self::BotDeepMiner => "bot_deep_miner.glb",
            Self::BotResearcher => "bot_researcher.glb",
            Self::BotBlocker => "bot_blocker.glb",
            Self::BotClimber => "bot_climber.glb",
            Self::BotFloater => "bot_floater.glb",
            Self::BotBomber => "bot_bomber.glb",
            Self::DropPod => "launchpad.glb",
            Self::DropPodPad => "drop_pod_pad.glb",
            Self::Spaceship => "starship_s4.glb",
            Self::StarshipPad => "starship_pad.glb",
            Self::ShepherdAsteroid => "asteroid_rock.glb",
            Self::RampWedge => "ramp_wedge.glb",
            Self::BridgeDeck => "bridge_deck.glb",
            Self::TunnelArch => "tunnel_arch.glb",
            Self::TidalBeacon => "landmark_tidal_beacon.glb",
            Self::GeothermalVent => "landmark_geothermal.glb",
            Self::SolarObelisk => "landmark_solar_obelisk.glb",
            Self::AetherSpire => "landmark_aether_spire.glb",
            Self::CryoPrism => "landmark_cryo_prism.glb",
            Self::OrbitalSatellite => "orbital_satellite.glb",
            Self::OrbitalStation => "orbital_station.glb",
            Self::PortalGate => "portal_gate.glb",
            Self::EnergyGate => "energy_gate.glb",
            Self::PressurePlate => "pressure_plate.glb",
            Self::HazardTrap => "hazard_trap.glb",
            Self::HoloArrow => "holo_arrow.glb",
        }
    }
}

// ------------------------------------------------------------- glTF JSON

#[derive(Deserialize)]
struct GltfRoot {
    #[serde(default)]
    meshes: Vec<GltfMesh>,
    #[serde(default)]
    materials: Vec<GltfMaterial>,
    #[serde(default)]
    accessors: Vec<GltfAccessor>,
    #[serde(rename = "bufferViews", default)]
    buffer_views: Vec<GltfBufferView>,
}

#[derive(Deserialize)]
struct GltfMesh {
    #[serde(default)]
    primitives: Vec<GltfPrimitive>,
}

#[derive(Deserialize)]
struct GltfPrimitive {
    attributes: HashMap<String, usize>,
    indices: Option<usize>,
    material: Option<usize>,
}

#[derive(Deserialize, Default)]
struct GltfMaterial {
    #[serde(default)]
    name: String,
    #[serde(rename = "pbrMetallicRoughness", default)]
    pbr: Option<GltfPbr>,
    #[serde(rename = "emissiveFactor", default)]
    emissive_factor: Option<[f32; 3]>,
    #[serde(default)]
    extensions: Option<GltfMatExt>,
}

#[derive(Deserialize)]
struct GltfPbr {
    #[serde(rename = "baseColorFactor", default)]
    base_color_factor: Option<[f32; 4]>,
    #[serde(rename = "metallicFactor", default)]
    metallic_factor: Option<f32>,
    #[serde(rename = "roughnessFactor", default)]
    roughness_factor: Option<f32>,
}

#[derive(Deserialize)]
struct GltfMatExt {
    #[serde(rename = "KHR_materials_emissive_strength", default)]
    emissive_strength: Option<GltfEmissiveStrength>,
}

#[derive(Deserialize)]
struct GltfEmissiveStrength {
    #[serde(rename = "emissiveStrength", default)]
    strength: Option<f32>,
}

#[derive(Deserialize)]
struct GltfAccessor {
    #[serde(rename = "bufferView")]
    buffer_view: Option<usize>,
    #[serde(rename = "byteOffset", default)]
    byte_offset: usize,
    #[serde(rename = "componentType")]
    component_type: u32,
    count: usize,
}

#[derive(Deserialize)]
struct GltfBufferView {
    #[serde(rename = "byteOffset", default)]
    byte_offset: usize,
    #[serde(rename = "byteLength")]
    byte_length: usize,
    #[serde(rename = "byteStride")]
    byte_stride: Option<usize>,
}

// ----------------------------------------------------------- GLB parser

fn read_u32_le(b: &[u8], off: usize) -> Result<u32, String> {
    let s: [u8; 4] = b
        .get(off..off + 4)
        .ok_or_else(|| "unexpected EOF in GLB header".to_string())?
        .try_into()
        .map_err(|_| "slice error".to_string())?;
    Ok(u32::from_le_bytes(s))
}

fn read_vec3_accessor(root: &GltfRoot, bin: &[u8], acc_idx: usize) -> Result<Vec<[f32; 3]>, String> {
    let acc = root
        .accessors
        .get(acc_idx)
        .ok_or_else(|| format!("missing accessor {acc_idx}"))?;
    if acc.component_type != 5126 {
        return Err(format!("expected f32 VEC3 accessor, got {}", acc.component_type));
    }
    let bv_idx = acc
        .buffer_view
        .ok_or_else(|| format!("accessor {acc_idx} missing bufferView"))?;
    let bv = root
        .buffer_views
        .get(bv_idx)
        .ok_or_else(|| format!("missing bufferView {bv_idx}"))?;
    let stride = bv.byte_stride.unwrap_or(12);
    let base = bv.byte_offset + acc.byte_offset;
    let mut out = Vec::with_capacity(acc.count);
    for i in 0..acc.count {
        let off = base + i * stride;
        let slice = bin
            .get(off..off + 12)
            .ok_or_else(|| "accessor out of BIN bounds".to_string())?;
        let x = f32::from_le_bytes(slice[0..4].try_into().unwrap());
        let y = f32::from_le_bytes(slice[4..8].try_into().unwrap());
        let z = f32::from_le_bytes(slice[8..12].try_into().unwrap());
        out.push([x, y, z]);
    }
    Ok(out)
}

fn read_vec2_accessor(root: &GltfRoot, bin: &[u8], acc_idx: usize) -> Result<Vec<[f32; 2]>, String> {
    let acc = root
        .accessors
        .get(acc_idx)
        .ok_or_else(|| format!("missing accessor {acc_idx}"))?;
    if acc.component_type != 5126 {
        return Err(format!("expected f32 VEC2 accessor, got {}", acc.component_type));
    }
    let bv_idx = acc
        .buffer_view
        .ok_or_else(|| format!("accessor {acc_idx} missing bufferView"))?;
    let bv = root
        .buffer_views
        .get(bv_idx)
        .ok_or_else(|| format!("missing bufferView {bv_idx}"))?;
    let stride = bv.byte_stride.unwrap_or(8);
    let base = bv.byte_offset + acc.byte_offset;
    let mut out = Vec::with_capacity(acc.count);
    for i in 0..acc.count {
        let off = base + i * stride;
        let slice = bin
            .get(off..off + 8)
            .ok_or_else(|| "accessor out of BIN bounds".to_string())?;
        out.push([
            f32::from_le_bytes(slice[0..4].try_into().unwrap()),
            f32::from_le_bytes(slice[4..8].try_into().unwrap()),
        ]);
    }
    Ok(out)
}

fn box_project_uv(pos: [f32; 3], normal: [f32; 3]) -> [f32; 2] {
    let n = Vec3::from(normal).normalize_or(Vec3::Y).abs();
    if n.x >= n.y && n.x >= n.z {
        [pos[1], pos[2]]
    } else if n.y >= n.z {
        [pos[0], pos[2]]
    } else {
        [pos[0], pos[1]]
    }
}

fn read_indices_accessor(root: &GltfRoot, bin: &[u8], acc_idx: usize) -> Result<Vec<u32>, String> {
    let acc = root
        .accessors
        .get(acc_idx)
        .ok_or_else(|| format!("missing index accessor {acc_idx}"))?;
    let bv_idx = acc
        .buffer_view
        .ok_or_else(|| format!("index accessor {acc_idx} missing bufferView"))?;
    let bv = root
        .buffer_views
        .get(bv_idx)
        .ok_or_else(|| format!("missing bufferView {bv_idx}"))?;
    let base = bv.byte_offset + acc.byte_offset;
    let mut out = Vec::with_capacity(acc.count);
    match acc.component_type {
        5121 => {
            // UNSIGNED_BYTE
            let end = base + acc.count;
            let slice = bin
                .get(base..end)
                .ok_or_else(|| "u8 indices out of bounds".to_string())?;
            out.extend(slice.iter().map(|&v| v as u32));
        }
        5123 => {
            // UNSIGNED_SHORT
            let end = base + acc.count * 2;
            let slice = bin
                .get(base..end)
                .ok_or_else(|| "u16 indices out of bounds".to_string())?;
            for c in slice.as_chunks::<2>().0 {
                out.push(u16::from_le_bytes(*c) as u32);
            }
        }
        5125 => {
            // UNSIGNED_INT
            let end = base + acc.count * 4;
            let slice = bin
                .get(base..end)
                .ok_or_else(|| "u32 indices out of bounds".to_string())?;
            for c in slice.as_chunks::<4>().0 {
                out.push(u32::from_le_bytes(*c));
            }
        }
        other => return Err(format!("unsupported index componentType {other}")),
    }
    let _ = bv.byte_length;
    Ok(out)
}

/// Parse one `.glb` file into merged `MeshVertex` + `u32` triangle indices.
pub fn parse_glb(bytes: &[u8]) -> Result<(Vec<MeshVertex>, Vec<u32>), String> {
    if bytes.len() < 20 || &bytes[0..4] != b"glTF" {
        return Err("not a valid GLB file".to_string());
    }
    let version = read_u32_le(bytes, 4)?;
    if version != 2 {
        return Err(format!("unsupported glTF version {version}"));
    }
    let mut off = 12usize;
    let mut json_chunk: Option<&[u8]> = None;
    let mut bin_chunk: Option<&[u8]> = None;
    while off + 8 <= bytes.len() {
        let clen = read_u32_le(bytes, off)? as usize;
        let ctype = read_u32_le(bytes, off + 4)?;
        off += 8;
        let chunk = bytes
            .get(off..off + clen)
            .ok_or_else(|| "truncated GLB chunk".to_string())?;
        match ctype {
            0x4E4F534A => json_chunk = Some(chunk), // "JSON"
            0x004E4942 => bin_chunk = Some(chunk),  // "BIN\0"
            _ => {}
        }
        off += clen;
    }
    let json_bytes = json_chunk.ok_or_else(|| "missing JSON chunk".to_string())?;
    let bin = bin_chunk.ok_or_else(|| "missing BIN chunk".to_string())?;
    let root: GltfRoot =
        serde_json::from_slice(json_bytes).map_err(|e| format!("glTF JSON parse: {e}"))?;

    let mut verts: Vec<MeshVertex> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    for mesh in &root.meshes {
        for prim in &mesh.primitives {
            let Some(&pos_acc) = prim.attributes.get("POSITION") else {
                continue;
            };
            let positions = read_vec3_accessor(&root, bin, pos_acc)?;
            let normals = match prim.attributes.get("NORMAL") {
                Some(&n_acc) => read_vec3_accessor(&root, bin, n_acc)?,
                None => vec![[0.0, 1.0, 0.0]; positions.len()],
            };
            let uvs = match prim.attributes.get("TEXCOORD_0") {
                Some(&uv_acc) => read_vec2_accessor(&root, bin, uv_acc)?,
                None => positions
                    .iter()
                    .zip(normals.iter())
                    .map(|(&p, &n)| box_project_uv(p, n))
                    .collect(),
            };
            if uvs.len() != positions.len() {
                return Err("TEXCOORD_0 and POSITION counts differ".to_string());
            }
            let mat = prim
                .material
                .and_then(|i| root.materials.get(i));
            let pbr = mat.and_then(|m| m.pbr.as_ref());
            let base_color = pbr
                .and_then(|p| p.base_color_factor)
                .map(|c| [c[0].powf(1.45), c[1].powf(1.45), c[2].powf(1.45)])
                .unwrap_or([0.65, 0.65, 0.65]);
            let metallic = pbr.and_then(|p| p.metallic_factor).unwrap_or(0.0);
            let roughness = pbr.and_then(|p| p.roughness_factor).unwrap_or(0.5);
            let em_fac = mat
                .and_then(|m| m.emissive_factor)
                .unwrap_or([0.0, 0.0, 0.0]);
            let em_max = em_fac[0].max(em_fac[1]).max(em_fac[2]);
            let em_strength = if em_max > 0.01 {
                mat.and_then(|m| m.extensions.as_ref())
                    .and_then(|e| e.emissive_strength.as_ref())
                    .and_then(|s| s.strength)
                    .unwrap_or(1.0)
            } else {
                0.0
            };
            // Emissive parts carry their emission RGB as vertex color so
            // `i.color * i.emissive` in entity.wgsl produces vivid HDR bloom.
            let vert_col = if em_strength > 0.0 { em_fac } else { base_color };
            // `BotBody` stays tintable, while all other materials lock their
            // authored color. The high bit marks packed Blender PBR data; the
            // low two bits hold fixed-color and seven-bit metallic factors.
            let tintable = mat.is_some_and(|m| m.name == "BotBody");
            let is_fixed_color = !tintable;
            let m = (metallic.clamp(0.0, 1.0) * 127.0).round() as u32;
            let r = (roughness.clamp(0.04, 1.0) * 127.0).round() as u32;
            let fixed = u32::from(is_fixed_color);
            let aux = (32768u32 | (r << 8) | (m << 1) | fixed) as f32;

            let base_v = verts.len() as u32;
            for ((p, n), uv) in positions.iter().zip(normals.iter()).zip(uvs.iter()) {
                let nrm = Vec3::from(*n).normalize_or(Vec3::Y).to_array();
                verts.push(MeshVertex {
                    pos: *p,
                    color: vert_col,
                    normal: nrm,
                    emissive: em_strength,
                    aux,
                    uv: *uv,
                });
            }
            if let Some(idx_acc) = prim.indices {
                let prim_idx = read_indices_accessor(&root, bin, idx_acc)?;
                indices.extend(prim_idx.into_iter().map(|i| base_v + i));
            } else {
                for i in 0..positions.len() as u32 {
                    indices.push(base_v + i);
                }
            }
        }
    }
    if verts.is_empty() || indices.is_empty() {
        return Err("GLB contained no renderable geometry".to_string());
    }
    Ok((verts, indices))
}

fn resolve_models_dir() -> Option<PathBuf> {
    let cwd = Path::new("assets/models");
    if cwd.is_dir() {
        return Some(cwd.to_path_buf());
    }
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/models");
    if manifest.is_dir() {
        return Some(manifest);
    }
    None
}

// --------------------------------------------------------- GPU library

#[derive(Clone, Copy, Debug)]
pub struct ModelSlice {
    pub first_index: u32,
    pub index_count: u32,
}

pub struct ModelLibrary {
    pub vbuf: wgpu::Buffer,
    pub ibuf: wgpu::Buffer,
    pub inst_buf: wgpu::Buffer,
    pub slices: [Option<ModelSlice>; 28],
}

impl ModelLibrary {
    /// Load all Blender `.glb` assets from `assets/models/` into one merged
    /// GPU vertex/index buffer pair. Returns `None` if no models are present.
    pub fn load(device: &wgpu::Device) -> Option<Self> {
        let dir = resolve_models_dir()?;
        let mut all_verts: Vec<MeshVertex> = Vec::new();
        let mut all_indices: Vec<u32> = Vec::new();
        let mut slices: [Option<ModelSlice>; 28] = [None; 28];
        let mut loaded_count = 0usize;

        for id in ModelId::ALL {
            let path = dir.join(id.filename());
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            match parse_glb(&bytes) {
                Ok((verts, indices)) => {
                    let base_v = all_verts.len() as u32;
                    let first_index = all_indices.len() as u32;
                    let index_count = indices.len() as u32;
                    all_verts.extend(verts);
                    all_indices.extend(indices.into_iter().map(|i| base_v + i));
                    slices[id as usize] = Some(ModelSlice {
                        first_index,
                        index_count,
                    });
                    loaded_count += 1;
                }
                Err(e) => eprintln!("[models] failed to parse {}: {e}", path.display()),
            }
        }
        if loaded_count == 0 {
            return None;
        }
        println!(
            "[models] loaded {loaded_count}/{} Blender .glb assets ({} verts, {} tris) from {}",
            ModelId::ALL.len(),
            all_verts.len(),
            all_indices.len() / 3,
            dir.display()
        );
        let vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("models-vb"),
            contents: cast_slice(&all_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let ibuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("models-ib"),
            contents: cast_slice(&all_indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let inst_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("models-inst"),
            size: (MAX_MODEL_INSTANCES * std::mem::size_of::<super::entities::EInst>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Some(Self {
            vbuf,
            ibuf,
            inst_buf,
            slices,
        })
    }

    pub fn has(&self, id: ModelId) -> bool {
        self.slices[id as usize].is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_library_decodes_nonzero_blender_pbr_values() {
        let dir = resolve_models_dir().expect("assets/models directory must exist");
        let mut found_metal = false;
        let mut found_roughness = false;
        for id in ModelId::ALL {
            let bytes = std::fs::read(dir.join(id.filename())).expect("model must exist");
            let (verts, _) = parse_glb(&bytes).expect("model must parse");
            for vertex in verts {
                assert!(vertex.aux >= 32768.0, "Blender vertex lacks PBR packing");
                let packed = vertex.aux as u32;
                let metallic = ((packed >> 1u32) & 127u32) as f32 / 127.0;
                let roughness = ((packed >> 8u32) & 127u32) as f32 / 127.0;
                found_metal |= metallic > 0.0;
                found_roughness |= roughness > 0.0;
            }
        }
        assert!(found_metal, "no non-zero metallic factors decoded");
        assert!(found_roughness, "no non-zero roughness factors decoded");
    }

    #[test]
    fn drop_pod_pad_has_grounded_nonzero_geometry() {
        assert_eq!(ModelId::ALL.len(), 28);
        let path = resolve_models_dir().expect("assets/models directory must exist")
            .join(ModelId::DropPodPad.filename());
        let bytes = std::fs::read(path).expect("drop_pod_pad.glb must exist");
        let (verts, indices) = parse_glb(&bytes).expect("drop_pod_pad.glb must parse");
        assert!(!verts.is_empty() && !indices.is_empty());
        assert!(verts.iter().any(|v| v.pos[1].abs() < 0.0001));
    }

    #[test]
    fn starship_pad_has_grounded_nonzero_geometry() {
        assert_eq!(ModelId::ALL.len(), 28);
        let path = resolve_models_dir().expect("assets/models directory must exist")
            .join(ModelId::StarshipPad.filename());
        let bytes = std::fs::read(path).expect("starship_pad.glb must exist");
        let (verts, indices) = parse_glb(&bytes).expect("starship_pad.glb must parse");
        assert!(!verts.is_empty() && !indices.is_empty());
        assert!(verts.iter().any(|v| v.pos[1].abs() < 0.0001));
    }

    #[test]
    fn shepherd_asteroid_loads_cleanly() {
        assert_eq!(ModelId::ALL.len(), 28);
        let path = resolve_models_dir().expect("assets/models directory must exist")
            .join(ModelId::ShepherdAsteroid.filename());
        let bytes = std::fs::read(path).expect("asteroid_rock.glb must exist");
        let (verts, indices) = parse_glb(&bytes).expect("asteroid_rock.glb must parse");
        assert!(!verts.is_empty() && !indices.is_empty());
        assert!(verts.iter().all(|v| v.pos[1] >= -0.0001));
    }

    #[test]
    fn orbital_station_loads_cleanly_with_grounded_centrifuge_geometry() {
        assert_eq!(ModelId::ALL.len(), 28);
        assert_eq!(ModelId::OrbitalStation.filename(), "orbital_station.glb");
        let path = resolve_models_dir().expect("assets/models directory must exist")
            .join(ModelId::OrbitalStation.filename());
        let bytes = std::fs::read(path).expect("orbital_station.glb must exist");
        let (verts, indices) = parse_glb(&bytes).expect("orbital_station.glb must parse");
        assert!(!verts.is_empty() && !indices.is_empty());
        assert!(verts.iter().any(|v| v.pos[1].abs() < 0.0001));
    }

    #[test]
    fn all_blender_glb_models_parse_cleanly_with_valid_geometry() {
        assert_eq!(ModelId::ALL.len(), 28);
        let dir = resolve_models_dir().expect("assets/models directory must exist");
        for id in ModelId::ALL {
            let path = dir.join(id.filename());
            let bytes = std::fs::read(&path)
                .unwrap_or_else(|e| panic!("missing {}: {e}", path.display()));
            let (verts, indices) = parse_glb(&bytes)
                .unwrap_or_else(|e| panic!("parse_glb {} failed: {e}", id.filename()));
            assert!(!verts.is_empty(), "{} has no vertices", id.filename());
            assert_eq!(indices.len() % 3, 0, "{} partial triangles", id.filename());
            assert!(
                indices.iter().all(|&i| (i as usize) < verts.len()),
                "{} index overflow",
                id.filename()
            );
            for v in &verts {
                assert!(
                    v.pos.iter().all(|f| f.is_finite())
                        && v.normal.iter().all(|f| f.is_finite())
                        && v.color.iter().all(|f| f.is_finite())
                        && v.uv.iter().all(|f| f.is_finite()),
                    "{} has non-finite vertex attributes",
                    id.filename()
                );
            }
        }
    }
}
