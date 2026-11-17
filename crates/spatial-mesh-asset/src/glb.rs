//! Deterministic codec for a deliberately narrow single-primitive GLB profile.

use serde::Deserialize;
use std::fmt;

const GLB_MAGIC: u32 = 0x4654_6c67;
const JSON_CHUNK: u32 = 0x4e4f_534a;
const BIN_CHUNK: u32 = 0x004e_4942;

#[derive(Clone, Debug, PartialEq)]
pub struct DecodedIndexedMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
}

#[derive(Debug, PartialEq)]
pub enum GlbMeshError {
    InvalidContainer(&'static str),
    InvalidJson(String),
    Unsupported(&'static str),
    InvalidAccessor(&'static str),
    InvalidGeometry(&'static str),
    LimitExceeded(&'static str),
}

impl fmt::Display for GlbMeshError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidContainer(message) => {
                write!(formatter, "invalid GLB container: {message}")
            }
            Self::InvalidJson(message) => write!(formatter, "invalid GLB JSON: {message}"),
            Self::Unsupported(message) => write!(formatter, "unsupported GLB mesh: {message}"),
            Self::InvalidAccessor(message) => write!(formatter, "invalid GLB accessor: {message}"),
            Self::InvalidGeometry(message) => write!(formatter, "invalid GLB geometry: {message}"),
            Self::LimitExceeded(message) => write!(formatter, "GLB mesh limit exceeded: {message}"),
        }
    }
}

impl std::error::Error for GlbMeshError {}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Root {
    asset: Asset,
    buffers: Vec<Buffer>,
    #[serde(default)]
    buffer_views: Vec<BufferView>,
    #[serde(default)]
    accessors: Vec<Accessor>,
    #[serde(default)]
    meshes: Vec<Mesh>,
    #[serde(default)]
    nodes: Vec<Node>,
    #[serde(default)]
    scenes: Vec<Scene>,
    #[serde(default)]
    scene: Option<usize>,
    #[serde(default)]
    extensions_used: Vec<String>,
    #[serde(default)]
    extensions_required: Vec<String>,
    #[serde(default)]
    animations: Vec<serde_json::Value>,
    #[serde(default)]
    skins: Vec<serde_json::Value>,
}

#[derive(Deserialize)]
struct Asset {
    version: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Buffer {
    byte_length: usize,
    #[serde(default)]
    uri: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct BufferView {
    buffer: usize,
    #[serde(default)]
    byte_offset: usize,
    byte_length: usize,
    #[serde(default)]
    byte_stride: Option<usize>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Accessor {
    buffer_view: usize,
    #[serde(default)]
    byte_offset: usize,
    component_type: u32,
    count: usize,
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    normalized: bool,
    #[serde(default)]
    sparse: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct Mesh {
    primitives: Vec<Primitive>,
}

#[derive(Deserialize)]
struct Node {
    #[serde(default)]
    mesh: Option<usize>,
    #[serde(default)]
    children: Vec<usize>,
    #[serde(default)]
    matrix: Option<[f32; 16]>,
    #[serde(default)]
    translation: Option<[f32; 3]>,
    #[serde(default)]
    rotation: Option<[f32; 4]>,
    #[serde(default)]
    scale: Option<[f32; 3]>,
    #[serde(default)]
    skin: Option<usize>,
    #[serde(default)]
    camera: Option<usize>,
}

#[derive(Deserialize)]
struct Scene {
    #[serde(default)]
    nodes: Vec<usize>,
}

#[derive(Deserialize)]
struct Primitive {
    attributes: std::collections::BTreeMap<String, usize>,
    indices: usize,
    #[serde(default = "triangle_mode")]
    mode: u32,
    #[serde(default)]
    targets: Vec<serde_json::Value>,
    #[serde(default)]
    extensions: std::collections::BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    material: Option<usize>,
}

const fn triangle_mode() -> u32 {
    4
}

pub fn decode_single_mesh_glb(
    bytes: &[u8],
    max_vertices: usize,
    max_triangles: usize,
) -> Result<DecodedIndexedMesh, GlbMeshError> {
    let word = |offset: usize| {
        bytes
            .get(offset..offset + 4)
            .and_then(|value| value.try_into().ok())
            .map(u32::from_le_bytes)
            .ok_or(GlbMeshError::InvalidContainer("truncated header"))
    };
    if bytes.len() < 20 || word(0)? != GLB_MAGIC || word(4)? != 2 {
        return Err(GlbMeshError::InvalidContainer("expected binary glTF 2.0"));
    }
    if usize::try_from(word(8)?).ok() != Some(bytes.len()) {
        return Err(GlbMeshError::InvalidContainer("declared length mismatch"));
    }
    let json_len = word(12)? as usize;
    if word(16)? != JSON_CHUNK || 20usize.checked_add(json_len).is_none() {
        return Err(GlbMeshError::InvalidContainer("missing JSON chunk"));
    }
    let json_end = 20 + json_len;
    let json = bytes
        .get(20..json_end)
        .ok_or(GlbMeshError::InvalidContainer("truncated JSON chunk"))?;
    let root: Root = serde_json::from_slice(json)
        .map_err(|error| GlbMeshError::InvalidJson(error.to_string()))?;
    let bin_header_end = json_end
        .checked_add(8)
        .ok_or(GlbMeshError::InvalidContainer("chunk offset overflow"))?;
    if bin_header_end > bytes.len() {
        return Err(GlbMeshError::InvalidContainer("missing BIN chunk"));
    }
    let bin_len = word(json_end)? as usize;
    if word(json_end + 4)? != BIN_CHUNK {
        return Err(GlbMeshError::InvalidContainer("second chunk is not BIN"));
    }
    let bin = bytes
        .get(bin_header_end..bin_header_end.saturating_add(bin_len))
        .ok_or(GlbMeshError::InvalidContainer("truncated BIN chunk"))?;
    if bin_header_end + bin_len != bytes.len() {
        return Err(GlbMeshError::InvalidContainer(
            "extra GLB chunks are not admitted",
        ));
    }
    if root.asset.version != "2.0"
        || root.buffers.len() != 1
        || root.buffers[0].uri.is_some()
        || root.buffers[0].byte_length > bin.len()
        || root.meshes.len() != 1
        || root.meshes[0].primitives.len() != 1
    {
        return Err(GlbMeshError::Unsupported(
            "requires one embedded buffer, one mesh and one primitive",
        ));
    }
    if !root.extensions_required.is_empty()
        || !root.extensions_used.is_empty()
        || !root.animations.is_empty()
        || !root.skins.is_empty()
    {
        return Err(GlbMeshError::Unsupported(
            "extensions, animation and skinning are not admitted",
        ));
    }
    if root.nodes.len() != 1
        || root.nodes[0].mesh != Some(0)
        || !root.nodes[0].children.is_empty()
        || root.nodes[0].matrix.is_some()
        || root.nodes[0].translation.is_some()
        || root.nodes[0].rotation.is_some()
        || root.nodes[0].scale.is_some()
        || root.nodes[0].skin.is_some()
        || root.nodes[0].camera.is_some()
        || root.scenes.len() != 1
        || root.scene != Some(0)
        || root.scenes[0].nodes != [0]
    {
        return Err(GlbMeshError::Unsupported(
            "requires one identity mesh node in one default scene; placement belongs to the annotation",
        ));
    }
    let primitive = &root.meshes[0].primitives[0];
    if primitive.mode != 4
        || !primitive.targets.is_empty()
        || !primitive.extensions.is_empty()
        || primitive.material.is_some()
        || primitive
            .attributes
            .keys()
            .any(|attribute| attribute != "POSITION" && attribute != "NORMAL")
    {
        return Err(GlbMeshError::Unsupported(
            "requires an unextended triangle primitive with POSITION and optional NORMAL",
        ));
    }
    let position = *primitive
        .attributes
        .get("POSITION")
        .ok_or(GlbMeshError::InvalidGeometry("POSITION is required"))?;
    let positions = read_vec3_f32(&root, bin, position, max_vertices)?;
    let indices = read_indices(&root, bin, primitive.indices, max_triangles)?;
    if indices.len() % 3 != 0 {
        return Err(GlbMeshError::InvalidGeometry(
            "triangle index count is not divisible by three",
        ));
    }
    let triangles = indices
        .chunks_exact(3)
        .map(|face| [face[0], face[1], face[2]])
        .collect::<Vec<_>>();
    if positions.len() < 3 || triangles.is_empty() {
        return Err(GlbMeshError::InvalidGeometry("mesh is empty"));
    }
    validate_faces(&positions, &triangles)?;
    let normals = if let Some(&normal) = primitive.attributes.get("NORMAL") {
        let normals = read_vec3_f32(&root, bin, normal, max_vertices)?;
        if normals.len() != positions.len() {
            return Err(GlbMeshError::InvalidGeometry(
                "NORMAL and POSITION counts differ",
            ));
        }
        normalize_normals(normals)?
    } else {
        generated_normals(&positions, &triangles)?
    };
    Ok(DecodedIndexedMesh {
        positions,
        normals,
        triangles,
    })
}

/// Encode the canonical mesh profile used by [`decode_single_mesh_glb`].
///
/// The output is byte-for-byte deterministic for the same mesh. Positions and
/// normals are float32 and indices are always uint32, avoiding a second shape-
/// dependent encoding policy in producers.
pub fn encode_single_mesh_glb(mesh: &DecodedIndexedMesh) -> Result<Vec<u8>, GlbMeshError> {
    if mesh.positions.len() > crate::DEFAULT_MAX_VERTICES {
        return Err(GlbMeshError::LimitExceeded("vertex count"));
    }
    if mesh.triangles.len() > crate::DEFAULT_MAX_TRIANGLES {
        return Err(GlbMeshError::LimitExceeded("triangle count"));
    }
    if mesh.positions.len() < 3 || mesh.triangles.is_empty() {
        return Err(GlbMeshError::InvalidGeometry("mesh is empty"));
    }
    if mesh
        .positions
        .iter()
        .flatten()
        .any(|value| !value.is_finite())
    {
        return Err(GlbMeshError::InvalidGeometry("non-finite vector"));
    }
    validate_faces(&mesh.positions, &mesh.triangles)?;
    if mesh.normals.len() != mesh.positions.len() {
        return Err(GlbMeshError::InvalidGeometry(
            "NORMAL and POSITION counts differ",
        ));
    }
    let normals = normalize_normals(mesh.normals.clone())?;

    let mut bin = Vec::new();
    for position in &mesh.positions {
        for component in position {
            bin.extend(component.to_le_bytes());
        }
    }
    let normal_offset = bin.len();
    for normal in &normals {
        for component in normal {
            bin.extend(component.to_le_bytes());
        }
    }
    let index_offset = bin.len();
    for triangle in &mesh.triangles {
        for index in triangle {
            bin.extend(index.to_le_bytes());
        }
    }
    let data_length = bin.len();
    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    let mut json = serde_json::to_vec(&serde_json::json!({
        "accessors": [
            {"bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": mesh.positions.len(), "type": "VEC3"},
            {"bufferView": 1, "byteOffset": 0, "componentType": 5126, "count": normals.len(), "type": "VEC3"},
            {"bufferView": 2, "byteOffset": 0, "componentType": 5125, "count": mesh.triangles.len() * 3, "type": "SCALAR"}
        ],
        "asset": {"generator": "spatial-mesh-asset", "version": "2.0"},
        "bufferViews": [
            {"buffer": 0, "byteLength": normal_offset, "byteOffset": 0, "target": 34962},
            {"buffer": 0, "byteLength": index_offset - normal_offset, "byteOffset": normal_offset, "target": 34962},
            {"buffer": 0, "byteLength": data_length - index_offset, "byteOffset": index_offset, "target": 34963}
        ],
        "buffers": [{"byteLength": data_length}],
        "meshes": [{"primitives": [{"attributes": {"NORMAL": 1, "POSITION": 0}, "indices": 2, "mode": 4}]}],
        "nodes": [{"mesh": 0}],
        "scene": 0,
        "scenes": [{"nodes": [0]}]
    }))
    .map_err(|error| GlbMeshError::InvalidJson(error.to_string()))?;
    while json.len() % 4 != 0 {
        json.push(b' ');
    }
    let total_length = 12usize
        .checked_add(8 + json.len())
        .and_then(|value| value.checked_add(8 + bin.len()))
        .and_then(|value| u32::try_from(value).ok())
        .ok_or(GlbMeshError::LimitExceeded("encoded byte length"))?;
    let json_length = u32::try_from(json.len())
        .map_err(|_| GlbMeshError::LimitExceeded("JSON chunk byte length"))?;
    let bin_length = u32::try_from(bin.len())
        .map_err(|_| GlbMeshError::LimitExceeded("BIN chunk byte length"))?;
    let mut glb = Vec::with_capacity(total_length as usize);
    glb.extend(GLB_MAGIC.to_le_bytes());
    glb.extend(2u32.to_le_bytes());
    glb.extend(total_length.to_le_bytes());
    glb.extend(json_length.to_le_bytes());
    glb.extend(JSON_CHUNK.to_le_bytes());
    glb.extend(json);
    glb.extend(bin_length.to_le_bytes());
    glb.extend(BIN_CHUNK.to_le_bytes());
    glb.extend(bin);
    Ok(glb)
}

fn accessor_bytes<'a>(
    root: &Root,
    bin: &'a [u8],
    index: usize,
    element_bytes: usize,
    kind: &str,
    components: &[u32],
) -> Result<(&'a [u8], usize, usize), GlbMeshError> {
    let accessor = root
        .accessors
        .get(index)
        .ok_or(GlbMeshError::InvalidAccessor(
            "accessor index is out of range",
        ))?;
    if accessor.kind != kind
        || !components.contains(&accessor.component_type)
        || accessor.normalized
        || accessor.sparse.is_some()
    {
        return Err(GlbMeshError::Unsupported("accessor representation"));
    }
    let view = root
        .buffer_views
        .get(accessor.buffer_view)
        .ok_or(GlbMeshError::InvalidAccessor("buffer view is out of range"))?;
    if view.buffer != 0 {
        return Err(GlbMeshError::InvalidAccessor("nonzero buffer index"));
    }
    let stride = view.byte_stride.unwrap_or(element_bytes);
    if stride < element_bytes
        || stride > 252
        || view.byte_stride.is_some_and(|declared| declared % 4 != 0)
    {
        return Err(GlbMeshError::InvalidAccessor("invalid byte stride"));
    }
    let start = view
        .byte_offset
        .checked_add(accessor.byte_offset)
        .ok_or(GlbMeshError::InvalidAccessor("offset overflow"))?;
    let used = accessor
        .count
        .checked_sub(1)
        .unwrap_or(0)
        .checked_mul(stride)
        .and_then(|value| value.checked_add(element_bytes))
        .ok_or(GlbMeshError::InvalidAccessor("byte extent overflow"))?;
    if accessor.count == 0
        || start < view.byte_offset
        || start + used > view.byte_offset + view.byte_length
        || start + used > bin.len()
    {
        return Err(GlbMeshError::InvalidAccessor(
            "accessor exceeds its buffer view",
        ));
    }
    Ok((bin, start, stride))
}

fn read_vec3_f32(
    root: &Root,
    bin: &[u8],
    index: usize,
    limit: usize,
) -> Result<Vec<[f32; 3]>, GlbMeshError> {
    let accessor = root
        .accessors
        .get(index)
        .ok_or(GlbMeshError::InvalidAccessor(
            "vector accessor index is out of range",
        ))?;
    if accessor.count > limit {
        return Err(GlbMeshError::LimitExceeded("vertex count"));
    }
    let (bytes, start, stride) = accessor_bytes(root, bin, index, 12, "VEC3", &[5126])?;
    (0..accessor.count)
        .map(|row| {
            let at = start + row * stride;
            let value = std::array::from_fn(|component| {
                f32::from_le_bytes(
                    bytes[at + component * 4..at + component * 4 + 4]
                        .try_into()
                        .unwrap(),
                )
            });
            value
                .iter()
                .all(|component| component.is_finite())
                .then_some(value)
                .ok_or(GlbMeshError::InvalidGeometry("non-finite vector"))
        })
        .collect()
}

fn read_indices(
    root: &Root,
    bin: &[u8],
    index: usize,
    max_triangles: usize,
) -> Result<Vec<u32>, GlbMeshError> {
    let accessor = root
        .accessors
        .get(index)
        .ok_or(GlbMeshError::InvalidAccessor(
            "index accessor index is out of range",
        ))?;
    if accessor.count > max_triangles.saturating_mul(3) {
        return Err(GlbMeshError::LimitExceeded("triangle count"));
    }
    let component_bytes = match accessor.component_type {
        5123 => 2,
        5125 => 4,
        _ => {
            return Err(GlbMeshError::Unsupported(
                "indices must be uint16 or uint32",
            ))
        }
    };
    let (bytes, start, stride) =
        accessor_bytes(root, bin, index, component_bytes, "SCALAR", &[5123, 5125])?;
    Ok((0..accessor.count)
        .map(|row| {
            let at = start + row * stride;
            if component_bytes == 2 {
                u16::from_le_bytes(bytes[at..at + 2].try_into().unwrap()) as u32
            } else {
                u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
            }
        })
        .collect())
}

fn validate_faces(positions: &[[f32; 3]], triangles: &[[u32; 3]]) -> Result<(), GlbMeshError> {
    for &[a, b, c] in triangles {
        if a == b
            || b == c
            || a == c
            || [a, b, c]
                .into_iter()
                .any(|index| index as usize >= positions.len())
        {
            return Err(GlbMeshError::InvalidGeometry("invalid triangle index"));
        }
        let ab = sub(positions[b as usize], positions[a as usize]);
        let ac = sub(positions[c as usize], positions[a as usize]);
        if length_squared(cross(ab, ac)) <= f32::EPSILON {
            return Err(GlbMeshError::InvalidGeometry("degenerate triangle"));
        }
    }
    Ok(())
}

fn generated_normals(
    positions: &[[f32; 3]],
    triangles: &[[u32; 3]],
) -> Result<Vec<[f32; 3]>, GlbMeshError> {
    let mut normals = vec![[0.0; 3]; positions.len()];
    for &[a, b, c] in triangles {
        let normal = cross(
            sub(positions[b as usize], positions[a as usize]),
            sub(positions[c as usize], positions[a as usize]),
        );
        for index in [a, b, c] {
            for axis in 0..3 {
                normals[index as usize][axis] += normal[axis];
            }
        }
    }
    normalize_normals(normals)
}

fn normalize_normals(mut normals: Vec<[f32; 3]>) -> Result<Vec<[f32; 3]>, GlbMeshError> {
    for normal in &mut normals {
        let length = length_squared(*normal).sqrt();
        if !length.is_finite() || length <= f32::EPSILON {
            return Err(GlbMeshError::InvalidGeometry("zero or non-finite normal"));
        }
        *normal = normal.map(|value| value / length);
    }
    Ok(normals)
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|axis| a[axis] - b[axis])
}
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn length_squared(value: [f32; 3]) -> f32 {
    value.iter().map(|component| component * component).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn triangle_glb() -> Vec<u8> {
        let mut bin = Vec::new();
        for position in [[-1f32, -1., 0.], [1., -1., 0.], [0., 1., 0.]] {
            bin.extend(position.into_iter().flat_map(f32::to_le_bytes));
        }
        bin.extend([0u16, 1, 2].into_iter().flat_map(u16::to_le_bytes));
        let byte_length = bin.len();
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let mut json = serde_json::to_vec(&serde_json::json!({
            "asset":{"version":"2.0"}, "buffers":[{"byteLength":byte_length}],
            "bufferViews":[
                {"buffer":0,"byteOffset":0,"byteLength":36},
                {"buffer":0,"byteOffset":36,"byteLength":6}
            ],
            "accessors":[
                {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},
                {"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}
            ],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1,"mode":4}]}],
            "nodes":[{"mesh":0}], "scenes":[{"nodes":[0]}], "scene":0
        }))
        .unwrap();
        while json.len() % 4 != 0 {
            json.push(b' ');
        }
        let length = 12 + 8 + json.len() + 8 + bin.len();
        let mut glb = Vec::new();
        glb.extend(GLB_MAGIC.to_le_bytes());
        glb.extend(2u32.to_le_bytes());
        glb.extend((length as u32).to_le_bytes());
        glb.extend((json.len() as u32).to_le_bytes());
        glb.extend(JSON_CHUNK.to_le_bytes());
        glb.extend(json);
        glb.extend((bin.len() as u32).to_le_bytes());
        glb.extend(BIN_CHUNK.to_le_bytes());
        glb.extend(bin);
        glb
    }

    #[test]
    fn strict_glb_profile_decodes_indices_and_generates_normals() {
        let mesh = decode_single_mesh_glb(&triangle_glb(), 10, 10).unwrap();
        assert_eq!(mesh.positions.len(), 3);
        assert_eq!(mesh.triangles, [[0, 1, 2]]);
        assert!(mesh
            .normals
            .iter()
            .all(|normal| (length_squared(*normal) - 1.).abs() < 1e-6));
        assert_eq!(
            decode_single_mesh_glb(&triangle_glb(), 2, 10),
            Err(GlbMeshError::LimitExceeded("vertex count"))
        );
        let mut truncated = triangle_glb();
        truncated.pop();
        assert!(matches!(
            decode_single_mesh_glb(&truncated, 10, 10),
            Err(GlbMeshError::InvalidContainer(_))
        ));
    }
}
