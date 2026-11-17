# spatial-mesh-asset

Shared polygon-mesh interchange for Blockflow producers and ROZT consumers.
The crate deliberately separates three concerns:

- `DecodedIndexedMesh` and the strict deterministic GLB codec describe geometry;
- `MeshAssetRef` pins immutable bytes to a SHA-256 revision and places them in
  the image's physical coordinate space;
- `MeshObject` carries a stable identity and typed-by-convention scientific
  properties, without viewer selection, review history, or rendering state.

The canonical dataset-local layout is:

```text
annotations/meshes/assets/<sha256>.glb
annotations/meshes/objects/<object-id>.json
```

Assets are immutable and content addressed. Object records are published only
after their asset, so a reader never observes a record pointing at geometry
that has not been committed. `LocalMeshStore` implements same-directory atomic
publication. S3 and other object stores should implement `MeshReadStore` and
`MeshWriteStore`; `put_immutable` must be idempotent and must never replace
different bytes at an existing key.

The accepted GLB profile is intentionally small: one embedded buffer, one
identity node, one indexed triangle primitive, float32 positions and optional
normals, and uint16/uint32 indices. Placement belongs to `MeshAssetRef`, not a
glTF node. This keeps validation bounded and makes the content hash independent
of where an object is displayed.
