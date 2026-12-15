# Proxicord — Insertion, Deletion and Update Capabilities

## Summary table

| Operation | Rust | Python | Node.js | C ABI | Persisted | Status |
|---|---|---|---|---|---|---|
| Bulk build (initial index) | Y | N | N | N | Y (save_index) | PUBLIC STABLE (Rust) |
| Single-vector insert | Y (add_vectors) | N | N | N | Via save_index | Rust only |
| Batch insert | Y (add_vectors, add_vectors_with_ids) | N | N | N | Via save_index | Rust only |
| Vector deletion (hard purge) | Y (remove_vectors) | N | N | N | Via .tomb sidecar | Rust only |
| Upsert | N | N | N | N | N | UNSUPPORTED |
| Index rebuild | Y (rebuild by build) | N | N | N | Y | Rust only |
| Index compaction | N | N | N | N | N | UNSUPPORTED |
| Concurrent read + write | Partial (RwLock) | N | N | N | N | Rust only |
| Crash recovery for mutations | N | N | N | N | N | UNSUPPORTED |

## Details

### Shadow buffer (add_vectors)

- `add_vectors` / `add_vectors_with_ids` append to an in-memory shadow
  buffer. They do not modify the on-disk index until `merge_shadow` and
  `save_index`.
- Shadow vectors are searchable immediately after add (merged into search).
- `shadow_len()` reports the pending count.

### Hard purge (remove_vectors)

- Marks IDs as deleted (tombstones). Deleted IDs never surface in search or
  exact search.
- Tombstones persist via the `.tomb` sidecar on `save_index`.
- Deleting a non-existent ID is a no-op.

### merge_shadow

- Merges shadow vectors into the main index. Shadow buffer becomes empty.

### Persistence of mutations

- Call `save_index` to write the index plus the `.tomb` sidecar.
- On `load_index`, tombstones are restored automatically.

### Published bindings

Python and Node.js expose only `open`/`open_verified`/`search`/`search_batch`/
`search_text`/`close`. There is no mutation API. To update an index, rebuild
it in Rust and redistribute the `.index` file.
