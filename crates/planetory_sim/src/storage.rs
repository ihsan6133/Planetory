//! Sparse delta-chunk binary persistence using `rkyv` 0.8 zero-copy archive format + `zstd` 0.14 compression.
//!
//! Unexplored or unmodified chunks never produce files on disk (zero storage overhead).

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use rkyv::{Archive, Deserialize, Serialize, rancor::Error as RkyvError};

use crate::error::SimError;
use crate::items::InventorySlot;
use crate::math::{ChunkId, PlanetConfig};

/// Concrete foundation pad recorded inside a chunk delta.
#[derive(Archive, Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
pub struct FoundationRecord {
    pub dir: [f64; 3],
    pub yaw: f32,
    pub radius: f32,
}

/// Sparse per-chunk modification delta layered atop deterministic seed worldgen.
#[derive(Archive, Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct ChunkDelta {
    pub chunk_id: ChunkId,
    /// Indices of procedurally generated trees cleared by the player or machines.
    pub cleared_trees: Vec<u16>,
    /// Extracted ore amounts per `(vein_id, extracted_total)`.
    pub vein_depletions: Vec<(u32, u32)>,
    /// Concrete foundations placed in this chunk.
    pub foundations: Vec<FoundationRecord>,
    /// Accumulated industrial pollution scarring (`0.0..=1.0`).
    pub pollution_scar: f32,
    /// Accumulated coastal/river industrial water discoloration (`0.0..=1.0`).
    pub water_discoloration: f32,
    /// Native settlement aggro/damage delta when applicable.
    pub settlement_aggro: f32,
}

impl ChunkDelta {
    /// Creates an empty delta for `chunk_id`.
    #[must_use]
    pub fn empty(chunk_id: ChunkId) -> Self {
        Self {
            chunk_id,
            cleared_trees: Vec::new(),
            vein_depletions: Vec::new(),
            foundations: Vec::new(),
            pollution_scar: 0.0,
            water_discoloration: 0.0,
            settlement_aggro: 0.0,
        }
    }

    /// Returns `true` when no modifications exist; empty chunks are omitted from disk saves.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cleared_trees.is_empty()
            && self.vein_depletions.is_empty()
            && self.foundations.is_empty()
            && self.pollution_scar <= 1e-4
            && self.water_discoloration <= 1e-4
            && self.settlement_aggro <= 1e-4
    }

    /// Marks a procedural tree index as cleared.
    pub fn clear_tree(&mut self, tree_index: u16) {
        if !self.cleared_trees.contains(&tree_index) {
            self.cleared_trees.push(tree_index);
        }
    }

    /// Records extraction from `vein_id`.
    pub fn record_extraction(&mut self, vein_id: u32, amount: u32) {
        if let Some((_, total)) = self
            .vein_depletions
            .iter_mut()
            .find(|(id, _)| *id == vein_id)
        {
            *total = total.saturating_add(amount);
        } else {
            self.vein_depletions.push((vein_id, amount));
        }
    }

    /// Returns how much ore has been depleted from `vein_id`.
    #[must_use]
    pub fn depleted_amount(&self, vein_id: u32) -> u32 {
        self.vein_depletions
            .iter()
            .find(|(id, _)| *id == vein_id)
            .map_or(0, |&(_, amt)| amt)
    }
}

/// Top-level world save header storing global seed, player state, and save statistics.
#[derive(Archive, Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct WorldSaveHeader {
    pub format_version: u32,
    pub planet: PlanetConfig,
    pub sim_tick: u64,
    pub player_dir: [f64; 3],
    pub player_hp: f32,
    pub player_slots: Vec<InventorySlot>,
    pub satellites_launched: u32,
}

/// Metrics returned after persisting a sparse world save.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SaveStats {
    pub modified_chunks_written: usize,
    pub total_compressed_bytes: usize,
}

/// Serializes and zstd-compresses a `ChunkDelta` into compact bytes.
pub fn encode_chunk_delta(delta: &ChunkDelta, zstd_level: i32) -> Result<Vec<u8>, SimError> {
    let raw =
        rkyv::to_bytes::<RkyvError>(delta).map_err(|e| SimError::Serialization(e.to_string()))?;
    zstd::encode_all(raw.as_slice(), zstd_level).map_err(|e| SimError::Compression(e.to_string()))
}

/// Decompresses and validates (`bytecheck`) a `ChunkDelta` from zstd-compressed `rkyv` bytes.
pub fn decode_chunk_delta(compressed: &[u8]) -> Result<ChunkDelta, SimError> {
    let raw = zstd::decode_all(compressed).map_err(|e| SimError::Compression(e.to_string()))?;
    rkyv::from_bytes::<ChunkDelta, RkyvError>(&raw)
        .map_err(|e| SimError::Serialization(e.to_string()))
}

/// Serializes and zstd-compresses a `WorldSaveHeader`.
pub fn encode_world_header(header: &WorldSaveHeader, zstd_level: i32) -> Result<Vec<u8>, SimError> {
    let raw =
        rkyv::to_bytes::<RkyvError>(header).map_err(|e| SimError::Serialization(e.to_string()))?;
    zstd::encode_all(raw.as_slice(), zstd_level).map_err(|e| SimError::Compression(e.to_string()))
}

/// Decompresses and validates a `WorldSaveHeader`.
pub fn decode_world_header(compressed: &[u8]) -> Result<WorldSaveHeader, SimError> {
    let raw = zstd::decode_all(compressed).map_err(|e| SimError::Compression(e.to_string()))?;
    rkyv::from_bytes::<WorldSaveHeader, RkyvError>(&raw)
        .map_err(|e| SimError::Serialization(e.to_string()))
}

fn chunk_filename(id: ChunkId) -> String {
    format!("f{}_{:02}_{:02}.plchunk", id.face, id.ix, id.iy)
}

/// Saves world metadata and **only non-empty** chunk deltas to `save_dir`.
pub fn save_world_sparse(
    save_dir: &Path,
    header: &WorldSaveHeader,
    deltas: &HashMap<ChunkId, ChunkDelta>,
) -> Result<SaveStats, SimError> {
    let chunks_dir = save_dir.join("chunks");
    fs::create_dir_all(&chunks_dir)?;

    let header_bytes = encode_world_header(header, 3)?;
    fs::write(save_dir.join("world_meta.plsave"), &header_bytes)?;

    let mut written = 0usize;
    let mut total_bytes = header_bytes.len();
    let mut active_files = HashMap::new();

    for (&cid, delta) in deltas {
        if delta.is_empty() {
            continue;
        }
        let name = chunk_filename(cid);
        let encoded = encode_chunk_delta(delta, 3)?;
        total_bytes += encoded.len();
        fs::write(chunks_dir.join(&name), encoded)?;
        active_files.insert(name, ());
        written += 1;
    }

    // Prune chunk files whose delta reverted to empty.
    for entry in fs::read_dir(&chunks_dir)? {
        let entry = entry?;
        if let Some(name) = entry.file_name().to_str()
            && name.ends_with(".plchunk")
            && !active_files.contains_key(name)
        {
            fs::remove_file(entry.path())?;
        }
    }

    Ok(SaveStats {
        modified_chunks_written: written,
        total_compressed_bytes: total_bytes,
    })
}

/// Loads world metadata and all persisted sparse `ChunkDelta` records from `save_dir`.
pub fn load_world_sparse(
    save_dir: &Path,
) -> Result<(WorldSaveHeader, HashMap<ChunkId, ChunkDelta>), SimError> {
    let meta_bytes = fs::read(save_dir.join("world_meta.plsave"))?;
    let header = decode_world_header(&meta_bytes)?;

    let chunks_dir = save_dir.join("chunks");
    let mut deltas = HashMap::new();
    if chunks_dir.exists() {
        for entry in fs::read_dir(chunks_dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) == Some("plchunk") {
                let bytes = fs::read(path)?;
                let delta = decode_chunk_delta(&bytes)?;
                if !delta.is_empty() {
                    deltas.insert(delta.chunk_id, delta);
                }
            }
        }
    }
    Ok((header, deltas))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::items::{Inventory, ItemKind};
    use tempfile::TempDir;

    #[test]
    fn sparse_save_skips_unmodified_chunks_and_round_trips_deltas() {
        let dir = TempDir::new().unwrap();
        let mut inv = Inventory::new(4);
        inv.insert(ItemKind::IronPlate, 42);

        let header = WorldSaveHeader {
            format_version: 1,
            planet: PlanetConfig::default(),
            sim_tick: 12_345,
            player_dir: [1.0, 0.0, 0.0],
            player_hp: 95.0,
            player_slots: inv.slots,
            satellites_launched: 2,
        };

        let mut deltas = HashMap::new();
        let c_empty = ChunkId {
            face: 0,
            ix: 0,
            iy: 0,
        };
        deltas.insert(c_empty, ChunkDelta::empty(c_empty));

        let c_mod = ChunkId {
            face: 2,
            ix: 5,
            iy: 7,
        };
        let mut mod_delta = ChunkDelta::empty(c_mod);
        mod_delta.clear_tree(3);
        mod_delta.clear_tree(9);
        mod_delta.record_extraction(777, 150);
        mod_delta.foundations.push(FoundationRecord {
            dir: [0.0, 1.0, 0.0],
            yaw: 0.5,
            radius: 6.0,
        });
        mod_delta.pollution_scar = 0.65;
        mod_delta.water_discoloration = 0.3;
        deltas.insert(c_mod, mod_delta.clone());

        let stats = save_world_sparse(dir.path(), &header, &deltas).unwrap();
        assert_eq!(stats.modified_chunks_written, 1);
        assert!(
            dir.path()
                .join("chunks")
                .join(chunk_filename(c_mod))
                .exists()
        );
        assert!(
            !dir.path()
                .join("chunks")
                .join(chunk_filename(c_empty))
                .exists()
        );

        let (loaded_header, loaded_deltas) = load_world_sparse(dir.path()).unwrap();
        assert_eq!(loaded_header, header);
        assert_eq!(loaded_deltas.len(), 1);
        assert_eq!(loaded_deltas.get(&c_mod), Some(&mod_delta));
    }

    #[test]
    fn corrupt_chunk_bytes_return_typed_error_instead_of_panicking() {
        let err = decode_chunk_delta(b"not-valid-zstd-payload").unwrap_err();
        assert!(matches!(err, SimError::Compression(_)));
    }
}
