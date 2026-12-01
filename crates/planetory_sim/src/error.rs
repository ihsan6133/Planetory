//! Typed errors for the Planetory simulation crate.

use thiserror::Error;

/// Errors returned by simulation operations, placement, crafting, and persistence.
#[derive(Debug, Error)]
pub enum SimError {
    /// Building or spline placement violates terrain or spacing constraints.
    #[error("invalid placement: {0}")]
    InvalidPlacement(String),

    /// Inventory lacks space to accept the requested item stack.
    #[error("inventory is full")]
    InventoryFull,

    /// Inventory lacks required items or ingredients for an operation.
    #[error("insufficient items: need {required}x {item}")]
    InsufficientItems {
        /// Human-readable item identifier.
        item: &'static str,
        /// Quantity required.
        required: u32,
    },

    /// Recipe identifier was not found or is incompatible with the target machine.
    #[error("invalid or incompatible recipe")]
    InvalidRecipe,

    /// Referenced simulation entity (building, belt, rocket, etc.) does not exist.
    #[error("unknown entity id {0}")]
    UnknownEntity(u32),

    /// Chunk coordinate falls outside valid cube-sphere bounds.
    #[error("chunk out of bounds: face={face} ix={ix} iy={iy}")]
    ChunkOutOfBounds {
        /// Cube face index (0..6).
        face: u8,
        /// Grid X coordinate on face.
        ix: u16,
        /// Grid Y coordinate on face.
        iy: u16,
    },

    /// Binary serialization/deserialization failure.
    #[error("serialization error: {0}")]
    Serialization(String),

    /// Zstd compression/decompression failure.
    #[error("compression error: {0}")]
    Compression(String),

    /// Underlying filesystem I/O failure.
    #[error("storage I/O error: {0}")]
    Io(#[from] std::io::Error),
}
