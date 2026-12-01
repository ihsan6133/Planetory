# Planetory Engineering Guidelines (`AGENTS.md`)

Planetory is a production-grade 3D first-person factory-building, logistics, and orbital-mechanics game built with **Rust**, **Bevy 0.18**, **`bevy_egui` 0.39**, **`rkyv` 0.8**, and **`zstd` 0.14**.

## Architectural Principles

1. **Decoupled Simulation & Rendering**
   - `crates/planetory_sim` owns all pure deterministic simulation logic: spherical/floating-origin math (`f64`), procedural world generation, sparse delta-chunk serialization (`rkyv` + `zstd`), free-form surface placement and splines, factory graphs (belts, inserters, power, trains, cargo ships), inventory/crafting, native sensory aggro/raids, and Newtonian/Keplerian orbital mechanics.
   - `planetory_sim` must **never** depend on `bevy_render`, windowing, or GPU crates so it compiles and tests fast headlessly.
   - High-count factory items, belt slots, and power networks live in contiguous vectors/arenas in `planetory_sim` rather than spawning one ECS entity per item on a belt.

2. **Spherical & Floating-Origin Discipline**
   - Store planetary macro positions (buildings, ships, trains, rockets, settlements, player world coordinates) in `glam::DVec3` (`f64`).
   - Convert to Bevy `Transform` (`Vec3` / `f32`) strictly relative to `FloatingOrigin` (`(world_pos - origin).as_vec3()`).
   - Align surface-placed objects to the local gravity normal (`pos.normalize()`) using surface-tangent frames; never assume a flat Y-up ground plane.

3. **Deterministic Worldgen & Sparse Storage**
   - Terrain, biomes, mineral veins, forests, and untouched settlements are generated deterministically from `(master_seed, DVec3_unit_dir)`.
   - Never persist unmodified chunks to disk. Only store `ChunkDelta` records (cleared trees, concrete foundations, buildings, vein depletion, scars, settlement state) compressed via `rkyv` + `zstd`.

4. **LOD Rendering & Tick-Rate Scaling**
   - Use Bevy `VisibilityRange` for close/mid/orbital LOD transitions and instanced/batched visual updates.
   - Scale simulation tick frequency by distance from the active player/camera (full fidelity nearby, stepped/aggregated at continental distance).

5. **Code Quality & Testing Standards**
   - Keep functions focused, shallow-nested, and free of duplicated logic.
   - Avoid `unwrap()`/`expect()` in runtime paths; propagate typed errors (`thiserror`) or handle invalid states gracefully.
   - Every new simulation rule, math transform, serialization format, or ECS system change must include targeted unit or headless integration tests.
   - Before committing, run `cargo test --workspace` and `cargo clippy --workspace --all-targets`.

## Workspace Skills

Specialized development runbooks live in `.agents/skills/`:
- `planetory-sim-testing`: How to structure, run, and validate deterministic simulation and serialization unit tests.
- `planetory-bevy-ecs`: Bevy 0.18 + `bevy_egui` 0.39 conventions (Messages vs Events, `Mesh3d`/`VisibilityRange`, floating origin, custom shaders).
- `planetory-git-review`: Pre-commit code review checklist, clippy verification, and git push workflow.
