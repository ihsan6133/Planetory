# Planetory

A 3D first-person spherical factory-building, logistics, and orbital-mechanics game built in **Rust** with **Bevy 0.18**, **`bevy_egui` 0.39**, **`rkyv` 0.8**, and **`zstd` 0.14**.

## Architecture

- **`crates/planetory_sim`**: Pure deterministic headless simulation core (`glam` `f64`, `noise`, `rkyv`, `zstd`, `thiserror`) with zero GPU/window dependencies:
  - **Spherical & Floating-Origin Math**: `f64` planetary coordinates, gravity-normal surface tangent frames, cube-sphere chunk mapping, and automatic floating-origin re-centering.
  - **Deterministic Seed Worldgen**: Seamless 3D spherical simplex noise generating continents, oceans, winding rivers, biomes, forests, mineral veins, and native humanoid settlements.
  - **Sparse Delta-Chunk Storage**: Unmodified chunks occupy zero disk space; modified chunks persist deltas (cleared trees, concrete foundations, vein depletion, pollution/water scars) serialized with `rkyv` + `zstd`.
  - **Free-Form Placement & Splines**: Gridless normal-aligned building placement with optional smart-snapping alignment guides, concrete foundations, and geodesic surface splines for conveyors and rails.
  - **Contiguous Factory & Global Logistics**: Arena-simulated miners, smelters, assemblers, coal/solar power grids, backpressured conveyor lanes, inserters, rail trains, oceanic cargo ships, and distance-based tick-rate scaling (`Near`/`Mid`/`Far`).
  - **Native Sensory Aggro & Raids**: Procedural settlements track industrial noise and drifting pollution, launching mixed squads armed with knives, spears, and bows defended by automated gun turrets.
  - **True `f64` Orbital Mechanics**: RK4-integrated inverse-square gravity, exponential atmospheric drag, gravity-turn rocket launches, real Keplerian telemetry, and orbital satellite networks.
- **`src/` & `src/game/shaders/`**: Bevy 0.18 client integration with embedded WGSL shaders (`planet_surface.wgsl`, `atmosphere.wgsl`, `ocean_water.wgsl`, `belt_flow.wgsl`), 3-tier `VisibilityRange` LODs, night-side amber smelter lights, and dense Factorio-inspired `bevy_egui` HUD/inventory/crafting/orbital UI.

## Controls

- `WASD` / `Shift` / `Space`: Walk across spherical surface, sprint, jetpack boost
- `Right-Mouse Drag` or `M`: Rotate camera look | `Scroll Wheel`: Zoom seamlessly from surface to orbit
- `1..9`: Select hotbar slot | `R`: Rotate placement | `G`: Toggle smart alignment snapping
- `Left Click`: Harvest/attack or place structure / spline endpoint
- `E`: Inspect building or Rocket Launch Complex
- `Tab` / `I`: Inventory grid & crafting tree | `L`: Logistics, aggro & orbital dashboard
- `V`: Toggle Rocket Follow Camera | `F5` / `F9`: Sparse save / load | `F1`: Controls overlay

## Build & Test

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo run --bin planetory
```
