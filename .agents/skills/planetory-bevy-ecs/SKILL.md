---
name: planetory-bevy-ecs
description: >-
  Conventions for Bevy 0.18, bevy_egui 0.39, custom WGSL shaders, VisibilityRange LODs,
  and floating-origin rendering in Planetory. Use when adding Bevy systems, materials, UI panels, or 3D meshes.
---

# Planetory Bevy 0.18 & Rendering Conventions

## Bevy 0.18 API Rules

1. **Messages vs Observer Events**: Use `#[derive(Message)]`, `MessageReader<T>`, and `MessageWriter<T>` for frame-buffered game events (building placement, mining, rocket launch, damage). Reserve `Event` for Bevy observer triggers.
2. **`bevy_egui` 0.39**: Schedule UI drawing systems in `EguiPrimaryContextPass` using `mut contexts: EguiContexts` and `let ctx = contexts.ctx_mut()?;`.
3. **Visibility & LODs**: Import visibility primitives from `bevy::camera::visibility::{Visibility, VisibilityRange}` and attach `VisibilityRange` to building LOD children (close detail vs mid silhouette vs orbital marker).
4. **Floating-Origin Transforms**: Never set world-scale coordinates (`> 2000m`) directly into `Transform::translation`. Always compute `(world_pos64 - floating_origin.pos).as_vec3()`.
5. **Custom Shaders**: Keep WGSL shaders in `assets/shaders/` (or embedded asset strings/files) and ensure uniform structs implement `ShaderType` cleanly via `AsBindGroup`.

## Verification

1. Compile binary and check shaders/UI imports:
   `cargo check --workspace --all-targets`
2. Run headless ECS tests:
   `cargo test --workspace`
