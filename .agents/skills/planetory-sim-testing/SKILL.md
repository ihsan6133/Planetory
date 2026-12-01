---
name: planetory-sim-testing
description: >-
  Guidelines and commands for writing and running unit and integration tests
  for the deterministic Planetory simulation crate (`planetory_sim`) and headless Bevy ECS tests.
  Use when implementing simulation mechanics, math, worldgen, serialization, or debugging test failures.
---

# Planetory Simulation & Headless ECS Testing

## Core Principles

1. **Test Determinism & Edge Cases**: Always verify identical outputs from identical seeds, polar/antipodal spherical coordinates, zero-power brownouts, belt backpressure, orbital escape vs circular capture, and sparse save round-trips.
2. **Isolate Simulation from GPU**: Put pure logic tests inside `crates/planetory_sim` so they execute without opening a window or initializing WGPU.
3. **Headless Bevy ECS Tests**: Use `App::new()` with `MinimalPlugins` (plus `StatesPlugin` / `TransformPlugin` as needed) to test ECS system ordering, `FloatingOrigin` re-centering, and player/factory/rocket state transitions.

## Commands

1. Run fast deterministic simulation tests:
   `cargo test -p planetory_sim`
2. Run all workspace unit and integration tests:
   `cargo test --workspace`
3. Check compilation and lints without warnings:
   `cargo clippy --workspace --all-targets -- -D warnings`
