# Planetory

We are building Planetory, a 3D first person factory-building and logistics game where the player is on a vast, seamless spherical planet. Think of factorio but 3D. Play progresses from laying down the first smelter to launching rockets into true orbital mechanics. Unlike flat, grid-locked factory games, the player can circumnavigate the entire globe, build free-form industrial networks across land and sea, and contend with native settlements reacting to the noise and pollution of expansion.

## Dev Workflow

* Ask questions only when absolutely necessary - work autonomously
* IMRORTANT! DO NOT look outside of working directory or use other code on my computer as reference
* Testing is of the utmost importance - use lots of unit tests (any framework, simple is good), run automated testing
* Do things properly, this is production-grade and not a simple hack project
* Create AGENTS.md and relevant skills to support development, and contain concrete development guidelines
* Create git repository, commit and push to this [repo](https://github.com/ihsan6133/Planetory.git). IMPORTANT: do a code review before committing, and make sure all changes comply with production-grade quality standards, and have been properly tested/have unit tests that have passed where necessary


## Tech Stack

* Use Rust with the bevy engine for good performance, and memory safety, and ECS system.
* For the rendering pipeline, try using Bevy’s modular Render Graph with native LODs, Mesh Shaders for GPU-driven geometry/LODs, and automatic texture compression/mipmapping. These can be up for change if there are better ways to render this unconventional spherical planet in high performance.
* Use bevy_egui for dense, responsive, old-school inventory grids, crafting menus, and logistics dashboards.
* Use fast binary serialization (e.g., `bincode` or `rkyv`) paired with `zstd` compression for delta-compressed chunk saves.


## Core Gameplay Loop

1. **Explore & Harvest:** Survey a procedurally generated spherical planet rich with forests, rivers, hills, oceans, and mineral veins.
2. **Automate & Expand:** Place miners, smelters, assemblers, and power plants freely across the terrain to build complex production chains.
3. **Connect the Globe:** Bridge continents and waterways using conveyor belts, trains, ports, and cargo ships.
4. **Defend & Manage Impact:** Balance industrial growth against noise and pollution, defending supply lines from angered native settlements.
5. **Reach Orbit:** Manufacture rocket components, construct launch complexes, and execute orbital launches to establish satellite networks or inter-orbital logistics.

## Mechanics

### Free-Form Placement System

* There is no global grid. Buildings, belts, pipes, and infrastructure can be placed freely anywhere on the planetary surface, automatically aligning to the local surface normal (planetary gravity vector).
* Smart Snapping & Foundations. Optional local alignment guides, spline-based conveyors/roads/pipes, and placeable concrete foundations allow players to keep factories neat and organized without forcing a rigid planetary grid.


### Inventory & Crafting

* Make it industrial factorio style. A dense, slot-based grid inventory with stack limits, quick-transfer shortcuts, item filtering, and a deep manual-to-automated crafting tree.
* Logistical routing. Belt-based item transport, inserters/loaders, and container-based bulk storage.


### Rockets & Orbital Mechanics

* There should be true spherical scale. Because the planet is a continuous 3D sphere, rockets launch smoothly from the surface through the atmosphere into real orbital trajectories. Real gravity should be followed and the planet must be large.


## World & Environment

* Spherical Geography: A large, continuous 3D sphere featuring distinct continents, oceans, seas, winding rivers, rolling hills, and dense forests.
* Environmental Scarring: The world visually reacts to industrialization. Clearing forests leaves visible scars from orbit; heavy concrete foundations replace grass and soil; refineries and smelters discolor nearby water and generate localized smog haze.

## Enemies & Native Settlements

* **Humanoid Settlements:** Procedurally placed villages featuring houses, campfires, and structures inhabited by humanoid characters living across the planet.
* **Sensory Aggro System:** Settlements remain neutral or passive until provoked by two measurable industrial outputs:
* **Pollution:** Smog and runoff drifting into settlement territory.
* **Noise:** The mechanical din of nearby miners, heavy machinery, and trains.


* **Raid Behavior:** When angered, inhabitants organize raiding parties armed with low-tech weaponry—**knives, spears, and bows**—targeting noisy machines, exposed power lines, and remote outposts.

---

## Graphics & Visual Direction

* **Art Style:** **Stylized Industrial** (inspired by *Satisfactory* and *Timberborn*). Bold silhouettes, clean matte-painted textures, and high-contrast safety accents (yellow, hazard orange, rusted steel) that pop clearly against lush nature.
* **Orbit-to-Surface Lighting:** As the camera zooms out or follows a rocket into orbit, the night side of the planet illuminates with the amber glow of smelter arrays, blinking radio towers, and moving ship headlights.
* **Atmosphere & Water:** Custom atmospheric scattering shaders transition the sky smoothly from blue to deep space. Water features stylized shoreline foam and crisp ship wakes.
* **Readability at Scale:** Color-coded resources and glowing machine status LEDs (running, backed up, unpowered) let players diagnose factory bottlenecks from high altitude.

---

## System Architecture

* **Data-Oriented ECS:** All world entities, buildings, and AI agents are structured as cache-friendly Rust components processed in parallel by Bevy’s lock-free scheduler.
* **Decoupled Simulation & Rendering:** High-count systems (like items on conveyor belts, fluid networks, and power grids) are simulated as contiguous data arrays/graphs rather than individual ECS entities. The renderer reads these states to drive GPU instancing.
* **Spherical Coordinate & Floating-Origin Math:** To prevent floating-point jitter on a massive planet, physics and rendering operate relative to a dynamic local origin near the camera, while macro-level orbital and shipping positions use double-precision (`f64`) coordinates.


## Performance & Storage Optimization

| Domain | Strategy |
| --- | --- |
| **World Generation** | **Deterministic Seed-Based Generation:** Terrain, biomes, resources, and untouched settlements are generated on the fly from a master seed—never pre-stored. |
| **Disk Storage** | **Sparse Delta-Chunk Storage:** Unexplored areas take zero disk space. Explored areas are only saved to disk if the player **interacts with, modifies, or builds** on them, storing only the *delta* (changes) from the base seed. |
| **Rendering (Close-to-Orbit)** | **Hierarchical LODs & Instancing:** Up close, machines render full animations and moving belt items. At mid-range, meshes swap via `VisibilityRange`; at orbital altitude, factories render as low-poly silhouettes and belts become animated shader lines. |
| **Active Simulation** | **Tick-Rate Scaling:** Factories and settlements near the player simulate at full fidelity; distant continents and shipping lanes step at reduced, mathematically aggregated tick rates. |

## Models and meshes

For the initial development, use simple procedural meshes or simple shapes as placeholders. These will later be substituted with real models or we can generate them using blender mcp or meshy.