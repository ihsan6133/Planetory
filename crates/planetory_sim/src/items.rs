//! Factorio-style item definitions, slot-grid inventories, filters, recipes, and hand-crafting queue.

use rkyv::{Archive, Deserialize, Serialize};

use crate::error::SimError;

/// All resource, intermediate, industrial building, logistics, defense, and orbital items.
#[derive(
    Archive, Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord,
)]
#[repr(u16)]
pub enum ItemKind {
    // Raw materials
    Wood = 1,
    Stone = 2,
    Coal = 3,
    IronOre = 4,
    CopperOre = 5,
    CrudeOil = 6,

    // Processed & advanced components
    IronPlate = 20,
    CopperPlate = 21,
    SteelBeam = 22,
    Concrete = 23,
    CopperWire = 24,
    Gear = 25,
    Plastic = 26,
    CircuitBoard = 27,
    ElectricMotor = 28,
    Battery = 29,
    LowDensityStructure = 30,
    RocketFuel = 31,
    ControlUnit = 32,
    RocketPart = 33,
    SatellitePayload = 34,
    AmmoMag = 35,

    // Placeable factory & logistics structures
    Foundation = 60,
    Miner = 61,
    Smelter = 62,
    Assembler = 63,
    CoalGenerator = 64,
    SolarPanel = 65,
    PowerPole = 66,
    BeltConveyor = 67,
    Inserter = 68,
    StorageContainer = 69,
    Pumpjack = 70,
    TrainStation = 71,
    TrainTrack = 72,
    Locomotive = 73,
    PortDock = 74,
    CargoShip = 75,
    GunTurret = 76,
    RocketSilo = 77,
    RadarTower = 78,
}

/// UI/crafting grouping for items.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ItemCategory {
    Raw,
    Processed,
    Logistics,
    Production,
    Power,
    Defense,
    Orbital,
}

/// Static metadata associated with every `ItemKind`.
#[derive(Clone, Copy, Debug)]
pub struct ItemMeta {
    pub kind: ItemKind,
    pub name: &'static str,
    pub short_code: &'static str,
    pub stack_limit: u32,
    pub category: ItemCategory,
    /// Fuel energy in MJ when burned in a smelter or coal generator.
    pub fuel_mj: f32,
    /// Distinct readable RGB color used for belt items and orbital/factory readouts.
    pub color_rgb: [u8; 3],
}

impl ItemKind {
    /// Complete slice of all item variants in display order.
    pub const ALL: &'static [ItemKind] = &[
        Self::Wood,
        Self::Stone,
        Self::Coal,
        Self::IronOre,
        Self::CopperOre,
        Self::CrudeOil,
        Self::IronPlate,
        Self::CopperPlate,
        Self::SteelBeam,
        Self::Concrete,
        Self::CopperWire,
        Self::Gear,
        Self::Plastic,
        Self::CircuitBoard,
        Self::ElectricMotor,
        Self::Battery,
        Self::LowDensityStructure,
        Self::RocketFuel,
        Self::ControlUnit,
        Self::RocketPart,
        Self::SatellitePayload,
        Self::AmmoMag,
        Self::Foundation,
        Self::Miner,
        Self::Smelter,
        Self::Assembler,
        Self::CoalGenerator,
        Self::SolarPanel,
        Self::PowerPole,
        Self::BeltConveyor,
        Self::Inserter,
        Self::StorageContainer,
        Self::Pumpjack,
        Self::TrainStation,
        Self::TrainTrack,
        Self::Locomotive,
        Self::PortDock,
        Self::CargoShip,
        Self::GunTurret,
        Self::RocketSilo,
        Self::RadarTower,
    ];

    /// Returns static metadata for this item type.
    #[must_use]
    pub const fn meta(self) -> ItemMeta {
        match self {
            Self::Wood => ItemMeta {
                kind: self,
                name: "Wood",
                short_code: "WD",
                stack_limit: 100,
                category: ItemCategory::Raw,
                fuel_mj: 2.0,
                color_rgb: [132, 94, 52],
            },
            Self::Stone => ItemMeta {
                kind: self,
                name: "Stone",
                short_code: "ST",
                stack_limit: 50,
                category: ItemCategory::Raw,
                fuel_mj: 0.0,
                color_rgb: [158, 154, 146],
            },
            Self::Coal => ItemMeta {
                kind: self,
                name: "Coal",
                short_code: "CL",
                stack_limit: 50,
                category: ItemCategory::Raw,
                fuel_mj: 8.0,
                color_rgb: [42, 44, 48],
            },
            Self::IronOre => ItemMeta {
                kind: self,
                name: "Iron Ore",
                short_code: "IO",
                stack_limit: 50,
                category: ItemCategory::Raw,
                fuel_mj: 0.0,
                color_rgb: [112, 138, 168],
            },
            Self::CopperOre => ItemMeta {
                kind: self,
                name: "Copper Ore",
                short_code: "CO",
                stack_limit: 50,
                category: ItemCategory::Raw,
                fuel_mj: 0.0,
                color_rgb: [212, 122, 68],
            },
            Self::CrudeOil => ItemMeta {
                kind: self,
                name: "Crude Oil",
                short_code: "OIL",
                stack_limit: 50,
                category: ItemCategory::Raw,
                fuel_mj: 10.0,
                color_rgb: [28, 26, 36],
            },

            Self::IronPlate => ItemMeta {
                kind: self,
                name: "Iron Plate",
                short_code: "FE",
                stack_limit: 100,
                category: ItemCategory::Processed,
                fuel_mj: 0.0,
                color_rgb: [188, 200, 214],
            },
            Self::CopperPlate => ItemMeta {
                kind: self,
                name: "Copper Plate",
                short_code: "CU",
                stack_limit: 100,
                category: ItemCategory::Processed,
                fuel_mj: 0.0,
                color_rgb: [232, 140, 82],
            },
            Self::SteelBeam => ItemMeta {
                kind: self,
                name: "Steel Beam",
                short_code: "STL",
                stack_limit: 100,
                category: ItemCategory::Processed,
                fuel_mj: 0.0,
                color_rgb: [116, 124, 134],
            },
            Self::Concrete => ItemMeta {
                kind: self,
                name: "Concrete",
                short_code: "CNC",
                stack_limit: 100,
                category: ItemCategory::Processed,
                fuel_mj: 0.0,
                color_rgb: [186, 186, 180],
            },
            Self::CopperWire => ItemMeta {
                kind: self,
                name: "Copper Wire",
                short_code: "WIR",
                stack_limit: 200,
                category: ItemCategory::Processed,
                fuel_mj: 0.0,
                color_rgb: [240, 158, 92],
            },
            Self::Gear => ItemMeta {
                kind: self,
                name: "Iron Gear",
                short_code: "GR",
                stack_limit: 100,
                category: ItemCategory::Processed,
                fuel_mj: 0.0,
                color_rgb: [152, 160, 170],
            },
            Self::Plastic => ItemMeta {
                kind: self,
                name: "Plastic Bar",
                short_code: "PLS",
                stack_limit: 100,
                category: ItemCategory::Processed,
                fuel_mj: 0.0,
                color_rgb: [232, 236, 240],
            },
            Self::CircuitBoard => ItemMeta {
                kind: self,
                name: "Circuit Board",
                short_code: "PCB",
                stack_limit: 200,
                category: ItemCategory::Processed,
                fuel_mj: 0.0,
                color_rgb: [64, 178, 86],
            },
            Self::ElectricMotor => ItemMeta {
                kind: self,
                name: "Electric Motor",
                short_code: "MTR",
                stack_limit: 50,
                category: ItemCategory::Processed,
                fuel_mj: 0.0,
                color_rgb: [82, 152, 212],
            },
            Self::Battery => ItemMeta {
                kind: self,
                name: "Battery",
                short_code: "BAT",
                stack_limit: 100,
                category: ItemCategory::Processed,
                fuel_mj: 0.0,
                color_rgb: [64, 206, 188],
            },
            Self::LowDensityStructure => ItemMeta {
                kind: self,
                name: "Low-Density Frame",
                short_code: "LDS",
                stack_limit: 50,
                category: ItemCategory::Orbital,
                fuel_mj: 0.0,
                color_rgb: [232, 198, 102],
            },
            Self::RocketFuel => ItemMeta {
                kind: self,
                name: "Rocket Fuel",
                short_code: "RFL",
                stack_limit: 20,
                category: ItemCategory::Orbital,
                fuel_mj: 25.0,
                color_rgb: [236, 104, 48],
            },
            Self::ControlUnit => ItemMeta {
                kind: self,
                name: "Control Unit",
                short_code: "RCU",
                stack_limit: 20,
                category: ItemCategory::Orbital,
                fuel_mj: 0.0,
                color_rgb: [92, 182, 245],
            },
            Self::RocketPart => ItemMeta {
                kind: self,
                name: "Rocket Part",
                short_code: "RPT",
                stack_limit: 10,
                category: ItemCategory::Orbital,
                fuel_mj: 0.0,
                color_rgb: [242, 183, 5],
            },
            Self::SatellitePayload => ItemMeta {
                kind: self,
                name: "Orbital Satellite",
                short_code: "SAT",
                stack_limit: 5,
                category: ItemCategory::Orbital,
                fuel_mj: 0.0,
                color_rgb: [245, 224, 96],
            },
            Self::AmmoMag => ItemMeta {
                kind: self,
                name: "Ammo Magazine",
                short_code: "AMG",
                stack_limit: 100,
                category: ItemCategory::Defense,
                fuel_mj: 0.0,
                color_rgb: [212, 172, 62],
            },

            Self::Foundation => ItemMeta {
                kind: self,
                name: "Concrete Foundation",
                short_code: "FND",
                stack_limit: 100,
                category: ItemCategory::Logistics,
                fuel_mj: 0.0,
                color_rgb: [176, 178, 182],
            },
            Self::Miner => ItemMeta {
                kind: self,
                name: "Mining Drill",
                short_code: "MNR",
                stack_limit: 50,
                category: ItemCategory::Production,
                fuel_mj: 0.0,
                color_rgb: [242, 183, 5],
            },
            Self::Smelter => ItemMeta {
                kind: self,
                name: "Electric Smelter",
                short_code: "SML",
                stack_limit: 50,
                category: ItemCategory::Production,
                fuel_mj: 0.0,
                color_rgb: [232, 93, 4],
            },
            Self::Assembler => ItemMeta {
                kind: self,
                name: "Assembler",
                short_code: "ASM",
                stack_limit: 50,
                category: ItemCategory::Production,
                fuel_mj: 0.0,
                color_rgb: [72, 149, 239],
            },
            Self::CoalGenerator => ItemMeta {
                kind: self,
                name: "Coal Generator",
                short_code: "GEN",
                stack_limit: 20,
                category: ItemCategory::Power,
                fuel_mj: 0.0,
                color_rgb: [88, 94, 102],
            },
            Self::SolarPanel => ItemMeta {
                kind: self,
                name: "Solar Array",
                short_code: "SOL",
                stack_limit: 50,
                category: ItemCategory::Power,
                fuel_mj: 0.0,
                color_rgb: [44, 104, 178],
            },
            Self::PowerPole => ItemMeta {
                kind: self,
                name: "Power Pylon",
                short_code: "POL",
                stack_limit: 50,
                category: ItemCategory::Power,
                fuel_mj: 0.0,
                color_rgb: [198, 168, 72],
            },
            Self::BeltConveyor => ItemMeta {
                kind: self,
                name: "Conveyor Spline",
                short_code: "BLT",
                stack_limit: 200,
                category: ItemCategory::Logistics,
                fuel_mj: 0.0,
                color_rgb: [236, 172, 24],
            },
            Self::Inserter => ItemMeta {
                kind: self,
                name: "Inserter Arm",
                short_code: "INS",
                stack_limit: 50,
                category: ItemCategory::Logistics,
                fuel_mj: 0.0,
                color_rgb: [244, 162, 38],
            },
            Self::StorageContainer => ItemMeta {
                kind: self,
                name: "Storage Depot",
                short_code: "BOX",
                stack_limit: 50,
                category: ItemCategory::Logistics,
                fuel_mj: 0.0,
                color_rgb: [110, 128, 146],
            },
            Self::Pumpjack => ItemMeta {
                kind: self,
                name: "Oil Pumpjack",
                short_code: "PMP",
                stack_limit: 20,
                category: ItemCategory::Production,
                fuel_mj: 0.0,
                color_rgb: [52, 58, 64],
            },
            Self::TrainStation => ItemMeta {
                kind: self,
                name: "Rail Station",
                short_code: "TRN",
                stack_limit: 10,
                category: ItemCategory::Logistics,
                fuel_mj: 0.0,
                color_rgb: [212, 92, 42],
            },
            Self::TrainTrack => ItemMeta {
                kind: self,
                name: "Rail Spline",
                short_code: "RL",
                stack_limit: 100,
                category: ItemCategory::Logistics,
                fuel_mj: 0.0,
                color_rgb: [122, 126, 132],
            },
            Self::Locomotive => ItemMeta {
                kind: self,
                name: "Cargo Train",
                short_code: "LCO",
                stack_limit: 5,
                category: ItemCategory::Logistics,
                fuel_mj: 0.0,
                color_rgb: [228, 92, 28],
            },
            Self::PortDock => ItemMeta {
                kind: self,
                name: "Harbor Port",
                short_code: "PRT",
                stack_limit: 10,
                category: ItemCategory::Logistics,
                fuel_mj: 0.0,
                color_rgb: [58, 136, 188],
            },
            Self::CargoShip => ItemMeta {
                kind: self,
                name: "Cargo Vessel",
                short_code: "SHP",
                stack_limit: 5,
                category: ItemCategory::Logistics,
                fuel_mj: 0.0,
                color_rgb: [238, 128, 42],
            },
            Self::GunTurret => ItemMeta {
                kind: self,
                name: "Defense Turret",
                short_code: "TRT",
                stack_limit: 20,
                category: ItemCategory::Defense,
                fuel_mj: 0.0,
                color_rgb: [192, 64, 52],
            },
            Self::RocketSilo => ItemMeta {
                kind: self,
                name: "Rocket Launch Complex",
                short_code: "SLO",
                stack_limit: 1,
                category: ItemCategory::Orbital,
                fuel_mj: 0.0,
                color_rgb: [242, 132, 18],
            },
            Self::RadarTower => ItemMeta {
                kind: self,
                name: "Radar Beacon",
                short_code: "RDR",
                stack_limit: 10,
                category: ItemCategory::Defense,
                fuel_mj: 0.0,
                color_rgb: [82, 212, 232],
            },
        }
    }
}

/// A stack of homogeneous items inside an inventory slot.
#[derive(Archive, Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct ItemStack {
    pub kind: ItemKind,
    pub count: u32,
}

/// One grid slot in a Factorio-style inventory, optionally locked to a specific `ItemKind` filter.
#[derive(Archive, Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InventorySlot {
    pub stack: Option<ItemStack>,
    pub filter: Option<ItemKind>,
}

/// Dense slot-grid inventory supporting stack limits, item filters, and quick transfers.
#[derive(Archive, Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct Inventory {
    pub slots: Vec<InventorySlot>,
}

impl Inventory {
    /// Creates an empty inventory with `slot_count` slots.
    #[must_use]
    pub fn new(slot_count: usize) -> Self {
        Self {
            slots: vec![InventorySlot::default(); slot_count],
        }
    }

    /// Total count of `kind` stored across all slots.
    #[must_use]
    pub fn count_of(&self, kind: ItemKind) -> u32 {
        self.slots
            .iter()
            .filter_map(|s| s.stack)
            .filter(|st| st.kind == kind)
            .map(|st| st.count)
            .sum()
    }

    /// Returns `true` if every required `(ItemKind, count)` pair is available.
    #[must_use]
    pub fn contains_all(&self, items: &[(ItemKind, u32)]) -> bool {
        items.iter().all(|&(k, amt)| self.count_of(k) >= amt)
    }

    /// Sets or clears an item filter on `slot_idx`.
    pub fn set_filter(&mut self, slot_idx: usize, filter: Option<ItemKind>) -> bool {
        let Some(slot) = self.slots.get_mut(slot_idx) else {
            return false;
        };
        if let (Some(f), Some(st)) = (filter, slot.stack)
            && st.kind != f
        {
            return false;
        }
        slot.filter = filter;
        true
    }

    /// Inserts up to `amount` of `kind`, respecting slot filters and stack limits.
    /// Returns the leftover quantity that could not fit.
    pub fn insert(&mut self, kind: ItemKind, amount: u32) -> u32 {
        if amount == 0 {
            return 0;
        }
        let max_stack = kind.meta().stack_limit;
        let mut remaining = amount;

        // Pass 1: top up existing partial stacks of the same item.
        for slot in &mut self.slots {
            if remaining == 0 {
                break;
            }
            if let Some(st) = &mut slot.stack
                && st.kind == kind
                && st.count < max_stack
            {
                let add = remaining.min(max_stack - st.count);
                st.count += add;
                remaining -= add;
            }
        }

        // Pass 2: fill empty slots explicitly filtered for `kind`.
        for slot in &mut self.slots {
            if remaining == 0 {
                break;
            }
            if slot.stack.is_none() && slot.filter == Some(kind) {
                let add = remaining.min(max_stack);
                slot.stack = Some(ItemStack { kind, count: add });
                remaining -= add;
            }
        }

        // Pass 3: fill empty unfiltered slots.
        for slot in &mut self.slots {
            if remaining == 0 {
                break;
            }
            if slot.stack.is_none() && slot.filter.is_none() {
                let add = remaining.min(max_stack);
                slot.stack = Some(ItemStack { kind, count: add });
                remaining -= add;
            }
        }

        remaining
    }

    /// Inserts `amount` atomically or returns `SimError::InventoryFull` without mutating.
    pub fn try_insert_all(&mut self, kind: ItemKind, amount: u32) -> Result<(), SimError> {
        let max_stack = kind.meta().stack_limit;
        let mut capacity = 0u32;
        for slot in &self.slots {
            match (slot.stack, slot.filter) {
                (Some(st), _) if st.kind == kind => {
                    capacity = capacity.saturating_add(max_stack.saturating_sub(st.count));
                }
                (None, Some(f)) if f == kind => {
                    capacity = capacity.saturating_add(max_stack);
                }
                (None, None) => {
                    capacity = capacity.saturating_add(max_stack);
                }
                _ => {}
            }
        }
        if capacity < amount {
            return Err(SimError::InventoryFull);
        }
        let _ = self.insert(kind, amount);
        Ok(())
    }

    /// Removes up to `amount` of `kind`, returning the quantity actually removed.
    pub fn remove(&mut self, kind: ItemKind, amount: u32) -> u32 {
        let mut remaining = amount;
        for slot in self.slots.iter_mut().rev() {
            if remaining == 0 {
                break;
            }
            if let Some(st) = &mut slot.stack
                && st.kind == kind
            {
                let take = remaining.min(st.count);
                st.count -= take;
                remaining -= take;
                if st.count == 0 {
                    slot.stack = None;
                }
            }
        }
        amount - remaining
    }

    /// Removes all items in `requirements` atomically or returns `InsufficientItems`.
    pub fn consume_all(&mut self, requirements: &[(ItemKind, u32)]) -> Result<(), SimError> {
        for &(kind, required) in requirements {
            if self.count_of(kind) < required {
                return Err(SimError::InsufficientItems {
                    item: kind.meta().name,
                    required,
                });
            }
        }
        for &(kind, required) in requirements {
            let _ = self.remove(kind, required);
        }
        Ok(())
    }

    /// Quick-transfers all items from `from_slot` into `target` inventory (`Shift+Click` behavior).
    /// Returns total number of items moved.
    pub fn quick_transfer_slot(&mut self, from_slot: usize, target: &mut Inventory) -> u32 {
        let Some(slot) = self.slots.get_mut(from_slot) else {
            return 0;
        };
        let Some(stack) = slot.stack else {
            return 0;
        };
        let leftover = target.insert(stack.kind, stack.count);
        let moved = stack.count - leftover;
        if leftover == 0 {
            slot.stack = None;
        } else {
            slot.stack = Some(ItemStack {
                kind: stack.kind,
                count: leftover,
            });
        }
        moved
    }

    /// Transfers one stack or half-stack between specific slots in two inventories (`self[from]` -> `target[to]`).
    pub fn move_between_slots(
        &mut self,
        from_slot: usize,
        target: &mut Inventory,
        to_slot: usize,
        half_only: bool,
    ) -> bool {
        if from_slot >= self.slots.len() || to_slot >= target.slots.len() {
            return false;
        }
        let Some(src) = self.slots[from_slot].stack else {
            return false;
        };
        let dst_filter = target.slots[to_slot].filter;
        if let Some(f) = dst_filter
            && f != src.kind
        {
            return false;
        }

        let move_amt = if half_only {
            src.count.div_ceil(2)
        } else {
            src.count
        };
        let max_stack = src.kind.meta().stack_limit;

        match target.slots[to_slot].stack {
            None => {
                let amt = move_amt.min(max_stack);
                target.slots[to_slot].stack = Some(ItemStack {
                    kind: src.kind,
                    count: amt,
                });
                let rem = src.count - amt;
                self.slots[from_slot].stack = if rem > 0 {
                    Some(ItemStack {
                        kind: src.kind,
                        count: rem,
                    })
                } else {
                    None
                };
                true
            }
            Some(dst) if dst.kind == src.kind => {
                let space = max_stack.saturating_sub(dst.count);
                let amt = move_amt.min(space);
                if amt == 0 {
                    return false;
                }
                target.slots[to_slot].stack = Some(ItemStack {
                    kind: dst.kind,
                    count: dst.count + amt,
                });
                let rem = src.count - amt;
                self.slots[from_slot].stack = if rem > 0 {
                    Some(ItemStack {
                        kind: src.kind,
                        count: rem,
                    })
                } else {
                    None
                };
                true
            }
            Some(dst) if !half_only => {
                // Swap only if source filter also accepts `dst.kind`.
                if let Some(sf) = self.slots[from_slot].filter
                    && sf != dst.kind
                {
                    return false;
                }
                target.slots[to_slot].stack = Some(src);
                self.slots[from_slot].stack = Some(dst);
                true
            }
            _ => false,
        }
    }

    /// Merges matching stacks and compacts items toward the front of the inventory.
    pub fn sort_and_compact(&mut self) {
        let mut counts: Vec<(ItemKind, u32)> = Vec::new();
        let mut preserved_filters: Vec<Option<ItemKind>> = Vec::with_capacity(self.slots.len());
        for slot in &mut self.slots {
            preserved_filters.push(slot.filter);
            if let Some(st) = slot.stack.take() {
                if slot.filter.is_some() {
                    // Keep filtered slots untouched except merging inside their kind later.
                    slot.stack = Some(st);
                } else if let Some((_, c)) = counts.iter_mut().find(|(k, _)| *k == st.kind) {
                    *c += st.count;
                } else {
                    counts.push((st.kind, st.count));
                }
            }
        }
        counts.sort_by_key(|(k, _)| *k);
        for (kind, total) in counts {
            let _ = self.insert(kind, total);
        }
    }
}

/// Which category of machine (or hand crafting) executes a recipe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MachineClass {
    HandAndAssembler,
    Smelter,
    AssemblerOnly,
    RocketSilo,
}

/// Identifier for static crafting/processing recipes.
#[derive(Archive, Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum RecipeId {
    SmeltIron = 1,
    SmeltCopper = 2,
    SmeltSteel = 3,
    MakeConcrete = 4,
    MakeWire = 5,
    MakeGear = 6,
    MakePlastic = 7,
    MakeCircuit = 8,
    MakeMotor = 9,
    MakeBattery = 10,
    MakeAmmo = 11,
    MakeFoundation = 12,
    MakeBelt = 13,
    MakeInserter = 14,
    MakePowerPole = 15,
    MakeStorage = 16,
    MakeMiner = 17,
    MakeSmelter = 18,
    MakeAssembler = 19,
    MakeCoalGenerator = 20,
    MakeSolarPanel = 21,
    MakePumpjack = 22,
    MakeTurret = 23,
    MakeRadar = 24,
    MakeTrainTrack = 25,
    MakeTrainStation = 26,
    MakeLocomotive = 27,
    MakePortDock = 28,
    MakeCargoShip = 29,
    MakeLowDensityStructure = 30,
    MakeRocketFuel = 31,
    MakeControlUnit = 32,
    MakeRocketPart = 33,
    MakeSatellitePayload = 34,
    MakeRocketSilo = 35,
}

/// Static recipe definition.
#[derive(Clone, Copy, Debug)]
pub struct Recipe {
    pub id: RecipeId,
    pub name: &'static str,
    pub inputs: &'static [(ItemKind, u32)],
    pub outputs: &'static [(ItemKind, u32)],
    pub craft_time_s: f32,
    pub machine: MachineClass,
}

/// Full Factorio-style crafting & automation progression table.
pub const RECIPES: &[Recipe] = &[
    Recipe {
        id: RecipeId::SmeltIron,
        name: "Iron Plate",
        inputs: &[(ItemKind::IronOre, 1)],
        outputs: &[(ItemKind::IronPlate, 1)],
        craft_time_s: 1.6,
        machine: MachineClass::Smelter,
    },
    Recipe {
        id: RecipeId::SmeltCopper,
        name: "Copper Plate",
        inputs: &[(ItemKind::CopperOre, 1)],
        outputs: &[(ItemKind::CopperPlate, 1)],
        craft_time_s: 1.6,
        machine: MachineClass::Smelter,
    },
    Recipe {
        id: RecipeId::SmeltSteel,
        name: "Steel Beam",
        inputs: &[(ItemKind::IronPlate, 4)],
        outputs: &[(ItemKind::SteelBeam, 1)],
        craft_time_s: 4.5,
        machine: MachineClass::Smelter,
    },
    Recipe {
        id: RecipeId::MakeConcrete,
        name: "Concrete Mix",
        inputs: &[(ItemKind::Stone, 3), (ItemKind::IronOre, 1)],
        outputs: &[(ItemKind::Concrete, 4)],
        craft_time_s: 2.5,
        machine: MachineClass::HandAndAssembler,
    },
    Recipe {
        id: RecipeId::MakeWire,
        name: "Copper Wire",
        inputs: &[(ItemKind::CopperPlate, 1)],
        outputs: &[(ItemKind::CopperWire, 2)],
        craft_time_s: 0.5,
        machine: MachineClass::HandAndAssembler,
    },
    Recipe {
        id: RecipeId::MakeGear,
        name: "Iron Gear",
        inputs: &[(ItemKind::IronPlate, 2)],
        outputs: &[(ItemKind::Gear, 1)],
        craft_time_s: 0.6,
        machine: MachineClass::HandAndAssembler,
    },
    Recipe {
        id: RecipeId::MakePlastic,
        name: "Plastic Polymer",
        inputs: &[(ItemKind::CrudeOil, 2), (ItemKind::Coal, 1)],
        outputs: &[(ItemKind::Plastic, 2)],
        craft_time_s: 2.0,
        machine: MachineClass::AssemblerOnly,
    },
    Recipe {
        id: RecipeId::MakeCircuit,
        name: "Circuit Board",
        inputs: &[(ItemKind::IronPlate, 1), (ItemKind::CopperWire, 3)],
        outputs: &[(ItemKind::CircuitBoard, 1)],
        craft_time_s: 1.0,
        machine: MachineClass::HandAndAssembler,
    },
    Recipe {
        id: RecipeId::MakeMotor,
        name: "Electric Motor",
        inputs: &[
            (ItemKind::SteelBeam, 1),
            (ItemKind::Gear, 2),
            (ItemKind::CircuitBoard, 1),
        ],
        outputs: &[(ItemKind::ElectricMotor, 1)],
        craft_time_s: 3.0,
        machine: MachineClass::AssemblerOnly,
    },
    Recipe {
        id: RecipeId::MakeBattery,
        name: "Battery Cell",
        inputs: &[
            (ItemKind::CopperPlate, 2),
            (ItemKind::IronPlate, 1),
            (ItemKind::CrudeOil, 1),
        ],
        outputs: &[(ItemKind::Battery, 1)],
        craft_time_s: 3.0,
        machine: MachineClass::AssemblerOnly,
    },
    Recipe {
        id: RecipeId::MakeAmmo,
        name: "Ammo Magazine",
        inputs: &[(ItemKind::IronPlate, 3), (ItemKind::CopperPlate, 1)],
        outputs: &[(ItemKind::AmmoMag, 2)],
        craft_time_s: 1.5,
        machine: MachineClass::HandAndAssembler,
    },
    Recipe {
        id: RecipeId::MakeFoundation,
        name: "Concrete Foundation",
        inputs: &[(ItemKind::Concrete, 4)],
        outputs: &[(ItemKind::Foundation, 2)],
        craft_time_s: 0.8,
        machine: MachineClass::HandAndAssembler,
    },
    Recipe {
        id: RecipeId::MakeBelt,
        name: "Conveyor Spline",
        inputs: &[(ItemKind::IronPlate, 1), (ItemKind::Gear, 1)],
        outputs: &[(ItemKind::BeltConveyor, 4)],
        craft_time_s: 0.8,
        machine: MachineClass::HandAndAssembler,
    },
    Recipe {
        id: RecipeId::MakeInserter,
        name: "Inserter Arm",
        inputs: &[
            (ItemKind::IronPlate, 1),
            (ItemKind::Gear, 1),
            (ItemKind::CircuitBoard, 1),
        ],
        outputs: &[(ItemKind::Inserter, 1)],
        craft_time_s: 1.0,
        machine: MachineClass::HandAndAssembler,
    },
    Recipe {
        id: RecipeId::MakePowerPole,
        name: "Power Pylon",
        inputs: &[(ItemKind::Wood, 2), (ItemKind::CopperWire, 2)],
        outputs: &[(ItemKind::PowerPole, 2)],
        craft_time_s: 0.8,
        machine: MachineClass::HandAndAssembler,
    },
    Recipe {
        id: RecipeId::MakeStorage,
        name: "Storage Depot",
        inputs: &[(ItemKind::IronPlate, 6)],
        outputs: &[(ItemKind::StorageContainer, 1)],
        craft_time_s: 1.2,
        machine: MachineClass::HandAndAssembler,
    },
    Recipe {
        id: RecipeId::MakeMiner,
        name: "Mining Drill",
        inputs: &[
            (ItemKind::IronPlate, 8),
            (ItemKind::Gear, 4),
            (ItemKind::CircuitBoard, 2),
        ],
        outputs: &[(ItemKind::Miner, 1)],
        craft_time_s: 2.5,
        machine: MachineClass::HandAndAssembler,
    },
    Recipe {
        id: RecipeId::MakeSmelter,
        name: "Electric Smelter",
        inputs: &[
            (ItemKind::Stone, 6),
            (ItemKind::IronPlate, 4),
            (ItemKind::CircuitBoard, 2),
        ],
        outputs: &[(ItemKind::Smelter, 1)],
        craft_time_s: 2.5,
        machine: MachineClass::HandAndAssembler,
    },
    Recipe {
        id: RecipeId::MakeAssembler,
        name: "Assembler",
        inputs: &[
            (ItemKind::IronPlate, 8),
            (ItemKind::Gear, 4),
            (ItemKind::CircuitBoard, 4),
        ],
        outputs: &[(ItemKind::Assembler, 1)],
        craft_time_s: 3.0,
        machine: MachineClass::HandAndAssembler,
    },
    Recipe {
        id: RecipeId::MakeCoalGenerator,
        name: "Coal Generator",
        inputs: &[
            (ItemKind::IronPlate, 10),
            (ItemKind::Gear, 4),
            (ItemKind::Stone, 5),
        ],
        outputs: &[(ItemKind::CoalGenerator, 1)],
        craft_time_s: 3.5,
        machine: MachineClass::HandAndAssembler,
    },
    Recipe {
        id: RecipeId::MakeSolarPanel,
        name: "Solar Array",
        inputs: &[
            (ItemKind::SteelBeam, 3),
            (ItemKind::CopperPlate, 5),
            (ItemKind::CircuitBoard, 6),
        ],
        outputs: &[(ItemKind::SolarPanel, 1)],
        craft_time_s: 4.0,
        machine: MachineClass::HandAndAssembler,
    },
    Recipe {
        id: RecipeId::MakePumpjack,
        name: "Oil Pumpjack",
        inputs: &[
            (ItemKind::SteelBeam, 4),
            (ItemKind::Gear, 6),
            (ItemKind::CircuitBoard, 4),
        ],
        outputs: &[(ItemKind::Pumpjack, 1)],
        craft_time_s: 4.5,
        machine: MachineClass::HandAndAssembler,
    },
    Recipe {
        id: RecipeId::MakeTurret,
        name: "Defense Turret",
        inputs: &[
            (ItemKind::IronPlate, 12),
            (ItemKind::CopperPlate, 6),
            (ItemKind::Gear, 6),
        ],
        outputs: &[(ItemKind::GunTurret, 1)],
        craft_time_s: 3.0,
        machine: MachineClass::HandAndAssembler,
    },
    Recipe {
        id: RecipeId::MakeRadar,
        name: "Radar Beacon",
        inputs: &[
            (ItemKind::IronPlate, 8),
            (ItemKind::CircuitBoard, 4),
            (ItemKind::Gear, 3),
        ],
        outputs: &[(ItemKind::RadarTower, 1)],
        craft_time_s: 2.5,
        machine: MachineClass::HandAndAssembler,
    },
    Recipe {
        id: RecipeId::MakeTrainTrack,
        name: "Rail Spline",
        inputs: &[(ItemKind::SteelBeam, 1), (ItemKind::Stone, 2)],
        outputs: &[(ItemKind::TrainTrack, 4)],
        craft_time_s: 1.0,
        machine: MachineClass::HandAndAssembler,
    },
    Recipe {
        id: RecipeId::MakeTrainStation,
        name: "Rail Station",
        inputs: &[
            (ItemKind::SteelBeam, 6),
            (ItemKind::CircuitBoard, 4),
            (ItemKind::Concrete, 6),
        ],
        outputs: &[(ItemKind::TrainStation, 1)],
        craft_time_s: 3.5,
        machine: MachineClass::HandAndAssembler,
    },
    Recipe {
        id: RecipeId::MakeLocomotive,
        name: "Cargo Train",
        inputs: &[
            (ItemKind::SteelBeam, 12),
            (ItemKind::ElectricMotor, 4),
            (ItemKind::CircuitBoard, 6),
        ],
        outputs: &[(ItemKind::Locomotive, 1)],
        craft_time_s: 5.0,
        machine: MachineClass::HandAndAssembler,
    },
    Recipe {
        id: RecipeId::MakePortDock,
        name: "Harbor Port",
        inputs: &[
            (ItemKind::Concrete, 12),
            (ItemKind::SteelBeam, 6),
            (ItemKind::CircuitBoard, 4),
        ],
        outputs: &[(ItemKind::PortDock, 1)],
        craft_time_s: 4.0,
        machine: MachineClass::HandAndAssembler,
    },
    Recipe {
        id: RecipeId::MakeCargoShip,
        name: "Cargo Vessel",
        inputs: &[
            (ItemKind::SteelBeam, 14),
            (ItemKind::ElectricMotor, 4),
            (ItemKind::CircuitBoard, 6),
        ],
        outputs: &[(ItemKind::CargoShip, 1)],
        craft_time_s: 5.0,
        machine: MachineClass::HandAndAssembler,
    },
    Recipe {
        id: RecipeId::MakeLowDensityStructure,
        name: "Low-Density Frame",
        inputs: &[
            (ItemKind::SteelBeam, 2),
            (ItemKind::CopperPlate, 6),
            (ItemKind::Plastic, 4),
        ],
        outputs: &[(ItemKind::LowDensityStructure, 1)],
        craft_time_s: 5.0,
        machine: MachineClass::AssemblerOnly,
    },
    Recipe {
        id: RecipeId::MakeRocketFuel,
        name: "Rocket Fuel",
        inputs: &[(ItemKind::CrudeOil, 5), (ItemKind::Coal, 2)],
        outputs: &[(ItemKind::RocketFuel, 1)],
        craft_time_s: 4.0,
        machine: MachineClass::AssemblerOnly,
    },
    Recipe {
        id: RecipeId::MakeControlUnit,
        name: "Rocket Control Unit",
        inputs: &[(ItemKind::CircuitBoard, 4), (ItemKind::Battery, 2)],
        outputs: &[(ItemKind::ControlUnit, 1)],
        craft_time_s: 5.0,
        machine: MachineClass::AssemblerOnly,
    },
    Recipe {
        id: RecipeId::MakeRocketPart,
        name: "Rocket Stage Assembly",
        inputs: &[
            (ItemKind::LowDensityStructure, 2),
            (ItemKind::RocketFuel, 2),
            (ItemKind::ControlUnit, 2),
        ],
        outputs: &[(ItemKind::RocketPart, 1)],
        craft_time_s: 4.0,
        machine: MachineClass::RocketSilo,
    },
    Recipe {
        id: RecipeId::MakeSatellitePayload,
        name: "Orbital Satellite",
        inputs: &[
            (ItemKind::LowDensityStructure, 4),
            (ItemKind::Battery, 4),
            (ItemKind::ControlUnit, 4),
            (ItemKind::SolarPanel, 2),
        ],
        outputs: &[(ItemKind::SatellitePayload, 1)],
        craft_time_s: 6.0,
        machine: MachineClass::HandAndAssembler,
    },
    Recipe {
        id: RecipeId::MakeRocketSilo,
        name: "Rocket Launch Complex",
        inputs: &[
            (ItemKind::SteelBeam, 25),
            (ItemKind::Concrete, 30),
            (ItemKind::CircuitBoard, 15),
            (ItemKind::ElectricMotor, 8),
        ],
        outputs: &[(ItemKind::RocketSilo, 1)],
        craft_time_s: 8.0,
        machine: MachineClass::HandAndAssembler,
    },
];

impl RecipeId {
    /// Looks up the static recipe definition.
    #[must_use]
    pub fn get(self) -> &'static Recipe {
        // Every RecipeId variant is present in RECIPES.
        RECIPES.iter().find(|r| r.id == self).unwrap_or(&RECIPES[0])
    }
}

/// Active order in the player's manual crafting queue.
#[derive(Archive, Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct CraftOrder {
    pub recipe_id: RecipeId,
    pub remaining_count: u32,
    pub elapsed_s: f32,
}

/// Timed hand-crafting queue deducting ingredients on enqueue and delivering finished outputs.
#[derive(Archive, Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
pub struct CraftingQueue {
    pub orders: Vec<CraftOrder>,
}

impl CraftingQueue {
    /// Enqueues `count` batches of a hand-craftable recipe after deducting inputs from `inv`.
    pub fn enqueue(
        &mut self,
        recipe_id: RecipeId,
        count: u32,
        inv: &mut Inventory,
    ) -> Result<(), SimError> {
        if count == 0 {
            return Ok(());
        }
        let recipe = recipe_id.get();
        if recipe.machine != MachineClass::HandAndAssembler {
            return Err(SimError::InvalidRecipe);
        }
        let scaled_inputs: Vec<(ItemKind, u32)> = recipe
            .inputs
            .iter()
            .map(|&(k, amt)| (k, amt * count))
            .collect();
        inv.consume_all(&scaled_inputs)?;

        if let Some(last) = self.orders.last_mut()
            && last.recipe_id == recipe_id
        {
            last.remaining_count += count;
        } else {
            self.orders.push(CraftOrder {
                recipe_id,
                remaining_count: count,
                elapsed_s: 0.0,
            });
        }
        Ok(())
    }

    /// Cancels the queued order at `idx` and refunds remaining uncrafted inputs to `inv`.
    pub fn cancel(&mut self, idx: usize, inv: &mut Inventory) {
        if idx >= self.orders.len() {
            return;
        }
        let order = self.orders.remove(idx);
        let recipe = order.recipe_id.get();
        for &(kind, amt) in recipe.inputs {
            let _ = inv.insert(kind, amt * order.remaining_count);
        }
    }

    /// Advances the head of the crafting queue by `dt_s` seconds and pushes outputs to `inv`.
    pub fn tick(&mut self, dt_s: f32, inv: &mut Inventory) -> Vec<(ItemKind, u32)> {
        let mut crafted = Vec::new();
        let mut budget = dt_s.max(0.0);

        while budget > 0.0 {
            let Some(front) = self.orders.first_mut() else {
                break;
            };
            let recipe = front.recipe_id.get();
            let need = (recipe.craft_time_s - front.elapsed_s).max(0.0);
            if budget + 1e-6 >= need {
                budget -= need;
                front.elapsed_s = 0.0;
                front.remaining_count -= 1;
                for &(out_kind, out_amt) in recipe.outputs {
                    let _ = inv.insert(out_kind, out_amt);
                    crafted.push((out_kind, out_amt));
                }
                if front.remaining_count == 0 {
                    self.orders.remove(0);
                }
            } else {
                front.elapsed_s += budget;
                budget = 0.0;
            }
        }
        crafted
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inventory_filters_stack_limits_and_quick_transfer() {
        let mut inv_a = Inventory::new(4);
        assert!(inv_a.set_filter(0, Some(ItemKind::IronPlate)));
        assert!(
            !inv_a.set_filter(0, Some(ItemKind::CopperPlate))
                || inv_a.slots[0].filter == Some(ItemKind::CopperPlate)
        );
        assert!(inv_a.set_filter(0, Some(ItemKind::IronPlate)));

        let leftover = inv_a.insert(ItemKind::CopperPlate, 120);
        assert_eq!(leftover, 0);
        // CopperPlate skipped filtered slot 0 and filled slots 1 and 2 (stack limit 100).
        assert!(inv_a.slots[0].stack.is_none());
        assert_eq!(inv_a.slots[1].stack.map(|s| s.count), Some(100));
        assert_eq!(inv_a.slots[2].stack.map(|s| s.count), Some(20));

        let mut inv_b = Inventory::new(2);
        let moved = inv_a.quick_transfer_slot(1, &mut inv_b);
        assert_eq!(moved, 100);
        assert_eq!(inv_b.count_of(ItemKind::CopperPlate), 100);
        assert_eq!(inv_a.count_of(ItemKind::CopperPlate), 20);
    }

    #[test]
    fn crafting_queue_enforces_machine_class_and_completes_orders() {
        let mut inv = Inventory::new(8);
        inv.insert(ItemKind::IronPlate, 10);
        inv.insert(ItemKind::CopperPlate, 4);

        let mut queue = CraftingQueue::default();
        // Smelting cannot be hand-crafted.
        assert!(matches!(
            queue.enqueue(RecipeId::SmeltIron, 1, &mut inv),
            Err(SimError::InvalidRecipe)
        ));

        queue.enqueue(RecipeId::MakeGear, 2, &mut inv).unwrap();
        assert_eq!(inv.count_of(ItemKind::IronPlate), 6);

        let crafted = queue.tick(1.5, &mut inv);
        assert_eq!(crafted.len(), 2);
        assert_eq!(inv.count_of(ItemKind::Gear), 2);
        assert!(queue.orders.is_empty());
    }

    #[test]
    fn slot_half_split_cancel_refund_and_sort_compact_behave_accurately() {
        let mut a = Inventory::new(6);
        let mut b = Inventory::new(4);
        a.insert(ItemKind::IronPlate, 15);
        a.insert(ItemKind::Wood, 12);

        // Split half of slot 0 (15 -> 8 moved, 7 remaining).
        assert!(a.move_between_slots(0, &mut b, 0, true));
        assert_eq!(a.slots[0].stack.map(|s| s.count), Some(7));
        assert_eq!(b.slots[0].stack.map(|s| s.count), Some(8));

        // Cancel crafting refunds ingredients.
        let mut q = CraftingQueue::default();
        q.enqueue(RecipeId::MakeGear, 2, &mut b).unwrap();
        assert_eq!(b.count_of(ItemKind::IronPlate), 4);
        q.cancel(0, &mut b);
        assert_eq!(b.count_of(ItemKind::IronPlate), 8);

        a.sort_and_compact();
        assert_eq!(a.slots[0].stack.map(|s| s.kind), Some(ItemKind::Wood));
    }
}
