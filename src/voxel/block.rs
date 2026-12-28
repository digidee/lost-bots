//! Voxel materials used by terrain, hazards, and generated planets.

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, serde::Serialize, serde::Deserialize)]
#[repr(u8)]
pub enum Block {
    Air = 0, Water = 1, Grass = 2, Dirt = 3, Sand = 4, Snow = 5, Wood = 6, Leaves = 7,
    Stone = 8, Coal = 9, CopperOre = 10, IronOre = 11, Quartz = 12, TitaniumOre = 13,
    Obsidian = 14, Uranium = 15, AetherCore = 16, Bedrock = 17, Lava = 18, Ice = 19,
    CrackedRock = 20, Bridge = 21, Fragile = 22,
}

impl Block {
    #[cfg(test)]
    pub const COUNT: usize = 23;
    #[cfg(test)]
    pub fn from_u8(value: u8) -> Self {
        match value { 0 => Self::Air, 1 => Self::Water, 2 => Self::Grass, 3 => Self::Dirt, 4 => Self::Sand, 5 => Self::Snow, 6 => Self::Wood, 7 => Self::Leaves, 8 => Self::Stone, 9 => Self::Coal, 10 => Self::CopperOre, 11 => Self::IronOre, 12 => Self::Quartz, 13 => Self::TitaniumOre, 14 => Self::Obsidian, 15 => Self::Uranium, 16 => Self::AetherCore, 17 => Self::Bedrock, 18 => Self::Lava, 19 => Self::Ice, 20 => Self::CrackedRock, 21 => Self::Bridge, 22 => Self::Fragile, _ => panic!("block discriminant out of range") }
    }
    #[cfg(test)]
    pub fn as_u8(self) -> u8 { self as u8 }
    pub fn color(self) -> [f32; 3] {
        match self {
            Self::Air => [0.0; 3], Self::Water => [0.05, 0.32, 0.62], Self::Grass => [0.14, 0.55, 0.18],
            Self::Dirt => [0.44, 0.28, 0.16], Self::Sand => [0.87, 0.72, 0.42], Self::Snow => [0.95, 0.97, 1.0],
            Self::Wood => [0.40, 0.26, 0.13], Self::Leaves => [0.13, 0.42, 0.14], Self::Stone => [0.34, 0.37, 0.42],
            Self::Coal => [0.10, 0.10, 0.12], Self::CopperOre => [0.85, 0.45, 0.18], Self::IronOre => [0.58, 0.26, 0.12],
            Self::Quartz => [0.80, 0.90, 0.98], Self::TitaniumOre => [0.40, 0.64, 0.80], Self::Obsidian => [0.13, 0.11, 0.16],
            Self::Uranium => [0.28, 0.95, 0.42], Self::AetherCore => [0.12, 0.86, 0.96], Self::Bedrock => [0.10, 0.10, 0.12],
            Self::Lava => [1.00, 0.42, 0.05], Self::Ice => [0.68, 0.85, 0.98],
            Self::CrackedRock => [0.42, 0.34, 0.28], Self::Bridge => [0.58, 0.66, 0.76],
            Self::Fragile => [0.82, 0.64, 0.30],
        }
    }
    pub fn emissive(self) -> f32 {
        match self {
            Self::AetherCore => 0.65, Self::Lava => 2.2, Self::Uranium => 0.45, Self::Ice => 0.06,
            Self::Quartz => 0.15, Self::IronOre => 0.05, Self::CrackedRock => 0.18,
            Self::Bridge => 0.22, Self::Fragile => 0.26, _ => 0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn discriminants_roundtrip() {
        for value in 0..Block::COUNT as u8 { assert_eq!(Block::from_u8(value).as_u8(), value); }
    }
}
