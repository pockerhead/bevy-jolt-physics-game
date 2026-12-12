//! Pure hero shop: heroes unlock in order for points (GDD §3, §4). Prices come from
//! `assets/game/shop.ron`. `Progress` keeps an unlocked prefix of [`HeroId::ORDER`], so the first
//! hero is always unlocked and unlocking out of order cannot be represented.

use bevy::prelude::Resource;
use serde::{Deserialize, Serialize};
use std::fmt;

/// The playable heroes in unlock order.
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
pub enum HeroId {
    /// Громила (GDD §4); always unlocked.
    Brawler,
    /// Техник.
    Technician,
    /// Летун.
    Flyer,
}

impl HeroId {
    pub const ORDER: [HeroId; 3] = [HeroId::Brawler, HeroId::Technician, HeroId::Flyer];

    pub fn index(self) -> usize {
        self as usize
    }

    /// ASCII name for the UI (the default font has no Cyrillic).
    pub fn name(self) -> &'static str {
        match self {
            HeroId::Brawler => "Brawler",
            HeroId::Technician => "Technician",
            HeroId::Flyer => "Flyer",
        }
    }
}

/// `assets/game/shop.ron`: hero prices in points.
#[derive(Resource, Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct ShopConfig {
    pub technician: u64,
    pub flyer: u64,
}

impl ShopConfig {
    pub fn validate(&self) -> Result<(), String> {
        for (field, price) in [("technician", self.technician), ("flyer", self.flyer)] {
            if price == 0 {
                return Err(format!("{field} price must be >= 1"));
            }
        }
        Ok(())
    }

    /// `None` for the Brawler, who is never for sale.
    pub fn price(&self, hero: HeroId) -> Option<u64> {
        match hero {
            HeroId::Brawler => None,
            HeroId::Technician => Some(self.technician),
            HeroId::Flyer => Some(self.flyer),
        }
    }
}

/// Saved progress for the whole game: points, unlocked heroes, defeated bosses.
#[derive(Resource, Clone, PartialEq, Eq, Debug)]
pub struct Progress {
    points: u64,
    /// Heroes `ORDER[..unlocked]` are unlocked; always in `1..=3`.
    unlocked: u8,
    bosses_defeated: u32,
}

impl Progress {
    pub fn fresh() -> Self {
        Self {
            points: 0,
            unlocked: 1,
            bosses_defeated: 0,
        }
    }

    pub fn new(points: u64, unlocked: u8, bosses_defeated: u32) -> Result<Self, String> {
        if !(1..=HeroId::ORDER.len()).contains(&usize::from(unlocked)) {
            return Err(format!(
                "unlocked hero count must be in 1..={}, got {unlocked}",
                HeroId::ORDER.len()
            ));
        }
        Ok(Self {
            points,
            unlocked,
            bosses_defeated,
        })
    }

    pub fn is_unlocked(&self, hero: HeroId) -> bool {
        hero.index() < usize::from(self.unlocked)
    }

    /// The unlocked heroes, a prefix of [`HeroId::ORDER`].
    pub fn unlocked_heroes(&self) -> &'static [HeroId] {
        &HeroId::ORDER[..usize::from(self.unlocked)]
    }

    pub fn points(&self) -> u64 {
        self.points
    }

    pub fn bosses_defeated(&self) -> u32 {
        self.bosses_defeated
    }

    /// Banks a won fight's points and counts the boss.
    pub fn add_fight(&mut self, points: u64) {
        self.points = self.points.saturating_add(points);
        self.bosses_defeated = self.bosses_defeated.saturating_add(1);
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BuyError {
    NotForSale,
    AlreadyUnlocked,
    PreviousLocked { needs: HeroId },
    NotEnoughPoints { price: u64, have: u64 },
}

impl fmt::Display for BuyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BuyError::NotForSale => f.write_str("not for sale"),
            BuyError::AlreadyUnlocked => f.write_str("already unlocked"),
            BuyError::PreviousLocked { needs } => write!(f, "buy {} first", needs.name()),
            BuyError::NotEnoughPoints { price, have } => {
                write!(f, "needs {price} points, have {have}")
            }
        }
    }
}

/// Unlocks `hero` for its price; returns the points spent. On error `progress` is unchanged.
pub fn buy(progress: &mut Progress, hero: HeroId, shop: &ShopConfig) -> Result<u64, BuyError> {
    let price = shop.price(hero).ok_or(BuyError::NotForSale)?;
    if progress.is_unlocked(hero) {
        return Err(BuyError::AlreadyUnlocked);
    }
    let previous = HeroId::ORDER[hero.index() - 1];
    if !progress.is_unlocked(previous) {
        return Err(BuyError::PreviousLocked { needs: previous });
    }
    if progress.points < price {
        return Err(BuyError::NotEnoughPoints {
            price,
            have: progress.points,
        });
    }
    progress.points -= price;
    progress.unlocked += 1;
    Ok(price)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::tests::{expect_err, rejects_unknown, shipped};

    fn shop() -> ShopConfig {
        shipped("game/shop.ron")
    }

    #[test]
    fn hero_one_always_unlocked() {
        let s = shop();
        let fresh = Progress::fresh();
        assert!(fresh.is_unlocked(HeroId::Brawler));
        assert_eq!(fresh.unlocked_heroes(), &[HeroId::Brawler]);
        assert!(Progress::new(5, 0, 0).is_err());
        assert!(Progress::new(5, 4, 0).is_err());
        // Every progress any buy sequence reaches keeps the Brawler.
        let rich = s.technician + s.flyer;
        for start_unlocked in 1..=3 {
            for sequence in [
                [HeroId::Brawler, HeroId::Technician, HeroId::Flyer],
                [HeroId::Flyer, HeroId::Technician, HeroId::Flyer],
                [HeroId::Technician, HeroId::Technician, HeroId::Brawler],
            ] {
                let mut p = Progress::new(rich, start_unlocked, 0).unwrap();
                for hero in sequence {
                    let _ = buy(&mut p, hero, &s);
                    assert!(p.is_unlocked(HeroId::Brawler));
                    assert_eq!(p.unlocked_heroes()[0], HeroId::Brawler);
                }
            }
        }
        let mut p = Progress::new(rich, 1, 0).unwrap();
        assert_eq!(buy(&mut p, HeroId::Brawler, &s), Err(BuyError::NotForSale));
    }

    #[test]
    fn buy_rules() {
        let s = shop();
        let mut p = Progress::new(s.technician - 1, 1, 2).unwrap();
        let before = p.clone();
        assert_eq!(
            buy(&mut p, HeroId::Technician, &s),
            Err(BuyError::NotEnoughPoints {
                price: s.technician,
                have: s.technician - 1
            })
        );
        assert_eq!(p, before);

        let mut p = Progress::new(s.technician, 1, 2).unwrap();
        assert_eq!(buy(&mut p, HeroId::Technician, &s), Ok(s.technician));
        assert!(p.is_unlocked(HeroId::Technician));
        assert_eq!(p.points(), 0);
        assert_eq!(p.bosses_defeated(), 2);
        let before = p.clone();
        assert_eq!(
            buy(&mut p, HeroId::Technician, &s),
            Err(BuyError::AlreadyUnlocked)
        );
        assert_eq!(p, before);

        let mut p = Progress::new(s.technician + s.flyer, 1, 0).unwrap();
        let before = p.clone();
        assert_eq!(
            buy(&mut p, HeroId::Flyer, &s),
            Err(BuyError::PreviousLocked {
                needs: HeroId::Technician
            })
        );
        assert_eq!(p, before);
        assert_eq!(buy(&mut p, HeroId::Technician, &s), Ok(s.technician));
        assert_eq!(buy(&mut p, HeroId::Flyer, &s), Ok(s.flyer));
        assert_eq!(p.points(), 0);
        assert_eq!(p.unlocked_heroes(), &HeroId::ORDER);
    }

    #[test]
    fn add_fight_banks_points_and_counts_bosses() {
        let mut p = Progress::fresh();
        p.add_fight(1200);
        p.add_fight(u64::MAX);
        assert_eq!(p.points(), u64::MAX);
        assert_eq!(p.bosses_defeated(), 2);
    }

    #[test]
    fn shipped_shop_loads_and_validates() {
        let s = shop();
        s.validate().unwrap();
        assert_eq!(s.price(HeroId::Brawler), None);
    }

    #[test]
    fn shop_rejects_unknown_keys() {
        rejects_unknown::<ShopConfig>("game/shop.ron", "\n(");
    }

    #[test]
    fn shop_rejects_zero_prices() {
        let mut s = shop();
        s.technician = 0;
        expect_err(s.validate(), "technician");
        let mut s = shop();
        s.flyer = 0;
        expect_err(s.validate(), "flyer");
    }
}
