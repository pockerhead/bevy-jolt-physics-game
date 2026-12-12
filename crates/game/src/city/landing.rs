//! Index-ordered landing of results that complete in any order (pure, no ECS).

use std::collections::BTreeMap;

/// Collects results for indices `0..len` and releases them strictly in index order, so entity and
/// asset creation never depends on which task finished first.
#[derive(Debug)]
pub struct OrderedLanding<T> {
    next: u32,
    len: u32,
    pending: BTreeMap<u32, T>,
}

impl<T> OrderedLanding<T> {
    pub fn new(len: u32) -> Self {
        Self {
            next: 0,
            len,
            pending: BTreeMap::new(),
        }
    }

    /// True if `index` is in range, not yet drained and not pending.
    pub fn is_open(&self, index: u32) -> bool {
        index >= self.next && index < self.len && !self.pending.contains_key(&index)
    }

    /// Stores the result for `index`.
    ///
    /// # Panics
    /// If `index` is out of range or already inserted (pending or drained).
    pub fn insert(&mut self, index: u32, value: T) {
        assert!(
            index < self.len,
            "OrderedLanding: index {index} out of range 0..{}",
            self.len
        );
        assert!(
            index >= self.next && !self.pending.contains_key(&index),
            "OrderedLanding: index {index} inserted twice"
        );
        self.pending.insert(index, value);
    }

    /// Stores `value` for an undrained `index`, overwriting a pending result. Returns false (and
    /// drops `value`) if the cursor has already passed `index`.
    ///
    /// # Panics
    /// If `index` is out of range.
    pub fn replace(&mut self, index: u32, value: T) -> bool {
        assert!(
            index < self.len,
            "OrderedLanding: index {index} out of range 0..{}",
            self.len
        );
        if index < self.next {
            return false;
        }
        self.pending.insert(index, value);
        true
    }

    /// Removes and returns up to `limit` results with consecutive indices starting at the cursor.
    pub fn drain_ready(&mut self, limit: usize) -> Vec<(u32, T)> {
        let mut out = Vec::new();
        while out.len() < limit {
            let Some(value) = self.pending.remove(&self.next) else {
                break;
            };
            out.push((self.next, value));
            self.next += 1;
        }
        out
    }

    /// Number of indices drained so far.
    pub fn drained(&self) -> u32 {
        self.next
    }

    pub fn len(&self) -> u32 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Every index has been drained.
    pub fn is_done(&self) -> bool {
        self.next == self.len
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn drain_all(landing: &mut OrderedLanding<Result<u32, u32>>) -> Vec<u32> {
        landing
            .drain_ready(usize::MAX)
            .into_iter()
            .map(|(i, _)| i)
            .collect()
    }

    #[test]
    fn reverse_insert_drains_in_index_order() {
        let n = 16;
        let mut landing: OrderedLanding<Result<u32, u32>> = OrderedLanding::new(n);
        for i in (1..n).rev() {
            landing.insert(i, Ok(i));
            assert!(
                landing.drain_ready(usize::MAX).is_empty(),
                "gap at 0 must block"
            );
        }
        landing.insert(0, Ok(0));
        let drained = landing.drain_ready(usize::MAX);
        assert_eq!(
            drained.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
            (0..n).collect::<Vec<_>>()
        );
        assert!(drained.iter().all(|(i, v)| *v == Ok(*i)));
        assert!(landing.is_done());
    }

    #[test]
    fn shuffled_insert_with_errors_drains_in_order() {
        // Fixed permutation of 0..10 (no RNG needed for a deterministic shuffle).
        let order = [7u32, 2, 9, 0, 5, 1, 8, 3, 6, 4];
        let mut landing = OrderedLanding::new(10);
        let mut seen = Vec::new();
        for &i in &order {
            let value = if i % 3 == 0 { Err(i) } else { Ok(i) };
            landing.insert(i, value);
            seen.extend(drain_all(&mut landing));
        }
        assert_eq!(seen, (0..10).collect::<Vec<_>>());
        assert!(landing.is_done());
    }

    #[test]
    fn gap_stops_draining_and_limit_is_respected() {
        let mut landing = OrderedLanding::new(5);
        landing.insert(0, Ok(0));
        landing.insert(1, Err(1));
        landing.insert(3, Ok(3));
        assert_eq!(landing.drain_ready(1).len(), 1);
        assert_eq!(drain_all(&mut landing), vec![1]);
        assert_eq!(landing.drained(), 2);
        assert!(!landing.is_done());
        assert!(landing.is_open(2) && !landing.is_open(3) && !landing.is_open(1));
        landing.insert(2, Ok(2));
        assert_eq!(drain_all(&mut landing), vec![2, 3]);
        landing.insert(4, Ok(4));
        assert_eq!(drain_all(&mut landing), vec![4]);
        assert!(landing.is_done() && !landing.is_open(5));
    }

    #[test]
    fn replace_fills_open_overwrites_pending_and_skips_drained() {
        let mut landing = OrderedLanding::new(3);
        landing.insert(0, Ok(0));
        landing.insert(1, Ok(1));
        assert_eq!(drain_all(&mut landing), vec![0, 1]);
        assert!(!landing.replace(0, Err(0)), "drained index must not reopen");
        landing.insert(2, Ok(2));
        assert!(landing.replace(2, Err(2)), "pending index is overwritten");
        let drained = landing.drain_ready(usize::MAX);
        assert_eq!(drained, vec![(2, Err(2))]);
        assert!(landing.is_done());
        let mut open: OrderedLanding<Result<u32, u32>> = OrderedLanding::new(1);
        assert!(open.replace(0, Err(0)), "open index is filled");
        assert_eq!(open.drain_ready(usize::MAX), vec![(0, Err(0))]);
    }

    #[test]
    fn empty_landing_is_done() {
        let landing: OrderedLanding<()> = OrderedLanding::new(0);
        assert!(landing.is_done() && landing.is_empty());
    }

    #[test]
    #[should_panic(expected = "inserted twice")]
    fn duplicate_pending_panics() {
        let mut landing = OrderedLanding::new(3);
        landing.insert(1, ());
        landing.insert(1, ());
    }

    #[test]
    #[should_panic(expected = "inserted twice")]
    fn duplicate_drained_panics() {
        let mut landing = OrderedLanding::new(3);
        landing.insert(0, ());
        landing.drain_ready(usize::MAX);
        landing.insert(0, ());
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn out_of_range_panics() {
        let mut landing = OrderedLanding::new(3);
        landing.insert(3, ());
    }
}
