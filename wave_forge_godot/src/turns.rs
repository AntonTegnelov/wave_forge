//! Which of the node's works a frame does, so their time budgets do not all land on one frame.
//!
//! Each work stops at a budget of its own, but a player entering a chunk makes near ground, far
//! ground, bodies, grass and placements due together, and their budgets add up to a slow frame
//! (docs/research/measurements.md, E94).

/// How much of a frame may be spent before a work waits for a later one, in milliseconds.
const FRAME_MS: f64 = 2.0;

/// A work that can wait for a later frame, in the order a frame does them.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Work {
    FarChunks,
    FarGroups,
    Bodies,
    Grass,
    Placements,
}

/// How many frames in a row each work has waited.
#[derive(Debug, Default)]
pub(crate) struct Turns {
    waited: [u32; 5],
    /// Whether this frame has done a work past its time already.
    late: bool,
}

impl Turns {
    /// Begins a frame.
    pub(crate) const fn begin(&mut self) {
        self.late = false;
    }

    /// Whether `work` gets its turn in this frame, of which `spent_ms` are spent: always while
    /// there is time, and past it only the one that has waited the longest, so that each is done
    /// every few frames however busy they are.
    pub(crate) fn take(&mut self, work: Work, spent_ms: f64) -> bool {
        let waited = self.waited[work as usize];
        let longest = waited > 0 && self.waited.iter().all(|&other| other <= waited);
        let in_time = spent_ms < FRAME_MS;
        let turn = in_time || (longest && !self.late);
        self.late |= !in_time && turn;
        self.waited[work as usize] = if turn { 0 } else { waited + 1 };
        turn
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [Work; 5] = [
        Work::FarChunks,
        Work::FarGroups,
        Work::Bodies,
        Work::Grass,
        Work::Placements,
    ];

    /// How many works a frame that began with `spent_ms` already spent does.
    fn done(turns: &mut Turns, spent_ms: f64) -> Vec<usize> {
        turns.begin();
        ALL.into_iter()
            .filter(|&work| turns.take(work, spent_ms))
            .map(|work| work as usize)
            .collect()
    }

    #[test]
    fn a_frame_with_time_left_does_every_work() {
        assert_eq!(done(&mut Turns::default(), 0.5), [0, 1, 2, 3, 4]);
    }

    #[test]
    fn busy_frames_do_at_most_one_work_each_and_every_work_in_turn() {
        let mut turns = Turns::default();

        let frames: Vec<Vec<usize>> = (0..15).map(|_| done(&mut turns, FRAME_MS)).collect();

        assert!(frames.iter().all(|done| done.len() <= 1), "{frames:?}");
        for work in 0..ALL.len() {
            let times = frames
                .iter()
                .flatten()
                .filter(|&&done| done == work)
                .count();
            assert!(
                times >= 2,
                "work {work} was done {times} times in {frames:?}"
            );
        }
    }
}
