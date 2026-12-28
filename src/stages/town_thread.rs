//! A town solver on a thread of its own, so a runtime generates every other stage while a town is
//! being solved, its kernels compiled included.

use super::runtime::SiteId;
use crate::towns::{Outside, Selector, Town, TownError, TownRequest, TownSolver};
use std::collections::BTreeSet;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, TryRecvError, channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Which town a request is for: a Solve stage's index and a site, and a ticket that tells a
/// request from an earlier one for the same site that has gone stale since.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TownKey {
    pub(crate) stage: usize,
    pub(crate) site: SiteId,
    pub(crate) ticket: u64,
}

/// One town to solve, owned so it can cross to the thread.
pub(crate) struct Job {
    pub(crate) key: TownKey,
    /// The rule set of a town, or of each of a plane's templates in turn.
    pub(crate) rules: Vec<String>,
    pub(crate) seed: u64,
    pub(crate) size: (u32, u32),
    pub(crate) bottom: Option<Selector>,
    pub(crate) top: Option<Selector>,
    /// The columns a mask leaves out, with the tiles and ground they hold.
    pub(crate) outside: Option<Masked>,
    /// A plane for a Wfc stage rather than a town ([`TownRequest::flat`]).
    pub(crate) flat: bool,
}

/// The columns of a town a mask leaves out, as [`Outside`] names them, owned for the thread.
pub(crate) struct Masked {
    pub(crate) columns: Vec<(u32, u32)>,
    pub(crate) tiles: Selector,
    pub(crate) ground: Option<Selector>,
}

/// What the thread solved for a job, and the milliseconds solving it took.
pub(crate) struct Done {
    pub(crate) key: TownKey,
    /// A town, or a plane per rule set of the job in its order.
    pub(crate) town: Result<Vec<Solved>, TownError>,
    pub(crate) ms: f64,
}

/// One town or plane, and for a plane the template value each tile of its rule set stands for
/// ([`TownSolver::tile_values`]); none for a town.
pub(crate) struct Solved {
    pub(crate) town: Town,
    pub(crate) values: Vec<Option<u32>>,
}

/// The runtime's end of the town thread, which solves the jobs it is sent in order, skipping those
/// the runtime has forgotten, until the runtime drops its end, and then drops the solver before
/// the drop returns.
pub(crate) struct TownThread {
    jobs: Sender<Job>,
    /// The tickets of the jobs sent and not yet taken back that the runtime still wants.
    live: Arc<Mutex<BTreeSet<u64>>>,
    /// Behind a lock only so a runtime can be shared between the threads that generate its
    /// products; only the runtime's own thread takes from it.
    done: Mutex<Receiver<Done>>,
    thread: Option<JoinHandle<()>>,
}

impl TownThread {
    pub(crate) fn spawn(mut solver: Box<dyn TownSolver>) -> Self {
        let (jobs, taken) = channel::<Job>();
        let (sent, done) = channel::<Done>();
        let live = Arc::new(Mutex::new(BTreeSet::new()));
        let wanted = Arc::clone(&live);
        let thread = std::thread::Builder::new()
            .name("wave forge towns".to_owned())
            .spawn(move || {
                for job in taken {
                    if !wanted
                        .lock()
                        .expect("no thread panics holding the lock")
                        .contains(&job.key.ticket)
                    {
                        continue;
                    }
                    let started = Instant::now();
                    let town = job
                        .rules
                        .iter()
                        .map(|rules| solve(solver.as_mut(), &job, rules))
                        .collect();
                    let ms = started.elapsed().as_secs_f64() * 1000.0;
                    if sent
                        .send(Done {
                            key: job.key,
                            town,
                            ms,
                        })
                        .is_err()
                    {
                        return;
                    }
                }
            })
            .expect("a thread");
        Self {
            jobs,
            live,
            done: Mutex::new(done),
            thread: Some(thread),
        }
    }

    pub(crate) fn send(&self, job: Job) {
        self.lock_live().insert(job.key.ticket);
        // A thread that stopped is reported by `take`.
        let _ = self.jobs.send(job);
    }

    /// Tells the thread the jobs of `tickets` are no longer wanted, so it skips those it has not
    /// started.
    pub(crate) fn forget(&self, tickets: impl IntoIterator<Item = u64>) {
        let mut live = self.lock_live();
        for ticket in tickets {
            live.remove(&ticket);
        }
    }

    fn lock_live(&self) -> std::sync::MutexGuard<'_, BTreeSet<u64>> {
        self.live.lock().expect("no thread panics holding the lock")
    }

    /// What the thread has finished, waiting up to `wait` for the first of it.
    ///
    /// # Errors
    /// [`Stopped`] if the thread has stopped, which only a panic in the solver does.
    pub(crate) fn take(&self, wait: Duration) -> Result<Vec<Done>, Stopped> {
        let done = self.receive(wait)?;
        self.forget(done.iter().map(|done| done.key.ticket));
        Ok(done)
    }

    /// What the thread has sent back, waiting up to `wait` for the first of it.
    fn receive(&self, wait: Duration) -> Result<Vec<Done>, Stopped> {
        let finished = self.done.lock().expect("no thread panics holding the lock");
        let mut done = Vec::new();
        if wait > Duration::ZERO {
            match finished.recv_timeout(wait) {
                Ok(first) => done.push(first),
                Err(RecvTimeoutError::Timeout) => return Ok(done),
                Err(RecvTimeoutError::Disconnected) => return Err(Stopped),
            }
        }
        loop {
            match finished.try_recv() {
                Ok(next) => done.push(next),
                Err(TryRecvError::Disconnected) if done.is_empty() => return Err(Stopped),
                Err(TryRecvError::Empty | TryRecvError::Disconnected) => return Ok(done),
            }
        }
    }
}

// A GPU solver's device is torn down when the solver drops. Waiting for it here keeps it from
// running on after the thread that dropped the runtime, where a process that then exits faults
// in the driver. Runtimes with towns are dropped on the stages' threads, never an engine's main
// thread.
impl Drop for TownThread {
    fn drop(&mut self) {
        // Forgetting every job and closing the channel ends the thread's loop once the job it is
        // on is solved: the queued ones are skipped.
        self.lock_live().clear();
        let (closed, _) = channel::<Job>();
        drop(std::mem::replace(&mut self.jobs, closed));
        if let Some(thread) = self.thread.take() {
            // A solver that panicked has already been reported by `take`.
            let _ = thread.join();
        }
    }
}

/// The town thread stopped, which only a panic in the solver makes it do.
#[derive(Debug)]
pub(crate) struct Stopped;

/// Solves `job` with the rule set `rules`, with the template values of its tiles for a plane.
fn solve(solver: &mut dyn TownSolver, job: &Job, rules: &str) -> Result<Solved, TownError> {
    let town = solver.solve(&TownRequest {
        rules,
        seed: job.seed,
        size: job.size,
        bottom: job.bottom.as_ref(),
        top: job.top.as_ref(),
        outside: job.outside.as_ref().map(|masked| Outside {
            columns: &masked.columns,
            tiles: &masked.tiles,
            ground: masked.ground.as_ref(),
        }),
        flat: job.flat,
    })?;
    let values = if job.flat {
        solver.tile_values(rules)?
    } else {
        Vec::new()
    };
    Ok(Solved { town, values })
}
