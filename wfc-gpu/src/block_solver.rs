//! The block solver: one workgroup per region, one submission per batch.

use crate::backend::{BackendError, BufferUsage, ComputeBackend};
use crate::error::GpuError;
use crate::kernel::{ENTRY, KernelSpec, Params, STATS_WORDS, SolverConfig};
use std::collections::HashMap;
use std::sync::Arc;
use wfc_core::{
    BatchResult, Domains, JobId, RegionBatch, RegionShape, RegionStats, RegionStatus, Ruleset,
    Solver, SolverError,
};

/// Where a region's statistics record keeps its step count.
const STEPS: usize = 5;
/// Where it keeps how far the region has come, and what that holds once the region is done.
const PROGRESS: usize = 9;
const FINISHED: u32 = u32::MAX;

/// Words of a `u32` buffer, as bytes.
const fn bytes(words: u32) -> u64 {
    words as u64 * 4
}

/// Solves regions on a compute backend, one workgroup each.
pub struct BlockSolver<B: ComputeBackend> {
    backend: B,
    ruleset: Arc<Ruleset>,
    config: SolverConfig,
    /// One kernel per batch capacity and region shape: a pipeline and buffers sized for the
    /// capacity. Building one is far more expensive than a dispatch, so they are kept;
    /// [`BlockSolver::warm`] builds them before a run needs them.
    kernels: HashMap<(u32, RegionShape), Kernel<B>>,
    /// The compiled pipelines, by region shape. A pipeline depends on the shape alone, not on how
    /// many regions a batch holds, so every capacity of one shape shares it, and compiling, which
    /// takes seconds on some drivers, happens once per shape.
    pipelines: HashMap<RegionShape, Arc<B::Pipeline>>,
    /// The buffers every capacity of a shape shares, since only one batch runs at a time.
    shared: HashMap<RegionShape, Shared<B>>,
    compilation: Compilation,
    running: Option<InFlight<B>>,
    next_job: u64,
}

/// What compiling kernels has cost a solver: the pipelines it compiled and the milliseconds that
/// took. A kernel compiles on first use unless [`BlockSolver::warm`] compiled it ahead.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Compilation {
    /// How many pipelines the solver has compiled.
    pub pipelines: u32,
    /// The wall-clock time compiling them took, in milliseconds. Pipelines compiled together on
    /// several threads count once.
    pub ms: f64,
}

/// One compiled specialisation and the buffers it binds.
struct Kernel<B: ComputeBackend> {
    spec: KernelSpec,
    capacity: u32,
    pipeline: Arc<B::Pipeline>,
    binding: B::Binding,
    init: B::Buffer,
    params: B::Buffer,
    ids: B::Buffer,
    seeds: B::Buffer,
    out: B::Buffer,
    stats: B::Buffer,
    out_readback: B::Buffer,
    stats_readback: B::Buffer,
}

/// The buffers of a region shape that every batch capacity binds: the rule table, the weights,
/// and the checkpoint ring, which the host never reads and only the running batch writes, sized
/// for the largest capacity built so far.
struct Shared<B: ComputeBackend> {
    capacity: u32,
    rules: B::Buffer,
    weights: B::Buffer,
    snaps: B::Buffer,
}

/// A dispatch waiting for the device.
struct InFlight<B: ComputeBackend> {
    job: JobId,
    key: (u32, RegionShape),
    submission: B::Submission,
    regions: u32,
}

impl<B: ComputeBackend> BlockSolver<B> {
    /// A solver for `ruleset` on `backend`.
    ///
    /// # Errors
    /// If the configuration asks for more invocations than the device allows.
    pub fn new(backend: B, ruleset: Arc<Ruleset>, config: SolverConfig) -> Result<Self, GpuError> {
        let limits = backend.limits();
        if config.invocations > limits.invocations_per_workgroup {
            return Err(GpuError::Invocations {
                wanted: config.invocations,
                available: limits.invocations_per_workgroup,
            });
        }
        Ok(Self {
            backend,
            ruleset,
            config,
            kernels: HashMap::new(),
            pipelines: HashMap::new(),
            shared: HashMap::new(),
            compilation: Compilation::default(),
            running: None,
            next_job: 1,
        })
    }

    /// The backend it runs on.
    #[must_use]
    pub const fn backend(&self) -> &B {
        &self.backend
    }

    /// How it runs a region.
    #[must_use]
    pub const fn config(&self) -> &SolverConfig {
        &self.config
    }

    /// The rule set it solves.
    #[must_use]
    pub fn ruleset(&self) -> &Arc<Ruleset> {
        &self.ruleset
    }

    /// How many pipelines it has compiled, and the milliseconds that took.
    #[must_use]
    pub const fn compilation(&self) -> Compilation {
        self.compilation
    }

    /// Compiles the kernels a run will need, so the first batch does not pay for it: the pipelines
    /// of different shapes at once, each on a thread of its own, since a driver takes seconds over
    /// one. What [`BlockSolver::compilation`] counts is the time that took on the clock.
    ///
    /// # Errors
    /// If a kernel does not compile or does not fit the device.
    pub fn warm(&mut self, shapes: &[(u32, RegionShape)]) -> Result<(), GpuError> {
        let mut missing: Vec<(RegionShape, String)> = Vec::new();
        for &(_, region) in shapes {
            if self.pipelines.contains_key(&region)
                || missing.iter().any(|(known, _)| *known == region)
            {
                continue;
            }
            let spec = KernelSpec::new(region, &self.ruleset, &self.config)
                .fitted(&self.backend.limits())
                .map_err(|(needed, available)| GpuError::WorkgroupStorage { needed, available })?;
            missing.push((region, spec.wgsl()));
        }
        let compiling = std::time::Instant::now();
        let backend = &self.backend;
        let compiled: Vec<(RegionShape, Result<B::Pipeline, BackendError>)> =
            std::thread::scope(|scope| {
                // Every thread is spawned before any is joined, so the kernels compile at once.
                #[expect(
                    clippy::needless_collect,
                    reason = "collecting spawns every thread before the first join"
                )]
                let handles: Vec<_> = missing
                    .iter()
                    .map(|(region, wgsl)| {
                        scope.spawn(move || (*region, backend.create_pipeline(wgsl, ENTRY)))
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|handle| handle.join().expect("a compiling thread"))
                    .collect()
            });
        for (region, pipeline) in compiled {
            self.pipelines.insert(region, Arc::new(pipeline?));
            self.compilation.pipelines += 1;
        }
        self.compilation.ms += compiling.elapsed().as_secs_f64() * 1000.0;
        // The shared buffers are sized for each shape's largest capacity first, so building the
        // smaller ones never grows them.
        for &(regions, region) in shapes {
            let largest = shapes
                .iter()
                .filter(|&&(_, other)| other == region)
                .map(|&(regions, _)| capacity_for(regions))
                .max()
                .expect("the shape itself is among them");
            let spec = KernelSpec::new(region, &self.ruleset, &self.config)
                .fitted(&self.backend.limits())
                .map_err(|(needed, available)| GpuError::WorkgroupStorage { needed, available })?;
            self.ensure_shared(&spec, largest)?;
            self.ensure_kernel(capacity_for(regions), region)?;
        }
        Ok(())
    }

    /// Starts a batch with parameters of your own, for example propagation without any collapse.
    ///
    /// # Errors
    /// As [`Solver::start`].
    pub fn start_with(&mut self, batch: RegionBatch, params: Params) -> Result<JobId, SolverError> {
        if self.running.is_some() {
            return Err(SolverError::Busy);
        }
        if !batch.is_well_formed() {
            return Err(SolverError::Malformed(format!(
                "{} ids, {} seeds and {} cells for regions of {} cells",
                batch.ids.len(),
                batch.seeds.len(),
                batch.init.cells(),
                batch.region.cells()
            )));
        }
        if batch.is_empty() {
            return Err(SolverError::Malformed("an empty batch".to_owned()));
        }
        let regions = batch.len() as u32;
        // A shape whose kernel does not fit the device at all is refused below, by how much
        // workgroup memory it needs.
        if let Some(limit) = self.batch_limit(batch.region)
            && regions > limit.min(self.max_batch())
        {
            return Err(SolverError::BatchTooLarge {
                regions: batch.len(),
                max: limit.min(self.max_batch()),
            });
        }
        if batch.init.words_per_cell() != self.ruleset.words_per_cell() {
            return Err(SolverError::Malformed(format!(
                "domains of {} words per cell for a rule set of {}",
                batch.init.words_per_cell(),
                self.ruleset.words_per_cell()
            )));
        }
        let key = (capacity_for(regions), batch.region);
        self.ensure_kernel(key.0, key.1)
            .map_err(GpuError::into_solver)?;
        let submission = {
            let kernel = &self.kernels[&key];
            let backend = &self.backend;
            backend.write(&kernel.init, 0, batch.init.as_words());
            backend.write(&kernel.ids, 0, &batch.ids);
            backend.write(&kernel.seeds, 0, &batch.seeds);
            backend.write(&kernel.params, 0, bytemuck::cast_slice(&[params]));
            // A kernel's buffers outlive its batches, so a record left over from the last one would
            // pass for this one's if the device dropped the work. A region marks its record once it
            // is finished, so one not marked is a region never reported.
            // Word 0 is a portfolio's lowest solved region, none yet.
            let mut cleared = vec![0; 1 + (STATS_WORDS * regions) as usize];
            cleared[0] = u32::MAX;
            backend.write(&kernel.stats, 0, &cleared);
            backend
                .dispatch(
                    &kernel.pipeline,
                    &kernel.binding,
                    regions,
                    params.slices.max(1),
                    &[
                        (&kernel.out, &kernel.out_readback),
                        (&kernel.stats, &kernel.stats_readback),
                    ],
                )
                .map_err(|error| SolverError::Backend(error.to_string()))?
        };
        let job = JobId(self.next_job);
        self.next_job += 1;
        self.running = Some(InFlight {
            job,
            key,
            submission,
            regions,
        });
        Ok(job)
    }

    /// Whether a region of this shape fits the device: how much workgroup memory a region needs
    /// grows with its cells and its rule set, so a caller widening a halo has to ask.
    #[must_use]
    pub fn fits(&self, region: RegionShape) -> bool {
        self.batch_limit(region).is_some_and(|regions| regions > 0)
    }

    /// How many regions of `region` a batch's buffers hold within the device's binding limit, or
    /// `None` for a shape whose kernel does not fit the device at all.
    fn batch_limit(&self, region: RegionShape) -> Option<u32> {
        let limits = self.backend.limits();
        let spec = KernelSpec::new(region, &self.ruleset, &self.config)
            .fitted(&limits)
            .ok()?;
        // A batch's capacity is a power of two, so a limit between two holds the lower.
        let per_region = bytes(spec.snapshot_words().max(spec.domain_words()));
        let regions = u32::try_from(limits.storage_binding / per_region).unwrap_or(u32::MAX);
        Some(if regions == 0 {
            0
        } else {
            1 << regions.ilog2()
        })
    }

    /// Whether the backend can answer [`Solver::poll`] without blocking. A caller that must stay
    /// responsive and gets `false` should drive the solver from a worker thread.
    #[must_use]
    pub fn can_poll(&self) -> bool {
        self.backend.can_poll()
    }

    /// Compiles the kernel for this capacity and shape unless it is already there.
    fn ensure_kernel(&mut self, capacity: u32, region: RegionShape) -> Result<(), GpuError> {
        if !self.kernels.contains_key(&(capacity, region)) {
            let kernel = self.build(capacity, region)?;
            self.kernels.insert((capacity, region), kernel);
        }
        Ok(())
    }

    fn build(&mut self, capacity: u32, region: RegionShape) -> Result<Kernel<B>, GpuError> {
        let spec = KernelSpec::new(region, &self.ruleset, &self.config)
            .fitted(&self.backend.limits())
            .map_err(|(needed, available)| GpuError::WorkgroupStorage { needed, available })?;
        let pipeline = if let Some(pipeline) = self.pipelines.get(&region) {
            Arc::clone(pipeline)
        } else {
            let compiling = std::time::Instant::now();
            let pipeline = Arc::new(self.backend.create_pipeline(&spec.wgsl(), ENTRY)?);
            self.compilation.pipelines += 1;
            self.compilation.ms += compiling.elapsed().as_secs_f64() * 1000.0;
            self.pipelines.insert(region, Arc::clone(&pipeline));
            pipeline
        };
        let domains = spec.domain_words() * capacity;
        self.ensure_shared(&spec, capacity)?;
        let init = self
            .backend
            .create_buffer(bytes(domains), BufferUsage::Input)?;
        let out = self
            .backend
            .create_buffer(bytes(domains), BufferUsage::Output)?;
        let stats = self
            .backend
            .create_buffer(bytes(1 + STATS_WORDS * capacity), BufferUsage::Output)?;
        let params = self
            .backend
            .create_buffer(size_of::<Params>() as u64, BufferUsage::Uniform)?;
        let ids = self
            .backend
            .create_buffer(bytes(capacity), BufferUsage::Input)?;
        let seeds = self
            .backend
            .create_buffer(bytes(capacity), BufferUsage::Input)?;
        let out_readback = self
            .backend
            .create_buffer(bytes(domains), BufferUsage::Readback)?;
        let stats_readback = self
            .backend
            .create_buffer(bytes(1 + STATS_WORDS * capacity), BufferUsage::Readback)?;
        let shared = &self.shared[&region];
        // Binding order is the kernel's binding order.
        let binding = self.backend.create_binding(
            &pipeline,
            &[
                &shared.rules,
                &init,
                &out,
                &stats,
                &params,
                &shared.weights,
                &shared.snaps,
                &ids,
                &seeds,
            ],
        )?;
        Ok(Kernel {
            spec,
            capacity,
            pipeline,
            binding,
            init,
            params,
            ids,
            seeds,
            out,
            stats,
            out_readback,
            stats_readback,
        })
    }

    /// Makes the buffers every capacity of `spec`'s shape shares, with a checkpoint ring for at
    /// least `capacity` regions, unless they are there. A ring too small is replaced by one this
    /// large, and the kernels already built for the shape are bound to it again.
    fn ensure_shared(&mut self, spec: &KernelSpec, capacity: u32) -> Result<(), GpuError> {
        let region = spec.region();
        if self
            .shared
            .get(&region)
            .is_some_and(|shared| shared.capacity >= capacity)
        {
            return Ok(());
        }
        let snaps = self.backend.create_buffer(
            bytes(spec.snapshot_words() * capacity),
            BufferUsage::Scratch,
        )?;
        let shared = if let Some(old) = self.shared.remove(&region) {
            Shared {
                capacity,
                snaps,
                ..old
            }
        } else {
            let rules = self
                .backend
                .create_buffer(bytes(spec.rule_words()), BufferUsage::Input)?;
            self.backend
                .write(&rules, 0, self.ruleset.table().as_words());
            let weights = self
                .backend
                .create_buffer(bytes(self.ruleset.num_tiles()), BufferUsage::Input)?;
            self.backend.write(&weights, 0, self.ruleset.weights());
            Shared {
                capacity,
                rules,
                weights,
                snaps,
            }
        };
        for kernel in self
            .kernels
            .iter_mut()
            .filter(|((_, shape), _)| *shape == region)
            .map(|(_, kernel)| kernel)
        {
            kernel.binding = self.backend.create_binding(
                &kernel.pipeline,
                &[
                    &shared.rules,
                    &kernel.init,
                    &kernel.out,
                    &kernel.stats,
                    &kernel.params,
                    &shared.weights,
                    &shared.snaps,
                    &kernel.ids,
                    &kernel.seeds,
                ],
            )?;
        }
        self.shared.insert(region, shared);
        Ok(())
    }

    /// Reads a finished dispatch back.
    fn collect(&self, running: InFlight<B>) -> Result<BatchResult, SolverError> {
        let kernel = &self.kernels[&running.key];
        let mut stats = vec![0u32; 1 + (STATS_WORDS * kernel.capacity) as usize];
        let mut words = vec![0u32; (kernel.spec.domain_words() * kernel.capacity) as usize];
        let backend = &self.backend;
        backend
            .read(&kernel.stats_readback, &mut stats)
            .map_err(|error| SolverError::Backend(error.to_string()))?;
        backend
            .read(&kernel.out_readback, &mut words)
            .map_err(|error| SolverError::Backend(error.to_string()))?;
        let mut statuses = Vec::with_capacity(running.regions as usize);
        let mut per_region = Vec::with_capacity(running.regions as usize);
        for region in 0..running.regions {
            let record = &stats[1 + (region * STATS_WORDS) as usize..][..STATS_WORDS as usize];
            if record[PROGRESS] != FINISHED {
                return Err(SolverError::NoReport { region });
            }
            statuses.push(match record[0] {
                0 => RegionStatus::Solved,
                1 => RegionStatus::Exhausted,
                2 => RegionStatus::StepCap,
                3 => RegionStatus::BorderContradiction,
                // The kernel restored a checkpoint holding an empty cell, which the rules cannot
                // cause: it is a bug in the checkpoint ring, so it fails the batch loudly.
                4 => return Err(SolverError::BadCheckpoint { region }),
                5 => RegionStatus::Superseded,
                // Sweeps far past the budget without deciding anything: propagation that does not
                // settle, which the rules cannot cause.
                6 => {
                    return Err(SolverError::Backend(format!(
                        "region {region} swept {} steps for {} steps of work without settling",
                        record[STEPS], record[8]
                    )));
                }
                status => {
                    return Err(SolverError::Backend(format!(
                        "region {region} reported status {status}, which the kernel never writes"
                    )));
                }
            });
            per_region.push(RegionStats {
                sweeps: record[1],
                collapses: record[2],
                restarts: record[3],
                steps: record[STEPS],
                backtracks: record[6],
                tries: record[7],
                work: record[8],
                contradiction_cell: (record[4] != u32::MAX).then_some(record[4]),
            });
        }
        words.truncate((kernel.spec.domain_words() * running.regions) as usize);
        let domains = Domains::from_words(
            kernel.spec.region().cells() * running.regions,
            self.ruleset.words_per_cell(),
            words,
        )
        .map_err(|error| SolverError::Backend(error.to_string()))?;
        Ok(BatchResult {
            statuses,
            stats: per_region,
            domains,
        })
    }
}

impl<B: ComputeBackend> Solver for BlockSolver<B> {
    fn max_batch(&self) -> u32 {
        self.config.max_batch.min(self.backend.limits().workgroups)
    }

    fn max_batch_for(&self, region: RegionShape) -> u32 {
        self.batch_limit(region)
            .map_or(0, |limit| limit.min(self.max_batch()))
    }

    fn accepts(&self, region: RegionShape) -> bool {
        self.fits(region)
    }

    fn warm(&mut self, shapes: &[(u32, RegionShape)]) -> Result<(), SolverError> {
        Self::warm(self, shapes).map_err(GpuError::into_solver)
    }

    fn start(&mut self, batch: RegionBatch) -> Result<JobId, SolverError> {
        let mut params = Params::solve(&self.config);
        if let Some(budget) = batch.budget {
            params.max_attempts = budget.max_attempts;
            params.max_steps = budget.max_steps;
        }
        params.portfolio = u32::from(batch.portfolio);
        self.start_with(batch, params)
    }

    fn poll(&mut self, job: JobId) -> Result<Option<BatchResult>, SolverError> {
        let running = match self.running.take() {
            Some(running) if running.job == job => running,
            Some(other) => {
                self.running = Some(other);
                return Err(SolverError::UnknownJob(job));
            }
            None => return Err(SolverError::UnknownJob(job)),
        };
        let done = self
            .backend
            .is_done(&running.submission)
            .map_err(|error| SolverError::Backend(error.to_string()))?;
        if !done {
            self.running = Some(running);
            return Ok(None);
        }
        self.collect(running).map(Some)
    }

    fn wait(&mut self, job: JobId) -> Result<BatchResult, SolverError> {
        let running = match self.running.take() {
            Some(running) if running.job == job => running,
            Some(other) => {
                self.running = Some(other);
                return Err(SolverError::UnknownJob(job));
            }
            None => return Err(SolverError::UnknownJob(job)),
        };
        self.backend
            .wait(&running.submission)
            .map_err(|error| SolverError::Backend(error.to_string()))?;
        self.collect(running)
    }
}

/// Batch capacities go in powers of two, so a run of varying batch sizes reuses a handful of
/// kernels instead of compiling one per size.
fn capacity_for(regions: u32) -> u32 {
    regions.max(1).next_power_of_two()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capacities_are_powers_of_two() {
        assert_eq!(capacity_for(0), 1);
        assert_eq!(capacity_for(1), 1);
        assert_eq!(capacity_for(5), 8);
        assert_eq!(capacity_for(64), 64);
        assert_eq!(capacity_for(65), 128);
    }
}
