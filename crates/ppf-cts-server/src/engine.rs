// File: crates/ppf-cts-server/src/engine.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// `ServerEngine`: tokio-friendly state holder + dispatcher.
// Replaces server/engine.py's `ServerEngine` class.
//
// Concurrency model:
//   * `state` is held under a `parking_lot::RwLock` so multi-reader
//     queries (status responses) don't block each other.
//   * `dispatch(event)` acquires the write lock for the duration of
//     the pure transition, replaces the snapshot, releases the lock,
//     and returns the produced effects to the caller.
//   * Effect *execution* is the executor's responsibility, NOT the
//     engine's. This keeps the engine cancellation-token-free and
//     makes it trivially testable in pure Rust.
//   * `cancel_token` holds the cooperative-cancellation handle for an
//     in-flight build. `DoSpawnBuild` mints + stores a fresh token;
//     `DoCancelBuild` calls `.cancel()` on it. Replaces the
//     ctypes.PyThreadState_SetAsyncExc thread-kill in the Python
//     reference (see CancelHandle in ppf-cts-core::cancel).

use std::sync::{Arc, OnceLock, Weak};
use std::time::Duration;

use parking_lot::{Mutex, RwLock};
use ppf_cts_core::cancel::CancelHandle;
use ppf_cts_core::effects::Effect;
use ppf_cts_core::events::Event;
use ppf_cts_core::state::{Build, ServerState, Solver};
use ppf_cts_core::transitions::transition;

use crate::config::EngineConfig;
use crate::executor::EffectExecutor;
use tokio::time::Instant;

#[derive(Clone)]
pub struct ServerEngine {
    inner: Arc<EngineInner>,
}

struct EngineInner {
    state: RwLock<Held>,
    config: EngineConfig,
    /// Cancellation control for the in-flight build, kept under a
    /// single mutex so install/cancel/clear are atomic with respect
    /// to each other. The `pending` flag latches a cancel that
    /// arrives in the gap between `BuildRequested` dispatch and the
    /// executor's call to `install_cancel_handle`, so the next build
    /// observes the cancel instead of silently ignoring it.
    cancel: Arc<Mutex<CancelState>>,
    /// Weak handle to the active executor, set once at startup by
    /// `attach_executor`. Re-entrant effect handlers (build pipeline,
    /// solver launch, save/quit) upgrade this to dispatch follow-up
    /// events through the same executor that processed the original
    /// effect, instead of minting a stateless `DefaultExecutor`. Held
    /// as `Weak` to avoid the engine→executor→... cycle when an
    /// executor implementation captures an `Arc<ServerEngine>`
    /// internally; the embedder owns the `Arc<dyn EffectExecutor>`
    /// for the process lifetime so the upgrade is expected to
    /// succeed during normal operation.
    executor: OnceLock<Weak<dyn EffectExecutor>>,
    /// When the server last had a client: the moment its last request
    /// ended, and how many requests are open now. `serve::stop_when_idle`
    /// reads it, and work in progress restarts it (`mark_busy`).
    activity: Mutex<ActivityClock>,
    /// Woken when a launch's outcome is told.
    launch_told: tokio::sync::Notify,
    /// Held while a launch makes the project's session (its folder, logs and
    /// a save request carried over) up to the spawn, and while a kill or a
    /// delete of the project's files is carried out. A Delete accepted in a
    /// launch's last look and its spawn otherwise had its folder made again
    /// under it, or failed to remove it as the logs were written.
    project_files: tokio::sync::Mutex<()>,
}

/// The state, and which run it speaks of. `epoch` moves whenever the state
/// stops speaking of the run it spoke of: the project changes, a run begins
/// or ends, a build begins, which clears the last run's status record, or,
/// with no run in flight, an upload replaces the payload that record's build
/// was made from. The
/// monitor decides a verdict on a snapshot and reads files before it
/// dispatches it, while requests are handled on other threads; the verdict
/// carries the epoch of its snapshot ([`ServerEngine::dispatch_in_epoch`])
/// and is dropped once that has moved, so it cannot end a run started
/// meanwhile, land on another project, or report a run over the build that
/// replaced it.
///
/// `version` moves with every change of the state. A request reads the
/// project's files for the state it read, and applies what it read only to
/// that same state ([`ServerEngine::select_and_request`]).
struct Held {
    state: ServerState,
    epoch: u64,
    version: u64,
    /// The launch the last Start or Resume asked for, until its
    /// `DoLaunchSolver` takes it ([`ServerEngine::take_launch`]).
    launch: Option<PendingLaunch>,
    /// The number of the last launch recorded (`PendingLaunch::seq`).
    launches: u64,
    /// The project root and number of the last launch recorded, until the
    /// `DoLaunchSolver` that took it has carried it out
    /// ([`ServerEngine::launch_done`]) or a later launch is recorded: the
    /// record of the run before it on disk is superseded, and goes as that
    /// launch begins ([`ServerEngine::supersedes`]).
    superseding: Option<(String, u64)>,
    /// What the latest launches came to, by their number, oldest first: at
    /// most [`OUTCOMES_KEPT`].
    outcomes: std::collections::VecDeque<(u64, LaunchOutcome)>,
    /// The build's cancel slot, shared with [`EngineInner::cancel`], so that
    /// a build request resets it as it is applied.
    cancel: Arc<Mutex<CancelState>>,
    /// The project folders a delete is still removing, once per delete.
    deleting: Vec<String>,
    /// The server is shutting down ([`ServerEngine::begin_shutdown`]).
    shutting_down: bool,
}

/// How many launch outcomes are kept for the answers waiting on them.
const OUTCOMES_KEPT: usize = 64;

/// What a launch a Start or Resume asked for came to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LaunchOutcome {
    /// A solver was spawned for the run.
    Spawned,
    /// A run of the project started outside the server was found at work,
    /// and the state follows it: no solver was started for the request.
    Followed,
    /// No solver was started: the launch was refused or failed (the state's
    /// error says why), the run was ended before the launch was carried out,
    /// or a later Start or Resume replaced the launch before it was.
    NotStarted,
}

/// Where a launch is, read by the answer to the request that asked for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LaunchProgress {
    /// Not taken by a `DoLaunchSolver` (nothing carries it out yet), or too
    /// old to be known.
    Untaken,
    /// Taken and being carried out.
    InFlight,
    Done(LaunchOutcome),
}

/// A launch, with the run it is for: the state the Start or Resume left and
/// its epoch, read in the transition that asked for the launch.
#[cfg_attr(feature = "replay", derive(Clone))]
pub(crate) struct PendingLaunch {
    pub state: ServerState,
    pub epoch: u64,
    pub resume_from: Option<i32>,
    /// The launch's number, by which its outcome is told
    /// ([`ServerEngine::launch_carried_out`]).
    pub seq: u64,
}

impl Held {
    fn replace(&mut self, new: ServerState) {
        let active = |s: &ServerState| matches!(s.solver, Solver::Running | Solver::Saving);
        let building = |s: &ServerState| s.build == Build::Building;
        let old = &self.state;
        // At rest the state speaks of the record beside the payload's build,
        // and an upload replaces that payload: a verdict or an adoption the
        // monitor decided on before it (reading the build marker the upload
        // then removed) is not about the state after it. A run in flight takes
        // no upload, and an id re-read from disk under it (a selection of its
        // project) leaves it the same run, whose launch keeps its epoch.
        let new_payload_at_rest =
            !active(old) && !active(&new) && old.upload_id != new.upload_id;
        if old.name != new.name
            || old.root != new.root
            || active(old) != active(&new)
            || (building(&new) && !building(old))
            || new_payload_at_rest
        {
            self.epoch += 1;
        }
        self.version += 1;
        self.state = new;
    }

    /// The transition of `event`, applied. A launch it asks for is recorded
    /// with the state and epoch it leaves: a run begins in this transition,
    /// so any launch recorded before is for a run that has ended.
    fn apply(&mut self, event: Event) -> Vec<Effect> {
        // A request still being handled when the shutdown began may ask for a
        // build after the one in flight was stopped: its worker, in a process
        // group of its own, would outlive the server.
        if self.shutting_down && matches!(event, Event::BuildRequested { .. }) {
            return Vec::new();
        }
        let (new_state, effects) = transition(self.state.clone(), event);
        self.replace(new_state);
        for fx in &effects {
            if let Effect::DoSpawnBuild { .. } = fx {
                // The build before has given its verdict. A Cancel of it
                // still on its way must neither trip its handle in place of
                // this one's nor stay latched for this one: it names that
                // build (`cancel_for`), not this one.
                let mut cancel = self.cancel.lock();
                cancel.handle = None;
                cancel.requested += 1;
            }
            if let Effect::DoCancelBuild = fx {
                // The build this Cancel was accepted for: the one building
                // now, the last asked for.
                let mut cancel = self.cancel.lock();
                cancel.cancel_for = cancel.requested;
            }
            if let Effect::DoDeleteProjectData { root } = fx {
                // The removal runs after this lock is released and takes a
                // while: an upload of the project meanwhile was answered OK
                // and then partly removed.
                if !root.is_empty() {
                    self.deleting.push(root.clone());
                }
            }
            if let Effect::DoLaunchSolver { resume_from } = fx {
                // A launch still untaken is replaced, and starts nothing.
                if let Some(replaced) = self.launch.take() {
                    self.tell_outcome(replaced.seq, LaunchOutcome::NotStarted);
                }
                self.launches += 1;
                self.superseding = Some((self.state.root.clone(), self.launches));
                self.launch = Some(PendingLaunch {
                    state: self.state.clone(),
                    epoch: self.epoch,
                    resume_from: *resume_from,
                    seq: self.launches,
                });
            }
        }
        effects
    }

    fn tell_outcome(&mut self, seq: u64, outcome: LaunchOutcome) {
        if self.outcomes.len() == OUTCOMES_KEPT {
            self.outcomes.pop_front();
        }
        self.outcomes.push_back((seq, outcome));
    }

    fn progress(&self, seq: u64) -> LaunchProgress {
        if let Some(&(_, outcome)) = self.outcomes.iter().find(|(s, _)| *s == seq) {
            return LaunchProgress::Done(outcome);
        }
        let pending = self.launch.as_ref().is_some_and(|l| l.seq == seq);
        let forgotten = seq + OUTCOMES_KEPT as u64 <= self.launches;
        if pending || forgotten || seq > self.launches {
            LaunchProgress::Untaken
        } else {
            LaunchProgress::InFlight
        }
    }
}

/// Why an upload did not land ([`ServerEngine::land_upload`]).
#[derive(Debug)]
pub enum LandRefused {
    /// Another project is selected and busy: its name.
    Busy(String),
    /// A build is running.
    Building,
    /// The project's own run is live: running, or saving on its way out.
    Running,
    /// The project's folder is still being deleted.
    Deleting,
    /// The upload's files could not be put in place.
    Commit(std::io::Error),
}

struct ActivityClock {
    last: Instant,
    open: usize,
}

/// One request in flight, from `ServerEngine::request_started`. Dropping it
/// records the request ending, which is when the idle clock starts.
pub struct RequestGuard {
    engine: ServerEngine,
}

impl Drop for RequestGuard {
    fn drop(&mut self) {
        let mut clock = self.engine.inner.activity.lock();
        clock.open = clock.open.saturating_sub(1);
        clock.last = Instant::now();
    }
}

#[derive(Default)]
struct CancelState {
    /// Active build cancellation token (if any).
    handle: Option<CancelHandle>,
    /// The build that installed `handle`: it alone clears it. A build ends
    /// by dispatching its verdict, which frees the state for the next one,
    /// and only then clears; by then the next build may hold the slot.
    owner: u64,
    /// The last build ticket handed out. Builds install their handles in
    /// the order they were asked for, one each, so the ticket is the build's
    /// number in `requested`.
    issued: u64,
    /// The builds asked for (a `DoSpawnBuild` applied), counted from 1.
    requested: u64,
    /// The build the last accepted Cancel was for (its number in
    /// `requested`), 0 for none. Its `DoCancelBuild` runs after the state
    /// lock is released, by when that build may have ended and the next one
    /// begun: read as "the build in the slot", it tripped the ended build's
    /// handle, which nothing reads, or latched onto the next build.
    cancel_for: u64,
    /// A Cancel of a build whose handle is not installed yet: the build it
    /// names (0 for none). That build's install takes it and returns an
    /// already-cancelled handle; any other build's install ignores it.
    pending_for: u64,
}

impl ServerEngine {
    pub fn new(config: EngineConfig) -> Self {
        // `cfg!` and not the attribute: the no-fallback scan of a file ends at
        // its first test attribute.
        if cfg!(test) {
            keep_test_scans_in_their_process_tree();
        }
        let cancel = Arc::new(Mutex::new(CancelState::default()));
        Self {
            inner: Arc::new(EngineInner {
                state: RwLock::new(Held {
                    state: ServerState::default(),
                    epoch: 0,
                    version: 0,
                    launch: None,
                    launches: 0,
                    superseding: None,
                    outcomes: std::collections::VecDeque::new(),
                    cancel: cancel.clone(),
                    deleting: Vec::new(),
                    shutting_down: false,
                }),
                config,
                cancel,
                executor: OnceLock::new(),
                activity: Mutex::new(ActivityClock { last: Instant::now(), open: 0 }),
                launch_told: tokio::sync::Notify::new(),
                project_files: tokio::sync::Mutex::new(()),
            }),
        }
    }

    /// Bind the executor used for re-entrant effect dispatch (build
    /// pipeline emitting `BuildCompleted`, solver helpers emitting
    /// `ErrorOccurred`, etc.). Idempotent: subsequent calls are
    /// ignored so tests can leave it unset and fall back to a fresh
    /// `DefaultExecutor` via `executor_or_default`. Stored as `Weak`
    /// so the embedder keeps ownership and can drop the executor at
    /// shutdown without the engine pinning it alive.
    pub fn attach_executor(&self, executor: &Arc<dyn EffectExecutor>) {
        let _ = self.inner.executor.set(Arc::downgrade(executor));
    }

    /// Upgrade the attached executor to a concrete `Arc`, or return
    /// `None` if no executor has been attached or the embedder has
    /// already dropped it. Re-entrant handlers use this to thread
    /// effects back through the user's executor instead of building
    /// a fresh `DefaultExecutor` each time.
    pub fn executor(&self) -> Option<Arc<dyn EffectExecutor>> {
        self.inner.executor.get().and_then(Weak::upgrade)
    }

    pub fn config(&self) -> &EngineConfig {
        &self.inner.config
    }

    /// Snapshot the current state. Cheap (read lock + clone of a
    /// ~14-field POD).
    pub fn state(&self) -> ServerState {
        self.inner.state.read().state.clone()
    }

    /// [`Self::state`] and its epoch, read together.
    pub fn state_and_epoch(&self) -> (ServerState, u64) {
        let held = self.inner.state.read();
        (held.state.clone(), held.epoch)
    }

    /// Run the pure transition under the write lock and return the
    /// produced effects. The caller forwards these effects to an
    /// `EffectExecutor`. Re-entrance from inside an effect (e.g. a
    /// build task dispatching `BuildCompleted` back) is handled
    /// because the lock is dropped before this returns.
    pub fn dispatch(&self, event: Event) -> Vec<Effect> {
        self.inner.state.write().apply(event)
    }

    /// Take no further build. Under the state's lock, so a build asked for
    /// before this is seen by whoever stops the one in flight.
    pub fn begin_shutdown(&self) {
        self.inner.state.write().shutting_down = true;
    }

    /// [`Self::dispatch`] of an event decided on the state of `epoch`
    /// ([`Self::state_and_epoch`]), or nothing (`None`) when the state no
    /// longer speaks of that run. The check and the transition are made
    /// under one lock.
    pub fn dispatch_in_epoch(&self, event: Event, epoch: u64) -> Option<Vec<Effect>> {
        let mut guard = self.inner.state.write();
        if guard.epoch != epoch {
            return None;
        }
        Some(guard.apply(event))
    }

    /// [`Self::dispatch_in_epoch`] of several events as one step: all of them
    /// in order under one lock, or none once the epoch has moved on. Two
    /// dispatches apart let another request land between them (a Terminate
    /// after the first, which the second then no longer met).
    pub fn dispatch_all_in_epoch(&self, events: Vec<Event>, epoch: u64) -> Option<Vec<Effect>> {
        let mut guard = self.inner.state.write();
        if guard.epoch != epoch {
            return None;
        }
        Some(events.into_iter().flat_map(|e| guard.apply(e)).collect())
    }

    /// [`Self::dispatch`] of an event about the project at `root`, or nothing
    /// (`None`) when the state is on another project by now. An effect is
    /// carried out after its transition's lock is released, and requests of
    /// other connections may select another project meanwhile. The check and
    /// the transition are made under one lock.
    pub fn dispatch_on_root(&self, event: Event, root: &str) -> Option<Vec<Effect>> {
        let mut guard = self.inner.state.write();
        if guard.state.root != root {
            return None;
        }
        Some(guard.apply(event))
    }

    /// [`Self::state`] and its version, read together.
    pub fn state_and_version(&self) -> (ServerState, u64) {
        let held = self.inner.state.read();
        (held.state.clone(), held.version)
    }

    /// One request's changes to the state, under one lock, made only to the
    /// state of `version` ([`Self::state_and_version`]), on which they were
    /// decided and for which the project's files were read: `None`, and no
    /// change, once the state has changed since. Then, in order: a
    /// Terminate of the run the state tracks (`terminate_first`), the
    /// selection `select` of project `name`, and `request` when the server is
    /// on `name` after it. Requests of other connections are handled on other
    /// threads; made one by one, a selection of another project landing
    /// between two of these made the request act on that project.
    /// Returns the effects in order, the state they leave, and the number of
    /// the launch the request asked for, if it asked for one
    /// ([`Self::launch_outcome`]).
    pub fn select_and_request(
        &self,
        version: u64,
        terminate_first: bool,
        select: Event,
        name: &str,
        request: Option<Event>,
    ) -> Option<(Vec<Effect>, ServerState, Option<u64>)> {
        let mut guard = self.inner.state.write();
        if guard.version != version {
            return None;
        }
        // A bare status check of a project whose folder is being removed
        // leaves the state alone: selecting it would read the half-removed
        // files, and move the state's root back, which the delete's failure
        // is told against.
        if request.is_none() {
            if let Event::ProjectSelected { root, .. } = &select {
                if guard.deleting.iter().any(|r| r == root) {
                    return Some((Vec::new(), guard.state.clone(), None));
                }
            }
        }
        let mut effects = Vec::new();
        if terminate_first {
            effects.extend(guard.apply(Event::TerminateRequested));
        }
        effects.extend(guard.apply(select));
        let before = guard.launches;
        if let Some(request) = request.filter(|_| guard.state.name == name) {
            effects.extend(guard.apply(request));
        }
        let launch = (guard.launches != before).then_some(guard.launches);
        Some((effects, guard.state.clone(), launch))
    }

    /// An upload of project `name` at `root` lands: `commit` puts its staged
    /// files in place, the project context is set to it and `landed` (its
    /// `UploadLanded`) is applied, under one lock. Refused, with nothing
    /// changed, while a build runs (`Building`), while the project's run is
    /// live (`Running`: put in place under it, the upload would leave the run
    /// with no build to resume) or while another project is selected and busy
    /// (`Busy`, `ServerState::is_busy`, naming it).
    ///
    /// The upload checks these before its payload streams in, and a build or
    /// run may start meanwhile, which is seen here. A build reads the
    /// project's files while it runs: put in place under it, they would
    /// change as it reads them, and its verdict would be reported under this
    /// upload's id and hashes, as current. Under the lock no build can start
    /// before the files are in place and the upload has landed, and no
    /// selection of another project lands between the context and the
    /// upload, which would land it on that project; and a request reading the
    /// project's files ([`Self::select_and_request`]) reads all of the upload
    /// or none of it.
    pub fn land_upload(
        &self,
        name: &str,
        root: &str,
        landed: Event,
        commit: impl FnOnce() -> std::io::Result<()>,
    ) -> Result<Vec<Effect>, LandRefused> {
        self.land_upload_with(name, root, || {
            commit()?;
            Ok(landed)
        })
    }

    /// [`Self::land_upload`], the landing's `UploadLanded` made by `commit`
    /// once it has put the files in place, under the same lock: what the
    /// event says of the disk is then what the disk holds as it lands.
    pub fn land_upload_with(
        &self,
        name: &str,
        root: &str,
        commit: impl FnOnce() -> std::io::Result<Event>,
    ) -> Result<Vec<Effect>, LandRefused> {
        let mut guard = self.inner.state.write();
        if guard.state.is_busy() && guard.state.name != name {
            return Err(LandRefused::Busy(guard.state.name.clone()));
        }
        if guard.state.build == Build::Building {
            return Err(LandRefused::Building);
        }
        // Another project was answered above, so this run is the upload's own.
        if matches!(guard.state.solver, Solver::Running | Solver::Saving) {
            return Err(LandRefused::Running);
        }
        if guard.deleting.iter().any(|r| r == root) {
            return Err(LandRefused::Deleting);
        }
        let landed = match commit() {
            Ok(landed) => landed,
            Err(e) => {
            // A commit that failed part way has removed the build marker
            // before a rename failed, and some files may have landed. The
            // project is then not built, whatever the state still says: a
            // Start would run the old build over a mixed payload.
            if guard.state.build == Build::Built
                && guard.state.root == root
                && !ppf_cts_disk::exists(crate::executor::build_marker(std::path::Path::new(root)))
            {
                let mut unbuilt = guard.state.clone();
                unbuilt.build = Build::None;
                guard.replace(unbuilt);
            }
            // The hashes the state names are those of the payload before
            // the commit. Hash files removed and a data or param file
            // renamed leave the disk holding another payload, and a client
            // that compared its own hash with the old one would skip an
            // upload the server needs. The state says what the disk holds
            // now (as a restart would read it); a hash that cannot be read
            // is said and left empty, which no client's hash matches.
            if guard.state.root == root && guard.state.name == name {
                let project = std::path::Path::new(root);
                let read = |what: &str, got: std::io::Result<String>| match got {
                    Ok(hash) => hash,
                    Err(err) => {
                        log::error!("the {what} hash of {root} could not be read after a failed upload: {err}");
                        String::new()
                    }
                };
                let mut now = guard.state.clone();
                now.data_hash = read("data", crate::upload::read_data_hash(project));
                now.param_hash = read("param", crate::upload::read_param_hash(project));
                // The id goes with the hashes in a commit, and a restart
                // reads it back as the disk holds it.
                now.upload_id = match crate::upload::read_upload_id(project) {
                    Ok(id) => id,
                    Err(crate::upload::UploadError::MissingId(_)) => String::new(),
                    Err(crate::upload::UploadError::Unreadable(err)) => {
                        log::error!("the upload id of {root} could not be read after a failed upload: {err}");
                        String::new()
                    }
                };
                if now.data_hash != guard.state.data_hash
                    || now.param_hash != guard.state.param_hash
                    || now.upload_id != guard.state.upload_id
                {
                    guard.replace(now);
                }
            }
            return Err(LandRefused::Commit(e));
            }
        };
        let new = ppf_cts_core::transitions::upload_context(guard.state.clone(), name, root);
        guard.replace(new);
        Ok(guard.apply(landed))
    }

    /// A second engine holding what this one holds now (the state, its epoch
    /// and version, the launch on its way and the launches told), for the
    /// spec's replay to carry an effect out on without moving this one.
    #[cfg(feature = "replay")]
    pub(crate) fn fork(&self) -> ServerEngine {
        let held = self.inner.state.read();
        let engine = ServerEngine::new(self.inner.config.clone());
        *engine.inner.state.write() = Held {
            state: held.state.clone(),
            epoch: held.epoch,
            version: held.version,
            launch: held.launch.clone(),
            launches: held.launches,
            cancel: engine.inner.cancel.clone(),
            deleting: held.deleting.clone(),
            shutting_down: held.shutting_down,
            superseding: held.superseding.clone(),
            outcomes: held.outcomes.clone(),
        };
        engine
    }

    /// The number of the launch on its way, if one is.
    #[cfg(feature = "replay")]
    pub(crate) fn pending_launch(&self) -> Option<u64> {
        self.inner.state.read().launch.as_ref().map(|l| l.seq)
    }

    /// The launch the last Start or Resume asked for, once: a
    /// `DoLaunchSolver` carries out that launch, for the run it was asked
    /// for. Taken by the first to come, it is not made again by another
    /// `DoLaunchSolver` still on its way, whose run has ended.
    pub(crate) fn take_launch(&self) -> Option<PendingLaunch> {
        self.inner.state.write().launch.take()
    }

    /// Whether a launch for the project at `root` is on its way or being
    /// carried out. A Start or Resume superseded the record of the run before
    /// it, which the launch removes as it begins: until it is carried out,
    /// the record is not news to report at rest, nor a crash for a selection
    /// to rebuild, also once the run it began has ended (a Terminate before
    /// the launch). Read before the record.
    pub(crate) fn supersedes(&self, root: &str) -> bool {
        self.inner.state.read().superseding.as_ref().is_some_and(|(r, _)| r == root)
    }

    /// The launch numbered `seq` has been carried out (or dropped): what it
    /// superseded is gone from disk, or is the verdict again of the run that
    /// wrote it.
    pub(crate) fn launch_done(&self, seq: u64) {
        let mut g = self.inner.state.write();
        if g.superseding.as_ref().is_some_and(|(_, s)| *s == seq) {
            g.superseding = None;
        }
    }

    /// Tell what the launch numbered `seq`, taken by a `DoLaunchSolver`, came
    /// to.
    pub(crate) fn launch_carried_out(&self, seq: u64, outcome: LaunchOutcome) {
        self.inner.state.write().tell_outcome(seq, outcome);
        self.inner.launch_told.notify_waiters();
    }

    /// What the launch numbered `seq` came to, once it has been carried out:
    /// a request is answered after its own effects, and its launch may have
    /// been taken by another request's `DoLaunchSolver` still on its way,
    /// which then carries it out. `None` for a launch nothing has taken (an
    /// executor that runs no launch) or one too old to be known.
    pub(crate) async fn launch_outcome(&self, seq: u64) -> Option<LaunchOutcome> {
        loop {
            let told = self.inner.launch_told.notified();
            tokio::pin!(told);
            told.as_mut().enable();
            match self.inner.state.read().progress(seq) {
                LaunchProgress::Done(outcome) => return Some(outcome),
                LaunchProgress::Untaken => return None,
                LaunchProgress::InFlight => {}
            }
            told.await;
        }
    }

    // --- Idle clock ---------------------------------------------------

    /// Record a request arriving. The guard records it ending.
    pub fn request_started(&self) -> RequestGuard {
        let mut clock = self.inner.activity.lock();
        clock.open += 1;
        clock.last = Instant::now();
        RequestGuard { engine: self.clone() }
    }

    /// How long the server has had no request, or `None` while one is open.
    pub fn idle_for(&self) -> Option<Duration> {
        let clock = self.inner.activity.lock();
        if clock.open > 0 {
            return None;
        }
        Some(clock.last.elapsed())
    }

    /// Restart the idle clock, so that an idle stop counts from now.
    pub fn mark_busy(&self) {
        self.inner.activity.lock().last = Instant::now();
    }

    /// Whether a solve or a build is in progress: the work an idle stop must
    /// never end. A solve the monitor adopted (one a notebook started) is
    /// `Running` too.
    pub fn work_in_progress(&self) -> bool {
        let state = &self.inner.state.read().state;
        matches!(state.solver, Solver::Running | Solver::Saving)
            || state.build == Build::Building
    }

    /// The lock a launch holds while it makes the project's session, and a
    /// kill, a delete, a save request or an app load of the project's files
    /// while it is carried out. It is not re-entrant: a holder that reaches
    /// another of these through a call waits on itself for ever, so a holder
    /// calls the inner step that assumes it (`session::write_save_request`).
    /// In the tests a take that waits past a bound fails, naming this, where
    /// the wait hung the suite.
    pub(crate) async fn lock_project_files(&self) -> tokio::sync::MutexGuard<'_, ()> {
        if cfg!(test) {
            let bound = std::time::Duration::from_secs(30);
            match tokio::time::timeout(bound, self.inner.project_files.lock()).await {
                Ok(guard) => guard,
                Err(_) => panic!(
                    "the project files lock was not free in {bound:?}: a holder took it again \
                     (it is not re-entrant)"
                ),
            }
        } else {
            self.inner.project_files.lock().await
        }
    }

    /// The project files lock if it is free now, for a caller that must not
    /// wait on its holder.
    pub(crate) fn try_lock_project_files(&self) -> Option<tokio::sync::MutexGuard<'_, ()>> {
        self.inner.project_files.try_lock().ok()
    }

    /// The lock itself, for a test that holds it as a launch would.
    #[cfg(test)]
    pub(crate) fn project_files(&self) -> &tokio::sync::Mutex<()> {
        &self.inner.project_files
    }

    /// Whether the folder of the project at `root` is still being removed.
    pub fn is_deleting(&self, root: &str) -> bool {
        self.inner.state.read().deleting.iter().any(|r| r == root)
    }

    // --- Cancellation token plumbing --------------------------------

    /// Install a cancel handle for an in-flight build. Returns a
    /// clone the build task can use to poll `is_cancelled()`.
    /// Cooperative cancellation only; no ctypes thread-kill.
    ///
    /// If a cancel arrived between `BuildRequested` dispatch and this
    /// call (e.g. another connection raced a `cancel_build` against
    /// the just-issued `build`), the returned handle is already
    /// cancelled so the build observes it on the first checkpoint
    /// instead of running to completion.
    pub fn install_cancel_handle(&self) -> CancelHandle {
        self.install_build_cancel().0
    }

    /// [`Self::install_cancel_handle`], with the ticket that names this
    /// build to [`Self::clear_cancel_handle`].
    pub fn install_build_cancel(&self) -> (CancelHandle, u64) {
        let h = CancelHandle::new();
        let mut guard = self.inner.cancel.lock();
        guard.issued += 1;
        guard.owner = guard.issued;
        if guard.pending_for == guard.owner {
            h.cancel();
            guard.pending_for = 0;
        }
        guard.handle = Some(h.clone());
        (h, guard.owner)
    }

    /// The removal a delete of `root` asked for has ended, whatever it left.
    pub(crate) fn delete_done(&self, root: &str) {
        let mut held = self.inner.state.write();
        if let Some(at) = held.deleting.iter().position(|r| r == root) {
            held.deleting.remove(at);
        }
    }

    /// Cancel the last build asked for (a shutdown's cancel): trip its
    /// handle, or latch the cancel for its install when it has none yet.
    pub fn cancel_active_build(&self) {
        let mut guard = self.inner.cancel.lock();
        let target = guard.requested;
        Self::cancel_build_number(&mut guard, target);
    }

    /// Carry out an accepted Cancel (`DoCancelBuild`): cancel the build it
    /// was accepted for, and no other, however late this runs.
    pub fn cancel_requested_build(&self) {
        let mut guard = self.inner.cancel.lock();
        let target = guard.cancel_for;
        Self::cancel_build_number(&mut guard, target);
    }

    fn cancel_build_number(guard: &mut CancelState, target: u64) {
        if target == 0 {
            return;
        }
        if guard.owner == target {
            // Installed: trip it. Already cleared, the build has ended.
            if let Some(h) = guard.handle.as_ref() {
                h.cancel();
            }
        } else if guard.owner < target {
            // Asked for and not installed yet: its install takes it.
            guard.pending_for = target;
        }
        // An older build's Cancel, once a later build has installed: its
        // build has ended, and the later one is not what it asked to stop.
    }

    /// Drop the cancel handle of the build `ticket` names when it finishes
    /// (success, failure, or cancellation observed), unless another build
    /// has installed its own since: the finished build's verdict has already
    /// let the next build start, and clearing that one's handle would leave
    /// its Cancel tripping nothing. No cancel is latched while a handle is
    /// installed (a cancel then trips it), so there is no latch to drop.
    pub fn clear_cancel_handle(&self, ticket: u64) {
        let mut guard = self.inner.cancel.lock();
        if guard.owner == ticket {
            guard.handle = None;
        }
    }
}

/// A selection of project `name` at `root` with nothing on disk yet, as a
/// request naming a new project makes it.
#[cfg(test)]
pub(crate) fn select_project(name: &str, root: &str) -> Event {
    Event::ProjectSelected {
        name: name.into(),
        root: root.into(),
        has_data: false,
        has_param: false,
        has_app: false,
        is_resumable: false,
        crash: None,
        run_id: String::new(),
        run_start_frame: None,
        run_parent_id: String::new(),
        upload_id: String::new(),
        data_hash: String::new(),
        param_hash: String::new(),
        total_frames: 0,
        exemptions: vec![],
    }
}

/// Narrow every solver scan of the test process to its own descendants, as
/// CI and the gate do. A scan of the whole host sees the stand-in solvers of
/// another test process, or a real run, and the launch under test is refused
/// for it; a `kill_other_solvers` under test ends them.
pub(crate) fn keep_test_scans_in_their_process_tree() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| std::env::set_var("PPF_SOLVER_SCAN_DESCENDANTS", "1"));
}

#[cfg(test)]
mod tests {
    use super::*;
    use ppf_cts_core::events::Event;
    use ppf_cts_core::state::{Build, Data};

    #[test]
    fn dispatch_advances_state_and_emits_effects() {
        let engine = ServerEngine::new(EngineConfig::default());
        // Mark data uploaded so BuildRequested isn't rejected.
        engine.land_upload("p", "/tmp/p", Event::upload_landed("uid"), || Ok(())).unwrap();

        let effects = engine.dispatch(Event::BuildRequested { preserve_output: false });
        let s = engine.state();
        assert_eq!(s.build, Build::Building);
        assert_eq!(s.data, Data::Uploaded);
        assert!(effects.iter().any(|e| matches!(e, Effect::DoSpawnBuild { .. })));
    }

    /// A project with data uploaded, built once: what a Build can be asked of.
    fn uploaded_engine() -> ServerEngine {
        let engine = ServerEngine::new(EngineConfig::default());
        engine.land_upload("p", "/tmp/p", Event::upload_landed("uid"), || Ok(())).unwrap();
        engine
    }

    /// Ask for a build, as a TCMD build does; true when it was taken up.
    fn ask_build(engine: &ServerEngine) -> bool {
        engine
            .dispatch(Event::BuildRequested { preserve_output: false })
            .iter()
            .any(|e| matches!(e, Effect::DoSpawnBuild { .. }))
    }

    /// Ask for a cancel, as a TCMD cancel_build does; true when taken up.
    fn ask_cancel(engine: &ServerEngine) -> bool {
        engine.dispatch(Event::CancelBuildRequested).iter().any(|e| matches!(e, Effect::DoCancelBuild))
    }

    #[test]
    fn a_shutting_down_server_takes_no_build() {
        let engine = uploaded_engine();
        engine.begin_shutdown();
        assert!(!ask_build(&engine));
        assert_eq!(engine.state().build, Build::None);
    }

    #[test]
    fn events_dispatched_together_in_an_epoch_land_together_or_not_at_all() {
        // An unlaunched run's error and its end: both, in order, while the
        // epoch holds; neither once it has moved on (a Terminate between).
        let engine = uploaded_engine();
        let (_, epoch) = engine.state_and_epoch();
        let both = vec![
            Event::ErrorOccurred { error: "launch failed".into() },
            Event::SolverFinished { resumable: false },
        ];
        assert!(engine.dispatch_all_in_epoch(both.clone(), epoch).is_some());
        assert!(engine.state().error.contains("launch failed"));
        assert!(ask_build(&engine));
        let (_, moved) = engine.state_and_epoch();
        assert_ne!(moved, epoch);
        let before = engine.state();
        assert!(engine.dispatch_all_in_epoch(both, epoch).is_none());
        assert_eq!(engine.state(), before);
    }

    #[test]
    fn cancel_handle_lifecycle() {
        let engine = uploaded_engine();
        assert!(ask_build(&engine));
        let (h, first) = engine.install_build_cancel();
        assert!(!h.is_cancelled());
        assert!(ask_cancel(&engine));
        engine.cancel_requested_build();
        assert!(h.is_cancelled(), "cancel propagates to held handle");
        // A second Cancel of the same build changes nothing more.
        engine.cancel_requested_build();
        // The build ends; the next one installs before the first clears.
        engine.dispatch(Event::BuildCancelledEvent);
        assert!(ask_build(&engine));
        let (h2, second) = engine.install_build_cancel();
        engine.clear_cancel_handle(first);
        assert!(!h2.is_cancelled(), "the first build's Cancel reached the second");
        assert!(ask_cancel(&engine));
        engine.cancel_requested_build();
        assert!(h2.is_cancelled(), "the first build's clear took the second's handle");
        engine.clear_cancel_handle(second);
    }

    // A Cancel accepted for build 1 whose effect runs only once build 1 has
    // ended and build 2 has been asked for: it stops neither build 2's
    // handle nor its install. A Cancel of build 2 still reaches it.
    #[test]
    fn a_late_cancel_reaches_only_its_own_build() {
        let engine = uploaded_engine();
        assert!(ask_build(&engine));
        let (h1, first) = engine.install_build_cancel();
        assert!(ask_cancel(&engine));
        // Build 1 ends on its own before the Cancel is carried out.
        engine.dispatch(Event::BuildCompleted { exemptions: vec![] });
        engine.clear_cancel_handle(first);
        assert!(ask_build(&engine));
        // Before build 2 installs, and after.
        engine.cancel_requested_build();
        let (h2, second) = engine.install_build_cancel();
        engine.cancel_requested_build();
        assert!(!h1.is_cancelled() && !h2.is_cancelled(), "a Cancel of build 1 stopped build 2");
        assert!(ask_cancel(&engine));
        engine.cancel_requested_build();
        assert!(h2.is_cancelled());
        engine.clear_cancel_handle(second);
    }

    #[test]
    fn cancel_before_install_latches_into_its_builds_handle() {
        // A cancel arrives between `BuildRequested` dispatch and the
        // executor's call to `install_cancel_handle`. That build's install
        // must observe it rather than silently dropping it.
        let engine = uploaded_engine();
        assert!(ask_build(&engine));
        assert!(ask_cancel(&engine));
        engine.cancel_requested_build();
        let h = engine.install_cancel_handle();
        assert!(h.is_cancelled(), "cancel latched before install must apply to the new handle");
        // A shutdown's cancel, with nothing installed, latches the same way.
        engine.dispatch(Event::BuildCancelledEvent);
        assert!(ask_build(&engine));
        engine.cancel_active_build();
        assert!(engine.install_cancel_handle().is_cancelled());
    }

    // The none case: no build was ever asked for, so a cancel latches nothing
    // and the first build's install is not cancelled.
    #[test]
    fn a_cancel_with_no_build_asked_for_latches_nothing() {
        let engine = uploaded_engine();
        engine.cancel_active_build();
        engine.cancel_requested_build();
        assert!(ask_build(&engine));
        assert!(!engine.install_cancel_handle().is_cancelled());
    }

    #[test]
    fn a_status_check_during_a_delete_leaves_the_state_alone() {
        let engine = ServerEngine::new(EngineConfig::default());
        engine.dispatch(select_project("p", "/tmp/p"));
        engine.dispatch(Event::DeleteRequested);
        let after_delete = engine.state();
        assert_eq!(after_delete.root, "");
        // The delete is on its way: the root is in the deleting list.
        assert!(engine.is_deleting("/tmp/p"));
        let (state, version) = engine.state_and_version();
        let (effects, answered, _) = engine
            .select_and_request(version, false, select_project("p", "/tmp/p"), "p", None)
            .unwrap();
        assert!(effects.is_empty());
        assert_eq!(answered.root, "");
        assert_eq!(engine.state(), state);
        // A request is refused by the wire before it gets here; with the
        // delete over, the same check selects the project again.
        engine.delete_done("/tmp/p");
        let (_, version) = engine.state_and_version();
        let (_, answered, _) = engine
            .select_and_request(version, false, select_project("p", "/tmp/p"), "p", None)
            .unwrap();
        assert_eq!(answered.root, "/tmp/p");
    }

    #[test]
    fn a_commit_that_failed_after_the_marker_went_leaves_the_project_unbuilt() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_str().unwrap().to_string();
        let built = |engine: &ServerEngine| {
            let mut s = select_project("p", &root);
            if let Event::ProjectSelected { has_data, has_app, .. } = &mut s {
                *has_data = true;
                *has_app = true;
            }
            engine.dispatch(s);
            assert_eq!(engine.state().build, Build::Built);
        };
        let failure = || Err(std::io::Error::other("rename failed"));

        // The marker is still there: nothing was put in place, so the
        // build stands.
        let engine = ServerEngine::new(EngineConfig::default());
        built(&engine);
        let marker = crate::executor::build_marker(dir.path());
        ppf_cts_disk::create_dir_all(marker.parent().unwrap()).unwrap();
        ppf_cts_disk::write(&marker, "").unwrap();
        let refused = engine.land_upload("p", &root, Event::upload_landed("u1"), failure);
        assert!(matches!(refused, Err(LandRefused::Commit(_))), "{refused:?}");
        assert_eq!(engine.state().build, Build::Built);

        // The marker is gone: the commit got as far as removing it.
        ppf_cts_disk::remove_file(&marker).unwrap();
        let refused = engine.land_upload("p", &root, Event::upload_landed("u2"), failure);
        assert!(matches!(refused, Err(LandRefused::Commit(_))), "{refused:?}");
        assert_eq!(engine.state().build, Build::None);
    }

    // A commit that failed after removing the hash files leaves the disk with
    // no hash while the state still names the old payload's: a client holding
    // that hash would be told the server has it, and skip the upload.
    #[test]
    fn a_failed_commit_leaves_the_state_naming_the_hashes_the_disk_holds() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_string_lossy().into_owned();
        let engine = ServerEngine::new(EngineConfig::default());
        let mut selected = select_project("p", &root);
        if let Event::ProjectSelected { data_hash, param_hash, upload_id, .. } = &mut selected {
            *upload_id = "old-id".into();
            *data_hash = "old-data".into();
            *param_hash = "old-param".into();
        }
        engine.dispatch(selected);
        assert_eq!(engine.state().data_hash, "old-data");
        let refused = engine.land_upload("p", &root, Event::upload_landed("u1"), || {
            Err(std::io::Error::other("rename failed"))
        });
        assert!(matches!(refused, Err(LandRefused::Commit(_))), "{refused:?}");
        let s = engine.state();
        assert_eq!((s.data_hash.as_str(), s.param_hash.as_str()), ("", ""));
        assert_eq!(s.upload_id, "", "the id the disk no longer holds");
    }

    #[test]
    fn an_upload_lands_unless_another_project_is_busy() {
        let engine = ServerEngine::new(EngineConfig::default());
        engine.dispatch(select_project("p", "/tmp/p"));
        assert!(engine.land_upload("q", "/tmp/q", Event::upload_landed("u1"), || Ok(())).is_ok());
        assert_eq!(engine.state().name, "q");
        assert_eq!(engine.state().upload_id, "u1");

        engine.dispatch(select_project("p", "/tmp/p"));
        engine.dispatch(Event::ExternalSolverAdopted { has_data_on_disk: true, has_app_on_disk: true });
        let s = engine.state();
        let refused = engine.land_upload("q", "/tmp/q", Event::upload_landed("u2"), || panic!("committed"));
        assert!(matches!(refused, Err(LandRefused::Busy(ref n)) if n == "p"), "{refused:?}");
        assert_eq!(engine.state(), s, "a refused upload changed the state");
        // Nor the running project's own, running or saving: its run would end
        // with no build to resume.
        for saving in [false, true] {
            if saving {
                engine.dispatch(Event::SaveAndQuitRequested);
                assert_eq!(engine.state().solver, Solver::Saving);
            }
            let s = engine.state();
            let refused = engine.land_upload("p", "/tmp/p", Event::upload_landed("u3"), || panic!("committed"));
            assert!(matches!(refused, Err(LandRefused::Running)), "{refused:?}");
            assert_eq!(engine.state(), s, "a refused upload changed the state");
        }

        // Once the run has ended it lands, and not while a build runs.
        engine.dispatch(Event::SolverFinished { resumable: false });
        assert!(engine.land_upload("p", "/tmp/p", Event::upload_landed("u3"), || Ok(())).is_ok());
        assert_eq!(engine.state().upload_id, "u3");
        engine.dispatch(Event::BuildRequested { preserve_output: false });
        let s = engine.state();
        assert_eq!(s.build, Build::Building);
        let refused = engine.land_upload("p", "/tmp/p", Event::upload_landed("u4"), || panic!("committed"));
        assert!(matches!(refused, Err(LandRefused::Building)), "{refused:?}");
        assert_eq!(engine.state(), s, "a refused upload changed the state");
    }

    // Two clients: one ran project a, whose run crashed at frame 9; the other
    // uploads project b, never built, while the server is still on a. The
    // upload moves the server to b, and b's state must be b's: what a
    // selection of b reads, not a's run's frame and verdict renamed to b. The
    // client of b polls next, which keeps the frame of the project it names,
    // so a frame carried over is reported as b's run's, and taken for frames
    // to fetch.
    #[test]
    fn an_upload_moving_the_server_to_another_project_carries_nothing_of_the_last_one() {
        let engine = ServerEngine::new(EngineConfig::default());
        engine.dispatch(select_project("a", "/tmp/a"));
        engine.land_upload("a", "/tmp/a", Event::upload_landed("ua"), || Ok(())).unwrap();
        engine.dispatch(Event::BuildRequested { preserve_output: false });
        engine.dispatch(Event::BuildMetadata { total_frames: 9 });
        engine.dispatch(Event::BuildCompleted { exemptions: vec![] });
        engine.dispatch(Event::StartRequested);
        engine.dispatch(Event::SolverFrameUpdated { frame: 9, run_id: "l1".into(), run_start_frame: Some(0), run_parent_id: String::new() });
        engine.dispatch(Event::SolverCrashed {
            error: "crashed".into(),
            kind_tag: "abrupt".into(),
            violations: vec![],
        });
        assert_eq!((engine.state().frame, engine.state().solver), (9, Solver::Failed));

        engine.land_upload("b", "/tmp/b", Event::upload_landed("ub"), || Ok(())).unwrap();
        // b's client polls: a selection of the project the server is on.
        let poll = Event::ProjectSelected {
            name: "b".into(),
            root: "/tmp/b".into(),
            has_data: true,
            has_param: true,
            has_app: false,
            is_resumable: false,
            crash: None,
            run_id: String::new(),
            run_start_frame: None,
            run_parent_id: String::new(),
            upload_id: "ub".into(),
            data_hash: String::new(),
            param_hash: String::new(),
            total_frames: 0,
            exemptions: vec![],
        };
        engine.dispatch(poll.clone());
        let landed = engine.state();

        // What the server holds for b when the upload lands on b selected.
        let fresh = ServerEngine::new(EngineConfig::default());
        fresh.dispatch(select_project("b", "/tmp/b"));
        fresh.land_upload("b", "/tmp/b", Event::upload_landed("ub"), || Ok(())).unwrap();
        fresh.dispatch(poll);
        assert_eq!(landed, fresh.state(), "the upload carried project a's state over to b");
    }

    // The monitor decides at rest on the state and the files beside its build
    // (the build marker, the run's record), then dispatches. An upload
    // landing in between replaces the payload those files were of: what the
    // monitor decided is dropped, and its next look reads the new payload's.
    // A run in flight takes no upload, and keeps its epoch: its events land.
    #[test]
    fn an_upload_at_rest_moves_the_epoch_and_a_run_takes_none() {
        let engine = ServerEngine::new(EngineConfig::default());
        engine.land_upload("p", "/tmp/p", Event::upload_landed("u1"), || Ok(())).unwrap();
        engine.dispatch(Event::BuildCompleted { exemptions: vec![] });
        let (_, epoch) = engine.state_and_epoch();
        engine.land_upload("p", "/tmp/p", Event::upload_landed("u2"), || Ok(())).unwrap();
        let adopted = Event::ExternalSolverAdopted { has_data_on_disk: true, has_app_on_disk: true };
        assert!(engine.dispatch_in_epoch(adopted, epoch).is_none());
        assert_eq!((engine.state().build, engine.state().solver), (Build::None, Solver::Idle));

        engine.dispatch(Event::BuildCompleted { exemptions: vec![] });
        engine.dispatch(Event::StartRequested);
        let (_, epoch) = engine.state_and_epoch();
        let refused = engine.land_upload("p", "/tmp/p", Event::upload_landed("u3"), || panic!("committed"));
        assert!(matches!(refused, Err(LandRefused::Running)), "{refused:?}");
        assert!(engine.dispatch_in_epoch(Event::SolverLaunched, epoch).is_some());
        assert!(engine.state().launched);
    }

    // A request decided on a state and the files read for it is made to that
    // state alone: an upload landing meanwhile sends it back to read again.
    #[test]
    fn a_request_is_made_to_the_state_it_read() {
        let engine = ServerEngine::new(EngineConfig::default());
        engine.dispatch(select_project("p", "/tmp/p"));
        let (_, version) = engine.state_and_version();
        engine.dispatch(Event::upload_landed("new"));
        let stale = Event::ProjectSelected {
            name: "p".into(),
            root: "/tmp/p".into(),
            has_data: true,
            has_param: true,
            has_app: false,
            is_resumable: false,
            crash: None,
            run_id: String::new(),
            run_start_frame: None,
            run_parent_id: String::new(),
            upload_id: "old".into(),
            data_hash: String::new(),
            param_hash: String::new(),
            total_frames: 0,
            exemptions: vec![],
        };
        assert!(engine.select_and_request(version, false, stale, "p", None).is_none());
        assert_eq!(engine.state().upload_id, "new");
    }
}

#[cfg(test)]
mod delete_and_cancel_tests {
    use super::*;

    fn uploaded(root: &str) -> ServerEngine {
        let engine = ServerEngine::new(Default::default());
        engine.land_upload("p", root, Event::upload_landed("uid"), || Ok(())).unwrap();
        engine
    }

    /// A partial upload lands with the payload files as on the disk at its
    /// landing, not as read before it.
    #[test]
    fn a_partial_upload_lands_with_the_files_on_disk() {
        use ppf_cts_core::state::Data;
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_str().unwrap();
        let engine = ServerEngine::new(crate::config::EngineConfig::default());
        // The parameters an upload landing just before put on the disk; this
        // upload sent the scene only, and read the disk before that one.
        ppf_cts_disk::write(dir.path().join(ppf_cts_formats::files::DATA_PICKLE), b"d").unwrap();
        ppf_cts_disk::write(dir.path().join(ppf_cts_formats::files::PARAM_PICKLE), b"p").unwrap();
        let scene_only = Event::UploadLanded {
            upload_id: "u2".into(),
            data_hash: "h".into(),
            param_hash: String::new(),
            has_data: true,
            has_param: false,
        };
        engine
            .land_upload_with("p", root, || Ok(crate::wire::upload::landed_as_on_disk(scene_only, root)))
            .unwrap();
        assert_eq!(engine.state().data, Data::Uploaded, "{:?}", engine.state());
    }

    /// An upload of a project still being deleted is refused, and lands once
    /// the removal has ended.
    #[test]
    fn an_upload_waits_for_the_delete_to_end() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("p").to_str().unwrap().to_string();
        let engine = uploaded(&root);
        engine.dispatch(Event::DeleteRequested);
        let land = || engine.land_upload("p", &root, Event::upload_landed("new"), || Ok(()));
        assert!(matches!(land(), Err(LandRefused::Deleting)));
        engine.delete_done(&root);
        assert!(land().is_ok());
    }

    /// A Cancel carried out after its build had ended does not cancel the
    /// next one.
    #[test]
    fn a_late_cancel_does_not_reach_the_next_build() {
        let dir = tempfile::tempdir().unwrap();
        let engine = uploaded(dir.path().to_str().unwrap());
        engine.cancel_active_build();
        engine.dispatch(Event::BuildRequested { preserve_output: false });
        assert!(!engine.install_cancel_handle().is_cancelled());
    }
}
