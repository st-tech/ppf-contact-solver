// File: crates/ppf-cts-server/src/replay.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// The server's boundary, for the replay of its state machine's spec (the
// `replay` feature, built only by that replay): the code that reads a
// request's event off the wire and the project's files, and the executor
// that carries an effect out, and the monitor's decisions, each called as the
// server calls it. Nothing here is a copy: a change to any of them is a change
// to what the replay runs.

use ppf_cts_core::effects::Effect;
use ppf_cts_core::events::Event;

use crate::engine::{LaunchOutcome, ServerEngine};
use crate::executor::{DefaultExecutor, EffectExecutor};

fn runtime() -> &'static tokio::runtime::Runtime {
    static RT: std::sync::OnceLock<tokio::runtime::Runtime> = std::sync::OnceLock::new();
    RT.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("the replay's runtime")
    })
}

/// The selection a TCMD naming project `name` at `root` makes, read from the
/// project's files while the server holds the project `selected_name`, with no
/// build (`selected_unbuilt`) or one, with a launch for the project on its way
/// (`superseded`) or not.
pub fn selection(
    name: &str,
    root: &str,
    selected_name: &str,
    selected_unbuilt: bool,
    superseded: bool,
) -> std::io::Result<Event> {
    crate::wire::reconcile_project_from_disk(name, root, selected_name, selected_unbuilt, superseded)
}

/// The request a TCMD with the arguments `line` makes of the project at
/// `root`, as it is applied: `None` for a ping or an unknown request.
pub fn request(line: &str, root: &str) -> Option<Event> {
    let args = crate::easy_parse::parse(line);
    crate::wire::request_event(&args)
        .expect("a replayed request carries a frame number or none")
        .map(|e| crate::wire::read_with_project(e, root))
}

/// A second engine holding what `engine` holds now.
pub fn fork(engine: &ServerEngine) -> ServerEngine {
    engine.fork()
}

/// Tell `engine` the removals `effects` ask for have ended, which the
/// executor does on the engine it runs on and the spec takes as done with the
/// request: the replay runs the executor on a fork.
pub fn deletes_done(engine: &ServerEngine, effects: &[Effect]) {
    for effect in effects {
        if let Effect::DoDeleteProjectData { root } = effect {
            engine.delete_done(root);
        }
    }
}

/// Carry `effect` out on `engine` with the server's executor, as a request's
/// handler does after the transition that made it.
pub fn execute(engine: &ServerEngine, effect: Effect) {
    runtime().block_on(DefaultExecutor.execute(effect, engine));
}

/// Take the launch on its way from `engine` without carrying it out, as a
/// `DoLaunchSolver` that found it would.
pub fn drop_launch(engine: &ServerEngine) -> bool {
    let Some(launch) = engine.take_launch() else {
        return false;
    };
    engine.launch_done(launch.seq);
    true
}

/// What the launch on its way came to, carried out on `engine` by the
/// executor's `DoLaunchSolver`: "spawned", "followed" or "not started"; `None`
/// when no launch was on its way.
pub fn launch(engine: &ServerEngine) -> Option<&'static str> {
    let seq = engine.pending_launch()?;
    let rt = runtime();
    rt.block_on(DefaultExecutor.execute(Effect::DoLaunchSolver { resume_from: None }, engine));
    Some(match rt.block_on(engine.launch_outcome(seq)) {
        Some(LaunchOutcome::Spawned) => "spawned",
        Some(LaunchOutcome::Followed) => "followed",
        Some(LaunchOutcome::NotStarted) | None => "not started",
    })
}

/// The status answer a TCMD about the project at `root` gets in `state`, as
/// the wire writes it: `killed` after a kill_other_solvers request, `refusal`
/// why a Start or Resume started nothing, `request_refusal` why a Build,
/// Cancel Build or Delete was not taken up ("" otherwise).
pub fn status_answer(
    state: &ppf_cts_core::state::ServerState,
    root: &str,
    killed: bool,
    refusal: &str,
    request_refusal: &str,
) -> serde_json::Value {
    crate::wire::status_answer(state, &crate::EngineConfig::default(), root, killed, refusal, request_refusal)
}

/// The ProjectBusy answer a TCMD naming the project at `root` gets while the
/// server builds or runs `answered`, as the wire writes it.
pub fn busy_answer(answered: &ppf_cts_core::state::ServerState, root: &str) -> serde_json::Value {
    crate::wire::busy_answer(answered, root, &crate::EngineConfig::default())
}

/// The events one monitor tick over `engine` dispatches (on `engine`), with
/// no startup grace, as the monitor's own code decides them from the
/// project's files, its liveness lock, the solvers the host runs and the
/// launcher slot.
pub fn monitor_tick(engine: &ServerEngine) -> Vec<Event> {
    runtime().block_on(crate::monitor::replay::tick_once(engine))
}

/// The monitor's adoption `adopted` of a run of the project at `root`,
/// decided on the state of `epoch`, dispatched on `engine` with the release of
/// the launch the slot holds: whether it was accepted.
pub fn monitor_adopt(engine: &ServerEngine, epoch: u64, root: &str, adopted: Event) -> bool {
    runtime().block_on(crate::monitor::replay::adopt_in(engine, epoch, root, adopted))
}

/// The monitor's seal of an abrupt crash over the record `read` of the
/// session output `out_dir`, as a tick that read it seals it: `None` when its
/// check refused, else whether it held the session's lock over its write.
pub fn monitor_seal_checked(out_dir: &std::path::Path, read: &ppf_cts_formats::status::RunStatus) -> Option<bool> {
    crate::monitor::replay::seal_checked(out_dir, read)
}

/// The write of that seal alone, as made under the lock past its check.
pub fn monitor_seal_write(out_dir: &std::path::Path, read: &ppf_cts_formats::status::RunStatus) {
    crate::monitor::replay::seal_write(out_dir, read)
}

/// The monitor's seal of a torn record in `out_dir`: as
/// [`monitor_seal_checked`].
pub fn monitor_torn_seal_checked(out_dir: &std::path::Path) -> Option<bool> {
    crate::monitor::replay::torn_seal_checked(out_dir)
}

/// The write of that torn seal alone.
pub fn monitor_torn_seal_write(out_dir: &std::path::Path) {
    crate::monitor::replay::torn_seal_write(out_dir)
}

/// [`ServerEngine::dispatch_in_epoch`] on `engine`: whether `event`, decided
/// on the state of `epoch`, was dispatched.
pub fn dispatch_in_epoch(engine: &ServerEngine, event: Event, epoch: u64) -> bool {
    engine.dispatch_in_epoch(event, epoch).is_some()
}

/// Set the launcher slot: free (`root` None), or holding a launch of `root`,
/// reaped (with a clean exit status) or not.
pub fn set_launch_slot(root: Option<&str>, reaped: bool) {
    use crate::executor::solver::exit_watch;
    exit_watch::clear();
    if let Some(root) = root {
        let launch = exit_watch::arm(root);
        if reaped {
            #[cfg(unix)]
            let status = std::os::unix::process::ExitStatusExt::from_raw(0);
            #[cfg(windows)]
            let status = std::os::windows::process::ExitStatusExt::from_raw(0);
            exit_watch::record(&launch, status);
        }
    }
}

/// Whether the launcher slot holds a launch of `root`, and whether it was
/// reaped.
pub fn launch_slot(root: &str) -> (bool, bool) {
    let (exit, armed) = crate::executor::solver::exit_watch::snapshot(root);
    (armed, exit.is_some())
}
