// File: crates/ppf-cts-server/src/serve.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Tokio TCP accept loop. Spawned per-connection handler runs in
// `wire::handle_connection`. The monitor task is bootstrapped here
// too. Embedders bind with `bind_listener` and then drive the loop
// with `serve_with_listener`.

use std::sync::Arc;

use tokio::net::TcpListener;

use crate::engine::ServerEngine;
use crate::executor::EffectExecutor;
use crate::monitor::spawn_monitor;
use crate::wire;

/// Bind on `addr` and return the actual bound address; handy for
/// tests using `0.0.0.0:0` to pick an ephemeral port.
///
/// The socket is made by `std`, then handed to tokio, so that neither it nor
/// a connection it accepts is inherited by a child process. On Windows, Rust's
/// `Command` spawns with `bInheritHandles=TRUE`, and tokio's own `bind` makes
/// an inheritable socket, whose accepted sockets are inheritable too. An
/// inherited listener keeps the port bound after the server is gone, for as
/// long as the solver or build worker runs; an inherited connection stays open
/// after the server closed it, so its client waits for an end that does not
/// come. Clearing the flag on the listener alone leaves its accepted sockets
/// inheritable, and clearing it on each of those leaves a window in which a
/// spawn on another thread takes it. `std` creates the listener
/// non-inheritable, which its accepted sockets take from it.
pub async fn bind_listener(
    addr: std::net::SocketAddr,
) -> std::io::Result<(TcpListener, std::net::SocketAddr)> {
    let listener = std::net::TcpListener::bind(addr)?;
    listener.set_nonblocking(true)?;
    let listener = TcpListener::from_std(listener)?;
    let bound = listener.local_addr()?;
    Ok((listener, bound))
}

/// How long a shutdown waits for the build it cancelled to end.
const BUILD_STOP_WAIT: std::time::Duration = std::time::Duration::from_secs(10);

/// Cancel a build in flight and wait for its worker to end. The worker runs in
/// a process group of its own, so it outlived the server: the next server
/// reported no build and ran a second one over the same project.
async fn stop_build(engine: &ServerEngine) {
    use ppf_cts_core::state::Build;
    engine.begin_shutdown();
    if engine.state().build != Build::Building {
        return;
    }
    engine.cancel_active_build();
    let deadline = tokio::time::Instant::now() + BUILD_STOP_WAIT;
    while engine.state().build == Build::Building {
        if tokio::time::Instant::now() >= deadline {
            log::error!(target: "ppf::serve", "the build did not end within {BUILD_STOP_WAIT:?} of its cancel; its worker may still be running");
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
}

/// Run the accept loop on an already-bound listener until cancelled.
/// The `cancel` future fires when the host wants shutdown (Ctrl-C,
/// signal handler). Tests use this so they can capture the ephemeral
/// port via `bind_listener` before driving the loop.
///
/// On accept failure, logs and continues; a flap on accept shouldn't
/// kill the whole server.
pub async fn serve_with_listener(
    listener: TcpListener,
    engine: ServerEngine,
    executor: Arc<dyn EffectExecutor>,
    cancel: impl std::future::Future<Output = ()>,
) {
    engine.attach_executor(&executor);
    let accept_backoff_ms = engine.config().accept_backoff_ms;
    let _monitor = spawn_monitor(engine.clone(), executor.clone());
    tokio::pin!(cancel);
    loop {
        tokio::select! {
            _ = &mut cancel => {
                // Stop accepting. In-flight `handle_connection` tasks are
                // detached and get aborted when the runtime drops; we do
                // not wait on them here, so this is not a graceful drain.
                // A detached solver process survives (it runs in its own
                // process group); a build is cancelled below.
                log::info!(target: "ppf::serve", "shutdown requested; stopping accept loop, in-flight connections will be aborted on runtime shutdown");
                // Closed first: bound, the port keeps completing handshakes
                // that nothing accepts, and a server started in its place
                // cannot bind it, for as long as the build takes to stop.
                drop(listener);
                stop_build(&engine).await;
                return;
            }
            res = listener.accept() => {
                match res {
                    Ok((stream, peer)) => {
                        let engine = engine.clone();
                        let executor = executor.clone();
                        // Taken here rather than in the task, so a request is
                        // counted from the moment it is accepted.
                        let request = engine.request_started();
                        tokio::spawn(async move {
                            let _request = request;
                            wire::handle_connection(stream, peer, engine, executor).await;
                        });
                    }
                    Err(e) => {
                        log::warn!(target: "ppf::serve", "accept failed: {e}");
                        tokio::time::sleep(std::time::Duration::from_millis(accept_backoff_ms)).await;
                    }
                }
            }
        }
    }
}

/// Resolve once the server has gone `timeout` with no request open or
/// arriving and no solve or build in progress, so that the host can stop it.
///
/// The idle time counts from when the last request ended, and work in
/// progress restarts it, so a solve that runs for hours with no client
/// attached is never ended, and the server stops `timeout` after it finishes.
/// The add-on pings a server it is connected to (a status query every few
/// seconds), so a Blender that is connected and idle keeps its server up, and
/// one that closed or disconnected lets it go.
pub async fn stop_when_idle(engine: ServerEngine, timeout: std::time::Duration) {
    // While a request is open or work is running, look again this often.
    let recheck = timeout.min(std::time::Duration::from_secs(5));
    loop {
        // Looked at on every turn, not only once the timeout has passed, so
        // the idle time counts from the end of the work.
        if engine.work_in_progress() {
            engine.mark_busy();
            tokio::time::sleep(recheck).await;
            continue;
        }
        let Some(idle) = engine.idle_for() else {
            tokio::time::sleep(recheck).await;
            continue;
        };
        if idle < timeout {
            tokio::time::sleep((timeout - idle).min(recheck)).await;
            continue;
        }
        log::info!(
            target: "ppf::serve",
            "idle stop: no request for {} s and no solve or build running; stopping",
            timeout.as_secs_f64(),
        );
        return;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::EngineConfig;
    use ppf_cts_core::events::Event;
    use std::time::Duration;
    use tokio::time::{advance, Instant};

    const TIMEOUT: Duration = Duration::from_secs(3);

    fn engine() -> ServerEngine {
        ServerEngine::new(EngineConfig::default())
    }

    /// Let spawned tasks run at the current (paused) instant.
    async fn settle() {
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
    }

    /// The idle time counts from the end of the work, also when it ends just
    /// short of the timeout.
    #[tokio::test(start_paused = true)]
    async fn the_idle_time_counts_from_the_end_of_the_work() {
        let engine = engine();
        engine.dispatch(crate::engine::select_project("p", "/p"));
        engine.dispatch(Event::ExternalSolverAdopted {
            has_data_on_disk: true,
            has_app_on_disk: true,
        });
        let stop = tokio::spawn(stop_when_idle(engine.clone(), Duration::from_secs(60)));
        settle().await;
        for _ in 0..59 {
            advance(Duration::from_secs(1)).await;
            settle().await;
        }
        engine.dispatch(Event::SolverFinished { resumable: false });
        let finished = Instant::now();
        stop.await.unwrap();
        assert!(finished.elapsed() >= Duration::from_secs(54), "{:?}", finished.elapsed());
    }

    // Neither the listener nor a connection it accepts is a child's to
    // inherit: the handle flag is what `CreateProcess` reads.
    #[cfg(windows)]
    #[tokio::test]
    async fn no_socket_is_inheritable() {
        use std::os::windows::io::{AsRawSocket, RawSocket};
        extern "system" {
            fn GetHandleInformation(h: *mut std::os::raw::c_void, flags: *mut u32) -> i32;
        }
        const HANDLE_FLAG_INHERIT: u32 = 0x0000_0001;
        let inheritable = |socket: RawSocket| {
            let mut flags = 0;
            assert_ne!(unsafe { GetHandleInformation(socket as usize as *mut _, &mut flags) }, 0);
            flags & HANDLE_FLAG_INHERIT != 0
        };
        let (listener, addr) = bind_listener("127.0.0.1:0".parse().unwrap()).await.unwrap();
        let client = tokio::spawn(tokio::net::TcpStream::connect(addr));
        let (accepted, _) = listener.accept().await.unwrap();
        assert!(!inheritable(listener.as_raw_socket()), "the listener is inherited by children");
        assert!(!inheritable(accepted.as_raw_socket()), "a connection is inherited by children");
        drop(client.await.unwrap().unwrap());
    }

    #[tokio::test(start_paused = true)]
    async fn an_untouched_server_stops_at_the_timeout() {
        let start = Instant::now();
        stop_when_idle(engine(), TIMEOUT).await;
        assert_eq!(start.elapsed(), TIMEOUT);
    }

    #[tokio::test(start_paused = true)]
    async fn a_request_restarts_the_clock_when_it_ends() {
        let engine = engine();
        let stop = tokio::spawn(stop_when_idle(engine.clone(), TIMEOUT));
        advance(Duration::from_secs(2)).await;
        let request = engine.request_started();
        // Open far past the timeout: an open request is a client.
        advance(Duration::from_secs(30)).await;
        settle().await;
        assert!(!stop.is_finished(), "stopped with a request open");
        drop(request);
        let ended = Instant::now();
        advance(Duration::from_millis(2_900)).await;
        settle().await;
        assert!(!stop.is_finished(), "stopped before the timeout after the request ended");
        stop.await.unwrap();
        let waited = ended.elapsed();
        assert!(waited >= TIMEOUT, "stopped {waited:?} after the request ended");
    }

    #[tokio::test(start_paused = true)]
    async fn a_running_solve_holds_the_server_up() {
        let engine = engine();
        engine.dispatch(crate::engine::select_project("p", "/tmp/p"));
        engine.dispatch(Event::ExternalSolverAdopted { has_data_on_disk: true, has_app_on_disk: true });
        assert!(engine.work_in_progress(), "the adopted solve should read as running");
        let stop = tokio::spawn(stop_when_idle(engine.clone(), TIMEOUT));
        advance(Duration::from_secs(600)).await;
        settle().await;
        assert!(!stop.is_finished(), "stopped under a running solve");
        engine.dispatch(Event::SolverFinished { resumable: false });
        assert!(!engine.work_in_progress());
        let finished = Instant::now();
        stop.await.unwrap();
        // Counted from the last time the solve was seen running, which is at
        // most one recheck before it finished.
        let waited = finished.elapsed();
        assert!(waited <= TIMEOUT, "stopped {waited:?} after the solve");
    }

    #[tokio::test(start_paused = true)]
    async fn a_build_in_progress_holds_the_server_up() {
        let engine = engine();
        engine.land_upload("p", "/tmp/p", Event::upload_landed("uid"), || Ok(())).unwrap();
        engine.dispatch(Event::BuildRequested { preserve_output: false });
        assert!(engine.work_in_progress(), "the build should read as in progress");
        let stop = tokio::spawn(stop_when_idle(engine.clone(), TIMEOUT));
        advance(Duration::from_secs(600)).await;
        settle().await;
        assert!(!stop.is_finished(), "stopped under a build");
        engine.dispatch(Event::BuildCompleted { exemptions: Vec::new() });
        assert!(!engine.work_in_progress());
        stop.await.unwrap();
    }
}

#[cfg(test)]
mod stop_build_tests {
    use super::*;
    use ppf_cts_core::events::Event;
    use ppf_cts_core::state::Build;

    #[tokio::test]
    async fn a_shutdown_cancels_the_build_in_flight() {
        let dir = tempfile::tempdir().unwrap();
        let engine = ServerEngine::new(Default::default());
        engine
            .land_upload("p", dir.path().to_str().unwrap(), Event::upload_landed("uid"), || Ok(()))
            .unwrap();
        engine.dispatch(Event::BuildRequested { preserve_output: false });
        assert_eq!(engine.state().build, Build::Building);
        let handle = engine.install_cancel_handle();
        let build = engine.clone();
        tokio::spawn(async move {
            handle.token().cancelled().await;
            build.dispatch(Event::BuildCancelledEvent);
        });
        stop_build(&engine).await;
        assert_ne!(engine.state().build, Build::Building);
    }
}
