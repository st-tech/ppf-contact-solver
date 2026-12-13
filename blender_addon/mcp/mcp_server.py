# License: GPL-3.0-or-later
"""Pure Socket-based MCP Server for Blender integration."""

import select
import socket
import threading
import time

from ..models.defaults import DEFAULT_MCP_PORT
from .http_handler import MCPHTTPServer, MCPHTTPServer6
from .listener import Listener
from .server_utils import (
    ipv6_loopback_available,
    is_port_available,
    wait_for_port_release,
)
from .sessions import clear_all_sessions
from .subscriptions import end_all_subscriptions
from .task_system import refuse_queued_tasks
from .tool_schemas import get_tools_list


class BlenderMCPServer:
    """Pure socket-based MCP Server for exposing Blender functionality via HTTP."""

    def __init__(self):
        self.server = None
        # The same run on the IPv6 loopback (::1), None where the host has no
        # IPv6: `ipv6_note` then says so.
        self.server6 = None
        self.thread6 = None
        self.ipv6_note = None
        self.listener = None
        self.thread = None
        self.running = False
        self.port = DEFAULT_MCP_PORT
        self.shutdown_event = threading.Event()
        self._bind_ready = threading.Event()
        self._bind_error = None

    def is_running(self):
        """Check if the MCP server is currently running."""
        return self.running and self.thread and self.thread.is_alive()

    def _holds_a_run(self):
        """Whether sockets or accept loops of a run are still held, whether or
        not the run is still serving. An accept loop that ends by itself (its
        socket failed) ends the run (``running`` goes False) and leaves the
        other socket, its loop and the sessions as they were: Stop and Start
        must still let them go, or the port stays held with no server
        answering on it."""
        return (
            self.server is not None or self.server6 is not None
            or any(t is not None and t.is_alive()
                   for t in (self.thread, self.thread6))
        )

    def start(self, port=DEFAULT_MCP_PORT):
        """Start the MCP server in a separate thread with enhanced cleanup."""
        # A server that runs is restarted only where the restart can listen: a
        # Start naming another port that another program holds is refused with
        # the server left as it was, not stopped first and then refused, which
        # would end the sessions, streams and calls of a server that was
        # serving.
        if self.is_running() and port != self.port and not is_port_available(port):
            raise Exception(
                f"MCP Server: port {port} is held by another program "
                "(possibly another Blender's MCP server); the server keeps "
                f"running on port {self.port}"
            )

        # First, try to stop any existing instance gracefully
        if self.is_running() or self._holds_a_run():
            print("MCP Server: Stopping existing instance...")
            self.stop()
            time.sleep(0.5)  # Wait for graceful shutdown

        # A port that stays taken is refused, never traded for another one: a
        # client is configured with this port, and on a neighbouring one it
        # would reach nothing, or another Blender's server that took the port
        # first. The add-on's other local listeners refuse a taken port the
        # same way (the debug server's Start, a native Connect).
        if not is_port_available(port):
            print(f"MCP Server: Port {port} is not available")
            # A server this Blender just stopped can still hold it briefly.
            if wait_for_port_release(port, max_attempts=5, initial_delay=0.2):
                print(f"MCP Server: Port {port} is now available")
            else:
                raise Exception(
                    f"MCP Server: port {port} is held by another program "
                    "(possibly another Blender's MCP server)"
                )

        # Recorded only past the refusal: a refused start leaves the port of
        # the last run, which is the one this server may still hold. A bind
        # that fails after this point (the port taken in between) puts both
        # back below.
        previous = (self.port, self.listener)
        self.port = port
        self.running = True
        self.shutdown_event.clear()  # Reset shutdown event

        # Reset bind signaling before launching the thread so start() observes
        # only this run's result (and never a stale set() from a prior start).
        self._bind_error = None
        self._bind_ready.clear()
        self.server = None
        self.server6 = None
        self.thread6 = None
        self.ipv6_note = None

        # Made here, on the caller's thread (Blender's main thread), because
        # describing the tools reads Blender data.
        listener = Listener(get_tools_list())
        self.listener = listener

        def serve(server):
            """Accept on one socket until the run ends."""
            try:
                while self.running and not self.shutdown_event.is_set():
                    try:
                        server.handle_request()
                    except OSError:
                        # Socket was closed, exit gracefully
                        break
            except Exception as e:
                print(f"MCP Server error: {e}")
            finally:
                # Either socket ending ends the run: a server answering on one
                # family only is not the server that was started.
                self.running = False
                self.shutdown_event.set()
                print("MCP Server: Server thread exiting")

        def run_server():
            try:
                self.server = MCPHTTPServer(("127.0.0.1", port), listener)
                # localhost resolves to ::1 first for some clients (older
                # Node, some Windows setups), which refuse rather than fall
                # back: the same port is served there too. A host with no IPv6
                # runs IPv4 only and says so; a port the IPv6 side finds taken
                # is refused like the IPv4 one, leaving nothing bound.
                if ipv6_loopback_available():
                    self.ipv6_note = None
                    self.server6 = MCPHTTPServer6(
                        ("::1", port), listener, peer=self.server
                    )
                else:
                    self.ipv6_note = (
                        "IPv6 is unavailable on this host, so the server "
                        "listens on 127.0.0.1 only: a client that resolves "
                        "localhost to ::1 cannot connect (use "
                        "http://127.0.0.1:PORT/mcp)"
                    )

                # No socket option is set here: the socket is bound and
                # listening, so one set now changes nothing for this run and
                # only lets a second listener share the port (on Windows
                # SO_REUSEADDR, on Linux SO_REUSEPORT). What a bind may reuse
                # is decided before it, in MCPHTTPServer.server_bind.

                where = "127.0.0.1" + (", ::1" if self.server6 else "")
                print(f"MCP Server: Successfully started on {where}:{port}")

                # Use timeout to make shutdown more responsive
                self.server.timeout = 1.0
                if self.server6 is not None:
                    self.server6.timeout = 1.0

            except Exception as e:
                # Construction/bind failed: report the real error to start()
                # instead of letting it infer success from a port probe.
                # Whatever one family had bound is let go, so a refused start
                # holds nothing.
                for bound in (self.server, self.server6):
                    if bound is not None:
                        bound.server_close()
                self.server = None
                self.server6 = None
                self._bind_error = e
                print(f"MCP Server error: {e}")
                self._bind_ready.set()
                self.running = False
                self.shutdown_event.set()
                print("MCP Server: Server thread exiting")
                return

            if self.server6 is not None:
                self.thread6 = threading.Thread(
                    target=serve, args=(self.server6,), daemon=True
                )
                self.thread6.start()

            # Server is fully constructed and bound; signal start() to return.
            self._bind_ready.set()
            serve(self.server)

        self.thread = threading.Thread(target=run_server, daemon=True)
        self.thread.start()

        # Wait for the thread to actually finish binding (or fail), instead of
        # sleeping a fixed interval and re-probing the port (which races the
        # async bind and cannot tell our listener from a foreign one).
        ready = self._bind_ready.wait(timeout=5.0)
        if not ready:
            self.running = False
            self.port, self.listener = previous
            raise Exception(
                f"MCP Server: Timed out waiting for bind on port {port}"
            )
        if self._bind_error is not None:
            self.running = False
            self.port, self.listener = previous
            raise Exception(
                f"MCP Server: Failed to bind to port {port}: {self._bind_error}"
            )

        print(f"MCP Server: Confirmed running on port {port}")

    def listening_on(self):
        """The addresses this run answers on, as ``host:port`` strings."""
        if not self.is_running():
            return []
        found = [f"127.0.0.1:{self.port}"]
        if self.server6 is not None:
            found.append(f"[::1]:{self.port}")
        return found

    def close_listener(self):
        """End everything this run of the server still holds."""
        if self.listener is not None:
            self.listener.closed = True
        # Close any live Streamable HTTP sessions so their SSE threads exit.
        clear_all_sessions()
        # End every subscriptions/listen stream with its graceful result.
        end_all_subscriptions()
        # A call that has not started is answered with a refusal, never run.
        refuse_queued_tasks()

    def stop(self):
        """Stop the MCP server with proper coordination and error handling."""
        if not self.running and not self._holds_a_run():
            print("MCP Server: Already stopped")
            return

        print("MCP Server: Initiating shutdown...")

        # Step 1: Signal shutdown to prevent new requests
        self.running = False
        self.shutdown_event.set()

        # Closed first: a request thread still running registers nothing from
        # here on, so what is drained below is all there is.
        self.close_listener()

        # Step 1b: Wake each accept loop now. A loop waits up to a second for
        # the next connection and a socket closed under it does not wake it, so
        # without this Stop sat out the wait of every loop. A connection made
        # to each listening address ends the wait; the loop then sees the run
        # has ended and exits. The sockets are still open here, and the wake
        # connection ends from the client side first (it sends its end at
        # once and waits for the server's), so the server side of it never
        # holds the port in TIME_WAIT, which would refuse the next bind of it.
        for server in (self.server, self.server6):
            if server is not None:
                host, port = server.server_address[:2]
                with socket.socket(server.address_family) as wake:
                    wake.settimeout(1.0)
                    if wake.connect_ex((host, port)) == 0:
                        wake.shutdown(socket.SHUT_WR)
                        if not select.select([wake], [], [], 0.5)[0]:
                            print(f"MCP Server: the accept loop on {host} did not answer its wake-up")

        # Step 2: Close both server sockets (IPv4 and IPv6) to stop accepting
        for label, server in (("", self.server), (" (IPv6)", self.server6)):
            if server:
                try:
                    print(f"MCP Server: Closing server socket{label}...")
                    server.server_close()
                    print(f"MCP Server: Server socket{label} closed")
                except Exception as e:
                    print(f"MCP Server: Error closing server socket: {e}")

        # Step 3: Wait for the server threads to finish with increased timeout
        for thread in (self.thread, self.thread6):
            if thread and thread.is_alive():
                print("MCP Server: Waiting for server thread to finish...")
                thread.join(timeout=5.0)

                if thread.is_alive():
                    print(
                        "MCP Server: Warning - server thread did not terminate within 5 seconds"
                    )
                else:
                    print("MCP Server: Server thread terminated successfully")

        # Step 4: Clean up references
        self.server = None
        self.server6 = None
        self.thread = None
        self.thread6 = None

        # Step 5: Wait for port to be released
        if hasattr(self, "port"):
            print(f"MCP Server: Waiting for port {self.port} to be released...")

            if wait_for_port_release(self.port, max_attempts=8, initial_delay=0.1):
                print(f"MCP Server: Port {self.port} successfully released")
            else:
                print(f"MCP Server: Warning - port {self.port} may still be occupied")
                print(
                    "MCP Server: This is usually temporary and will resolve automatically"
                )

        print("MCP Server: Shutdown complete")


# Global MCP server instance
mcp_server = BlenderMCPServer()


def get_mcp_server():
    """Get the global MCP server instance."""
    return mcp_server


def is_mcp_running():
    """Check if MCP server is currently running."""
    return mcp_server.is_running()


def start_mcp_server(port=DEFAULT_MCP_PORT):
    """Start the MCP server."""
    return mcp_server.start(port)


def stop_mcp_server():
    """Stop the MCP server."""
    return mcp_server.stop()


def cleanup_mcp_server():
    """Cleanup MCP server during addon unregister."""
    try:
        # A run whose accept loop ended by itself is not running, but still
        # holds its sockets and its other loop: unloaded without a stop, the
        # old generation would keep the port for the rest of the session.
        if mcp_server.is_running() or mcp_server._holds_a_run():
            print("MCP Server: Cleaning up during addon unregister...")
            stop_mcp_server()
        else:
            # Even if we think it's not running, check the port
            if hasattr(mcp_server, "port") and not is_port_available(mcp_server.port):
                print(
                    f"MCP Server: Found process on port {mcp_server.port}, waiting for release..."
                )
                wait_for_port_release(
                    mcp_server.port, max_attempts=5, initial_delay=0.2
                )
    except Exception as e:
        print(f"MCP Server: Error during cleanup: {e}")
    # A server whose thread had already ended was not stopped above.
    mcp_server.close_listener()
