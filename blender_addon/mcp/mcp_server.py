# License: GPL-3.0-or-later
"""Pure Socket-based MCP Server for Blender integration."""

import threading
import time

from ..models.defaults import DEFAULT_MCP_PORT
from .http_handler import MCPHTTPServer
from .listener import Listener
from .server_utils import is_port_available, wait_for_port_release
from .sessions import clear_all_sessions
from .subscriptions import end_all_subscriptions
from .task_system import refuse_queued_tasks
from .tool_schemas import get_tools_list


class BlenderMCPServer:
    """Pure socket-based MCP Server for exposing Blender functionality via HTTP."""

    def __init__(self):
        self.server = None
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
        if self.is_running():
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
        # the last run, which is the one this server may still hold.
        self.port = port
        self.running = True
        self.shutdown_event.clear()  # Reset shutdown event

        # Reset bind signaling before launching the thread so start() observes
        # only this run's result (and never a stale set() from a prior start).
        self._bind_error = None
        self._bind_ready.clear()

        # Made here, on the caller's thread (Blender's main thread), because
        # describing the tools reads Blender data.
        listener = Listener(get_tools_list())
        self.listener = listener

        def run_server():
            try:
                self.server = MCPHTTPServer(("localhost", port), listener)

                # No socket option is set here: the socket is bound and
                # listening, so one set now changes nothing for this run and
                # only lets a second listener share the port (on Windows
                # SO_REUSEADDR, on Linux SO_REUSEPORT). What a bind may reuse
                # is decided before it, in MCPHTTPServer.server_bind.

                print(f"MCP Server: Successfully started on localhost:{port}")

                # Use timeout to make shutdown more responsive
                self.server.timeout = 1.0

            except Exception as e:
                # Construction/bind failed: report the real error to start()
                # instead of letting it infer success from a port probe.
                self._bind_error = e
                print(f"MCP Server error: {e}")
                self._bind_ready.set()
                self.running = False
                self.shutdown_event.set()
                print("MCP Server: Server thread exiting")
                return

            # Server is fully constructed and bound; signal start() to return.
            self._bind_ready.set()

            try:
                while self.running and not self.shutdown_event.is_set():
                    try:
                        self.server.handle_request()
                    except OSError:
                        # Socket was closed, exit gracefully
                        break
            except Exception as e:
                print(f"MCP Server error: {e}")
            finally:
                self.running = False
                self.shutdown_event.set()
                print("MCP Server: Server thread exiting")

        self.thread = threading.Thread(target=run_server, daemon=True)
        self.thread.start()

        # Wait for the thread to actually finish binding (or fail), instead of
        # sleeping a fixed interval and re-probing the port (which races the
        # async bind and cannot tell our listener from a foreign one).
        ready = self._bind_ready.wait(timeout=5.0)
        if not ready:
            self.running = False
            raise Exception(
                f"MCP Server: Timed out waiting for bind on port {port}"
            )
        if self._bind_error is not None:
            self.running = False
            raise Exception(
                f"MCP Server: Failed to bind to port {port}: {self._bind_error}"
            )

        print(f"MCP Server: Confirmed running on port {port}")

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
        if not self.running:
            print("MCP Server: Already stopped")
            return

        print("MCP Server: Initiating shutdown...")

        # Step 1: Signal shutdown to prevent new requests
        self.running = False
        self.shutdown_event.set()

        # Closed first: a request thread still running registers nothing from
        # here on, so what is drained below is all there is.
        self.close_listener()

        # Step 2: Close server socket to stop accepting connections
        if self.server:
            try:
                print("MCP Server: Closing server socket...")
                self.server.server_close()
                print("MCP Server: Server socket closed")
            except Exception as e:
                print(f"MCP Server: Error closing server socket: {e}")

        # Step 3: Wait for server thread to finish with increased timeout
        if self.thread and self.thread.is_alive():
            print("MCP Server: Waiting for server thread to finish...")
            self.thread.join(timeout=5.0)

            if self.thread.is_alive():
                print(
                    "MCP Server: Warning - server thread did not terminate within 5 seconds"
                )
            else:
                print("MCP Server: Server thread terminated successfully")

        # Step 4: Clean up references
        self.server = None
        self.thread = None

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
        if mcp_server.is_running():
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
