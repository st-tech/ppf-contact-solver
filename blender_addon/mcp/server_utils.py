# License: GPL-3.0-or-later
"""Cross-platform utility functions for MCP server operations."""

import socket
import sys
import time


def ipv6_loopback_available():
    """Whether this host can listen on the IPv6 loopback (``::1``).

    Decided by binding ``::1`` on a port the system picks, so a host with IPv6
    switched off (or a Python built without it) answers False, and any other
    failure to bind a given port on ``::1`` is a port that is taken, never
    "IPv6 is unavailable".
    """
    if not socket.has_ipv6:
        return False
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            sock.bind(("::1", 0))
    except OSError:
        return False
    return True


def is_port_available(port, host="localhost"):
    """Check if a port is available for binding, on IPv4 and on IPv6.

    On Windows, ``SO_REUSEADDR`` allows a new socket to bind on top of an
    already-listening one, which would make this check return True even
    when a listener is active. The check must behave like the real
    HTTPServer bind (no reuse) so that a running server is correctly
    detected as "port in use".

    The wildcard address is probed too: Windows lets a bind to the loopback
    succeed beside another program's listener on 0.0.0.0 (as
    ``core.connection._port_is_in_use`` says), so the server would start
    on a port that program holds, which a taken port is refused for.

    The server listens on ``127.0.0.1`` and, where the host has IPv6, on
    ``::1`` as well, so the port must be free on both, and the IPv6 wildcard
    (``::``) is probed for the same reason as 0.0.0.0. A host without IPv6
    probes IPv4 only.
    """
    for address in (host, "0.0.0.0"):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                if sys.platform != "win32":
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind((address, port))
        except OSError:
            return False
    if ipv6_loopback_available():
        for address in ("::1", "::"):
            try:
                with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as sock:
                    if sys.platform != "win32":
                        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    # Only the IPv6 side: the IPv4 side was probed above, and a
                    # dual-stack wildcard would answer for it a second time.
                    sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
                    sock.bind((address, port))
            except OSError:
                return False
    return True


def wait_for_port_release(port, host="localhost", max_attempts=10, initial_delay=0.1):
    """Wait for a port to be released with exponential backoff.

    Args:
        port: Port number to check
        host: Host address (default: localhost)
        max_attempts: Maximum number of attempts
        initial_delay: Initial delay in seconds

    Returns:
        bool: True if port becomes available, False if timeout
    """
    delay = initial_delay

    for attempt in range(max_attempts):
        if is_port_available(port, host):
            if attempt > 0:
                print(f"Port {port} became available after {attempt + 1} attempts")
            return True

        if attempt < max_attempts - 1:  # Don't sleep on last attempt
            print(
                f"Port {port} still occupied, waiting {delay:.2f}s... (attempt {attempt + 1}/{max_attempts})"
            )
            time.sleep(delay)
            delay = min(delay * 1.5, 2.0)  # Exponential backoff with max 2s

    return False
