# MCP schemas (vendored)

Upstream files from
[modelcontextprotocol/modelcontextprotocol](https://github.com/modelcontextprotocol/modelcontextprotocol)
at commit `fdc75bd0668db05f5b43e4fc76c2e5aa54296a42`, copied unchanged at the
paths they have there. They are under upstream's license, in `LICENSE` here,
not under this repository's.

- `schema/2026-07-28/schema.json`, `schema/2025-11-25/schema.json`,
  `schema/2025-06-18/schema.json`: the official JSON Schema of each protocol
  revision the add-on's MCP server answers.
- `schema/2026-07-28/examples/*Request/`: the official example requests of the
  current revision.

`addon_host_tests/_mcp_protocol_.py` and the rig's `bl_mcp_schema_conformance`
validate what the server really sends against these (the loader is
`blender_addon/debug/scenarios/_mcp_schema.py`), and the host test checks that
every example request gets past the transport. `MCP_SPEC_ROOTS` (one or more
checkouts of the upstream repository, separated by `os.pathsep`) replaces this
copy, which is how to try a newer upstream before refreshing it.

To refresh, copy the same paths from the new upstream commit, update the
commit above, and run both checks.
