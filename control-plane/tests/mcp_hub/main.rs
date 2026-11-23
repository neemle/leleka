//! The MCP hub against the Python fake server of the Original (`mcp_fake_server.py` next to this test, from Strata 41cf05a0 `serve/`,
//! standard library only; a test double, not part of serving): stdio and Streamable HTTP clients,
//! paging, namespacing, errors as text, timeouts, the result cap, restart on demand, cancellation.
//! The tests are skipped (with a message) when `python3` is not installed.

mod harness;
mod http_and_config;
mod stdio_servers;
