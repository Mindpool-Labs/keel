//! Library surface of the `keel` binary.
//!
//! The `daemon` module serves one verified release over a Unix domain socket.
//! The `mcp` module serves the same release as a stdio JSON-RPC tool server.
//! The `service` module holds the request path that both transports share.

pub mod daemon;
pub mod mcp;
pub mod service;
