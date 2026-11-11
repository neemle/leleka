//! Independent synthetic daemon -> real HTTP/2 -> Backend boundary tests.
//! Missing fixture credentials are supplied to an exact-test child process,
//! never by mutating the environment of a multithreaded test process.
//! These fixtures attest no physical model, GPU, archive or quality readiness.

mod dispatch_faults;
mod harness;
mod lifecycle;
mod scripted;
mod text_flow;
