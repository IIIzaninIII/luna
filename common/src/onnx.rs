//! ONNX Runtime, loaded from its DLL.

use std::path::{Path, PathBuf};

use ort::environment::Environment;
use ort::session::Session;

use crate::files;

/// ONNX Runtime from the DLL that [`files::onnxruntime`] finds. Only one per process: ORT refuses a second one.
pub fn environment(name: &str, dll: Option<PathBuf>) -> Result<Environment, String> {
    let dll = files::onnxruntime(dll)?;
    ort::init_from(&dll)
        .map_err(|e| format!("load {}: {e}", dll.display()))?
        .with_name(name)
        .with_telemetry(false) // on by default in the DLL for Windows
        .build()
        .map_err(|e| format!("create ORT environment: {e}"))
}

/// A session with the economical settings: 1 thread, no spinning, no memory arena.
pub fn open_session(env: &Environment, model: &Path) -> Result<Session, String> {
    if !model.exists() {
        return Err(format!("model not found: {}", model.display()));
    }
    let f = |e: ort::Error<ort::session::builder::SessionBuilder>| format!("session options: {e}");
    let mut session = Session::builder(env)
        .map_err(|e| format!("create session: {e}"))?
        .with_intra_threads(1)
        .map_err(f)?
        .with_inter_threads(1)
        .map_err(f)?
        .with_intra_op_spinning(false)
        .map_err(f)?
        .with_inter_op_spinning(false)
        .map_err(f)?
        // same as livekit's session_options() (only affects arm64)
        .with_config_entry("mlas.disable_kleidiai", "1")
        .map_err(f)?
        // no memory arena: ~2 MB less private memory, same speed
        .with_execution_providers([ort::ep::CPU::default().with_arena_allocator(false).build()])
        .map_err(f)?;
    session.commit_from_file(model).map_err(|e| format!("open {}: {e}", model.display()))
}
