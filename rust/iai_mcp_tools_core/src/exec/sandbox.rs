use super::ExecError;

#[cfg(test)]
thread_local! {
    static FORCE_MISCONFIGURED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(crate) fn force_misconfigured_for_test(on: bool) {
    FORCE_MISCONFIGURED.with(|f| f.set(on));
}

pub fn ensure_sandbox_ready() -> Result<(), ExecError> {
    #[cfg(test)]
    {
        if FORCE_MISCONFIGURED.with(|f| f.get()) {
            return Err(ExecError::SandboxRefused(
                "sandbox mode requested but unavailable".to_string(),
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const REFUSAL_TEXT: &str = "sandbox requested but unavailable";

    #[test]
    fn default_posture_is_ok() {
        assert!(ensure_sandbox_ready().is_ok());
    }

    #[test]
    fn misconfigured_hook_refuses() {
        force_misconfigured_for_test(true);
        let result = ensure_sandbox_ready();
        force_misconfigured_for_test(false);
        assert!(result.is_err());
    }

    fn with_tools_root<T>(f: impl FnOnce() -> T) -> T {
        let _guard = crate::exec::artifact::ENV_LOCK.lock().unwrap();
        let tmp = tempfile::tempdir().unwrap();
        // SAFETY: ENV_LOCK serializes every test that touches IAI_TOOLS_ROOT.
        unsafe {
            std::env::set_var("IAI_TOOLS_ROOT", tmp.path());
        }
        let result = f();
        unsafe {
            std::env::remove_var("IAI_TOOLS_ROOT");
        }
        result
    }

    #[test]
    fn exec_spawn_run_refuses_when_seam_misconfigured() {
        with_tools_root(|| {
            force_misconfigured_for_test(true);
            let result = crate::exec::spawn_run(crate::exec::SpawnSpec {
                program: "echo".into(),
                args: vec!["hi".into()],
                timeout: None,
            });
            force_misconfigured_for_test(false);

            match result {
                Ok(_) => panic!("spawn_run must refuse when the seam is misconfigured"),
                Err(err) => assert!(
                    err.to_string().contains(REFUSAL_TEXT),
                    "unexpected error: {err}"
                ),
            }
        });
    }

    #[test]
    fn daemon_spawn_background_refuses_when_seam_misconfigured() {
        with_tools_root(|| {
            let daemon = crate::daemon::Daemon::new();
            force_misconfigured_for_test(true);
            let result = crate::daemon::Daemon::spawn_background(
                &daemon,
                crate::exec::SpawnSpec {
                    program: "echo".into(),
                    args: vec!["hi".into()],
                    timeout: None,
                },
            );
            force_misconfigured_for_test(false);

            let err =
                result.expect_err("spawn_background must refuse when the seam is misconfigured");
            assert!(
                err.to_string().contains(REFUSAL_TEXT),
                "unexpected error: {err}"
            );
        });
    }

    #[test]
    fn daemon_batch_run_refuses_when_seam_misconfigured() {
        with_tools_root(|| {
            force_misconfigured_for_test(true);
            let result = crate::daemon::batch::dispatch_tool_batch_run(&serde_json::json!({
                "commands": [{"command": "echo", "args": ["hi"]}],
            }));
            force_misconfigured_for_test(false);

            let arr = result
                .expect("dispatch_tool_batch_run only errors on malformed params")
                .as_array()
                .unwrap()
                .clone();
            assert_eq!(arr.len(), 1);
            let state = arr[0]["state"].as_str().unwrap();
            assert!(
                state.starts_with("failed:") && state.contains(REFUSAL_TEXT),
                "expected a failed state carrying the refusal text, got: {state}"
            );
        });
    }

    fn list_rs_files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                list_rs_files(&path, out);
            } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
                out.push(path);
            }
        }
    }

    #[test]
    fn command_new_is_confined_to_spawn_rs() {
        let needle = concat!("Command", "::new(");
        let src_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");

        let mut files = Vec::new();
        list_rs_files(&src_root, &mut files);
        assert!(
            !files.is_empty(),
            "guard test found no .rs files -- src_root resolution is broken: {src_root:?}"
        );

        let mut offenders = Vec::new();
        for path in &files {
            let text = std::fs::read_to_string(path).unwrap();
            let production_text = match text.find("mod tests") {
                Some(idx) => &text[..idx],
                None => &text[..],
            };
            if production_text.contains(needle) {
                let rel = path.strip_prefix(&src_root).unwrap().to_path_buf();
                if rel != std::path::Path::new("exec/spawn.rs") {
                    offenders.push(rel);
                }
            }
        }
        assert!(
            offenders.is_empty(),
            "the process-spawn call must appear only in exec/spawn.rs, also found in: {offenders:?}"
        );
    }
}
