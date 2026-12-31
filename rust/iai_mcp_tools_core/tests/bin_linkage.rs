use std::process::Command;

fn has_libpython_marker(text: &str) -> bool {
    text.contains("libpython") || text.contains("Python.framework")
}

#[cfg(target_os = "macos")]
fn check_no_libpython_link(bin: &str) {
    let output = Command::new("otool")
        .arg("-L")
        .arg(bin)
        .output()
        .expect("failed to run otool");
    assert!(output.status.success(), "otool -L failed on {bin}");
    let listing = String::from_utf8_lossy(&output.stdout);
    assert!(!has_libpython_marker(&listing), "binary links libpython:\n{listing}");
}

#[cfg(target_os = "linux")]
fn check_no_libpython_link(bin: &str) {
    fn combined_text(output: &std::process::Output) -> String {
        format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
    }

    if let Ok(output) = Command::new("ldd").arg(bin).output() {
        let listing = combined_text(&output);
        assert!(!has_libpython_marker(&listing), "binary links libpython (ldd):\n{listing}");
        return;
    }
    if let Ok(output) = Command::new("readelf").arg("-d").arg(bin).output() {
        let listing = combined_text(&output);
        assert!(
            !has_libpython_marker(&listing),
            "binary links libpython (readelf -d):\n{listing}"
        );
        return;
    }
    eprintln!(
        "bin_linkage: skipping -- neither `ldd` nor `readelf` is available on this Linux host"
    );
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn check_no_libpython_link(_bin: &str) {
    eprintln!("bin_linkage: skipping -- no linkage-inspection tool wired up for this platform");
}

#[test]
fn iai_tools_run_has_no_libpython_link() {
    let bin = env!("CARGO_BIN_EXE_iai_tools_run");
    check_no_libpython_link(bin);
}
