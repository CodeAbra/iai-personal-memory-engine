use pyo3_stub_gen::Result;

fn main() -> Result<()> {
    iai_mcp_native::stub_info_staged()?.generate()?;
    Ok(())
}
