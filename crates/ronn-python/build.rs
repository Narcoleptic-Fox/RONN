//! macOS will not link an extension module without being told that the Python
//! symbols are resolved when Python loads it. This adds that flag there only.
fn main() {
    pyo3_build_config::add_extension_module_link_args();
}
