//! Embeds the Python sources and pinned environment used by built-in worker jobs.

use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

fn runtime_files(dir: &Path, out: &mut Vec<PathBuf>) -> io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let kind = entry.file_type()?;
        if kind.is_dir() && entry.file_name() != "__pycache__" {
            runtime_files(&path, out)?;
        } else if kind.is_file()
            && matches!(
                path.extension().and_then(|ext| ext.to_str()),
                Some("py" | "pyi" | "json" | "yaml" | "typed")
            )
        {
            out.push(path);
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = Path::new(&std::env::var("CARGO_MANIFEST_DIR")?)
        .join("../../python")
        .canonicalize()?;
    let mut shared = Vec::new();
    for package in ["mrl-runtime", "mrl-rewards"] {
        runtime_files(&root.join(package).join("src"), &mut shared)?;
        shared.push(root.join(package).join("pyproject.toml"));
    }
    let output = Path::new(&std::env::var("OUT_DIR")?).join("builtin_runtime.rs");
    let mut out = BufWriter::new(std::fs::File::create(output)?);
    write_runtime(&mut out, &root, "SHARED_FILES", shared)?;
    write_runtime(
        &mut out,
        &root,
        "BUILTIN_FILES",
        ["uv.lock", "pyproject.toml"]
            .map(|file| root.join("builtin-env").join(file))
            .to_vec(),
    )?;
    let trl = root.join("adapters/mrl-adapter-trl");
    let mut trl_files = vec![trl.join("uv.lock"), trl.join("pyproject.toml")];
    runtime_files(&trl.join("src"), &mut trl_files)?;
    write_runtime(&mut out, &root, "TRL_FILES", trl_files)?;
    let verl = root.join("adapters/mrl-adapter-verl");
    let mut verl_files = vec![verl.join("uv.lock"), verl.join("pyproject.toml")];
    runtime_files(&verl.join("src"), &mut verl_files)?;
    write_runtime(&mut out, &root, "VERL_FILES", verl_files)?;
    out.flush()?;
    Ok(())
}

fn write_runtime(
    out: &mut impl Write,
    root: &Path,
    name: &str,
    mut files: Vec<PathBuf>,
) -> Result<(), Box<dyn std::error::Error>> {
    files.sort();
    writeln!(out, "const {name}: &[(&str, &[u8])] = &[")?;
    for file in files {
        println!("cargo:rerun-if-changed={}", file.display());
        let path = file
            .strip_prefix(root)?
            .to_string_lossy()
            .replace('\\', "/");
        writeln!(
            out,
            "    ({path:?}, include_bytes!({:?})),",
            file.to_string_lossy()
        )?;
    }
    writeln!(out, "];")?;
    Ok(())
}
