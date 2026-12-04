use std::{env, process::Command};
fn main() {
    println!("cargo:rerun-if-changed=src");
    // HEAD can be symbolic; normal commits update the referenced branch file.
    for name in ["HEAD", "index"] {
        if let Ok(output) = Command::new("git")
            .args(["rev-parse", "--git-path", name])
            .output()
        {
            if output.status.success() {
                println!(
                    "cargo:rerun-if-changed={}",
                    String::from_utf8_lossy(&output.stdout).trim()
                );
            }
        }
    }
    if let Ok(output) = Command::new("git")
        .args(["symbolic-ref", "-q", "HEAD"])
        .output()
    {
        if output.status.success() {
            let reference = String::from_utf8_lossy(&output.stdout).trim().to_owned();
            if let Ok(path) = Command::new("git")
                .args(["rev-parse", "--git-path", &reference])
                .output()
            {
                println!(
                    "cargo:rerun-if-changed={}",
                    String::from_utf8_lossy(&path.stdout).trim()
                );
            }
        }
    }
    let revision = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        .unwrap_or_else(|| "unknown".into());
    let dirty = Command::new("git")
        .args(["status", "--porcelain"])
        .output()
        .map(|o| !o.stdout.is_empty())
        .unwrap_or(true);
    println!("cargo:rustc-env=BLOCKFLOW_BUILD_REVISION={revision}");
    println!("cargo:rustc-env=BLOCKFLOW_BUILD_DIRTY={dirty}");
    println!("cargo:rerun-if-changed=src/native.cpp");
    println!("cargo:rerun-if-env-changed=PYTHON_SYS_EXECUTABLE");
    let python = env::var("PYTHON_SYS_EXECUTABLE").unwrap_or_else(|_| "python3".into());
    let output = Command::new(&python).args(["-c", "import json,torch,sys,pathlib; from torch.utils.cpp_extension import include_paths; extra=[str(p) for root in sys.path if root for p in [pathlib.Path(root)/'triton/backends/nvidia/include'] if (p/'crt/host_config.h').exists()]+[str(p) for root in sys.path if root for p in (pathlib.Path(root)/'nvidia').glob('*/include')]; print(json.dumps({'includes':include_paths()+extra,'abi':int(torch._C._GLIBCXX_USE_CXX11_ABI),'version':torch.__version__,'cuda':torch.version.cuda is not None,'lib':str(pathlib.Path(torch.__file__).parent/'lib')}))"]).output().expect("Python with pinned PyTorch must be available to compile the LibTorch precision bridge");
    assert!(
        output.status.success(),
        "PyTorch configuration failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    // Build-dependency parsing deliberately avoids linking another tensor runtime.
    let config: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    println!(
        "cargo:rustc-env=DRIFTING_TORCH_VERSION={}",
        config["version"].as_str().unwrap()
    );
    let mut build = cc::Build::new();
    build
        .warnings(false)
        .cpp(true)
        .file("src/native.cpp")
        .flag_if_supported("-std=c++17")
        .flag_if_supported("-g0");
    for path in config["includes"].as_array().unwrap() {
        build.include(path.as_str().unwrap());
    }
    build.define(
        "_GLIBCXX_USE_CXX11_ABI",
        if config["abi"].as_i64() == Some(1) {
            "1"
        } else {
            "0"
        },
    );
    if config["cuda"].as_bool() == Some(true) {
        build.define("DD_WITH_CUDA", "1");
        println!("cargo:rustc-link-lib=c10_cuda");
        println!("cargo:rustc-link-lib=torch_cuda");
        // CUDA kernels register at library load; --as-needed otherwise drops
        // torch_cuda from binaries using only backend-neutral ATen calls.
        println!("cargo:rustc-link-arg=-Wl,--no-as-needed,-ltorch_cuda,--as-needed");
    }
    build.compile("drifting_native");
    println!(
        "cargo:rustc-link-arg=-Wl,-rpath,{}",
        config["lib"].as_str().unwrap()
    );
}
