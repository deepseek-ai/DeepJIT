# DeepJIT

DeepJIT is a lightweight, header-only C++20 JIT runtime for **NVIDIA CUDA GPUs** and **HUAWEI Ascend (昇腾) NPUs**. It gives C++/Python extension authors a shared interface for compiling kernel source at runtime, caching the resulting binaries, loading them onto the device, and launching them with backend-specific options.

DeepJIT handles the JIT infrastructure so that kernel libraries can focus on their device code. Both backends share runtime configuration, source and include hashing, in-memory and on-disk caches, and lazy initialization. Kernel source and compiler/launch options remain specific to the selected backend.

**Main authors:** [@guyan364](https://github.com/guyan364), [@kurisu6912](https://github.com/kurisu6912), [@LyricZhao](https://github.com/LyricZhao).

## Features

- **CUDA and Ascend backends:** use `deep_jit::Runtime<deep_jit::CUDA>` or `deep_jit::Runtime<deep_jit::Ascend>` with the same compile/load/launch workflow.
- **Kernel caching:** reuse loaded kernels in memory and compiled artifacts on disk. Cache keys account for source, tracked includes, compiler versions, effective compiler options, and an application-provided dependency signature.
- **Distributed filesystems and shared caches:** share one cache directory across users, processes, and nodes to reuse compiled kernels. Both backends support local and distributed filesystems with the required POSIX filesystem semantics; see [Shared cache](#shared-cache) for configuration.
- **Lazy initialization:** defer device and compiler discovery until the runtime is first used.
- **PyTorch integration:** use the current PyTorch CUDA or `torch_npu` stream by default, and expose the configured runtime through pybind11 with `get_jit()`.
- **Compilation controls and diagnostics:** configure runtime defaults and per-kernel overrides, inspect compilation metadata, and dump CUDA PTX/SASS or Ascend assembly. CUDA also supports a Python post-compilation hook.

### In development (WIP)

- **Cache warmup from history:** use historical cache entries to anticipate kernels that future runs may need and warm up their cache in advance, reducing compilation delays during execution. This feature is under development and is not yet available.
- **Python compilation API:** pass kernel source code directly from Python to compile CUDA or Ascend kernels. This feature is under development and is not yet available.

## Supported backends

| Backend | Device toolchain and runtime | Integration requirements |
| --- | --- | --- |
| **CUDA** | NVCC compiles CUDA source to CUBIN; the CUDA Driver API loads and launches kernels. | CUDA headers 12.4+, NVCC 12.9+, and PyTorch with CUDA support. |
| **Ascend** | Bisheng and ld.lld compile and link Ascend kernel source; ACL loads and launches kernels. | CANN with `bin/bisheng`, `bin/ld.lld`, and the Ascend `adv_api` headers; ACL headers and PyTorch with `torch_npu` runtime (`torch_npu` C++ headers/libraries are only needed on PyTorch < 2.13). |

The host environment must provide Linux (CUDA or Ascend) or native Windows (CUDA only), a C++20 compiler and standard library with `std::format` support, and the dependencies for the selected backend. The default GIL support also requires Python and pybind11; consumers that manage the GIL themselves can disable it as described under [Integration](#integration). DeepJIT is intended to be embedded into your extension as a header-only dependency. CUDA consumers should compile with `TORCH_TARGET_VERSION=0x020a000000000000` and `USE_CUDA`; this targets PyTorch's stable ABI with PyTorch 2.10 as the minimum runtime version.

On Windows, use a CUDA-supported MSVC toolset from a Visual Studio Developer Command Prompt so that `cl.exe` is available to NVCC. Compile the host extension with `/std:c++20 /MD /EHsc /Zc:preprocessor /Zc:__cplusplus` and define `NOMINMAX` and `WIN32_LEAN_AND_MEAN`. The runtime discovers `nvcc.exe` and `cuobjdump.exe` and loads the NVIDIA driver's `nvcuda.dll`. Windows exceptions retain the error message and source location but do not include the Linux-only C++ backtrace.

See [Integration](#integration) for setup, [CUDA](#cuda) for GPU usage, and [Ascend](#ascend) for NPU usage.

## Shared cache

CUDA and Ascend use the same disk-cache implementation. On Linux, it supports local and distributed filesystems that provide atomic directory rename within a filesystem and file/directory `fsync`. Builds use unique temporary directories, synchronize their contents, and publish complete entries through an atomic rename. Concurrent processes can compile the same entry and reuse the published result.

On Windows, use a local cache on a filesystem supporting atomic directory rename, such as NTFS. Files are flushed with `FlushFileBuffers` before publication using `MoveFileExW` with `MOVEFILE_WRITE_THROUGH`. Windows has no equivalent of POSIX directory `fsync`, so the Linux distributed-filesystem durability guarantee does not apply. Access is controlled by inherited Windows ACLs; the SGID/umask instructions below apply only to Linux.

Multiple users, processes, and nodes can point to the same cache directory:

```bash
export DJ_JIT_CACHE_DIR=/shared/deep_jit
```

For multi-user access, set the shared cache root's group and SGID bit as shown below. DeepJIT reads the selected root's SGID bit when creating a cache entry. If set, it applies directory permissions `0775` and file permissions `0664`, ignoring umask to prevent access problems. It preserves inherited SGID on directories. Use a trusted group and configure existing directories separately.

Have the administrator run these commands, with `$GROUP` set to a group that includes all participating users:

```bash
mkdir -p /shared/deep_jit
chgrp "$GROUP" /shared/deep_jit
chmod 2775 /shared/deep_jit
```

Without SGID, normal umask rules apply.

You can also combine a writable personal cache with a shared lookup cache:

```bash
export DJ_JIT_CACHE_DIR="$HOME/.dj:/shared/deep_jit"
```

DeepJIT searches all roots in order and writes cache misses to the first usable root. If lookup, writing, publication, compilation, or loading fails, it logs the error and tries the next root. Later roots also serve as write fallbacks; a read-only root can still supply cache hits. To configure a single consumer library, use its prefix instead, for example `MYLIB_JIT_CACHE_DIR`.

Cache filesystem operations run on an I/O worker with a separate timeout for each operation. Set `DJ_FS_TIMEOUT_MS` to change the default 10000 ms timeout; `0` disables it. Set `DJ_DISABLE_CACHE_FALLBACK=1` (default `0`) to run cache I/O directly on the calling thread without starting an I/O worker or falling back across cache roots. Both values are read once on first use. Queueing time and compiler subprocess execution are excluded. Compiler subprocesses have a 5-minute default timeout. On Linux they use `posix_spawn` and receive `SIGKILL` on timeout without blocking on reap. On Windows they run through `cmd.exe` with `CreateProcess` in a job object, which terminates the command and its descendants on timeout. A timed-out worker is detached, and subsequent operations use a new worker. After three I/O timeouts, a root is skipped for the lifetime of that runtime. Timed-out operations leave their temporary directories in place because background I/O or compiler processes can still be using them. If every root fails, the request raises an error; existing in-memory cache hits remain usable.

Windows cache lists use semicolons, preserving drive-letter colons. For example, in PowerShell:

```powershell
$env:DJ_JIT_CACHE_DIR = "$env:USERPROFILE\.dj;D:\Shared Cache\deep_jit"
```

The default cache is `$HOME/.dj`, falling back to `%USERPROFILE%\.dj` on Windows when `HOME` is unset or empty.

## Repository layout

| Path | Contents |
| --- | --- |
| [`include/deep_jit/runtime/`](include/deep_jit/runtime/) | Shared runtime and configuration. |
| [`include/deep_jit/backend/cuda/`](include/deep_jit/backend/cuda/) | CUDA compiler, device queries, kernel loading, and launch options. |
| [`include/deep_jit/backend/ascend/`](include/deep_jit/backend/ascend/) | Ascend compiler/linker integration, device queries, kernel loading, and launch options. |
| [`include/deep_jit/cache/`](include/deep_jit/cache/) | In-memory and on-disk kernel caches. |
| [`include/deep_jit/python_api.hpp`](include/deep_jit/python_api.hpp) | pybind11 registration for a consumer library's runtime. |
| [`tests/`](tests/) | CUDA and Ascend integration tests, example extensions, and device kernels. |

The root `CMakeLists.txt` is for debugging and IDE indexing. Integrate the headers into your own extension as described below; the projects under [`tests/test_cuda_proj/`](tests/test_cuda_proj/) and [`tests/test_ascend_proj/`](tests/test_ascend_proj/) provide working integration examples.

## Integration

GIL management is enabled by default and includes pybind11. Consumers that manage
the GIL themselves, such as kernels called through `torch.ops`, can compile with
`-DDJ_DISABLE_GIL=1` to make `deep_jit::GilScopedRelease` a no-op without including
pybind11 or the Python C API from this helper. In CMake, use
`target_compile_definitions(my_target PRIVATE DJ_DISABLE_GIL=1)`. Set the macro
consistently for every source file compiled into the consumer target.

Add `DeepJIT/include` to the include path of the host target, then include:

```cmake
target_include_directories(my_target PRIVATE third-party/deep_jit/include)
```

Include exactly one backend entry header. For CUDA:

```cpp
#include <deep_jit/backend/cuda/backend.hpp>
```

For Ascend:

```cpp
#include <deep_jit/backend/ascend/backend.hpp>
```

The selected header exposes its backend type:

```cpp
using JIT = deep_jit::Runtime<deep_jit::CUDA>;
```

For the Ascend header, use `deep_jit::Runtime<deep_jit::Ascend>` instead.

`create_lazy_jit` delays construction of the runtime until its first use. This also delays device and compiler discovery:

```cpp
inline auto jit = deep_jit::create_lazy_jit<deep_jit::CUDA>(
    deep_jit::Config("/absolute/path/to/my_library", "MYLIB"));
```

If configuration is only known during library initialization, start with an empty lazy object and assign its factory later:

```cpp
#include <filesystem>
#include <string>

#include <cutlass/version.h>
#include <deep_jit/backend/cuda/backend.hpp>

namespace my_library {

inline deep_jit::LazyInit<deep_jit::Runtime<deep_jit::CUDA>> jit(nullptr);

inline void init_jit(const std::string& library_root) {
    const auto library_root_path = std::filesystem::absolute(library_root);
    const auto include_dir = library_root_path / "include";

    jit = deep_jit::create_lazy_jit<deep_jit::CUDA>(
        deep_jit::Config(
            library_root_path,
            "MYLIB",
            "cutlass-" + std::to_string(CUTLASS_VERSION),
            {include_dir},
            {"my_library/"}));
}

}  // namespace my_library
```

The lazy object must receive a factory before `jit->...` or Python `get_jit()` is called.

### Config

`deep_jit::Config` has the following constructor:

```cpp
Config(std::filesystem::path python_library_root,
       std::string env_prefix,
       std::string extra_signature = {},
       std::vector<std::filesystem::path> include_dirs = {},
       std::vector<std::string> include_prefixes = {});
```

- `python_library_root` resolves relative `post_hook` paths. It must be non-empty and absolute.
- `env_prefix` selects the library-specific environment-variable prefix. It must be non-empty and cannot be `DJ`, which is reserved for global defaults.
- `extra_signature` represents dependencies that affect generated code but are not tracked by the include parser. Change it when such a dependency changes, for example `"cutlass-" + std::to_string(CUTLASS_VERSION)`.
- `include_dirs` are passed to the compiler and searched by the include parser. Every path must be absolute.
- `include_prefixes` select which angle-bracket includes are recursively tracked. For example, `"my_library/"` tracks `#include <my_library/kernel.cuh>`.

Configuration is snapshotted when `Runtime` is constructed. Do not mutate `config`, `backend`, `parser`, `disk_cache`, or `hash_base` afterward. The supported mutable per-runtime settings are `default_compiler_options` and `default_launch_options`.

Compiler, cache, include, and hook paths, as well as free-form compiler flags, are passed through a shell command. On Linux, they must not contain whitespace or shell metacharacters. Windows CUDA paths are quoted and support spaces, including the standard CUDA installation under `Program Files`; paths containing `"`, `%`, `!`, or line breaks are rejected. Free-form compiler flags must still be shell-safe.

### Registering `get_jit()`

For a pybind11 extension, DeepJIT can register the runtime type and `get_jit()` directly. The host library does not need to implement its own `get_jit` binding:

```cpp
#include <pybind11/pybind11.h>

#include <deep_jit/python_api.hpp>

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    deep_jit::register_python_api(module, my_library::jit);
}
```

Python can then obtain the same process-local runtime object:

```python
jit = my_library._C.get_jit()
```

Calling `get_jit()` initializes the lazy runtime if it has not already been initialized.

## CUDA

The CUDA backend requires CUDA headers 12.4 or newer and NVCC 12.9 or newer. It uses NVCC to generate a CUBIN. Loading through `compile()` requires exactly one CUDA kernel; `compile_without_load()` only builds the artifact and does not perform that check.

### Compile and launch

```cpp
const auto kernel = jit->compile("scale", R"(
extern "C" __global__ void scale(float* output, const float* input, int count) {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < count)
        output[index] = input[index] * 2.0f;
}
)");

jit->launch(
    kernel,
    {
        .grid_dim = dim3((count + 255) / 256, 1, 1),
        .block_dim = dim3(256, 1, 1),
    },
    output,
    input,
    count);
```

The compile tag must contain only letters, digits, and underscores. `compile()` compiles on a cache miss, loads the CUBIN, and returns a process-cached `std::shared_ptr<deep_jit::cuda::Kernel>`. `compile_without_load()` only returns the artifact directory.

Unset `deep_jit::cuda::CompilerOptions` fields inherit from the runtime defaults:

```cpp
deep_jit::cuda::CompilerOptions options {
    .optimize_level = "3",
    .fast_math = true,
    .check_no_spills = true,
    .arch = jit->device.get_arch(/* use_arch_family = */ false),
    .extra_nvcc_flags = {"-DMY_OPTION=1"},
    .post_hook = "hooks/hook_1.py",
};

const auto kernel = jit->compile("scale", source, options);
```

`nvcc_flags` replaces the default free-form NVCC flag list; structured options such as `optimize_level` are generated separately. `extra_nvcc_flags` appends per-kernel flags such as `-D` definitions. To extend the runtime defaults, append flags directly to `*jit->default_compiler_options.nvcc_flags` during initialization.

CUDA launch options include the stream, dynamic shared-memory size, grid, block, cluster, cooperative-launch, PDL, and non-portable cluster controls. Unset fields inherit from `jit->default_launch_options`, following the same override model as compiler options. Do not clear the initialized runtime defaults back to `std::nullopt`. Grid and block dimensions are required and must be positive; dynamic shared-memory size cannot be negative. An unset effective stream uses the current PyTorch CUDA stream; an explicitly supplied null stream remains the CUDA default stream.

Only one-dimensional clusters are supported (`cluster_dim.y == cluster_dim.z == 1`). Enabling `nonportable_cluster_size_allowed` sets a persistent CUDA function attribute; later launches with the option disabled do not reset that attribute.

Compile and load kernels before CUDA Graph capture. Launching an already loaded kernel is capture-compatible, including when the stream is inherited from the current PyTorch stream.

Library-wide launch defaults can be changed once during initialization:

```cpp
jit->default_launch_options.enable_pdl = true;
```

Device information is available from `jit->device`:

```cpp
const int num_sms = jit->device.get_num_sms();
const int l2_bytes = jit->device.get_num_l2_cache_bytes();
const int smem_bytes = jit->device.get_num_smem_bytes();
const int64_t clock_rate = jit->device.get_clock_rate();
const auto [major, minor] = jit->device.get_arch_pair();
const std::string family_arch = jit->device.get_arch();
const std::string concrete_arch = jit->device.get_arch(false);
```

A runtime snapshots the current CUDA device when its default architecture is initialized. Use a separate runtime per CUDA device, construct and use it while that device is current, and do not move a loaded kernel between device contexts.

### Post hook

`CompilerOptions::post_hook` selects one optional Python file under `Config::python_library_root`. For example:

```text
my_library/hooks/hook_1.py
```

Pass the file's relative path through the compiler options:

```cpp
const auto kernel = jit->compile("scale", source, {
    .post_hook = "hooks/hook_1.py",
});
```

`post_hook` inherits from `jit->default_compiler_options` like every other compiler option and is unset by default. Only `std::nullopt` disables it; an empty string is still treated as a configured hook. Once a default hook is set, the current override model cannot disable it for one kernel. The caller must provide a trusted relative path. When set, it runs after NVCC produces the CUBIN and before the artifact is published:

```bash
cd <temporary-artifact-directory>
python <absolute-python-library-root>/hooks/hook_1.py <absolute-cubin-path>
```

The script receives the absolute CUBIN path as its only argument and must modify that file in place. The configured relative `post_hook` path and file-content hash are included in the kernel cache digest; the path is also recorded in `meta.json`. Hook hashes are cached per thread, so restart the process after changing a hook file.

A hook must be deterministic for a given input CUBIN and tracked signature. Imported Python modules, auxiliary files, Python/package versions, environment variables, random state, time, and network data are not discovered automatically; represent every such dependency in `extra_signature` if it can affect output.

### Cache-key and artifact rules

The CUDA cache digest is built, in order, from:

1. `Config::extra_signature`.
2. The hash of `nvcc --version` (excluding `Built on ...` lines).
3. The effective compiler flags returned by `CompilerOptions::get_flags()`. Paths in `Config::include_dirs` are intentionally excluded, while any `-I...` placed directly in `nvcc_flags` or `extra_nvcc_flags` remains part of the digest.
4. The selected `post_hook` path and file-content hash.
5. The parser digest of the source and its tracked include tree.

Each component is prefixed by its fixed-width byte length before it is added to the two-state FNV-1a hash, so boundaries remain unambiguous even for binary strings containing zero bytes. The final digest is a 32-character hexadecimal string. This is a fast cache checksum, not a cryptographic hash.

The compile tag is not part of the digest. A disk entry is stored as:

```text
<cache-root>/cache_v2/<tag>/<digest_prefix>/<digest>/
```

> [!note]
> Previous versions of DeepJIT stores a disk entry at:
>
> ```text
> <cache-root>/cache/<tag>.<digest>/
> ```
>
> These legacy disk entries can still be consumed by DeepJIT, but new disk entries will use the latest cache directory hierarchy.

Cache roots must be trusted. A directory carrying a `.committed` marker is treated as a completed artifact and its CUBIN may be loaded directly.

An entry contains `kernel.cu`, `kernel.cubin`, `meta.json`, `.committed`, and optional `kernel.ptx` or `kernel.sass` files. `meta.json` records the NVCC command arguments used in the temporary build directory, config fields, compiler information, and effective compiler options, including the selected `post_hook` path. When a non-null `extra_meta` (`deep_jit::json`) argument is passed to `compile()` or `compile_without_load()`, it is also recorded under the top-level `"extra"` key (and omitted when `nullptr`); `extra_meta` does not affect the cache digest. Temporary paths in that command may no longer exist after publication. It does not record the surrounding `cd`, stderr redirection, post-hook command, or dump commands.

`dump_ptx` and `dump_sass` control extra artifacts but do not affect the cache digest. They only run when compilation actually occurs; a pre-existing cache hit is not rebuilt to add missing dumps.

The cache key assumes the external compiler environment is stable. Variables such as `NVCC_PREPEND_FLAGS`, `NVCC_APPEND_FLAGS`, `CPATH`, host-compiler selection, and transitive third-party header changes are not discovered automatically. Avoid such implicit inputs or represent them in `extra_signature`/explicit compiler flags. Excluding tracked include-directory paths is safe only when moving the same header contents does not change compilation behavior such as embedded `__FILE__` strings.

### Include parser

The root source is always hashed. An included file is recursively tracked only when both of the following are true:

- The directive uses a literal angle-bracket include: `#include <...>`.
- The included filename starts with one of `Config::include_prefixes`.

The parser is intentionally a line-oriented scanner, not a C preprocessor. A tracked directive must use the canonical single-line form `#include <...>` (whitespace around `#`, `include`, and the filename is allowed). It does not interpret comments between tokens, macro-expanded includes, backslash continuations, or conditional compilation; an include inside `#if 0` is still scanned.

Tracked files are resolved by checking `include_dirs` in order and using the first matching path. A tracked file that cannot be found is an error. The same rules are applied recursively to includes inside tracked files.

Quoted includes such as `#include "kernel.cuh"` are rejected. Macro-based includes are not tracked. Angle-bracket includes that do not match any configured prefix are accepted by the compiler but ignored by the parser.

For example, with:

```cpp
deep_jit::Config(
    std::filesystem::path("/opt/my_library"),
    "MYLIB",
    "cutlass-40000",
    {std::filesystem::path("/opt/my_library/include")},
    {"my_library/"});
```

`#include <my_library/kernel.cuh>` is tracked, while `#include <cutlass/cutlass.h>` is not. The CUTLASS version is instead represented by `extra_signature`.

Tracked include graphs must not contain cycles. Header digests are cached for the lifetime of a runtime, so recreate the runtime after changing tracked header files.

### Environment variables

For `Config("/absolute/path/to/my_library", "MYLIB")`, every DeepJIT setting is resolved in this order:

```text
MYLIB_<SUFFIX> > DJ_<SUFFIX> > built-in default
```

For example:

```text
MYLIB_JIT_CACHE_DIR > DJ_JIT_CACHE_DIR > $HOME/.dj
```

The library prefix therefore allows one consumer to be configured independently, while the reserved `DJ_` prefix provides process-wide defaults. Boolean values accept `true`/`false`, `yes`/`no`, or any integer, case-insensitively.

Only the library-prefixed and `DJ_` forms are read. An unprefixed variable such as `JIT_CACHE_DIR` or `JIT_DEBUG` has no effect.

Set JIT environment variables before the first runtime construction (normally before the first `get_jit()` or `jit->...`). Cache roots, compiler selection, C++ standard, and default compiler options are snapshotted then. Compiler-command printing and load-time diagnostics are read again when compile/load runs; changing variables after initialization can therefore produce a mixed configuration and is unsupported.

| Suffix | Default                         | Behavior |
| --- |---------------------------------| --- |
| `JIT_CACHE_DIR` | `$HOME/.dj` (Windows fallback: `%USERPROFILE%\.dj`) | Cache root, or a colon-separated list on Linux / semicolon-separated list on Windows. Roots are searched in order and later roots serve as write fallbacks on failure. Empty values or empty list elements are rejected. |
| `JIT_DEBUG` | `0`                             | Enables compiler-command and load diagnostics. CUDA also enables PTXAS output, line info, and PTX/SASS dumps. |
| `JIT_NVCC_COMPILER` | `<discovered-toolkit>/bin/nvcc` (`nvcc.exe` on Windows) | Overrides the NVCC executable. |
| `JIT_CPP_STANDARD` | `20`                            | Selects the C++ standard passed to NVCC as `-std=c++<value>`. |
| `JIT_KERNEL_DEBUG_INFO` | `0`                             | Adds Bisheng kernel debug information. |
| `JIT_LAUNCH_TIMEOUT` | `300`                           | Sets the Ascend kernel launch timeout in seconds; `0` disables it. |
| `JIT_PRINT_COMPILER_COMMAND` | `0`                             | Prints compiler and disassembler commands. |
| `JIT_PTXAS_VERBOSE` | `0`                             | Adds verbose PTXAS output and prints it after compilation. |
| `JIT_CHECK_NO_SPILLS` | `0`                             | Adds `--warn-on-spills` and rejects register spills. |
| `JIT_CHECK_NO_LOCAL_MEMORY` | `0`                             | Adds `--warn-on-local-memory-usage` and rejects any local-memory usage. |
| `JIT_PRINT_LOAD_TIME` | `0`                             | Prints kernel-binary loading time. |
| `JIT_WITH_LINEINFO` | `0`                             | Adds CUDA source line information. |
| `JIT_DUMP_ASM` | `0`                             | Generates CUDA PTX/SASS or Ascend assembly artifacts on a cache miss. |
| `JIT_DUMP_PTX` | `0`                             | Generates a PTX artifact on a cache miss. |
| `JIT_DUMP_SASS` | `0`                             | Generates a SASS artifact on a cache miss. |

CUDA toolkit and cache discovery also use these standard environment variables:

| Variable | Behavior |
| --- | --- |
| `HOME` | Used for the default `$HOME/.dj` cache path. Required on Linux. |
| `USERPROFILE` | Windows default-cache fallback when `HOME` is unset or empty. |
| `CUDA_HOME` | First CUDA toolkit-root candidate. |
| `CUDA_PATH` | CUDA toolkit-root fallback when `CUDA_HOME` is unset or empty. |
| `PATH` | Used by `which nvcc` on Linux or `where.exe nvcc.exe` on Windows when neither CUDA root variable identifies a toolkit. The first Windows match is used. |

On Linux, if both CUDA root variables are unset or empty and `which nvcc` fails, DeepJIT tries `/usr/local/cuda`. Windows has no fixed toolkit-root fallback. A non-empty but invalid `CUDA_HOME` or `CUDA_PATH` is treated as an error rather than skipped.

`JIT_NVCC_COMPILER` overrides the executable after CUDA-home discovery. A valid CUDA root must still be discoverable through `CUDA_HOME`, `CUDA_PATH`, `PATH`, or `/usr/local/cuda` (Linux only). SASS dumping additionally requires an executable `cuobjdump` (`cuobjdump.exe` on Windows) under that discovered toolkit root.

### Platform regression tests

`python tests/test_platform.py` builds and runs the host utility/cache tests without PyTorch or a GPU. On Windows, run it from a Visual Studio Developer Command Prompt; on Linux, a C++20 compiler and the elfutils development headers are required. Set `CXX` to override the host compiler.

`python tests/test_executor.py` checks the I/O worker's timeout, recovery, and shutdown behavior on either platform. The syscall fault-injection suite, `python tests/test_fault_injection`, is Linux-only.

On Windows, setting `DEEP_JIT_TEST_CUDA=1` additionally checks CUDA headers and a pybind11 consumer, and compiles a kernel through NVCC, including PTX output, a Python post-hook, and cache publication with paths containing spaces. SASS coverage runs when the optional `cuobjdump.exe` is installed. This requires CUDA 12.9+ and PyTorch 2.10+ headers, but no GPU. The existing `tests/test_cuda.py` suite exercises GPU integration on Linux and includes Linux-specific fork/process-group tests.

## Ascend

The Ascend backend requires ACL headers, PyTorch with `torch_npu` runtime (`torch_npu` C++ headers on PyTorch < 2.13), and a CANN toolkit containing `bin/bisheng` and `bin/ld.lld`. It compiles `kernel.asc` to `kernel.rel.o`, links `kernel.o`, parses the unique `.ascend.meta.*` kernel name, and loads it through ACL.

```cpp
inline auto jit = deep_jit::create_lazy_jit<deep_jit::Ascend>(
    deep_jit::Config(
        "/absolute/path/to/my_library",
        "MYLIB",
        {},
        {"/absolute/path/to/my_library/include"},
        {"my_library/"}));

const auto kernel = jit->compile("scale", source);
jit->launch(kernel, {.num_blocks = num_blocks}, output, input, count);
```

An unset stream uses the current torch_npu stream. `num_blocks` is required. `num_ubuf_bytes` controls dynamic UB size, and `num_launch_timeout_secs` defaults to `JIT_LAUNCH_TIMEOUT`.
When `ASCEND_LAUNCH_BLOCKING` is enabled, DeepJIT synchronizes the device after every launch.

`deep_jit::ascend::CompilerOptions` supports the optimization level, `dav-*` architecture, debug information, assembly dumping, and replace/append lists for Bisheng and linker flags. The defaults are `-O2`, `--cce-aicore-only`, VF loop unrolling, and `ld.lld -m aicorelinux -Ttext 0 --no-mmap-output-file`. `<toolkit>/aarch64-linux/asc/include/adv_api` is required and added automatically.

Assembly dumping writes Bisheng saved intermediates under the artifact's `asm/` directory. Like CUDA's PTX/SASS dumps, it does not change the cache digest and only runs on a cache miss.

Device queries are available through `jit->device`, including `get_npu_arch()`, `get_num_sms()`/`get_num_aicore_cores()`, vector and cube core counts, UB size, and L2 size.

Toolkit discovery checks `ASCEND_HOME_PATH`, `ASCEND_TOOLKIT_HOME`, `/usr/local/Ascend/ascend-toolkit/latest`, and `/usr/local/Ascend/cann`, in that order.

For AICPU kernels, use the same `Runtime<Ascend>` with `.aicpu = true`:

```cpp
const auto kernel = jit->compile("store", source, {.aicpu = true});
jit->launch(kernel, {}, output, value);
```

The source must define one `__aicpu__ __global__` kernel returning `unsigned int`. AICPU uses `aicpu_flags` / `aicpu_linker_flags` from `CompilerOptions::default_options()` and ignores `arch`, `num_blocks`, and `num_ubuf_bytes`. Stream, timeout, and launch-blocking options still apply. The first AICPU load of each Runtime takes some time to set up device resources for future AICPU kernels. The bootstrap loader is compiled once and published to the disk cache, so later processes with the same toolkit and compiler reuse the cached build.

Append AICPU compiler/linker options with `extra_aicpu_flags` / `extra_aicpu_linker_flags`; `extra_bisheng_flags` / `extra_linker_flags` apply only to AICore. Runtime defaults and per-compile extra flags are concatenated in that order.
