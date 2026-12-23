import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

from torch.utils.cpp_extension import load_inline


ROOT = Path(__file__).resolve().parents[1]


CPP_SOURCE = r'''
#line 1 "embedded_exception_test.cpp"
#include <pybind11/pybind11.h>

#include <deep_jit/utils/exception.hpp>

namespace deep_jit::exception_test {

__attribute__((noinline, visibility("default"))) void panic_leaf() {
    DJ_PANIC("test failure from pybind11");
}

__attribute__((noinline, visibility("default"))) void panic_middle() {
    panic_leaf();
}

__attribute__((noinline, visibility("default"))) void panic_entry() {
    panic_middle();
}

}  // namespace deep_jit::exception_test

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("raise_exception", &deep_jit::exception_test::panic_entry);
}
'''


def python_entry(module):
    module.raise_exception()


FALLBACK_CPP_SOURCE = r'''
#include <cassert>
#include <sstream>
#include <string>

#include <deep_jit/utils/exception.hpp>

static_assert(DJ_HAS_DWFL == 0);

namespace deep_jit::exception_fallback_test {

__attribute__((noinline, visibility("default"))) void panic_without_dwfl() {
    DJ_PANIC("fallback without dwfl");
}

}  // namespace deep_jit::exception_fallback_test

int main() {
    try {
        deep_jit::exception_fallback_test::panic_without_dwfl();
        return 1;
    } catch (const deep_jit::exception::Exception& error) {
        const std::string message = error.what();
        assert(message.find("Panic error (") != std::string::npos);
        assert(message.find("fallback without dwfl") != std::string::npos);
        assert(message.find("C++ trace (most recent call first):") != std::string::npos);

        std::istringstream stream(message);
        std::string line;
        bool matched_leaf_frame = false;
        while (std::getline(stream, line)) {
            if (line.rfind("  #0 ", 0) == 0) {
                const auto plus_hex = line.find("+0x");
                const auto symbol = line.find(" deep_jit::exception_fallback_test::panic_without_dwfl() at ??:0");
                assert(plus_hex != std::string::npos and plus_hex > 5);
                assert(symbol != std::string::npos and symbol > plus_hex + 3);
                matched_leaf_frame = true;
                break;
            }
        }
        assert(matched_leaf_frame);
    }
    return 0;
}
'''


def test_fallback_without_dwfl() -> None:
    with tempfile.TemporaryDirectory(prefix='deep-jit-exception-no-dwfl-') as directory:
        source = Path(directory) / 'fallback.cpp'
        executable = Path(directory) / 'fallback'
        source.write_text(FALLBACK_CPP_SOURCE, encoding='utf-8')
        subprocess.run([
            os.environ.get('CXX', 'c++'), '-std=c++20', '-O2',
            '-fno-omit-frame-pointer', '-fno-optimize-sibling-calls', '-rdynamic',
            '-Wall', '-Wextra', '-Werror', '-DDJ_HAS_DWFL=0',
            '-I', str(ROOT / 'include'),
            str(source), '-ldl', '-o', str(executable),
        ], check=True, timeout=60)
        subprocess.run([str(executable)], check=True, timeout=30)


def main() -> None:
    test_fallback_without_dwfl()
    with tempfile.TemporaryDirectory(prefix='deep-jit-exception-') as directory:
        module = load_inline(
            name='deep_jit_exception_test',
            cpp_sources=CPP_SOURCE,
            extra_cflags=[
                '-std=c++20',
                '-O3',
                '-g1',
                '-fno-omit-frame-pointer',
                '-fno-optimize-sibling-calls',
            ],
            extra_include_paths=[str(ROOT / 'include')],
            build_directory=directory,
            with_cuda=False,
            verbose=True,
        )

        try:
            python_entry(module)
        except RuntimeError:
            python_traceback = traceback.format_exc()
        else:
            raise AssertionError('the pybind11 call did not raise RuntimeError')

        print(python_traceback, file=sys.stderr, end='')
        assert 'Traceback (most recent call last):' in python_traceback
        assert 'in python_entry' in python_traceback
        assert (
            'RuntimeError: Panic error (embedded_exception_test.cpp:8): '
            'test failure from pybind11\n'
            'C++ trace (most recent call first):\n'
        ) in python_traceback
        assert 'deep_jit::exception_test::panic_leaf()' in python_traceback
        assert 'deep_jit::exception_test::panic_middle()' in python_traceback
        assert 'deep_jit::exception_test::panic_entry()' in python_traceback
        assert 'embedded_exception_test.cpp:' in python_traceback


if __name__ == '__main__':
    main()
