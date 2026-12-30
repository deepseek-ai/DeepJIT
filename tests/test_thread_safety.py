import os
from pathlib import Path
import subprocess
import tempfile


def test_thread_safety():
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix='deep-jit-thread-safety-') as directory:
        executable = str(Path(directory) / 'test_thread_safety')
        subprocess.run([
            os.environ.get('CXX', 'c++'), '-std=c++20', '-O2', '-pthread',
            '-Wall', '-Wextra', '-Werror', '-I', str(root / 'include'),
            str(root / 'tests/test_thread_safety.cpp'), '-o', executable,
        ], check=True, timeout=60)
        subprocess.run([executable], check=True, timeout=30)


if __name__ == '__main__':
    test_thread_safety()
