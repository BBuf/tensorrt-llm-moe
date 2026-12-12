"""Compile and run the CPU-only ATen test against the installed PyTorch."""
import os
from pathlib import Path
import subprocess
import tempfile

import torch


def main():
    torch_dir = Path(torch.__file__).resolve().parent
    lib = torch_dir / "lib"
    source = Path(__file__).with_name("router_logits_test.cpp")
    abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "check_logits"
        subprocess.run([
            os.environ.get("CXX", "c++"), "-std=c++20", f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
            f"-I{torch_dir / 'include'}", str(source), f"-L{lib}", f"-Wl,-rpath,{lib}",
            "-ltorch_cpu", "-lc10", "-o", str(binary)
        ], check=True)
        subprocess.run([str(binary)], check=True)


if __name__ == "__main__":
    main()
