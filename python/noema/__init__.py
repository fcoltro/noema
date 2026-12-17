"""
NOEMA Python SDK (zero third-party dependencies).

Drop-in wrapper around the NOEMA compiler + Merkle build cache:
    import noema
    blend = noema.compile_contract('''
        contract blend
        kind scalar(3)
        spec (a & ~c) | (b & c)
        verify sat
    ''')
    assert blend(0xFF00, 0x00FF, 0x0F0F) == 0xF00F
"""

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Callable, Optional


def _find_noema_bin(explicit: Optional[str] = None) -> Path:
    if explicit:
        return Path(explicit)
    if "NOEMA_BIN" in os.environ:
        return Path(os.environ["NOEMA_BIN"])
    exe = "noema.exe" if platform.system() == "Windows" else "noema"
    here = Path(__file__).resolve().parent.parent.parent
    for cand in [here / "target" / "release" / exe, here / "target" / "debug" / exe]:
        if cand.exists():
            return cand
    found = shutil.which(exe)
    if found:
        return Path(found)
    raise FileNotFoundError(
        "Could not locate `noema` binary. Build with `cargo build --release` or set NOEMA_BIN."
    )


def _cache_dir() -> Path:
    base = Path(os.environ.get("NOEMA_CACHE_DIR", Path.home() / ".cache" / "noema_py"))
    base.mkdir(parents=True, exist_ok=True)
    return base


def _parse_contract_meta(src: str):
    name = "kernel"
    kind = "scalar"
    arity = 1
    for raw in src.splitlines():
        line = raw.strip()
        if line.startswith("contract "):
            name = line.split()[1]
        elif line.startswith("kind "):
            rest = line[5:].strip()
            if rest.startswith("scalar("):
                kind = "scalar"
                arity = int(rest[len("scalar("):].split(")")[0])
            elif rest.startswith("sort("):
                kind = "sort"
                arity = int(rest[len("sort("):].split(")")[0])
            elif rest.startswith("array_fold"):
                kind = "array_fold"
            elif rest.startswith("byte_scan"):
                kind = "byte_scan"
            elif rest.startswith("dot_i8"):
                kind = "dot_i8"
    return name, kind, arity


def compile_contract(
    contract_src: str,
    noema_bin: Optional[str] = None,
) -> Callable:
    """Synthesize, formally verify, Merkle-cache, and load a bare-metal NOEMA kernel via ctypes."""
    bin_path = _find_noema_bin(noema_bin)
    cache = _cache_dir()
    key = hashlib.blake2b(contract_src.strip().encode("utf-8"), digest_size=12).hexdigest()
    name, kind, arity = _parse_contract_meta(contract_src)

    work = cache / key
    work.mkdir(parents=True, exist_ok=True)
    nmac_path = work / f"{name}.nmac"
    nma_path = work / f"{name}.nma"
    out_base = work / f"lib_{name}"

    is_win = platform.system() == "Windows"
    is_arm64 = platform.machine().lower() in ("arm64", "aarch64")
    is_mac_arm64 = platform.system() == "Darwin" and is_arm64
    is_linux_arm64 = platform.system() == "Linux" and is_arm64
    if is_win:
        shared_path = work / f"lib_{name}.dll"
    elif is_mac_arm64:
        shared_path = work / f"lib_{name}.dylib"
    else:
        shared_path = work / f"lib_{name}.so"

    if not shared_path.exists():
        nmac_path.write_text(contract_src, encoding="utf-8")
        subprocess.run(
            [str(bin_path), "synth", str(nmac_path), "-o", str(nma_path)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if is_mac_arm64 or is_linux_arm64:
            obj_path = work / f"lib_{name}.o"
            cmd = [str(bin_path), "arm64", str(nma_path)]
            if is_mac_arm64:
                cmd.append("--macho")
            cmd.extend(["-o", str(obj_path)])
            subprocess.run(
                cmd,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            subprocess.run(
                ["cc", "-shared", "-o", str(shared_path), str(obj_path)],
                check=True,
            )
        else:
            subprocess.run(
                [str(bin_path), "build", str(nma_path), "--out", str(out_base)],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            if not is_win:
                obj_path = work / f"lib_{name}.o"
                subprocess.run(
                    ["cc", "-shared", "-o", str(shared_path), str(obj_path)],
                    check=True,
                )

    lib = ctypes.CDLL(str(shared_path))
    sym = getattr(lib, f"noema_{name}")

    if kind == "scalar":
        sym.argtypes = [ctypes.c_int64] * arity
        sym.restype = ctypes.c_int64
        return sym
    if kind == "array_fold":
        sym.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t, ctypes.c_int64, ctypes.c_int64]
        sym.restype = ctypes.c_int64
        return sym
    if kind == "byte_scan":
        sym.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint64]
        sym.restype = ctypes.c_int64
        return sym
    if kind == "dot_i8":
        sym.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8), ctypes.c_size_t]
        sym.restype = ctypes.c_int64
        return sym
    if kind == "sort":
        sym.argtypes = [ctypes.POINTER(ctypes.c_int64)]
        sym.restype = None
        return sym
    return sym


from .rlvr import NoemaRlvrScorer, generate_dataset

__all__ = ["compile_contract", "NoemaRlvrScorer", "generate_dataset"]
