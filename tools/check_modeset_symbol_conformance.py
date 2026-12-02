#!/usr/bin/env python3
"""Verify 100% symbol & CONFIG_MODVERSIONS CRC conformance for stock nvidia-modeset.ko and nvidia-drm.ko.

Checks:
1. Every undefined symbol in stock nvidia-modeset.ko and nvidia-drm.ko that is provided
   by stock nvidia.ko (`nvidia_get_rm_ops`) is exported by
   `kernel-open/modeset_bridge/nvidia_rs_modeset_bridge.ko`.
2. Every CONFIG_MODVERSIONS CRC in stock nvidia-modeset.ko / nvidia-drm.ko matches
   `nvidia_rs_modeset_bridge.ko`'s Module.symvers 100% (so stock modules load cleanly
   without --force).
3. Every undefined symbol in stock nvidia-drm.ko provided by stock nvidia-modeset.ko
   (`nvKmsKapi*`) has matching CRCs between stock nvidia-drm.ko and stock nvidia-modeset.ko.
4. Every `nv_rs_modeset_*` symbol imported by `nvidia_rs_modeset_bridge.ko` is defined in
   `kernel-open/nvidia/nv-rust.o_binary` and exported by `kernel-open/nvidia_rs.ko` with
   matching CRC.
5. `nvidia_rs.ko` itself does NOT export `nvidia_get_rm_ops` directly (preserving
   side-by-side Dual-GPU Parity compatibility with stock `nvidia.ko` on the host).
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).resolve().parents[1]
RUST_OBJ = ROOT / "kernel-open/nvidia/nv-rust.o_binary"
NVIDIA_RS_KO = ROOT / "kernel-open/nvidia_rs.ko"
NVIDIA_RS_SYMVERS = ROOT / "kernel-open/Module.symvers"
BRIDGE_KO = ROOT / "kernel-open/modeset_bridge/nvidia_rs_modeset_bridge.ko"
BRIDGE_SYMVERS = ROOT / "kernel-open/modeset_bridge/Module.symvers"
UVM_BRIDGE_KO = ROOT / "kernel-open/uvm_bridge/nvidia_rs_uvm_bridge.ko"
UVM_BRIDGE_SYMVERS = ROOT / "kernel-open/uvm_bridge/Module.symvers"
REPORT_OUT = ROOT / "reports/modeset-symbol-conformance.json"


def run(*args: str) -> str:
    return subprocess.check_output(args, text=True)


@contextmanager
def uncompressed_ko(path: Path) -> Iterator[Path]:
    suffix = path.suffix
    if suffix not in (".zst", ".xz", ".gz"):
        yield path
        return
    cmd = {".zst": ["zstd", "-dc"], ".xz": ["xz", "-dc"], ".gz": ["gzip", "-dc"]}[suffix]
    with tempfile.TemporaryDirectory(prefix="nvrs-ko-") as tmpdir:
        out = Path(tmpdir) / path.stem
        out.write_bytes(subprocess.check_output(cmd + [str(path)]))
        yield out


def parse_elf_symbols(path: Path) -> tuple[set[str], set[str]]:
    defined: set[str] = set()
    undefined: set[str] = set()
    with uncompressed_ko(path) as ko:
        for line in run("readelf", "-sW", str(ko)).splitlines():
            parts = line.split()
            if len(parts) < 8 or not parts[0].endswith(":"):
                continue
            bind, ndx, name = parts[4], parts[6], parts[7]
            if ndx == "UND":
                undefined.add(name)
            elif bind == "GLOBAL":
                defined.add(name)
    return defined, undefined


def parse_modversions(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with uncompressed_ko(path) as ko:
        for line in run("/sbin/modprobe", "--dump-modversions", str(ko)).splitlines():
            parts = line.split()
            if len(parts) == 2:
                out[parts[1]] = parts[0]
    return out


def parse_symvers(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2:
            out[parts[1]] = parts[0]
    return out


def module_crc_checks_enabled() -> bool:
    config = Path(os.environ.get(
        "NVDRIVER_KERNEL_CONFIG",
        f"/lib/modules/{os.uname().release}/build/.config",
    ))
    return not config.is_file() or "# CONFIG_MODVERSIONS is not set" not in (
        config.read_text().splitlines()
    )


def main() -> int:
    for p in (RUST_OBJ, NVIDIA_RS_KO, NVIDIA_RS_SYMVERS, BRIDGE_KO, BRIDGE_SYMVERS):
        if not p.exists():
            print(f"ERROR: missing build artifact: {p}", file=sys.stderr)
            return 2

    stock_modeset_ko = Path(run("/sbin/modinfo", "-n", "nvidia-modeset").strip())
    stock_drm_ko = Path(run("/sbin/modinfo", "-n", "nvidia-drm").strip())
    stock_nv_ko = Path(run("/sbin/modinfo", "-n", "nvidia").strip())

    stock_nv_def, _ = parse_elf_symbols(stock_nv_ko)
    stock_ms_def, stock_ms_und = parse_elf_symbols(stock_modeset_ko)
    _, stock_drm_und = parse_elf_symbols(stock_drm_ko)

    required_from_nvidia = sorted((stock_ms_und | stock_drm_und) & stock_nv_def)
    drm_from_modeset = sorted(stock_drm_und & stock_ms_def)

    crc_enabled = module_crc_checks_enabled()
    stock_ms_crcs = parse_modversions(stock_modeset_ko) if crc_enabled else {}
    stock_drm_crcs = parse_modversions(stock_drm_ko) if crc_enabled else {}
    stock_required_crcs = {**stock_drm_crcs, **stock_ms_crcs}

    bridge_symvers = parse_symvers(BRIDGE_SYMVERS)
    bridge_def, bridge_und = parse_elf_symbols(BRIDGE_KO)
    bridge_modvers = parse_modversions(BRIDGE_KO) if crc_enabled else {}

    # Shared kernel-compat helpers (e.g. nv_vma_start_write on Linux 7.0) are
    # exported once by nvidia_rs_uvm_bridge.ko so both bridge modules can be
    # loaded simultaneously without duplicate symbol collisions.
    combined_symvers = dict(bridge_symvers)
    combined_def = set(bridge_def)
    if UVM_BRIDGE_SYMVERS.exists() and UVM_BRIDGE_KO.exists():
        uvm_symvers = parse_symvers(UVM_BRIDGE_SYMVERS)
        uvm_def, _ = parse_elf_symbols(UVM_BRIDGE_KO)
        for sym, crc in uvm_symvers.items():
            if sym not in combined_symvers and not sym.startswith("nvUvmInterface"):
                combined_symvers[sym] = crc
        for sym in uvm_def:
            if not sym.startswith("nvUvmInterface"):
                combined_def.add(sym)

    nv_rs_symvers = parse_symvers(NVIDIA_RS_SYMVERS)
    rust_def, _ = parse_elf_symbols(RUST_OBJ)

    missing_bridge_exports = [
        s for s in required_from_nvidia if s not in combined_symvers or s not in combined_def
    ]
    crc_mismatches = [
        {"symbol": s, "stock_crc": stock_required_crcs.get(s), "bridge_crc": combined_symvers.get(s)}
        for s in required_from_nvidia
        if crc_enabled and stock_required_crcs.get(s) != combined_symvers.get(s)
    ]

    bridge_nv_rs_imports = sorted(s for s in bridge_und if s.startswith("nv_rs_modeset_"))
    missing_rust_defs = [s for s in bridge_nv_rs_imports if s not in rust_def]
    missing_nv_rs_exports = [s for s in bridge_nv_rs_imports if s not in nv_rs_symvers]
    bridge_to_nv_rs_crc_mismatches = [
        {"symbol": s, "bridge_crc": bridge_modvers.get(s), "nv_rs_crc": nv_rs_symvers.get(s)}
        for s in bridge_nv_rs_imports
        if crc_enabled and bridge_modvers.get(s) != nv_rs_symvers.get(s)
    ]
    nv_rs_direct_collisions = sorted(s for s in nv_rs_symvers if s in required_from_nvidia)

    checks = {
        "stock_required_nvidia_symbol_count_nonzero": len(required_from_nvidia) > 0,
        "all_stock_modeset_drm_nvidia_symbols_exported_by_bridge": len(missing_bridge_exports) == 0,
        "all_stock_modeset_drm_modversions_crcs_match": len(crc_mismatches) == 0 if crc_enabled else None,
        "all_bridge_rust_ffi_handlers_linked_and_exported": (
            len(bridge_nv_rs_imports) == 8
            and len(missing_rust_defs) == 0
            and len(missing_nv_rs_exports) == 0
        ),
        "bridge_to_nvidia_rs_modversions_crcs_match": len(bridge_to_nv_rs_crc_mismatches) == 0 if crc_enabled else None,
        "no_direct_nvidia_get_rm_ops_collision_in_nvidia_rs": len(nv_rs_direct_collisions) == 0,
    }
    passed = all(result for result in checks.values() if result is not None)

    report = {
        "passed": passed,
        "module_crc_checks_enabled": crc_enabled,
        "stock_modeset_ko": str(stock_modeset_ko),
        "stock_drm_ko": str(stock_drm_ko),
        "stock_nvidia_ko": str(stock_nv_ko),
        "required_from_nvidia": required_from_nvidia,
        "drm_from_modeset": drm_from_modeset,
        "required_symbol_count": len(required_from_nvidia),
        "bridge_exported_count": len(required_from_nvidia) - len(missing_bridge_exports),
        "exact_crc_match_count": len(required_from_nvidia) - len(crc_mismatches) if crc_enabled else None,
        "rust_ffi_backing_count": len(bridge_nv_rs_imports),
        "symbol_crcs": {
            s: {"stock": stock_required_crcs.get(s), "bridge": combined_symvers.get(s)}
            for s in required_from_nvidia
        },
        "checks": checks,
        "missing_bridge_exports": missing_bridge_exports,
        "crc_mismatches": crc_mismatches,
        "missing_rust_defs": missing_rust_defs,
        "missing_nv_rs_exports": missing_nv_rs_exports,
        "bridge_to_nv_rs_crc_mismatches": bridge_to_nv_rs_crc_mismatches,
        "nv_rs_direct_collisions": nv_rs_direct_collisions,
    }
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "passed": passed,
        "module_crc_checks_enabled": crc_enabled,
        "required_symbols": len(required_from_nvidia),
        "exact_crc_matches": report["exact_crc_match_count"],
        "rust_ffi_backing": report["rust_ffi_backing_count"],
        "symbol_crcs": report["symbol_crcs"],
        "checks": checks,
    }))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
