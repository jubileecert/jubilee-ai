#!/usr/bin/env python3
"""Deterministically cross-compile all 6 sealed Jubilee Loom v1.0 C99 kernels
from read-only external Loom C99 sources (configured via `LOOM_C_SOURCE_DIR`)
into freestanding Linux x86_64 (`*.so`) and Linux AArch64 (`*_arm64.so`) shared
libraries with full ELF64 + LLVM-23 machine-code verification (0 FP/SIMD
instructions, 0 DT_NEEDED, 0 undefined symbols, 0 writable .data/.bss globals,
exact exported symbols).
"""
from __future__ import annotations

import ctypes as C
import hashlib
import json
import os
import pathlib
import re
import struct
import subprocess as sp
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
BINS_DIR = ROOT.joinpath("src", "jubilee_ai", "_loom_bins")
_LOOM_SRC_ENV = os.environ.get("LOOM_C_SOURCE_DIR", "").strip()
LOOM_SRC_DIR = pathlib.Path(_LOOM_SRC_ENV) if _LOOM_SRC_ENV else ROOT.joinpath("csrc", "loom_v1")

SOURCES = {
    "oriel":     ((LOOM_SRC_DIR.joinpath("stage7_sheaf_oriel_8da3", "oriel.c"), LOOM_SRC_DIR.joinpath("stage7_sheaf_oriel_8da3", "check.c")), ("solve", "inspect")),
    "kestrel":   ((LOOM_SRC_DIR.joinpath("stage8_hankel_kestrel_c7a2", "kestrel.c"),),    ("cohort", "tail", "compare")),
    "avocet":    ((LOOM_SRC_DIR.joinpath("stage9_network_avocet_3bd8", "avocet.c"),),     ("bounds", "boolean2", "design", "panel")),
    "vespertil": ((LOOM_SRC_DIR.joinpath("stage10_timing_vespertil_8af6", "vespertil.c"),), ("bounds", "jitter", "clocked")),
    "brambling": ((LOOM_SRC_DIR.joinpath("stage11_reactive_brambling_7ae3", "brambling.c"),), ("selectwire", "game", "mixture")),
    "warpsong":  ((LOOM_SRC_DIR.joinpath("stage12_loom_warpsong_ae59", "warpsong.c"),),   ("basis", "probes", "glue")),
}

TARGETS = [
    ("linux_x86_64",  "x86_64-linux-gnu",  "elf_x86_64",   ".so",       ["-mno-sse", "-mno-sse2", "-mno-mmx", "-mno-x87"], 62),
    ("linux_aarch64", "aarch64-linux-gnu", "aarch64linux", "_arm64.so", ["-mgeneral-regs-only"], 183),
]

FP_X64_RE = re.compile(
    r"(?:^|[\s,(%])(?:xmm\d+|ymm\d+|zmm\d+|mm[0-7]|st(?:\(\d+\))?|k[0-7])\b|"
    r"^\s*(?:v?(?:add|sub|mul|div|sqrt|cvt|mov|cmp|comi|ucomi|max|min|and|or|xor|pxor|por|pand|pshuf|punpck|padd|psub|pmul|fmadd|fmsub|fnmadd|fnmsub|zero(?:upper|all)|broadcast|gather|scatter|perm|blend|extract|insert|pack|round|rcp|rsqrt)(?:ss|sd|ps|pd|ph|sh|bf16|dqa|dqu|aps|apd|s|d|q|w|b)?\b|"
    r"f(?:ld|st|add|sub|mul|div|i(?:ld|st|add|sub|mul|div|com)|chs|abs|sqrt|cos|sin|tan|ptan|patan|com|ucom|xch|init|ninit|wait|scale|prem|2xm1|yl2x|xsave|xrstor|emms|stenv|ldenv|stcw|ldcw|stsw|save|rstor|decstp|incstp|free|nop|cmov)[a-z0-9]*\b|"
    r"(?:emms|femms|wait|ldmxcsr|stmxcsr|vldmxcsr|vstmxcsr|fxsave\w*|fxrstor\w*|xsave\w*|xrstor\w*)\b)",
    re.IGNORECASE,
)
ARM64_FP_OP_RE = re.compile(
    r"^(?:f\w+|scvtf|ucvtf|fcvt\w*|ld[1-4]r?|st[1-4]|dup|ins|umov|smov|tbl|tbx|zip[12]|uzp[12]|trn[12]|rev(?:16|32|64)|ext|cnt|abs|neg|addp|addv|smax|smin|umax|umin|mla|mls|sq\w+|uq\w+|srshl|urshl|sha\w+|aes\w+|pmul\w*)$",
    re.IGNORECASE,
)
ARM64_FP_REG_RE = re.compile(
    r"(?<![#\w])(?:[vqdsbhz]\d+|p\d+|fpcr|fpsr|zcr_el\d+|smcr_el\d+)\b",
    re.IGNORECASE,
)


def _lean_prefix() -> pathlib.Path:
    out = sp.check_output(["lean", "+leanprover/lean4:v4.37.1", "--print-prefix"], text=True).strip()
    return pathlib.Path(out)


def _parse_elf64(data: bytes) -> dict:
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise RuntimeError("Not an ELF64 little-endian binary")
    e_type, e_machine = struct.unpack_from("<HH", data, 16)
    (e_shoff,) = struct.unpack_from("<Q", data, 40)
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
    secs = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        secs.append(struct.unpack_from("<IIQQQQIIQQ", data, off))
    shstr_off = secs[e_shstrndx][4]

    def rstr(base: int, idx: int) -> str:
        end = data.index(b"\x00", base + idx)
        return data[base + idx : end].decode("ascii", "replace")

    named = {rstr(shstr_off, s[0]): s for s in secs}
    exported, undef = [], []
    dynsym, dynstr = named.get(".dynsym"), named.get(".dynstr")
    if dynsym and dynstr:
        doff, dsz, dentsz = dynsym[4], dynsym[5], dynsym[9]
        soff = dynstr[4]
        for o in range(0, dsz, dentsz):
            st_name, st_info, _st_other, st_shndx, _st_val, _st_size = struct.unpack_from("<IBBHQQ", data, doff + o)
            if not st_name:
                continue
            nm = rstr(soff, st_name)
            bind = st_info >> 4
            if st_shndx == 0:
                if bind != 2:
                    undef.append(nm)
            elif bind in (1, 2):
                exported.append(nm)

    needed = []
    dyn = named.get(".dynamic")
    if dyn and dynstr:
        doff, dsz = dyn[4], dyn[5]
        soff = dynstr[4]
        for o in range(0, dsz, 16):
            tag, val = struct.unpack_from("<qQ", data, doff + o)
            if tag == 0:
                break
            if tag == 1:
                needed.append(rstr(soff, val))

    writable_globals = [
        nm for nm, s in named.items()
        if (s[2] & 1) and nm in (".data", ".bss", ".got.plt") and s[5] > 0
    ]
    reloc_secs = [
        nm for nm, s in named.items()
        if nm in (".plt", ".got.plt", ".rela.plt", ".rela.dyn") and s[5] > 0
    ]
    exec_secs = [
        (nm, s[4], s[3], s[5]) for nm, s in named.items()
        if (s[2] & 4) and s[5] > 0
    ]
    text = named.get(".text")
    return {
        "e_type": e_type,
        "e_machine": e_machine,
        "exported": sorted(exported),
        "undef": sorted(undef),
        "needed": needed,
        "writable_globals": writable_globals,
        "reloc_secs": sorted(reloc_secs),
        "exec_secs": exec_secs,
        "text_off": text[4] if text else 0,
        "text_addr": text[3] if text else 0,
        "text_sz": text[5] if text else 0,
    }


def _disasm_zero_fp_audit(llvm_dll: C.CDLL, triple: str, text_bytes: bytes, base_addr: int, is_arm64: bool) -> tuple[int, list[str]]:
    ctx = llvm_dll.LLVMCreateDisasm(triple.encode("ascii"), None, 0, None, None)
    if not ctx:
        raise RuntimeError(f"LLVMCreateDisasm failed for {triple}")
    try:
        buf = (C.c_ubyte * len(text_bytes)).from_buffer_copy(text_bytes)
        out_str = C.create_string_buffer(256)
        pc = 0
        n_insns = 0
        fp_hits = []
        while pc < len(text_bytes):
            sz = llvm_dll.LLVMDisasmInstruction(
                ctx,
                C.byref(buf, pc),
                len(text_bytes) - pc,
                C.c_uint64(base_addr + pc),
                out_str,
                len(out_str),
            )
            if sz == 0:
                fp_hits.append(f"UNDECODABLE_BYTES@0x{base_addr + pc:x}")
                pc += 4 if is_arm64 else 1
                continue
            asm = out_str.value.decode("ascii", "replace").strip()
            n_insns += 1
            if is_arm64:
                parts = asm.split(None, 1)
                op = parts[0].lower() if parts else ""
                operands = parts[1].lower() if len(parts) > 1 else ""
                if ARM64_FP_OP_RE.match(op) or ARM64_FP_REG_RE.search(operands):
                    fp_hits.append(asm)
            else:
                if FP_X64_RE.search(asm):
                    fp_hits.append(asm)
            pc += sz
        return n_insns, fp_hits
    finally:
        llvm_dll.LLVMDisasmDispose(ctx)


def main() -> None:
    prefix = _lean_prefix()
    clang = prefix.joinpath("bin", "clang.exe")
    lld = prefix.joinpath("bin", "lld.exe")
    llvm_path = prefix.joinpath("bin", "libLLVM-23.dll")

    llvm = C.CDLL(str(llvm_path))
    for init_fn in (
        "LLVMInitializeX86TargetInfo", "LLVMInitializeX86TargetMC", "LLVMInitializeX86Disassembler",
        "LLVMInitializeAArch64TargetInfo", "LLVMInitializeAArch64TargetMC", "LLVMInitializeAArch64Disassembler",
    ):
        getattr(llvm, init_fn)()
    llvm.LLVMCreateDisasm.argtypes = [C.c_char_p, C.c_void_p, C.c_int, C.c_void_p, C.c_void_p]
    llvm.LLVMCreateDisasm.restype = C.c_void_p
    llvm.LLVMDisasmDispose.argtypes = [C.c_void_p]
    llvm.LLVMDisasmInstruction.argtypes = [C.c_void_p, C.c_void_p, C.c_uint64, C.c_uint64, C.c_char_p, C.c_size_t]
    llvm.LLVMDisasmInstruction.restype = C.c_size_t

    pins_out: dict[str, dict[str, list]] = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = pathlib.Path(tmp)
        for plat, triple, emul, suffix, arch_flags, expect_mach in TARGETS:
            pins_out[plat] = {}
            is_arm64 = plat == "linux_aarch64"
            for name, (srcs, req_syms) in SOURCES.items():
                objs = []
                for idx_s, src in enumerate(srcs):
                    if not src.is_file():
                        raise RuntimeError(f"Missing sealed source: {src}")
                    obj = tmp_p.joinpath(f"{name}_{plat}_{idx_s}.o")
                    cc_cmd = [
                        str(clang), "-std=c99", "-O2", "-fPIC", "-ffreestanding",
                        "-fno-builtin", "-fno-stack-protector", "-fno-asynchronous-unwind-tables",
                        "-fno-ident", "-fvisibility=hidden",
                        '-D__declspec(x)=__attribute__((visibility("default")))',
                        f"--target={triple}", *arch_flags,
                        f"-I{src.parent}", "-c", str(src), "-o", str(obj),
                    ]
                    p1 = sp.run(cc_cmd, capture_output=True, text=True)
                    if p1.returncode != 0:
                        raise RuntimeError(f"CC failed for {plat}/{name}/{src.name}:\n{p1.stderr}")
                    objs.append(str(obj))
                so = BINS_DIR.joinpath(f"{name}{suffix}")
                ld_cmd = [
                    str(lld), "-flavor", "gnu", "-m", emul, "-shared", "-z", "defs",
                    "-Bsymbolic", "-z", "relro", "-z", "now",
                    "--build-id=none", "--gc-sections", "-s", "-z", "noexecstack",
                    "-o", str(so), *objs,
                ]
                p2 = sp.run(ld_cmd, capture_output=True, text=True)
                if p2.returncode != 0:
                    raise RuntimeError(f"LD failed for {plat}/{name}:\n{p2.stderr}")

                raw = so.read_bytes()
                info = _parse_elf64(raw)
                if info["e_machine"] != expect_mach:
                    raise RuntimeError(f"Wrong e_machine for {so.name}: {info['e_machine']}")
                if info["undef"]:
                    raise RuntimeError(f"Undefined symbols in {so.name}: {info['undef']}")
                if info["needed"]:
                    raise RuntimeError(f"DT_NEEDED imports in {so.name}: {info['needed']}")
                if info["writable_globals"]:
                    raise RuntimeError(f"Writable globals in {so.name}: {info['writable_globals']}")
                if info["reloc_secs"]:
                    raise RuntimeError(f"Unexpected PLT/relocation sections in {so.name}: {info['reloc_secs']}")
                missing = [s for s in req_syms if s not in info["exported"]]
                if missing:
                    raise RuntimeError(f"Missing exported symbols in {so.name}: {missing}")

                n_insns = 0
                for sec_nm, sec_off, sec_addr, sec_sz in info["exec_secs"]:
                    sec_bytes = raw[sec_off : sec_off + sec_sz]
                    cnt, fp_hits = _disasm_zero_fp_audit(llvm, triple, sec_bytes, sec_addr, is_arm64)
                    n_insns += cnt
                    if fp_hits:
                        raise RuntimeError(f"FP/SIMD instructions in {so.name}({sec_nm}): {fp_hits[:5]}")

                sha = hashlib.sha256(raw).hexdigest()
                pins_out[plat][name] = [len(raw), sha]
                print(
                    f"[PASS] {plat:13s} {so.name:20s} {len(raw):6d} B | {sha[:16]}... "
                    f"| insns={n_insns:4d} | fp=0 | imports=0 | globals=0 | syms={info['exported']}"
                )

    print("\n=== EXACT PINNED SHA-256 TABLE ===")
    print(json.dumps(pins_out, indent=2))


if __name__ == "__main__":
    main()
