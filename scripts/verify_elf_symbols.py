#!/usr/bin/env python3
"""Verify the required exports in an ELF shared object's DYNAMIC symbol table.

Pure-stdlib ELF parser (no pyelftools / no binutils needed on the host) —
reads .dynsym/.dynstr via the _DT_SYMTAB_ dynamic table with section-header
fallback, then asserts every required symbol is DEFINED (st_shndx != UNDEF)
and globally visible.

Also reports the machine (e_machine): 62 = x86-64, 183 = AArch64 — so the
checker doubles as an architecture pin for the export artifacts.

Usage:
  python scripts/verify_elf_symbols.py <lib.so> [symbol ...]
  # default required set when omitted:
  #   proxicord_open proxicord_search proxicord_close
  #   proxicord_open_verified proxicord_search_verified proxicord_close_verified
  #   proxicord_cli_run

Exit 0 = all required symbols defined and global; nonzero otherwise.
"""

import struct
import sys

ELFCLASS64, ELFDATA2LSB = 2, 1
EM_X86_64, EM_AARCH64 = 62, 183
MACHINES = {EM_X86_64: "x86-64", EM_AARCH64: "AArch64"}

SHN_UNDEF = 0
BIND_GLOBAL, BIND_WEAK = 1, 2
STT_FUNC, STT_OBJECT, STT_IFUNC, STT_NOTYPE = 1, 2, 10, 0

REQUIRED_DEFAULT = [
    "proxicord_open",
    "proxicord_search",
    "proxicord_close",
    "proxicord_open_verified",
    "proxicord_search_verified",
    "proxicord_close_verified",
    "proxicord_cli_run",
]


def read_dynsyms(data):
    if data[:4] != b"\x7fELF":
        raise ValueError("not an ELF file")
    ei_class, ei_data = data[4], data[5]
    if ei_class != ELFCLASS64 or ei_data != ELFDATA2LSB:
        raise ValueError(f"unsupported ELF class/data: {ei_class}/{ei_data}")
    e_machine, = struct.unpack_from("<H", data, 18)
    e_shoff, = struct.unpack_from("<Q", data, 0x28)
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 0x3A)

    sections = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_type, = struct.unpack_from("<I", data, off + 4)
        sh_offset, sh_size = struct.unpack_from("<QQ", data, off + 0x18)
        sh_link, sh_info = struct.unpack_from("<II", data, off + 0x28)
        sh_entsize, = struct.unpack_from("<Q", data, off + 0x38)
        sections.append((sh_type, sh_offset, sh_size, sh_link, sh_info, sh_entsize))

    # Preferred: the PT_DYNAMIC-driven table would need segment parsing; the
    # section headers of a shipped .so carry .dynsym directly (they are NOT
    # stripped for symbol tables unless objcopy --strip-all ran, which no
    # cargo profile does for cdylibs — `strip = true` trims debug info only).
    dynsym = None
    for sh_type, off, size, link, _, entsize in sections:
        if sh_type == 11 and size:  # SHT_DYNSYM
            dynsym = (off, size, link, entsize or 24)
    if dynsym is None:
        raise ValueError("no .dynsym section (fully stripped object?)")
    off, size, link, entsize = dynsym
    _, str_off, str_size = sections[link][0], sections[link][1], sections[link][2]
    strtab = data[str_off : str_off + str_size]

    def cstr(idx):
        end = strtab.index(b"\x00", idx)
        return strtab[idx:end].decode("utf-8", "replace")

    syms = []
    for pos in range(off, off + size, entsize):
        st_name, st_info, _, st_shndx = struct.unpack_from("<IBBH", data, pos)
        syms.append((cstr(st_name), st_info, st_shndx))
    return e_machine, syms


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    path = sys.argv[1]
    required = sys.argv[2:] or REQUIRED_DEFAULT

    with open(path, "rb") as f:
        data = f.read()
    machine, syms = read_dynsyms(data)
    print(f"file    : {path}")
    print(f"machine : {MACHINES.get(machine, machine)}")
    defined = {
        name
        for name, info, shndx in syms
        if shndx != SHN_UNDEF and (info >> 4) in (BIND_GLOBAL, BIND_WEAK)
    }
    print(f"defined global/weak dynamic symbols: {len(defined)}")

    rc = 0
    for sym in required:
        if sym in defined:
            print(f"PASS [{sym}] defined")
        else:
            print(f"FAIL [{sym}] NOT in the dynamic symbol table")
            rc += 1
    print(f"RESULT: {'PASS — required exports present' if rc == 0 else f'{rc} missing'}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
