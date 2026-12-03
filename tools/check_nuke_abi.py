"""
check_nuke_abi.py
=================
Verifies that every symbol RaftVectors.dll imports from LibTorch / DDImage /
CUDA DLLs is exported by the DLLs shipped with Nuke. If something is missing,
Nuke fails to load the plugin with a vague "specified procedure could not be
found" error; this script tells you exactly which symbol.

Must run inside a Visual Studio developer environment (needs dumpbin.exe):
    python check_nuke_abi.py ..\\build\\RaftVectors.dll "C:\\Program Files\\Nuke17.1v2"
"""
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


def dumpbin(*args):
    return subprocess.run(["dumpbin", *args], capture_output=True, text=True, check=True).stdout


def imports_by_dll(plugin: Path):
    """{dll_name_lower: [symbols]} from `dumpbin /imports`."""
    result = defaultdict(list)
    current = None
    for line in dumpbin("/imports", str(plugin)).splitlines():
        m = re.match(r"^\s{4}(\S+\.dll)$", line, re.IGNORECASE)
        if m:
            current = m.group(1).lower()
            continue
        m = re.match(r"^\s+[0-9A-F]+\s+(\S+)$", line)
        if current and m:
            result[current].append(m.group(1))
    return result


def exports(dll: Path):
    names = set()
    for line in dumpbin("/exports", str(dll)).splitlines():
        m = re.match(r"^\s+\d+\s+[0-9A-F]+\s+(?:[0-9A-F]{8}\s+)?(\S+)", line)
        if m:
            names.add(m.group(1))
    return names


def main():
    plugin, nuke_root = Path(sys.argv[1]), Path(sys.argv[2])
    ok = True
    for dll, symbols in sorted(imports_by_dll(plugin).items()):
        candidate = nuke_root / dll
        if not candidate.exists():
            print(f"  {dll:<24} system DLL ({len(symbols)} symbols) - skipped")
            continue
        available = exports(candidate)
        missing = [s for s in symbols if s not in available]
        status = "OK" if not missing else f"MISSING {len(missing)}"
        print(f"  {dll:<24} {len(symbols):>4} symbols  {status}")
        for s in missing:
            print(f"      - {s}")
        ok &= not missing
    print("ABI check passed" if ok else "ABI check FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
