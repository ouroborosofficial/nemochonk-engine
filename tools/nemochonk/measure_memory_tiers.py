"""Probe host-memory facts relevant to NemoChonk expert streaming.

Default measurements are deliberately non-invasive: memory status, file-mapping
fault/read behavior, and small cudaHostRegister probes.  The 44.6 GiB commit
probe is opt-in because even a brief successful commit charges the workstation's
commit limit; it is not part of the proposed architecture.

Run:
  python D:\nemochonk-work\tools\measure_memory_tiers.py

Optional factual commit probe (not a design recommendation):
  python D:\nemochonk-work\tools\measure_memory_tiers.py --allow-large-commit
"""
import argparse
import ctypes
import json
import mmap
import os
import sys
import time

OUT_JSON = r'D:\nemochonk-work\opt\memory-tiers-raw.json'
OUT_MD = r'D:\nemochonk-work\opt\memory-tiers.md'
PACK = r'D:\nemochonk-work\packs\nemochonk.basalt'
EXPERT_BLOB = 3342336
EXPERT_TOTAL = 28 * 512 * EXPERT_BLOB


def xorshift64(state):
    x = state & 0xFFFFFFFFFFFFFFFF
    x ^= (x << 13) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 7
    x ^= (x << 17) & 0xFFFFFFFFFFFFFFFF
    return x & 0xFFFFFFFFFFFFFFFF


def windows_memory_status():
    if sys.platform != 'win32':
        return {'platform': sys.platform, 'available': False}
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ('dwLength', ctypes.c_ulong),
            ('dwMemoryLoad', ctypes.c_ulong),
            ('ullTotalPhys', ctypes.c_ulonglong),
            ('ullAvailPhys', ctypes.c_ulonglong),
            ('ullTotalPageFile', ctypes.c_ulonglong),
            ('ullAvailPageFile', ctypes.c_ulonglong),
            ('ullTotalVirtual', ctypes.c_ulonglong),
            ('ullAvailVirtual', ctypes.c_ulonglong),
            ('ullAvailExtendedVirtual', ctypes.c_ulonglong),
        ]
    ms = MEMORYSTATUSEX()
    ms.dwLength = ctypes.sizeof(ms)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
        return {'platform': sys.platform, 'available': False, 'error': ctypes.GetLastError()}
    return {
        'platform': sys.platform,
        'available': True,
        'total_phys': ms.ullTotalPhys,
        'avail_phys': ms.ullAvailPhys,
        'total_pagefile_commit': ms.ullTotalPageFile,
        'avail_pagefile_commit': ms.ullAvailPageFile,
        'memory_load_percent': ms.dwMemoryLoad,
    }


def probe_file_mapping():
    if not os.path.exists(PACK):
        return {'available': False, 'error': 'pack not found: ' + PACK}
    size = os.path.getsize(PACK)
    out = {'available': True, 'file_bytes': size, 'expert_bytes_expected': EXPERT_TOTAL}
    with open(PACK, 'rb') as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            # Sequential cold-ish pass over 64 MiB away from the header.  This is
            # data-oriented evidence, not a controlled cache-cold benchmark: the
            # report names it as such.
            start = min(size - (64 << 20), 2 << 20)
            t0 = time.perf_counter()
            total = 0
            for off in range(start, start + (64 << 20), 4096):
                total += mm[off]
            first_pass = time.perf_counter() - t0
            t0 = time.perf_counter()
            for off in range(start, start + (64 << 20), 4096):
                total += mm[off]
            second_pass = time.perf_counter() - t0
            out['first_pass_64mib_seconds'] = first_pass
            out['second_pass_64mib_seconds'] = second_pass
            out['first_pass_mib_s'] = 64.0 / first_pass if first_pass > 0 else 0.0
            out['second_pass_mib_s'] = 64.0 / second_pass if second_pass > 0 else 0.0
            out['checksum_guard'] = total & 0xff

            # Deterministic pseudo-random blob-granularity probes across the file.
            state = 0x9E3779B97F4A7C15
            lat = []
            probes = 64
            stride = max(1, (size - EXPERT_BLOB) // probes)
            for i in range(probes):
                state = xorshift64(state)
                off = (state % stride) + i * stride
                off = min(off, size - EXPERT_BLOB) & ~4095
                t0 = time.perf_counter()
                mm.seek(off)
                total += mm.read_byte()
                lat.append(time.perf_counter() - t0)
            lat.sort()
            out['random_page_probe_count'] = probes
            out['random_page_fault_or_hit_us_median'] = lat[probes // 2] * 1e6
            out['random_page_fault_or_hit_us_p90'] = lat[int(probes * 0.9)] * 1e6
            out['random_page_probe_note'] = 'single-byte touches, cache state uncontrolled'
        finally:
            mm.close()
    return out


def probe_host_register():
    """Small cudaHostRegister probes against anonymous bytearray memory.

    This answers whether registration is available and what small-range cost looks
    like.  It deliberately does not register the experts section: pinning a large
    file mapping would violate the memory architecture being evaluated.
    """
    try:
        import torch
        cudart = torch.cuda.cudart()
    except Exception as exc:
        return {'available': False, 'error': repr(exc)}
    rows = []
    for mib in (4, 16, 64):
        n = mib << 20
        buf = bytearray(n)
        arr = (ctypes.c_char * n).from_buffer(buf)
        ptr = ctypes.addressof(arr)
        t0 = time.perf_counter()
        rc = cudart.cudaHostRegister(ctypes.c_void_p(ptr), ctypes.c_size_t(n), ctypes.c_uint(0))
        elapsed = time.perf_counter() - t0
        row = {'mib': mib, 'return_code': int(rc), 'seconds': elapsed}
        if int(rc) == 0:
            t0 = time.perf_counter()
            urc = cudart.cudaHostUnregister(ctypes.c_void_p(ptr))
            row['unregister_seconds'] = time.perf_counter() - t0
            row['unregister_return_code'] = int(urc)
        else:
            cudart.cudaGetLastError()
        rows.append(row)
    return {'available': True, 'scope': 'anonymous small ranges only', 'rows': rows}


def probe_virtual_alloc(allow_large):
    if sys.platform != 'win32':
        return {'available': False, 'error': 'VirtualAlloc probe is Windows-specific'}
    k32 = ctypes.windll.kernel32
    k32.VirtualAlloc.restype = ctypes.c_void_p
    k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong]
    MEM_RESERVE = 0x2000
    MEM_COMMIT = 0x1000
    MEM_RELEASE = 0x8000
    PAGE_READWRITE = 0x04
    sizes = [(256 << 20, '256 MiB control')]
    if allow_large:
        sizes.append((EXPERT_TOTAL, '44.6 GiB expert total'))
    rows = []
    for n, label in sizes:
        t0 = time.perf_counter()
        p = k32.VirtualAlloc(None, ctypes.c_size_t(n), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        elapsed = time.perf_counter() - t0
        err = ctypes.GetLastError()
        row = {'label': label, 'bytes': n, 'success': bool(p), 'seconds': elapsed, 'error': err if not p else 0}
        if p:
            k32.VirtualFree(ctypes.c_void_p(p), 0, MEM_RELEASE)
        rows.append(row)
    return {'available': True, 'large_commit_allowed': allow_large, 'rows': rows,
            'note': 'allocation success only; pages were not touched and paging performance was not measured'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--allow-large-commit', action='store_true', help='briefly probe one 44.6 GiB VirtualAlloc commit')
    ap.add_argument('--out-json', default=OUT_JSON)
    ap.add_argument('--out-md', default=OUT_MD)
    args = ap.parse_args()

    result = {
        'measurement': 'nemochonk host memory tier probe',
        'created_unix': time.time(),
        'memory_status': windows_memory_status(),
        'file_mapping': probe_file_mapping(),
        'cuda_host_register': probe_host_register(),
        'virtual_alloc': probe_virtual_alloc(args.allow_large_commit),
    }
    os.makedirs(r'D:\nemochonk-work\opt', exist_ok=True)
    with open(args.out_json, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)

    lines = [
        '# NemoChonk host memory tier probe',
        '',
        'Raw data: `memory-tiers-raw.json`. This probe is evidence about mechanism feasibility, not permission to use large committed memory; `opt/CONSTRAINTS.md` remains binding.',
        '',
        '## Summary',
        '',
    ]
    ms = result['memory_status']
    if ms.get('available'):
        lines.append('| RAM total | RAM available | commit total | commit available | memory load |')
        lines.append('|---:|---:|---:|---:|---:|')
        lines.append('| {:.2f} GiB | {:.2f} GiB | {:.2f} GiB | {:.2f} GiB | {}% |'.format(
            ms['total_phys'] / 2**30, ms['avail_phys'] / 2**30,
            ms['total_pagefile_commit'] / 2**30, ms['avail_pagefile_commit'] / 2**30,
            ms['memory_load_percent']))
        lines.append('')
    fm = result['file_mapping']
    if fm.get('available'):
        lines.append('## File mapping')
        lines.append('')
        lines.append('| measurement | value | caution |')
        lines.append('|---|---:|---|')
        lines.append('| first 64 MiB pass | {:.1f} MiB/s | cache state uncontrolled |'.format(fm['first_pass_mib_s']))
        lines.append('| second 64 MiB pass | {:.1f} MiB/s | mostly warm cache |'.format(fm['second_pass_mib_s']))
        lines.append('| deterministic page-touch median | {:.1f} us | fault or cache hit, uncontrolled mix |'.format(fm['random_page_fault_or_hit_us_median']))
        lines.append('| deterministic page-touch p90 | {:.1f} us | fault or cache hit, uncontrolled mix |'.format(fm['random_page_fault_or_hit_us_p90']))
        lines.append('')
    hr = result['cuda_host_register']
    lines.append('## cudaHostRegister small-range probe')
    lines.append('')
    if hr.get('available'):
        lines.append('| range | result | register time |')
        lines.append('|---:|---:|---:|')
        for row in hr['rows']:
            lines.append('| {} MiB | rc {} | {:.3f} ms |'.format(row['mib'], row['return_code'], row['seconds'] * 1000.0))
    else:
        lines.append('Unavailable: `' + hr.get('error', 'unknown') + '`')
    lines.append('')
    va = result['virtual_alloc']
    lines.append('## VirtualAlloc probe')
    lines.append('')
    if va.get('available'):
        lines.append('| range | success | allocation call time | note |')
        lines.append('|---:|---:|---:|---|')
        for row in va['rows']:
            lines.append('| {} | {} | {:.3f} ms | pages not touched |'.format(row['label'], row['success'], row['seconds'] * 1000.0))
        if not va['large_commit_allowed']:
            lines.append('')
            lines.append('The 44.6 GiB probe was skipped. Run with `--allow-large-commit` only if a brief commit-charge spike is acceptable.')
    else:
        lines.append('Unavailable: `' + va.get('error', 'unknown') + '`')
    lines.append('')
    lines.append('## Architectural consequence')
    lines.append('')
    lines.append('The production design remains memory-mapped file bytes plus a small pinned DMA ring. A successful large VirtualAlloc probe would only prove that the commit charge can be created momentarily; it would not make a 44.6 GiB pagefile-backed expert copy acceptable on a workstation that must stay responsive.')
    with open(args.out_md, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('wrote ' + args.out_json)
    print('wrote ' + args.out_md)


if __name__ == '__main__':
    main()
