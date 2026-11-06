#!/usr/bin/env python3
"""Copy the teleop simulation assets from sim/ into package data.

sim/ stays the source of truth while developing (TCP calibration is installed
into sim/vr_config.json). The package carries a copy so an installed wheel
can run the keyboard simulation outside the repository. Only the meshes the
teleop scene references are copied (~20 files, not the whole 8 MB tree).

    .venv/bin/python scripts/sync_package_data.py          # copy
    .venv/bin/python scripts/sync_package_data.py --check  # exit 1 on drift
"""
import argparse
import filecmp
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'sim'
TARGET = ROOT / 'src/ir_openarm/data/sim'
SCENES = ('vr_config.json', 'openarm_v2_teleop.xml')


def referenced_files(xml_path):
    tree = ET.parse(xml_path)
    files = set()
    for tag in ('mesh', 'texture', 'hfield', 'skin'):
        for node in tree.iter(tag):
            if node.get('file'):
                files.add(node.get('file'))
    if tree.find('.//include') is not None:
        raise ValueError('teleop scene uses <include>; extend sync_package_data.py')
    return sorted(files)


def manifest():
    return list(SCENES) + referenced_files(SOURCE / 'openarm_v2_teleop.xml')


def drift():
    return [name for name in manifest()
            if not (TARGET / name).exists() or not filecmp.cmp(SOURCE / name, TARGET / name, shallow=False)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--check', action='store_true')
    args = p.parse_args()
    if args.check:
        stale = drift()
        for name in stale:
            print('out of date:', name)
        return 1 if stale else 0
    if TARGET.exists():
        shutil.rmtree(TARGET)
    for name in manifest():
        (TARGET / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SOURCE / name, TARGET / name)
    size = sum(f.stat().st_size for f in TARGET.rglob('*') if f.is_file())
    print(f'copied {len(manifest())} files ({size / 1e6:.1f} MB) -> {TARGET.relative_to(ROOT)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
