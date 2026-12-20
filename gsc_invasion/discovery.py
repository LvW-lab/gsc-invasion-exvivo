"""Finding the slices: which ``.ims`` files to analyse, which condition each belongs to, and
where its pHH3 statistics export is.
"""
from __future__ import annotations

import glob
import os
import re

__all__ = ["discover", "find_phh3_export"]


def discover(root, condition_from="folder", pattern=r"^(?P<condition>[A-Za-z0-9]+)",
             include=None):
    """Every ``.ims`` under ``root`` -> [dict(path, name, condition)].

    ``condition_from="folder"``: the condition is the sub-folder of ``root`` the file sits in.
    ``condition_from="name"``:   the condition is taken from the file name with ``pattern``,
    a regular expression with a group named ``condition`` (or one unnamed group).

    ``name`` is the path of the file relative to ``root`` without the extension, so slices in
    different condition folders keep different names even when the files are called the same.
    """
    out = []
    for dirpath, _, files in os.walk(root):
        for fn in sorted(files):
            if not fn.lower().endswith(".ims"):
                continue
            if include and not re.search(include, fn):
                continue
            rel_dir = os.path.relpath(dirpath, root)
            stem = os.path.splitext(fn)[0]
            if rel_dir != ".":
                stem = rel_dir.replace(os.sep, "/") + "/" + stem
            if condition_from == "folder":
                condition = rel_dir.split(os.sep)[0] if rel_dir != "." else "all"
            else:
                m = re.search(pattern, fn)
                if not m:
                    print(f"[skip] {fn}: does not match --pattern {pattern!r}", flush=True)
                    continue
                condition = (m.group("condition") if "condition" in (m.groupdict() or {})
                             else m.group(1))
            out.append(dict(path=os.path.join(dirpath, fn), name=stem, condition=condition))
    return out


def find_phh3_export(entry, stats_root=None, suffix="_masked",
                     pattern="Cell_*Detailed*.csv"):
    """The pHH3 statistics export of one slice, or None.

    Imaris writes the exports of ``<slice>.ims`` into a folder ``<slice>_Statistics``. That
    folder is looked for next to the ``.ims`` and, if given, anywhere under ``stats_root``
    (masked copies of the images usually live apart from the original exports). The file name is
    tried as it is and with ``suffix`` stripped, so a masked copy ``<slice>_masked.ims`` finds
    ``<slice>_masked_Statistics`` as well as ``<slice>_Statistics``. When several exports match,
    the newest one is used.
    """
    stems = [os.path.splitext(os.path.basename(entry["path"]))[0]]
    if suffix and stems[0].endswith(suffix):
        stems.append(stems[0][:-len(suffix)])
    folders = [os.path.join(os.path.dirname(entry["path"]), s + "_Statistics") for s in stems]
    if stats_root:
        for s in stems:
            folders += glob.glob(os.path.join(stats_root, "**", s + "_Statistics"),
                                 recursive=True)
    hits = []
    for folder in folders:
        if os.path.isdir(folder):
            hits += glob.glob(os.path.join(folder, pattern))
    return max(hits, key=os.path.getmtime) if hits else None
