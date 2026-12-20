#
#  Mask GSC surfaces for every .ims in a folder (Imaris 11 Python XTension)
#
#  Does for each .ims in FOLDERS what Image Edit > Object Masking Channels... does by hand
#  (Objects = GSC, Channel = the 488_GFP channel, rest default): a new channel
#  "Masked 488_GFP_25um_Zyla-T" = GFP intensity inside the GSC surfaces, 0 outside, and saves that as a
#  NEW file <folder>\masked\<name>_masked.ims (the original keeps its surfaces; a script-started save
#  drops the Surpass objects). Files that already have a "Masked ..." channel, whose output exists, or
#  without a surface object named SURFACE_NAME, are skipped.
#
#  Progress: a log file in LOG_DIR (default: the first folder in FOLDERS), a message box at the end,
#  and the console window stays open until Enter is pressed.
#  (Written without f-strings so it also runs on older Python versions.)
#
#    <CustomTools>
#      <Menu>
#       <Item name="Mask GSC surfaces (folder)" icon="Python3" tooltip="Saves a copy of every .ims in the folders set in the script with a 'Masked GFP' channel from the GSC surfaces (masked subfolder).">
#         <Command>Python3XT::XTMaskSurfacesFolder(%i)</Command>
#       </Item>
#      </Menu>
#    </CustomTools>

import glob
import os
import sys
import time
import traceback

# ------------------------------------------------------------------ settings
FOLDERS = [
    r"C:\path\to\the\folder\with\the\ims\files",     # edit this before running
]
# The masked image is saved as a NEW file, <folder>\<OUT_SUBFOLDER>\<name><OUT_SUFFIX>.ims; the original
# is not changed. (A save started from a script drops the Surpass objects - surfaces, cells - from the
# file, so overwriting the original would lose its surfaces.) Files whose output exists are skipped.
OUT_SUBFOLDER = "masked"
OUT_SUFFIX = "_masked"
SURFACE_NAME = "GSC"          # surface object to mask with (exact name in the Surpass tree)
CHANNEL_MATCH = "488_GFP"     # channel to mask: first channel whose name contains this text
TEST_ONE = False              # True: stop after the first file that was masked
CURRENT_IMAGE_ONLY = False    # True: only mask the image that is open in Imaris (and save it);
                              #   FOLDERS is then ignored
LOG_DIR = None                # folder for XTMaskSurfacesFolder.log; None = the first folder in FOLDERS
# ---------------------------------------------------------------------------

_LOG_LINES = []


def _log_path():
    d = LOG_DIR or (FOLDERS[0] if FOLDERS else os.path.expanduser("~"))
    return os.path.join(d, "XTMaskSurfacesFolder.log")


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    _LOG_LINES.append(line)
    print(line)
    sys.stdout.flush()
    for path in (_log_path(), os.path.join(os.path.expanduser("~"), "XTMaskSurfacesFolder.log")):
        try:                                   # never let logging stop the run
            with open(path, "a") as fh:
                fh.write(line + "\n")
            break
        except Exception:
            continue


def show(title, text):
    """Message box (falls back to print when tkinter is not available)."""
    try:
        from tkinter import Tk, messagebox
        root = Tk()
        root.withdraw()
        messagebox.showinfo(title, text)
        root.destroy()
    except Exception:
        print(title)
        print(text)


def pause():
    """Keep the console window open so the output can be read."""
    try:
        input("\nPress Enter to close this window ...")
    except Exception:
        time.sleep(60)


def find_surfaces(vImaris, name):
    """Surfaces object called `name` anywhere in the Surpass tree (None if absent), and the
    names of all surface objects found (for the log)."""
    factory = vImaris.GetFactory()
    found, hit, seen = [], None, []
    want = name.strip().lower()
    root = vImaris.GetSurpassScene()
    if root is None:                 # objects only exist while the 3D (Surpass) view is active
        try:
            import Imaris
            vImaris.SetViewer(Imaris.tViewer.eViewerSurpass)
            log("    no Surpass scene: switched Imaris to the 3D (Surpass) view")
        except Exception as e:
            log("    no Surpass scene, and switching to the 3D view failed (%s)" % e)
        root = vImaris.GetSurpassScene()
        if root is None:
            log("    Imaris still reports NO Surpass scene (3D view not active / objects not built)")
            return None, []
    todo = [(root, 0)]
    while todo:
        node, depth = todo.pop()
        if node is None:
            continue
        try:
            nm = node.GetName()
        except Exception:
            nm = "?"
        kind = "?"
        for k in ("Surfaces", "Cells", "Spots", "Volume", "DataContainer", "Frame", "LightSource", "Filaments"):
            try:
                if getattr(factory, "Is" + k)(node):
                    kind = k
                    break
            except Exception:
                pass
        seen.append("%s%s [%s]" % ("  " * depth, nm, kind))
        if kind == "Surfaces":
            found.append(nm)
            if hit is None and nm.strip().lower() == want:
                hit = factory.ToSurfaces(node)
        try:                                   # look inside anything that has children
            grp = factory.ToDataContainer(node)
            n = grp.GetNumberOfChildren() if grp is not None else 0
        except Exception:
            n = 0
        for i in range(n):
            todo.append((grp.GetChild(i), depth + 1))
    if hit is None:
        log("    Surpass scene as Imaris reports it:\n      " + "\n      ".join(seen or ["(empty)"]))
    return hit, found


def out_path(path):
    d, f = os.path.split(path)
    stem, ext = os.path.splitext(f)
    return os.path.join(d, OUT_SUBFOLDER, stem + OUT_SUFFIX + ext)


def same_file(a, b):
    try:
        return os.path.normcase(os.path.abspath(a or "")) == os.path.normcase(os.path.abspath(b))
    except Exception:
        return False


def ask(question):
    try:
        return input(question).strip().lower()
    except Exception:
        return "s"


def mask_file(vImaris, path, open_it=True):
    target = out_path(path)
    if os.path.exists(target):
        return "skipped: output exists (%s)" % target
    if open_it or not same_file(vImaris.GetCurrentFileName(), path):
        vImaris.FileOpen(path, "")
    ds = vImaris.GetDataSet()
    if ds is None:
        return "could not open"
    names = [ds.GetChannelName(c) for c in range(ds.GetSizeC())]
    if any(n.startswith("Masked") for n in names):
        return "skipped: already has a Masked channel"
    src = None
    for c, n in enumerate(names):
        if CHANNEL_MATCH in n:
            src = c
            break
    if src is None:
        return "skipped: no channel containing %r (channels: %s)" % (CHANNEL_MATCH, names)
    surf, all_surf = find_surfaces(vImaris, SURFACE_NAME)
    if surf is None:
        return "skipped: no surface object named %r (surface objects: %s)" % (SURFACE_NAME, all_surf)
    nx, ny, nz, nc = ds.GetSizeX(), ds.GetSizeY(), ds.GetSizeZ(), ds.GetSizeC()
    t0 = time.time()
    log("  %s: masking channel %d (%s) with %r, %d x %d x %d voxels ..."
        % (os.path.basename(path), src + 1, names[src], SURFACE_NAME, nx, ny, nz))
    mask = surf.GetMask(ds.GetExtendMinX(), ds.GetExtendMinY(), ds.GetExtendMinZ(),
                        ds.GetExtendMaxX(), ds.GetExtendMaxY(), ds.GetExtendMaxZ(),
                        nx, ny, nz, 0)
    ds = ds.Clone()                                       # the open image cannot get a new channel
    ds.SetSizeC(nc + 1)                                   #   directly: edit a copy, then SetDataSet
    if ds.GetSizeC() != nc + 1:
        return "ERROR: could not add a channel (size stays %d)" % ds.GetSizeC()
    inside = 0
    for z in range(nz):                                   # one plane at a time
        m = mask.GetDataSubVolumeAs1DArrayFloats(0, 0, z, 0, 0, nx, ny, 1)
        g = ds.GetDataSubVolumeAs1DArrayFloats(0, 0, z, src, 0, nx, ny, 1)
        out = [gv if mv > 0 else 0.0 for gv, mv in zip(g, m)]
        inside += sum(1 for mv in m if mv > 0)
        ds.SetDataSubVolumeAs1DArrayFloats(out, 0, 0, z, nc, 0, nx, ny, 1)
        if z % 10 == 0:
            log("    plane %d / %d" % (z + 1, nz))
    if inside == 0:
        return "skipped: the GSC mask is empty (not saved)"
    ds.SetChannelName(nc, "Masked " + names[src])
    ds.SetChannelColorRGBA(nc, ds.GetChannelColorRGBA(src))
    ds.SetChannelRange(nc, ds.GetChannelRangeMin(src), ds.GetChannelRangeMax(src))
    vImaris.SetDataSet(ds)
    check = vImaris.GetDataSet()
    if check.GetSizeC() != nc + 1:
        return "ERROR: Imaris did not take the new channel (not saved)"
    if find_surfaces(vImaris, SURFACE_NAME)[0] is None:
        return "ERROR: the %r surfaces are gone after adding the channel (not saved)" % SURFACE_NAME
    if not os.path.isdir(os.path.dirname(target)):
        os.makedirs(os.path.dirname(target))
    log("    saving to %s ..." % target)
    vImaris.FileSave(target, 'writer="Imaris5"')
    if not os.path.exists(target):
        return "ERROR: Imaris reported no error, but %s was not written" % target
    return "masked (%d voxels inside %s), saved as %s in %.0f s" % (
        inside, SURFACE_NAME, os.path.basename(target), time.time() - t0)


def XTMaskSurfacesFolder(aImarisId):
    done, skipped, failed = 0, 0, 0
    try:
        log("start; Python %s; Imaris id %s; folders: %s; TEST_ONE=%s"
            % (sys.version.split()[0], aImarisId, FOLDERS, TEST_ONE))
        import ImarisLib
        vImaris = ImarisLib.ImarisLib().GetApplication(aImarisId)
        if vImaris is None:
            log("could not connect to Imaris")
            show("Mask GSC surfaces", "Could not connect to Imaris.")
            pause()
            return
        if CURRENT_IMAGE_ONLY:
            files = [vImaris.GetCurrentFileName()]
            log("current image only: %s" % files[0])
        else:
            missing = [f for f in FOLDERS if not os.path.isdir(f)]
            if missing:
                log("folder(s) not found: %s" % missing)
            files = []
            for f in FOLDERS:
                files += sorted(glob.glob(os.path.join(f, "*.ims")))
            log("%d .ims file(s) found" % len(files))
        for path in files:
            attempt = 0
            while True:
                try:     # first attempt opens the file; retries keep it if it is still the open one
                    res = mask_file(vImaris, path, open_it=(attempt == 0 and not CURRENT_IMAGE_ONLY))
                except Exception:
                    res = "ERROR\n" + traceback.format_exc()
                if "workflow setup" not in res:
                    break
                # Imaris is in a creation wizard (some files reopen in one, e.g. saved mid-wizard):
                # XT is blocked until the wizard is finished or cancelled by hand.
                log("%s: Imaris is in a creation wizard (workflow setup); XT is blocked."
                    % os.path.basename(path))
                print("\n>>> In Imaris, finish or cancel the open creation wizard (surfaces/cells), so that")
                print(">>> the image is shown normally. Do NOT save. Then come back here.")
                a = ask(">>> Press Enter to retry this file, or type s + Enter to skip it: ")
                if a.startswith("s"):
                    res = "skipped by user (creation wizard open in Imaris)"
                    break
                attempt += 1
            log("%s: %s" % (os.path.basename(path), res))
            if res.startswith("masked"):
                done += 1
                if TEST_ONE:
                    log("TEST_ONE: stopped after one file.")
                    break
            elif res.startswith("ERROR"):
                failed += 1
            else:
                skipped += 1
    except Exception:
        log("ERROR\n" + traceback.format_exc())
        failed += 1
    log("finished: %d masked, %d skipped, %d error(s)" % (done, skipped, failed))
    show("Mask GSC surfaces",
         "%d masked, %d skipped, %d error(s).\n\nLog: %s\n\n" % (done, skipped, failed, _log_path())
         + "\n".join(_LOG_LINES[-8:]))
    pause()


if __name__ == "__main__":       # run from a command prompt while Imaris is open
    # ImarisLib of the NEWEST installed Imaris (10.2 and 11.0.1 are both installed; 10.2's does not load)
    def _ver(p):
        v = os.path.basename(os.path.dirname(os.path.dirname(p))).replace("Imaris", "").strip()
        try:
            return tuple(int(x) for x in v.split("."))
        except ValueError:
            return (0,)
    xt = sorted(glob.glob(r"C:\Program Files\Bitplane\Imaris*\XT\python3"), key=_ver)
    if xt:
        print("using ImarisLib from %s" % xt[-1])
        for d in (os.path.join(xt[-1], "private"), xt[-1]):
            sys.path.insert(0, d)
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(d)
    if len(sys.argv) > 1:
        XTMaskSurfacesFolder(int(sys.argv[1]))
    else:                        # find the running Imaris instance(s)
        import ImarisLib
        ids = []
        try:
            server = ImarisLib.ImarisLib().GetServer()
            ids = [server.GetObjectID(i) for i in range(server.GetNumberOfObjects())]
        except Exception:
            traceback.print_exc()
        print("Imaris instances found: %s" % ids)
        if not ids:
            print("No running Imaris found. Start Imaris, open an image, and run this again.")
            pause()
        else:
            XTMaskSurfacesFolder(ids[0])
