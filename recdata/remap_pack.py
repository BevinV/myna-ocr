"""A pack (pack.py: PREFIX.bin + PREFIX.npz) re-indexed for a script group: lines whose label has a class
outside the group are dropped, labels renumbered (map_<G>.npy).  The crops are not copied: OUT.npz points
into the same .bin, and OUT.bin is a symlink to it.
    python -m recdata.remap_pack MAP.npy PREFIX OUT_PREFIX"""
import argparse, os
import numpy as np


def main():
    ap = argparse.ArgumentParser(description="Re-index a pack for a script group (drops lines with classes outside it)")
    ap.add_argument("map", help="MAP.npy (recdata.subvocab)"); ap.add_argument("src", help="source pack PREFIX")
    ap.add_argument("dst", help="output pack OUT_PREFIX")
    a = ap.parse_args()
    mp, src, dst = a.map, a.src, a.dst
    m = np.load(mp)
    z = np.load(src + ".npz")
    lab, lo = z["lab"], z["lab_off"]
    new = m[lab]
    bad = np.zeros(len(z["w"]), bool)
    zero = np.flatnonzero(new == 0)
    if len(zero):
        bad[np.searchsorted(lo, zero, side="right") - 1] = True
    keep = np.flatnonzero(~bad)
    lens = (lo[1:] - lo[:-1])[keep]
    nlo = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    nlab = np.concatenate([new[lo[i]:lo[i + 1]] for i in keep]) if len(keep) else np.zeros(0, np.int64)
    assert len(nlab) == nlo[-1] and (nlab > 0).all()
    np.savez(dst + ".npz", off=z["off"][keep], nbytes=z["nbytes"][keep], w=z["w"][keep], lab_off=nlo, lab=nlab.astype(np.int32))
    if os.path.lexists(dst + ".bin"):
        os.remove(dst + ".bin")
    os.symlink(os.path.relpath(os.path.realpath(src + ".bin"), os.path.dirname(os.path.abspath(dst))), dst + ".bin")
    print(f"{os.path.basename(dst)}: {len(keep)} of {len(z['w'])} lines kept")


if __name__ == "__main__":
    main()
