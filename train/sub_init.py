"""Start a script-group recognizer from a full-vocabulary one: same trunk, the head cut to the group's
classes (free prototypes and biases of the kept classes; script / family / member tables cut to the
group's code ranges).  The cut model scores the kept classes exactly as the full one did.
    python -m train.sub_init FULL_REC.pt VOCAB_V1.json VOCAB_G.json CODES_G.npy OUT.pt"""
import argparse, json
import numpy as np
import torch
from myna_ocr.recmodel import Recognizer
from train.train_rec import KW


def main():
    ap = argparse.ArgumentParser(description="Cut a full-vocabulary recognizer down to a script group's classes")
    ap.add_argument("full", help="FULL_REC.pt"); ap.add_argument("vocab_v1", help="VOCAB_V1.json")
    ap.add_argument("vocab_g", help="VOCAB_G.json"); ap.add_argument("codes_g", help="CODES_G.npy"); ap.add_argument("out", help="OUT.pt")
    a = ap.parse_args()
    full, v1, vg, cg, out = a.full, a.vocab_v1, a.vocab_g, a.codes_g, a.out
    sd = torch.load(full, map_location="cpu"); sd = dict(sd.get("net", sd))
    c1 = json.load(open(v1))["classes"]; G = json.load(open(vg)); cls = G["classes"]
    pos = {c["char"]: i for i, c in enumerate(c1)}
    keep = torch.tensor([pos[c["char"]] for c in cls])
    nf = int(G["free"]); codes = torch.tensor(np.load(cg))
    assert (keep[:nf] < sd["head.free"].shape[0]).all()
    assert torch.equal(sd["head.codes"][keep], codes)
    net = Recognizer(vocab=len(cls), act="relu", head="composed", up=2, mask_pad="1d", zero2d=True, codes=codes, n_free=nf, **KW)
    sd["head.free"] = sd["head.free"][keep[:nf]]
    sd["head.bias"] = sd["head.bias"][keep]
    sd["head.codes"] = codes
    for k in ("S", "A", "Bm"):
        sd[f"head.{k}"] = sd[f"head.{k}"][: getattr(net.head, k).shape[0]]
    net.load_state_dict(sd)          # strict: every tensor accounted for
    torch.save(net.state_dict(), out)
    print(f"{out}: {len(cls)} classes, {nf} free, {sum(p.numel() for p in net.parameters()):,} params")


if __name__ == "__main__":
    main()
