"""Recognizer checkpoint (train_rec.py) -> ONNX + meta.json for myna_ocr.recognize.

    python -m train.export_rec REC.pt VOCAB.json CODES.npy OUT_DIR [--n_free N] [--order logical|visual]
        [--h_scale 1.18] [--dy -0.033]

--n_free defaults to the vocab's "free" count (vocab_L 701, vocab_C 654, vocab_W 785), as in train_rec.
--order goes into meta.json: the world-script (W) recognizer is trained on visual-order packs
(recdata/visual_pack.py) and MUST be exported with `--order visual`, which makes the runtime
(myna_ocr.recognize) map its output back to logical order.  Default: the vocab's "order" field if it
has one, else logical (L and C models).

The composed prototypes are folded into one table; the exported head is the greedy one (class
scores only on frames where blank can lose), outputs ids, conf, lengths.  Parity: ONNX ids against
torch's full argmax on random and real-looking inputs.  meta.json: the class characters, the label
convention ("classes-v1": Hangul as jamo, RTL in visual order -> myna_ocr.labels.from_classes) and
the line geometry the model was trained on ("fontbox"): a detector line's H is scaled by h_scale and
its centre moved by dy x the scaled H (measured: font box = 1.18 x detector H, centre 0.033 H higher).
"""
import argparse
import json
import os

import numpy as np
import torch

from myna_ocr.recmodel import Recognizer, accent_codes
from train.train_rec import KW


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"); ap.add_argument("vocab"); ap.add_argument("codes"); ap.add_argument("out")
    ap.add_argument("--n_free", type=int, default=None, help="free prototypes (default: the vocab's \"free\" count)")
    ap.add_argument("--order", choices=("logical", "visual"), default=None,
                    help="label order written to meta.json; W models: visual (default: the vocab's \"order\", else logical)")
    ap.add_argument("--stem_v", type=int, default=2)
    ap.add_argument("--height", type=int, default=32); ap.add_argument("--up", type=int, default=2)
    ap.add_argument("--topk", type=int, default=0, help="also rec_topk.onnx: blank + the K best classes per frame (lexicon rescoring)")
    ap.add_argument("--sparse", action="store_true", help="rec_topk.onnx scores classes only where P(blank) < 0.9 (faster)")
    ap.add_argument("--h_scale", type=float, default=1.18); ap.add_argument("--dy", type=float, default=-0.033)
    ap.add_argument("--n_global", type=int, default=2); ap.add_argument("--window", type=int, default=128)
    ap.add_argument("--n_local", type=int, default=0)
    a = ap.parse_args()
    vj = json.load(open(a.vocab))
    cls = vj["classes"]
    V = len(cls)
    if a.n_free is None:
        a.n_free = int(vj.get("free", 1000))
        print(f"n_free {a.n_free} (from the vocab)")
    else:
        print(f"n_free {a.n_free} (--n_free)")
    if a.order is None:
        a.order = vj.get("order", "logical")
    print(f"label order: {a.order}")
    kw = dict(KW)
    if a.n_local:
        kw["n_local"] = a.n_local
    net = Recognizer(vocab=V, act="relu", head="composed", up=a.up, mask_pad="1d", zero2d=True,
                     codes=torch.tensor(np.load(a.codes)), n_free=a.n_free, stem_v=a.stem_v, height=a.height,
                     n_global=a.n_global, window=a.window, **kw)
    sd = torch.load(a.ckpt, map_location="cpu")
    sd = sd.get("net", sd)
    if "zone.weight" in sd:
        net.set_zone()
    if "head.Gb" in sd:     # trained with accent composition (train_rec --accents): folded away below
        net.head.set_accents(*accent_codes([c["char"] for c in cls]))
    net.load_state_dict(sd)
    net.eval()
    net.head.fold()
    with torch.no_grad():   # reference: full scores
        g = torch.Generator().manual_seed(0)
        xs = [(torch.rand(3, 1, a.height, W, generator=g) > 0.8).float() for W in (96, 300, 777)]
        ws = [torch.tensor([x.shape[-1], x.shape[-1] // 2, x.shape[-1] // 3]) for x in xs]
        refs = [net(x, w)[0].argmax(-1) for x, w in zip(xs, ws)]
    net.head.infer = True
    net.head.k = 0
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "rec.onnx")
    x = torch.rand(2, 1, a.height, 512)
    w = torch.tensor([512, 300])
    torch.onnx.export(net, (x, w), path, input_names=["x", "widths"], output_names=["ids", "conf", "lengths", "script", "pooled"],
                      dynamic_axes={"x": {0: "B", 3: "W"}, "widths": {0: "B"}}, opset_version=17, dynamo=False)
    if a.topk:   # rescoring model: same net, top-k class log-probs per frame
        net.head.k = a.topk
        net.head.sparse = a.sparse
        torch.onnx.export(net, (x, w), os.path.join(a.out, "rec_topk.onnx"), input_names=["x", "widths"],
                          output_names=["ids", "conf", "lengths", "blank", "topv", "topi", "script", "pooled"],
                          dynamic_axes={"x": {0: "B", 3: "W"}, "widths": {0: "B"}}, opset_version=17, dynamo=False)
        net.head.k = 0
        net.head.sparse = False
    import onnxruntime as ort
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    agree = []
    for x, w, ref in zip(xs, ws, refs):
        ids, _, lengths = s.run(["ids", "conf", "lengths"], {"x": x.numpy(), "widths": w.numpy()})
        for k in range(len(w)):
            n = int(lengths[k])
            agree.append(float((ids[k, :n] == ref[k, :n].numpy()).mean()))
    print(f"ONNX greedy ids == torch argmax on {100 * float(np.mean(agree)):.2f}% of valid frames")
    if a.topk:
        s2 = ort.InferenceSession(os.path.join(a.out, "rec_topk.onnx"), providers=["CPUExecutionProvider"])
        ag = []
        for x, w, ref in zip(xs, ws, refs):
            ids, lengths, topi = s2.run(["ids", "lengths", "topi"], {"x": x.numpy(), "widths": w.numpy()})
            for k in range(len(w)):
                n = int(lengths[k]); ag.append(float((topi[k, :n, 0] == ref[k, :n].numpy()).mean()))
        print(f"top-{a.topk} model: best class == torch argmax on {100 * float(np.mean(ag)):.2f}% of valid frames")
    meta = {"vocab": {"chars": [c["char"] for c in cls], "blank": 0}, "rec_height": a.height, "labels": "classes-v1",
            "geometry": "fontbox", "h_scale": a.h_scale, "dy": a.dy,
            **({"order": "visual"} if a.order == "visual" else {}),
            "note": f"rec.onnx = myna_ocr.recmodel composed head, {sum(p.numel() for p in net.parameters())} params, own data only"}
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), ensure_ascii=False)
    print(sum(p.numel() for p in net.parameters()), "params ->", a.out)


if __name__ == "__main__":
    main()
