"""GlyphTree checkpoint -> ONNX + meta (vocabulary).  Inputs feats [1, N, F], ids [1, N], fonts [1, N],
nb [1, N, K], nbm [1, N, K], ef [1, N, K, E], mask [1, N]; outputs rel [1, N, 11], parent [1, N, K + 1],
var [1, N, 4], sym [1, N, V].
    python -m train.export_glyphtree CKPT.pt OUT_DIR [FONT_FAMILIES.json]   -> OUT_DIR/glyphtree.onnx, glyphtree.json, math_cmds.json
(FONT_FAMILIES.json from font_families.py: fonts outside it are read as unknown at inference)
(checks ONNX against torch on random inputs)"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from myna_ocr import glyphtree as G


def inputs(V, n, g=None):
    K = G.K
    return (torch.randn(1, n, G.N_FEAT, generator=g), torch.randint(0, V, (1, n), generator=g),
            torch.randint(0, G.FONT_BUCKETS, (1, n), generator=g), torch.randint(0, n, (1, n, K), generator=g),
            torch.rand(1, n, K, generator=g) > 0.2, torch.randn(1, n, K, G.N_EDGE, generator=g),
            torch.ones(1, n, dtype=torch.bool))


def main():
    ap = argparse.ArgumentParser(description="GlyphTree checkpoint -> ONNX + meta")
    ap.add_argument("ckpt"); ap.add_argument("out_dir")
    ap.add_argument("font_families", nargs="?", help="FONT_FAMILIES.json from train.font_families")
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    V = len(ck["vocab"])
    m = G.build(V, ck["d"], ck["layers"]).eval()
    m.load_state_dict(ck["model"])
    names = ["feats", "ids", "fonts", "nb", "nbm", "ef", "mask"]
    onnx_path = str(out / "glyphtree.onnx")
    torch.onnx.export(m, inputs(V, 50, torch.Generator().manual_seed(0)), onnx_path, input_names=names,
                      output_names=["rel", "parent", "var", "sym"],
                      dynamic_axes={**{k: {1: "N"} for k in names}, **{k: {1: "N"} for k in ("rel", "parent", "var", "sym")}},
                      opset_version=17, dynamo=False)
    import onnxruntime as ort
    s = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    for n in (9, 37, 400):
        x_in = inputs(V, n)
        with torch.no_grad():
            ref = [x.numpy() for x in m(*x_in)]
        got = s.run(None, dict(zip(names, [x.numpy() for x in x_in])))
        print(f"N={n} max abs diff onnx vs torch:", [float(np.abs(r - o).max()) for r, o in zip(ref, got)])
    meta = {"vocab": ck["vocab"], "d": ck["d"], "layers": ck["layers"], "step": ck["step"]}
    if a.font_families:
        meta["font_families"] = sorted(json.loads(Path(a.font_families).read_text(encoding="utf-8")))
    (out / "glyphtree.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    shutil.copy(Path(__file__).resolve().parents[1] / "myna_ocr" / "math_cmds.json", out / "math_cmds.json")
    print(sum(p.numel() for p in m.parameters()), "params, step", ck["step"], "->", onnx_path)


if __name__ == "__main__":
    main()
