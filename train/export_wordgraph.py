"""WordGraph checkpoint -> ONNX.  Inputs feats [1, N, F], ids [1, N], nb [1, N, K], nbm [1, N, K],
ef [1, N, K, E], mask [1, N]; outputs cls [1, N, C], tab [1, N, 4], edge [1, N, K, 4].
    python -m train.export_wordgraph CKPT.pt OUT.onnx   (checks ONNX against torch on random inputs)"""
import argparse


def main():
    ap = argparse.ArgumentParser(description="WordGraph checkpoint -> ONNX (checked against torch on random inputs)")
    ap.add_argument("ckpt"); ap.add_argument("out", help="output .onnx")
    a = ap.parse_args()
    import numpy as np
    import onnxruntime as ort
    import torch

    from myna_ocr import wordgraph as WG
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    m = WG.build(ck["d"], ck["layers"]).eval()
    m.load_state_dict(ck["model"])
    N, K = 50, WG.K
    g = torch.Generator().manual_seed(0)
    args = (torch.randn(1, N, WG.N_FEAT, generator=g), torch.randint(0, WG.SHAPE_BUCKETS, (1, N), generator=g),
            torch.randint(0, N, (1, N, K), generator=g), torch.rand(1, N, K, generator=g) > 0.2,
            torch.randn(1, N, K, WG.N_EDGE, generator=g), torch.ones(1, N, dtype=torch.bool))
    torch.onnx.export(m, args, a.out, input_names=["feats", "ids", "nb", "nbm", "ef", "mask"], output_names=["cls", "tab", "edge"],
                      dynamic_axes={"feats": {1: "N"}, "ids": {1: "N"}, "nb": {1: "N"}, "nbm": {1: "N"}, "ef": {1: "N"}, "mask": {1: "N"},
                                    "cls": {1: "N"}, "tab": {1: "N"}, "edge": {1: "N"}}, opset_version=17, dynamo=False)
    s = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"])
    for n in (37, 300):
        x_in = (torch.randn(1, n, WG.N_FEAT), torch.randint(0, WG.SHAPE_BUCKETS, (1, n)), torch.randint(0, n, (1, n, K)),
                torch.rand(1, n, K) > 0.2, torch.randn(1, n, K, WG.N_EDGE), torch.ones(1, n, dtype=torch.bool))
        with torch.no_grad():
            ref = [x.numpy() for x in m(*x_in)]
        out = s.run(None, dict(zip(["feats", "ids", "nb", "nbm", "ef", "mask"], [x.numpy() for x in x_in])))
        print(f"N={n} max abs diff onnx vs torch:", [float(np.abs(r - o).max()) for r, o in zip(ref, out)])
    print(sum(p.numel() for p in m.parameters()), "params, step", ck["step"], "->", a.out)


if __name__ == "__main__":
    main()
