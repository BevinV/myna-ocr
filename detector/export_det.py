"""LineNet2 checkpoint -> ONNX (input x [1, 1, H, W] ink map, output out [1, 3, H/2, W/2]).
    python -m detector.export_det CKPT.pt OUT.onnx"""
import argparse


def main():
    ap = argparse.ArgumentParser(description="LineNet2 checkpoint -> ONNX")
    ap.add_argument("ckpt", help="train_det checkpoint (.pt)"); ap.add_argument("out", help="output .onnx")
    a = ap.parse_args()
    import torch

    from detector import det2
    ck = torch.load(a.ckpt, map_location="cpu")
    m = det2.build(ck["width"], ck.get("fast", False))
    m.load_state_dict(ck["model"])
    m.eval()
    x = torch.zeros(1, 1, 1024, 768)
    torch.onnx.export(m, x, a.out, input_names=["x"], output_names=["out"],
                      dynamic_axes={"x": {2: "H", 3: "W"}, "out": {2: "h", 3: "w"}}, opset_version=17, do_constant_folding=True)
    print(f"{sum(p.numel() for p in m.parameters())} params, step {ck.get('step')} -> {a.out}")


if __name__ == "__main__":
    main()
