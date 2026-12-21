"""Rewrite a converted model's decode.onnx to use MaeSparseUp21Alpha and build decode.engine.

Usage:
    python -m tools.build_sparse_decode --model work/1920x1080 --halo 2 --workspace-gb 3
    python -m tools.build_sparse_decode --model work/3840x2160 --halo 2 --workspace-gb 12 --activate
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

from matanyone_e_trt.build import build_engine, timing_cache_path
from matanyone_e_trt.project import load_geometry
from matanyone_e_trt.specs import network_precision


def _get_attr(node, name: str):
    for a in node.attribute:
        if a.name == name:
            return onnx.helper.get_attribute_value(a)
    raise KeyError(f"Attribute '{name}' not found on {node.name}")


def rewrite_decode_onnx(model_dir: Path, halo: int = 2) -> Path:
    geo = load_geometry(model_dir)
    src = model_dir / "onnx/decode.onnx"
    dst = model_dir / "onnx/decode_sparse_up21.onnx"
    m = onnx.load(str(src))
    inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    nodes = {n.name: n for n in m.graph.node}

    su = nodes["/skip_up/MaeSkipUp"]
    ah = nodes["/alpha_op/MaeAlphaHead"]

    packed = np.concatenate([
        np.asarray(_get_attr(su, "weight"), dtype=np.float32).reshape(32 * 3),
        np.asarray(_get_attr(su, "bias"), dtype=np.float32).reshape(32),
        inits["up_2_1.conv1.weight"].astype(np.float32).reshape(16 * 32 * 9),
        inits["up_2_1.conv1.bias"].astype(np.float32).reshape(16),
        inits["up_2_1.conv2.weight"].astype(np.float32).reshape(16 * 16 * 9),
        inits["up_2_1.conv2.bias"].astype(np.float32).reshape(16),
        np.asarray(_get_attr(ah, "short_weight"), dtype=np.float32).reshape(16 * 3),
        np.asarray(_get_attr(ah, "short_bias"), dtype=np.float32).reshape(16),
        np.asarray(_get_attr(ah, "weight"), dtype=np.float32).reshape(16 * 9),
        np.asarray([_get_attr(ah, "bias")], dtype=np.float32).reshape(1),
    ]).astype(np.float16)
    assert packed.size == 7281, f"Unexpected packed weight size: {packed.size}"
    m.graph.initializer.append(numpy_helper.from_array(packed, name="up_2_1.sparse_weights_fp16"))

    sparse_node = helper.make_node(
        "MaeSparseUp21Alpha",
        inputs=["image", "/skip_up/Cast_2_output_0", "/short_g/Conv_output_0", "last_mask16", "up_2_1.sparse_weights_fp16"],
        outputs=["mask", "g1", "frame_alpha", "mask16", "g2"],
        name="/up_2_1/MaeSparseUp21Alpha",
        domain="mae",
        h=geo.H,
        w=geo.W,
        halo=halo,
        image_h=geo.height,
        image_w=geo.width,
        top=geo.pad[2],
        left=geo.pad[0],
        image_scale=list(_get_attr(ah, "image_scale")),
        image_bias=list(_get_attr(ah, "image_bias")),
        plugin_version="1",
        plugin_namespace="",
    )

    drop = {"/skip_up/MaeSkipUp", "/Conv", "/Relu", "/Conv_1", "/alpha_op/MaeAlphaHead"}
    new_nodes = [n for n in m.graph.node if n.name not in drop]
    new_nodes.append(sparse_node)
    del m.graph.node[:]
    m.graph.node.extend(new_nodes)
    onnx.save(m, str(dst))
    return dst


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="Converted model directory, e.g. work/1920x1080 or work/3840x2160")
    p.add_argument("--halo", type=int, default=2, help="16px-tile safety halo radius (2 = 5x5 = 80x80 px hair-safe)")
    p.add_argument("--opt-level", type=int, default=3)
    p.add_argument("--tiling", type=int, default=None, choices=[0, 1, 2, 3],
                   help="tiling level (default: auto = 0 for >1080p, 3 otherwise)")
    p.add_argument("--workspace-gb", type=float, default=4.0)
    p.add_argument("--activate", action="store_true", help="Backup stock decode.engine and replace with sparse engine")
    args = p.parse_args()

    mdir = Path(args.model)
    geo = load_geometry(mdir)
    onnx_path = rewrite_decode_onnx(mdir, halo=args.halo)
    out_eng = mdir / "engines/decode_sparse_up21.engine"
    net_tiling = (0 if geo.H * geo.W > 1920 * 1088 else 3) if args.tiling is None else args.tiling
    info = build_engine(
        onnx_path, out_eng, geo,
        precision=network_precision("decode", geo),
        opt_level=args.opt_level, workspace_gb=args.workspace_gb,
        tiling=net_tiling,
        timing_cache=timing_cache_path(),
    )
    print(f"Built {out_eng}: {info}")
    if args.activate:
        stock_bak = mdir / "engines/decode_fp16_stock.engine"
        active_eng = mdir / "engines/decode.engine"
        if not stock_bak.is_file() and active_eng.is_file():
            shutil.copy2(active_eng, stock_bak)
        shutil.copy2(out_eng, active_eng)
        print(f"Activated {out_eng} -> {active_eng} (stock backup at {stock_bak})")


if __name__ == "__main__":
    main()
