"""Check the plugins against their PyTorch references, and time them.

Builds small TensorRT engines around a single plugin node - for several sizes and storage
precisions, and for the sparse matching several memory fill levels - and compares their output
with the references in `plugin.py`.

    python -m matanyone_e_trt.plugin_test
"""
import argparse
import ctypes
import math
import tempfile
import time
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from matanyone_e_trt import ops, plugin
from matanyone_e_trt.geometry import ceil_div
from matanyone_e_trt.plugin import (AlphaHead, Blend, ChannelGate, CoarseAffinity, FrameEntry, Gates, Placement,
                                    RefineParams, SkipUp, SparseRefine, TokenLogits, TokenMap, map_of, tokens_of,
                                    as_words, padded_frame, reference, upsample2)
from matanyone_e_trt.trt_runtime import Engine
from matanyone_e_trt.trt_utils import get_logger, import_tensorrt

INPUTS = ["uncert", "coarse", "q_key", "q_sel", "affinity0", "factors0", "mem_feat0", "mem_key", "mem_value", "mem_keep"]
FEAT0 = 130
TIE_GAP = 3e-5  # similarities closer than this count as tied (FP32 rounding of values around 10)


def step_params(height: int, width: int, s0: int, s_prev: int, s: int, **kw) -> RefineParams:
    """Parameters of the step s_prev -> s for a 1/16 grid of height x width whose coarsest level is s0."""
    (hp, wp), (hs, ws), (h0, w0) = [(ceil_div(height, x), ceil_div(width, x)) for x in (s_prev, s, s0)]
    values = dict(hp=hp, wp=wp, hs=hs, ws=ws, h0=h0, w0=w0, r=s_prev // s, rq=s0 // s_prev, frames=5, ck=64, cv=256,
                  top_k=30, max_keep=h0 * w0, tau=0.15)
    values.update(kw)
    return RefineParams(**values)


def input_names(p: RefineParams) -> List[str]:
    return INPUTS + (["last"] if p.subtract else [])


def input_dtypes(p: RefineParams) -> Dict[str, torch.dtype]:
    f = lambda half: torch.float16 if half else torch.float32
    return {"uncert": f(p.uncert_half), "coarse": f(p.coarse_half), "q_key": f(p.q_half), "q_sel": f(p.q_half),
            "affinity0": f(p.affinity_half), "factors0": torch.float32, "mem_feat0": f(p.feat0_half),
            "mem_key": f(p.mem_half),
            "mem_value": f(p.value_half), "mem_keep": torch.int32, "last": f(p.last_half)}


def coarse_locations(p: RefineParams, null: int = None) -> int:
    """Memory locations of the coarsest tables: those of every frame, then `null` that never hold
    data (by default as many as the pipeline has: at least one, up to a multiple of 8)."""
    n = p.frames * p.h0 * p.w0
    return n + null if null is not None else ceil_div(n + 1, 8) * 8


def make_inputs(p: RefineParams, valid_frames: int, fraction: float, seed: int, device,
                null: int = None) -> Dict[str, torch.Tensor]:
    """Random inputs with `fraction` of the coarse cells above the threshold and `valid_frames` memory frames."""
    g = torch.Generator().manual_seed(seed)
    T, n0, ns = p.frames, p.h0 * p.w0, p.hs * p.ws
    u = torch.rand(1, 1, p.hp, p.wp, generator=g)
    pick = torch.rand(1, 1, p.hp, p.wp, generator=g) < fraction
    uncert = torch.where(pick, p.tau + (1 - p.tau) * u, p.tau * u)
    locations = coarse_locations(p, null)
    logits = 3 * torch.randn(n0, locations, generator=g)
    logits[:, valid_frames * n0:] = -1e4
    mem_feat0 = torch.randn(FEAT0, locations, generator=g)
    mem_feat0[-1] = 0.0
    mem_feat0[-1, valid_frames * n0:] = 1.0
    mem_key = torch.cat([torch.randn(T * ns + 1, p.ck, generator=g), 1 + torch.rand(T * ns + 1, 1, generator=g)], dim=1)
    mem_value = torch.randn(T * ns + 1, p.cv, generator=g)
    mem_key[valid_frames * ns:] = 0
    mem_value[valid_frames * ns:] = 0
    keep = n0 if valid_frames <= 1 else max(1, round(valid_frames * n0 * 0.15))
    # The affinity as `MaeCoarseAffinity` hands it over: rows at a scale of their own (the largest
    # weight of a row 1/16), with the factor that makes each sum to one.
    affinity = torch.softmax(logits, dim=1)
    factors = 16 * affinity.amax(dim=1)
    tensors = {"uncert": uncert, "coarse": torch.randn(1, p.cv, p.hp, p.wp, generator=g),
               "q_key": torch.randn(1, p.ck, p.hs, p.ws, generator=g), "q_sel": torch.rand(1, p.ck, p.hs, p.ws, generator=g),
               "affinity0": affinity / factors[:, None], "factors0": factors, "mem_feat0": mem_feat0, "mem_key": mem_key,
               "mem_value": mem_value, "mem_keep": torch.tensor([keep], dtype=torch.int32)}
    if p.coarse_scaled:  # the readout before the factors
        tensors["coarse"] = tensors["coarse"] / factors.reshape(1, 1, p.hp, p.wp)
    if p.subtract:
        tensors["last"] = torch.randn(1, p.cv, p.hs, p.ws, generator=g)
    dtypes = input_dtypes(p)
    return {k: v.to(device, dtypes[k]).contiguous() for k, v in tensors.items()}


def build_network(module: nn.Module, example: Dict[str, torch.Tensor], outputs: Dict[str, torch.dtype],
                  dtypes: Dict[str, torch.dtype], path: Path, packed=()) -> None:
    """ONNX graph of `module` (which contains a plugin node) -> TensorRT engine with the given tensor types.
    The engine takes or returns the tensors named in `packed` channels-last (TensorRT's HWC8),
    as the engines of a model exchange them (see `_channels_last`)."""
    trt = import_tensorrt()
    plugin.load(trt)
    onnx_path = path.with_suffix(".onnx")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(module, tuple(example.values()), str(onnx_path), input_names=list(example),
                          output_names=list(outputs), opset_version=20, dynamo=False,
                          custom_opsets={plugin.OP_DOMAIN: 1})
    logger = get_logger()
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.builder_optimization_level = 1
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.clear_flag(trt.BuilderFlag.TF32)  # on by default; it rounds FP32 convolutions' inputs to 10 bits
    if torch.float16 in list(dtypes.values()) + list(outputs.values()):
        config.set_flag(trt.BuilderFlag.FP16)
    to_trt = {torch.float16: trt.DataType.HALF, torch.float32: trt.DataType.FLOAT, torch.int32: trt.DataType.INT32}
    for i in range(network.num_inputs):
        network.get_input(i).dtype = to_trt[dtypes[network.get_input(i).name]]
    for i in range(network.num_outputs):
        network.get_output(i).dtype = to_trt[outputs[network.get_output(i).name]]
    for tensor in [network.get_input(i) for i in range(network.num_inputs)] + \
                  [network.get_output(i) for i in range(network.num_outputs)]:
        if tensor.name in packed:
            tensor.allowed_formats = 1 << int(trt.TensorFormat.HWC8)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT could not build the plugin test network")
    path.write_bytes(bytes(serialized))


def build_engine(p: RefineParams, path: Path, null: int = None) -> None:
    """Engine with a single `MaeSparseRefine` node."""
    example = make_inputs(replace(p, q_half=0, mem_half=0, value_half=0, coarse_half=0, fine_half=0, uncert_half=0,
                                  feat0_half=0, last_half=0, affinity_half=0), 5, 0.1, 0, "cpu", null=null)
    dtypes = input_dtypes(p)
    outputs = {"fine": torch.float16 if p.fine_half else torch.float32, "count": torch.float32}
    build_network(SparseRefine(p), {k: example[k] for k in input_names(p)}, outputs, dtypes, path,
                  packed=("last",) if p.last_packed else ())


def _identity_conv(c: int) -> nn.Conv2d:
    """A 1x1 convolution that changes nothing (exactly, in FP16 too). Next to a plugin it leaves
    TensorRT free to hand over channel-last tensors, as the decoder's convolutions do."""
    conv = nn.Conv2d(c, c, 1, bias=False)
    with torch.no_grad():
        conv.weight.copy_(torch.eye(c).view(c, c, 1, 1))
    return conv


def _image_conv(c: int) -> nn.Conv2d:
    """A 1x1 convolution of an image with values up to 255 to features of ordinary size."""
    conv = nn.Conv2d(3, c, 1)
    with torch.no_grad():
        conv.weight.mul_(1 / 64)
    return conv


def _place(hw, inset=(0, 0, 0, 0)) -> Placement:
    """An image that covers the [h, w] frame except `inset` (top, left, bottom, right) rows and columns."""
    top, left, bottom, right = inset
    return Placement(hw[0], hw[1], hw[0] - top - bottom, hw[1] - left - right, top=top, left=left)


def _test_image(place: Placement, seed: int = 2) -> torch.Tensor:
    """The bytes of a random image, as the layers take them (`plugin.as_words`)."""
    shape = (1, 3, place.image_h, place.image_w)
    return as_words(torch.randint(0, 256, shape, generator=torch.Generator().manual_seed(seed), dtype=torch.uint8))


def _example(inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Inputs for tracing: FP32 feature maps (the engine's types are set afterwards), the image's words as they are."""
    return {k: v if (k == "image" or v.dtype == torch.int32) else v.float() for k, v in inputs.items()}


def _time_engine(engine, stream, inputs, iters: int) -> float:
    with torch.cuda.stream(stream):
        for _ in range(20):
            engine(stream, inputs)
        stream.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            engine(stream, inputs)
        stream.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


class AlphaNet(nn.Module):
    """`MaeAlphaHead`, optionally behind identity convolutions, with the block's shortcut and, on
    top of that, with the mask encoder's input as a third output (`encoder`; with `behind_conv`
    an identity convolution reads it, as the mask encoder's first convolution would). `inset`
    makes the image smaller than the frame (see `_place`). With `matte` the matte's window
    averages are the last output. With `matte_blocks` the third output is the matte's 2x2 blocks
    alone, in the place of the mask encoder's input."""

    def __init__(self, c: int, hw, pool: int, x_half: bool, behind_conv: bool, shortcut: bool = False,
                 encoder: bool = False, inset=(0, 0, 0, 0), seed: int = 0, matte: bool = False,
                 matte_half: bool = False, matte_blocks: bool = False):
        super().__init__()
        torch.manual_seed(seed)
        self.head = nn.Conv2d(c, 1, 3, padding=1)
        self.short = _image_conv(c) if shortcut else None
        self.place = _place(hw, inset) if shortcut else None
        self.pre = _identity_conv(c) if behind_conv else None
        self.pre_g = _identity_conv(c) if behind_conv and shortcut else None
        self.norm = ops.frame_normalisation((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)) if encoder else None
        self.post = _identity_conv(4 if matte_blocks else 16) if behind_conv and (encoder or matte_blocks) else None
        self.matte, self.blocks = matte, matte_blocks
        self.op = AlphaHead(self.head, hw, pool, x_half, self.short, encoder_norm=self.norm, place=self.place,
                            pooled_matte=matte, matte_half=matte_half, matte_blocks=matte_blocks)

    def forward(self, x, image=None, g=None):
        x = x if self.pre is None else self.pre(x)
        if self.short is None:
            return self.op(x)
        outputs = list(self.op(x, image, g if self.pre_g is None else self.pre_g(g)))
        if self.post is not None:
            outputs[2] = self.post(outputs[2])
        return tuple(outputs)


def _alpha_outputs(x_half: bool, encoder: bool, matte: bool = False, matte_half: bool = False) -> Dict[str, torch.dtype]:
    outputs = {"alpha": torch.float32, "pooled": torch.float32}
    if encoder:
        outputs["encoder"] = torch.float16 if x_half else torch.float32
    if matte:
        outputs["matte"] = torch.float16 if matte_half else torch.float32
    return outputs


def _alpha_inputs(c: int, hw, x_half: bool, place: Placement = None) -> Dict[str, torch.Tensor]:
    dtype = torch.float16 if x_half else torch.float32
    gen = torch.Generator().manual_seed(1)
    inputs = {"x": (2 * torch.randn(1, c, *hw, generator=gen)).to(dtype)}
    if place is not None:  # with the shortcut
        inputs["image"] = _test_image(place)
        inputs["g"] = (2 * torch.randn(1, c, hw[0] // 2, hw[1] // 2, generator=gen)).to(dtype)
    return inputs


def run_alpha_checks(device="cuda") -> bool:
    trt = import_tensorrt()
    plugin.load(trt)
    runtime = trt.Runtime(get_logger())
    stream = torch.cuda.Stream()
    full, inset, rows = (0, 0, 0, 0), (3, 5, 1, 2), (4, 0, 4, 0)
    #         name, channels, size, pooling window, FP16 storage, behind convolutions, shortcut, encoder input, inset
    cases = [("16 ch, 96x160, FP16 input", 16, (96, 160), 16, True, False, False, False, full),
             ("16 ch, 96x160, FP16 behind a convolution", 16, (96, 160), 16, True, True, False, False, full),
             ("16 ch, 96x160, FP32 input", 16, (96, 160), 16, False, False, False, False, full),
             ("12 ch, 64x96, pool 8, FP16 behind a convolution", 12, (64, 96), 8, True, True, False, False, full),
             ("16 ch, 1088x1920, FP16 behind a convolution", 16, (1088, 1920), 16, True, True, False, False, full),
             ("shortcut: 16 ch, 96x160, FP16 inputs", 16, (96, 160), 16, True, False, True, False, full),
             ("shortcut: 16 ch, 96x160, FP16 behind convolutions", 16, (96, 160), 16, True, True, True, False, full),
             ("shortcut: 16 ch, 96x160, FP32 inputs", 16, (96, 160), 16, False, False, True, False, full),
             ("shortcut: 12 ch, 64x96, pool 8, FP16 behind conv.", 12, (64, 96), 8, True, True, True, False, full),
             ("shortcut: 16 ch, 96x160, smaller image, FP16", 16, (96, 160), 16, True, True, True, False, inset),
             ("shortcut: 16 ch, 1088x1920, FP16 behind conv.", 16, (1088, 1920), 16, True, True, True, False, full),
             ("encoder input: 16 ch, 96x160, FP16", 16, (96, 160), 16, True, False, True, True, full),
             ("encoder input: 16 ch, 96x160, FP16 between conv.", 16, (96, 160), 16, True, True, True, True, full),
             ("encoder input: 16 ch, 96x160, FP32", 16, (96, 160), 16, False, False, True, True, full),
             ("encoder input: 16 ch, 96x160, smaller image, FP16", 16, (96, 160), 16, True, True, True, True, inset),
             ("encoder input: 16 ch, 96x160, smaller image, FP32", 16, (96, 160), 16, False, False, True, True, inset),
             ("encoder input: 12 ch, 64x96, pool 8, FP16 betw. conv.", 12, (64, 96), 8, True, True, True, True, full),
             ("encoder input: 16 ch, 1088x1920, FP16", 16, (1088, 1920), 16, True, False, True, True, full),
             ("encoder input: 16 ch, 1080 rows in 1088x1920, FP16", 16, (1088, 1920), 16, True, True, True, True, rows),
             ("encoder input: 16 ch, 1088x1920, FP16 between conv.", 16, (1088, 1920), 16, True, True, True, True, full),
             ("matte averages: 16 ch, 96x160, FP16", 16, (96, 160), 16, True, False, False, False, full),
             ("matte averages: 16 ch, 96x160, encoder input, FP32", 16, (96, 160), 16, False, False, True, True, full),
             ("matte averages: 12 ch, 64x96, pool 8, enc., FP16", 12, (64, 96), 8, True, True, True, True, inset),
             ("matte averages: 16 ch, 1088x1920, enc., FP16 b. conv.", 16, (1088, 1920), 16, True, True, True, True, rows),
             ("matte averages in FP16: 12 ch, 64x96, pool 8, enc.", 12, (64, 96), 8, True, True, True, True, inset),
             ("matte averages in FP16: 16 ch, 1088x1920, enc.", 16, (1088, 1920), 16, True, True, True, True, rows),
             # The matte's blocks alone in the place of the mask encoder's input ("encoder input" below).
             ("matte blocks: 16 ch, 96x160, FP16", 16, (96, 160), 16, True, False, True, True, full),
             ("matte blocks: 16 ch, 96x160, FP16 between conv.", 16, (96, 160), 16, True, True, True, True, full),
             ("matte blocks: 16 ch, 96x160, FP32", 16, (96, 160), 16, False, False, True, True, full),
             ("matte blocks: 12 ch, 64x96, pool 8, smaller image", 12, (64, 96), 8, True, True, True, True, inset),
             ("matte blocks, channels last: 16 ch, 96x160, FP16", 16, (96, 160), 16, True, False, True, True, full),
             ("matte blocks, channels last: 1080 rows in 1088x1920", 16, (1088, 1920), 16, True, False, True, True, rows)]
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for name, c, hw, pool, x_half, behind_conv, shortcut, encoder, inset in cases:
            matte, matte_half = name.startswith("matte averages"), name.startswith("matte averages in FP16")
            blocks, last = name.startswith("matte blocks"), "channels last" in name
            net = AlphaNet(c, hw, pool, x_half, behind_conv, shortcut, encoder and not blocks, inset, matte=matte,
                           matte_half=matte_half, matte_blocks=blocks).eval()
            inputs = _alpha_inputs(c, hw, x_half, net.place)
            path = Path(tmp) / "alpha.engine"
            build_network(net, _example(inputs), _alpha_outputs(x_half, encoder, matte, matte_half),
                          {k: v.dtype for k, v in inputs.items()}, path, packed=("encoder",) if last else ())
            engine = Engine(trt, runtime, path, torch.device(device))
            if last:  # whatever the buffer held, the four unused channels of a block must come out as zeros
                engine.outputs["encoder"].fill_(float("nan"))
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.cuda.stream(stream):
                got = {k: v.clone() for k, v in engine(stream, inputs).items()}
            stream.synchronize()
            padding = True
            if last:
                padding = got["encoder"].shape[-1] == 8 and bool((got["encoder"][..., 4:] == 0).all())
                got["encoder"] = got["encoder"][..., :4].permute(0, 3, 1, 2)
            expected = _alpha_reference_double(net.to(device), pool, **inputs)
            if matte:  # the averages of the matte it returned (FP32 sums of at most 256 values)
                matte_error = float((got["matte"].double() - F.avg_pool2d(got["alpha"].double(), pool)).abs().max())
            errors = [float((got[k].double() - v).abs().max()) for k, v in zip(("alpha", "pooled", "encoder"), expected)]
            # FP32 accumulation of values around 10. With the shortcut the features only exist inside
            # the kernel, which keeps them in the storage precision for the pooling: the averages of
            # FP16 engines then carry FP16 rounding (as they do when TensorRT adds the shortcut).
            # The encoder's input is computed in FP32 and stored like the features: values below 4,
            # so within half an FP16 ulp of 2^-9 there.
            limits = (5e-5, 2e-3) if shortcut and x_half else (5e-5, 5e-5) if shortcut else (2e-5, 2e-5)
            limits += (1.0e-3 if x_half else 2e-6,)
            # The matte's averages: FP32 sums, or those rounded to FP16 (numbers up to 1).
            good = (all(error < limit for error, limit in zip(errors, limits)) and padding
                    and (not matte or matte_error < (2.5e-4 if matte_half else 2e-6)))
            ok &= good
            print(f"  {name:53s} max abs error: alpha {errors[0]:.1e}, pooled {errors[1]:.1e}"
                  + (f", encoder input {errors[2]:.1e}" if encoder else "")
                  + (f", matte averages {matte_error:.1e}" if matte else "")
                  + ("" if padding else ", unused channels not cleared") + ("" if good else "  <-- FAIL"))
            del engine
    return ok


@torch.no_grad()
def _alpha_reference_double(net: "AlphaNet", pool: int, x, image=None, g=None):
    x = x.double()
    if image is not None:
        frame = padded_frame(image, net.place).double()
        x = x + F.conv2d(frame, net.short.weight.double(), net.short.bias.double()) + upsample2(g.double())
    logits = F.conv2d(torch.relu(x), net.head.weight.double(), net.head.bias.double(), padding=1)
    alpha, pooled = logits.clamp(0.0, 1.0), F.avg_pool2d(torch.cat([x, logits], dim=1), pool)
    if net.blocks:
        return alpha, pooled, ops.space_to_depth(alpha)
    if net.norm is None:
        return alpha, pooled
    scale, bias = [v.to(x.device).double() for v in net.norm]
    return alpha, pooled, ops.space_to_depth(torch.cat([frame * scale + bias, alpha], dim=1))


def run_alpha_timing(device="cuda", iters: int = 200) -> None:
    trt = import_tensorrt()
    plugin.load(trt)
    runtime = trt.Runtime(get_logger())
    stream = torch.cuda.Stream()
    with tempfile.TemporaryDirectory() as tmp:
        for behind_conv, shortcut, encoder, matte in (
                (False, False, False, False), (True, False, False, False), (False, True, False, False),
                (True, True, False, False), (False, True, True, False), (True, True, True, False), (True, True, True, True)):
            net = AlphaNet(16, (1088, 1920), 16, True, behind_conv, shortcut, encoder, matte=matte).eval()
            inputs = _alpha_inputs(16, (1088, 1920), True, net.place)
            path = Path(tmp) / "alpha.engine"
            build_network(net, _example(inputs), _alpha_outputs(True, encoder, matte),
                          {k: v.dtype for k, v in inputs.items()}, path)
            engine = Engine(trt, runtime, path, torch.device(device))
            ms = _time_engine(engine, stream, {k: v.to(device) for k, v in inputs.items()}, iters)
            what = ", ".join(text for text, on in (("with the shortcut", shortcut), ("and the encoder's input", encoder),
                                                   ("and the matte's averages", matte),
                                                   ("between identity convolutions", behind_conv)) if on) or "alone"
            print(f"  alpha head, 16 channels at 1920x1088, {what}: {ms:.3f} ms")
            del engine


class SkipUpNet(nn.Module):
    """`MaeSkipUp`, optionally between identity convolutions. With `from_image` the skip is a 1x1
    convolution of the frame, whose image may be smaller than it (`inset`, see `_place`);
    otherwise it is a feature map. With `pool` the averages of `g` are a second output; with
    `linear` there is no ReLU."""

    def __init__(self, c: int, hw, half: bool, between_convs: bool, from_image: bool = True, inset=(0, 0, 0, 0),
                 seed: int = 0, pool: int = 0, linear: bool = False):
        super().__init__()
        torch.manual_seed(seed)
        self.skip = _image_conv(c) if from_image else None
        self.place = _place(hw, inset) if from_image else None
        self.pre = _identity_conv(c) if between_convs else None
        self.pre_skip = _identity_conv(c) if between_convs and not from_image else None
        self.post = _identity_conv(c) if between_convs else None
        self.pool = pool
        self.op = SkipUp(self.skip, hw, half, channels=c, place=self.place, pool=pool, linear=linear)

    def forward(self, skip, g):
        out = self.op(skip if self.pre_skip is None else self.pre_skip(skip), g if self.pre is None else self.pre(g))
        out, pooled = out if self.pool else (out, None)
        out = out if self.post is None else self.post(out)
        return (out, pooled) if self.pool else out


def _skip_up_inputs(c: int, hw, half: bool, place: Placement = None) -> Dict[str, torch.Tensor]:
    dtype = torch.float16 if half else torch.float32
    gen = torch.Generator().manual_seed(1)
    g = 2 * torch.randn(1, c, hw[0] // 2, hw[1] // 2, generator=gen)
    skip = _test_image(place) if place is not None else (2 * torch.randn(1, c, hw[0], hw[1], generator=gen)).to(dtype)
    return {"skip": skip, "g": g.to(dtype)}


def run_skip_up_checks(device="cuda") -> bool:
    trt = import_tensorrt()
    plugin.load(trt)
    runtime = trt.Runtime(get_logger())
    stream = torch.cuda.Stream()
    full, inset, rows = (0, 0, 0, 0), (3, 5, 1, 2), (4, 0, 4, 0)
    #         name, channels, size, FP16 storage, between convolutions, the skip is a convolution of the frame, inset
    cases = [("frame: 32 ch, 96x160, FP16", 32, (96, 160), True, False, True, full),
             ("frame: 32 ch, 96x160, FP16 between convolutions", 32, (96, 160), True, True, True, full),
             ("frame: 32 ch, 96x160, FP32", 32, (96, 160), False, False, True, full),
             ("frame: 32 ch, 96x160, FP32 between convolutions", 32, (96, 160), False, True, True, full),
             ("frame: 32 ch, 96x160, smaller image, FP16", 32, (96, 160), True, True, True, inset),
             ("frame: 32 ch, 96x160, smaller image, FP32", 32, (96, 160), False, False, True, inset),
             ("frame: 12 ch, 62x98, FP16 between convolutions", 12, (62, 98), True, True, True, full),
             ("frame: 32 ch, 1080 rows in 1088x1920, FP16", 32, (1088, 1920), True, True, True, rows),
             ("frame: 32 ch, 1088x1920, FP16 between convolutions", 32, (1088, 1920), True, True, True, full),
             ("features: 128 ch, 68x120, FP16", 128, (68, 120), True, False, False, full),
             ("features: 128 ch, 68x120, FP16 between convolutions", 128, (68, 120), True, True, False, full),
             ("features: 256 ch, 34x60, FP32", 256, (34, 60), False, False, False, full),
             ("features: 20 ch, 30x46, FP16 between convolutions", 20, (30, 46), True, True, False, full),
             ("features: 128 ch, 272x480, FP16 between convolutions", 128, (272, 480), True, True, False, full),
             # ... with the averages of g as a second output (pool: the window)
             ("pool 8, frame: 32 ch, 1088x1920, FP16 between conv.", 32, (1088, 1920), True, True, True, rows),
             ("pool 8, frame: 32 ch, 96x160, FP16", 32, (96, 160), True, False, True, full),
             ("pool 2, features: 128 ch, 272x480, FP16 between conv.", 128, (272, 480), True, True, False, full),
             ("pool 2, features: 128 ch, 60x92, FP16", 128, (60, 92), True, False, False, full),
             ("pool 4, features: 64 ch, 72x104, FP16 between conv.", 64, (72, 104), True, True, False, full),
             ("pool 3, features: 20 ch, 36x48, FP16 between conv.", 20, (36, 48), True, True, False, full),
             ("pool 2, features: 128 ch, 68x120, FP32", 128, (68, 120), False, False, False, full),
             # ... and without the ReLU (the sum of a shortcut's two terms)
             ("linear, features: 32 ch, 544x960, FP16 between conv.", 32, (544, 960), True, True, False, full),
             ("linear, features: 128 ch, 68x120, FP16", 128, (68, 120), True, False, False, full),
             ("linear, features: 20 ch, 30x46, FP32", 20, (30, 46), False, False, False, full)]
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for name, c, hw, half, between_convs, from_image, inset in cases:
            pool = int(name.split(",")[0].split()[1]) if name.startswith("pool") else 0
            linear = name.startswith("linear")
            net = SkipUpNet(c, hw, half, between_convs, from_image, inset, pool=pool, linear=linear).eval()
            inputs = _skip_up_inputs(c, hw, half, net.place)
            path = Path(tmp) / "skip_up.engine"
            outputs = {"out": inputs["g"].dtype, "pooled": inputs["g"].dtype} if pool else {"out": inputs["g"].dtype}
            build_network(net, _example(inputs), outputs, {k: v.dtype for k, v in inputs.items()}, path)
            engine = Engine(trt, runtime, path, torch.device(device))
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.cuda.stream(stream):
                result = {k: v.double() for k, v in engine(stream, inputs).items()}
                got = result["out"]
            stream.synchronize()
            with torch.no_grad():
                if from_image:
                    conv = net.skip.to(device)
                    skip = F.conv2d(padded_frame(inputs["skip"], net.place).double(), conv.weight.double(), conv.bias.double())
                else:
                    skip = inputs["skip"].double()
                expected = skip + upsample2(inputs["g"].double())
                if not linear:
                    expected = torch.relu(expected)
            # Relative to the value: half an FP16 ulp for FP16 output, accumulation order for FP32.
            error = float(((got - expected).abs() / expected.abs().clamp(min=1)).max())
            good = error < (5e-4 if half else 2e-6)
            text = f"  {name:52s} max relative error {error:.1e}"
            if pool:  # the averages of g as the engine stores it (behind an identity convolution it is g)
                averages = F.avg_pool2d(inputs["g"].double(), pool)
                pool_error = float(((result["pooled"] - averages).abs() / averages.abs().clamp(min=1)).max())
                good = good and pool_error < (5e-4 if half else 2e-6)
                text += f", averages {pool_error:.1e}"
            ok &= good
            print(text + ("" if good else "  <-- FAIL"))
            del engine
    return ok


def run_skip_up_timing(device="cuda", iters: int = 200) -> None:
    trt = import_tensorrt()
    plugin.load(trt)
    runtime = trt.Runtime(get_logger())
    stream = torch.cuda.Stream()
    #         what, channels, size, the skip is a convolution of the frame, window of the averages
    cases = [("skip of the frame + upsample, 32 channels at 1920x1088", 32, (1088, 1920), True, 0),
             ("skip of the frame + upsample + averages, 32 channels at 1920x1088", 32, (1088, 1920), True, 8),
             ("skip features + upsample, 128 channels at 480x272", 128, (272, 480), False, 0),
             ("skip features + upsample + averages, 128 channels at 480x272", 128, (272, 480), False, 2)]
    with tempfile.TemporaryDirectory() as tmp:
        for label, c, hw, from_image, pool in cases:
            for between_convs in (False, True):
                net = SkipUpNet(c, hw, True, between_convs, from_image, pool=pool).eval()
                inputs = _skip_up_inputs(c, hw, True, net.place)
                path = Path(tmp) / "skip_up.engine"
                outputs = {"out": torch.float16, "pooled": torch.float16} if pool else {"out": torch.float16}
                build_network(net, _example(inputs), outputs, {k: v.dtype for k, v in inputs.items()}, path)
                engine = Engine(trt, runtime, path, torch.device(device))
                ms = _time_engine(engine, stream, {k: v.to(device) for k, v in inputs.items()}, iters)
                what = "between identity convolutions" if between_convs else "alone"
                print(f"  {label}, {what}: {ms:.3f} ms")
                del engine


class FrameEntryNet(nn.Module):
    """`MaeFrameEntry`, optionally with an identity convolution behind it, which reads the blocks
    channels-last as the encoder's first convolution does. `inset`: see `_place`."""

    def __init__(self, hw, half: bool, behind_conv: bool, inset=(0, 0, 0, 0)):
        super().__init__()
        self.place = _place(hw, inset)
        self.norm = ops.frame_normalisation((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        self.op = FrameEntry(self.place, self.norm, half)
        self.post = _identity_conv(12) if behind_conv else None

    def forward(self, image):
        out = self.op(image)
        return out if self.post is None else self.post(out)


def _frame_entry_engine(trt, runtime, net: FrameEntryNet, half: bool, path: Path, device):
    inputs = {"image": _test_image(net.place)}
    build_network(net, inputs, {"blocks": torch.float16 if half else torch.float32}, {"image": plugin.WORD_DTYPE}, path)
    return Engine(trt, runtime, path, torch.device(device)), {k: v.to(device) for k, v in inputs.items()}


def run_frame_entry_checks(device="cuda") -> bool:
    trt = import_tensorrt()
    plugin.load(trt)
    runtime = trt.Runtime(get_logger())
    stream = torch.cuda.Stream()
    #         name, size, FP16 storage, a convolution behind it, inset
    cases = [("96x160, FP16", (96, 160), True, False, (0, 0, 0, 0)),
             ("96x160, FP16 before a convolution", (96, 160), True, True, (0, 0, 0, 0)),
             ("96x160, FP32", (96, 160), False, False, (0, 0, 0, 0)),
             ("96x160, FP32 before a convolution", (96, 160), False, True, (0, 0, 0, 0)),
             ("96x160, smaller image, FP16 before a convolution", (96, 160), True, True, (3, 5, 1, 2)),
             ("96x160, smaller image, FP32", (96, 160), False, False, (3, 5, 1, 2)),
             ("62x98, image of 55x91, FP16 before a convolution", (62, 98), True, True, (4, 3, 3, 4)),
             ("1080 rows in 1088x1920, FP16 before a convolution", (1088, 1920), True, True, (4, 0, 4, 0)),
             ("1088x1920, FP16 before a convolution", (1088, 1920), True, True, (0, 0, 0, 0))]
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for name, hw, half, behind_conv, inset in cases:
            net = FrameEntryNet(hw, half, behind_conv, inset).eval()
            engine, inputs = _frame_entry_engine(trt, runtime, net, half, Path(tmp) / "entry.engine", device)
            with torch.cuda.stream(stream):
                got = engine(stream, inputs)["blocks"].double()
            stream.synchronize()
            scale, bias = [v.to(device).double() for v in net.norm]
            expected = ops.space_to_depth(padded_frame(inputs["image"], net.place).double() * scale + bias)
            # Values below 4: half an FP16 ulp there for FP16 storage, one rounding for FP32.
            error = float((got - expected).abs().max())
            good = error < (1.0e-3 if half else 2e-6)
            ok &= good
            print(f"  {name:52s} max abs error {error:.1e}" + ("" if good else "  <-- FAIL"))
            del engine
    return ok


def run_frame_entry_timing(device="cuda", iters: int = 200) -> None:
    trt = import_tensorrt()
    plugin.load(trt)
    runtime = trt.Runtime(get_logger())
    stream = torch.cuda.Stream()
    with tempfile.TemporaryDirectory() as tmp:
        for behind_conv in (False, True):
            net = FrameEntryNet((1088, 1920), True, behind_conv).eval()
            engine, inputs = _frame_entry_engine(trt, runtime, net, True, Path(tmp) / "entry.engine", device)
            ms = _time_engine(engine, stream, inputs, iters)
            print(f"  frame entry at 1920x1088, FP16, {'before an identity convolution' if behind_conv else 'alone'}: {ms:.3f} ms")
            del engine


class BlendNet(nn.Module):
    """`MaeBlend` alone."""

    def __init__(self, c: int, hw, base_half: bool, out_half: bool, delta_half: bool = False, weight_half: bool = False,
                 base_packed: bool = False, out_packed: bool = False):
        super().__init__()
        self.op = Blend(c, hw, base_half, out_half, delta_half, weight_half, base_packed=base_packed,
                        out_packed=out_packed)

    def forward(self, base, delta, weight):
        return self.op(base, delta, weight)


def _blend_inputs(c: int, hw, base_half: bool, delta_half: bool = False, weight_half: bool = False) -> Dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(3)
    f = lambda half: torch.float16 if half else torch.float32
    base = 2 * torch.randn(1, c, *hw, generator=gen)
    return {"base": base.to(f(base_half)), "delta": (2 * torch.randn(1, c, *hw, generator=gen)).to(f(delta_half)),
            "weight": torch.rand(1, 1, *hw, generator=gen).to(f(weight_half))}


def run_blend_checks(device="cuda") -> bool:
    trt = import_tensorrt()
    plugin.load(trt)
    runtime = trt.Runtime(get_logger())
    stream = torch.cuda.Stream()
    #         name, channels, size, FP16 base, FP16 output, FP16 delta, FP16 weight, channels-last (base, output)
    cases = [("256 ch, 68x120, FP16 -> FP16", 256, (68, 120), True, True, False, False, ""),
             ("256 ch, 68x120, FP16 throughout", 256, (68, 120), True, True, True, True, ""),
             ("256 ch, 68x120, FP32 -> FP32", 256, (68, 120), False, False, False, False, ""),
             ("256 ch, 45x80, FP16 -> FP16", 256, (45, 80), True, True, False, False, ""),
             ("254 ch, 45x80, FP16 delta", 254, (45, 80), True, True, True, False, ""),
             ("5 ch, 7x9, FP16 -> FP32", 5, (7, 9), True, False, False, False, ""),
             ("5 ch, 7x9, FP16 throughout", 5, (7, 9), True, True, True, True, ""),
             ("3 ch, 5x7, FP32 -> FP16, FP16 weight", 3, (5, 7), False, True, False, True, ""),
             # the layouts the engines exchange the maps in
             ("256 ch, 68x120, FP16, channels-last both", 256, (68, 120), True, True, True, False, "base out"),
             ("256 ch, 68x120, FP16, channels-last result", 256, (68, 120), True, True, True, False, "out"),
             ("256 ch, 68x120, FP16, channels-last base", 256, (68, 120), True, True, False, False, "base"),
             ("254 ch, 45x80, FP16, channels-last both", 254, (45, 80), True, True, True, False, "base out"),
             ("5 ch, 7x9, FP16, channels-last both", 5, (7, 9), True, True, True, True, "base out"),
             ("13 ch, 7x9, channels-last base -> FP32", 13, (7, 9), True, False, False, False, "base"),
             ("3 ch, 5x7, FP32 -> channels-last FP16", 3, (5, 7), False, True, False, True, "out")]
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for name, c, hw, base_half, out_half, delta_half, weight_half, packed in cases:
            packed = packed.split()
            inputs = _blend_inputs(c, hw, base_half, delta_half, weight_half)
            out_dtype = torch.float16 if out_half else torch.float32
            path = Path(tmp) / "blend.engine"
            build_network(BlendNet(c, hw, base_half, out_half, delta_half, weight_half, "base" in packed, "out" in packed),
                          {k: v.float() for k, v in inputs.items()},
                          {"out": out_dtype}, {k: v.dtype for k, v in inputs.items()}, path, packed=packed)
            engine = Engine(trt, runtime, path, torch.device(device))
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.cuda.stream(stream):  # (the rearranged copy is made on the engine's stream)
                feed = dict(inputs, base=_channels_last(inputs["base"])[None].contiguous()) if "base" in packed else inputs
                got = engine(stream, feed)["out"].double()
            stream.synchronize()
            padding = 0.0
            if "out" in packed:  # [1, H, W, C8]: the channels of the padding are zero
                padding = float(got[..., c:].abs().max()) if got.shape[-1] > c else 0.0
                got = got[0, :, :, :c].permute(2, 0, 1)[None]
            expected = inputs["base"].double() + inputs["delta"].double() * inputs["weight"].double()
            # Relative to the value: half an FP16 ulp for FP16 output, one rounding for FP32.
            error = float(((got - expected).abs() / expected.abs().clamp(min=1)).max())
            good = error < (5e-4 if out_half else 2e-6) and padding == 0.0
            ok &= good
            print(f"  {name:52s} max relative error {error:.1e}" + ("" if good else "  <-- FAIL"))
            del engine
    return ok


def run_blend_timing(device="cuda", iters: int = 200) -> None:
    trt = import_tensorrt()
    plugin.load(trt)
    runtime = trt.Runtime(get_logger())
    stream = torch.cuda.Stream()
    c, hw = 256, (68, 120)
    with tempfile.TemporaryDirectory() as tmp:
        for name, others in (("FP16 base and result, FP32 change and weight", False), ("FP16 throughout", True)):
            inputs = _blend_inputs(c, hw, True, others, others)
            path = Path(tmp) / "blend.engine"
            build_network(BlendNet(c, hw, True, True, others, others), {k: v.float() for k, v in inputs.items()},
                          {"out": torch.float16}, {k: v.dtype for k, v in inputs.items()}, path)
            engine = Engine(trt, runtime, path, torch.device(device))
            ms = _time_engine(engine, stream, {k: v.to(device) for k, v in inputs.items()}, iters)
            print(f"  blend of 256 channels at 120x68, {name}: {ms:.3f} ms")
            del engine


class GatesNet(nn.Module):
    """`MaeGates` alone."""

    def __init__(self, c: int, hw, values_half: bool):
        super().__init__()
        self.op = Gates(c, hw, values_half)

    def forward(self, values, state):
        return self.op(values, state)


def _gates_inputs(c: int, hw, values_half: bool) -> Dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(5)
    values = 3 * torch.randn(1, 3 * c, *hw, generator=gen)
    return {"values": values.to(torch.float16 if values_half else torch.float32),
            "state": 2 * torch.randn(1, c, *hw, generator=gen)}


def _gates_engine(trt, runtime, c: int, hw, values_half: bool, path: Path, device):
    inputs = _gates_inputs(c, hw, values_half)
    build_network(GatesNet(c, hw, values_half), {k: v.float() for k, v in inputs.items()},
                  {"out": torch.float32, "out_half": torch.float16}, {k: v.dtype for k, v in inputs.items()}, path)
    return Engine(trt, runtime, path, torch.device(device)), {k: v.to(device) for k, v in inputs.items()}


def run_gates_checks(device="cuda") -> bool:
    trt = import_tensorrt()
    plugin.load(trt)
    runtime = trt.Runtime(get_logger())
    stream = torch.cuda.Stream()
    #         name, channels of the state, size, FP16 values
    cases = [("256 ch, 68x120, FP16 values", 256, (68, 120), True),
             ("256 ch, 45x80, FP16 values", 256, (45, 80), True),
             ("5 ch, 7x9, FP16 values", 5, (7, 9), True),
             ("3 ch, 5x7, FP32 values", 3, (5, 7), False)]
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for name, c, hw, values_half in cases:
            engine, inputs = _gates_engine(trt, runtime, c, hw, values_half, Path(tmp) / "gates.engine", device)
            with torch.cuda.stream(stream):
                out = engine(stream, inputs)
                got, got_half = out["out"].double(), out["out_half"].double()
            stream.synchronize()
            values, state = inputs["values"].double(), inputs["state"].double()
            update = torch.sigmoid(values[:, c:2 * c])
            expected = torch.sigmoid(values[:, :c]) * state * (1 - update) + update * torch.tanh(values[:, 2 * c:])
            scale = expected.abs().clamp(min=1)
            error, error_half = float(((got - expected).abs() / scale).max()), float(((got_half - expected).abs() / scale).max())
            # One FP32 rounding per operation for the memory, half an FP16 ulp on top for its copy.
            good = error < 2e-6 and error_half < 5e-4
            ok &= good
            print(f"  {name:52s} max relative error {error:.1e}, of the FP16 copy {error_half:.1e}"
                  + ("" if good else "  <-- FAIL"))
            del engine
    return ok


def run_gates_timing(device="cuda", iters: int = 200) -> None:
    trt = import_tensorrt()
    plugin.load(trt)
    runtime = trt.Runtime(get_logger())
    stream = torch.cuda.Stream()
    with tempfile.TemporaryDirectory() as tmp:
        engine, inputs = _gates_engine(trt, runtime, 256, (68, 120), True, Path(tmp) / "gates.engine", device)
        ms = _time_engine(engine, stream, inputs, iters)
        print(f"  recurrent update of 256 channels at 120x68 from FP16 values: {ms:.3f} ms")
        del engine


class ChannelGateNet(nn.Module):
    """`MaeChannelGate` alone."""

    def __init__(self, c: int, hw, half: bool, relu: bool, taps: int, r_tokens: bool = False, out_tokens: bool = False,
                 pred: bool = False):
        super().__init__()
        conv = nn.Conv1d(1, 1, kernel_size=taps, padding=(taps - 1) // 2, bias=False)
        with torch.no_grad():
            conv.weight.copy_(torch.randn(1, 1, taps, generator=torch.Generator().manual_seed(7)))
        self.pred = None
        if pred:
            torch.manual_seed(8)
            self.pred = nn.Conv2d(c, 1, kernel_size=1)
        self.op = ChannelGate(conv, c, hw, half, relu, r_tokens, out_tokens, pred=self.pred)

    def forward(self, x, r):
        return self.op(x, r)


def _channel_gate_inputs(c: int, hw, half: bool) -> Dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(6)
    dtype = torch.float16 if half else torch.float32
    # Channel means well away from zero, so that the weights differ from one channel to the next.
    x = 2 * torch.randn(1, c, *hw, generator=gen) + torch.randn(1, c, 1, 1, generator=gen)
    return {"x": x.to(dtype), "r": (2 * torch.randn(1, c, *hw, generator=gen)).to(dtype)}


def _channel_gate_expected(x: torch.Tensor, r: torch.Tensor, taps: torch.Tensor) -> torch.Tensor:
    """In double precision, from the inputs as the engine stores them."""
    x, r, taps = x.double(), r.double(), taps.double().reshape(1, 1, -1)
    weight = torch.sigmoid(torch.nn.functional.conv1d(x.mean(dim=(2, 3))[:, None], taps, padding=(taps.shape[-1] - 1) // 2))
    return x * weight.reshape(1, -1, 1, 1) + r


def _channel_gate_engine(trt, runtime, net: ChannelGateNet, inputs, half: bool, relu: bool, path: Path, device):
    dtype = torch.float16 if half else torch.float32
    outputs = {"out": dtype, "out_relu": dtype} if relu else {"out": dtype}
    if net.pred is not None:
        outputs["logits"] = torch.float32
    build_network(net, {k: v.float() for k, v in inputs.items()}, outputs, {k: v.dtype for k, v in inputs.items()}, path)
    return Engine(trt, runtime, path, torch.device(device))


def run_channel_gate_checks(device="cuda") -> bool:
    trt = import_tensorrt()
    plugin.load(trt)
    runtime = trt.Runtime(get_logger())
    stream = torch.cuda.Stream()
    #         name, channels, size, FP16, second output, taps, shortcut as tokens, results as tokens
    cases = [("256 ch, 68x120, FP16", 256, (68, 120), True, False, 5, False, False),
             ("256 ch, 68x120, FP16, with relu", 256, (68, 120), True, True, 5, False, False),
             ("256 ch, 68x120, FP16, tokens in and out", 256, (68, 120), True, False, 5, True, True),
             ("256 ch, 68x120, FP16, tokens in", 256, (68, 120), True, False, 5, True, False),
             ("256 ch, 68x120, FP16, tokens out, with relu", 256, (68, 120), True, True, 5, False, True),
             ("256 ch, 45x80, FP16", 256, (45, 80), True, False, 5, False, False),
             ("13 ch, 7x9, FP16, with relu", 13, (7, 9), True, True, 3, False, False),
             ("13 ch, 7x9, FP16, tokens in and out", 13, (7, 9), True, False, 3, True, True),
             ("3 ch, 5x7, FP32, with relu", 3, (5, 7), False, True, 1, False, False),
             ("3 ch, 5x7, FP32, tokens in and out, with relu", 3, (5, 7), False, True, 1, True, True),
             # ... with the mask prediction as the last output
             ("prediction: 256 ch, 68x120, FP16, tokens in and out", 256, (68, 120), True, False, 5, True, True),
             ("prediction: 256 ch, 45x80, FP16, tokens in, with relu", 256, (45, 80), True, True, 5, True, False),
             ("prediction: 64 ch, 9x11, FP16, tokens in and out", 64, (9, 11), True, False, 3, True, True),
             ("prediction: 20 ch, 7x9, FP16", 20, (7, 9), True, False, 3, False, False),
             ("prediction: 256 ch, 17x23, FP32, tokens in and out", 256, (17, 23), False, False, 5, True, True)]
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for name, c, hw, half, relu, taps, r_tokens, out_tokens in cases:
            net = ChannelGateNet(c, hw, half, relu, taps, r_tokens, out_tokens, pred=name.startswith("prediction"))
            inputs = _channel_gate_inputs(c, hw, half)
            fed = dict(inputs, r=tokens_of(inputs["r"]).contiguous()) if r_tokens else inputs
            engine = _channel_gate_engine(trt, runtime, net, fed, half, relu, Path(tmp) / "gate.engine", device)
            inputs, fed = ({k: v.to(device) for k, v in d.items()} for d in (inputs, fed))
            with torch.cuda.stream(stream):
                out = {k: (map_of(v, hw) if out_tokens and k != "logits" else v).double()
                       for k, v in engine(stream, fed).items()}
            stream.synchronize()
            expected = _channel_gate_expected(inputs["x"], inputs["r"], net.op.conv.weight.detach().to(device))
            scale = expected.abs().clamp(min=1)
            error = float(((out["out"] - expected).abs() / scale).max())
            if relu:
                error = max(error, float(((out["out_relu"] - expected.clamp(min=0)).abs() / scale).max()))
            good = error < (5e-4 if half else 2e-6)  # half an FP16 ulp, or a few FP32 roundings
            text = f"  {name:52s} max relative error {error:.1e}"
            if net.pred is not None:  # from the output as the engine stores it: FP32 sums over the channels
                pred = net.pred.to(device)
                with torch.no_grad():
                    logits = F.conv2d(out["out"].clamp(min=0), pred.weight.double(), pred.bias.double()).flatten(2)
                    size = F.conv2d(out["out"].clamp(min=0), pred.weight.double().abs()).flatten(2).clamp(min=1)
                pred_error = float(((out["logits"] - logits).abs() / size).max())
                good = good and pred_error < 2e-6 and tuple(out["logits"].shape) == (1, 1, hw[0] * hw[1])
                text += f", prediction {pred_error:.1e}"
            ok &= good
            print(text + ("" if good else "  <-- FAIL"))
            del engine
    return ok


def run_channel_gate_timing(device="cuda", iters: int = 200) -> None:
    trt = import_tensorrt()
    plugin.load(trt)
    runtime = trt.Runtime(get_logger())
    stream = torch.cuda.Stream()
    with tempfile.TemporaryDirectory() as tmp:
        inputs = _channel_gate_inputs(256, (68, 120), True)
        engine = _channel_gate_engine(trt, runtime, ChannelGateNet(256, (68, 120), True, False, 5), inputs, True, False,
                                      Path(tmp) / "gate.engine", device)
        ms = _time_engine(engine, stream, {k: v.to(device) for k, v in inputs.items()}, iters)
        print(f"  channel attention and shortcut of 256 channels at 120x68, FP16: {ms:.3f} ms")
        del engine
        fed = dict(inputs, r=tokens_of(inputs["r"]).contiguous())
        for pred in (False, True):
            net = ChannelGateNet(256, (68, 120), True, False, 5, True, True, pred=pred)
            engine = _channel_gate_engine(trt, runtime, net, fed, True, False, Path(tmp) / "gate.engine", device)
            ms = _time_engine(engine, stream, {k: v.to(device) for k, v in fed.items()}, iters)
            print(f"  ... on tokens" + (", with the mask prediction" if pred else "") + f": {ms:.3f} ms")
            del engine


class TokenMapNet(nn.Module):
    """`MaeTokenMap` alone."""

    def __init__(self, c: int, hw, half: bool, relu: bool):
        super().__init__()
        self.op = TokenMap(c, hw, half, relu)

    def forward(self, tokens):
        return self.op(tokens)


def run_token_map_checks(device="cuda") -> bool:
    trt = import_tensorrt()
    plugin.load(trt)
    runtime = trt.Runtime(get_logger())
    stream = torch.cuda.Stream()
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for name, c, hw, half, relu in (("256 ch, 68x120, FP16, with relu", 256, (68, 120), True, True),
                                        ("13 ch, 7x9, FP16, with relu", 13, (7, 9), True, True),
                                        ("13 ch, 7x9, FP16", 13, (7, 9), True, False),
                                        ("3 ch, 5x7, FP32, with relu", 3, (5, 7), False, True)):
            dtype = torch.float16 if half else torch.float32
            tokens = torch.randn(1, hw[0] * hw[1], c, generator=torch.Generator().manual_seed(8)).to(dtype)
            path = Path(tmp) / "tokens.engine"
            build_network(TokenMapNet(c, hw, half, relu), {"tokens": tokens.float()}, {"map": dtype}, {"tokens": dtype}, path)
            engine = Engine(trt, runtime, path, torch.device(device))
            tokens = tokens.to(device)
            with torch.cuda.stream(stream):
                out = engine(stream, {"tokens": tokens})["map"]
            stream.synchronize()
            expected = map_of(torch.relu(tokens) if relu else tokens, hw)
            same = bool(torch.equal(out, expected))  # nothing is computed that could round
            ok &= same
            print(f"  {name:52s} " + ("identical" if same else "DIFFERS  <-- FAIL"))
            del engine
    return ok


class TokenLogitsNet(nn.Module):
    """`MaeTokenLogits` alone, with random weights."""

    def __init__(self, c: int, count: int, half: bool):
        super().__init__()
        gen = torch.Generator().manual_seed(11)
        self.pred = nn.Conv2d(c, 1, 1)
        with torch.no_grad():
            self.pred.weight.copy_(torch.randn(1, c, 1, 1, generator=gen) / math.sqrt(c))
            self.pred.bias.fill_(0.37)
        self.op = TokenLogits(self.pred, count, half)

    def forward(self, tokens):
        return self.op(tokens)


def _token_logits_engine(trt, runtime, c: int, count: int, half: bool, path: Path, device):
    dtype = torch.float16 if half else torch.float32
    tokens = (2 * torch.randn(1, count, c, generator=torch.Generator().manual_seed(12))).to(dtype)
    net = TokenLogitsNet(c, count, half)
    build_network(net, {"tokens": tokens.float()}, {"logits": torch.float32}, {"tokens": dtype}, path)
    return Engine(trt, runtime, path, torch.device(device)), net, tokens.to(device)


def run_token_logits_checks(device="cuda") -> bool:
    trt = import_tensorrt()
    plugin.load(trt)
    runtime = trt.Runtime(get_logger())
    stream = torch.cuda.Stream()
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for name, c, count, half in (("256 ch, 8160 tokens (68x120), FP16", 256, 8160, True),
                                     ("256 ch, 3600 tokens (45x80), FP16", 256, 3600, True),
                                     ("256 ch, 8161 tokens, FP32", 256, 8161, False),
                                     ("64 ch, 37 tokens, FP16", 64, 37, True),
                                     ("40 ch, 1001 tokens, FP32", 40, 1001, False),
                                     ("8 ch, 1 token, FP16", 8, 1, True)):
            engine, net, tokens = _token_logits_engine(trt, runtime, c, count, half, Path(tmp) / "logits.engine", device)
            with torch.cuda.stream(stream):
                got = engine(stream, {"tokens": tokens})["logits"].double()
            stream.synchronize()
            weight = net.pred.weight.detach().double().reshape(1, 1, c).to(device)
            terms = torch.relu(tokens.double()) * weight  # [1, N, C]
            expected = terms.sum(dim=2) + float(net.pred.bias.detach()[0])
            # FP32 sums of exact inputs: rounding only, relative to the size of the terms.
            error = float(((got[0, 0] - expected[0]).abs() / (terms.abs().sum(dim=2)[0] + 1)).max())
            good = tuple(got.shape) == (1, 1, count) and error < 2e-6
            ok &= good
            print(f"  {name:52s} max relative error {error:.1e}" + ("" if good else "  <-- FAIL"))
            del engine
    return ok


def run_token_logits_timing(device="cuda", iters: int = 200) -> None:
    trt = import_tensorrt()
    plugin.load(trt)
    runtime = trt.Runtime(get_logger())
    stream = torch.cuda.Stream()
    with tempfile.TemporaryDirectory() as tmp:
        engine, _, tokens = _token_logits_engine(trt, runtime, 256, 8160, True, Path(tmp) / "logits.engine", device)
        ms = _time_engine(engine, stream, {"tokens": tokens}, iters)
        print(f"  mask logits of 8160 tokens with 256 channels: {ms:.3f} ms")
        del engine


class SummaryPoolNet(nn.Module):
    """`MaeSummaryPool` alone."""

    def __init__(self, hw, queries: int, channels: int):
        super().__init__()
        self.op = plugin.SummaryPool(hw, queries, channels)

    def forward(self, feature, logits, mask, sums):
        return self.op(feature, logits, mask, sums)


def run_summary_pool_checks(device="cuda") -> bool:
    """The layer in an engine against the sums in double precision: FP32 rounding only, relative
    to the size of what is summed."""
    trt = import_tensorrt()
    plugin.load(trt)
    runtime = trt.Runtime(get_logger())
    stream = torch.cuda.Stream()
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for name, (h, w), q, c in (("1080p: 68x120, 16 queries, 256 channels", (68, 120), 16, 256),
                                   ("720p: 45x80", (45, 80), 16, 256), ("4K: 135x240", (135, 240), 16, 256),
                                   ("7x9 (one chunk), 8 queries, 8 channels", (7, 9), 8, 8),
                                   ("13x5 (65 pixels), 24 queries, 40 channels", (13, 5), 24, 40), ("1x1", (1, 1), 16, 256)):
            gen = torch.Generator().manual_seed(31)
            inputs = {"feature": 2 * torch.randn(1, c, h, w, generator=gen), "logits": 3 * torch.randn(1, q, h, w, generator=gen),
                      "mask": torch.rand(1, 1, h, w, generator=gen), "sums": 50 * torch.randn(1, q, c + 1, generator=gen)}
            inputs["sums"][..., -1] = 100 * torch.rand(1, q, generator=gen)  # sums of weights: not negative
            dtypes = {"feature": torch.float16, "logits": torch.float16, "mask": torch.float16, "sums": torch.float32}
            inputs = {k: v.to(dtypes[k]).to(device) for k, v in inputs.items()}
            path = Path(tmp) / "pool.engine"
            build_network(SummaryPoolNet((h, w), q, c), {k: v.float().cpu() for k, v in inputs.items()},
                          {"total": torch.float32, "values": torch.float32}, dtypes, path, packed=("feature", "logits"))
            engine = Engine(trt, runtime, path, torch.device(device))
            with torch.cuda.stream(stream):  # the rearranged copies are made on the stream the engine reads them on
                feed = dict(inputs, feature=_channels_last(inputs["feature"])[None], logits=_channels_last(inputs["logits"])[None])
                out = {k: v.clone() for k, v in engine(stream, feed).items()}
            stream.synchronize()
            double = {k: v.double() for k, v in inputs.items()}
            total, values = plugin.summary_pool_reference(*(double[k] for k in ("feature", "logits", "mask", "sums")))
            # What the sums are made of: |weight * feature| over the pixels, and the old sum.
            flat = lambda x: x.flatten(2)[0]
            weights = torch.sigmoid(flat(double["logits"]))  # the mask's factor is at most one
            size = torch.cat([weights @ flat(double["feature"]).abs().t(), weights.sum(dim=1, keepdim=True)], dim=1)
            size = size + double["sums"][0].abs() + 1
            error = float(((out["total"].double()[0] - total[0]).abs() / size).max())
            scale = size[:, :-1] / (total[0, :, -1:] + 1e-4)
            error = max(error, float(((out["values"].double()[0] - values[0]).abs() / scale).max()))
            good = tuple(out["total"].shape) == (1, q, c + 1) and tuple(out["values"].shape) == (1, q, c) and error < 1e-5
            ok &= good
            print(f"  {name:52s} max relative error {error:.1e}" + ("" if good else "  <-- FAIL"))
            del engine
    return ok


class MemoryRowsNet(nn.Module):
    """`MaeMemoryRows` alone."""

    def __init__(self, hw, ck: int, cv: int, levels, packed: bool):
        super().__init__()
        self.op = plugin.MemoryRows(hw, ck, cv, levels, packed)

    def forward(self, value, key, root):
        return self.op(value, key, root)


def run_memory_rows_checks(device="cuda") -> bool:
    """The layer in an engine against the tables in double precision, rounded to FP16 by the
    layer: every entry within FP16's rounding of an FP32 average."""
    trt = import_tensorrt()
    plugin.load(trt)
    runtime = trt.Runtime(get_logger())
    stream = torch.cuda.Stream()
    ok = True
    cases = (("1080p: 68x120, levels 2 and 1, channels-last value", (68, 120), 64, 256, [(2, True, True), (1, False, False)], True),
             ("the same, value channel-first", (68, 120), 64, 256, [(2, True, True), (1, False, False)], False),
             ("720p: 45x80, clipped windows", (45, 80), 64, 256, [(2, True, True), (1, False, False)], True),
             ("4K: 135x240, levels 4, 2 and 1", (135, 240), 64, 256, [(4, True, True), (2, False, False), (1, False, False)], True),
             ("17x23, levels 4 (rows, flagged), 2 (columns) and 1", (17, 23), 64, 256, [(4, False, True), (2, True, False), (1, True, True)], True),
             ("5x7, one level of 3, 24 and 16 channels", (5, 7), 24, 16, [(3, False, False)], False),
             ("1x1, one level", (1, 1), 8, 8, [(1, True, True)], True))
    with tempfile.TemporaryDirectory() as tmp:
        for name, (h, w), ck, cv, levels, packed in cases:
            gen = torch.Generator().manual_seed(21)
            inputs = {"value": 3 * torch.randn(1, cv, h, w, generator=gen), "key": torch.randn(1, ck, h, w, generator=gen),
                      "root": 2 * torch.randn(1, 1, h, w, generator=gen)}
            inputs = {k: v.half().to(device) for k, v in inputs.items()}
            names = [f"{kind}{i}" for i in range(len(levels)) for kind in ("key", "value")]
            path = Path(tmp) / "rows.engine"
            build_network(MemoryRowsNet((h, w), ck, cv, levels, packed), {k: v.float().cpu() for k, v in inputs.items()},
                          {n: torch.float16 for n in names}, {k: torch.float16 for k in inputs}, path,
                          packed=("value",) if packed else ())
            engine = Engine(trt, runtime, path, torch.device(device))
            with torch.cuda.stream(stream):  # the rearranged copy is made on the stream the engine reads it on
                feed = dict(inputs, value=_channels_last(inputs["value"])[None]) if packed else inputs
                out = {k: v.clone() for k, v in engine(stream, feed).items()}
            stream.synchronize()
            expected = plugin.memory_rows_reference(*(inputs[k].double() for k in ("value", "key", "root")), levels)
            worst, shapes = 0.0, True
            for n, want in zip(names, expected):
                got = out[n].double()
                shapes &= tuple(got.shape) == tuple(want.shape)
                if shapes:  # FP16 keeps 11 bits: half a unit of the last place is 2^-11 of the value
                    worst = max(worst, float(((got - want).abs() / (want.abs() * 2.0 ** -11 + 1e-7)).max()))
            good = shapes and worst <= 1.02
            ok &= good
            print(f"  {name:56s} " + (f"largest error {worst:.2f} roundings" if shapes else "wrong shapes")
                  + ("" if good else "  <-- FAIL"))
            del engine
    return ok


def _channels_last(tensor: torch.Tensor) -> torch.Tensor:
    """[1, C, H, W] FP16 -> TensorRT's channel-last layout [H, W, C padded to 8]."""
    c, h, w = tensor.shape[1:]
    out = torch.zeros(h, w, (c + 7) // 8 * 8, dtype=tensor.dtype, device=tensor.device)
    out[..., :c] = tensor[0].permute(1, 2, 0)
    return out


def run_layout_checks(device="cuda") -> bool:
    """`MaeGates` and `MaeChannelGate` on channel-last FP16 maps, the layout they meet in the
    engines (a small test engine hands them channel-first ones): against the channel-first result."""
    api = plugin.kernel_api()
    if api is None:
        print("  (kernels in the channel-last layout: skipped, the library has no kernel interface)")
        return True
    from matanyone_e_trt.plugin import ChannelGateParams, GatesParams, Strides
    stream = torch.cuda.Stream()
    ok = True

    def run(function, *args) -> None:
        torch.cuda.synchronize()
        status = function(*args, stream.cuda_stream)
        stream.synchronize()
        if status != 0:
            raise RuntimeError(f"kernel returned {status}")

    for c, hw in ((256, (68, 120)), (13, (7, 9))):
        h, w = hw
        linear, last = Strides(1, h * w), Strides((c + 7) // 8 * 8, 1)
        # the recurrent update
        inputs = {k: v.to(device) for k, v in _gates_inputs(c, hw, True).items()}
        params = GatesParams(c=c, h=h, w=w, values_half=1)
        results = []
        for packed in (False, True):
            values = _channels_last(inputs["values"]) if packed else inputs["values"].contiguous()
            out = torch.zeros(c, h, w, device=device)
            half = torch.zeros((h, w, last.pixel) if packed else (c, h, w), dtype=torch.float16, device=device)
            vs = Strides((3 * c + 7) // 8 * 8, 1) if packed else Strides(1, h * w)
            run(api["gates"], ctypes.byref(params), values.data_ptr(), ctypes.byref(vs), inputs["state"].data_ptr(),
                out.data_ptr(), half.data_ptr(), ctypes.byref(last if packed else linear))
            results.append((out, half[..., :c].permute(2, 0, 1) if packed else half))
        same = bool(torch.equal(results[0][0], results[1][0]) and torch.equal(results[0][1], results[1][1]))
        ok &= same
        print(f"  recurrent update, {c} ch, {h}x{w}: channel-last and channel-first "
              + ("identical" if same else "DIFFER  <-- FAIL"))
        # the channel attention
        inputs = {k: v.to(device) for k, v in _channel_gate_inputs(c, hw, True).items()}
        params = ChannelGateParams(c=c, h=h, w=w, half=1, relu=1, taps=3)
        for i, tap in enumerate((0.3, -0.7, 0.5)):
            params.weight[i] = tap
        workspace = torch.zeros(api["channel_gate_workspace"](ctypes.byref(params)), dtype=torch.uint8, device=device)
        results = []
        #          x, r, out, relu(out) channel-last?
        for layout in ((False, False, False, False), (True, True, True, True), (True, False, False, True)):
            x, r = ((_channels_last(inputs[k]) if packed else inputs[k].contiguous())
                    for k, packed in zip(("x", "r"), layout))
            outs = [torch.zeros((h, w, last.pixel) if packed else (1, c, h, w), dtype=torch.float16, device=device)
                    for packed in layout[2:]]
            sx, sr, so, sor = ((last if packed else linear) for packed in layout)
            run(api["channel_gate"], ctypes.byref(params), x.data_ptr(), ctypes.byref(sx), r.data_ptr(), ctypes.byref(sr),
                outs[0].data_ptr(), ctypes.byref(so), outs[1].data_ptr(), ctypes.byref(sor), None, workspace.data_ptr())
            results.append([o[..., :c].permute(2, 0, 1)[None] if packed else o for o, packed in zip(outs, layout[2:])])
        expected = _channel_gate_expected(inputs["x"], inputs["r"], torch.tensor([0.3, -0.7, 0.5], device=device))
        error = float(((results[1][0].double() - expected).abs() / expected.abs().clamp(min=1)).max())
        same = all(bool(torch.equal(results[0][i], other[i])) for other in results[1:] for i in range(2))
        good = same and error < 5e-4 and bool(torch.equal(results[1][1], results[1][0].clamp(min=0)))
        ok &= good
        # ... and with the shortcut and the results as tokens, as inside the object transformer
        tokens = Strides(c, 1)
        params.r_tokens, params.out_tokens = 1, 1
        x, r = _channels_last(inputs["x"]), tokens_of(inputs["r"]).contiguous()
        outs = [torch.zeros(1, h * w, c, dtype=torch.float16, device=device) for _ in range(2)]
        run(api["channel_gate"], ctypes.byref(params), x.data_ptr(), ctypes.byref(last), r.data_ptr(), ctypes.byref(tokens),
            outs[0].data_ptr(), ctypes.byref(tokens), outs[1].data_ptr(), ctypes.byref(tokens), None, workspace.data_ptr())
        same = same and all(bool(torch.equal(results[0][i], map_of(outs[i], hw))) for i in range(2))
        # ... and with the prediction: the same maps, and the same logits from every layout
        params.pred, params.pred_bias = 1, 0.25
        weights = torch.randn(c, generator=torch.Generator().manual_seed(9))
        for i in range(c):
            params.pred_weight[i] = float(weights[i])
        logits = []
        for packed in (True, False):
            if packed:
                params.r_tokens, params.out_tokens = 1, 1
                fed = (_channels_last(inputs["x"]), last, tokens_of(inputs["r"]).contiguous(), tokens, tokens)
            else:
                params.r_tokens, params.out_tokens = 0, 0
                fed = (inputs["x"].contiguous(), linear, inputs["r"].contiguous(), linear, linear)
            outs = [torch.zeros((1, h * w, c) if packed else (1, c, h, w), dtype=torch.float16, device=device)
                    for _ in range(2)]
            logits.append(torch.zeros(h * w, device=device))
            run(api["channel_gate"], ctypes.byref(params), fed[0].data_ptr(), ctypes.byref(fed[1]), fed[2].data_ptr(),
                ctypes.byref(fed[3]), outs[0].data_ptr(), ctypes.byref(fed[4]), outs[1].data_ptr(), ctypes.byref(fed[4]),
                logits[-1].data_ptr(), workspace.data_ptr())
            same = same and all(bool(torch.equal(results[0][i], map_of(outs[i], hw) if packed else outs[i]))
                                for i in range(2))
        stored = results[0][0].double().clamp(min=0)  # relu of the output as stored
        wanted = (stored[0] * weights.to(device).double().reshape(-1, 1, 1)).sum(dim=0).flatten() + 0.25
        size = (stored[0] * weights.to(device).double().abs().reshape(-1, 1, 1)).sum(dim=0).flatten().clamp(min=1)
        pred_error = float(((logits[0].double() - wanted).abs() / size).max())
        same = same and bool(torch.equal(logits[0], logits[1]))
        good = good and same and pred_error < 2e-6
        ok &= good
        print(f"  channel attention, {c} ch, {h}x{w}: every mix of layouts and tokens "
              + ("identical" if same else "DIFFERS") + f", max relative error {error:.1e}" + ("" if good else "  <-- FAIL"))
        # tokens to a channel-last map
        from matanyone_e_trt.plugin import TokenMapParams
        token_params = TokenMapParams(c=c, h=h, w=w, half=1, relu=1)
        out = torch.zeros(h, w, last.pixel, dtype=torch.float16, device=device)
        run(api["token_map"], ctypes.byref(token_params), r.data_ptr(), out.data_ptr(), ctypes.byref(last))
        same = bool(torch.equal(out[..., :c].permute(2, 0, 1)[None], torch.relu(inputs["r"]))) and not bool(out[..., c:].any())
        ok &= same
        print(f"  tokens to a channel-last map, {c} ch, {h}x{w}: " + ("identical" if same else "DIFFERS  <-- FAIL"))
    return ok


def _refine_errors(engine, stream, p: RefineParams, null, cases, device, memo: Optional[dict] = None,
                   results: Optional[list] = None):
    """The largest error of a `MaeSparseRefine` engine over `cases` (memory frames, fraction of
    cells refined), and how many of the queries were set aside as top-k ties. `memo` keeps the
    reference results for another run on the same engine, and `results` is given each case's
    output. A wrong count of refined cells comes back as an infinite error."""
    worst, ties, queries = 0.0, 0, 0
    for i, (frames, fraction) in enumerate(cases):
        inputs = make_inputs(p, frames, fraction, seed=i, device=device, null=null)
        if memo is not None and i in memo:
            expected, details = memo[i]
        else:
            details = {}
            expected = reference(p, *[inputs[k] for k in input_names(p)], details=details).float()
            if memo is not None:
                memo[i] = (expected, details)
        with torch.cuda.stream(stream):
            if p.last_packed:  # the engine takes it channels-last, the reference as it is (rearranged on
                # the engine's stream: on another one the copy could still be under way when the engine reads)
                inputs = dict(inputs, last=_channels_last(inputs["last"])[None].contiguous())
            out = engine(stream, inputs)
            got, count = out["fine"], out["count"].clone()
            if results is not None:
                results.append(got.clone())
        stream.synchronize()
        if int(count.item()) != int((inputs["uncert"].float() > p.tau).sum()):
            worst = float("inf")
        error = (got.float() - expected).abs().amax(dim=1).flatten()  # per cell
        if "cells" in details:
            # A cell whose 30th and 31st best matches are tied to within rounding error can
            # pick either; judge those apart.
            tied = details["cells"][details["gap"] < TIE_GAP]
            error[tied] = 0
            ties += int(tied.numel())
            queries += int(details["cells"].numel())
        worst = max(worst, float(error.max()))
    return worst, ties, queries


def run_checks(device="cuda") -> bool:
    trt = import_tensorrt()
    plugin.load(trt)
    runtime = trt.Runtime(get_logger())
    stream = torch.cuda.Stream()
    half = dict(q_half=1, mem_half=1, value_half=1)
    grids = {"1080p 34x60 -> 68x120": step_params(68, 120, 2, 2, 1),
             "720p 23x40 -> 45x80 (odd)": step_params(45, 80, 2, 2, 1),
             "3 levels, 9x15 -> 17x30": step_params(34, 59, 4, 4, 2),
             "3 levels, 17x30 -> 34x59": step_params(34, 59, 4, 2, 1)}
    variants = {"FP32": {}, "FP16 storage": half, "FP16 storage and affinity": dict(half, affinity_half=1),
                "FP16 storage and output": dict(half, fine_half=1),
                "FP16 throughout, minus last": dict(half, affinity_half=1, coarse_half=1, fine_half=1, uncert_half=1,
                                                    feat0_half=1, subtract=1, last_half=1),
                "FP16 throughout, readout": dict(half, affinity_half=1, coarse_half=1, fine_half=1, uncert_half=1,
                                                 feat0_half=1),
                "FP16 storage, no null location": dict(half, null=0), "FP32, 3 null locations": dict(null=3),
                "FP16 storage, minus last (FP16)": dict(half, subtract=1, last_half=1),
                "FP16 storage, minus channels-last last": dict(half, subtract=1, last_half=1, last_packed=1),
                "FP16 storage, selection before its sigmoid": dict(half, sel_logits=1),
                "FP32, selection before its sigmoid": dict(sel_logits=1),
                "FP16 throughout, channels-last last": dict(half, affinity_half=1, coarse_half=1, fine_half=1,
                                                            uncert_half=1, feat0_half=1, subtract=1, last_half=1,
                                                            last_packed=1, coarse_scaled=1),
                "FP32, minus last (FP32)": dict(subtract=1),
                # the readout before the affinity's factors (steps from the coarsest grid only)
                "FP32, unscaled readout": dict(coarse_scaled=1),
                "FP16 throughout, unscaled, minus last": dict(half, affinity_half=1, coarse_half=1, fine_half=1,
                                                              uncert_half=1, feat0_half=1, subtract=1, last_half=1,
                                                              coarse_scaled=1),
                "FP16 throughout, unscaled readout": dict(half, affinity_half=1, coarse_half=1, fine_half=1,
                                                          uncert_half=1, feat0_half=1, coarse_scaled=1)}
    cases = [(5, 0.12), (5, 1.0), (5, 0.0), (2, 0.3), (1, 0.12)]  # (memory frames, fraction of cells refined)
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for g_name, base in grids.items():
            for v_name, flags in variants.items():
                flags = dict(flags)
                null = flags.pop("null", None)  # a tensor size
                if flags.get("coarse_scaled") and base.rq != 1:
                    continue
                p = replace(base, **flags)
                path = Path(tmp) / "refine.engine"
                build_engine(p, path, null)
                engine = Engine(trt, runtime, path, torch.device(device))
                worst, ties, queries = _refine_errors(engine, stream, p, null, cases, device)
                # FP16 output: half an ulp at the largest magnitudes; FP32 output: accumulation order only.
                tol = 4e-3 if p.fine_half else 2e-4
                good = worst < tol and ties <= max(2, queries // 100)
                ok &= good
                print(f"  {g_name:28s} {v_name:37s} max abs error {worst:.1e} ({ties} of {queries} queries "
                      f"skipped as top-k ties)" + ("" if good else "  <-- FAIL"))
                del engine

        # The matching kernel sizes its blocks for the device (how many warps its shared memory
        # holds pools for), cuts each frame's work for the device's SMs (groups of queries x
        # ranges of candidates) and uses the tensor-core instruction the device has. Other devices
        # take other paths through it than this one, so the test asks for a few: block sizes from
        # one warp to the most there can be, work cut for few, many and an odd number of SMs,
        # and the instruction of the RTX 20 series. Whatever the path, the result has to be the same
        # bit for bit (and the same again when the layer is run a second time): a query's matches
        # are put in an order of their own before they are summed.
        api = plugin.kernel_api()
        if api is not None:
            shapes = [(1, 0, 0), (2, 0, 0), (5, 0, 0), (8, 0, 0), (12, 0, 0), (0, 4, 0), (0, 16, 0), (0, 200, 0), (3, 7, 0),
                      (0, 0, 8), (3, 7, 8)]
            for v_name, flags in (("FP16 keys", half), ("FP32 keys", {})):
                p = replace(grids["1080p 34x60 -> 68x120"], **flags)
                path = Path(tmp) / "refine.engine"
                build_engine(p, path)
                engine = Engine(trt, runtime, path, torch.device(device))
                memo: dict = {}
                first: list = []
                _refine_errors(engine, stream, p, None, cases, device, memo, first)  # its own cut
                try:
                    for warps, sms, terms in [(0, 0, 0)] + shapes:
                        api["refine_tuning"](warps, sms, terms)
                        results: list = []
                        worst, ties, queries = _refine_errors(engine, stream, p, None, cases, device, memo, results)
                        differing = sum(int((a != b).any(dim=1).sum()) for a, b in zip(first, results))
                        good = worst < 2e-4 and ties <= max(2, queries // 100) and differing == 0
                        ok &= good
                        shape = (f"{warps or 'own'} warps per block, work cut for {sms or 'its own'} SMs"
                                 + (", 8-term products" if terms == 8 else ""))
                        print(f"  {'1080p, ' + v_name:28s} {shape:60s} max abs error {worst:.1e}, "
                              + ("the same bits as the first run" if differing == 0 else
                                 f"{differing} cells differ from the first run") + ("" if good else "  <-- FAIL"))
                finally:
                    api["refine_tuning"](0, 0, 0)
                del engine
    return ok


def run_timing(device="cuda", iters: int = 200) -> None:
    trt = import_tensorrt()
    plugin.load(trt)
    runtime = trt.Runtime(get_logger())
    stream = torch.cuda.Stream()
    p = step_params(68, 120, 2, 2, 1, q_half=1, mem_half=1, value_half=1)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "refine.engine"
        build_engine(p, path)
        engine = Engine(trt, runtime, path, torch.device(device))
        for fraction in (0.0, 0.05, 0.115, 0.19, 0.5, 1.0):
            inputs = make_inputs(p, 5, fraction, seed=1, device=device)
            with torch.cuda.stream(stream):
                for _ in range(20):
                    engine(stream, inputs)
                stream.synchronize()
                t0 = time.perf_counter()
                for _ in range(iters):
                    engine(stream, inputs)
                stream.synchronize()
            ms = (time.perf_counter() - t0) / iters * 1e3
            queries = int((inputs["uncert"] > p.tau).sum()) * p.r * p.r
            print(f"  1080p, {fraction:5.1%} of coarse cells refined ({queries:5d} queries x 6120 memory locations): {ms:.3f} ms")
        del engine


# ---- MaeCoarseAffinity -------------------------------------------------------------------------
COARSE_L1 = 4e-3  # error of a row of the affinity against double precision, summed over its locations


def coarse_inputs(h: int, w: int, s: int, frames: int, seed: int = 1, spread: float = 0.3, valid=None,
                  device="cuda") -> Dict[str, torch.Tensor]:
    """Key and selection of a frame on an h x w grid and a coarsest memory table for `frames`
    frames whose keys lie near the pooled keys of random query cells (`spread` apart), so that
    every query has good matches. `valid` [frames * cells] marks the locations that hold data
    (default: all of them)."""
    g = torch.Generator(device=device).manual_seed(seed)
    cells = ceil_div(h, s) * ceil_div(w, s)
    locations = ceil_div(frames * cells + 1, 8) * 8  # as `Geometry.mem_rows`
    key = torch.randn(1, 64, h, w, generator=g, device=device).half()
    selection = (0.05 + 0.9 * torch.rand(1, 64, h, w, generator=g, device=device)).half()
    pooled = F.avg_pool2d(key.float(), s, s, ceil_mode=True, count_include_pad=False).flatten(2)[0]
    source = torch.randint(0, cells, (locations,), generator=g, device=device)
    mem = pooled[:, source] + spread * torch.randn(64, locations, generator=g, device=device)
    shrinkage = 1 + 3 * torch.rand(1, locations, generator=g, device=device)
    flag = torch.zeros(1, locations, device=device)
    flag[:, frames * cells:] = 1
    if valid is not None:
        flag[:, :frames * cells] = (~valid).float()
    return {"key": key, "selection": selection, "table": torch.cat([mem, shrinkage, flag]).half()}


class CoarseKernels:
    """`MaeCoarseAffinity`'s kernels on given tensors, through the library's test interface."""

    def __init__(self, api, inputs: Dict[str, torch.Tensor], s: int, frames: int, exact: bool,
                 sel_logits: bool = False):
        self.api, self.s = api, s
        self.inputs = {k: v.contiguous() for k, v in inputs.items()}
        key, table = self.inputs["key"], self.inputs["table"]
        _, ck, h, w = key.shape
        self.cells, self.locations = ceil_div(h, s) * ceil_div(w, s), table.shape[1]
        self.params = plugin.CoarseParams(h, w, s, frames, ck, int(exact), int(key.dtype == torch.float16),
                                          self.locations, ops.INVALID_PENALTY, int(sel_logits))
        size = api["coarse_affinity_workspace"](ctypes.byref(self.params))
        if size == 0:
            raise ValueError("MaeCoarseAffinity does not support these sizes")
        self.workspace = torch.zeros(size, dtype=torch.uint8, device=key.device)
        self.weights = torch.empty(self.cells, self.locations, dtype=torch.float16, device=key.device)
        self.factors = torch.empty(self.cells, device=key.device)
        self.tensors = plugin.CoarseTensors(key.data_ptr(), self.inputs["selection"].data_ptr(), table.data_ptr(),
                                            self.weights.data_ptr(), self.factors.data_ptr())
        torch.cuda.synchronize(key.device)  # the kernels run on another stream than the one that filled these

    def run(self, stream, times: int = 1) -> None:
        with torch.cuda.stream(stream):
            for _ in range(times):
                status = self.api["coarse_affinity"](ctypes.byref(self.params), ctypes.byref(self.tensors),
                                                     self.workspace.data_ptr(), stream.cuda_stream)
                if status:
                    raise RuntimeError(f"MaeCoarseAffinity's kernels returned {status}")
            stream.synchronize()

    def clear(self) -> None:
        for tensor in (self.weights, self.factors):
            tensor.fill_(float("nan"))
        torch.cuda.synchronize(self.weights.device)


def _coarse_errors(weights, factors, inputs: Dict[str, torch.Tensor], s: int, sel_logits: bool = False):
    """A result of `MaeCoarseAffinity` against the affinity in double precision: the largest L1
    error of a row, the largest sum of a row of weights, the smallest of the rows' largest
    weights (leaving out rows that were scaled down to limit their sum), and whether everything
    is finite."""
    expected = torch.softmax(plugin.coarse_similarity(inputs["key"], inputs["selection"], inputs["table"], s,
                                                      sel_logits=sel_logits), dim=1)
    w, f = weights.double(), factors.double()
    sound = bool(torch.isfinite(w).all() and torch.isfinite(f).all())
    sums, peaks = w.sum(dim=1), w.amax(dim=1)
    free = sums < 64  # a row with a larger sum may have been halved to stay below 256
    return (float((w * f[:, None] - expected).abs().sum(dim=1).max()), float(sums.max()),
            float(peaks[free].min()) if bool(free.any()) else float("inf"), sound)


class CoarseNet(nn.Module):
    """`MaeCoarseAffinity` alone."""

    def __init__(self, hw, s: int, frames: int, locations: int, exact: bool, q_half: bool, sel_logits: bool = False):
        super().__init__()
        self.op = CoarseAffinity(hw, s, frames, 64, locations, exact, q_half, sel_logits)

    def forward(self, key, selection, table):
        return self.op(key, selection, table)


def run_coarse_checks(device="cuda") -> bool:
    api = plugin.kernel_api()
    if api is None:
        print("  the library's test interface is not available  <-- FAIL")
        return False
    stream = torch.cuda.Stream()
    ok = True

    def check(label: str, inputs, s: int, frames: int, peak: bool = True, sel_logits: bool = False, **tune) -> None:
        """Both precisions of the layer on `inputs`; with `tune`, once more launched that way.
        `sel_logits`: the inputs hold the selection before its sigmoid.
        `peak`: also require that no row is stored far below the scale it is meant to have (its
        reference then was above its best similarity, where the weights lose digits)."""
        nonlocal ok
        for exact in (False, True):
            for how in ({}, *([tune] if tune else [])):
                kernels = CoarseKernels(api, inputs, s, frames, exact, sel_logits)
                kernels.clear()
                api["coarse_tuning"](how.get("sms", 0), how.get("tiles", 0), 0, how.get("step", 0), 0)
                try:
                    kernels.run(stream)
                finally:
                    api["coarse_tuning"](0, 0, 0, 0, 0)
                l1, total, lowest, sound = _coarse_errors(kernels.weights, kernels.factors, kernels.inputs, s, sel_logits)
                good = sound and l1 <= COARSE_L1 and total <= 256 * 1.001 and (not peak or lowest >= math.exp(-1) / 16)
                ok &= good
                name = label + (", exact" if exact else "") + "".join(f", {k} {v}" for k, v in how.items())
                low = f", smallest row peak {lowest:.3f}" if math.isfinite(lowest) else ""
                print(f"  {name:58s} row L1 error {l1:.1e}, largest row sum {total:5.1f}{low}" + ("" if good else "  <-- FAIL"))

    # Ordinary data: the sizes of the pipeline's resolutions, odd grids with clipped pooling
    # windows, few queries. `step 1` takes the rows' references over every memory location.
    for h, w, s, frames in ((68, 120, 2, 5), (45, 80, 2, 5), (64, 64, 2, 5), (135, 240, 4, 5), (17, 23, 2, 3), (8, 8, 2, 2),
                            (5, 7, 1, 1)):
        check(f"{h}x{w} / {s}, {frames} frames", coarse_inputs(h, w, s, frames, device=device), s, frames, step=1)
    # Rows whose best location is far better than any that the reference looks at: the parts
    # of a row that are stored scaled down by a power of two, and their repair.
    inputs = coarse_inputs(68, 120, 2, 5, spread=3.0, device=device)
    cells, w0 = 34 * 60, 60
    location = torch.arange(inputs["table"].shape[1], device=device)
    y, x = (location % cells) // w0, (location % cells) % w0
    unsampled = ((x + 2 * y) % 4 != 0) & (location < 5 * cells)
    g = torch.Generator(device=device).manual_seed(3)
    spots = location[unsampled][torch.randperm(int(unsampled.sum()), generator=g, device=device)[:cells]]
    inputs["table"][:64, spots] = F.avg_pool2d(inputs["key"].float(), 2).flatten(2)[0].half()  # an exact match per query
    check("exact matches off the sampled locations", inputs, 2, 5, tiles=4)
    # Every location matches every query equally: the largest row sums there can be.
    inputs = {"key": torch.full((1, 64, 68, 120), 0.5, device=device).half(),
              "selection": torch.full((1, 64, 68, 120), 0.5, device=device).half(),
              "table": torch.cat([torch.full((64, 10208), 0.5, device=device), torch.full((1, 10208), 2.0, device=device),
                                  torch.zeros(1, 10208, device=device)]).half()}
    check("all locations equal", inputs, 2, 5)
    # One frame of memory, as at the start of a video; then data only where no reference looks.
    first = torch.arange(5 * cells, device=device) < cells
    check("one frame of memory", coarse_inputs(68, 120, 2, 5, valid=first, device=device), 2, 5)
    check("no sampled location holds data", coarse_inputs(68, 120, 2, 5, valid=unsampled[:5 * cells], device=device), 2, 5,
          peak=False)
    # FP32 queries, and the work cut for other numbers of SMs than this device's.
    inputs = coarse_inputs(45, 80, 2, 5, device=device)
    check("FP32 key and selection", {k: v.float() if k != "table" else v for k, v in inputs.items()}, 2, 5)
    # The selection as the encoder hands it over: before its sigmoid, which the layer takes.
    logits = dict(inputs, selection=torch.logit(inputs["selection"].float()).half())
    check("selection before its sigmoid", logits, 2, 5, sel_logits=True)
    check("the same, FP32", {k: v.float() if k != "table" else v for k, v in logits.items()}, 2, 5, sel_logits=True)
    for sms in (1, 7, 46, 128, 170):
        check("45x80 / 2, 5 frames", inputs, 2, 5, sms=sms)

    # The layer in an engine gives what its kernels give.
    trt = import_tensorrt()
    plugin.load(trt)
    runtime = trt.Runtime(get_logger())
    outputs = {"weights": torch.float16, "factors": torch.float32}
    with tempfile.TemporaryDirectory() as tmp:
        for (h, w, s, frames), exact, q_half, sel_logits in (((45, 80, 2, 5), False, True, False),
                                                             ((17, 23, 2, 3), True, False, False),
                                                             ((45, 80, 2, 5), False, True, True)):
            inputs = coarse_inputs(h, w, s, frames, device=device)
            if not q_half:
                inputs = {k: v.float() if k != "table" else v for k, v in inputs.items()}
            if sel_logits:
                inputs["selection"] = torch.logit(inputs["selection"].float()).to(inputs["selection"].dtype)
            path = Path(tmp) / "coarse.engine"
            build_network(CoarseNet((h, w), s, frames, inputs["table"].shape[1], exact, q_half, sel_logits),
                          {k: v.float().cpu() for k, v in inputs.items()}, outputs,
                          {k: v.dtype for k, v in inputs.items()}, path)
            engine = Engine(trt, runtime, path, torch.device(device))
            with torch.cuda.stream(stream):
                out = {k: v.clone() for k, v in engine(stream, inputs).items()}
            stream.synchronize()
            kernels = CoarseKernels(api, inputs, s, frames, exact, sel_logits)
            kernels.run(stream)
            same = all(torch.equal(out[name].flatten(), tensor.flatten()) for name, tensor in
                       (("weights", kernels.weights), ("factors", kernels.factors)))
            ok &= same
            name = (f"engine, {h}x{w} / {s}, {'FP16' if q_half else 'FP32'} queries" + (", exact" if exact else "")
                    + (", selection before its sigmoid" if sel_logits else ""))
            print(f"  {name:58s} " + ("identical to the kernels" if same else "DIFFERS  <-- FAIL"))
            del engine
    return ok


def run_coarse_timing(device="cuda", batches: int = 30) -> None:
    api = plugin.kernel_api()
    if api is None:
        return
    stream = torch.cuda.Stream()
    sizes = (("1280x720", 45, 80, 2), ("1024x1024", 64, 64, 2), ("1920x1080", 68, 120, 2), ("2560x1440", 90, 160, 2),
             ("3840x2160", 135, 240, 4))
    for name, h, w, s in sizes:
        inputs = coarse_inputs(h, w, s, 5, device=device)
        times = []
        for exact in (False, True):
            kernels = CoarseKernels(api, inputs, s, 5, exact)
            kernels.run(stream, 20)
            best = float("inf")
            for _ in range(batches):  # the fastest of short batches: other programs take turns on the GPU
                t0 = time.perf_counter()
                kernels.run(stream, 5)
                best = min(best, (time.perf_counter() - t0) / 5 * 1e3)
            times.append(best)
        print(f"  low-resolution matching for {name} ({kernels.cells} queries x {kernels.locations} memory locations): "
              f"{times[0]:.3f} ms, exact {times[1]:.3f} ms")


# ---- the uncertainty head ----------------------------------------------------------------------
UNCERTAINTY_ERROR = 2.5e-3  # of the map, against FP32 arithmetic (measured: up to 8e-4)


def uncertainty_case(fh: int, fw: int, s: int, scaled: bool, subtract: bool, cv: int = 256, seed: int = 0):
    """A random head of the model's size and inputs for the level with step `s` of an fh x fw
    grid, as the engine stores them (on the CPU): (weights, inputs)."""
    g = torch.Generator().manual_seed(seed)
    h, w = ceil_div(fh, s), ceil_div(fw, s)
    r = lambda *shape, scale=1.0: torch.randn(*shape, generator=g) * scale
    head = plugin.UncertaintyWeights(w1=r(64, cv, scale=0.08), shift=r(64, scale=0.5), wm=r(64), w2=r(32, 64, 3, 3, scale=0.05),
                                     b2=r(32, scale=0.3), w3=r(32, 3, 3, scale=0.1), b3=r(1).reshape(()))
    inputs = {"value": r(cv, h * w).half()}
    if scaled:
        inputs["factors"] = torch.rand(h * w, generator=g) + 0.5
        inputs["value"] = (inputs["value"].float() / inputs["factors"][None]).half()
    if subtract:
        inputs["last"] = r(1, cv, h, w).half()
    inputs.update(cur=r(1, 64, fh, fw).half(), prev=r(1, 64, fh, fw).half(), mask=torch.rand(1, 1, h, w, generator=g).half())
    return head, inputs


def _uncertainty_expected(head, inputs: Dict[str, torch.Tensor], s: int) -> torch.Tensor:
    """The map in double precision, [h, w]."""
    head = plugin.UncertaintyWeights(*(t.double().cpu() for t in head))
    given = {k: v.double().cpu() for k, v in inputs.items()}
    return plugin.uncertainty_reference(head, given["value"], given["cur"], given["prev"], given["mask"], s,
                                        given.get("factors"), given.get("last"))[0, 0]


class UncertaintyKernels:
    """`MaeUncertainty`'s kernels on given tensors, through the library's test interface.
    `offset`: bytes past a multiple of 32 at which the weights lie, `shift`: the same for the
    value, the previous value and the two frames' terms."""

    def __init__(self, api, head, inputs: Dict[str, torch.Tensor], s: int, out_half: bool = False, offset: int = 0,
                 shift: int = 0, device="cuda"):
        self.api = api
        fh, fw = inputs["cur"].shape[-2:]
        h, w = ceil_div(fh, s), ceil_div(fw, s)
        self.params = plugin.UncertaintyParams(h, w, fh, fw, s, head.w1.shape[1], head.w1.shape[0], head.w2.shape[0],
                                               int("factors" in inputs), int("last" in inputs), int(out_half))
        size = api["uncertainty_workspace"](ctypes.byref(self.params))
        packed = plugin.pack_uncertainty_weights(head)
        if size == 0 or packed.numel() != api["uncertainty_weights"](ctypes.byref(self.params)):
            raise ValueError("MaeUncertainty does not support these sizes")

        def place(tensor: torch.Tensor, by: int) -> torch.Tensor:
            flat = tensor.reshape(-1)
            holder = torch.zeros(flat.numel() + 64, dtype=flat.dtype, device=device)
            start = ((32 - holder.data_ptr() % 32) % 32 + by) // flat.element_size()
            holder[start:start + flat.numel()] = flat.to(device)
            return holder[start:start + flat.numel()]

        self.held = {k: place(v, shift if k in ("value", "last", "cur", "prev") else 0) for k, v in inputs.items()}
        self.weights = place(packed, offset)
        # Scratch memory full of NaNs, at an address that is no multiple of 128 bytes.
        self.workspace = torch.full((size + 64,), 0xFF, dtype=torch.uint8, device=device)[8:]
        self.out = torch.full((h, w), float("nan"), dtype=torch.float16 if out_half else torch.float32, device=device)
        pointer = lambda name: self.held[name].data_ptr() if name in self.held else None
        self.tensors = plugin.UncertaintyTensors(*(pointer(name) for name in ("value", "factors", "last", "cur", "prev", "mask")),
                                                 self.weights.data_ptr(), self.out.data_ptr())
        torch.cuda.synchronize(device)  # the kernels run on another stream than the one that filled these

    def launch(self, stream) -> None:
        status = self.api["uncertainty"](ctypes.byref(self.params), ctypes.byref(self.tensors), self.workspace.data_ptr(),
                                         stream.cuda_stream)
        if status:
            raise RuntimeError(f"MaeUncertainty's kernels returned {status}")

    def run(self, stream, times: int = 1) -> None:
        with torch.cuda.stream(stream):
            for _ in range(times):
                self.launch(stream)
            stream.synchronize()


class UncertaintyNet(nn.Module):
    """`MaeUncertainty` alone."""

    def __init__(self, head, hw, s: int, scaled: bool, subtract: bool, out_half: bool):
        super().__init__()
        self.op = plugin.Uncertainty(head, hw, s, scaled, subtract, out_half)
        self.names = ("value",) + (("factors",) if scaled else ()) + (("last",) if subtract else ()) + ("cur", "prev", "mask")

    def forward(self, *tensors):
        return self.op(**dict(zip(self.names, tensors)))


def run_uncertainty_checks(device="cuda") -> bool:
    api = plugin.kernel_api()
    if api is None:
        print("  the library's test interface is not available  <-- FAIL")
        return False
    stream = torch.cuda.Stream()
    ok = True

    def check(label: str, fh: int, fw: int, s: int, scaled: bool, subtract: bool, cv: int = 256, strip: int = 0) -> None:
        """The kernels on a random case: with the result in FP32 and in FP16, and with the weights
        and the maps at addresses that are no multiples of 32 or of 16 bytes. `strip`: with the
        first kernel taking that many times 16 cells at once, instead of what it would choose."""
        nonlocal ok
        head, inputs = uncertainty_case(fh, fw, s, scaled, subtract, cv)
        expected = _uncertainty_expected(head, inputs, s)
        worst = 0.0
        for out_half, offset, shift in ((False, 0, 0), (True, 0, 0), (False, 2, 0), (False, 16, 0), (False, 0, 2), (False, 0, 16)):
            kernels = UncertaintyKernels(api, head, inputs, s, out_half, offset, shift, device)
            api["uncertainty_tuning"](strip << 8)
            try:
                kernels.run(stream)
            finally:
                api["uncertainty_tuning"](0)
            got = kernels.out.double().cpu()
            worst = max(worst, float((got - expected).abs().max()) if bool(torch.isfinite(got).all()) else float("inf"))
        good = worst <= UNCERTAINTY_ERROR
        ok &= good
        h, w = expected.shape
        kind = ("before its factors, " if scaled else "") + ("minus the last value" if subtract else "as given")
        name = f"{label}: {h}x{w} cells, step {s}, value {kind}" + (f", strips of {16 * strip}" if strip else "")
        print(f"  {name:78s} largest error {worst:.1e}" + ("" if good else "  <-- FAIL"))

    # The levels of the pipeline's resolutions; odd grids, whose pooling windows are clipped; steps
    # and sizes that take the slower general paths; the smallest maps; other widths of the value.
    for label, fh, fw, s, scaled, subtract, *cv in (
            ("1920x1080 final", 68, 120, 1, False, False), ("1920x1080 coarse", 68, 120, 2, True, True),
            ("1280x720 final", 45, 80, 1, False, False), ("1280x720 coarse", 45, 80, 2, True, True),
            ("1024x1024 final", 64, 64, 1, False, False), ("1024x1024 coarse", 64, 64, 2, True, True),
            ("2560x1440 final", 90, 160, 1, False, False), ("2560x1440 coarse", 90, 160, 2, True, True),
            ("3840x2160 final", 135, 240, 1, False, False), ("3840x2160 middle", 135, 240, 2, False, True),
            ("3840x2160 coarse", 135, 240, 4, True, True), ("odd grid", 17, 23, 1, False, False),
            ("odd grid", 17, 23, 2, True, True), ("odd grid", 17, 23, 4, False, True), ("30x54", 30, 54, 1, False, False),
            ("30x54", 30, 54, 2, True, True), ("70x40", 70, 40, 8, True, True), ("19x31", 19, 31, 3, True, True),
            ("small", 5, 7, 1, False, False), ("small", 4, 4, 1, False, True), ("one row", 1, 16, 1, True, True),
            ("one column", 16, 1, 1, False, False), ("one column", 33, 1, 2, True, True),
            ("factors only", 68, 120, 2, True, False), ("last value only", 68, 120, 1, False, True),
            ("96 channels", 68, 120, 2, True, True, 96), ("512 channels", 34, 60, 1, False, False, 512)):
        check(label, fh, fw, s, scaled, subtract, *cv)
    # Every width of the first kernel's strips, which it otherwise picks by the size of the map and the GPU.
    for strip in (4, 2, 1):
        check("1920x1080 coarse", 68, 120, 2, True, True, strip=strip)
        check("odd grid", 17, 23, 1, False, False, strip=strip)
        check("3840x2160 coarse", 135, 240, 4, True, True, strip=strip)

    # The layer in an engine gives what its kernels give.
    trt = import_tensorrt()
    plugin.load(trt)
    runtime = trt.Runtime(get_logger())
    with tempfile.TemporaryDirectory() as tmp:
        for (fh, fw, s, scaled, subtract), out_half in (((45, 80, 2, True, True), False), ((45, 80, 1, False, False), False),
                                                         ((17, 23, 2, False, True), True)):
            head, inputs = uncertainty_case(fh, fw, s, scaled, subtract)
            path = Path(tmp) / "uncertainty.engine"
            build_network(UncertaintyNet(head, (fh, fw), s, scaled, subtract, out_half),
                          {k: v.float() for k, v in inputs.items()}, {"uncert": torch.float16 if out_half else torch.float32},
                          {k: v.dtype for k, v in inputs.items()}, path)
            engine = Engine(trt, runtime, path, torch.device(device))
            on_device = {k: v.to(device) for k, v in inputs.items()}
            with torch.cuda.stream(stream):
                out = engine(stream, on_device)["uncert"].clone()
            stream.synchronize()
            kernels = UncertaintyKernels(api, head, inputs, s, out_half, device=device)
            kernels.run(stream)
            same = torch.equal(out.flatten(), kernels.out.flatten())
            ok &= same
            name = f"engine, {ceil_div(fh, s)}x{ceil_div(fw, s)} cells, step {s}" + (", FP16 result" if out_half else "")
            print(f"  {name:78s} " + ("identical to the kernels" if same else "DIFFERS  <-- FAIL"))
            del engine
    return ok


def run_uncertainty_timing(device="cuda", batches: int = 40) -> None:
    api = plugin.kernel_api()
    if api is None:
        return
    stream = torch.cuda.Stream()
    sizes = (("1280x720", 45, 80, (2, 1)), ("1024x1024", 64, 64, (2, 1)), ("1920x1080", 68, 120, (2, 1)),
             ("2560x1440", 90, 160, (2, 1)), ("3840x2160", 135, 240, (4, 2, 1)))
    for name, fh, fw, steps in sizes:
        text = []
        for s in steps:
            head, inputs = uncertainty_case(fh, fw, s, scaled=s == steps[0], subtract=s != 1)
            kernels = UncertaintyKernels(api, head, inputs, s, device=device)
            kernels.run(stream, 20)
            # As engines run them: recorded once and replayed, which costs less per kernel than launching it.
            graph = torch.cuda.CUDAGraph()
            best = float("inf")
            with torch.cuda.stream(stream):
                with torch.cuda.graph(graph, stream=stream):
                    kernels.launch(stream)
                for _ in range(batches):  # the fastest of short batches: other programs take turns on the GPU
                    stream.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(20):
                        graph.replay()
                    stream.synchronize()
                    best = min(best, (time.perf_counter() - t0) / 20 * 1e3)
            del graph
            text.append(f"{kernels.params.h}x{kernels.params.w} cells {best:.3f} ms")
        print(f"  uncertainty head for {name}, replayed as a CUDA graph: " + ", ".join(text))


# ---- the image kernels -------------------------------------------------------------------------
def _compose_cases(device):
    """(name, frame [1, 3, H, W] uint8, matte [H, W] float32) with the matte a view into a larger
    tensor, as in the pipeline, and with values on and beyond both ends of [0, 1]."""
    gen = torch.Generator().manual_seed(0)
    for h, w, pad in ((1088, 1920, 0), (720, 1280, 8), (6, 8, 2)):
        image = torch.randint(0, 256, (1, 3, h, w), generator=gen, dtype=torch.uint8).to(device)
        full = torch.rand((h + 2 * pad, w + 2 * pad), generator=gen) * 1.4 - 0.2
        full[: (h + 2 * pad) // 3] = full[: (h + 2 * pad) // 3].round().clamp(0, 1)  # exactly 0 and 1
        yield f"{w}x{h}" + (f", matte padded by {pad}" if pad else ""), image, full.to(device)[pad:pad + h, pad:pad + w]


def _compose_reference(composer, image: torch.Tensor, alpha: torch.Tensor) -> Dict[str, torch.Tensor]:
    """What `run.Composer` produces (as yuv420p images), in double precision."""
    h, w = alpha.shape
    a = alpha.double().clamp(0, 1)
    composite = image[0].double() * a + composer.background.double() * (1 - a)
    ycc = torch.einsum("oc,chw->ohw", composer.matrix.double().view(3, 3), composite) + composer.offset.double().view(3, 1, 1)
    chroma = F.avg_pool2d(ycc[None, 1:], 2)[0]
    fgr = torch.cat([(ycc[0] + 0.5).floor().flatten(), (chroma + 0.5).floor().flatten()]).clamp(0, 255)
    luma = (a * composer.luma[0] + composer.luma[1] + 0.5).floor()
    pha = torch.cat([luma.flatten(), torch.full((h * w // 2,), 128.0, device=a.device)])
    return {"pha": pha.reshape(h * 3 // 2, w), "fgr": fgr.reshape(h * 3 // 2, w)}


def _as_yuv420p(out, on_device: bool, device) -> Dict[str, torch.Tensor]:
    """A `Composer` result as float64 yuv420p images on the GPU, whichever form it came in."""
    result = {}
    for k in ("pha", "fgr"):
        if on_device:  # NV12: the luma rows, then H / 2 rows of interleaved chroma
            h = out[k].shape[0] * 2 // 3
            half = out[k][h:].reshape(h // 2, -1, 2).permute(2, 0, 1)  # [2, H / 2, W / 2]
            image = torch.cat([out[k][:h].flatten(), half.flatten()]).reshape(out[k].shape)
        else:
            image = torch.from_numpy(out[k]).to(device)
        result[k] = image.double()
    return result


def run_compose_checks(device="cuda") -> bool:
    from matanyone_e_trt.run import Composer
    from matanyone_e_trt.video_io import ColorInfo
    if plugin.image_kernels() is None:
        print("  the library has no image kernels; build it again with `python -m matanyone_e_trt.plugin`")
        return False
    ok = True
    untagged = ColorInfo(0.299, 0.114, False, 2, 2, 2, 0)
    full_range = ColorInfo(0.2126, 0.0722, True, 1, 1, 1, 2)
    for (name, image, alpha), colors in zip(_compose_cases(device), (ColorInfo(), untagged, full_range)):
        outputs = {}
        for mode, native, on_device in (("kernel", True, False), ("kernel on device", True, True),
                                        ("PyTorch ops", False, False), ("PyTorch ops on device", False, True)):
            composer = Composer(alpha.shape[0], alpha.shape[1], device, colors, ring=1, native=native, on_device=on_device)
            out = composer(image, alpha)
            torch.cuda.synchronize()
            outputs[mode] = _as_yuv420p(out, on_device, device)
        reference = _compose_reference(composer, image, alpha)
        report, good = [], True
        for mode, got in outputs.items():
            diff = torch.stack([(got[k] - reference[k]).abs().flatten() for k in ("pha", "fgr")])
            worst, share = float(diff.max()), float((diff > 0).double().mean())
            report.append(f"{mode}: {100 * share:.4f}% off by one" if worst <= 1 else f"{mode}: off by up to {worst:.0f}")
            good &= worst <= 1 and share < 1e-3
        ok &= good
        print(f"  compositing {name:28s} against double precision - " + "; ".join(report) + ("" if good else " <-- FAIL"))
    return ok


def run_yuv_checks(device="cuda") -> bool:
    """Y'CbCr -> RGB: the kernel and the PyTorch operations against FFmpeg's own conversion (PyAV's
    `to_ndarray`, which the official script reads a video with). They have to give its values to
    the bit, for the two layouts frames arrive in (interleaved chroma with padded rows, and
    separate chroma planes) and for the colour descriptions videos come with.

    They are also held against the conversion as the standards define it, in double precision:
    FFmpeg's rounds each of its terms down, so its values may lie up to three levels below that
    and never above. This is the only check where PyAV refuses a description, and everywhere it
    shows that the whole numbers stand for the right matrix.

    (No case is narrower than 16 pixels: PyAV 19.1 converts such frames with another rounding
    than wider ones, and the reader then leaves the conversion to FFmpeg; see `matches_ffmpeg`.)"""
    from matanyone_e_trt.video_io import ColorInfo, YuvToRgb, ffmpeg_rgb
    if plugin.image_kernels() is None:
        return False
    ok = True
    gen = torch.Generator().manual_seed(0)
    cases = (("1920x1088, BT.709, interleaved chroma", 1088, 1920, 0, True, ColorInfo()),
             ("1280x720, untagged, interleaved, padded rows", 720, 1280, 64, True, ColorInfo(0.299, 0.114, False, 2, 2, 2, 0)),
             ("1280x722, BT.709, chroma planes", 722, 1280, 0, False, ColorInfo()),
             ("32x6, BT.709 full range, chroma planes", 6, 32, 0, False, ColorInfo(0.2126, 0.0722, True, 1, 1, 1, 2)),
             ("640x360, untagged yuvj420p, chroma planes", 360, 640, 0, False, ColorInfo(0.299, 0.114, True, 2, 2, 2, 0)),
             ("640x362, BT.2020, interleaved chroma", 362, 640, 0, True, ColorInfo(0.2627, 0.0593, False, 9, 9, 14, 1)),
             ("640x360, SMPTE 240M full range, planes", 360, 640, 0, False, ColorInfo(0.212, 0.087, True, 7, 7, 7, 2)),
             ("640x360, FCC, interleaved, padded rows", 360, 640, 32, True, ColorInfo(0.30, 0.11, False, 4, 4, 4, 1)),
             ("640x360, BT.2020 constant luminance, planes", 360, 640, 0, False, ColorInfo(0.2627, 0.0593, False, 10, 9, 14, 1)))
    for name, h, w, pad, interleaved, colors in cases:
        luma = torch.randint(0, 256, (h, w + pad), generator=gen, dtype=torch.uint8).to(device)[:, :w]
        if interleaved:
            both = torch.randint(0, 256, (h // 2, w + pad), generator=gen, dtype=torch.uint8).to(device)
            both = both[:, :w].unflatten(1, (w // 2, 2))  # [H / 2, W / 2, 2], rows `w + pad` bytes apart
            u, v = both[..., 0], both[..., 1]
        else:
            u, v = torch.randint(0, 256, (2, h // 2, w // 2), generator=gen, dtype=torch.uint8).to(device)
        matrix, offset = colors.to_rgb()
        ycc = torch.cat([luma.double()[None], torch.stack([u, v]).double().repeat_interleave(2, 1).repeat_interleave(2, 2)])
        exact = torch.einsum("oc,chw->ohw", torch.tensor(matrix, device=device), ycc - torch.tensor(offset, device=device).view(3, 1, 1))
        standard = (exact + 0.5).floor().clamp(0, 255)
        theirs = ffmpeg_rgb(luma.cpu().numpy(), u.cpu().numpy(), v.cpu().numpy(), colors.colorspace, colors.color_range,
                            colors.full_range and colors.color_range != 2)
        report, good = [], True
        for mode in ("kernel", "PyTorch ops"):
            convert = YuvToRgb(h, w, colors, device)
            if mode != "kernel":
                convert._kernel = None
            target = torch.empty((3, h, w), dtype=torch.uint8, device=device)
            convert(luma, u, v, target)
            torch.cuda.synchronize()
            below = standard - target.double()
            sound = 0 <= float(below.min()) and float(below.max()) <= 3
            if theirs is None:
                report.append(f"{mode}: at most {below.max():.0f} below the standard's" if sound else
                              f"{mode}: {below.min():.0f} to {below.max():.0f} below the standard's")
                good &= sound
            else:
                wrong = int((target.permute(1, 2, 0).cpu() != torch.from_numpy(theirs)).sum())
                report.append(f"{mode}: FFmpeg's values" if wrong == 0 else f"{mode}: {wrong} values are not FFmpeg's")
                good &= wrong == 0 and sound
        ok &= good
        print(f"  Y'CbCr to RGB {name:44s} - " + "; ".join(report) + (" (FFmpeg refuses these tags)" if theirs is None else "")
              + ("" if good else " <-- FAIL"))
    return ok


def run_unpack_checks(device="cuda") -> bool:
    """Interleaved pixels -> RGB planes: the kernel and the PyTorch operations against indexing."""
    if plugin.image_kernels() is None:
        return False
    ok = True
    gen = torch.Generator().manual_seed(0)
    for name, h, w, pad, bgr in (("1920x1080, B G R", 1080, 1920, 0, True), ("1280x720, R G B, padded rows", 720, 1280, 5, False),
                                 ("7x5, B G R", 5, 7, 0, True)):
        pixels = torch.randint(0, 256, (h, w + pad, 3), generator=gen, dtype=torch.uint8).to(device)[:, :w]
        reference = pixels.permute(2, 0, 1)
        reference = reference.flip(0) if bgr else reference
        report, good = [], True
        for mode, native in (("kernel", True), ("PyTorch ops", False)):
            rgb = torch.zeros((3, h, w), dtype=torch.uint8, device=device)
            plugin.unpack(pixels, rgb, bgr, native=native)
            torch.cuda.synchronize()
            same = bool((rgb == reference).all())
            report.append(f"{mode}: {'identical' if same else 'DIFFERENT'}")
            good &= same
        ok &= good
        print(f"  pixels to RGB planes {name:37s} - " + "; ".join(report) + ("" if good else " <-- FAIL"))
    return ok


def _show_reference(image, alpha, out_hw, channels: int, background, bgr: bool) -> torch.Tensor:
    """What `plugin.show` computes, in double precision: [h, w, C] before rounding to bytes."""
    height, width = image.shape[-2:]
    a = torch.ones((height, width), dtype=torch.float64, device=image.device) if alpha is None else alpha.double().clamp(0, 1)
    colours = image.reshape(3, height, width).double()
    if alpha is not None and background is not None:
        colours = colours * a + torch.tensor(background, dtype=torch.float64, device=image.device).view(3, 1, 1) * (1 - a)
    planes = ([] if channels == 1 else list(colours.flip(0) if bgr else colours)) + ([] if channels == 3 else [a * 255.0])

    def weights(n_out: int, n_in: int) -> torch.Tensor:  # [n_out, n_in]: the share of each input a output covers
        scale = n_in / n_out
        start = torch.arange(n_out, dtype=torch.float64, device=image.device)[:, None] * scale
        cell = torch.arange(n_in, dtype=torch.float64, device=image.device)[None]
        return (torch.minimum(cell + 1, start + scale) - torch.maximum(cell, start)).clamp_(min=0) / scale

    rows, columns = weights(out_hw[0], height), weights(out_hw[1], width)
    return torch.stack([rows @ plane @ columns.T for plane in planes], dim=-1)


def run_show_checks(device="cuda") -> bool:
    """Frame and matte -> pixels for a window, a file or a virtual camera, against double precision."""
    if plugin.image_kernels() is None:
        return False
    ok = True
    gen = torch.Generator().manual_seed(0)
    green = (120, 255, 155)
    cases = (("1920x1088 -> 960x544, over green", 1088, 1920, 0, (544, 960), 3, green, False, True),
             ("1280x720 -> 720x405, over green, B G R", 720, 1280, 8, (405, 720), 3, green, True, True),
             ("1920x1088 -> 480x272, colours and matte", 1088, 1920, 0, (272, 480), 4, None, False, True),
             ("1920x1088 as it is, B G R and matte", 1088, 1920, 0, (1088, 1920), 4, None, True, True),
             ("1920x1088 as it is, over green, B G R", 1088, 1920, 0, (1088, 1920), 3, green, True, True),
             ("1280x720, the matte alone", 720, 1280, 8, (720, 1280), 1, None, False, True),
             ("8x6 -> 5x4, no matte yet", 6, 8, 0, (4, 5), 3, green, False, False))
    for name, h, w, pad, out_hw, channels, background, bgr, with_alpha in cases:
        image = torch.randint(0, 256, (1, 3, h, w), generator=gen, dtype=torch.uint8).to(device)
        full = torch.rand((h + 2 * pad, w + 2 * pad), generator=gen) * 1.4 - 0.2
        full[: (h + 2 * pad) // 3] = full[: (h + 2 * pad) // 3].round().clamp(0, 1)
        alpha = full.to(device)[pad:pad + h, pad:pad + w] if with_alpha else None
        exact = _show_reference(image, alpha, out_hw, channels, background, bgr)
        reference = (exact + 0.5).floor().clamp(0, 255)
        whole = h % out_hw[0] == 0 and w % out_hw[1] == 0  # the PyTorch operations average the same areas
        report, good = [], True
        for mode, native in (("kernel", True), ("PyTorch ops", False)):
            if not native and not whole:
                continue
            out = torch.zeros((*out_hw, channels), dtype=torch.uint8, device=device)
            plugin.show(image, alpha, out, background, bgr, native=native)
            torch.cuda.synchronize()
            diff = (out.double() - reference).abs()
            worst, share = float(diff.max()), float((diff > 0).double().mean())
            report.append(f"{mode}: {100 * share:.4f}% off by one" if worst <= 1 else f"{mode}: off by up to {worst:.0f}")
            good &= worst <= 1 and share < 2e-3
        ok &= good
        print(f"  frame and matte to pixels {name:40s} - " + "; ".join(report) + ("" if good else " <-- FAIL"))
    return ok


def run_show_timing(device="cuda", iters: int = 200) -> None:
    h, w = 1088, 1920
    image = torch.randint(0, 256, (1, 3, h, w), dtype=torch.uint8, device=device)
    alpha = torch.rand((h, w), device=device)
    pixels = torch.randint(0, 256, (h, w, 3), dtype=torch.uint8, device=device)
    rgb = torch.empty((3, h, w), dtype=torch.uint8, device=device)

    def clock(function) -> float:
        for _ in range(10):
            function()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            function()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / iters * 1e3

    for label, native in (("one kernel", True), ("PyTorch ops", False)):
        if native and plugin.image_kernels() is None:
            continue
        print(f"  pixels to RGB planes {w}x{h}, {label}: {clock(lambda: plugin.unpack(pixels, rgb, True, native=native)):.3f} ms")
        for what, out_hw, channels in (("composite at 960x544", (544, 960), 3), ("composite at full size", (h, w), 3),
                                       ("colours and matte at full size", (h, w), 4)):
            out = torch.empty((*out_hw, channels), dtype=torch.uint8, device=device)
            background = (120, 255, 155) if channels == 3 else None
            ms = clock(lambda: plugin.show(image, alpha, out, background, native=native))
            print(f"  frame and matte to pixels {w}x{h}, {what}, {label}: {ms:.3f} ms")


def run_compose_timing(device="cuda", iters: int = 200) -> None:
    from matanyone_e_trt.run import Composer
    from matanyone_e_trt.video_io import ColorInfo, YuvToRgb
    name, image, alpha = next(_compose_cases(device))
    for label, native, on_device in (("one kernel, results stay on the GPU", True, True),
                                     ("one kernel, results copied to the CPU", True, False),
                                     ("PyTorch ops, results copied to the CPU", False, False)):
        if native and plugin.image_kernels() is None:
            continue
        composer = Composer(alpha.shape[0], alpha.shape[1], device, ring=4, native=native, on_device=on_device)
        for _ in range(10):
            composer(image, alpha)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            composer(image, alpha)
        torch.cuda.synchronize()
        print(f"  compositing {name}, {label}: {(time.perf_counter() - t0) / iters * 1e3:.3f} ms")
    h, w = alpha.shape
    luma = torch.randint(0, 256, (h, w), dtype=torch.uint8, device=device)
    chroma = torch.randint(0, 256, (h // 2, w // 2, 2), dtype=torch.uint8, device=device)
    target = torch.empty((3, h, w), dtype=torch.uint8, device=device)
    for label in ("one kernel", "PyTorch ops"):
        convert = YuvToRgb(h, w, ColorInfo(), device)
        if label != "one kernel":
            convert._kernel = None
        for _ in range(10):
            convert(luma, chroma[..., 0], chroma[..., 1], target)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            convert(luma, chroma[..., 0], chroma[..., 1], target)
        torch.cuda.synchronize()
        print(f"  Y'CbCr to RGB {name}, {label}: {(time.perf_counter() - t0) / iters * 1e3:.3f} ms")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-timing", action="store_true")
    args = parser.parse_args()
    print("MaeCoarseAffinity against the affinity in double precision:")
    ok = run_coarse_checks()
    print("MaeUncertainty against the head in double precision:")
    ok &= run_uncertainty_checks()
    print("MaeSparseRefine against the PyTorch reference:")
    ok &= run_checks()
    print("MaeFrameEntry against the PyTorch reference:")
    ok &= run_frame_entry_checks()
    print("MaeAlphaHead against the PyTorch reference:")
    ok &= run_alpha_checks()
    print("MaeSkipUp against the PyTorch reference:")
    ok &= run_skip_up_checks()
    print("MaeBlend against the PyTorch reference:")
    ok &= run_blend_checks()
    print("MaeGates against the PyTorch reference:")
    ok &= run_gates_checks()
    print("MaeChannelGate against the PyTorch reference:")
    ok &= run_channel_gate_checks()
    print("MaeTokenMap against the PyTorch reference:")
    ok &= run_token_map_checks()
    print("MaeTokenLogits against the sums in double precision:")
    ok &= run_token_logits_checks()
    print("MaeSummaryPool against the sums in double precision:")
    ok &= run_summary_pool_checks()
    print("MaeMemoryRows against the tables in double precision:")
    ok &= run_memory_rows_checks()
    print("Kernels on channel-last maps and on tokens:")
    ok &= run_layout_checks()
    print("Image kernels:")
    ok &= run_compose_checks()
    ok &= run_yuv_checks()
    ok &= run_unpack_checks()
    ok &= run_show_checks()
    print("  all cases match" if ok else "  MISMATCH")
    if not args.no_timing:
        print("Time per call:")
        run_coarse_timing()
        run_uncertainty_timing()
        run_timing()
        run_frame_entry_timing()
        run_alpha_timing()
        run_skip_up_timing()
        run_blend_timing()
        run_gates_timing()
        run_channel_gate_timing()
        run_token_logits_timing()
        run_compose_timing()
        run_show_timing()
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
