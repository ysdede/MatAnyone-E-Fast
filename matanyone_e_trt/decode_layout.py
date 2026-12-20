"""Inspect the compiled TensorRT decoder's layout/copy candidates without changing the engine.

    python -m matanyone_e_trt.decode_layout --model work/3840x2160 --json decode-layout.json
    python -m matanyone_e_trt.decode_layout --inspector-json decode.layers.json --profile-json decode.profile.json

The offline path accepts trtexec --exportLayerInfo and --exportProfile JSON. The live path
only deserializes the decoder with EngineInspector, and does not enqueue inference.
"""
import argparse
from collections import Counter
import json
from math import isfinite, prod
from pathlib import Path
import re


DTYPE_BYTES = {
    "int8": 1, "uint8": 1, "fp8": 1, "bool": 1,
    "half": 2, "fp16": 2, "float16": 2, "bf16": 2, "bfloat16": 2,
    "float": 4, "fp32": 4, "float32": 4, "int32": 4, "int64": 8,
}
DEFAULT_START = r"maeskipup|skip[_/.-]?up"
DEFAULT_END = r"maealphahead|alpha[_/.-]?(?:head|op)"


def _tensor_size(tensor):
    """Logical bytes, not storage allocation (vector padding and strides are excluded)."""
    shape = tensor.get("Dimensions")
    if not isinstance(shape, list) or not shape or any(type(x) is not int or x < 0 for x in shape):
        return None
    dtype = str(tensor.get("Datatype", ""))
    if not dtype:
        dtype = str(tensor.get("Format/Datatype", ""))
    words = re.findall(r"\b[a-z][a-z0-9]*\b", dtype.lower())
    sizes = {DTYPE_BYTES[w] for w in words if w in DTYPE_BYTES}
    return prod(shape) * sizes.pop() if len(sizes) == 1 else None


def _format(tensor):
    return tensor.get("Format/Datatype") or " ".join(
        str(tensor[k]) for k in ("Format", "Datatype") if k in tensor
    ) or None


def _is_candidate(name, label):
    return bool(re.search(r"\breformat(?:ting)?\b|\bcopynode\b", name, re.I)
                or label.lower() in {"reformat", "reformatting", "copy", "copynode"})


def _closure(graph, seeds):
    seen = set(seeds)
    pending = list(seeds)
    while pending:
        for node in graph[pending.pop()]:
            if node not in seen:
                seen.add(node)
                pending.append(node)
    return seen


def audit(graph, profile=None, start=DEFAULT_START, end=DEFAULT_END):
    if not isinstance(graph, dict) or not isinstance(graph.get("Layers"), list):
        raise ValueError("expected TensorRT layer-info JSON with a Layers array")
    layers = graph["Layers"]
    if not layers or any(not isinstance(layer, dict) for layer in layers):
        raise ValueError("no detailed layer objects; export with DETAILED profiling verbosity")
    for layer in layers:
        for field in ("Inputs", "Outputs"):
            tensors = layer.get(field, [])
            if not isinstance(tensors, list) or any(not isinstance(tensor, dict) for tensor in tensors):
                raise ValueError(f'invalid layer {field} for {layer.get("Name", "(unnamed)")}')
    names = [str(layer.get("Name", "")) for layer in layers]
    counts = Counter(names)
    parents = [set() for _ in layers]
    children = [set() for _ in layers]
    producer = {}
    for i, layer in enumerate(layers):
        for t in layer.get("Inputs", []):
            name = t.get("Name")
            if name and name in producer:
                j = producer[name]
                parents[i].add(j)
                children[j].add(i)
        for t in layer.get("Outputs", []):
            if t.get("Name"):
                producer[t["Name"]] = i
    labels = [str(layer.get("LayerType", "")) for layer in layers]
    materializations = [i for i, (n, label) in enumerate(zip(names, labels)) if _is_candidate(n, label)]
    anchors = set(range(len(layers))) - set(materializations)
    if not any(layer.get("Inputs") or layer.get("Outputs") for layer in layers):
        raise ValueError("layer tensors are missing; export with DETAILED profiling verbosity")
    starts = [i for i in sorted(anchors) if re.search(start, names[i], re.I)]
    ends = [i for i in sorted(anchors) if re.search(end, names[i], re.I)]
    window = _closure(children, starts) & _closure(parents, ends)

    timings = {}
    if profile is not None:
        if not isinstance(profile, list):
            raise ValueError("expected trtexec profile JSON array")
        profile_counts = Counter(row.get("name") for row in profile if isinstance(row, dict))
        for row in profile:
            if not isinstance(row, dict):
                continue
            name, ms = row.get("name"), row.get("averageMs")
            if (isinstance(name, str) and profile_counts[name] == counts[name] == 1
                    and type(ms) in (int, float) and isfinite(ms) and ms >= 0):
                timings[name] = ms

    candidates = []
    # Names/types identify candidate nodes only; a GPU trace must confirm materialization.
    for i in materializations:
        layer, name, label = layers[i], names[i], labels[i]
        inputs, outputs = layer.get("Inputs", []), layer.get("Outputs", [])
        sizes = [_tensor_size(t) for t in inputs + outputs]
        traffic = sum(sizes) if inputs and outputs and None not in sizes else None
        candidates.append({
            "layer": name,
            "type": label,
            "upstream": [names[j] for j in sorted(parents[i])],
            "downstream": [names[j] for j in sorted(children[i])],
            "in_skip_to_alpha_path": i in window if window else None,
            "input_formats": [_format(t) for t in inputs],
            "output_formats": [_format(t) for t in outputs],
            "logical_read_write_bytes": traffic,
            "trtexec_average_ms": timings.get(name),
        })
    candidates.sort(key=lambda row: (
        row["in_skip_to_alpha_path"] is not True,
        -(row["trtexec_average_ms"] if row["trtexec_average_ms"] is not None else -1),
        -(row["logical_read_write_bytes"] if row["logical_read_write_bytes"] is not None else -1),
    ))
    return {
        "layers": len(layers),
        "skip_layer_matches": [names[i] for i in starts],
        "alpha_layer_matches": [names[i] for i in ends],
        "connected_path_layers": len(window),
        "candidates": candidates,
    }


def _load_decoder(model, engine_dir):
    from matanyone_e_trt.trt_runtime import TrtBackend
    from matanyone_e_trt.trt_utils import import_tensorrt

    trt = import_tensorrt()
    backend = TrtBackend(model, engine_dir, networks=("decode",), cuda_graph=False, int8=False)
    decoder = backend.engines["decode"]
    inspector = decoder.engine.create_engine_inspector()
    inspector.execution_context = decoder.context
    return json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", type=Path, help="converted model directory (FP16 decoder)")
    source.add_argument("--inspector-json", type=Path, help="offline TensorRT engine layer-info export")
    parser.add_argument("--engine-dir", help="override the model's engines directory")
    parser.add_argument("--profile-json", type=Path, help="optional trtexec profile from the exact same engine")
    parser.add_argument("--start", default=DEFAULT_START, help="case-insensitive regex for SkipUp layers")
    parser.add_argument("--end", default=DEFAULT_END, help="case-insensitive regex for AlphaHead layers")
    parser.add_argument("--json", type=Path, help="also write the full audit as JSON")
    args = parser.parse_args()
    if args.engine_dir and not args.model:
        parser.error("--engine-dir requires --model")
    try:
        graph = (json.loads(args.inspector_json.read_text(encoding="utf-8-sig")) if args.inspector_json
                 else _load_decoder(args.model, args.engine_dir))
        profile = json.loads(args.profile_json.read_text(encoding="utf-8-sig")) if args.profile_json else None
        report = audit(graph, profile, args.start, args.end)
    except (OSError, ValueError, re.error) as e:
        parser.error(str(e))

    print(f'{report["layers"]} layers; {len(report["candidates"])} reformat/copy candidates')
    if not report["connected_path_layers"]:
        print("No connected SkipUp-to-AlphaHead path identified; audit covers the whole engine. "
              "Use --start/--end if those names were changed or fused.")
    else:
        print(f'{report["connected_path_layers"]} connected layers between the matched stages.')
    print("Estimates are logical input+output bytes, not measured VRAM traffic.")
    for row in report["candidates"]:
        nbytes = row["logical_read_write_bytes"]
        ms = row["trtexec_average_ms"]
        mark = "path" if row["in_skip_to_alpha_path"] else "all"
        traffic = "unknown" if nbytes is None else f"{nbytes / 2**20:.2f} MiB"
        timing = "" if ms is None else f", {ms:.4f} ms mean (trtexec)"
        print(f'  [{mark}] {row["layer"]}: {traffic}{timing}')
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
