# Usage reference

Everything the tools and the conversion can be told, beyond what the [README](../README.md) shows:
resolutions, build options, the INT8 engines, the plugin library, every command, the Python
interface, limits and troubleshooting. [MEASUREMENTS.md](MEASUREMENTS.md) has the figures and
[HOW_IT_WORKS.md](HOW_IT_WORKS.md) explains what makes the engines fast.

## Resolutions

Engines are built for one frame size. Any size works; these five are the ones measured here:

| Size | Frame the networks work on | Sparse matching grids (coarse to fine) |
|---|---|---|
| 1024x1024 | 1024x1024 | 32x32, 64x64 |
| 1280x720 | 1280x720 | 40x23, 80x45 |
| 1920x1080 | 1920x1088 | 60x34, 120x68 |
| 2560x1440 | 2560x1440 | 80x45, 160x90 |
| 3840x2160 | 3840x2160 | 60x34, 120x68, 240x135 |

```
python -m matanyone_e_trt.convert --width 1920 --height 1080     # or any other size
```

**Why 1920x1080 runs as 1920x1088.** The model works on a grid that is 16 times coarser than the
frame, so both sides of the frame it sees must be multiples of 16, and 1080 is not (1080 / 16 =
67.5). The official code pads such a frame (here with 4 black rows above and 4 below), runs the
model and cuts the matte back. The engines do the same inside: `work/1920x1080` takes 1080-row
frames and returns 1080-row mattes, and the kernels that read the frame leave the padding out
instead of copying the frame into a padded one.

A model folder is named after the size you asked for (`work/<width>x<height>/`). `run`, `image`
and `live` look for the folder that fits their input and convert on first use if it is missing.
Still images of other sizes are scaled into the closest model unless you pass `--exact`.

Frames whose short side is below 720 pixels are matched densely, as in the official code (its
sparse memory propagation starts at 720); the engines for those sizes work, but they were not
tuned or measured here.

## Build options

| Option | Default | What it does |
|---|---|---|
| `--opt-level` | 5 | TensorRT's builder optimisation level. With `--opt-level 3 --strategies auto` a conversion takes minutes instead of hours, and its engines were within half a percent of the default ones in speed, with the same accuracy, at the three sizes compared ([the quick build](MEASUREMENTS.md#quick-build)) |
| `--workspace-gb` | 8 | builder workspace limit |
| `--strategies` | `all` | `all` builds every engine with each of the builder's ways of compiling a network and keeps the fastest measured one; `auto` builds once and keeps the builder's own choice (at level 5, engines up to about 15% slower; at level 3 the builder has one way only, so there is nothing to choose) |
| `--rounds` | 1 | repeat the builds with layer timings measured anew and keep the fastest engines of all rounds |
| `--fresh-timings` | off | time every layer again instead of reusing the timing cache |
| `--improve` | off | let the engines that are already there compete with new ones and keep whichever is faster |
| `--plugin` | `auto` | `on`, `off`, or `auto` (use the plugin library if it is there) |
| `--pipelines` | `video image live` | the tools the model is for. Still images have four networks of their own; without `image` those are not built and the image tool runs on the video networks, a few percent slower per image. `image` alone builds only what still images need |
| `--complete` | off | keep the engines the model folder has and convert only the networks that are missing, for a model that was converted for some of the tools |
| `--int8`, `--int8 encoder` | off | also build INT8 engines: of parts of the mask encoder and the decoder (a few percent faster, no wrong patch in the mattes measured), or of the frame encoder's third stage as well (faster again, but **not stable at high resolution**: at 3840x2160 a small part of the matte comes out wrong in a few frames of the test clip); see [INT8](#int8) |
| `--calibration`, `--calibration-masks` | the official examples | with `--int8`: videos or image folders to calibrate on, and the mask of the subject in the first frame of each |
| `--calibration-frames` | 64 | with `--int8`: the most frames (or recorded calls of a network) to calibrate on |

The builder chooses each layer's implementation by timing it, so other programs using the GPU
during a build cost speed: a tactic that was timed while a browser was drawing can lose to a
slower one, and the timing cache then remembers the wrong answer. For the best engines, build on
an idle GPU with `--fresh-timings --rounds 2`, or improve existing ones later with
`--improve --fresh-timings`.

## INT8

`--int8` builds a second engine of some of the networks, in which TensorRT may run part of the
layers in 8-bit integers. There are two levels, because the networks do not take it equally
well:

```
python -m matanyone_e_trt.convert --width 1920 --height 1080 --int8               # the safe level
python -m matanyone_e_trt.convert --width 1920 --height 1080 --int8 encoder       # the frame encoder as well
python -m matanyone_e_trt.convert --width 1920 --height 1080 --int8 --complete    # add them to a model you have
```

<!-- BEGIN int8_levels -->

| Level | In INT8 | Video, over the five sizes | The mattes |
|:--|:--|:--|:--|
| `--int8` | the fusers of the mask encoder and of the decoder, and the object transformer's convolutions | 3% to 4% faster | no wrong patch at any of the 5 sizes, and still closer to the full-precision model than the official mixed precision is |
| `--int8 encoder` | the third stage of the frame encoder as well | 7% to 9% faster | **not stable at high resolution**: wrongly matted patches at 3840×2160 (see the warning) |

<!-- END int8_levels -->

> [!WARNING]
> **`--int8 encoder` is not stable at high resolutions.** At 3840x2160, four of the 96
> frames of the test clip have a wrongly matted patch of 100 pixels or more, the largest of
> 2,600 pixels, with the engines measured here as with the trial builds before them. Up to
> 2560x1440 nothing of the kind was found, but that is one clip, and which frames go wrong
> changes from one build of the engines to the next. Use this level only where speed matters
> more than every detail, and look at the result on footage of your own first. The default
> engines and plain `--int8` do not show this. "What the encoder level costs" below has the
> details, and [Measurements](MEASUREMENTS.md#int8) what the engines measured here did.

The INT8 engines sit next to the FP16 ones (`decode.int8.engine` beside `decode.engine`), and
`run`, `image` and `live` use the ones a model has. `--fp16` on any of the three goes back to
the FP16 engines, `--fp16-encoder` to the FP16 frame encoder only. Converting a size again
replaces everything its folder holds, so a conversion without `--int8` also removes the INT8
engines of an earlier one. [Measurements](MEASUREMENTS.md) has the figures.

**What the encoder level costs.** An INT8 layer reads its input rounded to 255 steps. The frame
encoder's features decide what belongs to the subject, and rounded they decide a few places
differently. With the trial engines on which the levels were chosen, that showed on the test
clip at 3840x2160 in four of the 96 frames: a fold that is half transparent came out solid, a gap between an arm and the body, which opens in the clip's
last frames, stayed closed, and the blurred end of a moving part came out fainter. The largest
of those patches had 2600 wrong pixels (70 by 80), the others 100 to 1100, where the largest
wrong patch of the official mixed precision was 240 pixels and of the FP16 engines 30. At the
four smaller sizes nothing of the kind happened: the largest wrong patch was 57 pixels, smaller
than the official mixed precision's at each size. The engines built for the measurements
did the same: at 3840x2160 four of the 96 frames again, the largest patch 2,586 pixels, and at
the four smaller sizes 83 pixels at most. One clip is little to go by, though, and another
build of the same engines goes wrong in other frames. Use the
level where speed matters more than every detail (a live preview, a GPU that would otherwise be
too slow), and look at the result on footage of your own first.

**What is in INT8** was chosen by measuring each part of each network on its own, at all five
sizes:

- the mask encoder's fuser, but not its trunk: any part of the trunk in INT8 moves the mattes
  fifty times further than FP16 does;
- the decoder's fuser and the object transformer's convolutions, but not the upsampling blocks
  that draw the matte;
- the same parts of the three networks for still images;
- with `encoder`, the frame encoder's third stage and the heads behind it. Its first two
  stages stay FP16. With the second in INT8 as well a frame takes another 4% less time, and
  from 1920x1080 up a few frames in a hundred then have a wrong patch of 900 to 2700 pixels;
  with the first as well the mattes are further from FP32 than the official mixed precision's
  at two of the five sizes.

Within those parts the builder takes a layer to INT8 only where that is faster on your GPU, and
an INT8 engine that is not at least 1% faster than its FP16 counterpart is not kept. At small
frame sizes that can be all of them but the frame encoder's: at 640x360 the builder finds no
layer of the other networks that is faster in INT8.

**Calibration.** The range of each tensor comes from running the networks on examples: by
default the two clips of the official repository. To calibrate on your own footage, best
footage like the one you will matte:

```
python -m matanyone_e_trt.convert --width 1920 --height 1080 --int8 encoder --calibration clip.mp4 --calibration-masks mask.png
```

The mask is that of the subject in the clip's first frame, as for `run`. The frame encoder is
calibrated on the clip's frames; the other networks on what the official model hands them
while it mattes the clip, which is what takes the mask (without one they are calibrated on
the official examples). `python -m matanyone_e_trt.calibrate --model work/1920x1080 -i ... -m
...` followed by `python -m matanyone_e_trt.build --model work/1920x1080 --int8 encoder` does
the same for a model that exists. In our measurements the choice of footage mattered little:
an encoder calibrated on the measured clip itself was no closer to the official model on it
than one calibrated on a different clip. Calibration takes a few minutes, at 3840x2160 a
quarter of an hour.

## The plugin library

Thirteen TensorRT layers written in CUDA (`plugin/src`) replace the parts of the model that stock
layers do badly, most of all the sparse memory propagation, which refines a data-dependent set
of locations each frame. [How it works](HOW_IT_WORKS.md) lists them.

```
python -m matanyone_e_trt.plugin              # builds plugin/build/mae_trt_plugin.dll (or .so)
python -m matanyone_e_trt.plugin --download   # Windows: fetches the library of the release instead
python -m matanyone_e_trt.plugin_test         # checks every layer against a reference, and times it
```

The build needs TensorRT's headers, which the pip wheels do not include: it looks in
`TENSORRT_INCLUDE_DIR`, `TENSORRT_DIR/include` and the system include folders, and otherwise
downloads the few header files it needs from
[NVIDIA's open-source repository](https://github.com/NVIDIA/TensorRT) (Apache-2.0) into
`plugin/third_party/`. The library does not link against TensorRT. It is compiled for every GPU
generation from the RTX 20 series on and holds the CUDA runtime itself, so it runs without the
CUDA Toolkit installed. That runtime is NVIDIA's: a built library that is passed on carries it
under the [CUDA Toolkit licence](https://docs.nvidia.com/cuda/eula/index.html), which lists it
among the parts that may be redistributed inside an application, and not under this
repository's licence.

**The library of the release.** `--download` fetches `mae_trt_plugin-windows-x64.dll` from this
repository's release to `plugin/build/mae_trt_plugin.dll` and keeps it only if it has the size
and the SHA-256 that `matanyone_e_trt/plugin.py` records (`PREBUILT`), so what runs is the file
that was tested; then it loads it and checks that its kernels are the versions the code
expects. It was built on Windows 11 with the CUDA Toolkit 12.8 and Visual C++ 19.44 against
TensorRT 10.16's headers, with native code for the GTX 16 and RTX 20, 30, 40 and 50 series, and
its TensorRT layers are the compiled code every figure in these pages was measured with. It
needs nothing that PyTorch does not load already (the Visual C++ runtime). There is none for
Linux, and it is for TensorRT 10.16 only: on another platform or release the command says so
and the library has to be built.
A library that is already there is not replaced unless it is the same file or `--force` is
given. `MAE_TRT_PLUGIN_URL` names another place to fetch the file from, a mirror or a `file:`
address of a copy on disk; the check is the same. `--sha256` prints the size and SHA-256 of the
library that is there.

A library built elsewhere works too: put it at `plugin/build/mae_trt_plugin.dll` (Linux:
`.so`), or point the environment variable `MAE_TRT_PLUGIN` at it.

**Without the library** (`convert --plugin off`, or `--plugin auto` when it is missing) the
networks are exported with standard ONNX ops only. Each frame then refines a fixed budget of the
most uncertain cells (half of them by default, `--refine-cap`), which is slower and, on a frame
with more uncertain cells than the budget, not identical to the official behaviour; `validate`
reports whether that ever happened on a clip.
<!-- BEGIN noplugin -->

At 1280x720 the video loop takes 8.96 ms per frame without the library and 6.43 ms with it (39% more; one frame at a time, 9.36 and 6.88 ms; average of 5 warmed runs). The mean difference from the official FP32 model x1000: 0.020 without and 0.017 with.

<!-- END noplugin -->

If you rebuild the library after changing its kernels, build the engines again. A layer whose
scratch memory no longer fits what the engine reserved for it refuses to run rather than compute
something else, and says so.

## Commands

All commands are modules of the `matanyone_e_trt` package; add `--help` for the options.

| Command | What it does |
|---|---|
| `python -m matanyone_e_trt.run -i clip.mp4 -m mask.png` | Matte a video file |
| `python -m matanyone_e_trt.image -i photo.jpg -m mask.png` | Matte still images |
| `python -m matanyone_e_trt.live --camera 0 --show` | Matte a live source |
| `python -m matanyone_e_trt.convert --width W --height H` | Download, export and build for one resolution |
| `python -m matanyone_e_trt.plugin` | Build the plugin library (`--download`: fetch the release's, Windows) |
| `python -m matanyone_e_trt.plugin_test` | Test and time the plugin's layers |
| `python -m matanyone_e_trt.pipeline_test` | Check that the three tools give the same mattes as the plain frame-by-frame loop |
| `python -m matanyone_e_trt.setup` | Only download the official code and checkpoint |
| `python -m matanyone_e_trt.export --width W --height H` | Only export the ONNX graphs |
| `python -m matanyone_e_trt.build --model work/WxH` | Only build the engines (`--only decode`, `--improve`, `--int8`, ...) |
| `python -m matanyone_e_trt.calibrate --model work/WxH` | Only calibrate for the INT8 engines (`-i clip.mp4 -m mask.png` for your own footage) |
| `python -m matanyone_e_trt.reference -i clip.mp4 -m mask.png -o work/ref/clip` | Run the official PyTorch model and record its mattes |
| `python -m matanyone_e_trt.validate -i clip.mp4 -m mask.png --reference work/ref/clip --model work/WxH` | Compare the engines with a recorded reference |
| `python -m matanyone_e_trt.samples --model work/WxH -i clip.mp4 -m mask.png` | Record each network's real inputs and outputs, check the ONNX graphs |
| `python -m matanyone_e_trt.bench --model work/WxH -i clip.mp4 -m mask.png` | Time each engine and the whole loop (`--profile` lists layers) |
| `python -m matanyone_e_trt.testclips` | Make the test clips of the five measured sizes |
| `python -m matanyone_e_trt.timing --sizes 1920x1080` | Time the three runners and the official model, warmed and repeated |
| `python tools/measure.py --sizes 1920x1080` | Every measurement behind the tables below, for a converted size |

## Using it from Python

The runners are thin loops around `MattingPipeline`, which you can drive yourself. Frames and
mattes stay on the GPU:

```python
import torch
from matanyone_e_trt.pipeline import MattingPipeline
from matanyone_e_trt.trt_runtime import TrtBackend

backend = TrtBackend("work/1920x1080")            # a folder written by `convert`
pipeline = MattingPipeline(backend, backend.geo)

# frame: uint8 CUDA tensor [1, 3, height, width] (RGB); mask: [height, width] in 0..1
alpha = pipeline.start(first_frame, first_frame_mask)   # float32 [height, width] on the GPU
for frame in frames:
    alpha = pipeline.step(frame)                  # a view that the next call overwrites
    pipeline.sync()                               # wait for the GPU before using it elsewhere
```

The calls only queue work on `backend.stream`; `sync()` waits for it. A frame or mask you pass
may come straight from your own GPU work: the calls wait for what is queued on your current
stream. To add your own GPU work behind a frame without waiting, queue it inside
`with torch.cuda.stream(backend.stream):`.
`pipeline.matte_image(image, mask)` mattes a still image, and `step(frame, on_matte=...)` calls
you back as soon as the matte exists, before the work that only prepares the next frame.
`TrtBackend(model, networks=TrtBackend.still_networks(model))` loads the engines made for still
images instead of the video ones, for a program that only mattes images.
A model converted with `--int8` is loaded with its INT8 engines (`backend.int8` names them);
`TrtBackend(model, int8=False)` loads the FP16 engines throughout, and `int8="safe"` the FP16
frame encoder with the other INT8 engines.
The engines share their working memory (see [How it works](HOW_IT_WORKS.md)), which is safe for
everything `MattingPipeline` does. If you call an engine yourself on a stream of your own
(`backend(name, _stream=...)`), it must not run while another engine does;
`TrtBackend(model, share_memory=False)` gives every engine its own memory instead.

<a name="gpu-memory"></a>

## Cameras

`live --camera 0` opens OpenCV's device 0 (`--camera 1` the next one, and so on).

- **Size.** With `--width` and `--height` the camera is asked for that size. Without them it
  keeps its own size if engines exist for it; otherwise it is asked for each size that
  engines exist for, the largest first, until it delivers one of them. Only if it delivers
  none of them does the tool convert for the camera's own size, which takes as long as any
  conversion, so it says so first. Opening takes one to five seconds, the longer the more
  sizes had to be tried; giving the size skips the search.
- **A size the camera does not have.** It then delivers another size. The tool never keeps a
  session in which that happened and opens the camera again at the size it answered with: the
  phone used as a webcam stopped delivering after such a request in 7 of 8 tries. Opened this
  way, none of 24 openings failed.
- **Frame rate.** Measured while the camera is opened (half a second), as the rate at which new
  pictures arrive. Drivers report rates they do not keep, or none. `--fps` asks the camera for
  a rate; what it then delivers is measured all the same.
- **Repeated frames.** Some devices hand a picture out more than once when they are read
  faster than their source produces: the phone gave 109 frames per second, of which 60 were
  new. A frame that equals the one before, byte for byte, is not matted again. The last line
  of output counts them.
- **A picture that stands still** (the phone's app in the background, a covered lens, a still
  image) is a stream of repeats: nothing is matted until it moves. The tool says so if that is
  the case when the camera is opened, the preview keeps showing the last matte, and after a
  second without a new frame the GPU is no longer kept busy.
- **Recordings** (`--record`) of a camera keep real time: each frame is written with the moment
  it arrived, so skipped frames and an uneven rate show as longer frames, not as a shorter
  video. A file played with `-i` is recorded in its own frame numbers instead.
- **Keys** in the preview window: `q` or Escape closes it, `r` starts over from a new mask with
  the next frame (after the subject has left the picture and come back, for example).
- **The preview window** (`--show`) is woken by each matte and, on Windows, draws its picture
  straight into the window: the picture is there 0.7 ms after the matte. Elsewhere it goes
  through a Tk image, which takes about 6 ms. What the screen adds after that (the desktop's
  compositor and the monitor's refresh) is outside the tool.

### Live performance checks

With `--show`, a dedicated CUDA stream downloads the composite while the inference
stream prepares the next frame. Use `--sync-preview` to compare with the serial
path. Recording always uses the serial path. Neither mode skips the wait for
the preview before the callback.

Build the plugin from this checkout for the packed RGB/BGR kernel. With engines
already built for the clip, run from the repository root.

```bash
python -m matanyone_e_trt.plugin
python -m tools.check_live_perf --video clip.mp4 --mask first_frame_mask.png
```

Without the clip arguments the check stops after camera equality and unpack tests.
The kernel timings exclude upload and use a misaligned output to force the scalar
reference, so compare against a build from the base commit for an aligned baseline.
The clip test checks exact alpha and preview hashes for 32 frames, then runs four
unpaced trials without hashing or GUI drawing. Compare steady process times and
p90 across both run orders. File decoding can affect arrival latency.

## GPU memory

What each tool takes on the GPU at its peak, on top of its CUDA context, with the default FP16
engines (measured on an RTX 3080; the INT8 engines take about as much):

<!-- BEGIN usage_memory -->

| Resolution | `run` | `run --no-lookahead` | `live` | `live --no-overlap` | `image` |
|:--|--:|--:|--:|--:|--:|
| 1024×1024 | 0.70 GB | 0.57 GB | 0.61 GB | 0.47 GB | 0.55 GB |
| 1280×720 | 0.66 GB | 0.52 GB | 0.57 GB | 0.44 GB | 0.51 GB |
| 1920×1080 | 1.23 GB | 0.94 GB | 1.02 GB | 0.74 GB | 0.90 GB |
| 2560×1440 | 2.07 GB | 1.56 GB | 1.73 GB | 1.23 GB | 1.49 GB |
| 3840×2160 | 4.29 GB | 3.14 GB | 3.69 GB | 2.56 GB | 3.06 GB |

<!-- END usage_memory -->

`run` and `live` keep two instances of the frame encoder, so that the next frame's encoder can
start while the current frame is still being finished. That is worth 1% (at 3840x2160) to 7%
(at 1280x720) more frames per second, and it costs the second instance's working memory. On a
GPU that is short of memory, `run --no-lookahead` and `live --no-overlap` do without it; if the
second instance does not fit at all, both tools fall back to that by themselves. The mattes
are the same either way. The image tool loads the four networks for still images instead of
the six for video, and holds less.

A model that does not fit is not refused under Windows: the driver moves part of it to system
memory, and everything then runs several times slower. If a tool is much slower than the
tables in [Measurements](MEASUREMENTS.md) for a GPU like yours, look at the GPU's memory first.

## Limits

- One subject mask per run, and one resolution per set of engines.
- `--int8 encoder` trades fidelity for speed: at 3840x2160 a small part of the matte came out
  wrong in a few frames of the test clip (see [INT8](#int8)). Both INT8 levels were measured on
  one clip, at five sizes; judge them on your own footage before relying on them.
- 8-bit video in and out.
- A video that asks to be shown turned (a phone stores upright video lying on its side, with a
  note for the player) is matted the way it is stored, as the official script reads it. The
  first-frame mask has to fit the stored picture, and `--save-frames` writes the pictures as
  stored. The two output videos carry the same note, so they play the way the source does.
- The live tool was developed and measured with video files played at their own frame rate,
  and tested with a video file played as a camera (`--camera clip.mp4`, an emulated webcam).
  On a real camera it has been run with one device: a phone used as a webcam (iVCam,
  1280x720 at 60 frames per second), which changed several things about how a camera is
  opened and read ([Cameras](#cameras)). A USB webcam has not been tried, and cameras are
  opened through OpenCV, so only what OpenCV can open.
- Engines are tied to the GPU model, the TensorRT version and the plugin build. Rebuild after
  changing any of them.
- Only Windows 11 with an RTX 3080 has been tested. Linux, other GPUs and GPUs without tensor
  cores (GTX 16 series) have not.
- The official script can also compile the model with `torch.compile`; that needs Triton, which
  has no Windows build, so the official figures here are without it.

## Troubleshooting

- *"Plugin library not found"*: build it with `python -m matanyone_e_trt.plugin`, or convert with
  `--plugin off`.
- *"Could not load ... engine"*, *"converted by another version of this project"* or *"built
  with a different version of the plugin library"*: convert again
  (`python -m matanyone_e_trt.convert --width W --height H`).
- *Out of memory while building*: close other GPU applications or lower `--workspace-gb`.
- *A build that takes many times longer than the others*: the GPU's memory is full and Windows
  is running the builder from shared system memory instead of failing. Close other GPU
  applications or lower `--workspace-gb`; engines built in that state are also slower, because
  their layers were timed in it.
- *Engines slower than the tables here*: something else was using the GPU during the build. Run
  `python -m matanyone_e_trt.build --model work/WxH --improve --fresh-timings` on an idle GPU.
- *The plugin build cannot find a compiler*: on Windows install "Build Tools for Visual Studio"
  with the "Desktop development with C++" workload; `nvcc` must be on the PATH or `CUDA_PATH` set.
- *"The library could not be fetched"* / *"is not the library of release ..."* (`plugin
  --download`): there is no connection or no such release, or what arrived is another file
  than the one recorded; nothing was kept. Build the library, or convert with `--plugin off`.
- *"Its picture did not change while its frame rate was measured"*: the camera repeats one
  frame. Bring the phone's camera app to the front, uncover the lens or start the program that
  feeds a virtual camera; matting starts by itself when the picture moves.
- *"The camera delivers WxH and none of the sizes that engines exist for"*: the tool is about
  to convert for that size. Stop it and pass `--width` and `--height` if the camera has
  another size that you would rather use.
- *"Decoding on the CPU (the GPU's decoder is not available for this input: ...)"*: the tool
  goes on with FFmpeg's decoder on the CPU, a little slower, and the mattes are the same. It is
  expected for video that is not 8-bit 4:2:0, and for MPEG-1, MPEG-2, MPEG-4 and JPEG video:
  their decoders may differ in the last bits, and the GPU's would give other frames than the
  official script reads. (Image folders are always read on the CPU, without this line.) For any
  other video the reason after the colon says what failed; the GPU path was tested with PyAV
  19.0.2 and 19.1.0 (`pip show av`).
