"""Fixed-shot ROI wrapper with GPU guard-ring auto-fallback to full-frame matting.

When a subject occupies a bounded region of a fixed or slow-panning shot (common in studio,
broadcast, and static-camera 4K captures), running a smaller native-pixel engine (for example
1920x1080 inside a 3840x2160 frame, or 1280x720 inside 1920x1080) processes every pixel of the
subject at true 1:1 native resolution without upsampling while cutting compute by 2.25x-4x.

Because MatAnyone-E relies on static TensorRT shapes and spatially aligned recurrent memory, the
crop window stays fixed for the shot rather than moving per frame. To guarantee hair and fast
motion are never clipped (and sudden camera zooms remain safe), `SafeRoiMatting` inspects a
thin GPU guard ring (`guard_px` pixels wide) along the interior borders of the ROI after each
frame. If foreground alpha enters the guard ring, it seamlessly seeds and hands off to the
full-frame pipeline using the still-unclipped matte.
"""
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import torch

from matanyone_e_trt.pipeline import MattingPipeline


@dataclass(frozen=True)
class RoiBox:
    """Fixed native-pixel crop window [y0:y0+h, x0:x0+w] inside a full frame."""
    y0: int
    x0: int
    h: int
    w: int

    @property
    def y1(self) -> int:
        return self.y0 + self.h

    @property
    def x1(self) -> int:
        return self.x0 + self.w


def compute_safe_roi_box(
    mask: torch.Tensor,
    full_hw: Tuple[int, int],
    roi_hw: Tuple[int, int],
    min_margin: int = 64,
    mask_thresh: float = 0.05,
    align: int = 16,
) -> Optional[RoiBox]:
    """Compute a fixed `roi_hw` window centered on `mask`'s foreground bounding box.

    Returns `None` if the mask is empty or if the subject's bounding box does not leave at least
    `min_margin` pixels on every interior crop edge (outer camera borders do not require margin).
    """
    full_h, full_w = full_hw
    roi_h, roi_w = roi_hw
    if roi_h > full_h or roi_w > full_w:
        return None
    if roi_h == full_h and roi_w == full_w:
        return RoiBox(0, 0, full_h, full_w)

    fg = mask > mask_thresh
    if not bool(fg.any().item()):
        return None
    ys = torch.nonzero(fg.any(dim=1), as_tuple=False).flatten()
    xs = torch.nonzero(fg.any(dim=0), as_tuple=False).flatten()
    by0, by1 = int(ys[0].item()), int(ys[-1].item()) + 1
    bx0, bx1 = int(xs[0].item()), int(xs[-1].item()) + 1

    # Center ROI on the subject bbox, clamp to frame, and align to `align` pixels.
    cy = (by0 + by1) // 2
    cx = (bx0 + bx1) // 2
    y0 = max(0, min(full_h - roi_h, cy - roi_h // 2))
    x0 = max(0, min(full_w - roi_w, cx - roi_w // 2))
    if align > 1:
        y0 = max(0, min(full_h - roi_h, (y0 // align) * align))
        x0 = max(0, min(full_w - roi_w, (x0 // align) * align))
    y1, x1 = y0 + roi_h, x0 + roi_w

    # Verify interior margins (edges flush with the camera frame border need no extra margin).
    if y0 > 0 and (by0 - y0) < min_margin:
        return None
    if y1 < full_h and (y1 - by1) < min_margin:
        return None
    if x0 > 0 and (bx0 - x0) < min_margin:
        return None
    if x1 < full_w and (x1 - bx1) < min_margin:
        return None
    return RoiBox(y0, x0, roi_h, roi_w)


def interior_guard_max(
    alpha_roi: torch.Tensor,
    box: RoiBox,
    full_hw: Tuple[int, int],
    guard_px: int = 24,
) -> Optional[torch.Tensor]:
    """Return a 0-D GPU scalar of max alpha inside interior crop border strips (`None` if none)."""
    full_h, full_w = full_hw
    g = max(1, min(guard_px, box.h // 4, box.w // 4))
    strips = []
    if box.y0 > 0:
        strips.append(alpha_roi[:g, :].amax())
    if box.y1 < full_h:
        strips.append(alpha_roi[-g:, :].amax())
    if box.x0 > 0:
        strips.append(alpha_roi[:, :g].amax())
    if box.x1 < full_w:
        strips.append(alpha_roi[:, -g:].amax())
    if not strips:
        return None
    out = strips[0]
    for s in strips[1:]:
        out = torch.maximum(out, s)
    return out


class SafeRoiMatting:
    """Fixed-shot native-pixel ROI matting with automatic GPU guard-ring full-frame fallback.

    Args:
        full_pipe: Full-resolution `MattingPipeline` (fallback and wide-subject engine).
        roi_pipe: Smaller native-pixel `MattingPipeline` (e.g. 1080p engine inside a 4K frame).
        min_margin: Required interior pixel margin around frame-0 subject bbox to enter ROI mode.
        guard_px: Width in pixels of the interior guard ring monitored every frame.
        guard_thresh: Alpha threshold inside the interior guard ring that triggers full-frame fallback.
        fallback_warmup: Warm-up passes when handing off from ROI to full-frame (`2` is fast and clean).
        enable_fallback: If `False`, stays in fixed ROI (useful for A/B ablation benchmarks).
    """

    def __init__(
        self,
        full_pipe: MattingPipeline,
        roi_pipe: MattingPipeline,
        *,
        min_margin: int = 64,
        guard_px: int = 24,
        guard_thresh: float = 0.02,
        fallback_warmup: int = 2,
        enable_fallback: bool = True,
    ):
        self.full_pipe = full_pipe
        self.roi_pipe = roi_pipe
        self.full_hw = (full_pipe.geo.height, full_pipe.geo.width)
        self.roi_hw = (roi_pipe.geo.height, roi_pipe.geo.width)
        self.min_margin = min_margin
        self.guard_px = guard_px
        self.guard_thresh = guard_thresh
        self.fallback_warmup = fallback_warmup
        self.enable_fallback = enable_fallback

        self.device = full_pipe.device
        self._out_full = torch.zeros(self.full_hw, dtype=torch.float32, device=self.device)
        self._roi_scratch = torch.empty((1, 3, self.roi_hw[0], self.roi_hw[1]), dtype=torch.uint8, device=self.device)

        self.mode: str = "full"
        self.roi_box: Optional[RoiBox] = None
        self.roi_frames: int = 0
        self.full_frames: int = 0
        self.fallback_frame: Optional[int] = None
        self.fallback_reason: Optional[str] = None
        self._frame_idx: int = 0

    @property
    def active_stream(self) -> torch.cuda.Stream:
        return self.roi_pipe.backend.stream if self.mode == "roi" else self.full_pipe.backend.stream

    def sync(self) -> None:
        self.active_stream.synchronize()

    def start(self, full_image: torch.Tensor, full_mask: torch.Tensor, n_warmup: int = 10) -> torch.Tensor:
        """Initialize the shot from full-resolution frame 0 and mask; auto-selects ROI or full mode."""
        self.roi_frames = 0
        self.full_frames = 0
        self.fallback_frame = None
        self.fallback_reason = None
        self._frame_idx = 0

        box = compute_safe_roi_box(full_mask, self.full_hw, self.roi_hw, min_margin=self.min_margin)
        if box is not None:
            self.mode = "roi"
            self.roi_box = box
            s = self.roi_pipe.backend.stream
            with torch.inference_mode(), torch.cuda.stream(s):
                self._roi_scratch.copy_(full_image[:, :, box.y0:box.y1, box.x0:box.x1])
                roi_mask = full_mask[box.y0:box.y1, box.x0:box.x1].contiguous()
                alpha_roi = self.roi_pipe.start(self._roi_scratch, roi_mask, n_warmup=n_warmup)
                self._out_full.zero_()
                self._out_full[box.y0:box.y1, box.x0:box.x1].copy_(alpha_roi)
            self.roi_frames += 1
            return self._out_full

        self.mode = "full"
        self.roi_box = None
        self.fallback_frame = 0
        self.fallback_reason = "frame0_bbox_exceeds_roi_margin"
        s = self.full_pipe.backend.stream
        with torch.inference_mode(), torch.cuda.stream(s):
            alpha = self.full_pipe.start(full_image, full_mask, n_warmup=n_warmup)
            self._out_full.copy_(alpha)
        self.full_frames += 1
        return self._out_full

    def step(
        self,
        full_image: torch.Tensor,
        on_matte: Optional[Callable[[torch.Tensor], None]] = None,
        check_guard: bool = True,
    ) -> torch.Tensor:
        """Process the next full-resolution GPU frame (`uint8 [1, 3, H, W]`).

        In ROI mode, slices the fixed crop on GPU, runs `roi_pipe`, pastes into `_out_full`, and
        checks the interior guard ring. If breached (and `enable_fallback=True`), immediately hands
        off to `full_pipe` using the current unclipped matte so the returned frame is clean.
        """
        self._frame_idx += 1
        if self.mode == "full":
            s = self.full_pipe.backend.stream
            with torch.inference_mode(), torch.cuda.stream(s):
                alpha = self.full_pipe.step(full_image, on_matte=on_matte)
                self._out_full.copy_(alpha)
            self.full_frames += 1
            return self._out_full

        box = self.roi_box
        assert box is not None
        s = self.roi_pipe.backend.stream
        guard_scalar: Optional[torch.Tensor] = None

        def _after_roi_matte(alpha_roi: torch.Tensor) -> None:
            nonlocal guard_scalar
            self._out_full[box.y0:box.y1, box.x0:box.x1].copy_(alpha_roi)
            if check_guard and self.enable_fallback:
                guard_scalar = interior_guard_max(alpha_roi, box, self.full_hw, self.guard_px)
            if on_matte is not None:
                on_matte(self._out_full)

        with torch.inference_mode(), torch.cuda.stream(s):
            self._roi_scratch.copy_(full_image[:, :, box.y0:box.y1, box.x0:box.x1])
            self.roi_pipe.step(self._roi_scratch, on_matte=_after_roi_matte)

        # Check interior guard ring; if subject enters the margin, seamlessly hand off to full-frame.
        if guard_scalar is not None:
            s.synchronize()
            bmax = float(guard_scalar.item())
            if bmax > self.guard_thresh:
                self.mode = "full"
                self.fallback_frame = self._frame_idx
                self.fallback_reason = f"guard_ring_breach(alpha={bmax:.3f}>{self.guard_thresh})"
                fs = self.full_pipe.backend.stream
                with torch.inference_mode(), torch.cuda.stream(fs):
                    alpha_full = self.full_pipe.start(full_image, self._out_full, n_warmup=self.fallback_warmup)
                    self._out_full.copy_(alpha_full)
                self.full_frames += 1
                return self._out_full

        self.roi_frames += 1
        return self._out_full
