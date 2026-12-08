from functools import partial
import torch
from torch import nn

TARGETS = {
    "vggt": {"encoder": "model.aggregator.patch_embed.blocks", "frame": "model.aggregator.frame_blocks", "global": "model.aggregator.global_blocks"},
    "pi3": {"encoder": "model.encoder.blocks", "alternating_attention": "model.decoder"},
    "mapanything": {"encoder": "encoder.model.blocks", "alternating_attention": "info_sharing.self_attention_blocks"},
}
VIEW_MAJOR = {("mapanything", "encoder")}  # modules whose per-frame blocks get the frames view-major (row = s * B + b) instead of batch-major (row = b * S + s)


class CalibrationTokens(nn.Module):
    def __init__(self, model, model_str, num_calib_tokens, encoder_calib_layers, masked_attention=True):
        super().__init__()
        self.num_calib_tokens = num_calib_tokens
        self.is_fisheye = None  # [B, S] bool on CPU for the current forward (None = all fisheye)
        if masked_attention:
            model.register_forward_pre_hook(self._read_camera_models, with_kwargs=True)
        for group, path in TARGETS[model_str].items():
            for i, block in enumerate(model.get_submodule(path)):
                if group == "encoder" and i not in encoder_calib_layers:
                    continue
                weight = block.norm1.weight  # [dim,]
                self.register_parameter(f"{group}_{i}", nn.Parameter(1e-6 * torch.randn(1, num_calib_tokens, len(weight), device=weight.device)))  # [1, num_calib_tokens, dim]
                block.forward = partial(self._forward, f"{group}_{i}", (model_str, group) in VIEW_MAJOR, block.forward)

    def _read_camera_models(self, model, args, kwargs):
        views = args[0] if args else kwargs["views"]
        self.is_fisheye = torch.tensor([[str(m) != "PINHOLE" for m in view["camera_model"]] for view in views]).T if "camera_model" in views[0] else None  # [B, S]

    def _token_mask(self, x, view_major):
        """[R, N] bool: tokens of the block input x [R, N, dim] that attend to the calibration tokens (None = all)."""
        if self.is_fisheye is None or self.is_fisheye.all():
            return None
        (B, S), (R, N) = self.is_fisheye.shape, x.shape[:2]
        if R == B * S:  # per-frame block: one frame per row
            return (self.is_fisheye.T if view_major else self.is_fisheye).reshape(R, 1).expand(R, N)
        assert R == B, f"block input {tuple(x.shape)} does not match {B} x {S} frames"
        P = N // S  # global block: S frames of P tokens + N - S * P (< S) non-frame tokens
        return torch.cat([self.is_fisheye.repeat_interleave(P, 1), self.is_fisheye.any(1, keepdim=True).expand(B, N - S * P)], 1)

    def _forward(self, name, view_major, forward, x, *args, **kwargs):
        n = self.num_calib_tokens
        tokens = getattr(self, name).to(x.dtype)  # [1, n, dim]

        def run(rows, calibrate):  # block output for the rows (None = all) of x, with or without the calibration tokens
            def take(p):  # same rows of per-row tensor arguments, zero-padded for the calibration tokens if per-token
                if not (torch.is_tensor(p) and len(p) == len(x)):
                    return p
                p = p if rows is None else p.index_select(0, rows)
                return torch.cat([p, p.new_zeros(len(p), n, *p.shape[2:])], 1) if calibrate and p.shape[1:2] == x.shape[1:2] else p

            h = x if rows is None else x.index_select(0, rows)
            if calibrate:
                h = torch.cat([h, tokens.expand(len(h), -1, -1)], 1)  # [R, N + n, dim]
            out = forward(h, *map(take, args), **{k: take(v) for k, v in kwargs.items()})
            return out[:, :-n].contiguous() if calibrate else out  # [R, N, dim]

        mask = self._token_mask(x, view_major)
        if mask is None:
            return run(None, True)
        if not mask.any():
            out = run(None, False)
            return out + 0 * tokens.sum() if torch.is_grad_enabled() else out  # keeps every token in the graph (DDP)

        def rows(m):
            return m.nonzero()[:, 0].to(x.device, non_blocking=True)

        def scatter(y, idx):
            return y.new_zeros(len(x), *y.shape[1:]).index_copy(0, idx, y)

        sees, blind = rows(mask.any(1)), rows(~mask.all(1))  # rows with a token that attends to / ignores the calibration tokens
        return torch.where(mask.to(x.device, non_blocking=True)[..., None], scatter(run(sees, True), sees), scatter(run(blind, False), blind))
