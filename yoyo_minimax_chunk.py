"""YoYo MiniMax H3 Chunk FeedForward.

Token-chunked SwiGLU MLP forward for MiniMax H3 that also works with
HyperFlow Flash checkpoints, whose factorized blocks replace some dense
linears with LowRankLinear modules (``down``/``up`` submodules, no single
``.weight``).

Why this exists: KJNodes' MiniMaxChunkFeedForward calls
``comfy.ops.linear_input_act(self.fc2, ...)``, which reads ``fc2.weight``
directly and raises ``AttributeError: 'LowRankLinear' object has no
attribute 'weight'`` on factorized blocks. This node keeps KJ's exact
fast path for blocks whose fc2 is a regular linear, and falls back to
the factorized MLP semantics (the same math HyperFlow's own
FactorizedMLP.forward performs) for blocks whose fc2 is factorized.
The dispatch is decided per block, because Flash checkpoints mix dense
and factorized blocks (and fc1/fc2 independently) in one model.

Chunking is over the packed token dim (dim 0). Every op involved
(SwiGLU, per-token GEMM) is row-independent, and int8 activation
quantization in the dense path is per-row, so chunked output matches
the unchunked model.
"""

import logging
import types

import torch
import torch.nn.functional as F

import comfy.ops


def _dense_mlp_chunked_forward(self, x):
    # Identical to KJNodes' minimax_mlp_chunked_forward: fc2 is a regular
    # Comfy linear here, so the fused linear_input_act path is valid.
    if x.shape[0] > self.yoyo_seq_threshold and self.yoyo_num_chunks > 1:
        out = torch.empty_like(x)
        offset = 0
        for c in torch.chunk(x, self.yoyo_num_chunks, dim=0):
            out[offset:offset + c.shape[0]] = comfy.ops.linear_input_act(self.fc2, self.fc1(c), "swiglu")
            offset += c.shape[0]
        return out
    return comfy.ops.linear_input_act(self.fc2, self.fc1(x), "swiglu")


def _factorized_swiglu_mlp(self, x):
    # HyperFlow FactorizedMLP.forward semantics: fc1/fc2 are called as
    # modules (LowRankLinear runs up(down(x)) internally).
    gate, hidden = self.fc1(x).chunk(2, dim=-1)
    return self.fc2(F.silu(gate) * hidden)


def _factorized_mlp_chunked_forward(self, x):
    if x.shape[0] > self.yoyo_seq_threshold and self.yoyo_num_chunks > 1:
        out = None
        offset = 0
        for c in torch.chunk(x, self.yoyo_num_chunks, dim=0):
            r = _factorized_swiglu_mlp(self, c)
            if out is None:
                out = torch.empty((x.shape[0], r.shape[-1]), dtype=r.dtype, device=r.device)
            out[offset:offset + c.shape[0]] = r
            offset += c.shape[0]
        return out
    return _factorized_swiglu_mlp(self, x)


class _YoYoFFNChunkPatch:
    """Descriptor that installs the chunked forward as a bound method,
    mirroring how KJNodes' MiniMaxFFNChunkPatch is applied through
    ModelPatcher.add_object_patch."""

    def __init__(self, num_chunks, seq_threshold, factorized):
        self.num_chunks = num_chunks
        self.seq_threshold = seq_threshold
        self.factorized = factorized

    def __get__(self, obj, objtype=None):
        def wrapped_forward(self_module, *args, **kwargs):
            self_module.yoyo_num_chunks = self.num_chunks
            self_module.yoyo_seq_threshold = self.seq_threshold
            if self.factorized:
                return _factorized_mlp_chunked_forward(self_module, *args, **kwargs)
            return _dense_mlp_chunked_forward(self_module, *args, **kwargs)

        return types.MethodType(wrapped_forward, obj)


class YoYo_MiniMaxH3ChunkFeedForward:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "chunks": ("INT", {
                    "default": 4, "min": 1, "max": 64, "step": 1,
                    "tooltip": "Number of chunks to split the feedforward tokens into. More chunks = lower peak VRAM, slightly more overhead.",
                }),
                "seq_threshold": ("INT", {
                    "default": 4096, "min": 256, "max": 262144, "step": 256,
                    "tooltip": "Only chunk when the packed token count exceeds this (skips tiny sequences).",
                }),
            }
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "apply"
    CATEGORY = "YoYo/MiniMax H3"
    DESCRIPTION = (
        "Chunks the MiniMax H3 feedforward (SwiGLU) over the packed token dim to reduce peak VRAM. "
        "HyperFlow Flash compatible: dense blocks keep the fused INT8 path, factorized (LowRankLinear) "
        "blocks use the factorized MLP path, decided per block."
    )

    def apply(self, model, chunks, seq_threshold):
        if chunks == 1:
            return (model,)

        m = model.clone()
        diffusion_model = m.get_model_object("diffusion_model")
        blocks = getattr(diffusion_model, "blocks", None)
        if not blocks or not hasattr(blocks[0], "mlp") or not hasattr(blocks[0].mlp, "fc1"):
            logging.warning(
                "YoYo_MiniMaxH3ChunkFeedForward: model does not look like MiniMax H3 "
                "(expected diffusion_model.blocks[*].mlp.fc1/fc2); returning model unchanged."
            )
            return (model,)

        n_dense = 0
        n_factorized = 0
        n_skipped = 0
        for idx, block in enumerate(blocks):
            mlp = getattr(block, "mlp", None)
            fc2 = getattr(mlp, "fc2", None) if mlp is not None else None
            if mlp is None or fc2 is None or not hasattr(mlp, "fc1"):
                n_skipped += 1
                continue
            # A regular Comfy linear exposes .weight; LowRankLinear does not.
            factorized = not hasattr(fc2, "weight")
            patch = _YoYoFFNChunkPatch(chunks, seq_threshold, factorized).__get__(mlp, mlp.__class__)
            m.add_object_patch(f"diffusion_model.blocks.{idx}.mlp.forward", patch)
            if factorized:
                n_factorized += 1
            else:
                n_dense += 1

        logging.info(
            "YoYo_MiniMaxH3ChunkFeedForward: patched %d blocks "
            "(%d dense, %d factorized, %d skipped), chunks=%d, seq_threshold=%d.",
            n_dense + n_factorized, n_dense, n_factorized, n_skipped, chunks, seq_threshold,
        )
        return (m,)


NODE_CLASS_MAPPINGS = {
    "YoYo_MiniMaxH3ChunkFeedForward": YoYo_MiniMaxH3ChunkFeedForward,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "YoYo_MiniMaxH3ChunkFeedForward": "YoYo MiniMax H3 Chunk FeedForward",
}
