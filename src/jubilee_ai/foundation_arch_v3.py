"""V3-A08 frozen-model reference hooks. No implicit device moves of base weights."""
from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass
from threading import RLock, local
from types import MappingProxyType
from weakref import WeakKeyDictionary

import numpy as np

DENSE = {
    "qwen2.5": ("model.layers", "mlp.down_proj"),
    "llama3.1": ("model.layers", "mlp.down_proj"),
    "gemma2": ("model.layers", "mlp.down_proj"),
    "phi3": ("model.layers", "mlp.down_proj"),
    "gpt2": ("transformer.h", "mlp.c_proj"),
    "opt": ("model.decoder.layers", "fc2"),
    "gpt-neox": ("gpt_neox.layers", "mlp.dense_4h_to_h"),
    "qwen32b": ("model.layers", "mlp.down_proj"),
    "llama70b": ("model.layers", "mlp.down_proj"),
}
MOE = {"mixtral": ("block_sparse_moe", "w2"), "qwen2-moe": ("mlp", "down_proj"),
       "deepseek-moe": ("mlp", "down_proj")}
VISION = {
    "qwen2-vl": (("model.language_model.layers", "model.layers"),
                 ("model.visual.merger", "visual.merger")),
    "llava": (("model.language_model.layers", "language_model.model.layers",
               "model.language_model.model.layers"), ("model.multi_modal_projector", "multi_modal_projector")),
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def _one(paths, names):
    hits = [k for k in paths if k in names]
    require(len(hits) == 1, f"ambiguous or missing path {paths}")
    return hits[0]


def sites(model, family):
    """Only enumerated post-projections. Never match a gate or QKV by suffix."""
    names = dict(model.named_modules(remove_duplicate=False))
    paths = []
    if family in DENSE:
        layers, leaf = DENSE[family]
    elif family in VISION:
        lang, projectors = VISION[family]
        layers, leaf = _one(lang, names), "mlp.down_proj"
        paths.append(_one(projectors, names))
    else:
        require(family in MOE, "unknown model")
        layers = "model.layers"
    require(layers in names and len(names[layers]) > 0, "no decoder")
    for i in range(len(names[layers])):
        root = f"{layers}.{i}."
        if family in MOE:
            branch, proj = MOE[family]
            prefix = root + branch + ".experts"
            if prefix not in names and root + "mlp.down_proj" in names:
                continue  # dense prefix layer
            require(prefix in names and prefix + ".0." + proj in names, "fused/missing experts")
            paths.extend(f"{prefix}.{e}.{proj}" for e in range(len(names[prefix])))
        else:
            paths.append(root + leaf)
    require(paths and all(p in names for p in paths), "incomplete hook map")
    for path in paths:
        require(sum(m is names[path] for m in names.values()) == 1, "shared module alias")
    return {k: names[k] for k in paths}


def _freeze(a):
    a = np.asarray(a)
    require(a.dtype.kind == "f" and a.ndim == 2 and min(a.shape) > 0 and
            np.isfinite(a).all(), "invalid factor")
    return np.frombuffer(a.astype("<f8").tobytes(), dtype="<f8").reshape(a.shape)


@dataclass(frozen=True)
class Factors:
    a: np.ndarray
    b: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, "a", _freeze(self.a))
        object.__setattr__(self, "b", _freeze(self.b))
        require(self.a.shape[1] == self.b.shape[0], "rank mismatch")

    def __call__(self, x):
        # Validate input rank & contracted width BEFORE einsum so singleton dims never broadcast (B01-34)
        x_arr = np.asarray(x)
        require(
            x_arr.ndim >= 1 and x_arr.shape[-1] == self.a.shape[0],
            f"input width {x_arr.shape[-1] if x_arr.ndim >= 1 else None} != factor input width {self.a.shape[0]}",
        )
        # Fixed left-to-right contractions over complete input, including after gathering.
        return np.einsum("...r,ro->...o", np.einsum("...i,ir->...r", x_arr, self.a,
                         optimize=False), self.b, optimize=False)


def gather(width, pieces):
    """Gather (start, dense coordinate slice) in any arrival order before quantization."""
    require(type(width) is int and width > 0, "invalid width")
    at, chunks = 0, []
    for start, chunk in sorted(pieces, key=lambda item: item[0]):
        a = np.asarray(chunk)
        require(type(start) is int and start == at and a.ndim and a.shape[-1] > 0 and
                a.dtype.kind == "f" and np.isfinite(a).all(), "missing/duplicate/invalid slice")
        chunks.append(a.astype(np.float64))
        at += a.shape[-1]
    require(at == width, "incomplete shard set")
    return np.concatenate(chunks, axis=-1)


def compose(rows, mode="gesb"):
    """Canonical CPU coordinator for complete, non-safety, active rows only."""
    from jubilee_ai.data_plane import (ExactCompositionalBank, ExactCompositionalSkill,
                                      SkillLane, gesb_z_compose_frame_coords, quantize_delta_z)
    require(bool(rows) and mode in ("gesb", "bank"), "invalid reduction")
    keys = sorted(rows)
    coords = [np.asarray(rows[k]) for k in keys]
    shape = coords[0].shape
    require(1 <= len(shape) <= 3 and shape[-1] > 0 and
            all(v.shape == shape and v.dtype.kind == "f" and np.isfinite(v).all()
                for v in coords), "incompatible deltas")
    if mode == "gesb":
        return gesb_z_compose_frame_coords(coords, np.zeros(shape[-1], np.int64), 1)
    bank = ExactCompositionalBank(shape[-1])
    payload = {k: quantize_delta_z(v.reshape(-1, shape[-1])) for k, v in zip(keys, coords)}
    for k in keys:
        skill = ExactCompositionalSkill(k, SkillLane.CONTENT, lambda i, k=k: payload[k][i],
                                        lambda i: True)
        require(bank.enroll(skill), "bank enrollment failed")
    n_rows = len(payload[keys[0]])
    if n_rows == 0:
        z = np.zeros(shape, dtype=np.int64)
    else:
        z = np.stack([bank.compose_z(i)[0] for i in range(n_rows)]).reshape(shape)
    return z.astype(np.float64) / 4096, z, None


_owners = WeakKeyDictionary()
_ownership = RLock()


class Hooks:
    """Single owner per module. Excisions require quiescence, including all worker threads."""
    def __init__(self, model, family, mode="gesb"):
        require(mode in ("gesb", "bank"), "invalid mode")
        require(not model.training and all(not p.requires_grad for p in model.parameters()),
                "freeze the base and set eval first")
        self.modules = MappingProxyType(sites(model, family))
        self.mode, self.tls, self.guard = mode, local(), RLock()
        self.live, self.dead, self.handles = {}, set(), []
        self.busy, self.closed = 0, False
        with _ownership:
            require(all(m not in _owners for m in self.modules.values()), "already attached")
            try:
                for p, m in self.modules.items():
                    self.handles.append(m.register_forward_hook(self._make(p)))
                    _owners[m] = self
            except BaseException:
                self.close()
                raise

    def enroll(self, key, params):
        with self.guard:
            require(not self.closed and not self.busy and isinstance(key, str) and key and
                    key not in self.dead and key not in self.live, "illegal enrollment")
            require(params and all(p in self.modules and isinstance(v, Factors)
                                   for p, v in params.items()), "bad site")
            self.live[key] = MappingProxyType(dict(params))

    def excise(self, key):
        with self.guard:
            require(not self.closed and not self.busy and key in self.live, "illegal excision")
            del self.live[key]
            self.dead.add(key)

    @contextmanager
    def session(self, ids=(), masks=None):
        ids = tuple(ids)
        packed = {}
        for p, raw in (masks or {}).items():
            m = np.asarray(raw)
            require(p in self.modules and m.dtype.kind == "b", "bad token mask")
            packed[p] = m.copy()
        prev = getattr(self.tls, "request", None)
        with self.guard:
            require(not self.closed and len(set(ids)) == len(ids) and
                    all(k in self.live for k in ids), "unknown or repeated skill")
            self.busy += 1
            self.tls.request = (ids, packed)
        try:
            yield
        finally:
            if prev is None:
                del self.tls.request
            else:
                self.tls.request = prev
            with self.guard:
                self.busy -= 1

    def _make(self, path):
        def apply(module, inputs, out):
            request = getattr(self.tls, "request", None)
            if not request or not request[0]:
                return None
            ids, masks = request
            chosen = {k: self.live[k][path] for k in ids if path in self.live[k]}
            if not chosen:
                return None
            import torch
            require(isinstance(out, torch.Tensor) and out.is_floating_point() and
                    1 <= out.ndim <= 3, "expected dense floating output")
            if not out.numel():
                return None
            # Phase 4A/4B zero-CPU-sync on-device fast path when residual callables provide `apply_torch`
            if all(callable(getattr(f, "apply_torch", None)) for f in chosen.values()):
                if self.mode == "bank":
                    from .sgmv_exact_z_triton import decode_exact_z_torch_on_device

                    q_bits = 12
                    scale_q = float(1 << q_bits)
                    safe_int64_lim = (1 << 62) - 1
                    acc_i64 = None
                    l1_acc = None
                    for k in sorted(chosen.keys()):
                        du = chosen[k].apply_torch(out)
                        require(du.shape == out.shape, "residual shape")
                        scaled = du.to(torch.float64) * scale_q
                        # Enforce finite scaled input + hereditary symL1 int64 cap BEFORE cast/addition (B01-36)
                        require(bool(torch.isfinite(scaled).all()), "non-finite hook residual")
                        require(
                            bool((scaled.abs() < float(1 << 62)).all())
                            and bool((scaled.abs() <= float(safe_int64_lim)).all()),
                            "hook residual exceeds safe int64 range",
                        )
                        dz = torch.round(scaled).to(torch.int64)
                        dz_abs = dz.abs()
                        require(bool((dz_abs <= safe_int64_lim).all()), "hook residual exceeds safe int64 cap")
                        if acc_i64 is None or l1_acc is None:
                            acc_i64 = dz
                            l1_acc = dz_abs
                        else:
                            require(
                                bool((dz_abs <= (safe_int64_lim - l1_acc)).all()),
                                "REJECT_ABSTAIN: accumulated hook residual exceeds hereditary symL1 int64 cap",
                            )
                            l1_acc = l1_acc + dz_abs
                            acc_i64 = acc_i64 + dz
                    delta = decode_exact_z_torch_on_device(acc_i64, q_bits, out.dtype, use_triton=True)
                else:
                    # Dispatch GESB mode faithfully via exact GESB block-energy reduction (B01-35)
                    rows_np = {}
                    for k in sorted(chosen.keys()):
                        du = chosen[k].apply_torch(out)
                        require(du.shape == out.shape, "residual shape")
                        rows_np[k] = du.detach().to(device="cpu", dtype=torch.float64).numpy()
                    u_gesb = compose(rows_np, "gesb")[0]
                    delta = torch.from_numpy(u_gesb).to(device=out.device, dtype=out.dtype)
                result = out + delta
                if path in masks:
                    mask = masks[path]
                    require(mask.shape == tuple(out.shape[:-1]), "token alignment")
                    result = torch.where(torch.as_tensor(mask, device=out.device).unsqueeze(-1), result, out)
                # Verify storage finiteness AFTER masking on fast path too (B01-37)
                require(bool(torch.isfinite(result).all()), "storage overflow")
                return result

            y = out.detach().to(device="cpu", dtype=torch.float64).numpy()
            # Post-projection low-rank residual, works even on position-dependent projectors.
            u, z_i64, _ = compose({k: f(y) for k, f in chosen.items()}, self.mode)
            require(u.shape == y.shape, "residual shape")
            if self.mode == "bank":
                # Single-RNE decode directly from exact int64 z matching fast path (`W5-02-S07-F04`)
                from .sgmv_exact_z_triton import decode_exact_z_torch_on_device

                delta = decode_exact_z_torch_on_device(
                    torch.from_numpy(np.ascontiguousarray(z_i64, dtype=np.int64)).to(device=out.device),
                    12,
                    out.dtype,
                    use_triton=True,
                )
            else:
                delta = torch.from_numpy(u).to(device=out.device, dtype=out.dtype)
            result = out + delta
            if path in masks:
                mask = masks[path]
                require(mask.shape == y.shape[:-1], "token alignment")
                result = torch.where(torch.from_numpy(mask).to(out.device).unsqueeze(-1), result, out)
            require(bool(torch.isfinite(result).all()), "storage overflow")
            return result
        return apply

    def close(self):
        with self.guard, _ownership:
            require(not self.busy, "in-flight request")
            for h in self.handles:
                h.remove()
            for module in self.modules.values():
                if _owners.get(module) is self:
                    del _owners[module]
            self.handles.clear()
            self.live.clear()
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.close()

