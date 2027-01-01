"""Apple GPU transitions with CPU adaptation and resampling for compact Gaussian models."""

import argparse
import ctypes as ct
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


class Metal:
    def __init__(self):
        self.lib = ct.CDLL(str(HERE.parent / "target/libhmc.dylib"))
        ptr = ct.c_void_p
        self.lib.create_engine.argtypes = [ct.c_char_p]
        self.lib.create_engine.restype = ptr
        self.lib.release_engine.argtypes = [ptr]
        self.lib.release_engine.restype = None
        self.lib.advance.argtypes = [ptr, ct.c_int32, ptr, ptr, ptr, ptr]
        self.handle = self.lib.create_engine((HERE / "inference.metal").read_bytes())
        if not self.handle:
            raise RuntimeError("Metal initialization failed")

    def close(self):
        self.lib.release_engine(self.handle)

    def step(self, rng, q, basis, operator, mode, steps, eps):
        n, d = q.shape
        # z=B^-1 q, momentum N(0,I). In original coordinates inverse mass is BB'.
        inp = rng.random((n, 96), dtype=np.float32)
        inp[:, 16:] = np.maximum(inp[:, 16:], np.float32(2**-25))
        inp[:, :d] = np.linalg.solve(basis, q.T).T
        inp[:, 8 : 8 + d] = rng.normal(size=q.shape)
        op = np.zeros((8, 9), dtype=np.float32)
        op[:d, :d] = operator[:d, :d] @ basis
        op[:d, 8] = operator[:d, d]
        cfg = np.array([d, mode, steps, eps, 0], dtype=np.float32)
        out = np.zeros((n, 28), dtype=np.float32)
        code = self.lib.advance(
            self.handle,
            n,
            inp.ctypes.data,
            op.ctypes.data,
            cfg.ctypes.data,
            out.ctypes.data,
        )
        if code or not np.isfinite(out[:, :d]).all():
            raise RuntimeError(f"Metal transition failed ({code})")
        return out[:, :d] @ basis.T, inp, out


def metric(q, dense):
    cov = np.atleast_2d(np.cov(q.T))
    if not dense:
        cov = np.diag(cov.diagonal())
    return np.linalg.cholesky(cov + 1e-9 * np.eye(q.shape[1]))


def radical_inverse(i):
    return int(bin(i)[2:][::-1], 2) / 2 ** i.bit_length()


def mcmc(engine, rng, a, args):
    n, d = args.count, a.shape[1] - 1
    op = np.linalg.qr(np.vstack([a, np.eye(d, d + 1)]), mode="r")
    q = rng.normal(0, 0.1, (n, d))
    basis = np.eye(d) / np.linalg.norm(op[:, :d], axis=0)
    log_step = np.log(0.25)
    target = np.log(2.5)
    log_time = np.log(2.0)
    first = second = h = 0.0
    avg = log_step
    age = 0
    kept = []
    stats = []
    for i in range(args.warmup + args.samples):
        eps = np.exp(log_step if i < args.warmup else avg)
        length = np.exp(log_time) * radical_inverse(i + 1)
        steps = int(np.clip(round(length / eps), 1, 64))
        q, inp, out = engine.step(
            rng, q, basis, op, int(args.mode == "nuts"), steps, eps
        )
        if i >= args.warmup:
            kept.append(q)
            stats.append(out[:, 24:27].mean(0, dtype=float))
            continue
        age += 1
        accept = out[:, 24].astype(float)
        if args.mode == "chees":
            ok = (accept > 0) & (out[:, 25] == 0)
            if ok.sum() > 2:
                z = inp[ok, :d].astype(float)
                end = out[ok, 8 : 8 + d].astype(float)
                z -= z.mean(0)
                end -= end.mean(0)
                grad = length * np.average(
                    (np.sum(end**2 - z**2, 1)) * np.sum(end * out[ok, 16 : 16 + d], 1),
                    weights=accept[ok],
                )
                first = 0.9 * first + 0.1 * grad
                second = 0.999 * second + 0.001 * grad**2
                update = (
                    first
                    / (1 - 0.9 ** (i + 1))
                    / (np.sqrt(second / (1 - 0.999 ** (i + 1))) + 1e-8)
                )
                log_time = np.clip(log_time + 0.04 * update, -3, 3)
            rate = 1 / np.mean(1 / np.maximum(accept, 1e-8))
        else:
            rate = accept.mean()
        h += (0.8 - rate - h) / (age + 10)
        log_step = np.clip(target - np.sqrt(age) * h / 0.05, -9, 1)
        avg += age ** (-0.75) * (log_step - avg)
        if i + 1 in (args.warmup // 3, 2 * args.warmup // 3):
            basis = metric(q, args.metric == "dense")
            age = 0
            h = 0.0
    rates = np.mean(stats, axis=0)
    return np.vstack(kept), {
        "step_size": float(np.exp(avg)),
        "accept": rates[0],
        "divergence_rate": rates[1],
        "mean_steps": rates[2],
    }


def smc(engine, rng, a, args):
    n, d = args.count, a.shape[1] - 1
    q = rng.normal(size=(n, d))
    phi = 0.0
    log_z = 0.0
    schedule = []
    while phi < 1:
        ll = -0.5 * np.sum((q @ a[:, :d].T - a[:, d]) ** 2, 1)
        lo, hi = phi, 1.0
        for i in range(60):
            trial = 1.0 if i == 0 else (lo + hi) / 2
            raw = (trial - phi) * ll
            w = np.exp(raw - raw.max())
            norm = w.sum()
            w /= norm
            ess = 1 / (w @ w)
            if ess >= 0.6 * n:
                lo = trial
                if trial == 1.0 or ess <= 0.600001 * n:
                    break
            else:
                hi = trial
        if trial <= phi or len(schedule) >= 250:
            raise ArithmeticError("tempering stalled")
        log_z += raw.max() + np.log(norm / n)
        phi = trial
        cdf = w.cumsum()
        cdf[-1] = 1.0
        q = q[np.searchsorted(cdf, (np.arange(n) + rng.random()) / n)]
        basis = metric(q, args.metric == "dense")
        op = np.linalg.qr(np.vstack([np.sqrt(phi) * a, np.eye(d, d + 1)]), mode="r")
        rw = args.mutation == "rwmh"
        for _ in range(3):
            q, _, out = engine.step(
                rng,
                q,
                basis,
                op,
                2 if rw else 0,
                1 if rw else 5,
                2.38 / np.sqrt(d) if rw else 0.3,
            )
        schedule.append([phi, ess, float(out[:, 24].mean())])
    return q, {"schedule": schedule, "log_z": log_z}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["chees", "nuts", "smc"], required=True)
    parser.add_argument("--metric", choices=["dense", "diagonal"], default="dense")
    parser.add_argument("--mutation", choices=["hmc", "rwmh"], default="hmc")
    parser.add_argument("--count", type=int, default=1024)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    data = json.load(sys.stdin)
    d = len(data["names"])
    if not (
        1 <= d <= 8
        and 32 <= args.count <= 100000
        and args.warmup >= 30
        and args.samples > 0
    ):
        parser.error(
            "expected 1..8 coefficients, 32..100000 states, >=30 warmup and positive samples"
        )
    a = np.array(data["operator"], dtype=float).reshape(-1, d + 1)
    if a.shape[0] not in (d, d + 1) or not np.isfinite(a).all():
        parser.error("invalid compact operator")
    engine = Metal()
    try:
        draws, report = (smc if args.mode == "smc" else mcmc)(
            engine, np.random.default_rng(args.seed), a, args
        )
    finally:
        engine.close()
    sigma = data["sigma"]
    if args.mode == "smc":
        report["log_z"] -= data["n"] * (np.log(sigma) + 0.5 * np.log(2 * np.pi))
    report.update(
        mode=args.mode,
        count=args.count,
        names=data["names"],
        mean=(draws.mean(0) * sigma).tolist(),
        sd=(draws.std(0) * sigma).tolist(),
    )
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
