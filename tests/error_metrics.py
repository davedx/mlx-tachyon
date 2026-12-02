"""
Full-matrix elementwise error statistics, multi-seed error bars, and raw-value spot-check tables
for comparing `mlx-tachyon` against native Metal (`mx.matmul`) and CPU `float64` ground truth.
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple
import math
import numpy as np
import mlx.core as mx


@dataclass
class ErrorStats:
    """Exact elementwise error distribution computed over EVERY entry of a matrix."""

    n_elements: int
    all_finite: bool
    mean_err: float       # signed bias: mean(actual - ref)
    std_err: float        # stddev(actual - ref)
    ref_std: float        # stddev(ref)
    nsr: float            # noise-to-signal std ratio: std_err / ref_std
    mae: float            # mean(|actual - ref|)
    p50_abs: float        # median(|actual - ref|)
    p95_abs: float        # 95th percentile of |actual - ref|
    p99_abs: float        # 99th percentile of |actual - ref|
    p999_abs: float       # 99.9th percentile of |actual - ref|
    max_abs: float        # single worst element max(|actual - ref|)
    rel_l2: float         # ||actual - ref||_F / ||ref||_F
    cosine_sim: float     # <actual, ref> / (||actual||_F ||ref||_F)


@dataclass
class SampleRow:
    region: str           # "first", "mid", "last"
    row: int
    col: int
    metal_val: float
    tachyon_val: float
    diff_metal: float
    fp64_val: Optional[float] = None
    diff_fp64: Optional[float] = None
    metal_diff_fp64: Optional[float] = None


def _to_numpy_exact(arr) -> np.ndarray:
    """Convert mx.array or np.ndarray to numpy without losing precision."""
    if isinstance(arr, np.ndarray):
        return arr
    # Cast bfloat16/float16 to float32 before numpy conversion to avoid bf16 numpy limitations
    if arr.dtype in (mx.bfloat16, mx.float16):
        return np.array(arr.astype(mx.float32), copy=False)
    return np.array(arr, copy=False)


def compute_error_stats(actual, ref) -> ErrorStats:
    """Compute exact full-matrix elementwise error statistics over all entries."""
    a_np = _to_numpy_exact(actual)
    r_np = _to_numpy_exact(ref)
    assert a_np.shape == r_np.shape, f"Shape mismatch: {a_np.shape} vs {r_np.shape}"

    n = int(a_np.size)
    # Use float64 up to 16M elements; float32 for huge matrices (e.g. 9216^2 = 85M) to save RAM/time
    work_dtype = np.float64 if n <= 16_777_216 else np.float32
    a = a_np.astype(work_dtype, copy=False).ravel()
    r = r_np.astype(work_dtype, copy=False).ravel()

    all_finite = bool(np.all(np.isfinite(a)) and np.all(np.isfinite(r)))
    diff = a - r
    abs_diff = np.abs(diff)

    mean_err = float(np.mean(diff, dtype=np.float64))
    std_err = float(np.std(diff, dtype=np.float64))
    ref_std = float(np.std(r, dtype=np.float64))
    nsr = std_err / ref_std if ref_std > 0 else (0.0 if std_err == 0 else float("inf"))
    mae = float(np.mean(abs_diff, dtype=np.float64))
    p50, p95, p99, p999 = [float(x) for x in np.percentile(abs_diff, [50.0, 95.0, 99.0, 99.9])]
    max_abs = float(np.max(abs_diff)) if n > 0 else 0.0

    # Accumulate norms in float64 for accuracy
    diff_norm = float(np.sqrt(np.sum(diff.astype(np.float64) ** 2)))
    ref_norm = float(np.sqrt(np.sum(r.astype(np.float64) ** 2)))
    act_norm = float(np.sqrt(np.sum(a.astype(np.float64) ** 2)))

    if ref_norm == 0.0:
        rel_l2 = 0.0 if diff_norm == 0.0 else float("inf")
        cosine_sim = 1.0 if act_norm == 0.0 else 0.0
    else:
        rel_l2 = diff_norm / ref_norm
        denom = act_norm * ref_norm
        if denom == 0.0:
            cosine_sim = 0.0
        else:
            dot = float(np.sum(a.astype(np.float64) * r.astype(np.float64)))
            cosine_sim = max(-1.0, min(1.0, dot / denom))

    return ErrorStats(
        n_elements=n,
        all_finite=all_finite,
        mean_err=mean_err,
        std_err=std_err,
        ref_std=ref_std,
        nsr=nsr,
        mae=mae,
        p50_abs=p50,
        p95_abs=p95,
        p99_abs=p99,
        p999_abs=p999,
        max_abs=max_abs,
        rel_l2=rel_l2,
        cosine_sim=cosine_sim,
    )


def sample_raw_entries(
    actual,
    metal_ref,
    fp64_ref: Optional[np.ndarray] = None,
    k: int = 10,
) -> List[SampleRow]:
    """Sample first k, middle k, and last k entries of a 2D (or 1D) matrix."""
    a_np = _to_numpy_exact(actual)
    m_np = _to_numpy_exact(metal_ref)
    f_np = _to_numpy_exact(fp64_ref) if fp64_ref is not None else None

    shape = a_np.shape
    a_flat = a_np.ravel()
    m_flat = m_np.ravel()
    f_flat = f_np.ravel() if f_np is not None else None
    total = a_flat.size

    k = min(k, total)
    mid_start = max(0, (total // 2) - (k // 2))
    last_start = max(0, total - k)

    regions: List[Tuple[str, Sequence[int]]] = [
        ("first", range(0, k)),
        ("mid", range(mid_start, min(total, mid_start + k))),
        ("last", range(last_start, total)),
    ]

    rows: List[SampleRow] = []
    for region, idxs in regions:
        for flat_i in idxs:
            if len(shape) == 2:
                r_i, c_i = divmod(int(flat_i), shape[1])
            elif len(shape) == 1:
                r_i, c_i = int(flat_i), 0
            else:
                coords = np.unravel_index(int(flat_i), shape)
                r_i, c_i = int(coords[0]), int(coords[-1])

            mv = float(m_flat[flat_i])
            tv = float(a_flat[flat_i])
            if f_flat is not None:
                fv = float(f_flat[flat_i])
                rows.append(SampleRow(
                    region=region, row=r_i, col=c_i,
                    metal_val=mv, tachyon_val=tv, diff_metal=tv - mv,
                    fp64_val=fv, diff_fp64=tv - fv, metal_diff_fp64=mv - fv,
                ))
            else:
                rows.append(SampleRow(
                    region=region, row=r_i, col=c_i,
                    metal_val=mv, tachyon_val=tv, diff_metal=tv - mv,
                ))
    return rows


def format_stats_line(label: str, st: ErrorStats) -> str:
    return (
        f"  {label:18s} | rel_L2={st.rel_l2:.3e} | cos={st.cosine_sim:.6f} | "
        f"bias={st.mean_err:+.2e} | std={st.std_err:.3e} (NSR={st.nsr:.3e}) | "
        f"p50={st.p50_abs:.2e} p95={st.p95_abs:.2e} p99={st.p99_abs:.2e} "
        f"p99.9={st.p999_abs:.2e} max={st.max_abs:.2e}"
    )


def format_comparison_report(
    title: str,
    stats_vs_metal: ErrorStats,
    samples: List[SampleRow],
    stats_vs_fp64: Optional[ErrorStats] = None,
    metal_vs_fp64: Optional[ErrorStats] = None,
    show_samples: bool = True,
) -> str:
    lines = [
        "",
        "=" * 116,
        f"TEST: {title}  (N={stats_vs_metal.n_elements:,} elements, all_finite={stats_vs_metal.all_finite})",
        "-" * 116,
        format_stats_line("Tachyon vs Metal", stats_vs_metal),
    ]
    if stats_vs_fp64 is not None:
        lines.append(format_stats_line("Tachyon vs FP64", stats_vs_fp64))
    if metal_vs_fp64 is not None:
        lines.append(format_stats_line("Metal   vs FP64", metal_vs_fp64))

    if show_samples and samples:
        has_fp64 = samples[0].fp64_val is not None
        lines.append("-" * 116)
        if has_fp64:
            lines.append(
                f"  {'Region':6s} {'(row, col)':>14s} | {'Metal (raw)':>14s} | {'Tachyon (raw)':>14s} | "
                f"{'Tac - Metal':>13s} | {'FP64 (true)':>14s} | {'Tac - FP64':>13s} | {'Met - FP64':>13s}"
            )
        else:
            lines.append(
                f"  {'Region':6s} {'(row, col)':>14s} | {'Metal (raw)':>14s} | {'Tachyon (raw)':>14s} | "
                f"{'Tac - Metal':>13s}"
            )
        prev_region = None
        for s in samples:
            if prev_region is not None and s.region != prev_region:
                lines.append("  " + "." * 112)
            prev_region = s.region
            coord = f"({s.row:5d},{s.col:5d})"
            if has_fp64:
                lines.append(
                    f"  {s.region:6s} {coord:>14s} | {s.metal_val:+14.6e} | {s.tachyon_val:+14.6e} | "
                    f"{s.diff_metal:+13.4e} | {s.fp64_val:+14.6e} | {s.diff_fp64:+13.4e} | {s.metal_diff_fp64:+13.4e}"
                )
            else:
                lines.append(
                    f"  {s.region:6s} {coord:>14s} | {s.metal_val:+14.6e} | {s.tachyon_val:+14.6e} | "
                    f"{s.diff_metal:+13.4e}"
                )
    lines.append("=" * 116)
    return "\n".join(lines)


def multi_seed_summary(stats_list: List[ErrorStats]) -> dict:
    """Compute mean, sample stddev, 95% confidence interval half-width, and [min, max] across seeds."""
    k = len(stats_list)
    # Exact Student-t 95% two-sided critical values for small sample sizes
    t_crit_table = {1: 0.0, 2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}
    t_crit = t_crit_table.get(k, 1.96)

    def _agg(vals: List[float]) -> dict:
        arr = np.array(vals, dtype=np.float64)
        mean = float(np.mean(arr))
        sd = float(np.std(arr, ddof=1)) if k > 1 else 0.0
        ci95 = t_crit * sd / math.sqrt(k) if k > 1 else 0.0
        return {"mean": mean, "std": sd, "ci95": ci95, "min": float(np.min(arr)), "max": float(np.max(arr))}

    return {
        "n_seeds": k,
        "rel_l2": _agg([s.rel_l2 for s in stats_list]),
        "std_err": _agg([s.std_err for s in stats_list]),
        "nsr": _agg([s.nsr for s in stats_list]),
        "bias": _agg([s.mean_err for s in stats_list]),
        "p99_abs": _agg([s.p99_abs for s in stats_list]),
        "max_abs": _agg([s.max_abs for s in stats_list]),
        "cosine_sim": _agg([s.cosine_sim for s in stats_list]),
    }


def format_error_bar_row(label: str, agg: dict) -> str:
    r = agg["rel_l2"]
    n = agg["nsr"]
    p99 = agg["p99_abs"]
    mx_ = agg["max_abs"]
    return (
        f"  {label:30s} (S={agg['n_seeds']}) | "
        f"rel_L2={r['mean']:.3e} ± {r['ci95']:.2e} [{r['min']:.2e}..{r['max']:.2e}] | "
        f"NSR={n['mean']:.3e} ± {n['ci95']:.2e} | "
        f"p99={p99['mean']:.2e} ± {p99['ci95']:.1e} | "
        f"max={mx_['mean']:.2e} ± {mx_['ci95']:.1e}"
    )
