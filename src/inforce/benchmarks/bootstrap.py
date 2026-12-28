"""Paired bootstrap 95% confidence intervals between two benchmark configurations."""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from inforce.benchmarks.metrics import BenchmarkMetrics


@dataclass(frozen=True)
class PairedBootstrapCI:
    """Paired bootstrap 95% confidence interval for delta = mean(B) - mean(A)."""

    metric: str
    config_a: str
    config_b: str
    n_pairs: int
    mean_a: float
    mean_b: float
    delta: float
    ci_low: float
    ci_high: float
    n_resamples: int
    seed: int
    n_clusters: int | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.n_clusters is None:
            data.pop("n_clusters", None)
        return data


def paired_bootstrap_ci(
    scores_a: Mapping[str, float],
    scores_b: Mapping[str, float],
    metric: str,
    config_a: str,
    config_b: str,
    n_resamples: int = 1000,
    seed: int = 42,
) -> PairedBootstrapCI:
    """Compute paired bootstrap 95% CI for delta = mean(B) - mean(A) on shared IDs."""
    keys = sorted(set(scores_a.keys()) & set(scores_b.keys()))
    if not keys:
        return PairedBootstrapCI(metric, config_a, config_b, 0, 0.0, 0.0, 0.0, 0.0, 0.0, n_resamples, seed)
    vals_a = [float(scores_a[k]) for k in keys]
    vals_b = [float(scores_b[k]) for k in keys]
    diffs = [b - a for a, b in zip(vals_a, vals_b)]
    n = len(diffs)
    rng = random.Random(seed)
    boot = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    lo_idx = max(0, int(0.025 * (n_resamples - 1)))
    hi_idx = min(n_resamples - 1, int(0.975 * (n_resamples - 1)))
    mean_a = sum(vals_a) / n
    mean_b = sum(vals_b) / n
    return PairedBootstrapCI(
        metric=metric,
        config_a=config_a,
        config_b=config_b,
        n_pairs=n,
        mean_a=mean_a,
        mean_b=mean_b,
        delta=mean_b - mean_a,
        ci_low=boot[lo_idx],
        ci_high=boot[hi_idx],
        n_resamples=n_resamples,
        seed=seed,
    )


def paired_cluster_bootstrap_ci(
    scores_a: Mapping[str, float],
    scores_b: Mapping[str, float],
    cluster_by_id: Mapping[str, str],
    metric: str,
    config_a: str,
    config_b: str,
    n_resamples: int = 1000,
    seed: int = 42,
) -> PairedBootstrapCI:
    """Compute document-clustered paired bootstrap 95% CI for delta = mean(B) - mean(A).

    Resamples whole clusters (documents) with replacement rather than individual questions,
    accounting for within-document correlation across multiple questions per document.
    """
    keys = sorted(set(scores_a.keys()) & set(scores_b.keys()))
    if not keys:
        return PairedBootstrapCI(
            metric, config_a, config_b, 0, 0.0, 0.0, 0.0, 0.0, 0.0, n_resamples, seed, n_clusters=0
        )

    vals_a = [float(scores_a[k]) for k in keys]
    vals_b = [float(scores_b[k]) for k in keys]
    n = len(keys)

    by_cluster: dict[str, list[float]] = {}
    for k, a, b in zip(keys, vals_a, vals_b):
        cluster_id = str(cluster_by_id.get(k, k))
        by_cluster.setdefault(cluster_id, []).append(b - a)

    cluster_stats = [(sum(diffs), len(diffs)) for _, diffs in sorted(by_cluster.items())]
    m = len(cluster_stats)
    rng = random.Random(seed)
    boot: list[float] = []
    for _ in range(n_resamples):
        total_diff = 0.0
        total_n = 0
        for _ in range(m):
            c_diff, c_n = cluster_stats[rng.randrange(m)]
            total_diff += c_diff
            total_n += c_n
        boot.append(total_diff / total_n if total_n > 0 else 0.0)
    boot.sort()

    lo_idx = max(0, int(0.025 * (n_resamples - 1)))
    hi_idx = min(n_resamples - 1, int(0.975 * (n_resamples - 1)))
    mean_a = sum(vals_a) / n
    mean_b = sum(vals_b) / n
    return PairedBootstrapCI(
        metric=metric,
        config_a=config_a,
        config_b=config_b,
        n_pairs=n,
        mean_a=mean_a,
        mean_b=mean_b,
        delta=mean_b - mean_a,
        ci_low=boot[lo_idx],
        ci_high=boot[hi_idx],
        n_resamples=n_resamples,
        seed=seed,
        n_clusters=m,
    )


def compare_configs_bootstrap(
    name_a: str,
    metrics_a: BenchmarkMetrics,
    name_b: str,
    metrics_b: BenchmarkMetrics,
    n_resamples: int = 1000,
    seed: int = 42,
) -> list[PairedBootstrapCI]:
    """Compare two BenchmarkMetrics configs across core metrics via paired bootstrap."""
    fields = ("anls", "exact_match", "recall_at_1", "recall_at_3", "recall_at_5", "mrr", "citation_correct")
    return [
        paired_bootstrap_ci(
            metrics_a.metric_map(field),
            metrics_b.metric_map(field),
            metric=field,
            config_a=name_a,
            config_b=name_b,
            n_resamples=n_resamples,
            seed=seed,
        )
        for field in fields
    ]
