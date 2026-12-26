"""Markdown report: one table for score, uncertainty, cost and latency."""

from __future__ import annotations

from collections import defaultdict

from crucible.scoring.aggregate import (
    bootstrap_ci,
    paired_difference,
    task_pass_rates,
    weighted_score,
)


def _money(value: float) -> str:
    if value == 0:
        return "$0"
    if value < 0.01:
        return f"${value:.4f}"
    return f"${value:.2f}"


def _pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def _group(results: list[dict]) -> dict[tuple[str, str], list[dict]]:
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for result in results:
        grouped[(result["agent"], result["suite"])].append(result)
    return grouped


def summary_rows(results: list[dict], *, resamples: int = 1000) -> list[dict]:
    """Rows used by the markdown table (also handy for tests)."""
    weights = {result["task_id"]: float(result.get("weight", 1.0)) for result in results}
    rows: list[dict] = []
    for (agent, suite), group in _group(results).items():
        usable = [result for result in group if result.get("status") != "error"]
        errored = [result for result in group if result.get("status") == "error"]
        rates = task_pass_rates(usable)
        score = weighted_score(rates, weights)
        lo, hi = bootstrap_ci(rates, weights, resamples=resamples)
        passes = sum(1 for result in usable if result["passed"])
        cost = sum(float(result.get("cost_usd", 0.0)) for result in usable)
        latency = (
            sum(float(result.get("latency_s", 0.0)) for result in usable) / len(usable)
            if usable
            else 0.0
        )
        rows.append(
            {
                "agent": agent,
                "suite": suite,
                "score": score,
                "ci": (lo, hi),
                "passes": passes,
                "trials": len(usable),
                "errors": len(errored),
                "error_cost": sum(float(result.get("cost_usd", 0.0)) for result in errored),
                "unpriced": sum(
                    1
                    for result in usable
                    if result.get("pricing", "unknown") == "unknown"
                ),
                "cost": cost,
                "latency": latency,
                "rates": rates,
            }
        )
    rows.sort(key=lambda row: (-row["score"], row["cost"]))
    return rows


def render_markdown(
    results: list[dict],
    *,
    resamples: int = 1000,
    run_id: str | None = None,
    meta: dict | None = None,
) -> str:
    if not results:
        return "_No results._\n"

    rows = summary_rows(results, resamples=resamples)
    lines: list[str] = []
    if run_id:
        lines.append(f"## Run `{run_id}`")
    else:
        lines.append("## Results")

    if meta:
        seeds = meta.get("seeds")
        git = meta.get("git") or {}
        bits = []
        if seeds:
            unique = sorted(set(seeds))
            contiguous = unique == list(range(unique[0], unique[-1] + 1))
            if len(unique) == 1:
                bits.append(f"seed {unique[0]}")
            elif contiguous:
                bits.append(f"seeds {unique[0]}-{unique[-1]}")
            else:
                bits.append("seeds " + ",".join(str(seed) for seed in unique))
        if meta.get("tasks"):
            bits.append(f"{len(meta['tasks'])} tasks")
        if meta.get("model"):
            bits.append(f"model `{meta['model']}`")
        if git.get("sha"):
            bits.append(f"git `{git['sha'][:7]}`" + (" (dirty)" if git.get("dirty") else ""))
        if bits:
            lines.append("")
            lines.append(" | ".join(bits))

    lines += [
        "",
        "| Agent | Suite | Score | 95% CI | Passed | Cost | Latency |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lo, hi = row["ci"]
        lines.append(
            f"| {row['agent']} | {row['suite']} | {_pct(row['score'])} | "
            f"{_pct(lo)}-{_pct(hi)} | {row['passes']}/{row['trials']} | "
            f"{_money(row['cost'])} | {row['latency']:.2f}s |"
        )

    # Per-task breakdown: a pass rate with one seed is not a rate, so show both.
    agents = sorted({row["agent"] for row in rows})
    task_ids = sorted({result["task_id"] for result in results})
    weight_by_task = {result["task_id"]: result.get("weight", 1.0) for result in results}
    lines += [
        "",
        "### Per-task pass rate",
        "",
        "| Task | Weight | " + " | ".join(agents) + " |",
        "| --- | ---: | " + " | ".join("---:" for _ in agents) + " |",
    ]
    for task_id in task_ids:
        cells = []
        for agent in agents:
            group = [
                result
                for result in results
                if result["task_id"] == task_id
                and result["agent"] == agent
                and result.get("status") != "error"
            ]
            if not group:
                cells.append("-")
            else:
                passed = sum(1 for result in group if result["passed"])
                cells.append(f"{passed}/{len(group)}")
        weight = weight_by_task.get(task_id, 1.0)
        lines.append(f"| {task_id} | {weight:g} | " + " | ".join(cells) + " |")

    # Ranking rule: score then cost; paired difference (top - other) settles
    # comparisons within the top agent's suite.
    if len(rows) > 1:
        suite_rows = [row for row in rows if row["suite"] == rows[0]["suite"]]
        if len(suite_rows) > 1:
            lines += ["", "### Comparisons", ""]
            top = suite_rows[0]
            for row in suite_rows[1:]:
                diff = paired_difference(top["rates"], row["rates"], weights=weight_by_task)
                lo, hi = diff["ci"]
                label = (
                    "clearly better"
                    if lo > 0
                    else ("clearly worse" if hi < 0 else "not clearly different")
                )
                verdict = (
                    f"{label} (paired Δ {diff['delta']:+.2f}, "
                    f"95% CI {lo:+.2f} to {hi:+.2f})"
                )
                lines.append(f"- **{top['agent']} vs {row['agent']}:** {verdict}")

    errors = sum(1 for result in results if result.get("status") == "error")
    unpriced = sum(row["unpriced"] for row in rows)
    error_cost = sum(row["error_cost"] for row in rows)
    notes = []
    if errors:
        scored = len(results) - errors
        note = (
            f"{errors} harness/provider error(s), excluded from scores "
            f"({scored}/{len(results)} trials scored)"
        )
        if error_cost > 0:
            note += f"; ${error_cost:.4f} spent on errored trials"
        notes.append(note)
    if unpriced:
        notes.append(
            f"{unpriced} trial(s) used an unpriced model ($0 cost shown); "
            "cost ranking is not meaningful for those rows"
        )
    judged = [result for result in results if result.get("judge")]
    if judged:
        notes.append(
            f"judge rubric recorded for {len(judged)} trial(s); not run and not scored"
        )
    if notes:
        lines += ["", "_Notes: " + "; ".join(notes) + "._"]

    return "\n".join(lines) + "\n"
