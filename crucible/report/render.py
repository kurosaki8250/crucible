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
    rows = []
    for (agent, suite), group in _group(results).items():
        usable = [result for result in group if result.get("status") != "error"]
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
                "errors": len(group) - len(usable),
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
            bits.append(f"seeds {seeds[0]}-{seeds[-1]}" if len(seeds) > 1 else f"seed {seeds[0]}")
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
        lines.append(f"| {task_id} | {weight_by_task.get(task_id, 1.0):g} | " + " | ".join(cells) + " |")

    # Ranking rule: intervals decide, paired difference settles overlaps.
    if len(rows) > 1:
        lines += ["", "### Comparisons", ""]
        by_agent = {row["agent"]: row for row in rows if row["suite"] == rows[0]["suite"]}
        top = rows[0]
        for row in rows[1:]:
            if row["suite"] != top["suite"]:
                continue
            overlap = max(row["ci"][0], top["ci"][0]) <= min(row["ci"][1], top["ci"][1])
            if not overlap:
                continue
            agent = row["agent"]
            diff = paired_difference(
                by_agent[agent]["rates"], top["rates"], weights=weight_by_task
            )
            lo, hi = diff["ci"]
            if diff["conclusive"]:
                verdict = f"clearly different (paired Δ {diff['delta']:+.2f}, 95% CI {lo:+.2f} to {hi:+.2f})"
            else:
                verdict = f"not clearly different (paired Δ {diff['delta']:+.2f}, 95% CI {lo:+.2f} to {hi:+.2f})"
            lines.append(f"- **{top['agent']} vs {agent}:** {verdict}")

    errors = sum(1 for result in results if result.get("status") == "error")
    notes = []
    if errors:
        scored = len(results) - errors
        notes.append(
            f"{errors} harness/provider error(s), excluded from scores "
            f"({scored}/{len(results)} trials scored)"
        )
    judged = [result for result in results if result.get("judge")]
    if judged:
        notes.append(
            f"judge rubric recorded for {len(judged)} trial(s); not run and not scored"
        )
    if notes:
        lines += ["", "_Notes: " + "; ".join(notes) + "._"]

    return "\n".join(lines) + "\n"
