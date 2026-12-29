"""Write the results of a GPU benchmark as one HTML file with tables and charts."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any


def _short_model(model: str) -> str:
    return model.rstrip("/").split("/")[-1]


def _run_label(run: dict[str, Any]) -> str:
    return f"{_short_model(run['model'])} / {run['variant']} / {run['kernel']}"


def _report_memory_gib(row: dict[str, Any]) -> float | None:
    for key in ("model_memory_gib", "peak_allocated_gib", "peak_reserved_gib"):
        value = row.get(key)
        if isinstance(value, int | float) and value > 0:
            return float(value)
    return None


def _report_total_gpu_memory_gib(row: dict[str, Any]) -> float | None:
    for key in ("gpu_memory_delta_gib", "peak_allocated_gib", "peak_reserved_gib"):
        value = row.get(key)
        if isinstance(value, int | float) and value > 0:
            return float(value)
    return None


def _fmt(value: Any, digits: int = 2, suffix: str = "") -> str:
    if isinstance(value, int | float):
        return f"{value:.{digits}f}{suffix}"
    return "-"


def _bar_chart(
    *,
    rows: list[dict[str, Any]],
    metric: str,
    title: str,
    unit: str,
    lower_is_better: bool = False,
) -> str:
    valid = [row for row in rows if isinstance(row.get(metric), int | float)]
    if not valid:
        return f"<section><h2>{html.escape(title)}</h2><p>No successful measurements.</p></section>"

    width = 980
    row_h = 32
    label_w = 330
    chart_w = width - label_w - 110
    height = 58 + row_h * len(valid)
    max_value = max(float(row[metric]) for row in valid) or 1.0
    rank = sorted(
        valid,
        key=lambda row: float(row[metric]),
        reverse=not lower_is_better,
    )
    best_id = id(rank[0])

    bars = []
    for index, row in enumerate(valid):
        value = float(row[metric])
        y = 42 + index * row_h
        bar_w = max(2, int(chart_w * value / max_value))
        color = "#2f7d6d" if id(row) == best_id else "#5b78d6"
        label = html.escape(_run_label(row))
        value_label = html.escape(_fmt(value, 2, unit))
        bars.append(
            f'<text x="0" y="{y + 17}" class="label">{label}</text>'
            f'<rect x="{label_w}" y="{y}" width="{bar_w}" height="20" rx="3" fill="{color}" />'
            f'<text x="{label_w + bar_w + 8}" y="{y + 16}" class="value">{value_label}</text>'
        )

    axis_note = "Lower is better" if lower_is_better else "Higher is better"
    return (
        f"<section><h2>{html.escape(title)}</h2>"
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{html.escape(title)}">'
        f'<text x="0" y="20" class="axis-note">{axis_note}</text>'
        f"{''.join(bars)}</svg></section>"
    )


def _numeric(value: Any) -> float | None:
    if isinstance(value, int | float):
        return float(value)
    return None


def _fp8_speedups(rows: list[dict[str, Any]]) -> list[tuple[dict[str, Any], float]]:
    """Compare each FP8 run with the 16-bit run of the same model and kernel, slowest first."""
    speeds = {
        (row.get("model"), row.get("kernel"), str(row.get("variant"))): speed
        for row in rows
        if row.get("status") == "ok" and (speed := _numeric(row.get("generated_tokens_per_second")))
    }
    ratios = []
    for row in rows:
        key = (row.get("model"), row.get("kernel"), str(row.get("variant")))
        baseline = speeds.get((*key[:2], "bf16"))
        if key[2].startswith("fp8") and key in speeds and baseline:
            ratios.append((row, speeds[key] / baseline))
    return sorted(ratios, key=lambda item: item[1])


def _report_conclusions(payload: dict[str, Any]) -> str:
    rows = payload.get("runs", [])
    summary = payload.get("summary", {})
    config = payload.get("config", {})
    models = ", ".join(str(model) for model in config.get("models", [])) or "the selected model"
    variants = (
        ", ".join(str(variant) for variant in config.get("variants", [])) or "selected variants"
    )
    kernels = ", ".join(str(kernel) for kernel in config.get("kernels", [])) or "selected kernels"

    items = [f"This report is self-contained for {models} across {variants} on {kernels}."]

    fastest = summary.get("fastest") or {}
    if fastest:
        items.append(
            "Fastest completed run: "
            f"{_run_label(fastest)} at "
            f"{_fmt(fastest.get('generated_tokens_per_second'), suffix=' tok/s')}."
        )
    else:
        items.append("No completed run is available yet; inspect failed/skipped rows below.")

    fp8_speedups = _fp8_speedups(rows)
    if fp8_speedups:
        row, speedup = fp8_speedups[-1]
        items.append(
            "Best FP8 throughput comparison: "
            f"{_run_label(row)} measured {speedup:.2f}x the BF16 "
            "throughput for the same model and kernel."
        )
    elif any(str(row.get("variant", "")).startswith("fp8") for row in rows):
        items.append(
            "FP8 variants were included, but no successful BF16/FP8 pair was available "
            "for a direct speedup calculation."
        )

    if fp8_speedups and fp8_speedups[0][1] < 1:
        row, speedup = fp8_speedups[0]
        items.append(
            "Slowest FP8 throughput comparison: "
            f"{_run_label(row)} measured {speedup:.2f}x the BF16 "
            "throughput for the same model and kernel. This can happen on small models or "
            "short generations when FP8 quantization/KV conversion overhead is larger than "
            "the memory-bandwidth savings."
        )

    failed_runs = int(summary.get("failed_runs") or 0)
    skipped_runs = int(summary.get("skipped_runs") or 0)
    if failed_runs or skipped_runs:
        items.append(
            f"Run status: {failed_runs} failed and {skipped_runs} skipped; the Measurements "
            "table keeps the first error line beside each run."
        )

    vllm_memory_missing = any(
        row.get("status") == "ok"
        and row.get("kernel") == "vllm"
        and row.get("gpu_memory_delta_gib") is None
        and row.get("model_memory_gib") is None
        for row in rows
    )
    vllm_memory_present = any(
        row.get("status") == "ok"
        and row.get("kernel") == "vllm"
        and (row.get("gpu_memory_delta_gib") is not None or row.get("model_memory_gib") is not None)
        for row in rows
    )
    if vllm_memory_present:
        items.append(
            "For vLLM rows, Model GiB is parsed from the engine's model-loading log. "
            "GPU Delta GiB is the nvidia-smi used-memory delta, which includes the KV "
            "cache block pool and other serving allocations."
        )
    elif vllm_memory_missing:
        items.append(
            "vLLM memory cells are blank because neither the engine model-loading log nor "
            "the nvidia-smi fallback returned a usable memory measurement."
        )

    return (
        '<section><h2>Conclusions</h2><ul class="conclusions">'
        + "".join(f"<li>{html.escape(item)}</li>" for item in items)
        + "</ul></section>"
    )


def write_gpu_benchmark_report(payload: dict[str, Any], report_html: str) -> None:
    """Write a self-contained HTML report with tables and SVG plots."""

    path = Path(report_html)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = payload.get("runs", [])
    ok_rows = [row for row in rows if row.get("status") == "ok"]
    env = payload.get("environment", {})
    torch_env = env.get("torch", {}) if isinstance(env.get("torch"), dict) else {}
    summary = payload.get("summary", {})

    table_rows = []
    for row in rows:
        error = row.get("error") or ""
        table_rows.append(
            "<tr>"
            f"<td>{html.escape(_short_model(str(row.get('model', ''))))}</td>"
            f"<td>{html.escape(str(row.get('variant')))}</td>"
            f"<td>{html.escape(str(row.get('kernel')))}</td>"
            f"<td>{html.escape(str(row.get('status')))}</td>"
            f"<td>{_fmt(row.get('generated_tokens_per_second'))}</td>"
            f"<td>{_fmt(_report_total_gpu_memory_gib(row))}</td>"
            f"<td>{_fmt(row.get('model_memory_gib'))}</td>"
            f"<td>{_fmt(row.get('compression_ratio_vs_bf16'), suffix='x')}</td>"
            f"<td><code>{html.escape(error.splitlines()[0] if error else '')}</code></td>"
            "</tr>"
        )

    fastest = summary.get("fastest") or {}
    lowest = summary.get("lowest_memory") or {}
    best = summary.get("best_compression") or {}
    highlights = [
        ("Fastest", fastest, "generated_tokens_per_second", " tok/s"),
        ("Lowest memory", lowest, "memory_basis_gib", " GiB"),
        ("Best compression", best, "compression_ratio_vs_bf16", "x"),
    ]
    highlight_cards = []
    for title, row, metric, unit in highlights:
        if not row:
            continue
        highlight_cards.append(
            "<article>"
            f"<h3>{html.escape(title)}</h3>"
            f"<p>{html.escape(_run_label(row))}</p>"
            f"<strong>{_fmt(row.get(metric), suffix=unit)}</strong>"
            "</article>"
        )

    css = """
    :root {
      color-scheme: light;
      font-family: Inter, ui-sans-serif, system-ui, sans-serif;
    }
    body { margin: 0; background: #f7f8fb; color: #17202a; }
    header { background: #102033; color: white; padding: 36px 48px; }
    main { max-width: 1180px; margin: 0 auto; padding: 28px 28px 48px; }
    h1, h2, h3 { margin: 0; line-height: 1.15; }
    h1 { font-size: 34px; }
    h2 { font-size: 22px; margin-bottom: 16px; }
    h3 { font-size: 15px; color: #506070; }
    p { margin: 8px 0 0; }
    section {
      margin-top: 26px;
      background: white;
      border: 1px solid #dfe5ee;
      border-radius: 8px;
      padding: 22px;
    }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 14px;
    }
    article {
      background: #eef4f2;
      border: 1px solid #d6e5df;
      border-radius: 8px;
      padding: 16px;
    }
    article strong { display: block; margin-top: 12px; font-size: 24px; }
    .conclusions { margin: 0; padding-left: 20px; }
    .conclusions li { margin: 9px 0; }
    table { width: 100%; border-collapse: collapse; font-size: 14px; }
    th, td {
      padding: 10px 9px;
      border-bottom: 1px solid #e6ebf2;
      text-align: left;
      vertical-align: top;
    }
    th { color: #4c5c6d; font-weight: 700; background: #f2f5f8; }
    code { white-space: pre-wrap; font-size: 12px; color: #6b1f35; }
    svg { width: 100%; height: auto; display: block; }
    .label { font-size: 13px; fill: #2c3745; }
    .value, .axis-note { font-size: 12px; fill: #5d6978; }
    .meta {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
      gap: 10px;
    }
    .meta div { background: #f4f6f9; padding: 12px; border-radius: 6px; }
    """

    created = html.escape(str(env.get("created_at", "unknown")))
    device = html.escape(str(torch_env.get("device_name", "unknown")))
    cuda = html.escape(str(torch_env.get("cuda_version", "unknown")))
    torch_version = html.escape(str(torch_env.get("version", "unknown")))
    compute = html.escape(str(torch_env.get("compute_capability", "unknown")))
    highlight_html = "".join(highlight_cards) or "<p>No completed runs yet.</p>"
    conclusions_html = _report_conclusions(payload)
    chart_rows = [{**row, "report_memory_gib": _report_memory_gib(row)} for row in ok_rows]
    throughput_chart = _bar_chart(
        rows=chart_rows,
        metric="generated_tokens_per_second",
        title="Generation Throughput",
        unit=" tok/s",
    )
    memory_chart = _bar_chart(
        rows=chart_rows,
        metric="report_memory_gib",
        title="Model Memory Footprint",
        unit=" GiB",
        lower_is_better=True,
    )
    total_gpu_chart_rows = [
        {**row, "report_total_gpu_memory_gib": _report_total_gpu_memory_gib(row)} for row in ok_rows
    ]
    total_gpu_chart = _bar_chart(
        rows=total_gpu_chart_rows,
        metric="report_total_gpu_memory_gib",
        title="Total GPU Memory Delta",
        unit=" GiB",
        lower_is_better=True,
    )
    compression_chart = _bar_chart(
        rows=ok_rows,
        metric="compression_ratio_vs_bf16",
        title="Compression Ratio vs BF16 Memory Footprint",
        unit="x",
    )

    doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>GPU Compression Benchmark Report</title>
  <style>{css}</style>
</head>
<body>
  <header>
    <h1>GPU Compression Benchmark Report</h1>
    <p>Generated {created}</p>
  </header>
  <main>
    <section>
      <h2>Environment</h2>
      <div class="meta">
        <div><strong>GPU</strong><p>{device}</p></div>
        <div><strong>Compute capability</strong><p>{compute}</p></div>
        <div><strong>PyTorch</strong><p>{torch_version}</p></div>
        <div><strong>CUDA runtime</strong><p>{cuda}</p></div>
      </div>
    </section>
    {conclusions_html}
    <section>
      <h2>Highlights</h2>
      <div class="grid">{highlight_html}</div>
    </section>
    {throughput_chart}
    {memory_chart}
    {total_gpu_chart}
    {compression_chart}
    <section>
      <h2>Measurements</h2>
      <table>
        <thead>
          <tr>
            <th>Model</th><th>Variant</th><th>Kernel</th><th>Status</th>
            <th>Tok/s</th><th>GPU Delta GiB</th><th>Model GiB</th><th>Compression</th><th>Error</th>
          </tr>
        </thead>
        <tbody>{"".join(table_rows)}</tbody>
      </table>
    </section>
  </main>
</body>
</html>
"""
    path.write_text(doc, encoding="utf-8")
