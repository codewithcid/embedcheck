"""Plain-text summaries of probe results (the JSON keeps everything)."""

from __future__ import annotations


def _f(x, digits: int = 6) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


def parity(res: dict, max_labels: int = 25) -> str:
    o, s = res["overall"], res["settings"]
    lines = [
        f"parity  {res['server']['url']}  api={res['server']['api']}  model={res['server']['model']}",
        f"reference {res['reference']['model']}@{(res['reference']['revision'] or '')[:10]} "
        f"pooling={res['reference']['pooling']} max_seq_length={res['reference']['max_seq_length']}",
        f"batch_size={s['batch_size']} concurrency={s['concurrency']} threshold={s['threshold']}",
        "",
        f"overall: n={o['n']} failing={o['failing']} errors={o['errors']} "
        f"cosine min={_f(o['min'])} p01={_f(o['p01'])} p50={_f(o['p50'])}",
        f"reference disputed (HF tokenizer != original SentencePiece): {o.get('reference_disputed', 0)} "
        f"texts, {o.get('disputed_and_differs', 0)} of them differ on this server (not counted as failures)",
        "",
    ]
    labs = sorted(res["labels"].items(), key=lambda kv: (kv[1]["p50"] is not None, kv[1]["p50"] or 0))
    flagged = [(k, v) for k, v in labs if v["failing"]]
    lines.append(f"labels with failures: {len(flagged)} of {len(labs)} (lowest median cosine first)")
    lines.append(f"  {'label':<28} {'n':>5} {'fail':>5} {'err':>4} {'min':>9} {'p50':>9}")
    for k, v in (flagged or labs)[:max_labels]:
        lines.append(
            f"  {k:<28} {v['n']:>5} {v['failing']:>5} {v['errors']:>4} {_f(v['min']):>9} {_f(v['p50']):>9}"
        )
    if res["worst"]:
        lines += ["", "worst items:"]
        for it in res["worst"][:10]:
            lines.append(f"  [{it['label']}] cos={_f(it['cosine'])} {'; '.join(it['problems'])[:120]}")
            lines.append(f"      {it['text'][:100]!r}")
    return "\n".join(lines)


def invariance(res: dict) -> str:
    if res.get("aborted"):
        return f"invariance ABORTED: {res['aborted']}\n" + "\n".join(str(e) for e in res["errors"][:5])
    p = res["pool"]
    lines = [
        f"invariance  {res['server']['url']}  api={res['server']['api']}  model={res['server']['model']}",
        f"pool={p['size']} texts ({p['min_chars']}-{p['max_chars']} chars)  "
        f"noise floor={res['noise_floor']:.2e}  drift tolerance={res['drift_tolerance']:.2e}",
        *(
            [f"excluded {len(p['excluded'])} text(s) the server refuses on their own (4xx)"]
            if p.get("excluded")
            else []
        ),
        f"baseline repeats bit-identical: {'yes' if res.get('baseline_bitwise_stable') else 'no'}",
        f"VERDICT: {res['verdict']}",
        "",
        f"  {'scenario':<22} {'checks':>6} {'drift':>6} {'severe':>6} {'crossed':>7} {'errors':>6} "
        f"{'dup':>5} {'max dev':>9} {'same bits':>9}",
    ]
    for r in res["scenarios"]:
        lines.append(
            f"  {r['scenario']:<22} {r['checks']:>6} {r['drift']:>6} {r['severe']:>6} {r['crossed']:>7} "
            f"{r['errors']:>6} {r['dup_mismatch']:>5} {r['max_deviation']:>9.2e} "
            f"{r.get('bit_identical', 0):>4}/{r['checks']:<4}"
        )
    if res["baseline_unhealthy"]:
        lines.append(f"\nbaseline vectors with problems: {len(res['baseline_unhealthy'])}")
    if res["findings"]:
        lines += ["", "first findings:"]
        for f in res["findings"][:8]:
            extra = f" -> matches text {f['matches_text']}" if f.get("matches_text") is not None else ""
            dev = f" dev={f['deviation']:.3e}" if "deviation" in f else ""
            lines.append(f"  {f['scenario']}: {f['kind']} text {f['text']} pos {f['position']}{dev}{extra}")
    if res["errors"]:
        lines += ["", f"request errors: {len(res['errors'])} (first: {res['errors'][0]['error'][:150]})"]
    return "\n".join(lines)


def _mib(x) -> str:
    return "-" if x is None else f"{x / 2**20:,.1f} MiB"


def soak(res: dict) -> str:
    if res.get("aborted"):
        return f"soak ABORTED: {res['aborted']} {res.get('errors')}"
    s = res["settings"]
    lines = [
        f"soak  {res['server']['url']}  api={res['server']['api']}  model={res['server']['model']}",
        f"{s['requests']} requests, concurrency {s['concurrency']}, batches of 1-{s['max_batch']}, "
        f"{res['elapsed_s']:.0f}s ({res['requests_per_s']:.1f} req/s)",
        *(
            [f"excluded {len(res['excluded'])} text(s) the server refuses on their own (4xx)"]
            if res.get("excluded")
            else []
        ),
        f"VERDICT: {res['verdict']}",
        "",
        f"errors: {res['errors']}   sentinel failures: {res['sentinel_failures']} "
        f"over {len(res['sentinel_checks'])} checkpoints",
    ]
    for name, g in res["memory_growth"].items():
        if g.get("bytes_per_1k_requests") is None:
            lines.append(f"memory[{name}]: too few samples ({g['samples_after_warmup']})")
            continue
        lines.append(
            f"memory[{name}]: {_mib(g['start_bytes'])} -> {_mib(g['end_bytes'])} "
            f"(max {_mib(g['max_bytes'])}), "
            f"{_mib(g['bytes_per_1k_requests'])} per 1k requests, slope t={g['slope_t']:.1f}"
        )
        if g.get("late_slope_t") is not None:
            lines.append(
                f"    last half: {_mib(g['late_bytes_per_1k_requests'])} per 1k requests, "
                f"t={g['late_slope_t']:.1f}"
            )
        if g.get("idle_bytes") is not None:
            lines.append(
                f"    after {res['settings'].get('idle_s', 0):.0f}s idle: {_mib(g['idle_bytes'])} "
                f"({_mib(g['retained_bytes'])} kept of the growth)"
            )
    lines.append(
        "latency p50/p99 by window: "
        + "  ".join(f"{w['p50_s'] * 1000:.0f}/{w['p99_s'] * 1000:.0f}ms" for w in res["latency_windows"])
    )
    bad = [c for c in res["sentinel_checks"] if c["failures"]]
    if bad:
        lines.append(
            f"first sentinel failure after {bad[0]['after_requests']} requests: {bad[0]['failures'][:2]}"
        )
    if res["first_errors"]:
        lines.append(f"first error: {res['first_errors'][0]}")
    return "\n".join(lines)


def limits(res: dict) -> str:
    if res.get("aborted"):
        return f"limits ABORTED: {res['aborted']}"
    lines = [
        f"limits  {res['server']['url']}  api={res['server']['api']}  model={res['server']['model']}",
        f"VERDICT: {res['verdict']}",
        "",
        f"  {'case':<36} {'status':>6} {'secs':>7} {'mem jump':>10}  findings",
    ]
    for c in res["cases"]:
        jump = "-" if c["memory_jump_bytes"] is None else f"{c['memory_jump_bytes'] / 2**20:+.0f}M"
        found = "; ".join(c["findings"])[:90]
        lines.append(f"  {c['case']:<36} {c['status']:>6} {c['seconds']:>7.2f} {jump:>10}  {found}")
    return "\n".join(lines)
