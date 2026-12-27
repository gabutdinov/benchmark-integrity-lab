"""Standalone report. Only aggregate fields and escaped metadata enter the HTML."""

import json
from html import escape


def pct(x):
    return "—" if x is None else f"{100 * x:.2f}%"


def pp(x):
    return "—" if x is None else f"{100 * x:+.2f} pp"


def _interval_text(r):
    if not r["requested_resamples"]:
        return "Intervals disabled by request."
    if not r["resamples"]:
        return "Intervals unavailable with fewer than two groups."
    return (
        f"Paired percentile intervals use {r['resamples']:,} bootstrap draws "
        f"over {r['clusters']:,} groups. All rows in each selected group stay together. Each row has equal weight."
    )


def _signal(name, metric, scale):
    lift = metric["lift"]
    ci = metric["lift_ci95"]
    interval = "—" if ci is None else " to ".join(f"{100 * x:+.2f}" for x in ci)
    # A fixed central zero, with one shared symmetric scale for all rows.
    width = 50 * abs(lift) / scale
    left = 50 - width if lift < 0 else 50
    color = "down" if lift < 0 else "up"
    if not metric["covered_n"]:
        color = "off"
    label = name.replace("_", " ").capitalize().replace("unicode", "Unicode")
    return f'''<tr data-rule="{escape(name)}" class="{color}">
<th scope="row">{escape(label)}<small>{escape(metric["description"])}</small></th>
<td data-label="Lift"><strong data-value="lift">{pp(lift)}</strong>
<div class="track" aria-hidden="true"><i style="left:{left:.4f}%;width:{width:.4f}%"></i></div></td>
<td data-label="95% interval (pp)"><span data-value="interval">{interval}</span></td>
<td data-label="Accuracy"><span data-value="accuracy">{pct(metric["accuracy"])}</span></td>
<td data-label="Support"><span data-value="support">{metric["covered_n"]:,}</span><small>{pct(metric["coverage"])}</small></td>
<td data-label="Unique sets"><span data-value="unique">{pct(metric["unique_choice_set_accuracy"])}</span></td></tr>'''


def _json(data):
    return escape(json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False))


def html_report(report):
    r = report
    title = escape(r["title"])
    m = r["metrics"]
    chance = pct(m["chance"]["accuracy"])
    keys = sorted(
        (k for k in m if k != "chance"), key=lambda k: (-abs(m[k]["lift"]), k)
    )
    scale = max(0.01, max(abs(m[k]["lift"]) for k in keys))
    signals = "".join(_signal(k, m[k], scale) for k in keys)
    covered = "".join(
        f'<tr><th scope="row">{escape(k[7:].replace("_", " ").capitalize())}</th>'
        f"<td>{m[k]['covered_n']:,}</td><td>{pct(m[k]['covered_accuracy'])}</td>"
        f"<td>{pct(m[k]['covered_chance'])}</td></tr>"
        for k in keys
        if k.startswith("unique_")
    )
    positions = "".join(
        f"<li><b>{int(n)} choices</b> · {p['n']:,} rows<br>"
        + " &nbsp; ".join(
            f"#{i} <b>{count:,}</b>" for i, count in enumerate(p["gold_counts"], 1)
        )
        + "</li>"
        for n, p in sorted(
            r["position_distribution"].items(), key=lambda pair: int(pair[0])
        )
    )
    d = r["duplicates"]
    exclusions = (
        ", ".join(f"{escape(k)} × {n:,}" for k, n in sorted(r["exclusions"].items()))
        or "None"
    )
    caution = " ".join(escape(x) for x in r["warnings"])
    runtime = " · ".join(
        f"{escape(k)} {escape(v)}" for k, v in sorted(r["runtime"].items())
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>{title} · Benchmark Integrity Scanner</title><style>{STYLE}</style></head>
<body><main>
<header><div class="brand"><span class="logo" aria-hidden="true">▂▅▇</span> Benchmark Integrity Scanner <span class="version">v{escape(r["version"])}</span></div>
<h1>{title}</h1>
<p>How much does a fixed choice rule change accuracy when it sees only the answer options?</p>
<div class="stats">
<div><b>{r["n"]:,}</b>Scored of {r["input_rows"]:,}</div>
<div><b>{chance}</b>Uniform baseline</div>
<div><b>{r["clusters"]:,}</b>Groups</div>
<div><b>{r["excluded_rows"]:,}</b>Excluded rows</div>
</div></header>
<aside><b>Exploratory audit.</b> No model was run. These associations cannot establish model behavior or causality.
The window rules were informed by QASC. Intervals omit adjustments for rule selection, multiple comparisons and dependencies outside the chosen groups. {caution}</aside>
<section><h2>Rule effects</h2>
<p>Ranked by absolute lift across all scored rows. Lift is accuracy minus {chance} in percentage points (pp).
Bars share a scale from −{100 * scale:.2f} to +{100 * scale:.2f} pp, centered on zero.
Support counts rows where the rule applied before fallback.</p>
<table class="signals"><thead><tr><th scope="col">Rule</th><th scope="col">Lift</th>
<th scope="col">95% interval (pp)</th><th scope="col">Accuracy</th><th scope="col">Support</th><th scope="col">Unique sets</th></tr></thead>
<tbody>{signals}</tbody></table>
<p>Tied winners split credit equally. Unique markers fall back to uniform choice unless exactly one option qualifies.
Unique sets shows accuracy after dropping all rows in repeated sets. Zero support means uniform fallback throughout. A dash means unavailable.</p>
<p>{_interval_text(r)} Grouping · {escape(r["group_policy"])}. Seed {r["seed"]}.</p></section>
<div class="pair">
<section><h2>Marker support</h2><p>Accuracy and uniform baseline on covered rows only. Small counts can produce extreme percentages.</p>
<table class="markers"><thead><tr><th>Unique marker</th><th>Rows</th><th>Accuracy</th><th>Chance</th></tr></thead><tbody>{covered}</tbody></table></section>
<section><h2>Data checks</h2><p><b>{d["rows"]:,}</b> rows in <b>{d["groups"]:,}</b> repeated groups share a normalized stem and the same unordered choices.
<b>{d["conflicting_gold_groups"]:,}</b> groups disagree on the keyed text. Removing all repeated groups leaves <b>{r["unique_choice_set_n"]:,}</b> rows.
This check misses near duplicates.</p><p><b>Exclusions</b> · {exclusions}</p>
<h3>Gold counts by position</h3><p>Positions start at #1 in display order.</p><ul>{positions}</ul>
</section></div>
<section><h2>Reproduce this audit</h2><p>{runtime} · requested draws {r["requested_resamples"]:,} · completed {r["resamples"]:,}</p>
<pre>{_json(r["source"])}</pre></section>
<footer>Generated locally · Aggregate results only · Check metadata and small groups before sharing.</footer>
</main></body></html>"""


STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f1f4f4;color:#162f39;font:15px/1.52 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1140px;margin:auto;padding:30px 22px;overflow-wrap:anywhere}
header,section,aside{border-radius:16px;padding:26px 30px}
header{background:linear-gradient(112deg,#102935,#124548);color:white}
.brand{font-weight:650;color:#b7ede2;display:flex;align-items:center;gap:10px}
.logo{letter-spacing:2px;font-size:15px;color:#63d8b9}
.version{margin-left:auto;font:13px monospace}
h1,h2,h3,p,ul{margin:0}
h1{font-size:clamp(28px,4vw,44px);line-height:1.18;margin:22px 0 6px;letter-spacing:-.04em}
header p{color:#d1e4e7}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:15px;border-top:1px solid #ffffff38;padding-top:16px;margin-top:24px;font-size:14px;color:#bed7da}
.stats b{display:block;color:white;font-size:27px;line-height:1.3}
aside{margin-top:15px;padding:15px 22px;color:#67451e;background:#fff6e6;border:1px solid #ead5b3;font-size:14px}
section{margin-top:16px;background:white;border:1px solid #d8e3e5;min-width:0}
h2{font-size:23px;letter-spacing:-.035em} h3{font-size:16px;margin-top:20px}
section p,ul{margin:7px 0 12px;color:#465e68;font-size:14px}ul{padding:0;list-style:none}li{margin-bottom:8px}
table{width:100%;border-collapse:collapse;margin:16px 0;font-size:14px}
th,td{text-align:right;padding:13px 9px;border-bottom:1px solid #e0e9ec;white-space:nowrap}
th:first-child{text-align:left;white-space:normal}
thead{color:#46606b;font-size:12px;background:#eef4f5}
tbody th{font-weight:650}
small{display:block;font-weight:400;color:#536975;font-size:12px;margin-top:3px}
.up{--tone:#08705f}.down{--tone:#a54721}.off{--tone:#66767c}
strong{color:var(--tone)}
.track{position:relative;margin:5px 0 0 auto;width:114px;height:7px;border-radius:4px;background:#edf2f4}
.track i{position:absolute;background:var(--tone);height:100%;border-radius:2px}
.track:after{content:"";position:absolute;left:50%;height:13px;top:-3px;width:1px;background:#536975}
.pair{display:grid;grid-template-columns:1.1fr 1fr;gap:16px}
.markers{font-size:13px}.markers th,.markers td{padding:9px 5px}
pre{background:#edf3f5;padding:16px;border-radius:8px;white-space:pre-wrap;overflow-wrap:anywhere;font:13px/1.55 monospace}
footer{font-size:13px;text-align:center;color:#506771;margin:22px 0 0}
@media(max-width:950px){
.pair{grid-template-columns:1fr;gap:0}
.signals,.signals tbody,.signals tr,.signals th{display:block}
.signals thead{display:none}
.signals tr{margin-bottom:12px;border:1px solid #dce5e7;border-radius:9px;overflow:hidden}
.signals th{padding:11px;background:#f2f6f7}
.signals td{display:flex;align-items:center;gap:6px;border:0;padding:5px 11px;flex-wrap:wrap}
.signals td:before{content:attr(data-label);margin-right:auto;color:#46606b;font-size:13px}
.signals small{margin:0}.track{margin:0;width:78px}
}
@media(max-width:600px){
main{padding:10px}header,section,aside{padding:16px}
.stats{grid-template-columns:1fr 1fr}.brand{font-size:12px}
.markers,.markers thead{font-size:11px}.markers td,.markers th{padding:6px 2px}
}
@media print{main{padding:0}header,.track,aside{print-color-adjust:exact}tr,pre,aside{break-inside:avoid}}
"""
