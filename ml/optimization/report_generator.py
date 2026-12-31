"""1-Click Downloadable Policy Brief Generator (HTML Print-to-PDF, Markdown, JSON).

Produces clean, executive-ready Delhi NCT air-quality & decarbonization briefs
combining What-If simulation outcomes, public-health & equity impact proxies,
NSGA-II Pareto bundles, CAQM GRAP status, and optional hub-level XAI highlights.
"""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from typing import Any


def build_policy_brief_payload(
    simulation: dict[str, Any],
    optimization: dict[str, Any],
    grap_alerts: dict[str, Any] | None = None,
    station_forecast: dict[str, Any] | None = None,
    station_explain: dict[str, Any] | None = None,
    data_source_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a canonical structured policy brief dictionary."""
    health = simulation.get("health_equity_impact") or {}
    pol = simulation.get("policy") or {}
    top_stations = sorted(
        simulation.get("station_impacts") or [],
        key=lambda s: float(s.get("pm25_delta", 0.0)),
    )[:6]

    shap_drivers = []
    if station_explain:
        shap_drivers = (
            (station_explain.get("local_shap_by_horizon") or {})
            .get("+24h", {})
            .get("top_drivers", [])[:5]
        )

    return {
        "title": "AtmosTwin AI — Delhi NCT Air Quality & Decarbonization Policy Brief",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "policy_levers": pol,
        "headline_impacts": {
            "co2e_reduction_tonnes_day": simulation.get("co2e_reduction_tonnes_day"),
            "co2e_reduction_pct": simulation.get("co2e_reduction_pct"),
            "baseline_equity_weighted_pm25": simulation.get("baseline_equity_weighted_pm25"),
            "simulated_equity_weighted_pm25": simulation.get("simulated_equity_weighted_pm25"),
            "equity_weighted_pm25_delta": simulation.get("equity_weighted_pm25_delta"),
            "pm25_delta_mean": simulation.get("pm25_delta_mean"),
            "ndvi_delta": simulation.get("ndvi_delta"),
            "green_cover_gain_pct": simulation.get("green_cover_gain_pct"),
            "uhi_cooling_c": simulation.get("uhi_cooling_c"),
            "annual_cost_inr_crore": simulation.get("annual_cost_inr_crore"),
            "mobility_loss_pct": simulation.get("mobility_loss_pct"),
        },
        "health_equity_impact": health,
        "optimization_constraints": optimization.get("constraints") or {},
        "pareto_bundles": {
            name: {
                "annual_cost_inr_crore": b.get("annual_cost_inr_crore"),
                "co2e_reduction_pct": b.get("co2e_reduction_pct"),
                "equity_weighted_pm25_delta": b.get("equity_weighted_pm25_delta"),
                "mobility_loss_pct": b.get("mobility_loss_pct"),
                "uhi_cooling_c": b.get("uhi_cooling_c"),
                "policy": b.get("policy"),
            }
            for name, b in (optimization.get("bundles") or {}).items()
        },
        "grap_status": {
            "current_stage": grap_alerts.get("current_grap_stage"),
            "forecast_upper_stage": grap_alerts.get("forecast_upper_grap_stage"),
            "early_warning_count": grap_alerts.get("early_warning_count"),
            "recommended_interventions": (grap_alerts.get("recommended_interventions") or [])[:4],
        }
        if grap_alerts
        else None,
        "focus_station": {
            "station_id": (station_forecast.get("station") or {}).get("station_id"),
            "name": (station_forecast.get("station") or {}).get("name"),
            "key_horizons": station_forecast.get("key_horizons") or [],
            "top_shap_drivers_24h": shap_drivers,
        }
        if station_forecast
        else None,
        "top_benefiting_hubs": top_stations,
        "data_source_summary": data_source_summary or {},
    }


def render_policy_brief_markdown(brief: dict[str, Any]) -> str:
    hi = brief["headline_impacts"]
    he = brief["health_equity_impact"]
    pol = brief["policy_levers"]
    lines = [
        f"# {brief['title']}",
        "",
        f"**Generated UTC:** `{brief['generated_utc']}`",
        "",
        "## 1. Selected Policy Portfolio",
        "",
        "| Lever | Setting |",
        "| :--- | :---: |",
        f"| Traffic Volume Reduction | {pol.get('traffic_reduction_pct', 0)}% |",
        f"| EV Fleet Adoption | {pol.get('ev_adoption_pct', 0)}% |",
        f"| Diesel Truck & DG Restriction | {pol.get('diesel_restriction_pct', 0)}% |",
        f"| Building Energy Efficiency | {pol.get('building_efficiency_pct', 0)}% |",
        f"| Solar & Clean Grid Shift | {pol.get('solar_grid_shift_pct', 0)}% |",
        f"| Urban Tree Plantation | {pol.get('urban_trees_thousands', 0)}k trees |",
        "",
        "## 2. Headline Climate, Air-Quality & Thermal Impacts",
        "",
        "> **Scientific Separation Note:** Local particulate dispersion (µg/m³) and sectoral GHG emissions (tonnes CO₂e/day) are modeled independently.",
        "",
        "| Metric | Outcome |",
        "| :--- | :---: |",
        f"| CO₂e Reduction | **{hi.get('co2e_reduction_pct', 0)}%** ({hi.get('co2e_reduction_tonnes_day', 0):,.1f} t/day) |",
        f"| Equity-Weighted PM2.5 Δ | **{hi.get('equity_weighted_pm25_delta', 0):+.2f} µg/m³** ({hi.get('baseline_equity_weighted_pm25')} → {hi.get('simulated_equity_weighted_pm25')}) |",
        f"| City Mean PM2.5 Δ | {hi.get('pm25_delta_mean', 0):+.2f} µg/m³ |",
        f"| Urban Heat Island Cooling | **-{hi.get('uhi_cooling_c', 0):.2f} °C** |",
        f"| NDVI / Green Cover Gain | +{hi.get('ndvi_delta', 0):.4f} NDVI (+{hi.get('green_cover_gain_pct', 0):.2f}%) |",
        f"| Annual Implementation Cost | ₹{hi.get('annual_cost_inr_crore', 0):,.2f} Cr/yr |",
        f"| Citizen Mobility Impact | {hi.get('mobility_loss_pct', 0):.1f}% |",
        "",
        "## 3. Public-Health & Environmental Equity Impact",
        "",
        "| Indicator | Estimate |",
        "| :--- | :---: |",
        f"| Residents Moved to Cleaner AQI Tier | **{he.get('residents_moved_cleaner_tier', 0):,}** |",
        f"| Schools Moved Below Poor (≤200 AQI) | **{he.get('schools_moved_below_poor', 0)}** |",
        f"| Hospitals Moved Below Poor (≤200 AQI) | **{he.get('hospitals_moved_below_poor', 0)}** |",
        f"| Equity Benefit Ratio (Top Q / Bottom Q) | **{he.get('equity_benefit_ratio', 0):.2f}×** |",
        f"| Clean-Air Person-Days Gained / yr | {he.get('clean_air_person_days_gained_yr', 0):,} |",
        f"| Estimated Avoided Acute ER Visits / yr | **{he.get('estimated_avoided_acute_er_visits_yr', 0):,}** |",
        "",
        f"*{he.get('methodology_note', '')}*",
        "",
        "## 4. Constrained NSGA-II Pareto Policy Bundles",
        "",
        f"Constraints: Budget ≤ ₹{brief['optimization_constraints'].get('max_budget_inr_crore', 0):,.0f} Cr/yr · Mobility Loss ≤ {brief['optimization_constraints'].get('max_mobility_loss_pct', 0)}%",
        "",
        "| Bundle | Cost (₹ Cr/yr) | CO₂e Cut | Equity PM2.5 Δ | UHI Cooling | Mobility Loss |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, b in brief["pareto_bundles"].items():
        lines.append(
            f"| **{name}** | ₹{b['annual_cost_inr_crore']:,.0f} | -{b['co2e_reduction_pct']}% | "
            f"{b['equity_weighted_pm25_delta']:+.2f} µg/m³ | -{b.get('uhi_cooling_c', 0):.2f} °C | {b['mobility_loss_pct']}% |"
        )

    if brief.get("grap_status"):
        gs = brief["grap_status"]
        lines.extend(
            [
                "",
                "## 5. CAQM GRAP Early-Warning Context",
                "",
                f"- **Current City Stage:** {gs['current_stage']}",
                f"- **72h Conformal Upper Stage:** {gs['forecast_upper_stage']} ({gs['early_warning_count']} alerted hubs)",
            ]
        )
        for item in gs["recommended_interventions"]:
            lines.append(f"- {item}")

    lines.extend(["", "## 6. Top Benefiting Monitoring Hubs", "", "| Station | Zone | Equity Weight | Baseline PM2.5 | Simulated PM2.5 | Δ PM2.5 |", "| :--- | :--- | :---: | :---: | :---: | :---: |"])
    for st in brief["top_benefiting_hubs"]:
        lines.append(
            f"| {st['name']} | {st['zone_type']} | {st['equity_weight']:.3f} | "
            f"{st['baseline_pm25']:.1f} | {st['simulated_pm25']:.1f} | **{st['pm25_delta']:+.1f}** |"
        )
    lines.append("")
    return "\n".join(lines)


def render_policy_brief_html(brief: dict[str, Any]) -> str:
    esc = html.escape
    hi = brief["headline_impacts"]
    he = brief["health_equity_impact"]
    pol = brief["policy_levers"]

    bundle_rows = "\n".join(
        f"<tr><td><strong>{esc(name)}</strong></td>"
        f"<td>₹{b['annual_cost_inr_crore']:,.0f}</td>"
        f"<td>-{b['co2e_reduction_pct']}%</td>"
        f"<td>{b['equity_weighted_pm25_delta']:+.2f} µg/m³</td>"
        f"<td>-{b.get('uhi_cooling_c', 0):.2f} °C</td>"
        f"<td>{b['mobility_loss_pct']}%</td></tr>"
        for name, b in brief["pareto_bundles"].items()
    )

    hub_rows = "\n".join(
        f"<tr><td>{esc(str(st['name']))}</td><td>{esc(str(st['zone_type']).replace('_', ' '))}</td>"
        f"<td>{st['equity_weight']:.3f}</td><td>{st['baseline_pm25']:.1f}</td>"
        f"<td>{st['simulated_pm25']:.1f}</td><td><strong>{st['pm25_delta']:+.1f}</strong></td></tr>"
        for st in brief["top_benefiting_hubs"]
    )

    grap_html = ""
    if brief.get("grap_status"):
        gs = brief["grap_status"]
        acts = "".join(f"<li>{esc(a)}</li>" for a in gs["recommended_interventions"])
        grap_html = f"""
        <section>
          <h2>5. CAQM GRAP Early-Warning Status</h2>
          <p><strong>Current Stage:</strong> {esc(str(gs['current_stage']))} &nbsp;|&nbsp;
             <strong>72h 90% Upper Trigger:</strong> {esc(str(gs['forecast_upper_stage']))}
             ({gs['early_warning_count']} alerted hubs)</p>
          <ul>{acts}</ul>
        </section>
        """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{esc(brief['title'])}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #0f172a; margin: 0; padding: 28px; background: #f8fafc; }}
  .sheet {{ max-width: 920px; margin: 0 auto; background: #ffffff; border: 1px solid #cbd5e1; border-radius: 12px; overflow: hidden; box-shadow: 0 10px 30px rgba(15,23,42,0.08); }}
  header {{ background: #0f172a; color: #f8fafc; padding: 24px 28px; display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; }}
  header h1 {{ margin: 0; font-size: 20px; }}
  header p {{ margin: 6px 0 0; font-size: 12px; color: #94a3b8; }}
  .print-btn {{ background: #10b981; color: #022c22; border: 0; border-radius: 8px; padding: 8px 14px; font-weight: 700; cursor: pointer; font-size: 12px; }}
  main {{ padding: 24px 28px; }}
  h2 {{ font-size: 14px; text-transform: uppercase; letter-spacing: 0.05em; color: #0f766e; border-bottom: 1px solid #e2e8f0; padding-bottom: 6px; margin-top: 22px; }}
  .grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin-top: 10px; }}
  .kpi {{ border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px 12px; background: #f8fafc; }}
  .kpi .lbl {{ font-size: 10px; text-transform: uppercase; color: #64748b; }}
  .kpi .val {{ font-size: 18px; font-weight: 700; color: #0f172a; margin-top: 2px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 12px; }}
  th, td {{ border-bottom: 1px solid #e2e8f0; padding: 8px 10px; text-align: left; }}
  th {{ background: #f1f5f9; font-size: 11px; text-transform: uppercase; color: #475569; }}
  .note {{ font-size: 11px; color: #475569; background: #ecfeff; border-left: 3px solid #06b6d4; padding: 10px 12px; border-radius: 4px; margin-top: 12px; }}
  footer {{ font-size: 11px; color: #64748b; padding: 14px 28px; border-top: 1px solid #e2e8f0; background: #f8fafc; }}
  @media print {{
    body {{ background: #fff; padding: 0; }}
    .sheet {{ box-shadow: none; border: 0; max-width: 100%; }}
    .print-btn {{ display: none; }}
    section {{ break-inside: avoid; }}
  }}
</style>
</head>
<body>
<div class="sheet">
  <header>
    <div>
      <h1>{esc(brief['title'])}</h1>
      <p>Generated UTC: {esc(brief['generated_utc'])} · Print to PDF via Ctrl+P / Print Button</p>
    </div>
    <button class="print-btn" onclick="window.print()">Print / Save PDF</button>
  </header>
  <main>
    <section>
      <h2>1. Headline Climate, Air-Quality &amp; Thermal Impacts</h2>
      <div class="grid">
        <div class="kpi"><div class="lbl">CO₂e Reduction</div><div class="val">-{hi.get('co2e_reduction_pct', 0)}%</div></div>
        <div class="kpi"><div class="lbl">Equity PM2.5 Δ</div><div class="val">{hi.get('equity_weighted_pm25_delta', 0):+.2f} µg/m³</div></div>
        <div class="kpi"><div class="lbl">UHI Cooling</div><div class="val">-{hi.get('uhi_cooling_c', 0):.2f} °C</div></div>
        <div class="kpi"><div class="lbl">Annual Cost</div><div class="val">₹{hi.get('annual_cost_inr_crore', 0):,.0f} Cr</div></div>
      </div>
      <table>
        <thead><tr><th>Policy Lever</th><th>Value</th><th>Policy Lever</th><th>Value</th></tr></thead>
        <tbody>
          <tr><td>Traffic Reduction</td><td>{pol.get('traffic_reduction_pct', 0)}%</td><td>Building Efficiency</td><td>{pol.get('building_efficiency_pct', 0)}%</td></tr>
          <tr><td>EV Adoption</td><td>{pol.get('ev_adoption_pct', 0)}%</td><td>Solar Grid Shift</td><td>{pol.get('solar_grid_shift_pct', 0)}%</td></tr>
          <tr><td>Diesel Restriction</td><td>{pol.get('diesel_restriction_pct', 0)}%</td><td>Urban Trees</td><td>{pol.get('urban_trees_thousands', 0)}k trees</td></tr>
        </tbody>
      </table>
      <div class="note"><strong>Scientific Separation:</strong> Local particulate dispersion (µg/m³) and sectoral GHG emissions (tonnes CO₂e/day) are modeled independently.</div>
    </section>

    <section>
      <h2>2. Public-Health &amp; Environmental Equity Impact</h2>
      <div class="grid">
        <div class="kpi"><div class="lbl">Residents Cleaner Tier</div><div class="val">{he.get('residents_moved_cleaner_tier', 0):,}</div></div>
        <div class="kpi"><div class="lbl">Schools &le; 200 AQI</div><div class="val">{he.get('schools_moved_below_poor', 0)}</div></div>
        <div class="kpi"><div class="lbl">Equity Benefit Ratio</div><div class="val">{he.get('equity_benefit_ratio', 0):.2f}×</div></div>
        <div class="kpi"><div class="lbl">Avoided ER Visits / yr</div><div class="val">{he.get('estimated_avoided_acute_er_visits_yr', 0):,}</div></div>
      </div>
      <div class="note">{esc(str(he.get('methodology_note', '')))}</div>
    </section>

    <section>
      <h2>3. Constrained NSGA-II Pareto Bundles</h2>
      <p style="font-size:12px;color:#475569">Budget &le; ₹{brief['optimization_constraints'].get('max_budget_inr_crore', 0):,.0f} Cr/yr &nbsp;|&nbsp; Mobility Loss &le; {brief['optimization_constraints'].get('max_mobility_loss_pct', 0)}%</p>
      <table>
        <thead><tr><th>Bundle</th><th>Cost (₹ Cr/yr)</th><th>CO₂e Cut</th><th>Equity PM2.5 Δ</th><th>UHI Cooling</th><th>Mobility Loss</th></tr></thead>
        <tbody>{bundle_rows}</tbody>
      </table>
    </section>

    <section>
      <h2>4. Top Benefiting Monitoring Hubs</h2>
      <table>
        <thead><tr><th>Station</th><th>Zone</th><th>Equity</th><th>Baseline PM2.5</th><th>Simulated PM2.5</th><th>Δ PM2.5</th></tr></thead>
        <tbody>{hub_rows}</tbody>
      </table>
    </section>

    {grap_html}
  </main>
  <footer>
    AtmosTwin AI · Equity-Aware Spatio-Temporal Digital Twin for Delhi NCT · All numeric figures generated directly from backend models.
  </footer>
</div>
</body>
</html>"""


def render_policy_brief(brief: dict[str, Any], fmt: str = "html") -> tuple[str, str, str]:
    """Return (content, media_type, filename) for requested format."""
    fmt_low = fmt.lower()
    if fmt_low == "markdown":
        return render_policy_brief_markdown(brief), "text/markdown; charset=utf-8", "atmostwin-policy-brief.md"
    if fmt_low == "json":
        return json.dumps(brief, indent=2), "application/json; charset=utf-8", "atmostwin-policy-brief.json"
    return render_policy_brief_html(brief), "text/html; charset=utf-8", "atmostwin-policy-brief.html"
