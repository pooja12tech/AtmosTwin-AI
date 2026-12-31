import { useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import { CheckCircle2, Download, FileText, HeartPulse, Play, RotateCcw, Shield, Sliders, Sparkles, Zap } from "lucide-react";
import { api } from "../api";
import type { GrapPreset, OptimizeResponse, PolicyInput, SimulateResponse } from "../types";

interface PolicyLabProps {
  policy: PolicyInput;
  onChangePolicy: (next: PolicyInput) => void;
  simulation: SimulateResponse | null;
  simLoading: boolean;
  optimization: OptimizeResponse | null;
  optLoading: boolean;
  onRunOptimize: (maxBudget: number, maxMobility: number) => void;
  onApplyBundle: (bundle: SimulateResponse) => void;
  grapPresets?: GrapPreset[];
  selectedStationId?: string;
}

const DEFAULT_GRAP_PRESETS: GrapPreset[] = [
  {
    id: "grap_stage_2",
    label: "GRAP Stage II",
    short_label: "GRAP II",
    target_stage: 2,
    summary: "DG-set curbs, higher parking fees, transit boost, and urban greening.",
    policy: {
      traffic_reduction_pct: 12,
      ev_adoption_pct: 15,
      diesel_restriction_pct: 35,
      building_efficiency_pct: 15,
      solar_grid_shift_pct: 15,
      urban_trees_thousands: 50,
    },
  },
  {
    id: "grap_stage_3",
    label: "GRAP Stage III",
    short_label: "GRAP III",
    target_stage: 3,
    summary: "BS-III/IV curbs, strict diesel DG & freight bans, hybrid schools.",
    policy: {
      traffic_reduction_pct: 25,
      ev_adoption_pct: 30,
      diesel_restriction_pct: 70,
      building_efficiency_pct: 20,
      solar_grid_shift_pct: 25,
      urban_trees_thousands: 100,
    },
  },
  {
    id: "grap_stage_4",
    label: "GRAP Stage IV",
    short_label: "GRAP IV",
    target_stage: 4,
    summary: "Emergency truck ban, 50% WFH, near-complete diesel restriction.",
    policy: {
      traffic_reduction_pct: 45,
      ev_adoption_pct: 45,
      diesel_restriction_pct: 95,
      building_efficiency_pct: 30,
      solar_grid_shift_pct: 35,
      urban_trees_thousands: 150,
    },
  },
  {
    id: "net_zero_2035",
    label: "Net-Zero 2035",
    short_label: "Net-Zero 2035",
    target_stage: 0,
    summary: "80% EVs, 75% solar grid, deep efficiency & 500k urban trees.",
    policy: {
      traffic_reduction_pct: 40,
      ev_adoption_pct: 80,
      diesel_restriction_pct: 95,
      building_efficiency_pct: 45,
      solar_grid_shift_pct: 75,
      urban_trees_thousands: 500,
    },
  },
];

const SLIDER_CONFIG: Array<{
  key: keyof PolicyInput;
  label: string;
  min: number;
  max: number;
  step: number;
  unit: string;
}> = [
  { key: "traffic_reduction_pct", label: "Traffic Volume Cut", min: 0, max: 50, step: 1, unit: "%" },
  { key: "ev_adoption_pct", label: "EV Fleet Adoption", min: 0, max: 80, step: 1, unit: "%" },
  { key: "diesel_restriction_pct", label: "Diesel Truck & DG Restriction", min: 0, max: 100, step: 2, unit: "%" },
  { key: "building_efficiency_pct", label: "Building Energy Efficiency", min: 0, max: 45, step: 1, unit: "%" },
  { key: "solar_grid_shift_pct", label: "Solar & Clean Grid Shift", min: 0, max: 75, step: 1, unit: "%" },
  { key: "urban_trees_thousands", label: "Urban Tree Plantation", min: 0, max: 500, step: 10, unit: "k trees" },
];

export const ZERO_POLICY: PolicyInput = {
  traffic_reduction_pct: 0,
  ev_adoption_pct: 0,
  diesel_restriction_pct: 0,
  building_efficiency_pct: 0,
  solar_grid_shift_pct: 0,
  urban_trees_thousands: 0,
};

export function PolicyLab({
  policy,
  onChangePolicy,
  simulation,
  simLoading,
  optimization,
  optLoading,
  onRunOptimize,
  onApplyBundle,
  grapPresets,
  selectedStationId,
}: PolicyLabProps) {
  const [maxBudget, setMaxBudget] = useState(4500);
  const [maxMobility, setMaxMobility] = useState(20);
  const [exporting, setExporting] = useState<"html" | "markdown" | null>(null);
  const presetsToShow = grapPresets && grapPresets.length > 0 ? grapPresets : DEFAULT_GRAP_PRESETS;

  const handleExportBrief = async (format: "html" | "markdown") => {
    setExporting(format);
    try {
      await api.downloadPolicyBrief({
        policy,
        max_budget_inr_crore: maxBudget,
        max_mobility_loss_pct: maxMobility,
        station_id: selectedStationId || "DL_ANAND_VIHAR",
        format,
      });
    } finally {
      setExporting(null);
    }
  };

  const sectorChartData = useMemo(() => {
    if (!simulation) return [];
    const b = simulation.baseline_co2e;
    const s = simulation.simulated_co2e;
    return [
      {
        sector: "Transport",
        Baseline: Math.round(b.transport_tonnes_day),
        Simulated: Math.round(s.transport_tonnes_day),
      },
      {
        sector: "Power/Bldg",
        Baseline: Math.round(b.power_buildings_tonnes_day),
        Simulated: Math.round(s.power_buildings_tonnes_day),
      },
      {
        sector: "Industry",
        Baseline: Math.round(b.industry_tonnes_day),
        Simulated: Math.round(s.industry_tonnes_day),
      },
    ];
  }, [simulation]);

  const protectionStats = useMemo(() => {
    if (!simulation) return { stationsImproved: 0, schoolsProtected: 0, hospitalsProtected: 0 };
    const improved = simulation.station_impacts.filter((st) => st.pm25_delta <= -3.0);
    return {
      stationsImproved: improved.length,
      schoolsProtected: improved.reduce((acc, st) => acc + st.schools_within_2_5km, 0),
      hospitalsProtected: improved.reduce((acc, st) => acc + st.hospitals_within_2_5km, 0),
    };
  }, [simulation]);

  const paretoData = useMemo(() => {
    return (optimization?.pareto_front || []).map((pt) => ({
      cost: pt.annual_cost_inr_crore,
      equityPm25: pt.equity_weighted_pm25,
      co2e: pt.co2e_tonnes_day,
      mobility: pt.mobility_loss_pct,
    }));
  }, [optimization]);

  return (
    <div className="grid h-full grid-cols-1 gap-4 overflow-y-auto pr-1 xl:grid-cols-12">
      {/* Left: What-If Policy Sliders + Simulation Outcomes */}
      <div className="flex flex-col gap-4 xl:col-span-6">
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
          <div className="mb-3 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Sliders className="h-4 w-4 text-emerald-400" />
              <h2 className="text-sm font-bold text-white">What-If Policy Simulator</h2>
            </div>
            <button
              onClick={() => onChangePolicy(ZERO_POLICY)}
              className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-slate-300 hover:border-slate-500"
            >
              <RotateCcw className="h-3 w-3" /> Reset
            </button>
          </div>

          {/* 1-Click CAQM GRAP & Net-Zero Policy Presets */}
          <div className="mb-3 flex flex-wrap items-center gap-1.5">
            <span className="mr-1 flex items-center gap-1 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
              <Zap className="h-3 w-3 text-amber-400" /> Presets:
            </span>
            {presetsToShow.map((preset) => {
              const cls =
                preset.target_stage === 4
                  ? "border-fuchsia-500/40 bg-fuchsia-500/15 text-fuchsia-200 hover:bg-fuchsia-500/25"
                  : preset.target_stage === 3
                  ? "border-red-500/40 bg-red-500/15 text-red-200 hover:bg-red-500/25"
                  : preset.target_stage === 2
                  ? "border-orange-500/40 bg-orange-500/15 text-orange-200 hover:bg-orange-500/25"
                  : "border-emerald-500/40 bg-emerald-500/15 text-emerald-200 hover:bg-emerald-500/25";
              return (
                <button
                  key={preset.id}
                  onClick={() => onChangePolicy(preset.policy)}
                  title={preset.summary}
                  className={`rounded-lg border px-2.5 py-1 text-[11px] font-semibold transition ${cls}`}
                >
                  {preset.short_label}
                </button>
              );
            })}
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            {SLIDER_CONFIG.map((cfg) => (
              <label key={cfg.key} className="flex flex-col gap-1 rounded-lg border border-slate-800/80 bg-slate-950/60 p-2.5">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-slate-200">{cfg.label}</span>
                  <span className="font-mono font-semibold text-emerald-300">
                    {policy[cfg.key].toFixed(0)} {cfg.unit}
                  </span>
                </div>
                <input
                  type="range"
                  min={cfg.min}
                  max={cfg.max}
                  step={cfg.step}
                  value={policy[cfg.key]}
                  onChange={(e) => onChangePolicy({ ...policy, [cfg.key]: Number(e.target.value) })}
                  className="h-1.5 w-full cursor-pointer accent-emerald-400"
                />
              </label>
            ))}
          </div>
        </div>

        {/* Baseline vs Simulated KPIs */}
        {simulation && (
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Baseline vs. Simulated Impact {simLoading ? "(updating…)" : ""}
              </h3>
              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  onClick={() => void handleExportBrief("html")}
                  disabled={exporting !== null}
                  className="flex items-center gap-1 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-2.5 py-1 text-[11px] font-semibold text-cyan-200 transition hover:bg-cyan-500/25 disabled:opacity-50"
                >
                  <FileText className="h-3 w-3" />
                  {exporting === "html" ? "Exporting…" : "Export Policy Brief (HTML/Print)"}
                </button>
                <button
                  onClick={() => void handleExportBrief("markdown")}
                  disabled={exporting !== null}
                  className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-[11px] font-semibold text-slate-200 transition hover:border-emerald-500/40 hover:text-emerald-200 disabled:opacity-50"
                >
                  <Download className="h-3 w-3" />
                  {exporting === "markdown" ? "Saving…" : "Download Brief (.md)"}
                </button>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-5">
              <div className="rounded-lg border border-slate-800 bg-slate-950/80 p-2.5">
                <div className="text-[11px] text-slate-400">CO2e Reduction</div>
                <div className="mt-0.5 text-lg font-bold text-cyan-300">
                  -{simulation.co2e_reduction_pct.toFixed(1)}%
                </div>
                <div className="text-[11px] text-slate-400">
                  -{simulation.co2e_reduction_tonnes_day.toLocaleString()} t/d
                </div>
              </div>

              <div className="rounded-lg border border-slate-800 bg-slate-950/80 p-2.5">
                <div className="text-[11px] text-slate-400">Equity PM2.5 Δ</div>
                <div className="mt-0.5 text-lg font-bold text-emerald-300">
                  {simulation.equity_weighted_pm25_delta.toFixed(1)}{" "}
                  <span className="text-xs font-normal">µg/m³</span>
                </div>
                <div className="text-[11px] text-slate-400">
                  {simulation.baseline_equity_weighted_pm25.toFixed(1)} → {simulation.simulated_equity_weighted_pm25.toFixed(1)}
                </div>
              </div>

              <div className="rounded-lg border border-slate-800 bg-slate-950/80 p-2.5">
                <div className="text-[11px] text-slate-400">Annual Cost</div>
                <div className="mt-0.5 text-lg font-bold text-amber-300">
                  ₹{simulation.annual_cost_inr_crore.toLocaleString()}
                </div>
                <div className="text-[11px] text-slate-400">Crore / yr</div>
              </div>

              <div className="rounded-lg border border-slate-800 bg-slate-950/80 p-2.5">
                <div className="text-[11px] text-slate-400">Mobility Impact</div>
                <div className="mt-0.5 text-lg font-bold text-rose-300">
                  {simulation.mobility_loss_pct.toFixed(1)}%
                </div>
                <div className="text-[11px] text-slate-400">
                  {protectionStats.schoolsProtected} schools / {protectionStats.hospitalsProtected} hosp
                </div>
              </div>

              <div className="rounded-lg border border-slate-800 bg-slate-950/80 p-2.5">
                <div className="text-[11px] text-slate-400">UHI Cooling</div>
                <div className="mt-0.5 text-lg font-bold text-sky-300">
                  -{(simulation.uhi_cooling_c ?? 0).toFixed(2)}{" "}
                  <span className="text-xs font-normal">°C</span>
                </div>
                <div className="text-[11px] text-slate-400">
                  {simulation.ndvi_delta && simulation.ndvi_delta > 0
                    ? `NDVI +${simulation.ndvi_delta.toFixed(4)}`
                    : "Urban heat ΔT"}
                </div>
              </div>
            </div>

            {/* Public Health & Equity Impact Strip */}
            {simulation.health_equity_impact && (
              <div
                className="mt-3 rounded-lg border border-rose-500/25 bg-rose-500/5 p-2.5"
                title={simulation.health_equity_impact.methodology_note}
              >
                <div className="mb-1.5 flex items-center justify-between text-[11px]">
                  <span className="flex items-center gap-1.5 font-semibold uppercase tracking-wider text-rose-200">
                    <HeartPulse className="h-3.5 w-3.5 text-rose-400" /> Public Health &amp; Equity Impact
                  </span>
                  <span className="text-[10px] text-slate-400">WHO RR=1.012/10µg proxy</span>
                </div>
                <div className="grid grid-cols-2 gap-2 text-xs sm:grid-cols-4">
                  <div className="rounded border border-slate-800/90 bg-slate-950/70 px-2 py-1.5">
                    <div className="text-[10px] text-slate-400">Cleaner AQI Tier</div>
                    <div className="font-mono text-sm font-bold text-emerald-300">
                      {simulation.health_equity_impact.residents_moved_cleaner_tier.toLocaleString()}
                    </div>
                    <div className="text-[10px] text-slate-500">residents shifted</div>
                  </div>
                  <div className="rounded border border-slate-800/90 bg-slate-950/70 px-2 py-1.5">
                    <div className="text-[10px] text-slate-400">POIs ≤ 200 AQI</div>
                    <div className="font-mono text-sm font-bold text-cyan-300">
                      {simulation.health_equity_impact.schools_moved_below_poor} / {simulation.health_equity_impact.hospitals_moved_below_poor}
                    </div>
                    <div className="text-[10px] text-slate-500">schools / hospitals</div>
                  </div>
                  <div className="rounded border border-slate-800/90 bg-slate-950/70 px-2 py-1.5">
                    <div className="text-[10px] text-slate-400">Equity Benefit Ratio</div>
                    <div className="font-mono text-sm font-bold text-purple-300">
                      {simulation.health_equity_impact.equity_benefit_ratio.toFixed(2)}×
                    </div>
                    <div className="text-[10px] text-slate-500">top Q vs bottom Q</div>
                  </div>
                  <div className="rounded border border-slate-800/90 bg-slate-950/70 px-2 py-1.5">
                    <div className="text-[10px] text-slate-400">Avoided ER Visits/yr</div>
                    <div className="font-mono text-sm font-bold text-rose-300">
                      ~{simulation.health_equity_impact.estimated_avoided_acute_er_visits_yr.toLocaleString()}
                    </div>
                    <div className="text-[10px] text-slate-500">acute respiratory</div>
                  </div>
                </div>
              </div>
            )}

            <div className="mt-3 h-44 w-full rounded-lg border border-slate-800 bg-slate-950/60 p-2">
              <div className="mb-1 text-[11px] font-medium text-slate-300">
                Sectoral GHG Emissions (tonnes CO2e / day)
              </div>
              <ResponsiveContainer width="100%" height="88%">
                <BarChart data={sectorChartData} margin={{ top: 4, right: 12, left: 0, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="sector" tick={{ fill: "#cbd5e1", fontSize: 11 }} />
                  <YAxis tick={{ fill: "#94a3b8", fontSize: 10 }} />
                  <Tooltip
                    contentStyle={{ backgroundColor: "#020617", borderColor: "#334155", borderRadius: "8px", fontSize: "11px" }}
                  />
                  <Bar dataKey="Baseline" fill="#475569" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Simulated" fill="#22d3ee" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}
      </div>

      {/* Right: Constrained NSGA-II Optimizer & Ranked Pareto Bundles */}
      <div className="flex flex-col gap-4 xl:col-span-6">
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Sparkles className="h-4 w-4 text-purple-400" />
              <h2 className="text-sm font-bold text-white">NSGA-II Equity-Aware Policy Optimizer</h2>
            </div>
            <button
              onClick={() => onRunOptimize(maxBudget, maxMobility)}
              disabled={optLoading}
              className="flex items-center gap-1.5 rounded-lg bg-emerald-500 px-3 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-emerald-400 disabled:opacity-60"
            >
              <Play className="h-3.5 w-3.5" />
              {optLoading ? "Optimizing…" : "Run NSGA-II Optimizer"}
            </button>
          </div>

          {/* 1-Click CAQM GRAP & Net-Zero Policy Presets */}
          <div className="mb-3 flex flex-wrap items-center gap-1.5">
            <span className="mr-1 flex items-center gap-1 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
              <Zap className="h-3 w-3 text-amber-400" /> Presets:
            </span>
            {presetsToShow.map((preset) => {
              const cls =
                preset.target_stage === 4
                  ? "border-fuchsia-500/40 bg-fuchsia-500/15 text-fuchsia-200 hover:bg-fuchsia-500/25"
                  : preset.target_stage === 3
                  ? "border-red-500/40 bg-red-500/15 text-red-200 hover:bg-red-500/25"
                  : preset.target_stage === 2
                  ? "border-orange-500/40 bg-orange-500/15 text-orange-200 hover:bg-orange-500/25"
                  : "border-emerald-500/40 bg-emerald-500/15 text-emerald-200 hover:bg-emerald-500/25";
              return (
                <button
                  key={preset.id}
                  onClick={() => onChangePolicy(preset.policy)}
                  title={preset.summary}
                  className={`rounded-lg border px-2.5 py-1 text-[11px] font-semibold transition ${cls}`}
                >
                  {preset.short_label}
                </button>
              );
            })}
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <label className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5 text-xs">
              <div className="mb-1 flex justify-between">
                <span className="text-slate-300">Max Annual Budget</span>
                <span className="font-mono font-semibold text-amber-300">₹{maxBudget.toLocaleString()} Cr</span>
              </div>
              <input
                type="range"
                min={1000}
                max={9000}
                step={250}
                value={maxBudget}
                onChange={(e) => setMaxBudget(Number(e.target.value))}
                className="h-1.5 w-full cursor-pointer accent-amber-400"
              />
            </label>
            <label className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5 text-xs">
              <div className="mb-1 flex justify-between">
                <span className="text-slate-300">Max Mobility Loss</span>
                <span className="font-mono font-semibold text-rose-300">{maxMobility}%</span>
              </div>
              <input
                type="range"
                min={5}
                max={35}
                step={1}
                value={maxMobility}
                onChange={(e) => setMaxMobility(Number(e.target.value))}
                className="h-1.5 w-full cursor-pointer accent-rose-400"
              />
            </label>
          </div>

          {/* Pareto Frontier Chart */}
          {optimization && (
            <div className="mt-3 rounded-lg border border-slate-800 bg-slate-950/60 p-3">
              <div className="mb-1 flex items-center justify-between text-[11px]">
                <span className="font-medium text-slate-300">
                  Feasible Pareto Front ({optimization.pareto_count} non-dominated portfolios)
                </span>
                <span className="text-slate-400">Cost (₹ Cr) vs. Equity-Weighted PM2.5 (µg/m³)</span>
              </div>
              <div className="h-44 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart margin={{ top: 8, right: 12, left: -12, bottom: 2 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis
                      type="number"
                      dataKey="cost"
                      name="Cost"
                      unit=" Cr"
                      tick={{ fill: "#94a3b8", fontSize: 10 }}
                    />
                    <YAxis
                      type="number"
                      dataKey="equityPm25"
                      name="Equity PM2.5"
                      domain={["auto", "auto"]}
                      tick={{ fill: "#94a3b8", fontSize: 10 }}
                    />
                    <ZAxis type="number" dataKey="co2e" range={[40, 140]} name="CO2e t/d" />
                    <Tooltip
                      cursor={{ strokeDasharray: "3 3" }}
                      contentStyle={{ backgroundColor: "#020617", borderColor: "#334155", borderRadius: "8px", fontSize: "11px" }}
                      formatter={(val: number, name: string) => [val.toFixed(1), name]}
                    />
                    <Scatter name="Pareto Portfolios" data={paretoData} fill="#a855f7" fillOpacity={0.78} />
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </div>

        {/* 3 Labeled Pareto Bundle Cards */}
        {optimization && (
          <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
            {(["Low-Cost", "Balanced", "Max-Equity"] as const).map((label) => {
              const b = optimization.bundles[label];
              if (!b) return null;
              const accent =
                label === "Low-Cost"
                  ? "border-cyan-500/40"
                  : label === "Balanced"
                  ? "border-emerald-500/50"
                  : "border-purple-500/50";
              return (
                <div key={label} className={`flex flex-col justify-between rounded-xl border ${accent} bg-slate-900/75 p-3`}>
                  <div>
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-bold text-white">{label}</span>
                      <Shield className="h-3.5 w-3.5 text-purple-300" />
                    </div>
                    <div className="mt-2 space-y-1 text-[11px] text-slate-300">
                      <div className="flex justify-between">
                        <span>Cost:</span>
                        <span className="font-mono font-semibold text-amber-300">₹{b.annual_cost_inr_crore.toFixed(0)} Cr</span>
                      </div>
                      <div className="flex justify-between">
                        <span>CO2e Cut:</span>
                        <span className="font-mono font-semibold text-cyan-300">-{b.co2e_reduction_pct.toFixed(1)}%</span>
                      </div>
                      <div className="flex justify-between">
                        <span>Equity PM2.5:</span>
                        <span className="font-mono font-semibold text-emerald-300">
                          {b.simulated_equity_weighted_pm25.toFixed(1)} ({b.equity_weighted_pm25_delta.toFixed(1)})
                        </span>
                      </div>
                      <div className="flex justify-between">
                        <span>Mobility Loss:</span>
                        <span className="font-mono">{b.mobility_loss_pct.toFixed(1)}%</span>
                      </div>
                    </div>
                    <div className="mt-2 border-t border-slate-800 pt-2 text-[10px] text-slate-400">
                      Traf {b.policy.traffic_reduction_pct.toFixed(0)}% · EV {b.policy.ev_adoption_pct.toFixed(0)}% ·
                      Diesel {b.policy.diesel_restriction_pct.toFixed(0)}% · Bldg {b.policy.building_efficiency_pct.toFixed(0)}% ·
                      Solar {b.policy.solar_grid_shift_pct.toFixed(0)}% · Trees {b.policy.urban_trees_thousands.toFixed(0)}k
                    </div>
                  </div>
                  <button
                    onClick={() => onApplyBundle(b)}
                    className="mt-3 flex w-full items-center justify-center gap-1 rounded-lg bg-slate-800 py-1.5 text-xs font-medium text-emerald-300 transition hover:bg-emerald-500/20"
                  >
                    <CheckCircle2 className="h-3.5 w-3.5" /> Apply Bundle
                  </button>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
