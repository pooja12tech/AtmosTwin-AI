import { useState } from "react";
import {
  Area,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Activity, ArrowUpRight, Hospital, School, ShieldCheck, Wind } from "lucide-react";
import type { ExplainResponse, ForecastResponse, PollutantKey, Station } from "../types";

interface ForecastXaiDrawerProps {
  stations: Station[];
  selectedStationId: string;
  onSelectStation: (stationId: string) => void;
  selectedPollutant: PollutantKey;
  onSelectPollutant: (pollutant: PollutantKey) => void;
  forecast: ForecastResponse | null;
  explain: ExplainResponse | null;
  loading: boolean;
}

const POLLUTANT_TABS: Array<{ key: PollutantKey; label: string }> = [
  { key: "pm2_5", label: "PM2.5" },
  { key: "pm10", label: "PM10" },
  { key: "nitrogen_dioxide", label: "NO₂" },
  { key: "ozone", label: "O₃" },
  { key: "sulphur_dioxide", label: "SO₂" },
  { key: "cpcb_aqi", label: "CPCB AQI" },
];

const POLLUTANT_SHORT: Record<string, string> = {
  pm2_5: "PM2.5",
  pm10: "PM10",
  nitrogen_dioxide: "NO₂",
  ozone: "O₃",
  sulphur_dioxide: "SO₂",
  cpcb_aqi: "CPCB AQI",
};

function cpcbBadgeClass(cat?: string | null): string {
  switch (cat) {
    case "Good":
      return "border-green-500/40 bg-green-500/15 text-green-300";
    case "Satisfactory":
      return "border-lime-500/40 bg-lime-500/15 text-lime-300";
    case "Moderate":
      return "border-yellow-500/40 bg-yellow-500/15 text-yellow-200";
    case "Poor":
      return "border-orange-500/40 bg-orange-500/15 text-orange-300";
    case "Very Poor":
      return "border-red-500/40 bg-red-500/15 text-red-300";
    case "Severe":
      return "border-fuchsia-500/40 bg-fuchsia-500/15 text-fuchsia-300";
    default:
      return "border-slate-700 bg-slate-800/60 text-slate-300";
  }
}

export function ForecastXaiDrawer({
  stations,
  selectedStationId,
  onSelectStation,
  selectedPollutant,
  onSelectPollutant,
  forecast,
  explain,
  loading,
}: ForecastXaiDrawerProps) {
  const [shapHorizon, setShapHorizon] = useState<"+24h" | "+48h" | "+72h">("+24h");

  const st = forecast?.station || stations.find((s) => s.station_id === selectedStationId);
  const activeUnit = forecast?.unit ?? (selectedPollutant === "cpcb_aqi" ? "AQI" : "µg/m³");
  const activeLabel = forecast?.pollutant_label ?? POLLUTANT_SHORT[selectedPollutant] ?? "PM2.5";

  // Transform hourly series so Recharts renders [lower_90, upper_90] as a clean shaded band
  const chartData = (forecast?.hourly_series || []).map((pt) => ({
    hour: `+${pt.horizon_hour}h`,
    horizon_hour: pt.horizon_hour,
    pm25_forecast: pt.forecast_value ?? pt.pm25_forecast,
    persistence_pm25: pt.persistence_value ?? pt.persistence_pm25,
    lower_90: pt.lower_90,
    band_height: Math.max(0, Number((pt.upper_90 - pt.lower_90).toFixed(2))),
    upper_90: pt.upper_90,
  }));

  const shapBlock = explain?.local_shap_by_horizon?.[shapHorizon];
  const shapDrivers = (shapBlock?.top_drivers || []).slice(0, 8).map((d) => ({
    name: d.label.length > 26 ? `${d.label.slice(0, 24)}…` : d.label,
    fullName: d.label,
    value: d.shap_value ?? 0,
    featureValue: d.feature_value ?? 0,
  }));

  return (
    <div className="flex h-full flex-col gap-3 overflow-y-auto rounded-xl border border-slate-800/80 bg-slate-900/60 p-4 backdrop-blur">
      {/* Station Selector & Catchments Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
        <div className="flex flex-col gap-1">
          <div className="flex items-center gap-2">
            <Activity className="h-4 w-4 text-emerald-400" />
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Station Forecast & XAI Inspector
            </span>
          </div>
          <select
            aria-label="Select Delhi station"
            value={selectedStationId}
            onChange={(e) => onSelectStation(e.target.value)}
            className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-sm font-semibold text-white focus:border-emerald-500 focus:outline-none"
          >
            {stations.map((s) => (
              <option key={s.station_id} value={s.station_id}>
                {s.name} ({s.zone_type.replace("_", " ")}) — {s.latest_pm25?.toFixed(1)} µg/m³
              </option>
            ))}
          </select>
        </div>

        {st && (
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className="flex items-center gap-1 rounded-lg border border-purple-500/40 bg-purple-500/15 px-2.5 py-1 font-medium text-purple-200">
              <ShieldCheck className="h-3.5 w-3.5" /> Equity {st.equity_weight.toFixed(3)}
            </span>
            <span className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-950/70 px-2 py-1 text-slate-300">
              <School className="h-3.5 w-3.5 text-cyan-400" /> {st.schools_within_2_5km}
            </span>
            <span className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-950/70 px-2 py-1 text-slate-300">
              <Hospital className="h-3.5 w-3.5 text-rose-400" /> {st.hospitals_within_2_5km}
            </span>
          </div>
        )}
      </div>

      {/* Multi-Pollutant & CPCB AQI Switcher */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap gap-1 rounded-xl border border-slate-800 bg-slate-950/80 p-1">
          {POLLUTANT_TABS.map((tab) => (
            <button
              key={tab.key}
              onClick={() => onSelectPollutant(tab.key)}
              className={`rounded-lg px-2.5 py-1 text-[11px] font-semibold transition ${
                selectedPollutant === tab.key
                  ? tab.key === "cpcb_aqi"
                    ? "bg-amber-500/25 text-amber-200 border border-amber-400/40"
                    : "bg-emerald-500/25 text-emerald-200 border border-emerald-400/40"
                  : "text-slate-400 hover:text-slate-200 border border-transparent"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        {!loading && forecast && (
          <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
            {forecast.cpcb_category && (
              <span className={`rounded-full border px-2 py-0.5 font-semibold ${cpcbBadgeClass(forecast.cpcb_category)}`}>
                {forecast.cpcb_category}
              </span>
            )}
            {selectedPollutant === "cpcb_aqi" && forecast.dominant_pollutant && (
              <span className="rounded-full border border-cyan-500/40 bg-cyan-500/15 px-2 py-0.5 font-medium text-cyan-200">
                Dominant: {POLLUTANT_SHORT[forecast.dominant_pollutant] ?? forecast.dominant_pollutant}
              </span>
            )}
          </div>
        )}
      </div>

      {loading && (
        <div className="flex h-40 items-center justify-center text-sm text-slate-400">
          Loading 72h conformal forecast and SHAP attributions…
        </div>
      )}

      {!loading && forecast && (
        <>
          {/* Key Horizon Summary Cards */}
          <div className="grid grid-cols-3 gap-2">
            {forecast.key_horizons.map((kh) => (
              <div
                key={kh.horizon}
                className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5"
              >
                <div className="flex items-center justify-between text-[11px] text-slate-400">
                  <span className="font-semibold text-cyan-300">{kh.horizon}</span>
                  <span>Pers: {(kh.persistence_value ?? kh.persistence_pm25).toFixed(0)}</span>
                </div>
                <div className="mt-1 text-lg font-bold text-white">
                  {(kh.predicted_value ?? kh.ensemble_pm25).toFixed(1)}{" "}
                  <span className="text-[11px] font-normal text-slate-400">{activeUnit}</span>
                </div>
                <div className="text-[11px] text-emerald-300/90">
                  90% CI [{kh.lower_90.toFixed(0)}, {kh.upper_90.toFixed(0)}]
                </div>
                {selectedPollutant === "cpcb_aqi" && kh.dominant_pollutant && (
                  <div className="mt-0.5 text-[10px] text-amber-300/90">
                    Dom: {POLLUTANT_SHORT[kh.dominant_pollutant] ?? kh.dominant_pollutant}
                  </div>
                )}
              </div>
            ))}
          </div>

          {/* 72h Conformal Uncertainty Chart */}
          <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3">
            <div className="mb-2 flex items-center justify-between">
              <div>
                <h3 className="text-xs font-semibold text-slate-200">
                  72-Hour {activeLabel} Forecast & 90% Conformal Interval
                </h3>
                <p className="text-[11px] text-slate-400">
                  {forecast.uncertainty_method} · Origin {forecast.origin_ts}
                </p>
              </div>
            </div>
            <div className="h-48 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={chartData} margin={{ top: 6, right: 8, left: -18, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis
                    dataKey="hour"
                    tick={{ fill: "#94a3b8", fontSize: 10 }}
                    interval={11}
                  />
                  <YAxis tick={{ fill: "#94a3b8", fontSize: 10 }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#020617",
                      borderColor: "#334155",
                      borderRadius: "8px",
                      fontSize: "11px",
                    }}
                    formatter={(val: number, name: string) => {
                      if (name === "lower_90") return [`${val.toFixed(1)} ${activeUnit}`, "90% Lower"];
                      if (name === "band_height") return [`+${val.toFixed(1)} ${activeUnit}`, "90% Band Width"];
                      if (name === "pm25_forecast") return [`${val.toFixed(1)} ${activeUnit}`, `${activeLabel} Forecast`];
                      if (name === "persistence_pm25") return [`${val.toFixed(1)} ${activeUnit}`, "Persistence Baseline"];
                      return [val, name];
                    }}
                  />
                  <Area type="monotone" dataKey="lower_90" stackId="ci" stroke="none" fill="transparent" />
                  <Area
                    type="monotone"
                    dataKey="band_height"
                    stackId="ci"
                    stroke="none"
                    fill="#10b981"
                    fillOpacity={0.22}
                  />
                  <Line
                    type="monotone"
                    dataKey="persistence_pm25"
                    stroke="#64748b"
                    strokeDasharray="4 4"
                    dot={false}
                    strokeWidth={1.5}
                  />
                  <Line
                    type="monotone"
                    dataKey="pm25_forecast"
                    stroke="#34d399"
                    dot={false}
                    strokeWidth={2.2}
                  />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* SHAP Driver Waterfall Bar Chart */}
          <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3">
            <div className="mb-2 flex items-center justify-between gap-2">
              <div>
                <h3 className="text-xs font-semibold text-slate-200">
                  SHAP Feature Attribution ({shapHorizon})
                </h3>
                <p className="text-[11px] text-slate-400">
                  Base {shapBlock?.base_value?.toFixed(1) ?? "—"} → Pred{" "}
                  <span className="font-semibold text-emerald-300">
                    {shapBlock?.predicted_pm25?.toFixed(1) ?? "—"} µg/m³
                  </span>
                </p>
              </div>
              <div className="flex rounded-lg border border-slate-800 bg-slate-900 p-0.5 text-[11px]">
                {(["+24h", "+48h", "+72h"] as const).map((h) => (
                  <button
                    key={h}
                    onClick={() => setShapHorizon(h)}
                    className={`rounded-md px-2 py-0.5 font-medium transition ${
                      shapHorizon === h ? "bg-emerald-500/25 text-emerald-300" : "text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {h}
                  </button>
                ))}
              </div>
            </div>

            <div className="h-44 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={shapDrivers} layout="vertical" margin={{ top: 2, right: 14, left: 10, bottom: 2 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
                  <XAxis type="number" tick={{ fill: "#94a3b8", fontSize: 10 }} />
                  <YAxis
                    type="category"
                    dataKey="name"
                    width={145}
                    tick={{ fill: "#cbd5e1", fontSize: 10 }}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#020617",
                      borderColor: "#334155",
                      borderRadius: "8px",
                      fontSize: "11px",
                    }}
                    formatter={(val: number, _name, props) => [
                      `${val >= 0 ? "+" : ""}${val.toFixed(2)} µg/m³ (val=${props.payload.featureValue})`,
                      props.payload.fullName,
                    ]}
                  />
                  <Bar dataKey="value" radius={[0, 4, 4, 0]}>
                    {shapDrivers.map((entry, index) => (
                      <Cell key={`cell-${index}`} fill={entry.value >= 0 ? "#fb7185" : "#34d399"} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Upwind Contributing Stations */}
          <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3">
            <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold text-slate-200">
              <Wind className="h-3.5 w-3.5 text-cyan-400" />
              Upwind Advection Contributors
            </div>
            <div className="space-y-1.5">
              {(explain?.upwind_contributors || []).slice(0, 5).map((u) => (
                <button
                  key={u.source_id}
                  onClick={() => onSelectStation(u.source_id)}
                  className="flex w-full items-center justify-between rounded-lg border border-slate-800/90 bg-slate-900/70 px-2.5 py-1.5 text-left text-xs transition hover:border-cyan-500/40"
                >
                  <div>
                    <span className="font-medium text-slate-200">{u.source_name}</span>
                    <span className="ml-2 text-[10px] text-slate-400">
                      {u.distance_km.toFixed(1)} km · align {(u.wind_alignment * 100).toFixed(0)}%
                    </span>
                  </div>
                  <div className="flex items-center gap-2.5">
                    <span className="font-mono text-amber-300">{u.source_pm25?.toFixed(1)} µg/m³</span>
                    <span className="rounded bg-cyan-500/15 px-1.5 py-0.5 font-mono text-[10px] text-cyan-300">
                      w={u.wind_edge_weight.toFixed(3)}
                    </span>
                    <ArrowUpRight className="h-3.5 w-3.5 text-slate-500" />
                  </div>
                </button>
              ))}
            </div>
          </div>
        </>
      )}
    </div>
  );
}
