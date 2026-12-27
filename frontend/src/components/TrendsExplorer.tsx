import { useEffect, useMemo, useState } from "react";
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
import { Calendar, TrendingUp, Wind } from "lucide-react";
import { api } from "../api";
import type { HistoryTrendsResponse, Station } from "../types";

interface TrendsExplorerProps {
  stations: Station[];
}

type MetOverlayKey =
  | "boundary_layer_height"
  | "wind_speed_10m"
  | "ventilation_index"
  | "temperature_2m";

const MET_OPTIONS: Array<{ key: MetOverlayKey; label: string; unit: string; color: string }> = [
  { key: "boundary_layer_height", label: "Boundary Layer Height", unit: "m", color: "#38bdf8" },
  { key: "wind_speed_10m", label: "Wind Speed", unit: "m/s", color: "#a78bfa" },
  { key: "ventilation_index", label: "Ventilation Index", unit: "m²/s", color: "#2dd4bf" },
  { key: "temperature_2m", label: "Temperature", unit: "°C", color: "#fb923c" },
];

const AQI_COLORS: Record<string, string> = {
  Good: "#22c55e",
  Satisfactory: "#a3e635",
  Moderate: "#facc15",
  Poor: "#f97316",
  "Very Poor": "#ef4444",
  Severe: "#c026d3",
};

export function TrendsExplorer({ stations }: TrendsExplorerProps) {
  const [stationId, setStationId] = useState<string>("");
  const [days, setDays] = useState<7 | 30 | 90>(90);
  const [granularity, setGranularity] = useState<"daily" | "hourly">("daily");
  const [metOverlay, setMetOverlay] = useState<MetOverlayKey>("boundary_layer_height");
  const [data, setData] = useState<HistoryTrendsResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    api
      .getHistoryTrends({
        station_id: stationId || null,
        days,
        granularity,
      })
      .then((res) => {
        if (!cancelled) {
          setData(res);
          setErrorMsg(null);
        }
      })
      .catch((err) => {
        if (!cancelled) setErrorMsg(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [stationId, days, granularity]);

  const activeMet = MET_OPTIONS.find((m) => m.key === metOverlay) || MET_OPTIONS[0];

  const chartData = useMemo(() => {
    return (data?.series || []).map((pt) => ({
      label: granularity === "daily" ? pt.timestamp.slice(5, 10) : pt.timestamp.slice(5, 16),
      pm2_5: pt.pm2_5,
      city_mean_pm25: pt.city_mean_pm25,
      met_val: pt[metOverlay],
    }));
  }, [data, granularity, metOverlay]);

  const zoneData = useMemo(() => {
    return (data?.zone_breakdown || []).map((z) => ({
      zone: z.zone_type.replace("_", " "),
      PM25: z.pm2_5,
      PM10: z.pm10,
      NO2: z.nitrogen_dioxide,
    }));
  }, [data]);

  return (
    <div className="flex h-full flex-col gap-3 overflow-y-auto pr-1">
      {/* Control Strip */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900/75 p-3">
        <div className="flex flex-wrap items-center gap-2.5">
          <div className="flex items-center gap-1.5 text-xs font-bold text-white">
            <TrendingUp className="h-4 w-4 text-emerald-400" />
            Historical Trend & Meteorology Explorer
          </div>

          <select
            aria-label="Select station for trends"
            value={stationId}
            onChange={(e) => setStationId(e.target.value)}
            className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100"
          >
            <option value="">All Delhi NCT (City Mean)</option>
            {stations.map((s) => (
              <option key={s.station_id} value={s.station_id}>
                {s.name} ({s.zone_type.replace("_", " ")})
              </option>
            ))}
          </select>

          <div className="flex items-center rounded-lg border border-slate-800 bg-slate-950 p-0.5 text-[11px]">
            <Calendar className="mx-1.5 h-3.5 w-3.5 text-slate-400" />
            {([7, 30, 90] as const).map((d) => (
              <button
                key={d}
                onClick={() => setDays(d)}
                className={`rounded-md px-2 py-1 font-semibold transition ${
                  days === d ? "bg-emerald-500/25 text-emerald-300" : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {d}d
              </button>
            ))}
          </div>

          <div className="flex rounded-lg border border-slate-800 bg-slate-950 p-0.5 text-[11px]">
            {(["daily", "hourly"] as const).map((g) => (
              <button
                key={g}
                onClick={() => setGranularity(g)}
                className={`rounded-md px-2.5 py-1 font-semibold capitalize transition ${
                  granularity === g ? "bg-cyan-500/25 text-cyan-200" : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {g}
              </button>
            ))}
          </div>
        </div>

        <div className="flex items-center gap-2 text-xs">
          <Wind className="h-3.5 w-3.5 text-cyan-400" />
          <select
            aria-label="Select meteorology overlay"
            value={metOverlay}
            onChange={(e) => setMetOverlay(e.target.value as MetOverlayKey)}
            className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-cyan-200"
          >
            {MET_OPTIONS.map((m) => (
              <option key={m.key} value={m.key}>
                Overlay: {m.label} ({m.unit})
              </option>
            ))}
          </select>
        </div>
      </div>

      {errorMsg && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/15 px-3 py-2 text-xs text-rose-200">
          {errorMsg}
        </div>
      )}

      {/* Empirical Meteorology Correlation Cards */}
      {data && (
        <div className="grid grid-cols-2 gap-2.5 lg:grid-cols-4">
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-2.5">
            <div className="text-[10px] uppercase tracking-wider text-slate-400">PM2.5 vs BLH (r)</div>
            <div className="mt-0.5 font-mono text-lg font-bold text-sky-300">
              {data.correlations.boundary_layer_height.toFixed(3)}
            </div>
            <div className="text-[10px] text-slate-400">Thermal inversion trapping</div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-2.5">
            <div className="text-[10px] uppercase tracking-wider text-slate-400">PM2.5 vs Wind Speed (r)</div>
            <div className="mt-0.5 font-mono text-lg font-bold text-purple-300">
              {data.correlations.wind_speed_10m.toFixed(3)}
            </div>
            <div className="text-[10px] text-slate-400">Horizontal advection flushing</div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-2.5">
            <div className="text-[10px] uppercase tracking-wider text-slate-400">PM2.5 vs Ventilation (r)</div>
            <div className="mt-0.5 font-mono text-lg font-bold text-teal-300">
              {data.correlations.ventilation_index.toFixed(3)}
            </div>
            <div className="text-[10px] text-slate-400">Combined dispersion index</div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-2.5">
            <div className="text-[10px] uppercase tracking-wider text-slate-400">PM2.5 vs Rel. Humidity (r)</div>
            <div className="mt-0.5 font-mono text-lg font-bold text-amber-300">
              {data.correlations.relative_humidity_2m.toFixed(3)}
            </div>
            <div className="text-[10px] text-slate-400">Secondary aerosol growth</div>
          </div>
        </div>
      )}

      {/* Dual-Axis Main Trend Chart */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3.5">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
          <span className="font-semibold text-slate-200">
            {data?.station_name ?? "Delhi NCT"} — PM2.5 (µg/m³) vs. {activeMet.label} ({activeMet.unit})
          </span>
          <span className="text-[11px] text-slate-400">
            {loading ? "Querying DuckDB…" : `${chartData.length} ${granularity} points (${days}d)`}
          </span>
        </div>
        <div className="h-64 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={chartData} margin={{ top: 6, right: 12, left: -12, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="label" tick={{ fill: "#94a3b8", fontSize: 10 }} minTickGap={22} />
              <YAxis yAxisId="left" tick={{ fill: "#cbd5e1", fontSize: 10 }} />
              <YAxis yAxisId="right" orientation="right" tick={{ fill: activeMet.color, fontSize: 10 }} />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#020617",
                  borderColor: "#334155",
                  borderRadius: "8px",
                  fontSize: "11px",
                }}
              />
              <Area
                yAxisId="right"
                type="monotone"
                dataKey="met_val"
                name={`${activeMet.label} (${activeMet.unit})`}
                stroke={activeMet.color}
                fill={activeMet.color}
                fillOpacity={0.14}
                strokeWidth={1.6}
              />
              {stationId && (
                <Line
                  yAxisId="left"
                  type="monotone"
                  dataKey="city_mean_pm25"
                  name="Delhi Mean PM2.5"
                  stroke="#64748b"
                  strokeDasharray="4 4"
                  dot={false}
                  strokeWidth={1.5}
                />
              )}
              <Line
                yAxisId="left"
                type="monotone"
                dataKey="pm2_5"
                name="PM2.5 (µg/m³)"
                stroke="#f97316"
                dot={false}
                strokeWidth={2.2}
              />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Bottom Grid: Diurnal Cycle + Zone Breakdown + AQI Category Distribution */}
      {data && (
        <div className="grid grid-cols-1 gap-3 lg:grid-cols-12">
          {/* 24h Diurnal Inversion Profile */}
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3 lg:col-span-5">
            <div className="mb-2 text-xs font-semibold text-slate-200">
              24-Hour Diurnal Inversion Profile (PM2.5 vs. BLH)
            </div>
            <div className="h-52 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={data.diurnal_profile} margin={{ top: 4, right: 8, left: -14, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="label" tick={{ fill: "#94a3b8", fontSize: 10 }} interval={3} />
                  <YAxis yAxisId="left" tick={{ fill: "#cbd5e1", fontSize: 10 }} />
                  <YAxis yAxisId="right" orientation="right" tick={{ fill: "#38bdf8", fontSize: 10 }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#020617",
                      borderColor: "#334155",
                      borderRadius: "8px",
                      fontSize: "11px",
                    }}
                  />
                  <Area
                    yAxisId="right"
                    type="monotone"
                    dataKey="boundary_layer_height"
                    name="BLH (m)"
                    stroke="#38bdf8"
                    fill="#38bdf8"
                    fillOpacity={0.14}
                  />
                  <Line
                    yAxisId="left"
                    type="monotone"
                    dataKey="pm2_5"
                    name="PM2.5 (µg/m³)"
                    stroke="#fb7185"
                    strokeWidth={2.2}
                    dot={false}
                  />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Zone Breakdown */}
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3 lg:col-span-4">
            <div className="mb-2 text-xs font-semibold text-slate-200">
              Zone Comparison (Mean µg/m³)
            </div>
            <div className="h-52 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={zoneData} margin={{ top: 4, right: 8, left: -14, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="zone" tick={{ fill: "#cbd5e1", fontSize: 10 }} />
                  <YAxis tick={{ fill: "#94a3b8", fontSize: 10 }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#020617",
                      borderColor: "#334155",
                      borderRadius: "8px",
                      fontSize: "11px",
                    }}
                  />
                  <Bar dataKey="PM25" name="PM2.5" fill="#f97316" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="PM10" name="PM10" fill="#eab308" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="NO2" name="NO₂" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* CPCB AQI Category Distribution */}
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3 lg:col-span-3">
            <div className="mb-2 text-xs font-semibold text-slate-200">
              CPCB AQI Distribution ({granularity})
            </div>
            <div className="h-52 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={data.aqi_distribution} layout="vertical" margin={{ top: 4, right: 12, left: 6, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
                  <XAxis type="number" unit="%" tick={{ fill: "#94a3b8", fontSize: 10 }} />
                  <YAxis type="category" dataKey="category" width={74} tick={{ fill: "#cbd5e1", fontSize: 10 }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#020617",
                      borderColor: "#334155",
                      borderRadius: "8px",
                      fontSize: "11px",
                    }}
                    formatter={(val: number, _name, props) => [
                      `${val.toFixed(1)}% (${props.payload.count} ${granularity === "daily" ? "days" : "hrs"})`,
                      props.payload.category,
                    ]}
                  />
                  <Bar dataKey="pct" radius={[0, 4, 4, 0]}>
                    {data.aqi_distribution.map((row) => (
                      <Cell key={row.category} fill={AQI_COLORS[row.category] || "#64748b"} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
