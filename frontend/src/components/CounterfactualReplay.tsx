import { useEffect, useMemo } from "react";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Clock, Globe2, Pause, Play, RotateCcw, Wind, Zap } from "lucide-react";
import type {
  CounterfactualEpisode,
  CounterfactualReplayResponse,
  GrapPreset,
  PolicyInput,
  Station,
} from "../types";

interface CounterfactualReplayProps {
  stations: Station[];
  selectedStationId: string;
  onSelectStation: (stationId: string) => void;
  episodes: CounterfactualEpisode[];
  selectedEpisodeId: string;
  onSelectEpisode: (episode: CounterfactualEpisode) => void;
  activePolicy: PolicyInput;
  onSelectPolicy: (policy: PolicyInput) => void;
  grapPresets: GrapPreset[];
  replay: CounterfactualReplayResponse | null;
  loading: boolean;
  hourIndex: number;
  onChangeHourIndex: (idx: number) => void;
  isPlaying: boolean;
  onTogglePlaying: () => void;
  syncToMap: boolean;
  onToggleSyncToMap: () => void;
  onOpenMapView: () => void;
}

export function CounterfactualReplay({
  stations,
  selectedStationId,
  onSelectStation,
  episodes,
  selectedEpisodeId,
  onSelectEpisode,
  onSelectPolicy,
  grapPresets,
  replay,
  loading,
  hourIndex,
  onChangeHourIndex,
  isPlaying,
  onTogglePlaying,
  syncToMap,
  onToggleSyncToMap,
  onOpenMapView,
}: CounterfactualReplayProps) {
  const maxIdx = Math.max(0, (replay?.hourly_series.length ?? 1) - 1);
  const clampedIdx = Math.min(hourIndex, maxIdx);

  // Playback timer
  useEffect(() => {
    if (!isPlaying || !replay || replay.hourly_series.length === 0) return;
    const timer = setInterval(() => {
      onChangeHourIndex(clampedIdx >= maxIdx ? 0 : clampedIdx + 1);
    }, 550);
    return () => clearInterval(timer);
  }, [isPlaying, replay, clampedIdx, maxIdx, onChangeHourIndex]);

  const activePoint = replay?.hourly_series[clampedIdx];

  const cityChartData = useMemo(() => {
    return (replay?.hourly_series || []).map((pt) => ({
      label: pt.label,
      observed: pt.city_observed_pm25,
      counterfactual: pt.city_counterfactual_pm25,
      avoided: Math.max(0, Number((pt.city_observed_pm25 - pt.city_counterfactual_pm25).toFixed(2))),
    }));
  }, [replay]);

  const stationChartData = useMemo(() => {
    return (replay?.hourly_series || []).map((pt) => ({
      label: pt.label,
      observed: pt.station_observed_pm25,
      counterfactual: pt.station_counterfactual_pm25,
      avoided: Math.max(0, Number((pt.station_observed_pm25 - pt.station_counterfactual_pm25).toFixed(2))),
    }));
  }, [replay]);

  const presets: GrapPreset[] =
    grapPresets.length > 0
      ? grapPresets
      : [
          {
            id: "grap_stage_3",
            label: "GRAP Stage III",
            short_label: "GRAP III",
            target_stage: 3,
            summary: "Strict diesel & BS-III/IV curbs.",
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
            summary: "Emergency truck ban & 50% WFH.",
            policy: {
              traffic_reduction_pct: 45,
              ev_adoption_pct: 45,
              diesel_restriction_pct: 95,
              building_efficiency_pct: 30,
              solar_grid_shift_pct: 35,
              urban_trees_thousands: 150,
            },
          },
        ];

  return (
    <div className="flex h-full flex-col gap-3 overflow-y-auto pr-1">
      {/* Episode Cards + Policy Selector */}
      <div className="grid grid-cols-1 gap-3 xl:grid-cols-12">
        <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3 xl:col-span-8">
          {episodes.map((ep) => {
            const active = ep.episode_id === selectedEpisodeId;
            return (
              <button
                key={ep.episode_id}
                onClick={() => onSelectEpisode(ep)}
                className={`flex flex-col rounded-xl border p-3 text-left transition ${
                  active
                    ? "border-cyan-400/70 bg-cyan-500/15"
                    : "border-slate-800 bg-slate-900/70 hover:border-slate-600"
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-bold text-white">{ep.title}</span>
                  <span className="rounded-full bg-slate-800 px-2 py-0.5 text-[10px] font-semibold text-cyan-300">
                    {ep.tag}
                  </span>
                </div>
                <div className="mt-1 font-mono text-[10px] text-slate-400">
                  {ep.start_ts.slice(0, 13)} → {ep.end_ts.slice(5, 13)}
                </div>
                <div className="mt-2 flex items-center justify-between text-xs">
                  <span className="text-slate-300">
                    Peak: <strong className="font-mono text-amber-300">{ep.city_peak_pm25.toFixed(0)}</strong> µg/m³
                  </span>
                  <span className="text-[11px] text-slate-400">
                    Wind {ep.mean_wind_speed_10m.toFixed(1)} m/s
                  </span>
                </div>
              </button>
            );
          })}
        </div>

        {/* Quick Policy & Station Controls */}
        <div className="flex flex-col justify-between gap-2 rounded-xl border border-slate-800 bg-slate-900/70 p-3 xl:col-span-4">
          <div className="flex items-center justify-between gap-2">
            <span className="flex items-center gap-1 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              <Zap className="h-3.5 w-3.5 text-amber-400" /> Counterfactual Policy
            </span>
            <select
              value={selectedStationId}
              onChange={(e) => onSelectStation(e.target.value)}
              className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[11px] text-slate-200"
            >
              {stations.map((s) => (
                <option key={s.station_id} value={s.station_id}>
                  {s.name}
                </option>
              ))}
            </select>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {presets.map((p) => (
              <button
                key={p.id}
                onClick={() => onSelectPolicy(p.policy)}
                className="rounded-lg border border-emerald-500/35 bg-emerald-500/10 px-2 py-1 text-[11px] font-semibold text-emerald-200 transition hover:bg-emerald-500/20"
                title={p.summary}
              >
                {p.short_label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* KPI Summary Cards */}
      {replay && (
        <div className="grid grid-cols-2 gap-2.5 lg:grid-cols-5">
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
            <div className="text-[11px] text-slate-400">Peak Reduction</div>
            <div className="mt-0.5 text-xl font-bold text-emerald-300">
              -{replay.summary.peak_reduction_pm25.toFixed(1)}{" "}
              <span className="text-xs font-normal">µg/m³</span>
            </div>
            <div className="text-[11px] text-slate-400">
              {replay.summary.observed_peak_pm25.toFixed(0)} → {replay.summary.counterfactual_peak_pm25.toFixed(0)}
            </div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
            <div className="text-[11px] text-slate-400">Avoided Severe Hrs</div>
            <div className="mt-0.5 text-xl font-bold text-cyan-300">
              {replay.summary.avoided_severe_hours} <span className="text-xs font-normal">hrs</span>
            </div>
            <div className="text-[11px] text-slate-400">
              Hub: {replay.summary.station_avoided_severe_hours} hrs avoided
            </div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
            <div className="text-[11px] text-slate-400">Avoided Poor+ Hrs</div>
            <div className="mt-0.5 text-xl font-bold text-amber-300">
              {replay.summary.avoided_poor_hours} <span className="text-xs font-normal">hrs</span>
            </div>
            <div className="text-[11px] text-slate-400">PM2.5 &gt; 120 µg/m³</div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
            <div className="text-[11px] text-slate-400">Equity Exposure Cut</div>
            <div className="mt-0.5 text-xl font-bold text-purple-300">
              -{replay.summary.equity_exposure_reduction_pct.toFixed(1)}%
            </div>
            <div className="text-[11px] text-slate-400">School/hospital weighted</div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
            <div className="text-[11px] text-slate-400">CO2e Avoided (72h)</div>
            <div className="mt-0.5 text-xl font-bold text-sky-300">
              {Math.round(replay.summary.cumulative_co2e_avoided_tonnes).toLocaleString()}
            </div>
            <div className="text-[11px] text-slate-400">tonnes CO2e</div>
          </div>
        </div>
      )}

      {/* Playback Scrubber Bar */}
      <div className="flex flex-wrap items-center gap-3 rounded-xl border border-slate-800 bg-slate-900/80 px-4 py-3">
        <div className="flex items-center gap-1.5">
          <button
            onClick={onTogglePlaying}
            className="flex h-8 w-8 items-center justify-center rounded-lg bg-emerald-500 text-slate-950 transition hover:bg-emerald-400"
            aria-label={isPlaying ? "Pause replay" : "Play replay"}
          >
            {isPlaying ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
          </button>
          <button
            onClick={() => onChangeHourIndex(0)}
            className="flex h-8 w-8 items-center justify-center rounded-lg border border-slate-700 bg-slate-950 text-slate-300 hover:text-white"
            aria-label="Reset replay"
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>
        </div>

        <div className="flex min-w-[200px] flex-1 flex-col gap-1">
          <div className="flex items-center justify-between text-[11px]">
            <span className="flex items-center gap-1.5 font-mono text-cyan-300">
              <Clock className="h-3.5 w-3.5" />
              {activePoint ? `${activePoint.label} · ${activePoint.timestamp}` : "Loading episode…"}
            </span>
            {activePoint && (
              <span className="flex items-center gap-2 text-slate-400">
                <Wind className="h-3 w-3 text-cyan-400" />
                {activePoint.wind_speed_10m.toFixed(1)} m/s @ {activePoint.wind_direction_10m.toFixed(0)}° · BLH{" "}
                {activePoint.boundary_layer_height.toFixed(0)} m
              </span>
            )}
          </div>
          <input
            type="range"
            min={0}
            max={maxIdx}
            step={1}
            value={clampedIdx}
            onChange={(e) => onChangeHourIndex(Number(e.target.value))}
            className="h-1.5 w-full cursor-pointer accent-cyan-400"
          />
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={onToggleSyncToMap}
            className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-semibold transition ${
              syncToMap
                ? "border-cyan-400/60 bg-cyan-500/20 text-cyan-200"
                : "border-slate-700 bg-slate-950 text-slate-400"
            }`}
          >
            <Globe2 className="h-3.5 w-3.5" /> Sync Replay Hour to Map: {syncToMap ? "ON" : "OFF"}
          </button>
          {syncToMap && (
            <button
              onClick={onOpenMapView}
              className="rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-1.5 text-xs font-semibold text-emerald-200 hover:bg-emerald-500/25"
            >
              View on 2.5D Map
            </button>
          )}
        </div>
      </div>

      {/* Dual Observed vs. Counterfactual Twin Charts */}
      {loading && (
        <div className="flex h-48 items-center justify-center rounded-xl border border-slate-800 bg-slate-900/50 text-sm text-slate-400">
          Simulating counterfactual hourly wind advection & accumulation dynamics…
        </div>
      )}

      {!loading && replay && (
        <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
            <div className="mb-2 flex items-center justify-between text-xs">
              <span className="font-semibold text-slate-200">Delhi City Mean PM2.5 — Observed vs. Twin</span>
              <span className="text-[11px] text-emerald-300">Shaded = Avoided PM2.5</span>
            </div>
            <div className="h-60 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={cityChartData} margin={{ top: 6, right: 12, left: -12, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="label" tick={{ fill: "#94a3b8", fontSize: 10 }} interval={11} />
                  <YAxis tick={{ fill: "#94a3b8", fontSize: 10 }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#020617",
                      borderColor: "#334155",
                      borderRadius: "8px",
                      fontSize: "11px",
                    }}
                  />
                  <Area type="monotone" dataKey="counterfactual" stackId="cf" stroke="none" fill="transparent" />
                  <Area type="monotone" dataKey="avoided" stackId="cf" stroke="none" fill="#10b981" fillOpacity={0.22} />
                  <Line type="monotone" dataKey="observed" stroke="#fb7185" strokeWidth={2} dot={false} name="Observed" />
                  <Line type="monotone" dataKey="counterfactual" stroke="#34d399" strokeWidth={2.2} dot={false} name="Counterfactual Twin" />
                  <ReferenceLine x={`+${clampedIdx}h`} stroke="#22d3ee" strokeDasharray="3 3" />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
            <div className="mb-2 flex items-center justify-between text-xs">
              <span className="font-semibold text-slate-200">
                {replay.station_name} PM2.5 — Observed vs. Twin
              </span>
              <span className="text-[11px] text-amber-300">
                Peak {replay.summary.station_observed_peak_pm25.toFixed(0)} → {replay.summary.station_counterfactual_peak_pm25.toFixed(0)} µg/m³
              </span>
            </div>
            <div className="h-60 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={stationChartData} margin={{ top: 6, right: 12, left: -12, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="label" tick={{ fill: "#94a3b8", fontSize: 10 }} interval={11} />
                  <YAxis tick={{ fill: "#94a3b8", fontSize: 10 }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#020617",
                      borderColor: "#334155",
                      borderRadius: "8px",
                      fontSize: "11px",
                    }}
                  />
                  <Area type="monotone" dataKey="counterfactual" stackId="cf2" stroke="none" fill="transparent" />
                  <Area type="monotone" dataKey="avoided" stackId="cf2" stroke="none" fill="#22d3ee" fillOpacity={0.22} />
                  <Line type="monotone" dataKey="observed" stroke="#f97316" strokeWidth={2} dot={false} name="Observed" />
                  <Line type="monotone" dataKey="counterfactual" stroke="#22d3ee" strokeWidth={2.2} dot={false} name="Counterfactual Twin" />
                  <ReferenceLine x={`+${clampedIdx}h`} stroke="#22d3ee" strokeDasharray="3 3" />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
