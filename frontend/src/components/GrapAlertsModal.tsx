import { AlertTriangle, Hospital, Play, School, ShieldAlert, X } from "lucide-react";
import type { GrapAlertsResponse, GrapPreset } from "../types";

interface GrapAlertsModalProps {
  open: boolean;
  onClose: () => void;
  grapData: GrapAlertsResponse | null;
  onSimulatePreset: (preset: GrapPreset, stationId?: string) => void;
}

function stageBadgeClasses(stageNum: number): string {
  if (stageNum >= 4) return "border-fuchsia-500/50 bg-fuchsia-500/20 text-fuchsia-200";
  if (stageNum === 3) return "border-red-500/50 bg-red-500/20 text-red-200";
  if (stageNum === 2) return "border-orange-500/50 bg-orange-500/20 text-orange-200";
  if (stageNum === 1) return "border-yellow-500/50 bg-yellow-500/20 text-yellow-200";
  return "border-emerald-500/40 bg-emerald-500/15 text-emerald-200";
}

export function GrapAlertsModal({ open, onClose, grapData, onSimulatePreset }: GrapAlertsModalProps) {
  if (!open || !grapData) return null;

  const findPreset = (id: string) =>
    grapData.presets.find((p) => p.id === id) || grapData.presets[0];

  const cityPreset = findPreset(grapData.recommended_preset_id);

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/75 p-4 backdrop-blur-sm">
      <div className="flex max-h-[86vh] w-full max-w-3xl flex-col overflow-hidden rounded-2xl border border-slate-700 bg-slate-900 shadow-2xl">
        {/* Header */}
        <div className="flex items-start justify-between gap-3 border-b border-slate-800 bg-slate-950/80 p-4">
          <div>
            <div className="flex items-center gap-2">
              <AlertTriangle className="h-5 w-5 text-amber-400" />
              <h2 className="text-base font-bold text-white">CAQM GRAP Early-Warning Console</h2>
              <span className={`rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${stageBadgeClasses(grapData.forecast_upper_stage_num)}`}>
                {grapData.forecast_upper_grap_stage}
              </span>
            </div>
            <p className="mt-1 text-xs text-slate-400">
              Current city stage: <strong className="text-slate-200">{grapData.current_grap_stage}</strong>{" "}
              (AQI {grapData.city_mean_current_aqi.toFixed(0)}) · 72h expected peak:{" "}
              <strong className="text-slate-200">{grapData.city_peak_expected_aqi.toFixed(0)}</strong> · 90% upper trigger:{" "}
              <strong className="text-amber-300">{grapData.city_peak_upper_90_aqi.toFixed(0)}</strong>
            </p>
          </div>
          <button
            onClick={onClose}
            className="rounded-lg border border-slate-700 p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white"
            aria-label="Close GRAP alerts panel"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Summary Strip */}
        <div className="grid grid-cols-2 gap-2 border-b border-slate-800 bg-slate-950/40 px-4 py-3 sm:grid-cols-4">
          <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2">
            <div className="text-[10px] uppercase text-slate-400">Early Warnings</div>
            <div className="text-lg font-bold text-amber-300">{grapData.early_warning_count} / 22</div>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2">
            <div className="text-[10px] uppercase text-slate-400">CI-Escalated</div>
            <div className="text-lg font-bold text-rose-300">{grapData.uncertainty_escalated_count}</div>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2">
            <div className="text-[10px] uppercase text-slate-400">Exposed Schools</div>
            <div className="text-lg font-bold text-cyan-300">{grapData.total_exposed_schools_2_5km}</div>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2">
            <div className="text-[10px] uppercase text-slate-400">Exposed Hospitals</div>
            <div className="text-lg font-bold text-purple-300">{grapData.total_exposed_hospitals_2_5km}</div>
          </div>
        </div>

        {/* Recommended Citywide Response */}
        {cityPreset && (
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 bg-emerald-500/5 px-4 py-2.5">
            <div className="text-xs text-slate-300">
              <span className="font-semibold text-emerald-300">Recommended CAQM Preset: {cityPreset.label}</span>{" "}
              — {cityPreset.summary}
            </div>
            <button
              onClick={() => {
                onSimulatePreset(cityPreset);
                onClose();
              }}
              className="flex items-center gap-1.5 rounded-lg bg-emerald-500 px-3 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-emerald-400"
            >
              <Play className="h-3.5 w-3.5" /> Simulate City Response
            </button>
          </div>
        )}

        {/* Station Alert List */}
        <div className="flex-1 space-y-2.5 overflow-y-auto p-4">
          {grapData.alerts.length === 0 ? (
            <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-6 text-center text-sm text-emerald-200">
              No stations are currently triggering or projected to breach GRAP Stage I (AQI &gt; 200) within 72h.
            </div>
          ) : (
            grapData.alerts.map((al) => {
              const preset = findPreset(al.recommended_preset_id);
              return (
                <div
                  key={al.station_id}
                  className="rounded-xl border border-slate-800 bg-slate-950/75 p-3"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-sm font-bold text-white">{al.name}</span>
                      <span className={`rounded-full border px-2 py-0.5 text-[10px] font-semibold ${stageBadgeClasses(al.upper_90_stage_num)}`}>
                        {al.upper_90_stage}
                      </span>
                      <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-cyan-300">
                        Trigger: {al.trigger_horizon}
                      </span>
                      {al.uncertainty_escalated && (
                        <span className="flex items-center gap-1 rounded-full border border-rose-500/40 bg-rose-500/15 px-2 py-0.5 text-[10px] font-medium text-rose-200">
                          <ShieldAlert className="h-3 w-3" /> 90% CI Escalation
                        </span>
                      )}
                    </div>

                    {preset && (
                      <button
                        onClick={() => {
                          onSimulatePreset(preset, al.station_id);
                          onClose();
                        }}
                        className="flex items-center gap-1 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-1 text-[11px] font-semibold text-emerald-200 transition hover:bg-emerald-500/25"
                      >
                        <Play className="h-3 w-3" /> Simulate Response ({preset.short_label})
                      </button>
                    )}
                  </div>

                  <div className="mt-2 flex flex-wrap items-center gap-4 text-[11px] text-slate-300">
                    <span>
                      Current AQI: <strong className="font-mono text-white">{al.current_aqi.toFixed(0)}</strong>
                    </span>
                    <span>
                      72h Expected Peak: <strong className="font-mono text-amber-300">{al.expected_peak_aqi.toFixed(0)}</strong> ({al.expected_peak_hour})
                    </span>
                    <span>
                      90% Upper Bound: <strong className="font-mono text-rose-300">{al.upper_90_peak_aqi.toFixed(0)}</strong>
                    </span>
                    <span className="text-purple-300">Equity {al.equity_weight.toFixed(3)}</span>
                    <span className="flex items-center gap-1 text-cyan-300">
                      <School className="h-3 w-3" /> {al.schools_within_2_5km}
                    </span>
                    <span className="flex items-center gap-1 text-rose-300">
                      <Hospital className="h-3 w-3" /> {al.hospitals_within_2_5km}
                    </span>
                  </div>

                  <ul className="mt-2 list-inside list-disc space-y-0.5 text-[11px] text-slate-400">
                    {al.recommended_interventions.slice(0, 2).map((line, i) => (
                      <li key={i}>{line}</li>
                    ))}
                  </ul>
                </div>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
}
