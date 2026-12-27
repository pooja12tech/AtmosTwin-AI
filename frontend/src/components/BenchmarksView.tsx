import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Award, CheckCircle } from "lucide-react";
import type { BenchmarkRow, ShapDriver } from "../types";

interface BenchmarksViewProps {
  rows: BenchmarkRow[];
  globalDrivers24h: ShapDriver[];
  splits?: Record<string, string | number>;
}

export function BenchmarksView({ rows, globalDrivers24h, splits }: BenchmarksViewProps) {
  const meanRows = rows.filter((r) => r.horizon === "Mean (24-72h)");
  const horizonRows = rows.filter((r) => r.horizon !== "Mean (24-72h)");

  const rmseChartData = ["+24h", "+48h", "+72h"].map((h) => {
    const pers = horizonRows.find((r) => r.horizon === h && r.model === "Persistence");
    const lgbm = horizonRows.find((r) => r.horizon === h && r.model === "LightGBM Quantile + CQR");
    const gnn = horizonRows.find((r) => r.horizon === h && r.model.startsWith("Wind-Aware ST-GNN"));
    const hyb = horizonRows.find((r) => r.horizon === h && r.model === "Hybrid Ensemble (LightGBM + ST-GNN)");
    return {
      horizon: h,
      Persistence: pers?.rmse ?? 0,
      "LightGBM + CQR": lgbm?.rmse ?? 0,
      "Wind-Aware ST-GNN": gnn?.rmse ?? 0,
      "Hybrid Ensemble": hyb?.rmse ?? 0,
    };
  });

  const globalShapData = globalDrivers24h.slice(0, 8).map((d) => ({
    label: d.label.length > 26 ? `${d.label.slice(0, 24)}…` : d.label,
    mean_abs_shap: d.mean_abs_shap ?? 0,
  }));

  return (
    <div className="flex h-full flex-col gap-4 overflow-y-auto pr-1">
      {/* Summary Header Cards */}
      <div className="grid grid-cols-1 gap-3 md:grid-cols-4">
        {meanRows
          .filter((r) => !r.model.includes("Static Split Conf") && !r.model.includes("Split Conf"))
          .slice(0, 4)
          .map((r) => (
          <div key={r.model} className="rounded-xl border border-slate-800 bg-slate-900/65 p-4">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold text-white">{r.model}</span>
              <Award className="h-4 w-4 text-emerald-400" />
            </div>
            <div className="mt-2 grid grid-cols-3 gap-2 text-xs">
              <div>
                <div className="text-[10px] text-slate-400">Mean RMSE</div>
                <div className="font-mono text-base font-bold text-cyan-300">{r.rmse.toFixed(2)}</div>
              </div>
              <div>
                <div className="text-[10px] text-slate-400">Mean MAE</div>
                <div className="font-mono text-base font-bold text-slate-200">{r.mae.toFixed(2)}</div>
              </div>
              <div>
                <div className="text-[10px] text-slate-400">90% Cov</div>
                <div className="font-mono text-base font-bold text-emerald-300">{r.coverage_pct.toFixed(1)}%</div>
              </div>
            </div>
          </div>
        ))}
      </div>

      {/* Charts Row */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/65 p-4">
          <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
            Multi-Horizon RMSE Comparison (µg/m³, Lower is Better)
          </h3>
          <div className="h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={rmseChartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="horizon" tick={{ fill: "#cbd5e1", fontSize: 11 }} />
                <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: "#020617", borderColor: "#334155", borderRadius: "8px", fontSize: "11px" }} />
                <Legend wrapperStyle={{ fontSize: "11px" }} />
                <Bar dataKey="Persistence" fill="#64748b" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Wind-Aware ST-GNN" fill="#a855f7" radius={[4, 4, 0, 0]} />
                <Bar dataKey="LightGBM + CQR" fill="#0ea5e9" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Hybrid Ensemble" fill="#10b981" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/65 p-4">
          <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
            Global SHAP Feature Importance (+24h Test Set)
          </h3>
          <div className="h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={globalShapData} layout="vertical" margin={{ left: 16, right: 12 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
                <XAxis type="number" tick={{ fill: "#94a3b8", fontSize: 10 }} />
                <YAxis type="category" dataKey="label" width={155} tick={{ fill: "#cbd5e1", fontSize: 10 }} />
                <Tooltip contentStyle={{ backgroundColor: "#020617", borderColor: "#334155", borderRadius: "8px", fontSize: "11px" }} />
                <Bar dataKey="mean_abs_shap" name="Mean |SHAP|" fill="#22d3ee" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Complete Benchmark Table */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/65 p-4">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
          <h3 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-300">
            <CheckCircle className="h-4 w-4 text-emerald-400" />
            Strict Time-Split Held-Out Test Benchmarks (72h Embargo)
          </h3>
          {splits && (
            <span className="text-[11px] text-slate-400">
              Train {splits.train_origins} · Cal {splits.val_origins} · Test {splits.test_origins} origins
            </span>
          )}
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 text-[11px] uppercase text-slate-400">
              <tr>
                <th className="py-2 pr-3">Model</th>
                <th className="py-2 pr-3">Horizon</th>
                <th className="py-2 pr-3 text-right">RMSE ↓</th>
                <th className="py-2 pr-3 text-right">MAE ↓</th>
                <th className="py-2 pr-3 text-right">R² ↑</th>
                <th className="py-2 pr-3 text-right">90% Coverage</th>
                <th className="py-2 pr-3 text-right">Mean Width</th>
                <th className="py-2 text-right">Winkler ↓</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {rows.map((r, i) => (
                <tr key={`${r.model}-${r.horizon}-${i}`} className={r.horizon.startsWith("Mean") ? "bg-slate-950/60 font-semibold" : ""}>
                  <td className="py-2 pr-3 text-slate-200">{r.model}</td>
                  <td className="py-2 pr-3 text-cyan-300">{r.horizon}</td>
                  <td className="py-2 pr-3 text-right font-mono">{r.rmse.toFixed(2)}</td>
                  <td className="py-2 pr-3 text-right font-mono">{r.mae.toFixed(2)}</td>
                  <td className="py-2 pr-3 text-right font-mono">{r.r2.toFixed(3)}</td>
                  <td className="py-2 pr-3 text-right font-mono text-emerald-300">{r.coverage_pct.toFixed(1)}%</td>
                  <td className="py-2 pr-3 text-right font-mono">{r.mpiw.toFixed(1)}</td>
                  <td className="py-2 text-right font-mono">{r.winkler_score.toFixed(1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
