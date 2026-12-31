import type {
  ChatResponse,
  CityGeometryResponse,
  CounterfactualEpisode,
  CounterfactualReplayResponse,
  ExplainResponse,
  ForecastResponse,
  GrapAlertsResponse,
  HistoryTrendsResponse,
  OptimizeResponse,
  PolicyInput,
  PollutantKey,
  SimulateResponse,
  StationsResponse,
  UhiResponse,
  VegetationResponse,
} from "./types";

const API_BASE = (import.meta.env.VITE_API_BASE_URL || "http://localhost:8000").replace(/\/+$/, "");

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    ...init,
  });
  if (!resp.ok) {
    const detail = await resp.text();
    throw new Error(`API ${resp.status}: ${detail}`);
  }
  return resp.json() as Promise<T>;
}

export const api = {
  getHealth: () => requestJson<{ status: string; llm_provider: string; latest_observed_ts: string }>("/health"),
  getStations: () => requestJson<StationsResponse>("/stations"),
  getVegetation: () => requestJson<VegetationResponse>("/satellite/vegetation"),
  getUhi: () => requestJson<UhiResponse>("/satellite/uhi"),
  getCityGeometry: (includeBuildings = true) =>
    requestJson<CityGeometryResponse>(`/city/geometry?include_buildings=${includeBuildings}`),
  getGrapAlerts: () => requestJson<GrapAlertsResponse>("/alerts/grap"),
  getCounterfactualEpisodes: (hours = 72) =>
    requestJson<{ episodes: CounterfactualEpisode[] }>(`/counterfactual/episodes?hours=${hours}`),
  getHistoryTrends: (params: {
    station_id?: string | null;
    days?: number;
    granularity?: "daily" | "hourly";
  }) => {
    const qs = new URLSearchParams();
    if (params.station_id) qs.set("station_id", params.station_id);
    if (params.days) qs.set("days", String(params.days));
    if (params.granularity) qs.set("granularity", params.granularity);
    return requestJson<HistoryTrendsResponse>(`/history/trends?${qs.toString()}`);
  },
  runCounterfactualReplay: (payload: {
    episode_start_ts: string;
    hours?: number;
    policy: PolicyInput;
    station_id: string;
  }) =>
    requestJson<CounterfactualReplayResponse>("/counterfactual/replay", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getForecast: (stationId: string, pollutant: PollutantKey = "pm2_5") =>
    requestJson<ForecastResponse>(
      `/forecast/${encodeURIComponent(stationId)}?pollutant=${encodeURIComponent(pollutant)}`
    ),
  getExplain: (stationId: string) => requestJson<ExplainResponse>(`/explain/${encodeURIComponent(stationId)}`),
  simulate: (policy: PolicyInput) =>
    requestJson<SimulateResponse>("/simulate", { method: "POST", body: JSON.stringify(policy) }),
  optimize: (params: {
    max_budget_inr_crore: number;
    max_mobility_loss_pct: number;
    pop_size?: number;
    n_gen?: number;
  }) => requestJson<OptimizeResponse>("/optimize", { method: "POST", body: JSON.stringify(params) }),
  refreshData: () =>
    requestJson<{ status: string; total_rows: number; latest_observed_ts: string }>("/refresh-data", {
      method: "POST",
      body: JSON.stringify({ past_days: 90, forecast_days: 3 }),
    }),
  chat: (payload: {
    message: string;
    station_id?: string | null;
    policy?: PolicyInput | null;
    max_budget_inr_crore?: number;
    max_mobility_loss_pct?: number;
    history?: Array<{ role: "user" | "assistant"; content: string }>;
  }) => requestJson<ChatResponse>("/chat", { method: "POST", body: JSON.stringify(payload) }),
  downloadPolicyBrief: async (payload: {
    policy: PolicyInput;
    max_budget_inr_crore: number;
    max_mobility_loss_pct: number;
    station_id?: string | null;
    format: "html" | "markdown" | "json";
  }): Promise<void> => {
    const resp = await fetch(`${API_BASE}/reports/policy-brief`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!resp.ok) {
      const detail = await resp.text();
      throw new Error(`API ${resp.status}: ${detail}`);
    }
    const blob = await resp.blob();
    const ext = payload.format === "markdown" ? "md" : payload.format;
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `atmostwin-policy-brief.${ext}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  },
};
