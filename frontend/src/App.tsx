import { useCallback, useEffect, useState } from "react";
import { AlertTriangle, BarChart3, Bot, Clock, Globe2, RefreshCw, Sliders, TrendingUp, Wind } from "lucide-react";
import { api } from "./api";
import { BenchmarksView } from "./components/BenchmarksView";
import { ChatDrawer } from "./components/ChatDrawer";
import { CounterfactualReplay } from "./components/CounterfactualReplay";
import { DelhiMap } from "./components/DelhiMap";
import { ForecastXaiDrawer } from "./components/ForecastXaiDrawer";
import { GrapAlertsModal } from "./components/GrapAlertsModal";
import { PolicyLab, ZERO_POLICY } from "./components/PolicyLab";
import { TrendsExplorer } from "./components/TrendsExplorer";
import type {
  CityGeometryResponse,
  CounterfactualEpisode,
  CounterfactualReplayResponse,
  ExplainResponse,
  ForecastResponse,
  GrapAlertsResponse,
  GrapPreset,
  OptimizeResponse,
  PolicyInput,
  PollutantKey,
  SimulateResponse,
  StationsResponse,
  UhiResponse,
  VegetationResponse,
} from "./types";

type ActiveTab = "map" | "policy" | "replay" | "trends" | "benchmarks";

export function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("map");
  const [chatOpen, setChatOpen] = useState(false);
  const [grapOpen, setGrapOpen] = useState(false);

  const [stationsData, setStationsData] = useState<StationsResponse | null>(null);
  const [vegetationData, setVegetationData] = useState<VegetationResponse | null>(null);
  const [uhiData, setUhiData] = useState<UhiResponse | null>(null);
  const [cityGeometry, setCityGeometry] = useState<CityGeometryResponse | null>(null);
  const [grapAlerts, setGrapAlerts] = useState<GrapAlertsResponse | null>(null);
  const [episodes, setEpisodes] = useState<CounterfactualEpisode[]>([]);
  const [selectedEpisode, setSelectedEpisode] = useState<CounterfactualEpisode | null>(null);
  const [replay, setReplay] = useState<CounterfactualReplayResponse | null>(null);
  const [replayLoading, setReplayLoading] = useState(false);
  const [replayHourIdx, setReplayHourIdx] = useState(0);
  const [replayPlaying, setReplayPlaying] = useState(false);
  const [syncReplayToMap, setSyncReplayToMap] = useState(false);
  const [selectedStationId, setSelectedStationId] = useState<string>("DL_ANAND_VIHAR");
  const [selectedPollutant, setSelectedPollutant] = useState<PollutantKey>("pm2_5");
  const [forecast, setForecast] = useState<ForecastResponse | null>(null);
  const [explain, setExplain] = useState<ExplainResponse | null>(null);
  const [stationLoading, setStationLoading] = useState(false);

  const [policy, setPolicy] = useState<PolicyInput>({
    traffic_reduction_pct: 15,
    ev_adoption_pct: 35,
    diesel_restriction_pct: 55,
    building_efficiency_pct: 20,
    solar_grid_shift_pct: 30,
    urban_trees_thousands: 200,
  });
  const [simulation, setSimulation] = useState<SimulateResponse | null>(null);
  const [simLoading, setSimLoading] = useState(false);
  const [optimization, setOptimization] = useState<OptimizeResponse | null>(null);
  const [optLoading, setOptLoading] = useState(false);

  const [refreshing, setRefreshing] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const loadStations = useCallback(async () => {
    try {
      const [data, veg, uhi, geom, grap, eps] = await Promise.all([
        api.getStations(),
        api.getVegetation().catch(() => null),
        api.getUhi().catch(() => null),
        api.getCityGeometry(true).catch(() => null),
        api.getGrapAlerts().catch(() => null),
        api.getCounterfactualEpisodes(72).catch(() => null),
      ]);
      setStationsData(data);
      if (veg) setVegetationData(veg);
      if (uhi) setUhiData(uhi);
      if (geom) setCityGeometry(geom);
      if (grap) setGrapAlerts(grap);
      if (eps && eps.episodes.length > 0) {
        setEpisodes(eps.episodes);
        setSelectedEpisode((prev) => prev ?? eps.episodes[0]);
      }
      setErrorMsg(null);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  }, []);

  const loadStationDetails = useCallback(async (stationId: string, pollutant: PollutantKey) => {
    setStationLoading(true);
    try {
      const [fc, ex] = await Promise.all([api.getForecast(stationId, pollutant), api.getExplain(stationId)]);
      setForecast(fc);
      setExplain(ex);
      setErrorMsg(null);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setStationLoading(false);
    }
  }, []);

  const runOptimize = useCallback(async (maxBudget: number, maxMobility: number) => {
    setOptLoading(true);
    try {
      const res = await api.optimize({
        max_budget_inr_crore: maxBudget,
        max_mobility_loss_pct: maxMobility,
        pop_size: 60,
        n_gen: 60,
      });
      setOptimization(res);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setOptLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadStations();
    void runOptimize(4500, 20);
  }, [loadStations, runOptimize]);

  useEffect(() => {
    void loadStationDetails(selectedStationId, selectedPollutant);
  }, [selectedStationId, selectedPollutant, loadStationDetails]);

  useEffect(() => {
    const timer = setTimeout(async () => {
      setSimLoading(true);
      try {
        const res = await api.simulate(policy);
        setSimulation(res);
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : String(err));
      } finally {
        setSimLoading(false);
      }
    }, 160);
    return () => clearTimeout(timer);
  }, [policy]);

  useEffect(() => {
    if (!selectedEpisode) return;
    let cancelled = false;
    const timer = setTimeout(async () => {
      setReplayLoading(true);
      try {
        const res = await api.runCounterfactualReplay({
          episode_start_ts: selectedEpisode.start_ts,
          hours: 72,
          policy,
          station_id: selectedStationId,
        });
        if (!cancelled) setReplay(res);
      } catch (err) {
        if (!cancelled) setErrorMsg(err instanceof Error ? err.message : String(err));
      } finally {
        if (!cancelled) setReplayLoading(false);
      }
    }, 180);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [selectedEpisode, policy, selectedStationId]);

  const handleRefresh = async () => {
    setRefreshing(true);
    try {
      await api.refreshData();
      await loadStations();
      await loadStationDetails(selectedStationId, selectedPollutant);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setRefreshing(false);
    }
  };

  const handleApplyBundle = (bundle: SimulateResponse) => {
    setPolicy(bundle.policy);
    setSimulation(bundle);
  };

  const handleSimulateGrapPreset = (preset: GrapPreset, stationId?: string) => {
    setPolicy(preset.policy);
    if (stationId) setSelectedStationId(stationId);
    setActiveTab("policy");
  };

  const hasActivePolicy = Object.values(policy).some((v) => v > 0);
  const city = stationsData?.city_summary;

  const grapStageNum = grapAlerts?.forecast_upper_stage_num ?? city?.grap_stage_num ?? 0;
  const grapPillStyle =
    grapStageNum >= 4
      ? "border-fuchsia-500/60 bg-fuchsia-500/20 text-fuchsia-200 hover:bg-fuchsia-500/30"
      : grapStageNum === 3
      ? "border-red-500/60 bg-red-500/20 text-red-200 hover:bg-red-500/30"
      : grapStageNum === 2
      ? "border-orange-500/60 bg-orange-500/20 text-orange-200 hover:bg-orange-500/30"
      : grapStageNum === 1
      ? "border-yellow-500/50 bg-yellow-500/20 text-yellow-200 hover:bg-yellow-500/30"
      : "border-emerald-500/40 bg-emerald-500/15 text-emerald-200 hover:bg-emerald-500/25";

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-slate-950 text-slate-100">
      {/* Top Command Header */}
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/90 bg-slate-950/90 px-4 py-2.5 backdrop-blur">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-emerald-500/40 bg-emerald-500/15 text-emerald-300">
            <Wind className="h-5 w-5" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-sm font-bold tracking-tight text-white">AtmosTwin AI</h1>
              <span className="rounded-full border border-cyan-500/40 bg-cyan-500/10 px-2 py-0.5 text-[10px] font-semibold text-cyan-300">
                Delhi NCT · 22 Hubs
              </span>
            </div>
            <p className="text-[11px] text-slate-400">
              Equity-Aware Spatio-Temporal Digital Twin · Obs {stationsData?.latest_observed_ts ?? "loading…"}
            </p>
          </div>
        </div>

        {/* Live KPI Strip */}
        {city && (
          <div className="hidden items-center gap-2 2xl:flex">
            <div className="rounded-lg border border-slate-800 bg-slate-900/80 px-3 py-1 text-xs">
              <span className="text-slate-400">City PM2.5: </span>
              <span className="font-mono font-bold text-amber-300">{city.mean_pm25.toFixed(1)} µg/m³</span>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-900/80 px-3 py-1 text-xs">
              <span className="text-slate-400">Equity Exposure: </span>
              <span className="font-mono font-bold text-purple-300">{city.equity_weighted_pm25.toFixed(1)} µg/m³</span>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-900/80 px-3 py-1 text-xs">
              <span className="text-slate-400">CO2e Twin: </span>
              <span className="font-mono font-bold text-cyan-300">
                {city.baseline_co2e_tonnes_day.toLocaleString()} t/d
              </span>
            </div>
          </div>
        )}

        {/* Navigation & Actions */}
        <div className="flex flex-wrap items-center gap-2">
          <nav className="flex rounded-xl border border-slate-800 bg-slate-900/90 p-1 text-xs">
            <button
              onClick={() => setActiveTab("map")}
              className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium transition ${
                activeTab === "map" ? "bg-emerald-500/20 text-emerald-300" : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <Globe2 className="h-3.5 w-3.5" /> 2.5D Map & XAI
            </button>
            <button
              onClick={() => setActiveTab("policy")}
              className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium transition ${
                activeTab === "policy" ? "bg-emerald-500/20 text-emerald-300" : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <Sliders className="h-3.5 w-3.5" /> Policy & NSGA-II Lab
            </button>
            <button
              onClick={() => setActiveTab("replay")}
              className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium transition ${
                activeTab === "replay" ? "bg-cyan-500/20 text-cyan-300" : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <Clock className="h-3.5 w-3.5" /> Time-Travel
            </button>
            <button
              onClick={() => setActiveTab("trends")}
              className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium transition ${
                activeTab === "trends" ? "bg-emerald-500/20 text-emerald-300" : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <TrendingUp className="h-3.5 w-3.5" /> Trends
            </button>
            <button
              onClick={() => setActiveTab("benchmarks")}
              className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium transition ${
                activeTab === "benchmarks" ? "bg-emerald-500/20 text-emerald-300" : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <BarChart3 className="h-3.5 w-3.5" /> Benchmarks
            </button>
          </nav>

          <button
            onClick={() => setGrapOpen(true)}
            className={`flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-semibold transition ${grapPillStyle}`}
            title="Open CAQM GRAP Early-Warning Console"
          >
            <AlertTriangle className="h-3.5 w-3.5" />
            <span>
              {grapAlerts
                ? grapAlerts.forecast_upper_grap_stage.split(" - ")[0]
                : city?.grap_stage?.split(" - ")[0] ?? "GRAP"}
            </span>
            {grapAlerts && grapAlerts.early_warning_count > 0 && (
              <span className="rounded-full bg-slate-950/60 px-1.5 py-0.2 font-mono text-[10px]">
                {grapAlerts.early_warning_count}
              </span>
            )}
          </button>

          <button
            onClick={handleRefresh}
            disabled={refreshing}
            className="flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-cyan-500/50 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 text-cyan-400 ${refreshing ? "animate-spin" : ""}`} />
            {refreshing ? "Syncing…" : "Refresh Data"}
          </button>

          <button
            onClick={() => setChatOpen(true)}
            className="flex items-center gap-1.5 rounded-xl bg-emerald-500 px-3 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-emerald-400"
          >
            <Bot className="h-3.5 w-3.5" /> AI Assistant
          </button>
        </div>
      </header>

      {errorMsg && (
        <div className="border-b border-rose-500/40 bg-rose-500/15 px-4 py-1.5 text-xs text-rose-200">
          Backend Notice: {errorMsg}
        </div>
      )}

      {/* Main Command Workspace */}
      <main className="flex-1 overflow-hidden p-3">
        {activeTab === "map" && (
          <div className="grid h-full grid-cols-1 gap-3 lg:grid-cols-12">
            <div className="h-[46vh] lg:col-span-7 lg:h-full">
              <DelhiMap
                stations={stationsData?.stations || []}
                windEdges={stationsData?.wind_edges || []}
                selectedStationId={selectedStationId}
                onSelectStation={setSelectedStationId}
                simulationResult={hasActivePolicy ? simulation : null}
                vegetation={vegetationData}
                uhi={uhiData}
                cityGeometry={cityGeometry}
                replayFrame={syncReplayToMap && replay ? replay.frames[Math.min(replayHourIdx, replay.frames.length - 1)] : null}
              />
            </div>
            <div className="h-[46vh] lg:col-span-5 lg:h-full">
              <ForecastXaiDrawer
                stations={stationsData?.stations || []}
                selectedStationId={selectedStationId}
                onSelectStation={setSelectedStationId}
                selectedPollutant={selectedPollutant}
                onSelectPollutant={setSelectedPollutant}
                forecast={forecast}
                explain={explain}
                loading={stationLoading}
              />
            </div>
          </div>
        )}

        {activeTab === "policy" && (
          <PolicyLab
            policy={policy}
            onChangePolicy={setPolicy}
            simulation={simulation}
            simLoading={simLoading}
            optimization={optimization}
            optLoading={optLoading}
            onRunOptimize={runOptimize}
            onApplyBundle={handleApplyBundle}
            grapPresets={grapAlerts?.presets}
            selectedStationId={selectedStationId}
          />
        )}

        {activeTab === "replay" && (
          <CounterfactualReplay
            stations={stationsData?.stations || []}
            selectedStationId={selectedStationId}
            onSelectStation={setSelectedStationId}
            episodes={episodes}
            selectedEpisodeId={selectedEpisode?.episode_id || ""}
            onSelectEpisode={(ep) => {
              setSelectedEpisode(ep);
              setReplayHourIdx(0);
              setReplayPlaying(false);
            }}
            activePolicy={policy}
            onSelectPolicy={setPolicy}
            grapPresets={grapAlerts?.presets || []}
            replay={replay}
            loading={replayLoading}
            hourIndex={replayHourIdx}
            onChangeHourIndex={setReplayHourIdx}
            isPlaying={replayPlaying}
            onTogglePlaying={() => setReplayPlaying((v) => !v)}
            syncToMap={syncReplayToMap}
            onToggleSyncToMap={() => setSyncReplayToMap((v) => !v)}
            onOpenMapView={() => setActiveTab("map")}
          />
        )}

        {activeTab === "trends" && (
          <TrendsExplorer stations={stationsData?.stations || []} />
        )}

        {activeTab === "benchmarks" && (
          <BenchmarksView
            rows={forecast?.benchmark_reference.all_horizons || forecast?.benchmark_reference.mean_24_72h || []}
            globalDrivers24h={explain?.global_top_drivers?.["+24h"] || []}
            splits={forecast?.benchmark_reference.splits}
          />
        )}
      </main>

      <ChatDrawer
        open={chatOpen}
        onClose={() => setChatOpen(false)}
        selectedStationId={selectedStationId}
        activePolicy={hasActivePolicy ? policy : ZERO_POLICY}
      />

      <GrapAlertsModal
        open={grapOpen}
        onClose={() => setGrapOpen(false)}
        grapData={grapAlerts}
        onSimulatePreset={handleSimulateGrapPreset}
      />
    </div>
  );
}

export default App;
