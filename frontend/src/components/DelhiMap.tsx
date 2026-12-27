import { useEffect, useMemo, useRef, useState } from "react";
import DeckGL from "@deck.gl/react";
import { ArcLayer, ColumnLayer, GeoJsonLayer, ScatterplotLayer, TextLayer } from "@deck.gl/layers";
import { HeatmapLayer } from "@deck.gl/aggregation-layers";
import * as maplibregl from "maplibre-gl";
import { Layers, Wind, ShieldAlert, Flame, Eye, Trees, Thermometer, Route, Building2 } from "lucide-react";
import type {
  BoundaryFeatureProperties,
  BuildingFeatureProperties,
  CityGeometryResponse,
  CounterfactualReplayFrame,
  GreenZoneFeature,
  RoadFeatureProperties,
  SimulateResponse,
  Station,
  UhiGridPoint,
  UhiResponse,
  VegetationResponse,
  WindEdge,
} from "../types";

interface DelhiMapProps {
  stations: Station[];
  windEdges: WindEdge[];
  selectedStationId: string;
  onSelectStation: (stationId: string) => void;
  simulationResult?: SimulateResponse | null;
  vegetation?: VegetationResponse | null;
  uhi?: UhiResponse | null;
  cityGeometry?: CityGeometryResponse | null;
  replayFrame?: CounterfactualReplayFrame | null;
}

interface ViewState {
  longitude: number;
  latitude: number;
  zoom: number;
  pitch: number;
  bearing: number;
}

const INITIAL_VIEW_STATE: ViewState = {
  longitude: 77.175,
  latitude: 28.645,
  zoom: 10.45,
  pitch: 48,
  bearing: -14,
};

function aqiRgb(pm25: number): [number, number, number] {
  if (pm25 <= 30) return [34, 197, 94]; // Good
  if (pm25 <= 60) return [163, 230, 53]; // Satisfactory
  if (pm25 <= 90) return [250, 204, 21]; // Moderate
  if (pm25 <= 120) return [249, 115, 22]; // Poor
  if (pm25 <= 250) return [239, 68, 68]; // Very Poor
  return [192, 38, 211]; // Severe
}

function ndviFillColor(ndvi: number, isKeyLung: boolean, treeBoost: number): [number, number, number, number] {
  // Normalized canopy density in [0, 1] from Sentinel-2-equivalent NDVI [0.30, 0.78]
  const t = Math.max(0, Math.min(1, (ndvi - 0.3) / 0.45));
  // Smooth ramp: olive-lime (#4d9e48) -> vibrant emerald (#10b981) -> deep canopy (#059669 / brightened under treeBoost)
  const r = Math.round(78 - t * 62 + treeBoost * 18);
  const g = Math.round(158 + t * 52 + treeBoost * 42);
  const b = Math.round(72 + t * 48 + treeBoost * 24);
  const baseAlpha = isKeyLung ? 115 : 82;
  const alpha = Math.round(Math.min(220, baseAlpha + t * 48 + treeBoost * 85));
  return [Math.min(255, r), Math.min(255, g), Math.min(255, b), alpha];
}

function trafficRoadColor(load: number, reductionPct: number): [number, number, number, number] {
  const eff = Math.max(0.05, Math.min(1, load * (1 - 0.85 * (reductionPct / 100))));
  // Emerald (#22c55e) -> Amber (#f59e0b) -> Red (#ef4444)
  if (eff <= 0.5) {
    const t = eff / 0.5;
    return [
      Math.round(34 + t * (245 - 34)),
      Math.round(197 + t * (158 - 197)),
      Math.round(94 + t * (11 - 94)),
      195,
    ];
  }
  const t = (eff - 0.5) / 0.5;
  return [
    Math.round(245 + t * (239 - 245)),
    Math.round(158 + t * (68 - 158)),
    Math.round(11 + t * (68 - 11)),
    220,
  ];
}

export function DelhiMap({
  stations,
  windEdges,
  selectedStationId,
  onSelectStation,
  simulationResult,
  vegetation,
  uhi,
  cityGeometry,
  replayFrame,
}: DelhiMapProps) {
  const mapContainerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<maplibregl.Map | null>(null);
  const [viewState, setViewState] = useState<ViewState>(INITIAL_VIEW_STATE);

  const [showColumns, setShowColumns] = useState(true);
  const [showHeatmap, setShowHeatmap] = useState(true);
  const [showGreenCover, setShowGreenCover] = useState(true);
  const [showUhi, setShowUhi] = useState(false);
  const [showRoads, setShowRoads] = useState(true);
  const [showBuildings, setShowBuildings] = useState(false);
  const [showWindArcs, setShowWindArcs] = useState(true);
  const [showEquity, setShowEquity] = useState(true);
  const [showSimulatedOverlay, setShowSimulatedOverlay] = useState(true);
  const [windPulse, setWindPulse] = useState(0);
  const [hoverInfo, setHoverInfo] = useState<{
    x: number;
    y: number;
    station: Station;
    simPm?: number;
    delta?: number;
    ndviDelta?: number;
    uhiCooling?: number;
  } | null>(null);

  // Initialize MapLibre GL dark basemap behind Deck.gl
  useEffect(() => {
    if (!mapContainerRef.current || mapRef.current) return;
    const map = new maplibregl.Map({
      container: mapContainerRef.current,
      style: "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
      center: [INITIAL_VIEW_STATE.longitude, INITIAL_VIEW_STATE.latitude],
      zoom: INITIAL_VIEW_STATE.zoom,
      pitch: INITIAL_VIEW_STATE.pitch,
      bearing: INITIAL_VIEW_STATE.bearing,
      interactive: false,
      attributionControl: false,
    });
    map.on("error", () => {
      // Gracefully keep dark canvas if offline or tile host unreachable
    });
    mapRef.current = map;
    return () => {
      map.remove();
      mapRef.current = null;
    };
  }, []);

  // Sync MapLibre camera with Deck.gl ViewState
  useEffect(() => {
    if (!mapRef.current) return;
    mapRef.current.jumpTo({
      center: [viewState.longitude, viewState.latitude],
      zoom: viewState.zoom,
      bearing: viewState.bearing,
      pitch: viewState.pitch,
    });
  }, [viewState]);

  // Subtle animation loop for wind-transport arcs
  useEffect(() => {
    if (!showWindArcs) return;
    let raf = 0;
    const tick = (t: number) => {
      setWindPulse((Math.sin(t / 450) + 1) * 0.5);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [showWindArcs]);

  const simLookup = useMemo(() => {
    const map = new Map<string, { simulated_pm25: number; pm25_delta: number; ndvi_delta?: number; uhi_cooling_c?: number }>();
    if (simulationResult?.station_impacts) {
      for (const item of simulationResult.station_impacts) {
        map.set(item.station_id, {
          simulated_pm25: item.simulated_pm25,
          pm25_delta: item.pm25_delta,
          ndvi_delta: item.ndvi_delta,
          uhi_cooling_c: item.uhi_cooling_c,
        });
      }
    }
    return map;
  }, [simulationResult]);

  // Normalized canopy brightening factor [0..1] when urban_trees_thousands > 0 in active simulation
  const treeBoost =
    showSimulatedOverlay && simulationResult?.policy.urban_trees_thousands
      ? Math.min(1, simulationResult.policy.urban_trees_thousands / 500)
      : 0;

  // Active simulated UHI cooling magnitude (deg C)
  const activeUhiCooling =
    showSimulatedOverlay && simulationResult?.uhi_cooling_c
      ? simulationResult.uhi_cooling_c
      : 0;

  const stationMap = useMemo(() => {
    const m = new Map<string, Station>();
    for (const s of stations) m.set(s.station_id, s);
    return m;
  }, [stations]);

  const replayLookup = useMemo(() => {
    const map = new Map<
      string,
      { observed_pm25: number; counterfactual_pm25: number; pm25_delta: number; wind_speed_10m: number; wind_direction_10m: number }
    >();
    if (replayFrame?.stations) {
      for (const st of replayFrame.stations) {
        map.set(st.station_id, {
          observed_pm25: st.observed_pm25,
          counterfactual_pm25: st.counterfactual_pm25,
          pm25_delta: st.pm25_delta,
          wind_speed_10m: st.wind_speed_10m,
          wind_direction_10m: st.wind_direction_10m,
        });
      }
    }
    return map;
  }, [replayFrame]);

  const activeWindArcs = useMemo(() => {
    return windEdges
      .filter((e) => stationMap.has(e.source_id) && stationMap.has(e.target_id))
      .map((e) => {
        const src = stationMap.get(e.source_id)!;
        const tgt = stationMap.get(e.target_id)!;
        const repSrc = replayLookup.get(e.source_id);
        let effWeight = e.wind_edge_weight;
        if (repSrc) {
          const windToward = (repSrc.wind_direction_10m + 180) % 360;
          const align = Math.max(0, Math.cos(((e.bearing_deg - windToward) * Math.PI) / 180));
          effWeight = e.spatial_decay * (0.25 + 0.75 * align * Math.tanh(repSrc.wind_speed_10m / 8));
        }
        return {
          ...e,
          wind_edge_weight: effWeight,
          sourcePosition: [src.longitude, src.latitude] as [number, number],
          targetPosition: [tgt.longitude, tgt.latitude] as [number, number],
          sourcePm: repSrc ? (showSimulatedOverlay ? repSrc.counterfactual_pm25 : repSrc.observed_pm25) : (src.latest_pm25 ?? 60),
        };
      })
      .filter((e) => e.wind_edge_weight >= 0.08);
  }, [windEdges, stationMap, replayLookup, showSimulatedOverlay]);

  const getStationDisplayPm = (s: Station) => {
    const rep = replayLookup.get(s.station_id);
    if (rep) return showSimulatedOverlay ? rep.counterfactual_pm25 : rep.observed_pm25;
    const sim = showSimulatedOverlay ? simLookup.get(s.station_id) : undefined;
    return sim ? sim.simulated_pm25 : (s.latest_pm25 ?? 60);
  };

  // Active simulated traffic reduction (%)
  const activeTrafficReductionPct =
    showSimulatedOverlay && simulationResult?.policy.traffic_reduction_pct
      ? simulationResult.policy.traffic_reduction_pct
      : 0;

  const layers = [
    cityGeometry?.boundary &&
      cityGeometry.boundary.features.length > 0 &&
      new GeoJsonLayer<BoundaryFeatureProperties>({
        id: "delhi-nct-boundary",
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        data: cityGeometry.boundary as any,
        filled: true,
        stroked: true,
        pickable: false,
        lineWidthMinPixels: 1.5,
        getFillColor: (f) => {
          const props = f.properties as BoundaryFeatureProperties | undefined;
          return props?.role === "nct_boundary" ? [15, 23, 42, 130] : [0, 0, 0, 0];
        },
        getLineColor: (f) => {
          const props = f.properties as BoundaryFeatureProperties | undefined;
          return props?.role === "nct_boundary" ? [56, 189, 248, 175] : [100, 116, 139, 95];
        },
        getLineWidth: (f) => {
          const props = f.properties as BoundaryFeatureProperties | undefined;
          return props?.role === "nct_boundary" ? 180 : 65;
        },
      }),

    showGreenCover &&
      vegetation?.geojson &&
      new GeoJsonLayer<GreenZoneFeature["properties"]>({
        id: "delhi-green-cover-ndvi",
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        data: vegetation.geojson as any,
        filled: true,
        stroked: true,
        pickable: false,
        lineWidthMinPixels: 1,
        getFillColor: (f) => {
          const props = f.properties as GreenZoneFeature["properties"] | undefined;
          return ndviFillColor(props?.ndvi_score ?? 0.45, Boolean(props?.is_key_lung), treeBoost);
        },
        getLineColor: (f) => {
          const props = f.properties as GreenZoneFeature["properties"] | undefined;
          const alpha = props?.is_key_lung ? Math.round(170 + treeBoost * 80) : Math.round(105 + treeBoost * 75);
          return [52, 211, 153, Math.min(255, alpha)];
        },
        updateTriggers: {
          getFillColor: [treeBoost],
          getLineColor: [treeBoost],
        },
      }),

    showUhi &&
      uhi &&
      uhi.grid_points.length > 0 &&
      new HeatmapLayer<UhiGridPoint>({
        id: "uhi-thermal-heatmap",
        data: uhi.grid_points,
        getPosition: (d) => [d.lon, d.lat],
        getWeight: (d) => Math.max(0.05, d.uhi_intensity_c + 1.0 - activeUhiCooling),
        radiusPixels: 56,
        intensity: Math.max(0.45, 1.15 - activeUhiCooling * 0.22),
        threshold: 0.06,
        opacity: Math.max(0.32, 0.58 - activeUhiCooling * 0.08),
        colorRange: [
          [254, 240, 138],
          [251, 191, 36],
          [249, 115, 22],
          [239, 68, 68],
          [185, 28, 28],
          [127, 29, 29],
        ],
        updateTriggers: {
          getWeight: [activeUhiCooling],
        },
      }),

    showRoads &&
      cityGeometry?.roads &&
      cityGeometry.roads.features.length > 0 &&
      new GeoJsonLayer<RoadFeatureProperties>({
        id: "delhi-arterial-roads",
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        data: cityGeometry.roads as any,
        filled: false,
        stroked: true,
        pickable: false,
        lineWidthUnits: "pixels",
        lineWidthMinPixels: 1,
        lineWidthMaxPixels: 4.5,
        getLineColor: (f) => {
          const props = f.properties as RoadFeatureProperties | undefined;
          return trafficRoadColor(props?.traffic_load ?? 0.6, activeTrafficReductionPct);
        },
        getLineWidth: (f) => {
          const props = f.properties as RoadFeatureProperties | undefined;
          const base = props?.highway === "motorway" ? 3.2 : props?.highway === "trunk" ? 2.4 : 1.5;
          return Math.max(0.9, base * (1 - 0.35 * (activeTrafficReductionPct / 100)));
        },
        updateTriggers: {
          getLineColor: [activeTrafficReductionPct],
          getLineWidth: [activeTrafficReductionPct],
        },
      }),

    showBuildings &&
      cityGeometry?.buildings_3d &&
      cityGeometry.buildings_3d.features.length > 0 &&
      new GeoJsonLayer<BuildingFeatureProperties>({
        id: "delhi-buildings-3d",
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        data: cityGeometry.buildings_3d as any,
        filled: true,
        stroked: true,
        extruded: true,
        wireframe: false,
        pickable: false,
        elevationScale: 2.2,
        getElevation: (f) => {
          const props = f.properties as BuildingFeatureProperties | undefined;
          return props?.height_m ?? 12;
        },
        getFillColor: (f) => {
          const props = f.properties as BuildingFeatureProperties | undefined;
          const h = Math.min(1, (props?.height_m ?? 12) / 45);
          return [Math.round(71 + h * 75), Math.round(85 + h * 90), Math.round(115 + h * 95), 205];
        },
        getLineColor: [148, 163, 184, 90],
        lineWidthMinPixels: 0.5,
      }),

    showHeatmap &&
      new HeatmapLayer<Station>({
        id: "pm25-heatmap",
        data: stations,
        getPosition: (d) => [d.longitude, d.latitude],
        getWeight: (d) => getStationDisplayPm(d),
        radiusPixels: 75,
        intensity: 1.35,
        threshold: 0.08,
        opacity: 0.48,
      }),

    showEquity &&
      new ScatterplotLayer<Station>({
        id: "equity-rings",
        data: stations,
        pickable: false,
        stroked: true,
        filled: true,
        radiusUnits: "meters",
        getPosition: (d) => [d.longitude, d.latitude],
        getRadius: (d) => 650 + d.equity_weight * 1450,
        getFillColor: (d) =>
          d.equity_weight >= 0.85 ? [168, 85, 247, 45] : [56, 189, 248, 22],
        getLineColor: (d) =>
          d.equity_weight >= 0.85 ? [192, 132, 252, 200] : [56, 189, 248, 95],
        lineWidthMinPixels: 1.5,
        updateTriggers: {
          getRadius: [stations],
        },
      }),

    showWindArcs &&
      new ArcLayer({
        id: "wind-transport-arcs",
        data: activeWindArcs,
        pickable: false,
        getSourcePosition: (d: (typeof activeWindArcs)[number]) => d.sourcePosition,
        getTargetPosition: (d: (typeof activeWindArcs)[number]) => d.targetPosition,
        getWidth: (d: (typeof activeWindArcs)[number]) => 1.0 + d.wind_edge_weight * 3.8 + windPulse * 0.7,
        getHeight: 0.35,
        getSourceColor: (d: (typeof activeWindArcs)[number]) => [56, 189, 248, Math.round(70 + windPulse * 95 * Math.min(1, d.wind_edge_weight * 2))],
        getTargetColor: (d: (typeof activeWindArcs)[number]) => [244, 114, 182, Math.round(90 + windPulse * 120 * Math.min(1, d.wind_edge_weight * 2))],
        updateTriggers: {
          getWidth: [windPulse],
          getSourceColor: [windPulse],
          getTargetColor: [windPulse],
        },
      }),

    showColumns &&
      new ColumnLayer<Station>({
        id: "pm25-columns",
        data: stations,
        diskResolution: 14,
        radius: 520,
        extruded: true,
        pickable: true,
        elevationScale: 42,
        getPosition: (d) => [d.longitude, d.latitude],
        getElevation: (d) => getStationDisplayPm(d),
        getFillColor: (d) => {
          const rgb = aqiRgb(getStationDisplayPm(d));
          const isSelected = d.station_id === selectedStationId;
          return isSelected ? [255, 255, 255, 245] : [rgb[0], rgb[1], rgb[2], 215];
        },
        getLineColor: (d) => (d.station_id === selectedStationId ? [16, 185, 129, 255] : [15, 23, 42, 180]),
        stroked: true,
        lineWidthMinPixels: 1.5,
        onClick: (info) => {
          if (info.object) onSelectStation(info.object.station_id);
        },
        onHover: (info) => {
          if (info.object) {
            const sim = simLookup.get(info.object.station_id);
            setHoverInfo({
              x: info.x,
              y: info.y,
              station: info.object,
              simPm: sim?.simulated_pm25,
              delta: sim?.pm25_delta,
              ndviDelta: showSimulatedOverlay ? sim?.ndvi_delta : undefined,
              uhiCooling: showSimulatedOverlay ? sim?.uhi_cooling_c : undefined,
            });
          } else {
            setHoverInfo(null);
          }
        },
        updateTriggers: {
          getElevation: [selectedStationId, simLookup, replayLookup, showSimulatedOverlay],
          getFillColor: [selectedStationId, simLookup, replayLookup, showSimulatedOverlay],
        },
      }),

    !showColumns &&
      new ScatterplotLayer<Station>({
        id: "station-dots",
        data: stations,
        pickable: true,
        radiusUnits: "meters",
        getPosition: (d) => [d.longitude, d.latitude],
        getRadius: (d) => (d.station_id === selectedStationId ? 750 : 520),
        getFillColor: (d) => {
          const rgb = aqiRgb(getStationDisplayPm(d));
          return [rgb[0], rgb[1], rgb[2], 230];
        },
        stroked: true,
        getLineColor: [255, 255, 255, 220],
        lineWidthMinPixels: 1.5,
        onClick: (info) => {
          if (info.object) onSelectStation(info.object.station_id);
        },
      }),

    new TextLayer<Station>({
      id: "station-labels",
      data: stations,
      pickable: false,
      getPosition: (d) => [d.longitude, d.latitude],
      getText: (d) => d.name,
      getSize: 11,
      getColor: (d) => (d.station_id === selectedStationId ? [110, 231, 183, 255] : [203, 213, 225, 210]),
      getPixelOffset: [0, -18],
      fontFamily: "Inter, sans-serif",
      fontWeight: 600,
    }),
  ].filter(Boolean);

  return (
    <div className="relative h-full w-full overflow-hidden rounded-xl border border-slate-800/80 bg-[#070d18]">
      <div ref={mapContainerRef} className="absolute inset-0 h-full w-full" />

      <DeckGL
        viewState={viewState}
        controller={true}
        onViewStateChange={(e) => setViewState(e.viewState as ViewState)}
        layers={layers}
        getCursor={({ isHovering }) => (isHovering ? "pointer" : "grab")}
      />

      {/* Layer Controls Overlay */}
      <div className="pointer-events-auto absolute top-3 left-3 z-10 flex flex-col gap-1.5 rounded-xl border border-slate-700/70 bg-slate-950/85 p-2.5 backdrop-blur-md">
        {replayFrame && (
          <div className="mb-0.5 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-2 py-1 font-mono text-[10px] font-semibold text-cyan-200">
            REPLAY +{replayFrame.hour_index}h · {replayFrame.timestamp.slice(5, 16)}
          </div>
        )}
        <div className="flex items-center gap-1.5 px-1 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
          <Layers className="h-3.5 w-3.5 text-cyan-400" />
          2.5D Digital Twin Layers
        </div>
        <button
          onClick={() => setShowColumns((v) => !v)}
          className={`flex items-center gap-2 rounded-lg px-2.5 py-1.5 text-xs font-medium transition ${
            showColumns ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40" : "bg-slate-900/80 text-slate-400 border border-slate-800"
          }`}
        >
          <Eye className="h-3.5 w-3.5" /> 3D PM2.5 Columns
        </button>
        <button
          onClick={() => setShowHeatmap((v) => !v)}
          className={`flex items-center gap-2 rounded-lg px-2.5 py-1.5 text-xs font-medium transition ${
            showHeatmap ? "bg-orange-500/20 text-orange-300 border border-orange-500/40" : "bg-slate-900/80 text-slate-400 border border-slate-800"
          }`}
        >
          <Flame className="h-3.5 w-3.5" /> Pollution Heatmap
        </button>
        <button
          onClick={() => setShowGreenCover((v) => !v)}
          className={`flex items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-xs font-medium transition ${
            showGreenCover ? "bg-green-500/20 text-green-300 border border-green-500/40" : "bg-slate-900/80 text-slate-400 border border-slate-800"
          }`}
        >
          <span className="flex items-center gap-2">
            <Trees className="h-3.5 w-3.5" /> Green Cover (NDVI)
          </span>
          {treeBoost > 0 && showGreenCover && (
            <span className="rounded bg-emerald-400/25 px-1 text-[10px] font-mono text-emerald-200">
              +{(simulationResult?.policy.urban_trees_thousands ?? 0).toFixed(0)}k
            </span>
          )}
        </button>
        <button
          onClick={() => setShowUhi((v) => !v)}
          className={`flex items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-xs font-medium transition ${
            showUhi ? "bg-rose-500/20 text-rose-300 border border-rose-500/40" : "bg-slate-900/80 text-slate-400 border border-slate-800"
          }`}
        >
          <span className="flex items-center gap-2">
            <Thermometer className="h-3.5 w-3.5" /> Heat Island (UHI)
          </span>
          {activeUhiCooling > 0 && showUhi && (
            <span className="rounded bg-sky-400/25 px-1 text-[10px] font-mono text-sky-200">
              -{activeUhiCooling.toFixed(1)}°C
            </span>
          )}
        </button>
        <button
          onClick={() => setShowRoads((v) => !v)}
          className={`flex items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-xs font-medium transition ${
            showRoads ? "bg-amber-500/20 text-amber-300 border border-amber-500/40" : "bg-slate-900/80 text-slate-400 border border-slate-800"
          }`}
        >
          <span className="flex items-center gap-2">
            <Route className="h-3.5 w-3.5" /> Road Traffic
          </span>
          {activeTrafficReductionPct > 0 && showRoads && (
            <span className="rounded bg-emerald-400/25 px-1 text-[10px] font-mono text-emerald-200">
              -{activeTrafficReductionPct.toFixed(0)}%
            </span>
          )}
        </button>
        <button
          onClick={() => setShowBuildings((v) => !v)}
          className={`flex items-center gap-2 rounded-lg px-2.5 py-1.5 text-xs font-medium transition ${
            showBuildings ? "bg-slate-500/25 text-slate-100 border border-slate-400/50" : "bg-slate-900/80 text-slate-400 border border-slate-800"
          }`}
        >
          <Building2 className="h-3.5 w-3.5" /> 3D Buildings
        </button>
        <button
          onClick={() => setShowWindArcs((v) => !v)}
          className={`flex items-center gap-2 rounded-lg px-2.5 py-1.5 text-xs font-medium transition ${
            showWindArcs ? "bg-cyan-500/20 text-cyan-300 border border-cyan-500/40" : "bg-slate-900/80 text-slate-400 border border-slate-800"
          }`}
        >
          <Wind className="h-3.5 w-3.5" /> Wind Graph Arcs ({activeWindArcs.length})
        </button>
        <button
          onClick={() => setShowEquity((v) => !v)}
          className={`flex items-center gap-2 rounded-lg px-2.5 py-1.5 text-xs font-medium transition ${
            showEquity ? "bg-purple-500/20 text-purple-300 border border-purple-500/40" : "bg-slate-900/80 text-slate-400 border border-slate-800"
          }`}
        >
          <ShieldAlert className="h-3.5 w-3.5" /> Equity Hotspots
        </button>
        {simulationResult && (
          <button
            onClick={() => setShowSimulatedOverlay((v) => !v)}
            className={`mt-0.5 flex items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-xs font-semibold transition ${
              showSimulatedOverlay
                ? "bg-teal-500/25 text-teal-200 border border-teal-400/50"
                : "bg-slate-900/80 text-slate-400 border border-slate-800"
            }`}
          >
            <span>What-If Overlay</span>
            <span>{showSimulatedOverlay ? "ON" : "OFF"}</span>
          </button>
        )}
      </div>

      {/* CPCB Legend */}
      <div className="pointer-events-auto absolute bottom-3 left-3 z-10 rounded-xl border border-slate-700/70 bg-slate-950/85 px-3 py-2 text-[11px] backdrop-blur-md">
        <div className="mb-1 font-semibold text-slate-300">PM2.5 (µg/m³) · CPCB Scale</div>
        <div className="flex items-center gap-2 text-slate-400">
          <span className="flex items-center gap-1"><i className="inline-block h-2.5 w-2.5 rounded-full bg-green-500" />≤30</span>
          <span className="flex items-center gap-1"><i className="inline-block h-2.5 w-2.5 rounded-full bg-lime-400" />60</span>
          <span className="flex items-center gap-1"><i className="inline-block h-2.5 w-2.5 rounded-full bg-yellow-400" />90</span>
          <span className="flex items-center gap-1"><i className="inline-block h-2.5 w-2.5 rounded-full bg-orange-500" />120</span>
          <span className="flex items-center gap-1"><i className="inline-block h-2.5 w-2.5 rounded-full bg-red-500" />250+</span>
          <span className="ml-2 border-l border-slate-700 pl-2 text-purple-300">● High Equity Ring</span>
          {showGreenCover && (
            <span className="ml-1 border-l border-slate-700 pl-2 text-emerald-300">
              ■ NDVI Green Lungs
            </span>
          )}
          {showUhi && (
            <span className="ml-1 border-l border-slate-700 pl-2 text-rose-300">
              ■ UHI Amber→Crimson
            </span>
          )}
          {showRoads && (
            <span className="ml-1 border-l border-slate-700 pl-2 text-amber-300">
              ━ Arterials
            </span>
          )}
        </div>
      </div>

      {/* Hover Tooltip */}
      {hoverInfo && (
        <div
          className="pointer-events-none absolute z-20 w-60 rounded-xl border border-slate-700 bg-slate-950/95 p-3 text-xs shadow-2xl backdrop-blur"
          style={{ left: Math.min(hoverInfo.x + 12, 520), top: Math.max(hoverInfo.y - 20, 12) }}
        >
          <div className="flex items-center justify-between">
            <span className="font-bold text-white">{hoverInfo.station.name}</span>
            <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] uppercase text-cyan-300">
              {hoverInfo.station.zone_type.replace("_", " ")}
            </span>
          </div>
          <div className="mt-1.5 grid grid-cols-2 gap-y-1 text-[11px] text-slate-300">
            <span>Observed PM2.5:</span>
            <span className="text-right font-mono font-semibold text-amber-300">
              {hoverInfo.station.latest_pm25?.toFixed(1)} µg/m³
            </span>
            {hoverInfo.simPm !== undefined && (
              <>
                <span>Simulated PM2.5:</span>
                <span className="text-right font-mono font-semibold text-emerald-300">
                  {hoverInfo.simPm.toFixed(1)} ({hoverInfo.delta?.toFixed(1)})
                </span>
              </>
            )}
            <span>CPCB AQI:</span>
            <span className="text-right font-mono">{hoverInfo.station.latest_cpcb_aqi?.toFixed(0)}</span>
            <span>Equity Weight:</span>
            <span className="text-right font-mono text-purple-300">{hoverInfo.station.equity_weight.toFixed(3)}</span>
            <span>Schools / Hosp:</span>
            <span className="text-right font-mono">
              {hoverInfo.station.schools_within_2_5km} / {hoverInfo.station.hospitals_within_2_5km}
            </span>
            <span>NDVI:</span>
            <span className="text-right font-mono text-emerald-300">
              {hoverInfo.station.ndvi_score != null ? hoverInfo.station.ndvi_score.toFixed(3) : "—"}
              {hoverInfo.ndviDelta && hoverInfo.ndviDelta > 0 ? ` (+${hoverInfo.ndviDelta.toFixed(4)})` : ""}
            </span>
            <span>Green Cover:</span>
            <span className="text-right font-mono text-green-300">
              {hoverInfo.station.green_cover_pct != null ? `${hoverInfo.station.green_cover_pct.toFixed(1)}%` : "—"}
            </span>
            <span>Surface Temp:</span>
            <span className="text-right font-mono text-orange-300">
              {hoverInfo.station.surface_temp_c != null
                ? `${(hoverInfo.station.surface_temp_c - (hoverInfo.uhiCooling ?? 0)).toFixed(1)} °C`
                : "—"}
            </span>
            <span>UHI ΔT:</span>
            <span className="text-right font-mono text-rose-300">
              {hoverInfo.station.uhi_intensity_c != null
                ? `${(hoverInfo.station.uhi_intensity_c - (hoverInfo.uhiCooling ?? 0)) >= 0 ? "+" : ""}${(hoverInfo.station.uhi_intensity_c - (hoverInfo.uhiCooling ?? 0)).toFixed(2)} °C`
                : "—"}
            </span>
          </div>
        </div>
      )}
    </div>
  );
}
