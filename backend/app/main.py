"""FastAPI entrypoint for the AtmosTwin AI Digital Twin backend."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from backend.app.schemas import (
    ChatRequest,
    ChatResponse,
    CityGeometryResponse,
    CounterfactualEpisodesResponse,
    CounterfactualReplayRequest,
    CounterfactualReplayResponse,
    ExplainResponse,
    ForecastResponse,
    GrapAlertsResponse,
    HealthResponse,
    HistoryTrendsResponse,
    OptimizeRequest,
    PolicyBriefRequest,
    PolicyInput,
    RefreshDataRequest,
    RefreshDataResponse,
    StationsResponse,
    UhiResponse,
    VegetationResponse,
)
from backend.app.services import AtmosTwinService
from ml.optimization.what_if_simulator import PolicyPortfolio


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.service = AtmosTwinService()
    yield


app = FastAPI(
    title="AtmosTwin AI API",
    description="Equity-Aware Spatio-Temporal Digital Twin for Urban Air Quality & Decarbonization (Delhi NCT)",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _svc(request: Request) -> AtmosTwinService:
    return request.app.state.service


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> dict:
    return _svc(request).get_health()


@app.get("/stations", response_model=StationsResponse)
def stations(request: Request) -> dict:
    return _svc(request).get_stations()


@app.get("/satellite/vegetation", response_model=VegetationResponse)
def satellite_vegetation(request: Request) -> dict:
    try:
        return _svc(request).get_vegetation()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/satellite/uhi", response_model=UhiResponse)
def satellite_uhi(request: Request) -> dict:
    try:
        return _svc(request).get_uhi()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/city/geometry", response_model=CityGeometryResponse)
def city_geometry(request: Request, include_buildings: bool = True) -> dict:
    return _svc(request).get_city_geometry(include_buildings=include_buildings)


@app.get("/alerts/grap", response_model=GrapAlertsResponse)
def grap_alerts(request: Request) -> dict:
    return _svc(request).get_grap_alerts()


@app.get("/counterfactual/episodes", response_model=CounterfactualEpisodesResponse)
def counterfactual_episodes(request: Request, hours: int = 72) -> dict:
    return _svc(request).get_counterfactual_episodes(hours=hours)


@app.post("/counterfactual/replay", response_model=CounterfactualReplayResponse)
def counterfactual_replay(payload: CounterfactualReplayRequest, request: Request) -> dict:
    pol = PolicyPortfolio(**payload.policy.model_dump())
    return _svc(request).run_counterfactual(
        episode_start_ts=payload.episode_start_ts,
        hours=payload.hours,
        policy=pol,
        station_id=payload.station_id,
    )


@app.get("/history/trends", response_model=HistoryTrendsResponse)
def history_trends(
    request: Request,
    station_id: str | None = None,
    days: int = Query(90, ge=1, le=365),
    granularity: Literal["daily", "hourly"] = "daily",
) -> dict:
    try:
        return _svc(request).get_history_trends(
            station_id=station_id,
            days=days,
            granularity=granularity,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


PollutantParam = Literal["pm2_5", "pm10", "nitrogen_dioxide", "ozone", "sulphur_dioxide", "cpcb_aqi"]


@app.get("/forecast/{station_id}", response_model=ForecastResponse)
def forecast(station_id: str, request: Request, pollutant: PollutantParam = "pm2_5") -> dict:
    try:
        return _svc(request).get_forecast(station_id, pollutant=pollutant)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/explain/{station_id}", response_model=ExplainResponse)
def explain(station_id: str, request: Request) -> dict:
    try:
        return _svc(request).get_explain(station_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/simulate")
def simulate(payload: PolicyInput, request: Request) -> dict:
    portfolio = PolicyPortfolio(**payload.model_dump())
    return _svc(request).simulate(portfolio)


@app.post("/optimize")
def optimize(payload: OptimizeRequest, request: Request) -> dict:
    return _svc(request).optimize(
        max_budget_inr_crore=payload.max_budget_inr_crore,
        max_mobility_loss_pct=payload.max_mobility_loss_pct,
        pop_size=payload.pop_size,
        n_gen=payload.n_gen,
    )


@app.post("/refresh-data", response_model=RefreshDataResponse)
def refresh_data(request: Request, payload: RefreshDataRequest | None = None) -> dict:
    req = payload or RefreshDataRequest()
    try:
        return _svc(request).refresh_data(past_days=req.past_days, forecast_days=req.forecast_days)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Ingestion refresh failed: {exc}") from exc


@app.post("/reports/policy-brief")
def policy_brief(payload: PolicyBriefRequest, request: Request) -> Response:
    pol = PolicyPortfolio(**payload.policy.model_dump())
    content, media_type, filename = _svc(request).generate_policy_brief(
        policy=pol,
        max_budget_inr_crore=payload.max_budget_inr_crore,
        max_mobility_loss_pct=payload.max_mobility_loss_pct,
        station_id=payload.station_id,
        fmt=payload.format,
    )
    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, request: Request) -> dict:
    pol = PolicyPortfolio(**payload.policy.model_dump()) if payload.policy is not None else None
    hist = [{"role": m.role, "content": m.content} for m in payload.history]
    return _svc(request).chat(
        message=payload.message,
        station_id=payload.station_id,
        policy=pol,
        max_budget_inr_crore=payload.max_budget_inr_crore,
        max_mobility_loss_pct=payload.max_mobility_loss_pct,
        history=hist,
    )
