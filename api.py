"""Basic match browsing, prediction, and simulation endpoints."""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

import torch
from fastapi import APIRouter, FastAPI, HTTPException, Query

from inference import compute_trace, load_match, load_match_index, load_model, run_simulation
from schemas import SimulationRequest

BASE_DIR = Path(__file__).resolve().parent

router = APIRouter(prefix="/v1")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Before yield: run once when the server starts.
    checkpoint_path = BASE_DIR / os.getenv(
        "JAFFA_CHECKPOINT_PATH", "data/encoder_decoder_checkpoint.pt"
    )
    database_path = BASE_DIR / os.getenv("JAFFA_MATCHES_PATH", "data/matches.db")
    device = torch.device(os.getenv("JAFFA_DEVICE", "cpu"))

    model, vocab, form_index = load_model(checkpoint_path, device)
    matches = load_match_index(database_path)

    # app.state lets future route handlers reuse these objects.
    app.state.model = model
    app.state.vocab = vocab
    app.state.form_index = form_index
    app.state.matches = matches
    app.state.database_path = database_path
    app.state.device = device
    app.state.inference_lock = Lock()
    try:
        yield
    finally:
        # After yield: release references when the server stops.
        app.state.model = None
        app.state.vocab = None
        app.state.form_index = None
        app.state.matches = None


app = FastAPI(title="Jaffa API", lifespan=lifespan)


@app.get("/health")
async def health():
    """Report whether the model and match index are ready."""
    if getattr(app.state, "model", None) is None:
        raise HTTPException(status_code=503, detail="Model is not ready")
    return {"status": "ok", "match_count": len(app.state.matches)}


@router.get("/matches")
async def list_matches(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    season: str | None = None,
    team: str | None = None,
):
    """List match metadata, newest first, with optional exact season/team filters."""
    matches = list(reversed(app.state.matches.values()))
    if season is not None:
        matches = [m for m in matches if str(m["season"]) == season]
    if team is not None:
        matches = [m for m in matches if team in (m["team1"], m["team2"])]
    return {"total": len(matches), "matches": matches[offset:offset + limit]}


@router.get("/matches/{match_id}")
def get_match(match_id: str):
    """Return the complete historical match, including delivery data."""
    try:
        return load_match(app.state.database_path, match_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Match not found") from None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/matches/{match_id}/trace")
def get_trace(match_id: str):
    """Return historical predictions for every delivery in both innings."""
    match = get_match(match_id)
    # Keep heavy model calls off the event loop and run one at a time.
    with app.state.inference_lock:
        return compute_trace(
            app.state.model, app.state.vocab, app.state.form_index, match, app.state.device
        )


@router.post("/simulations")
def simulate(body: SimulationRequest):
    """Run a simulation and return its result when computation finishes."""
    match = get_match(body.match_id)
    from_over = body.from_over if body.from_over is not None else 6
    change = body.change.model_dump() if body.change else None
    innings = [inn for inn in match["innings"] if not inn.get("super_over", False)]
    deliveries = [
        d for over in innings[body.from_innings - 1].get("overs", [])
        if over["over"] < from_over for d in over.get("deliveries", [])
    ]
    legal_balls = sum(
        "wides" not in d.get("extras", {}) and "noballs" not in d.get("extras", {})
        for d in deliveries
    )
    if not (change and change["type"].startswith("delivery_")) and legal_balls < from_over * 6:
        raise HTTPException(status_code=422, detail="Checkpoint exceeds completed overs in this innings")
    with app.state.inference_lock:
        try:
            return run_simulation(
                app.state.model, app.state.vocab, app.state.form_index, match,
                body.from_innings, from_over, body.num_sims, body.seed, app.state.device,
                **({"change": change} if change else {}),
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc


app.include_router(router)
