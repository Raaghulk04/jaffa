"""Basic endpoint behavior using a small local match fixture."""

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
import torch

from api import BASE_DIR, app
from changes import available_players, prepare_scenario


class EndpointTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.database = Path(self.temp.name) / "matches.db"
        self.match = {
            "match_id": "one",
            "info": {
                "date": "2024-01-01", "teams": ["A", "B"],
                "players": {t: [f"{t}{i}" for i in range(1, 12)] for t in ("A", "B")},
            },
            "innings": [
                {"team": team, "overs": [{"over": 0, "deliveries": [
                    {"batter": f"{team}1", "non_striker": f"{team}2",
                     "bowler": "B1" if team == "A" else "A1",
                     "runs": {"total": 1}, "extras": {}} for _ in range(6)
                ]}]}
                for team in ("A", "B")
            ],
        }
        with sqlite3.connect(self.database) as conn:
            conn.execute("CREATE TABLE matches (match_id TEXT PRIMARY KEY, match_json TEXT)")
            conn.execute("INSERT INTO matches VALUES (?, ?)", ("one", json.dumps(self.match)))
            conn.execute("INSERT INTO matches VALUES (?, ?)", (
                "incomplete", json.dumps({"match_id": "incomplete", "innings": []}),
            ))
        metadata = {
            "one": {"match_id": "one", "season": "2024", "team1": "A", "team2": "B"},
            "two": {"match_id": "two", "season": "2025", "team1": "C", "team2": "A"},
        }
        self.enterContext(patch("api.load_model", return_value=(object(), object(), None)))
        self.enterContext(patch("api.load_match_index", return_value=metadata))
        self.enterContext(patch.dict("os.environ", {"JAFFA_MATCHES_PATH": str(self.database)}))
        await self.enterAsyncContext(app.router.lifespan_context(app))
        self.client = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test",
        ))

    async def test_health_and_readiness(self):
        response = await self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok", "match_count": 2})
        with patch.object(app.state, "model", None):
            self.assertEqual((await self.client.get("/health")).status_code, 503)

    async def test_listing_pagination_and_filters(self):
        response = await self.client.get("/v1/matches", params={"limit": 1})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["total"], 2)
        self.assertEqual(response.json()["matches"][0]["match_id"], "two")
        response = await self.client.get("/v1/matches", params={"offset": 1, "limit": 1})
        self.assertEqual(response.json()["matches"][0]["match_id"], "one")
        response = await self.client.get("/v1/matches", params={"season": "2024", "team": "B"})
        self.assertEqual(response.json()["total"], 1)
        response = await self.client.get("/v1/matches", params={"team": "missing"})
        self.assertEqual(response.json(), {"total": 0, "matches": []})
        for params in ({"limit": 0}, {"limit": 101}, {"offset": -1}):
            self.assertEqual((await self.client.get("/v1/matches", params=params)).status_code, 422)

    async def test_details_return_full_match(self):
        response = await self.client.get("/v1/matches/one")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), self.match)

    async def test_missing_or_ineligible_match_reports_client_error(self):
        for path in ("/v1/matches/missing", "/v1/matches/missing/trace"):
            self.assertEqual((await self.client.get(path)).status_code, 404)
        response = await self.client.post("/v1/simulations", json={"match_id": "missing", "from_over": 0})
        self.assertEqual(response.status_code, 404)
        self.assertEqual((await self.client.get("/v1/matches/incomplete")).status_code, 422)

    async def test_trace_uses_loaded_resources(self):
        with patch("api.compute_trace", return_value={"innings1": [], "innings2": []}) as trace, \
                patch("inference.torch.load", side_effect=AssertionError("Model reloaded")):
            response = await self.client.get("/v1/matches/one/trace")
        self.assertEqual(response.status_code, 200)
        trace.assert_called_once_with(
            app.state.model, app.state.vocab, app.state.form_index, self.match, app.state.device,
        )

    async def test_simulation_forwards_validated_settings(self):
        body = {"match_id": "one", "from_innings": 2, "from_over": 1, "num_sims": 2, "seed": 7}
        with patch("api.run_simulation", return_value={"team2_win_prob": 0.5}) as simulate:
            response = await self.client.post("/v1/simulations", json=body)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"team2_win_prob": 0.5})
        simulate.assert_called_once_with(
            app.state.model, app.state.vocab, app.state.form_index, self.match,
            2, 1, 2, 7, app.state.device,
        )

    async def test_invalid_simulation_never_runs_model(self):
        invalid = [
            {"num_sims": 0}, {"num_sims": 101}, {"from_innings": 3},
            {"from_over": -1}, {"from_over": 21}, {"from_over": 0.5},
            {"from_over": 2}, {"seed": -1}, {"user_changes": {"extra_wickets": 1}},
        ]
        with patch("api.run_simulation") as simulate:
            for overrides in invalid:
                with self.subTest(overrides=overrides):
                    body = {"match_id": "one", "from_over": 0, **overrides}
                    response = await self.client.post("/v1/simulations", json=body)
                    self.assertEqual(response.status_code, 422, response.text)
            simulate.assert_not_called()

    async def test_delivery_change_is_forwarded_without_over_checkpoint(self):
        change = {"type": "delivery_wicket", "delivery_index": 2, "incoming_batter": "B3"}
        with patch("api.run_simulation", return_value={"checkpoint": {"wickets": 1}}) as simulate:
            response = await self.client.post("/v1/simulations", json={"match_id": "one", "change": change})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(simulate.call_args.kwargs["change"], change)

    async def test_invalid_player_and_missing_wicket_batter_return_422(self):
        invalid = [
            {"type": "delivery_wicket", "delivery_index": 2},
            {"type": "delivery_wicket", "delivery_index": 2, "incoming_batter": "A3"},
            {"type": "delivery_wicket", "delivery_index": 2, "incoming_batter": "B1"},
            {"type": "next_over_bowler", "bowler": "B3"},
        ]
        for change in invalid:
            body = {"match_id": "one", "change": change}
            if change["type"] == "next_over_bowler":
                body["from_over"] = 0
            with self.subTest(change=change):
                response = await self.client.post("/v1/simulations", json=body)
                self.assertEqual(response.status_code, 422, response.text)

    async def test_openapi_includes_routes_and_input_schema(self):
        schema = (await self.client.get("/openapi.json")).json()
        self.assertEqual(set(schema["paths"]), {
            "/health", "/v1/matches", "/v1/matches/{match_id}",
            "/v1/matches/{match_id}/trace", "/v1/simulations",
        })
        self.assertIn("SimulationRequest", schema["components"]["schemas"])


@unittest.skipUnless(
    (BASE_DIR / "data/encoder_decoder_checkpoint.pt").is_file()
    and (BASE_DIR / "data/matches.db").is_file(),
    "Requires the local checkpoint and match database",
)
class RealEndpointTests(unittest.IsolatedAsyncioTestCase):
    async def test_endpoints_with_real_model_and_database(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        with patch("inference.torch.load", wraps=torch.load) as load:
            async with app.router.lifespan_context(app):
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://test",
                ) as client:
                    self.assertEqual((await client.get("/health")).status_code, 200)
                    listing = await client.get("/v1/matches", params={"limit": 1})
                    self.assertEqual(listing.status_code, 200)
                    match_id = listing.json()["matches"][0]["match_id"]
                    details = await client.get(f"/v1/matches/{match_id}")
                    self.assertEqual(details.status_code, 200)
                    match = details.json()
                    trace = await client.get(f"/v1/matches/{match_id}/trace")
                    self.assertEqual(trace.status_code, 200, trace.text)
                    self.assertTrue(trace.json()["innings2"])
                    simulation = await client.post("/v1/simulations", json={
                        "match_id": match_id, "from_over": 6, "num_sims": 2,
                    })
                    self.assertEqual(simulation.status_code, 200, simulation.text)
                    self.assertEqual(len(simulation.json()["inn2_scores"]), 2)
                    chase = [d for over in match["innings"][1]["overs"] for d in over["deliveries"]]
                    delivery_index = next(
                        i for i, d in enumerate(chase, 1)
                        if not ({"wides", "noballs"} & d.get("extras", {}).keys())
                    )
                    scenario, *_ = prepare_scenario(match, 2, 0, {
                        "type": "delivery_runs", "delivery_index": delivery_index, "runs": 0,
                    })
                    batting_team = scenario["innings"][1]["team"]
                    players = available_players(scenario, batting_team)
                    used = {p for d in chase[:delivery_index] for p in (d["batter"], d["non_striker"])}
                    incoming = next(p for p in players if p not in used)
                    wicket = await client.post("/v1/simulations", json={
                        "match_id": match_id, "num_sims": 2,
                        "change": {"type": "delivery_wicket", "delivery_index": delivery_index, "incoming_batter": incoming},
                    })
                    self.assertEqual(wicket.status_code, 200, wicket.text)
                    wickets_before = sum(bool(d.get("wickets")) for d in chase[:delivery_index - 1])
                    self.assertEqual(wicket.json()["checkpoint"]["wickets"], wickets_before + 1)
                    self.assertIn(incoming, (wicket.json()["checkpoint"]["striker"], wicket.json()["checkpoint"]["non_striker"]))
                    fielding_team = scenario["innings"][0]["team"]
                    start, *_ = prepare_scenario(match, 2, 0)
                    bowler = available_players(start, fielding_team)[0]
                    bowling = await client.post("/v1/simulations", json={
                        "match_id": match_id, "from_over": 0, "num_sims": 2,
                        "change": {"type": "next_over_bowler", "bowler": bowler},
                    })
                    self.assertEqual(bowling.status_code, 200, bowling.text)
                    self.assertEqual(bowling.json()["checkpoint"]["next_bowler"], bowler)
                    load.assert_called_once()


if __name__ == "__main__":
    unittest.main()
