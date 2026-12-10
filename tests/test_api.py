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


class EndpointTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.database = Path(self.temp.name) / "matches.db"
        self.match = {
            "match_id": "one",
            "info": {"date": "2024-01-01", "teams": ["A", "B"]},
            "innings": [
                {"team": team, "overs": [{"over": 0, "deliveries": [
                    {"runs": {"total": 1}, "extras": {}} for _ in range(6)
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
                    self.assertEqual((await client.get(f"/v1/matches/{match_id}")).status_code, 200)
                    trace = await client.get(f"/v1/matches/{match_id}/trace")
                    self.assertEqual(trace.status_code, 200, trace.text)
                    self.assertTrue(trace.json()["innings2"])
                    simulation = await client.post("/v1/simulations", json={
                        "match_id": match_id, "from_over": 6, "num_sims": 2,
                    })
                    self.assertEqual(simulation.status_code, 200, simulation.text)
                    self.assertEqual(len(simulation.json()["inn2_scores"]), 2)
                    load.assert_called_once()


if __name__ == "__main__":
    unittest.main()
