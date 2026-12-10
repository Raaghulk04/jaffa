"""Small checks for the first FastAPI learning milestone."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
import torch

from api import BASE_DIR, app
from inference import compute_trace, load_match, load_match_index, load_model, run_simulation


class StartupTests(unittest.IsolatedAsyncioTestCase):
    async def test_startup_loads_once_and_reuses_resources(self):
        model, vocab, form_index = object(), object(), object()
        with patch("api.load_model", return_value=(model, vocab, form_index)) as load, \
                patch("api.load_match_index", return_value={"example": {}}) as index:
            async with app.router.lifespan_context(app):
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://test"
                ) as client:
                    for path in ("/docs", "/openapi.json", "/docs"):
                        self.assertEqual((await client.get(path)).status_code, 200)
                        self.assertIs(app.state.model, model)
                load.assert_called_once()
                index.assert_called_once()
            self.assertIsNone(app.state.model)
            self.assertIsNone(app.state.matches)

    async def test_missing_checkpoint_prevents_startup(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = str(Path(directory) / "missing.pt")
            with patch.dict("os.environ", {"JAFFA_CHECKPOINT_PATH": missing}):
                with self.assertRaisesRegex(FileNotFoundError, "Model checkpoint not found"):
                    async with app.router.lifespan_context(app):
                        self.fail("Startup should fail")


DATA = BASE_DIR / "data"


@unittest.skipUnless(
    (DATA / "encoder_decoder_checkpoint.pt").is_file() and (DATA / "matches.db").is_file(),
    "Requires the local checkpoint and match database",
)
class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.device = torch.device("cpu")
        cls.resources = load_model(DATA / "encoder_decoder_checkpoint.pt", cls.device)
        cls.matches = load_match_index(DATA / "matches.db")
        cls.match = load_match(DATA / "matches.db", next(iter(cls.matches)))

    @classmethod
    def tearDownClass(cls):
        del cls.resources
        torch.set_num_threads(cls.previous_threads)

    def test_trace_returns_data_without_printing_or_reloading(self):
        model, vocab, form_index = self.resources
        output = io.StringIO()
        with contextlib.redirect_stdout(output), \
                patch("inference.torch.load", side_effect=AssertionError("Reloaded")):
            result = compute_trace(model, vocab, form_index, self.match, self.device)
        self.assertEqual(output.getvalue(), "")
        self.assertFalse(model.training)
        self.assertTrue(result["innings1"])
        self.assertTrue(result["innings2"])
        json.dumps(result, allow_nan=False)

    def test_simulation_preserves_seeded_results(self):
        model, vocab, form_index = self.resources
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            first = run_simulation(model, vocab, form_index, self.match, 2, 6, 2, 42, self.device)
            second = run_simulation(model, vocab, form_index, self.match, 2, 6, 2, 42, self.device)
        self.assertEqual(output.getvalue(), "")
        for key in first.keys() - {"elapsed_sec"}:
            self.assertEqual(first[key], second[key])
        json.dumps(first, allow_nan=False)

    def test_unknown_match_reports_an_error(self):
        with self.assertRaises(KeyError):
            load_match(DATA / "matches.db", "unknown-match")


if __name__ == "__main__":
    unittest.main()
