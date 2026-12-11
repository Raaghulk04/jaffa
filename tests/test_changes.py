"""Delivery edits must change model inputs without using the recorded future."""

from copy import deepcopy
import unittest
from unittest.mock import patch

from pydantic import ValidationError
import torch

from changes import deliveries, prepare_scenario
from dataset import MatchVocab
from encoder import InningsEncoderDecoder, ModelConfig
from schemas import SimulationRequest
from simulation import _rollout_innings_batched, _set_next_bowler, run_simulation


def make_match():
    teams = {team: [f"{team}{n}" for n in range(1, 12)] for team in ("A", "B")}
    innings = []
    for batting, bowling in (("A", "B"), ("B", "A")):
        overs = []
        for over in range(2):
            striker, non_striker = (1, 2) if over == 0 else (2, 1)
            overs.append({"over": over, "deliveries": [
                {"batter": f"{batting}{striker}", "non_striker": f"{batting}{non_striker}",
                 "bowler": f"{bowling}{over + 1}", "runs": {"batter": 0, "extras": 0, "total": 0}}
                for _ in range(6)
            ]})
        innings.append({"team": batting, "overs": overs})
    innings[1]["target"] = {"runs": 20, "overs": 2}
    return {"match_id": "example", "info": {
        "date": "2020-01-01", "teams": ["A", "B"], "players": teams,
        "venue": "Ground", "overs": 2, "toss": {"winner": "A", "decision": "bat"},
    }, "innings": innings}


class SchemaTests(unittest.TestCase):
    def test_requires_exactly_one_typed_change_and_batter_on_wicket(self):
        invalid = [
            {"type": "delivery_wicket", "delivery_index": 1},
            {"type": "delivery_wicket", "delivery_index": 1, "incoming_batter": " "},
            {"type": "delivery_runs", "delivery_index": 1, "runs": 2, "incoming_batter": "B3"},
            {"type": "delivery_runs", "delivery_index": 0, "runs": 2},
            {"type": "delivery_runs", "delivery_index": 1, "runs": 7},
            [{"type": "delivery_runs", "delivery_index": 1, "runs": 2}],
        ]
        for change in invalid:
            with self.subTest(change=change), self.assertRaises(ValidationError):
                SimulationRequest(match_id="example", change=change)
        with self.assertRaises(ValidationError):
            SimulationRequest(match_id="example", from_over=1, change={
                "type": "delivery_runs", "delivery_index": 1, "runs": 2,
            })
        with self.assertRaises(ValidationError):
            SimulationRequest(match_id="example", change={"type": "next_over_bowler", "bowler": "A3"})


class ScenarioTests(unittest.TestCase):
    def setUp(self):
        self.match = make_match()

    def test_edit_replaces_ball_and_truncates_without_mutating_original(self):
        original = deepcopy(self.match)
        scenario, count, incoming, bowler = prepare_scenario(self.match, 2, 6, {
            "type": "delivery_runs", "delivery_index": 7, "runs": 2,
        })
        self.assertEqual(self.match, original)
        self.assertEqual(count, 7)
        self.assertEqual(deliveries(scenario["innings"][1])[-1]["runs"]["total"], 2)
        self.assertIsNone(incoming)
        self.assertIsNone(bowler)

    def test_batter_must_be_an_unused_member_of_batting_side(self):
        for batter in ("missing", "A3", "B1", "B2"):
            with self.subTest(batter=batter), self.assertRaises(ValueError):
                prepare_scenario(self.match, 2, 6, {
                    "type": "delivery_wicket", "delivery_index": 7, "incoming_batter": batter,
                })
        first = deliveries(self.match["innings"][1])[0]
        first["wickets"] = [{"player_out": "B3", "kind": "run out"}]
        with self.assertRaisesRegex(ValueError, "already"):
            prepare_scenario(self.match, 2, 6, {
                "type": "delivery_wicket", "delivery_index": 7, "incoming_batter": "B3",
            })

    def test_replaced_out_player_cannot_be_selected(self):
        deliveries(self.match["innings"][0])[0]["replacements"] = {"match": [
            {"team": "B", "out": "B3", "in": "B11", "reason": "impact_player"},
        ]}
        with self.assertRaisesRegex(ValueError, "replaced out"):
            prepare_scenario(self.match, 2, 6, {
                "type": "delivery_wicket", "delivery_index": 7, "incoming_batter": "B3",
            })

    def test_only_fielding_side_can_supply_next_bowler(self):
        for bowler in ("missing", "B3"):
            with self.subTest(bowler=bowler), self.assertRaisesRegex(ValueError, "fielding side"):
                prepare_scenario(self.match, 2, 1, {"type": "next_over_bowler", "bowler": bowler})

    def test_editing_illegal_ball_or_nonexistent_delivery_is_rejected(self):
        for index in (0, 13):
            with self.assertRaisesRegex(ValueError, "delivery_index"):
                prepare_scenario(self.match, 2, 0, {"type": "delivery_runs", "delivery_index": index, "runs": 2})
        deliveries(self.match["innings"][1])[0]["extras"] = {"wides": 1}
        with self.assertRaisesRegex(ValueError, "legal ball"):
            prepare_scenario(self.match, 2, 0, {"type": "delivery_runs", "delivery_index": 1, "runs": 2})

    def test_delivery_index_counts_illegal_deliveries(self):
        first = deliveries(self.match["innings"][1])[0]
        first["extras"] = {"wides": 1}
        scenario, count, *_ = prepare_scenario(self.match, 2, 0, {
            "type": "delivery_runs", "delivery_index": 2, "runs": 2,
        })
        self.assertEqual(count, 2)
        kept = deliveries(scenario["innings"][1])
        self.assertEqual(kept[0]["extras"], {"wides": 1})
        self.assertEqual(kept[1]["runs"]["total"], 2)

    def test_bowling_limits_and_finished_innings(self):
        state = {"wkts": 0, "legal_balls": 6, "score": 0, "prev_bowler": "A1",
                 "current_over_bowler": None, "bowler_balls": {"A1": 6, "A2": 6, "A3": 0}}
        with self.assertRaisesRegex(ValueError, "consecutive"):
            _set_next_bowler(state, "A1", 6, 12, 20)
        with self.assertRaisesRegex(ValueError, "quota"):
            _set_next_bowler(state, "A2", 6, 12, 20)
        state["wkts"] = 10
        with self.assertRaisesRegex(ValueError, "ended"):
            _set_next_bowler(state, "A3", 6, 12, 20)


class ChangedSimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.match = make_match()
        cls.vocab = MatchVocab.build([cls.match])
        with torch.random.fork_rng():
            torch.manual_seed(42)
            cls.model = InningsEncoderDecoder(ModelConfig(
                num_players=len(cls.vocab.player_to_id), num_teams=len(cls.vocab.team_to_id),
                num_venues=len(cls.vocab.venue_to_id), d_model=16, num_heads=2,
                num_encoder_layers=1, num_decoder_layers=1, d_ff=32, dropout=0,
            )).eval()
        cls.device = torch.device("cpu")

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def simulate(self, change, match=None, innings=2, over=0):
        return run_simulation(self.model, self.vocab, None, match or self.match, innings, over, 2, 42, self.device, change=change)

    def test_wicket_rebuilds_tensor_features_and_incoming_query(self):
        change = {"type": "delivery_wicket", "delivery_index": 7, "incoming_batter": "B3"}
        with patch("simulation._rollout_innings_batched", wraps=_rollout_innings_batched) as rollout:
            result = self.simulate(change)
        state = rollout.call_args.args[3]
        self.assertEqual(result["checkpoint"]["wickets"], 1)
        self.assertEqual(result["checkpoint"]["striker"], "B3")
        self.assertEqual(result["checkpoint"]["non_striker"], "B1")
        self.assertEqual(state["prefix_len"], 7)
        self.assertAlmostEqual(state["cur_seq"]["cont_features"][0, -1, 8].item(), 0.1)
        self.assertAlmostEqual(state["cur_seq"]["chase_state"][0, -1, 2].item(), 0.9)
        self.assertNotIn("B3", state["batter_queue"])

    def test_runs_edit_updates_score_and_rotates_strike(self):
        result = self.simulate({"type": "delivery_runs", "delivery_index": 7, "runs": 1})
        self.assertEqual(result["checkpoint"]["score"], 1)
        self.assertEqual(result["checkpoint"]["striker"], "B1")
        self.assertEqual(result["checkpoint"]["non_striker"], "B2")

    def test_over_end_wicket_rotates_new_batter_to_non_striker(self):
        result = self.simulate({"type": "delivery_wicket", "delivery_index": 6, "incoming_batter": "B3"})
        self.assertEqual(result["checkpoint"]["striker"], "B2")
        self.assertEqual(result["checkpoint"]["non_striker"], "B3")

    def test_future_recorded_deliveries_do_not_affect_chase(self):
        change = {"type": "delivery_runs", "delivery_index": 7, "runs": 2}
        poisoned = deepcopy(self.match)
        for d in deliveries(poisoned["innings"][1])[7:]:
            d.update(batter="future batter", bowler="future bowler", runs={"batter": 99, "extras": 0, "total": 99})
        original = self.simulate(change)
        modified = self.simulate(change, poisoned)
        for key in ("checkpoint", "inn1_scores", "inn2_scores", "team2_win_prob"):
            self.assertEqual(original[key], modified[key])

    def test_full_match_branch_discards_both_recorded_futures(self):
        change = {"type": "delivery_wicket", "delivery_index": 7, "incoming_batter": "A3"}
        poisoned = deepcopy(self.match)
        for d in deliveries(poisoned["innings"][0])[7:] + deliveries(poisoned["innings"][1]):
            d.update(batter="future batter", bowler="future bowler", runs={"batter": 99, "extras": 0, "total": 99})
        original = self.simulate(change, innings=1)
        modified = self.simulate(change, poisoned, innings=1)
        for key in ("checkpoint", "inn1_scores", "inn2_scores", "team2_win_prob"):
            self.assertEqual(original[key], modified[key])

    def test_forced_bowler_bowls_entire_next_over_including_wides(self):
        change = {"type": "next_over_bowler", "bowler": "A3"}
        # First generated delivery is wide; the same bowler must still bowl all six legal balls.
        calls = 0
        outputs = []

        def capture(*args, **kwargs):
            result = _rollout_innings_batched(*args, **kwargs)
            outputs.append(result[2])
            return result

        def extras(*args, **kwargs):
            nonlocal calls
            calls += 1
            return torch.zeros(args[0], device=kwargs.get("device")) if calls == 1 else torch.ones(args[0], device=kwargs.get("device"))
        with patch("simulation._rollout_innings_batched", side_effect=capture), \
                patch("simulation.torch.rand", side_effect=extras), \
                patch("simulation.torch.multinomial", return_value=torch.zeros((2, 1), dtype=torch.long)):
            result = self.simulate(change, over=1)
        generated = outputs[0]["bowler_ids"][:, 6:]
        self.assertEqual(result["checkpoint"]["next_bowler"], "A3")
        self.assertEqual(calls, 7)
        self.assertTrue((generated == self.vocab.encode_player("A3")).all())

    def test_previous_over_bowler_rejected_by_real_simulator(self):
        with self.assertRaisesRegex(ValueError, "consecutive"):
            self.simulate({"type": "next_over_bowler", "bowler": "A1"}, over=1)


if __name__ == "__main__":
    unittest.main()
