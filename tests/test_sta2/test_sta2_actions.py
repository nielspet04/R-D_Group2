"""Synthetic CPU coverage of opt-in action retention, selection and export."""

import argparse
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from scripts.evaluate_sta2 import parse_args, _run_prediction_pass, evaluate_checkpoint
from scripts.export_sta2 import export_submission, save_submission_atomic
from scripts.validate_sta_submission import validate_submission, validate_file
from src.sta2.action_scoring import (
    ActionScorer, compare_scorers, meets_action_improvement, prediction_hits, ranked_output_pairs, rank_scores,
)
from src.sta2.artifacts import (
    action_retention_metadata, blend_marginal_records, load_prediction_artifact, verify_fallbacks,
)
from src.sta2.data import load_events, sha256_file
from src.sta2.evaluation import (
    action_vocabulary_sha256, assert_reloaded_predictions_equal,
    collect_local_predictions, frequency_priors, merge_prediction_records, save_predictions_atomic,
)
from src.sta2.model import STA2Model
from tests.test_sta2.test_sta2_evaluation import FixedHead, TinyBackbone, make_batch, make_checkpoint
from src.sta2.head import AnticipationHead


ROOT = Path(__file__).resolve().parents[2]


def fixture():
    # 120 allowed pairs, but only 110 head pairs. Head row IDs deliberately
    # differ from allowed row IDs; (0,150) is absent from the head.
    pairs = np.array([(0, noun) for noun in range(10)] + [(0, 150)] +
                     [(0, noun) for noun in range(10, 119)], dtype=np.int64)
    vocabulary = [(0, noun) for noun in range(110)]
    events = pd.DataFrame([{
        "row_index": i * 3, "narration_id": f"{participant}-event", "participant_id": participant,
        "verb_class": 0, "noun_class": noun,
    } for i, (participant, noun) in enumerate(zip(
        ("P08", "P20", "P21", "P28", "P29", "P37"), (0, 150, 100, 2, 150, 3)))])
    rows = []
    for i, event in enumerate(events.to_dict("records")):
        noun = np.full(300, 1e-4, dtype=np.float32)
        noun[150] = 0.9
        noun /= noun.sum()
        verb = np.zeros(97, dtype=np.float32)
        verb[0] = 1
        logits = np.full(len(vocabulary), -20, dtype=np.float32)
        logits[vocabulary.index((0, event["noun_class"])) if event["noun_class"] != 150 else 0] = 20
        fallback = i == 4
        rows.append({"row_index": event["row_index"], "narration_id": event["narration_id"],
                     "verb_label": event["verb_class"], "noun_label": event["noun_class"],
                     "status": "no_context" if fallback else "full", "used_frequency_prior": fallback,
                     "verb_probabilities": verb, "noun_probabilities": noun,
                     "action_logits": None if fallback else logits})
    return events, rows, pairs, vocabulary


def metadata(events, pairs, vocabulary):
    return {
        "schema_version": 2, "split": "validation", "fresh_reload_verified": True,
        "primary_action_source": "primary_verb_and_noun_heads", "primary_action_score": "P(verb=v) * P(noun=n)",
        "observed_only": False,
        "checkpoint_configuration": {"experiment": {"observed_only": False}, "head": {"num_verbs": 97, "num_nouns": 300}},
        "checkpoint_sha256": "a" * 64, "backbone_sha256": "b" * 64,
        "target_events_sha256": "c" * 64, "split_hashes": {key: "d" * 64 for key in ("annotations", "train_split", "validation_split")},
        "valid_action_classes": len(pairs), "valid_action_vocabulary_sha256": action_vocabulary_sha256(pairs),
        "auxiliary_action_vocabulary_sha256": action_vocabulary_sha256(vocabulary),
        "action_retention": action_retention_metadata(vocabulary, events),
        "inference_inputs": {"backbone_config_sha256": "e" * 64, "timing_manifest_sha256": "f" * 64,
                             "raw_dir": "/raw", "timing_manifest": "/manifest.json"},
    }


class ActionRetentionTests(unittest.TestCase):
    def test_collection_opt_in_fallbacks_and_reload(self):
        model = STA2Model(TinyBackbone(), FixedHead())
        kwargs = dict(device=torch.device("cpu"), bf16=False,
                      verb_prior=torch.full((6,), 1 / 6), noun_prior=torch.full((6,), 1 / 6))
        basic = collect_local_predictions(model, [make_batch()], **kwargs)
        self.assertTrue(all("action_logits" not in row for row in basic))
        rich = collect_local_predictions(model, [make_batch()], retain_action_logits=True, **kwargs)
        for row, original in zip(rich, basic):
            for key, value in original.items():
                np.testing.assert_equal(row[key], value)
            if row["used_frequency_prior"]:
                self.assertIsNone(row["action_logits"])
            else:
                self.assertEqual(row["action_logits"].dtype, np.float32)
                self.assertEqual(row["action_logits"].shape, (5,))
        assert_reloaded_predictions_equal(rich, copy.deepcopy(rich))
        changed = copy.deepcopy(rich)
        changed[0]["action_logits"][0] += 1
        with self.assertRaisesRegex(ValueError, "reload changed"):
            assert_reloaded_predictions_equal(rich, changed)
        with patch.object(model.head, "forward", return_value={
            "verb_logits": torch.zeros(6, 6), "noun_logits": torch.zeros(6, 6), "action_logits": torch.zeros(6, 4),
        }), self.assertRaisesRegex(ValueError, "wrong-shaped"):
            collect_local_predictions(model, [make_batch()], retain_action_logits=True, **kwargs)

    def test_flag_and_prediction_pass_forwarding(self):
        args = ["--checkpoint", "a", "--backbone-checkpoint", "b", "--raw-dir", "c", "--metadata", "d", "--output-dir", "e"]
        self.assertFalse(parse_args(args).retain_action_logits)
        self.assertTrue(parse_args(args + ["--retain-action-logits"]).retain_action_logits)
        events, rows, _, _ = fixture()
        with patch("scripts.evaluate_sta2.collect_local_predictions", return_value=rows) as collect:
            _run_prediction_pass(model=None, loader=[], events=events, device=torch.device("cpu"),
                verb_prior=None, noun_prior=None, bf16=False, world_size=1, retain_action_logits=True)
            self.assertTrue(collect.call_args.kwargs["retain_action_logits"])

    def test_distributed_padding_missing_and_conflicting_logits(self):
        events, rows, _, _ = fixture()
        events, rows = events.iloc[:5], rows[:5]
        padded = rows + [copy.deepcopy(rows[0])]
        merged = merge_prediction_records(padded, events, world_size=2)
        self.assertEqual(len(merged), 5)
        changed = copy.deepcopy(padded)
        changed[-1]["action_logits"][0] += 1
        with self.assertRaisesRegex(ValueError, "conflicting sampler"):
            merge_prediction_records(changed, events, world_size=2)
        for supplied, message in ((rows[:-1], "missing"), (padded, "padding")):
            with self.assertRaisesRegex(ValueError, message):
                merge_prediction_records(supplied, events, world_size=1)

    def test_artifact_vocabulary_order_dimensions_finiteness_and_provenance(self):
        events, rows, pairs, vocabulary = fixture()
        meta = metadata(events, pairs, vocabulary)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.pt"

            def load(changed_meta=meta, changed_rows=rows):
                save_predictions_atomic(path, changed_rows, changed_meta)
                return load_prediction_artifact(path, events, {
                    "checkpoint_sha256": meta["checkpoint_sha256"],
                    "auxiliary_action_vocabulary_sha256": meta["auxiliary_action_vocabulary_sha256"],
                }, require_action_logits=True, action_vocabulary=vocabulary)

            _, reloaded = load()
            self.assertEqual(torch.load(path, weights_only=True)["schema_version"], 2)
            assert_reloaded_predictions_equal(rows, reloaded)
            bad = copy.deepcopy(meta)
            bad["action_retention"] = action_retention_metadata(vocabulary[::-1], events)
            with self.assertRaisesRegex(ValueError, "ordered action vocabulary"):
                load(bad)
            bad = copy.deepcopy(meta)
            bad["action_retention"]["reload_verified"] = False
            with self.assertRaisesRegex(ValueError, "reload metadata"):
                load(bad)
            with self.assertRaisesRegex(ValueError, "event order"):
                load(meta, rows[::-1])
            for vector in (np.zeros(len(vocabulary) - 1, np.float32), np.zeros(len(vocabulary), np.float16),
                           np.full(len(vocabulary), np.nan, np.float32), np.full(len(vocabulary), np.inf, np.float32)):
                changed = copy.deepcopy(rows)
                changed[0]["action_logits"] = vector
                with self.assertRaises(ValueError):
                    load(meta, changed)
            changed = copy.deepcopy(rows)
            changed[4]["action_logits"] = np.zeros(len(vocabulary), np.float32)
            with self.assertRaisesRegex(ValueError, "fallback action_logits"):
                load(meta, changed)
            changed = copy.deepcopy(rows)
            del changed[1]["action_logits"]
            with self.assertRaisesRegex(ValueError, "missing"):
                load(meta, changed)
            for key in ("checkpoint_sha256", "backbone_sha256", "inference_inputs"):
                bad = copy.deepcopy(meta)
                del bad[key]
                with self.assertRaises(ValueError):
                    load(bad)
            basic_meta = {key: value for key, value in meta.items() if key != "action_retention"}
            basic_rows = [{key: value for key, value in row.items() if key != "action_logits"} for row in rows]
            save_predictions_atomic(path, basic_rows, basic_meta)
            self.assertEqual(torch.load(path, weights_only=True)["schema_version"], 1)
            load_prediction_artifact(path, events, {})
            with self.assertRaisesRegex(ValueError, "requires retained"):
                load_prediction_artifact(path, events, {}, require_action_logits=True)
            save_predictions_atomic(path, rows, basic_meta)
            with self.assertRaisesRegex(ValueError, "silently"):
                load_prediction_artifact(path, events, {})


class ActionScoringTests(unittest.TestCase):
    def test_point_two_margin_and_invalid_gains(self):
        for gain in (0.002, 0.102 - 0.1, 0.003449435, 0.005):
            self.assertTrue(meets_action_improvement(gain))
        for gain in (0.001999, 0, -0.003, float('nan'), float('inf'), True, None):
            self.assertFalse(meets_action_improvement(gain))

    def test_fixed_blend_preserves_priors_and_rejects_context_or_coverage_drift(self):
        events, rows, _, _ = fixture()
        compact = copy.deepcopy(rows)
        compact[0]['noun_probabilities'] = np.full(300, 1 / 300, np.float32)
        priors = (rows[4]['verb_probabilities'], rows[4]['noun_probabilities'])
        before = copy.deepcopy(rows)
        blend = blend_marginal_records(rows, compact, events, priors)
        np.testing.assert_array_equal(blend[0]['noun_probabilities'],
            (rows[0]['noun_probabilities'] + compact[0]['noun_probabilities']) * np.float32(0.5))
        np.testing.assert_array_equal(blend[4]['noun_probabilities'], priors[1])
        np.testing.assert_array_equal(rows[0]['noun_probabilities'], before[0]['noun_probabilities'])
        self.assertTrue(all('action_logits' not in row for row in blend))
        with self.assertRaisesRegex(ValueError, 'missing'):
            blend_marginal_records(rows, compact[:-1], events, priors)
        compact[0]['status'] = 'partial'
        with self.assertRaisesRegex(ValueError, 'context mismatch'):
            blend_marginal_records(rows, compact, events, priors)
        compact[0]['status'] = 'full'
        compact[4]['noun_probabilities'] = np.full(300, 1 / 300, np.float32)
        with self.assertRaisesRegex(ValueError, 'verified training prior'):
            blend_marginal_records(rows, compact, events, priors)

    def test_pair_remap_unseen_combination_and_prior_fallback(self):
        events, rows, pairs, vocabulary = fixture()
        scorer = ActionScorer(pairs, vocabulary)
        direct = scorer.scores(rows[2], 1.0)
        self.assertEqual(tuple(pairs[np.argmax(direct)]), (0, 100))
        # A reordered head with its correspondingly reordered logits gives identical scores.
        reversed_scorer = ActionScorer(pairs, vocabulary[::-1])
        changed = {**rows[2], "action_logits": rows[2]["action_logits"][::-1].copy()}
        np.testing.assert_array_equal(direct, reversed_scorer.scores(changed, 1.0))
        unseen_index = np.flatnonzero(pairs[:, 1] == 150)[0]
        self.assertEqual(scorer.scores(rows[1], 1.0)[unseen_index], 0)
        for weight in (0.25, 0.5):
            combined = scorer.scores(rows[1], weight)
            self.assertGreater(combined[unseen_index], 0)
            expected = (1 - weight) * scorer.scores(rows[1], 0) + weight * scorer.scores(rows[1], 1)
            np.testing.assert_allclose(combined, expected)
            self.assertAlmostEqual(combined.sum(), 1)
        fallback = rows[4]
        for weight in (0, 0.25, 0.5, 1):
            np.testing.assert_array_equal(scorer.scores(fallback, 0), scorer.scores(fallback, weight))
        verify_fallbacks(rows, (fallback["verb_probabilities"], fallback["noun_probabilities"]))
        wrong = copy.deepcopy(rows)
        wrong[4]["noun_probabilities"] = np.full(300, 1 / 300, np.float32)
        with self.assertRaisesRegex(ValueError, "verified training prior"):
            verify_fallbacks(wrong, (fallback["verb_probabilities"], fallback["noun_probabilities"]))
        hits = prediction_hits(rows, scorer, 1.0)
        self.assertFalse(hits[1, 2])
        self.assertTrue(hits[4, 2])  # absent head pair remains valid for a prior fallback

    def test_deterministic_numeric_ties_top100_and_serialized_rankings(self):
        _, rows, pairs, vocabulary = fixture()
        scorer = ActionScorer(pairs[::-1], vocabulary)
        row = rows[0]
        row["noun_probabilities"] = np.full(300, 1 / 300, np.float32)
        expected = np.array([(0, noun) for noun in range(100)])
        output = scorer.action_output(row, 0)
        self.assertEqual(len(output), 100)
        np.testing.assert_array_equal(ranked_output_pairs(output), expected)
        self.assertTrue(all(type(value) is float and np.isfinite(value) for value in output.values()))
        payload = [{"narration_id": "event", "verb_output": torch.from_numpy(row["verb_probabilities"]),
                    "noun_output": torch.from_numpy(row["noun_probabilities"]), "action_output": output}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "submission.pt"
            save_submission_atomic(path, payload, ["event"], advanced=True)
            after = torch.load(path, weights_only=True)[0]["action_output"]
            np.testing.assert_array_equal(ranked_output_pairs(after), expected)
            self.assertEqual(output, after)
            with self.assertRaisesRegex(ValueError, "exact keys"):
                validate_file(path, ["event"])
        self.assertEqual(rank_scores([1, 1, 1], [10, 2, 1]).tolist(), [2, 1, 0])

    def test_invalid_vectors_vocabularies_and_advanced_payload(self):
        _, rows, pairs, vocabulary = fixture()
        for bad in (pairs[:99], np.vstack([pairs, pairs[:1]]), np.array([[97, 0]]), np.array([[0, -1]]), pairs.astype(float)):
            with self.assertRaises(ValueError):
                ActionScorer(bad, vocabulary)
        scorer = ActionScorer(pairs, vocabulary)
        for vector in (np.ones(299), np.full(300, np.nan), np.full(300, np.inf), np.full(300, -1)):
            with self.assertRaises(ValueError):
                scorer.scores({**rows[0], "noun_probabilities": vector}, 0.25)
        payload = [{"narration_id": "event", "verb_output": torch.from_numpy(rows[0]["verb_probabilities"]),
                    "noun_output": torch.from_numpy(rows[0]["noun_probabilities"]),
                    "action_output": scorer.action_output(rows[0], 0.25)}]
        invalid_outputs = [dict(list(payload[0]["action_output"].items())[:99])]
        for key, score in (("97,0", 1.0), ("0,300", 1.0), ("00,0", 1.0), ("0,0", float("nan")),
                           ("0,0", float("inf")), ("0,0", 1)):
            value = payload[0]["action_output"].copy()
            value.pop(next(iter(value)))
            value[key] = score
            invalid_outputs.append(value)
        for output in invalid_outputs:
            with self.subTest(output=next(iter(output))), self.assertRaises(ValueError):
                validate_submission([{**payload[0], "action_output": output}], ["event"], advanced=True)

    def test_all_events_unseen_reporting_heldout_and_provisional_promotion_gate(self):
        events, rows, pairs, vocabulary = fixture()
        report = compare_scorers(events, rows, pairs, vocabulary)
        self.assertEqual(report["events"], 6)
        self.assertTrue(report["full_coverage"])
        self.assertEqual(report["selection"]["status"], "provisional")
        direct = report["systems"]["direct_diagnostic"]
        self.assertEqual(direct["unseen_training_pairs"]["events"], 2)
        self.assertEqual(direct["unseen_training_pairs"]["action_mt5r"], 0.5)
        self.assertEqual(report["direct_unsupported_usable_events"], 1)
        self.assertEqual(direct["overall"]["prior_fallback_count"], 1)
        for fold in report["participant_robustness"]["folds"]:
            self.assertEqual(fold["selection_events"], 5)
            self.assertEqual(fold["held_out_events"], 1)
            mask = events.participant_id != fold["held_out_participant"]
            scorer = ActionScorer(pairs, vocabulary)
            labels = events.noun_class.to_numpy()[mask]
            gains = []
            from src.sta2.action_scoring import mean_class_recall
            for weight in (0.25, 0.5):
                gains.append(mean_class_recall(labels, prediction_hits(rows, scorer, weight)[mask, 2]))
            self.assertEqual(fold["selected_weight"], (0.25, 0.5)[int(gains[1] > gains[0])])
        # A strong supplied basic candidate prevents promotion even if original basic is weaker.
        perfect = copy.deepcopy(rows)
        for row in perfect:
            if not row["used_frequency_prior"]:
                row["noun_probabilities"] = np.zeros(300, np.float32)
                row["noun_probabilities"][row["noun_label"]] = 1
        blocked = compare_scorers(events, rows, pairs, vocabulary, basic_candidates={"best_basic": perfect},
                                  basic_comparators_complete=True)
        self.assertEqual(blocked["selection"]["status"], "not_promoted")
        self.assertEqual(blocked["selection"]["best_basic"], "best_basic")

    def test_promotion_requires_gain_and_out_of_participant_improvement(self):
        events, rows, pairs, vocabulary = fixture()

        def hits_for(action_hits):
            hits = np.ones((6, 3), bool)
            hits[:, 2] = action_hits
            return hits

        def reliable(records, scorer, weight):
            return hits_for([weight == 0.25] * 6)

        with patch("src.sta2.action_scoring.prediction_hits", side_effect=reliable):
            report = compare_scorers(events, rows, pairs, vocabulary, basic_comparators_complete=True)
        self.assertEqual(report["selection"]["status"], "promoted")
        self.assertEqual(report["selection"]["selected_weight"], 0.25)

        def overfit(records, scorer, weight):
            action_hits = [False] * 6
            if weight == 0.25:
                action_hits = [True] * 3 + [False] * 3
            elif weight == 0.5:
                action_hits = [False] * 3 + [True] * 3
            return hits_for(action_hits)

        with patch("src.sta2.action_scoring.prediction_hits", side_effect=overfit):
            report = compare_scorers(events, rows, pairs, vocabulary, basic_comparators_complete=True)
        self.assertGreater(report["selection"]["improvement"], 0.005)
        self.assertFalse(report["participant_robustness"]["passes"])
        self.assertEqual(report["selection"]["status"], "not_promoted")


class ActionPipelineTests(unittest.TestCase):
    def setUp(self):
        # Advanced outputs intentionally live under ignored results, also in tests.
        (ROOT / "results/sta2").mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=ROOT / "results/sta2", prefix="action-unit-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.vocabulary = [(0, noun) for noun in range(110)]
        train = [{"narration_id": f"train-{i}", "participant_id": "P01", "video_id": "P01_01",
                  "start_timestamp": "00:00:06.000", "verb_class": 0, "noun_class": noun}
                 for i, (_, noun) in enumerate(self.vocabulary)]
        validation = [{"narration_id": f"val-{i}", "participant_id": participant, "video_id": f"{participant}_01",
                       "start_timestamp": "00:00:06.000", "verb_class": 0, "noun_class": noun}
                      for i, (participant, noun) in enumerate(zip(
                          ("P08", "P20", "P21", "P28", "P29", "P37"), (0, 150, 100, 2, 150, 3)))]
        pd.DataFrame(train + validation).to_csv(self.root / "annotations.csv", index=False)
        pd.DataFrame(train).to_csv(self.root / "train.csv", index=False)
        pd.DataFrame(validation).to_csv(self.root / "validation.csv", index=False)
        self.backbone = self.root / "backbone.pt"
        self.backbone.write_bytes(b"synthetic frozen backbone identity")
        self.backbone_config = self.root / "backbone.yaml"
        self.backbone_config.write_text("schema_version: 1\n")
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text("{}")
        checkpoint = make_checkpoint(embed_dim=8, action_vocabulary=tuple(self.vocabulary))
        checkpoint["configuration"]["head"].update(num_verbs=97, num_nouns=300, depth=4)
        checkpoint["configuration"].update(backbone_config={"schema_version": 1}, metadata_sha256=sha256_file(self.manifest))
        checkpoint["head_state"] = AnticipationHead(embed_dim=8, num_actions=len(self.vocabulary), num_verbs=97,
            num_nouns=300, num_heads=2, mlp_ratio=2, depth=4, use_activation_checkpointing=False).state_dict()
        checkpoint["backbone_provenance"]["checkpoint_sha256"] = sha256_file(self.backbone)
        checkpoint["split_hashes"] = {key: sha256_file(self.root / filename) for key, filename in (
            ("annotations", "annotations.csv"), ("train_split", "train.csv"), ("validation_split", "validation.csv"))}
        self.checkpoint = self.root / "head.pt"
        torch.save(checkpoint, self.checkpoint)
        self.events = load_events(self.root / "annotations.csv", split="validation", train_split=self.root / "train.csv",
                                  validation_split=self.root / "validation.csv")
        self.eval_args = parse_args(["--checkpoint", str(self.checkpoint), "--backbone-checkpoint", str(self.backbone),
            "--backbone-config", str(self.backbone_config), "--annotations", str(self.root / "annotations.csv"),
            "--train-split", str(self.root / "train.csv"), "--validation-split", str(self.root / "validation.csv"),
            "--raw-dir", str(self.root), "--metadata", str(self.manifest), "--output-dir", str(self.root / "evaluated"),
            "--retain-action-logits"])

    def run_evaluation(self):
        batch = {"video": torch.zeros(6, 3, 2, 2, 2), "has_context": torch.tensor([True] * 5 + [False]),
                 "status": ["full"] * 5 + ["no_context"], "row_index": torch.tensor(self.events.row_index.to_list()),
                 "narration_id": self.events.narration_id.to_list(),
                 "verb_label": torch.tensor(self.events.verb_class.to_list()),
                 "noun_label": torch.tensor(self.events.noun_class.to_list())}
        backbone = TinyBackbone()
        backbone.embed_dim = 8
        context = SimpleNamespace(is_main=True, rank=0, world_size=1, device=torch.device("cpu"))
        with patch("scripts.evaluate_sta2.initialize_distributed", return_value=context), \
             patch("scripts.evaluate_sta2.close_distributed"), \
             patch("scripts.evaluate_sta2.STAClipDataset"), \
             patch("scripts.evaluate_sta2._loader", return_value=[batch]), \
             patch("scripts.evaluate_sta2.FrozenAnticipationBackbone.from_checkpoint", return_value=backbone):
            return evaluate_checkpoint(self.eval_args)

    def test_real_two_pass_evaluator_retains_reload_verified_logits_and_basic_default(self):
        digest = sha256_file(self.checkpoint)
        result = self.run_evaluation()
        self.assertEqual(result["schema_version"], 2)
        self.assertTrue(result["action_retention"]["reload_verified"])
        _, rows = load_prediction_artifact(Path(result["predictions_path"]), self.events, {},
                                              require_action_logits=True, action_vocabulary=self.vocabulary)
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[0]["action_logits"].shape, (110,))
        self.assertIsNone(rows[-1]["action_logits"])
        self.assertEqual(digest, sha256_file(self.checkpoint))
        self.eval_args.retain_action_logits = False
        basic = self.run_evaluation()
        self.assertEqual(basic["schema_version"], 1)
        self.assertNotIn("action_retention", basic)
        _, plain = load_prediction_artifact(Path(basic["predictions_path"]), self.events, {})
        self.assertTrue(all("action_logits" not in row for row in plain))
        for rich, old in zip(rows, plain):
            np.testing.assert_array_equal(rich["verb_probabilities"], old["verb_probabilities"])

    def test_cpu_comparison_script_serializes_provisional_report_and_discovers_reuse(self):
        from scripts.compare_sta2_actions import compare, discover
        result = self.run_evaluation()
        meta, rows = load_prediction_artifact(Path(result["predictions_path"]), self.events, {})
        pairs = np.array([(0, noun) for noun in range(110)] + [(0, 150)])
        priors = frequency_priors(pd.read_csv(self.root / "train.csv"), num_verbs=97, num_nouns=300)
        identity = {key: meta[key] for key in ("split", "checkpoint_sha256", "backbone_sha256", "split_hashes")}
        context = (self.events, pairs, self.vocabulary, priors, identity)
        args = argparse.Namespace(**vars(self.eval_args), predictions=Path(result["predictions_path"]),
                                  output=self.root / "comparison.json", basic_candidate=[], basic_comparators_complete=False)
        report = compare(args, context)
        self.assertEqual(json.loads(args.output.read_text()), report)
        self.assertEqual(report["selection"]["status"], "provisional")
        for system in report["systems"].values():
            self.assertEqual(system["overall"]["events"], 6)
        args.basic_candidate = [f"compact={args.predictions}"]
        args.blend_basic_candidate = 'compact'
        args.basic_comparators_complete = True
        report = compare(args, context)
        self.assertIn('basic_blend', report['systems'])
        self.assertEqual(report['basic_metadata']['basic_blend']['weights'], [0.5, 0.5])
        self.assertEqual(report['selection']['required_improvement'], 0.002)
        self.assertEqual(report['systems']['factored']['overall'], report['systems']['basic_blend']['overall'])
        args.blend_basic_candidate = 'missing'
        with self.assertRaisesRegex(ValueError, 'named candidate'):
            compare(args, context)
        # A stale sibling metrics file must not hide a matching rich artifact.
        Path(result["metrics_path"]).write_text('{"schema_version":1}')
        with patch("scripts.compare_sta2_actions.ROOT", self.root), \
             patch("scripts.compare_sta2_actions.EXPERIMENT", self.root / "results/sta2/preparation"), \
             patch("scripts.compare_sta2_actions.STAClipDataset") as dataset:
            dataset.return_value.metadata = {vid: {"status": "video_error"} for vid in self.events.video_id.unique()}
            reused = discover(args, context)
        self.assertEqual(reused["reusable_predictions"], [str(args.predictions.resolve())])

    def test_evaluator_rejects_configuration_and_manifest_identity_drift(self):
        self.backbone_config.write_text("schema_version: 2\n")
        with self.assertRaisesRegex(ValueError, "backbone YAML"):
            self.run_evaluation()
        self.backbone_config.write_text("schema_version: 1\n")
        self.manifest.write_text('{"changed":true}')
        with self.assertRaisesRegex(ValueError, "timing manifest"):
            self.run_evaluation()

    def test_independent_reloaded_action_head_disagreement_blocks_artifact(self):
        from src.sta2.evaluation import build_head_from_checkpoint
        calls = []

        def changed_reload(*args, **kwargs):
            head = build_head_from_checkpoint(*args, **kwargs)
            if calls:
                with torch.no_grad():
                    head.action_classifier.bias.add_(1)
            calls.append(True)
            return head

        with patch("scripts.evaluate_sta2.build_head_from_checkpoint", side_effect=changed_reload), \
             self.assertRaisesRegex(ValueError, "reload changed"):
            self.run_evaluation()
        self.assertEqual(len(calls), 2)
        self.assertFalse((self.root / "evaluated/predictions.pt").exists())

    def test_advanced_export_requires_real_selection_evidence_and_preserves_every_row(self):
        result = self.run_evaluation()
        artifact = torch.load(result["predictions_path"], weights_only=True)
        pd.DataFrame({"narration_id": ["z", "a", "m"], "video_id": ["P99_01"] * 3,
                      "sta_observation_end_seconds": [5, -0.5, 5]}).to_csv(self.root / "test.csv", index=False)
        events = load_events(self.root / "test.csv", split="test")
        train = pd.read_csv(self.root / "train.csv")
        priors = frequency_priors(train, num_verbs=97, num_nouns=300)
        rows = []
        for i, event in enumerate(events.to_dict("records")):
            source = artifact["predictions"][i]
            rows.append({**{key: source[key] for key in ("verb_probabilities", "noun_probabilities", "action_logits")},
                "row_index": event["row_index"], "narration_id": event["narration_id"],
                "status": "no_context" if i == 1 else "full", "used_frequency_prior": i == 1})
            if i == 1:
                rows[-1].update(action_logits=None, verb_probabilities=torch.from_numpy(priors[0]),
                                noun_probabilities=torch.from_numpy(priors[1]))
        test_meta = {**artifact["metadata"], "split": "test", "target_events_sha256": sha256_file(self.root / "test.csv"),
                     "action_retention": action_retention_metadata(self.vocabulary, events)}
        path = self.root / "test-predictions.pt"
        save_predictions_atomic(path, rows, test_meta)
        evidence = self.root / "comparison.json"
        # Synthetic selection gate fixture: no claimed real validation measurement.
        evidence.write_text(json.dumps({"schema_version": 1, "events": 7450, "full_coverage": True,
            "participants": ["P08", "P20", "P21", "P28", "P29", "P37"], "metric_scale": "[0,1]",
            "selection": {"status": "provisional", "selected_weight": 0.25, "improvement": 0.003,
                          "basic_comparators_complete": False},
            "participant_robustness": {"improvement": 0.003, "passes": True},
            "systems": {"combined_0.25": {"overall": {"action_mt5r": 0.103}},
                        "factored": {"overall": {"action_mt5r": 0.1}}},
            "evaluation_metadata": artifact["metadata"],
            "source_sha256": {str(self.checkpoint): sha256_file(self.checkpoint)}}))
        args = argparse.Namespace(checkpoint=self.checkpoint, backbone_checkpoint=self.backbone,
            annotations=self.root / "annotations.csv", train_split=self.root / "train.csv",
            validation_split=self.root / "validation.csv", events=self.root / "test.csv", predictions=path,
            output=self.root / "advanced.pt", action_weight=0.25, validation_evidence=evidence)
        with self.assertRaisesRegex(ValueError, "promoted validation evidence"):
            export_submission(args)
        synthetic = json.loads(evidence.read_text())
        synthetic["selection"].update(status="promoted", basic_comparators_complete=True, best_basic="factored")
        synthetic["participant_robustness"].update(pooled_action_mt5r=0.103, pooled_basic_action_mt5r=0.1,
            folds=[{"held_out_participant": participant, "held_out_events": 1245 if i == 5 else 1241,
                    "selection_events": 6205 if i == 5 else 6209, "selected_weight": 0.25}
                   for i, participant in enumerate(("P08", "P20", "P21", "P28", "P29", "P37"))])
        evidence.write_text(json.dumps(synthetic))
        before = sha256_file(path)
        provenance = export_submission(args)
        self.assertEqual(provenance["action_weight"], 0.25)
        self.assertEqual(before, sha256_file(path))
        validate_file(args.output, ["z", "a", "m"], advanced=True)
        output = torch.load(args.output, weights_only=True)
        self.assertEqual([row["narration_id"] for row in output], ["z", "a", "m"])
        self.assertTrue(all(len(row["action_output"]) == 100 for row in output))
        np.testing.assert_array_equal(output[1]["noun_output"].numpy(), priors[1])
        with self.assertRaisesRegex(FileExistsError, "already exists"):
            export_submission(args)
        args.output = self.root / "basic.pt"
        args.action_weight = None
        args.validation_evidence = None
        export_submission(args)
        validate_file(args.output, ["z", "a", "m"])


if __name__ == "__main__":
    unittest.main()
