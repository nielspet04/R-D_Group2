import csv
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ensemble_ar import (N_ACTION, N_NOUN, N_VERB, build_records, compare, compare_crops,
                         compare_weights, export, load_predictions, ranked_actions, top_indices)


IDS = ["P08_01_0", "P20_01_0"]
LABELS = np.array([[1, 1], [1, 1]])


def write_predictions(path, ids, verbs, nouns, labels=LABELS, **metadata):
    np.savez(path, narration_id=ids, verb=verbs, noun=nouns,
             verb_true=labels[:, 0], noun_true=labels[:, 1], **metadata)


def example_logits():
    verbs = np.zeros((2, N_VERB))
    nouns = np.zeros((2, N_NOUN))
    verbs[:, 1] = 4
    nouns[:, 1] = 4
    return verbs, nouns


class EnsembleTests(unittest.TestCase):
    def test_alignment_and_invalid_predictions(self):
        verbs, nouns = example_logits()
        verbs[1, 2] = 3
        with TemporaryDirectory() as temp:
            path = Path(temp) / "scores.npz"
            write_predictions(path, IDS, verbs, nouns)
            aligned = load_predictions(path, IDS, LABELS)
            write_predictions(path, IDS[::-1], verbs[::-1], nouns[::-1], LABELS[::-1])
            for expected, actual in zip(aligned, load_predictions(path, IDS, LABELS)):
                np.testing.assert_array_equal(expected, actual)
            for ids, labels, invalid_verbs, error in (
                ([IDS[0]] * 2, LABELS, verbs, "duplicate"),
                ([IDS[0], "extra"], LABELS, verbs, "missing 1 IDs"),
                (IDS, np.zeros_like(LABELS), verbs, "labels disagree"),
                (IDS, LABELS, np.full_like(verbs, np.nan), "finite verb logits"),
            ):
                with self.subTest(error=error):
                    write_predictions(path, ids, invalid_verbs, nouns, labels)
                    with self.assertRaisesRegex(ValueError, error):
                        load_predictions(path, IDS, LABELS)

    def test_exact_ties_and_rank_padding(self):
        np.testing.assert_array_equal(top_indices(np.ones(6), 3), [0, 1, 2])
        left = np.zeros(105)
        right = left.copy()
        left[:5] = [5, 4, 3, 2, 1]
        right[5:10] = [5, 4, 3, 2, 1]
        order, scores = ranked_actions([left, right], (left + right) / 2, "reciprocal_rank")
        np.testing.assert_array_equal(order[:10], [0, 5, 1, 6, 2, 7, 3, 8, 4, 9])
        self.assertEqual(len(set(order)), N_ACTION)
        self.assertTrue(np.all(np.diff(scores) < 0))

    def test_joint_average_keeps_model_pairings(self):
        models = []
        for verb, noun in ((0, 1), (1, 0)):
            pv, pn = np.zeros((1, N_VERB)), np.zeros((1, N_NOUN))
            pv[0, verb] = pn[0, noun] = 1.0
            models.append((pv, pn))
        actions = build_records(["clip"], models, "mean_joint")[0]["action_output"]
        self.assertEqual(list(actions)[:2], ["0,1", "1,0"])
        self.assertEqual(list(actions.values())[:2], [0.5, 0.5])
        weighted = build_records(["clip"], models, "mean_joint", (0.4, 0.6))[0]
        self.assertEqual(list(weighted["action_output"].items())[:2], [("1,0", 0.6), ("0,1", 0.4)])
        self.assertEqual(weighted["verb_output"][:2], [0.4, 0.6])
        self.assertEqual(weighted["noun_output"][:2], [0.6, 0.4])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required for round-trip export")
    def test_compare_and_replay(self):
        import torch

        with TemporaryDirectory() as temp:
            root = Path(temp)
            events = root / "events.csv"
            test_events = root / "test.csv"
            with events.open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["narration_id", "participant_id", "verb_class", "noun_class"])
                writer.writerows([[nid, nid[:3], 1, 1] for nid in IDS])
            test_events.write_text("narration_id\n" + "\n".join(IDS) + "\n", encoding="utf-8")
            val_paths, test_paths = {}, {}
            for index, name in enumerate(("exp_aug_strong", "exp_attn")):
                verbs, nouns = example_logits()
                verbs[index, 1] = 0.5
                verbs[index, 0] = 0.6
                val_paths[name] = root / f"{name}_val.npz"
                test_paths[name] = root / f"{name}_test.npz"
                write_predictions(val_paths[name], IDS, verbs, nouns)
                write_predictions(test_paths[name], IDS, verbs, nouns, np.full_like(LABELS, -1))
            out = root / "compared"
            compare(val_paths, events, out)
            recipe = out / "recipe.json"
            self.assertEqual(json.loads(recipe.read_text())["method"], "mean_joint")
            submission = root / "submission.pt"
            export(test_paths, test_events, recipe, submission)
            self.assertEqual(torch.load(out / "validation.pt", weights_only=True),
                             torch.load(submission, weights_only=True))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required for round-trip export")
    def test_crop_selection_and_replay(self):
        import torch

        with TemporaryDirectory() as temp:
            root = Path(temp)
            events = root / "events.csv"
            events.write_text("narration_id,participant_id,verb_class,noun_class\n"
                              + "".join(f"{nid},{nid[:3]},1,1\n" for nid in IDS), encoding="utf-8")
            test_events = root / "test.csv"
            test_events.write_text("narration_id\n" + "\n".join(IDS) + "\n", encoding="utf-8")
            center, three, attention = (root / f"{name}.npz" for name in ("center", "three", "attention"))
            good_verbs, nouns = example_logits()
            bad_verbs = np.roll(good_verbs, -1, axis=1)
            attention_verbs = np.zeros_like(good_verbs)
            write_predictions(center, IDS, bad_verbs, nouns)
            write_predictions(attention, IDS, attention_verbs, nouns)
            out = root / "review"
            # A gain confined to the largest group keeps the center recipe.
            write_predictions(three, IDS, np.stack((good_verbs[0], bad_verbs[1])), nouns, eval_crops=3)
            compare_crops(center, three, attention, events, out)
            recipe = out / "recipe.json"
            self.assertEqual(json.loads(recipe.read_text())["eval_crops"]["exp_aug_strong"], 1)

            write_predictions(three, IDS, good_verbs, nouns, eval_crops=3)
            compare_crops(center, three, attention, events, out)
            self.assertEqual(json.loads(recipe.read_text())["eval_crops"]["exp_aug_strong"], 3)
            test_labels = np.full_like(LABELS, -1)
            write_predictions(center, IDS, bad_verbs, nouns, test_labels)
            write_predictions(three, IDS, good_verbs, nouns, test_labels, eval_crops=3)
            write_predictions(attention, IDS, attention_verbs, nouns, test_labels)
            submission = root / "submission.pt"
            paths = {"exp_aug_strong": center, "exp_attn": attention}
            with self.assertRaisesRegex(ValueError, "from 3 crop"):
                export(paths, test_events, recipe, submission)
            paths["exp_aug_strong"] = three
            export(paths, test_events, recipe, submission)
            self.assertEqual(torch.load(out / "validation.pt", weights_only=True),
                             torch.load(submission, weights_only=True))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required for round-trip export")
    def test_weight_selection_and_replay(self):
        import torch

        with TemporaryDirectory() as temp:
            root = Path(temp)
            events = root / "events.csv"
            events.write_text("narration_id,participant_id,verb_class,noun_class\n"
                              + "".join(f"{nid},{nid[:3]},1,1\n" for nid in IDS), encoding="utf-8")
            test_events = root / "test.csv"
            test_events.write_text("narration_id\n" + "\n".join(IDS) + "\n", encoding="utf-8")
            strong, attention = ("exp_aug_strong", "exp_attn")
            paths = {name: root / f"{name}.npz" for name in (strong, attention)}
            correct, nouns = example_logits()
            wrong = np.roll(correct, -1, axis=1)
            write_predictions(paths[attention], IDS, wrong, nouns)
            write_predictions(paths[strong], IDS, np.stack((correct[0], wrong[1])), nouns)
            out = root / "comparison"
            compare_weights(paths, events, out)
            recipe = out / "recipe.json"
            self.assertEqual(json.loads(recipe.read_text())["weights"], {strong: 0.5, attention: 0.5})

            write_predictions(paths[strong], IDS, correct, nouns)
            compare_weights(paths, events, out)
            selected = json.loads(recipe.read_text())
            self.assertEqual(selected["weights"], {strong: 0.6, attention: 0.4})
            hidden = np.full_like(LABELS, -1)
            write_predictions(paths[strong], IDS, correct, nouns, hidden)
            write_predictions(paths[attention], IDS, wrong, nouns, hidden)
            submission = root / "submission.pt"
            export(paths, test_events, recipe, submission)
            self.assertEqual(torch.load(out / "validation.pt", weights_only=True),
                             torch.load(submission, weights_only=True))
            selected["weights"][attention] = 0.5
            recipe.write_text(json.dumps(selected), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "sum to 1"):
                export(paths, test_events, recipe, submission)


if __name__ == "__main__":
    unittest.main()
