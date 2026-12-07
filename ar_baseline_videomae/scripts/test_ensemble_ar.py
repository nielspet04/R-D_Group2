import csv
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ensemble_ar import (N_ACTION, N_NOUN, N_VERB, build_records, compare, export,
                         load_predictions, ranked_actions, top_indices)


IDS = ["P08_01_0", "P20_01_0"]
LABELS = np.array([[1, 1], [1, 1]])


def write_predictions(path, ids, verbs, nouns, labels=LABELS):
    np.savez(path, narration_id=ids, verb=verbs, noun=nouns,
             verb_true=labels[:, 0], noun_true=labels[:, 1])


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


if __name__ == "__main__":
    unittest.main()
