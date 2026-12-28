"""Unit tests for the ATELIER prototype (fast, CPU-only)."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from atelier.archive import GENESIS, PLATE_BYTES, Archive
from atelier.config import STREAM_PERIODS
from atelier.data import apply_period
from atelier.engine import (
    clone_hand,
    evaluate_periods,
    per_plate_errors,
    train_schema,
)
from atelier.models import Academy, Eye, Renderer, count_parameters
from atelier.salon import plates_to_tensor, select_period_eye, select_random


def _plates(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(n, PLATE_BYTES), dtype=np.uint8)


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="atelier-test-"))
        self.arch = Archive(self.tmp / "archive", reset=True)

    def test_custom_plate_bytes(self):
        arch = Archive(self.tmp / "big-plates", reset=True, plate_bytes=12)
        plates = np.arange(36, dtype=np.uint8).reshape(3, 12)
        arch.append_batch(plates, [{"period": i} for i in range(3)])
        v = arch.verify()
        self.assertTrue(v["ok"])
        self.assertEqual(v["plates"], 3)
        np.testing.assert_array_equal(arch.plates(), plates)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_empty_archive_verifies(self):
        v = self.arch.verify()
        self.assertTrue(v["ok"])
        self.assertEqual(v["plates"], 0)
        self.assertEqual(v["head"], GENESIS)

    def test_append_and_verify(self):
        p1, p2 = _plates(5, 1), _plates(4, 2)
        self.arch.append_batch(p1, [{"period": 0, "label": i, "source": "test"} for i in range(5)])
        self.arch.append_batch(p2, [{"period": 1, "label": i, "source": "test"} for i in range(4)])
        v = self.arch.verify()
        self.assertTrue(v["ok"], v)
        self.assertEqual(v["plates"], 9)
        self.assertEqual(v["head"], self.arch.head)
        self.assertEqual(len(self.arch), 9)
        np.testing.assert_array_equal(self.arch.plates(), np.concatenate([p1, p2]))
        np.testing.assert_array_equal(self.arch.periods(), np.array([0] * 5 + [1] * 4))

    def test_chain_links_previous_hash(self):
        self.arch.append_batch(_plates(2), [{"period": 0}] * 2)
        entries = self.arch.entries
        self.assertEqual(entries[0]["prev"], GENESIS)
        self.assertEqual(entries[1]["prev"], entries[0]["hash"])
        self.assertNotEqual(entries[0]["hash"], entries[1]["hash"])

    def test_tampered_plate_is_detected(self):
        self.arch.append_batch(_plates(6), [{"period": 0}] * 6)
        raw = bytearray((self.arch.root / "plates.bin").read_bytes())
        raw[3 * PLATE_BYTES + 100] ^= 0xFF  # flip one byte of plate 3
        (self.arch.root / "plates.bin").write_bytes(bytes(raw))
        v = self.arch.verify()
        self.assertFalse(v["ok"])
        self.assertIn("hash mismatch", v["error"])
        self.assertEqual(v["plates"], 3)  # caught at the first altered record

    def test_tampered_ledger_is_detected(self):
        self.arch.append_batch(_plates(3), [{"period": 0, "label": 0}] * 3)
        ledger = self.arch.root / "ledger.jsonl"
        text = ledger.read_text().replace('"label":0', '"label":9', 1)
        ledger.write_text(text)
        v = self.arch.verify()
        self.assertFalse(v["ok"])
        self.assertIn("hash mismatch", v["error"])

    def test_trailing_bytes_are_detected(self):
        self.arch.append_batch(_plates(2), [{"period": 0}] * 2)
        with open(self.arch.root / "plates.bin", "ab") as f:
            f.write(b"\x00" * 10)
        v = self.arch.verify()
        self.assertFalse(v["ok"])
        self.assertIn("trailing bytes", v["error"])

    def test_archive_reopens_and_continues_chain(self):
        self.arch.append_batch(_plates(2), [{"period": 0}] * 2)
        head = self.arch.head
        reopened = Archive(self.arch.root)
        self.assertEqual(reopened.head, head)
        self.assertEqual(len(reopened), 2)
        reopened.append_batch(_plates(2, 9), [{"period": 1}] * 2)
        opened_again = Archive(self.arch.root)
        self.assertEqual(opened_again.entries[2]["prev"], head)
        self.assertTrue(opened_again.verify()["ok"])

    def test_append_validation(self):
        with self.assertRaises(AssertionError):
            self.arch.append_batch(_plates(2), [{"period": 0}])  # metas mismatch


class DataTests(unittest.TestCase):
    def test_period_shapes_and_range(self):
        x = torch.rand(3, 1, 28, 28)
        for p in range(6):
            y = apply_period(x, p)
            self.assertEqual(tuple(y.shape), (3, 1, 28, 28))
            self.assertGreaterEqual(float(y.min()), 0.0)
            self.assertLessEqual(float(y.max()), 1.0)

    def test_periods_are_distinct_and_deterministic(self):
        torch.manual_seed(0)
        x = torch.rand(4, 1, 28, 28)
        y0 = apply_period(x, 0)
        for p in STREAM_PERIODS:
            yp = apply_period(x, p)
            self.assertGreater(float((yp - y0).abs().mean()), 0.01, f"period {p} too close to 0")
        self.assertTrue(torch.equal(apply_period(x, 1), apply_period(x, 1)))


class ModelEngineTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.eye = Eye()
        self.hand = Renderer()
        for p in self.eye.parameters():
            p.requires_grad_(False)
        self.device = torch.device("cpu")

    def test_shapes_and_param_counts(self):
        x = torch.rand(2, 1, 28, 28)
        z = self.eye(x)
        self.assertEqual(tuple(z.shape), (2, 96))
        self.assertEqual(tuple(self.hand(z).shape), (2, 1, 28, 28))
        self.assertEqual(count_parameters(self.eye), 371456)
        self.assertEqual(count_parameters(self.hand), 345345)

    def test_training_updates_hand_only(self):
        eye_before = [p.detach().clone() for p in self.eye.parameters()]
        hand_before = [p.detach().clone() for p in self.hand.parameters()]
        images = torch.rand(16, 1, 28, 28)
        train_schema(self.eye, self.hand, images, epochs=2, batch_size=8, lr=1e-3, seed=1, device=self.device)
        for b, a in zip(eye_before, self.eye.parameters()):
            self.assertTrue(torch.equal(b, a.detach()), "Eye must stay frozen")
        changed = any(not torch.equal(b, a.detach()) for b, a in zip(hand_before, self.hand.parameters()))
        self.assertTrue(changed, "Hand must be updated")

    def test_evaluation_and_error_shapes(self):
        images = torch.rand(8, 1, 28, 28)
        errs = per_plate_errors(self.eye, self.hand, images, batch_size=4)
        self.assertEqual(tuple(errs.shape), (8,))
        self.assertTrue(bool((errs >= 0).all()))
        ev = evaluate_periods(self.eye, self.hand, {0: images, 1: 1.0 - images})
        self.assertEqual(set(ev.keys()), {0, 1})

    def test_clone_hand_is_independent(self):
        clone = clone_hand(self.hand)
        clone_hand_state = clone.state_dict()
        self.hand(torch.zeros(1, 96))
        a = clone.state_dict()
        self.assertTrue(all(torch.equal(a[k], v) for k, v in clone_hand_state.items()))

    def test_period_eye_selects_balanced_per_period(self):
        tmp = Path(tempfile.mkdtemp(prefix="atelier-sel-"))
        try:
            arch = Archive(tmp / "arch", reset=True)
            arch.append_batch(_plates(6, 1), [{"period": 0}] * 6)
            arch.append_batch(_plates(6, 2), [{"period": 1}] * 6)
            idx, errs = select_period_eye(
                self.eye, self.hand, arch, per_period=2, device=self.device,
            )
            self.assertEqual(len(idx), 4)
            self.assertEqual(len(errs), 12)
            periods = arch.periods()
            self.assertEqual(int((periods[idx] == 0).sum()), 2)
            self.assertEqual(int((periods[idx] == 1).sum()), 2)
            # with no baselines, surprise = raw error, so the worst-drawn win
            worst_p0 = np.argsort(-errs[:6])[:2]
            np.testing.assert_array_equal(np.sort(idx[periods[idx] == 0]), np.sort(worst_p0))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_period_eye_uses_baseline_fall(self):
        tmp = Path(tempfile.mkdtemp(prefix="atelier-sel-"))
        try:
            arch = Archive(tmp / "arch", reset=True)
            arch.append_batch(_plates(4, 3), [{"period": 0}] * 4)
            errs = np.array([0.01, 0.5, 0.3, 0.2], dtype=np.float32)
            # errors on the day each plate was learned (baselines)
            baseline = np.array([0.01, 0.01, 0.29, 0.19], dtype=np.float32)
            # falls = now - baseline = [0.0, 0.49, 0.01, 0.01] -> plate 1 fell furthest
            with mock.patch("atelier.salon.archive_errors", return_value=errs):
                idx, returned = select_period_eye(
                    self.eye, self.hand, arch, per_period=1, device=self.device,
                    baseline_errors=baseline,
                )
            self.assertEqual(idx.tolist(), [1])
            np.testing.assert_allclose(returned, errs)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_compute_fisher_and_reservoir_update(self):
        from atelier.validate import _train_reservoir_mixed, compute_fisher
        images = torch.rand(16, 1, 28, 28)
        fisher = compute_fisher(self.eye, self.hand, images, self.device, batch_size=8, seed=0)
        self.assertEqual(set(fisher.keys()), {n for n, _ in self.hand.named_parameters()})
        for v in fisher.values():
            self.assertTrue(bool((v >= 0).all()))
        buf = torch.rand(8, 1, 28, 28)
        before = [p.detach().clone() for p in self.hand.parameters()]
        _train_reservoir_mixed(self.eye, self.hand, images, buf, epochs=1, batch_size=8,
                               lr=1e-3, seed=0, device=self.device)
        changed = any(not torch.equal(b, p.detach()) for b, p in zip(before, self.hand.parameters()))
        self.assertTrue(changed)

    def test_random_selector_is_within_bounds_and_unique(self):
        tmp = Path(tempfile.mkdtemp(prefix="atelier-sel-"))
        try:
            arch = Archive(tmp / "arch", reset=True)
            arch.append_batch(_plates(10), [{"period": 0}] * 10)
            idx = select_random(arch, 4, seed=5)
            self.assertEqual(len(idx), 4)
            self.assertEqual(len(set(idx.tolist())), 4)
            self.assertTrue(((idx >= 0) & (idx < 10)).all())
            tensor = plates_to_tensor(arch.plates(), idx, self.device)
            self.assertEqual(tuple(tensor.shape), (4, 1, 28, 28))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class Stage2Tests(unittest.TestCase):
    def test_long_exhibition_periods_are_distinct(self):
        from atelier.horizon import N_LONG, apply_long_period
        x = torch.rand(4, 1, 28, 28)
        y0 = apply_long_period(x, 0)
        for p in range(N_LONG):
            yp = apply_long_period(x, p)
            self.assertEqual(tuple(yp.shape), (4, 1, 28, 28))
            self.assertGreaterEqual(float(yp.min()), 0.0)
            self.assertLessEqual(float(yp.max()), 1.0)
            if p > 0:
                self.assertGreater(float((yp - y0).abs().mean()), 0.01, f"long period {p}")

    def test_protocol_nearest_returns_closest(self):
        from atelier.protocol import make_cue, nearest_idx
        torch.manual_seed(0)
        z_arch = torch.randn(20, 8)
        z_query = z_arch[[3, 17, 8]] + 0.01 * torch.randn(3, 8)
        idx = nearest_idx(z_query, z_arch)
        self.assertEqual(idx.tolist(), [3, 17, 8])
        ones = torch.ones(2, 1, 28, 28)
        half = make_cue(ones, "half")
        self.assertEqual(float(half[:, :, :14].sum()), float(14 * 28 * 2))
        self.assertEqual(float(half[:, :, 14:].sum()), 0.0)
        hole = make_cue(ones, "hole8")
        self.assertEqual(float(hole[:, :, 10:18, 10:18].sum()), 0.0)

    def test_curator_selection_helpers(self):
        from atelier.curator import select_kcenter, select_kmeans, select_reservoir
        rng = np.random.default_rng(0)
        lat = rng.normal(size=(200, 16)).astype(np.float32)
        per = np.repeat([0, 1], 100)
        idx = select_kcenter(lat, per, 10)
        self.assertEqual(len(idx), 10)
        self.assertEqual(int((per[idx] == 0).sum()), 5)
        self.assertEqual(len(set(idx.tolist())), 10)
        idxm = select_kmeans(lat, per, 10, seed=1)
        self.assertGreater(len(idxm), 0)
        self.assertLessEqual(len(idxm), 10)
        self.assertEqual(len(select_reservoir(200, 10, np.random.default_rng(2))), 10)


class AssocTests(unittest.TestCase):
    def test_corrupt_batch_zeroes_some_pixels(self):
        from atelier.assoc import corrupt_batch
        x = torch.ones(30, 1, 28, 28)
        y = corrupt_batch(x, torch.Generator().manual_seed(1))
        self.assertEqual(tuple(y.shape), (30, 1, 28, 28))
        for i in range(30):
            self.assertLess(float(y[i].sum()), float(x[i].sum()))
            self.assertGreaterEqual(float(y[i].min()), 0.0)

    def test_kernel_features_and_completion_hand(self):
        from atelier.assoc import CompletionHand, kernel_features, linear_features
        z = np.random.default_rng(0).normal(size=(5, 96)).astype(np.float32)
        self.assertEqual(linear_features(z).shape, (5, 97))
        R = np.random.default_rng(1).normal(size=(96, 64)).astype(np.float32)
        b = np.zeros(64, dtype=np.float32)
        self.assertEqual(kernel_features(z, R, b).shape, (5, 96 + 64 + 1))
        m = CompletionHand(hidden=32)
        out = m(torch.zeros(4, 96))
        self.assertEqual(tuple(out.shape), (4, 96))
        self.assertTrue(bool(torch.isfinite(out).all()))

    def test_fit_ridge_recovers_linear_map(self):
        from atelier.assoc import fit_ridge
        rng = np.random.default_rng(0)
        X = rng.normal(size=(500, 8)).astype(np.float32)
        W_true = rng.normal(size=(8, 4)).astype(np.float32)
        W = fit_ridge(X, X @ W_true, lam=1e-3)
        self.assertLess(float(np.abs(W - W_true).max()), 0.05)


class ReadoutTests(unittest.TestCase):
    def test_occlusion_masks(self):
        from atelier.readout import occlusion_mask
        x = torch.ones(2, 1, 28, 28)
        m = occlusion_mask(x, "hole8")
        self.assertEqual(float(m[:, :, 10:18, 10:18].sum()), 0.0)
        self.assertEqual(float(m[0, 0].sum()), 28 * 28 - 64)
        h = occlusion_mask(x, "half")
        self.assertEqual(float(h[:, :, 14:].sum()), 0.0)
        self.assertEqual(float(h[:, :, :14].sum()), 2 * 14 * 28)

    def test_masked_pixel_nn_finds_exact_plate(self):
        from atelier.readout import masked_pixel_nn, occlusion_mask
        torch.manual_seed(0)
        arch = torch.rand(40, 1, 28, 28)
        mask = occlusion_mask(arch[:1], "half")
        pidx = np.array([3, 17, 29])
        cues = arch[pidx] * mask
        got = masked_pixel_nn(cues, arch, mask, torch.device("cpu"))
        np.testing.assert_array_equal(got, pidx)

    def test_topk_latent_and_hopfield(self):
        from atelier.readout import hopfield_cleanup, topk_latent
        torch.manual_seed(0)
        Z = torch.randn(50, 12).numpy().astype(np.float32)
        zq = Z[[4, 11]] + 0.01 * torch.randn(2, 12).numpy().astype(np.float32)
        cands = topk_latent(zq, Z, k=5)
        self.assertEqual(cands[:, 0].tolist(), [4, 11])
        self.assertEqual(cands.shape, (2, 5))
        with mock.patch("atelier.readout.HOPFIELD_STEPS", 3):
            idx = hopfield_cleanup(Z[[4, 11]], Z, steps=3)
        self.assertEqual(idx.shape, (2,))
        self.assertTrue(((idx >= 0) & (idx < 50)).all())


class PacsTests(unittest.TestCase):
    def test_cue_masks_at_64(self):
        from atelier.pacs import CUE_NAMES, cue_mask
        x = torch.ones(2, 3, 64, 64)
        for cue in CUE_NAMES:
            m = cue_mask(x, cue)
            self.assertEqual(tuple(m.shape), (2, 3, 64, 64))
            self.assertLess(float(m.sum()), float(x.sum()))
        half = cue_mask(x, "half")
        self.assertEqual(float(half[:, :, 32:].sum()), 0.0)
        hole = cue_mask(x, "hole16")
        self.assertEqual(float(hole[0, 0].sum()), 64 * 64 - 16 * 16)

    def test_corrupt_plates_64(self):
        from atelier.pacs import corrupt_plates_64
        x = torch.ones(24, 3, 64, 64)
        y = corrupt_plates_64(x, torch.Generator().manual_seed(0))
        self.assertEqual(tuple(y.shape), (24, 3, 64, 64))
        for i in range(24):
            self.assertLess(float(y[i].sum()), float(x[i].sum()))
            self.assertGreaterEqual(float(y[i].min()), 0.0)

    def test_studio64_shapes_and_param_counts(self):
        from atelier.models import count_parameters
        from atelier.pacs import CompletionHand64, Studio64
        m = Studio64()
        x = torch.rand(2, 3, 64, 64)
        self.assertEqual(tuple(m(x).shape), (2, 3, 64, 64))
        self.assertEqual(count_parameters(m.eye), 1886240)
        self.assertEqual(count_parameters(m.hand), 1753635)
        c = CompletionHand64(hidden=64)
        self.assertEqual(tuple(c(torch.zeros(3, 192)).shape), (3, 192))


class CanvasTests(unittest.TestCase):
    def test_eye_and_hand_shapes_and_params(self):
        from atelier.canvas import EyeCanvas, HandAdapter, count_params
        eye = EyeCanvas()
        hand = HandAdapter()
        x = torch.rand(2, 3, 64, 64)
        z = eye(x)
        self.assertEqual(tuple(z.shape), (2, 4, 8, 8))
        out = hand(z)
        self.assertEqual(tuple(out.shape), (2, 4, 8, 8))
        self.assertEqual(count_params(eye), 170212)
        self.assertEqual(count_params(hand), 74436)

    def test_train_hand_on_cached_latents_changes_hand_only(self):
        from atelier.canvas import EyeCanvas, HandAdapter, train_hand
        torch.manual_seed(0)
        eye = EyeCanvas()
        hand = HandAdapter(hidden=16)
        E = torch.randn(24, 4, 8, 8)
        L = torch.randn(24, 4, 8, 8)
        before = [p.detach().clone() for p in hand.parameters()]
        train_hand(eye, hand, E, L, epochs=2, batch=8, lr=1e-3, seed=0,
                   device=torch.device("cpu"))
        self.assertTrue(any(not torch.equal(b, p.detach()) for b, p in zip(before, hand.parameters())))
        self.assertTrue(all(not p.requires_grad for p in eye.parameters()))

    def test_train_eye_hand_updates_eye(self):
        from atelier.canvas import EyeCanvas, HandAdapter, train_eye_hand
        torch.manual_seed(0)
        eye = EyeCanvas()
        hand = HandAdapter(hidden=16)
        x = torch.rand(8, 3, 64, 64)
        L = torch.randn(8, 4, 8, 8)
        before = [p.detach().clone() for p in eye.parameters()]
        train_eye_hand(eye, hand, x, L, epochs=1, batch=4, lr=1e-3, seed=0,
                       device=torch.device("cpu"))
        self.assertTrue(any(not torch.equal(b, p.detach()) for b, p in zip(before, eye.parameters())))


class CostTests(unittest.TestCase):
    def test_build_prototypes_shapes_and_medoids(self):
        from atelier.cost import PAIR_BYTES, RAW_BYTES_PER_PLATE, build_prototypes
        torch.manual_seed(0)
        E = torch.randn(200, 4, 8, 8)
        L = torch.randn(200, 4, 8, 8)
        pe, pl = build_prototypes(E, L, m=8, seed=0)
        self.assertEqual(tuple(pe.shape), (8, 4, 8, 8))
        self.assertEqual(tuple(pl.shape), (8, 4, 8, 8))
        for i in range(pe.shape[0]):
            self.assertTrue(bool(torch.any((E == pe[i]).flatten(1).all(1))), "prototype must be a real plate")
        self.assertEqual(PAIR_BYTES, 2048)
        self.assertEqual(RAW_BYTES_PER_PLATE, 12288)


class BigCanvasTests(unittest.TestCase):
    def test_eye_and_hand_are_resolution_agnostic(self):
        from atelier.canvas import EyeCanvas, HandAdapter
        eye = EyeCanvas()
        hand = HandAdapter()
        x = torch.rand(2, 3, 128, 128)
        z = eye(x)
        self.assertEqual(tuple(z.shape), (2, 4, 16, 16))
        self.assertEqual(tuple(hand(z).shape), (2, 4, 16, 16))

    def test_cues_and_corruptions_at_128(self):
        from atelier.big import CUES, corrupt_plates_128, cue_mask128, make_cue128
        x = torch.ones(2, 3, 128, 128)
        for cue in CUES:
            m = cue_mask128(x, cue)
            self.assertEqual(tuple(m.shape), (2, 3, 128, 128))
            self.assertLess(float(m.sum()), float(x.sum()))
        self.assertEqual(float(cue_mask128(x, "half")[:, :, 64:].sum()), 0.0)
        self.assertEqual(float(cue_mask128(x, "hole32")[0, 0].sum()), 128 * 128 - 32 * 32)
        self.assertTrue(torch.equal(make_cue128(x, "hole64"), cue_mask128(x, "hole64")))
        y = corrupt_plates_128(x, torch.Generator().manual_seed(3))
        self.assertEqual(tuple(y.shape), (2, 3, 128, 128))
        for i in range(2):
            self.assertLess(float(y[i].sum()), float(x[i].sum()))


class LeanTests(unittest.TestCase):
    def test_mixup_fn_convex_and_shapes(self):
        from atelier.lean import mixup_fn
        torch.manual_seed(0)
        E1 = torch.rand(3, 4, 8, 8); E2 = torch.rand(2, 4, 8, 8)
        L1 = torch.rand(3, 4, 8, 8); L2 = torch.rand(2, 4, 8, 8)
        fn = mixup_fn([E1, E2], [L1, L2])
        re_, rl_ = fn(torch.Generator().manual_seed(1), 10)
        self.assertEqual(tuple(re_.shape), (10, 4, 8, 8))
        self.assertEqual(tuple(rl_.shape), (10, 4, 8, 8))
        self.assertGreaterEqual(float(re_.min()), min(float(E1.min()), float(E2.min())) - 1e-6)
        self.assertLessEqual(float(re_.max()), max(float(E1.max()), float(E2.max())) + 1e-6)

    def test_uniform_fn_and_replay_training(self):
        from atelier.canvas import EyeCanvas, HandAdapter
        from atelier.lean import train_with_replay, uniform_fn
        torch.manual_seed(0)
        eye = EyeCanvas()
        hand = HandAdapter(hidden=16)
        E = torch.randn(16, 4, 8, 8)
        L = torch.randn(16, 4, 8, 8)
        fn = uniform_fn(E, L)
        re_, rl_ = fn(torch.Generator().manual_seed(0), 6)
        self.assertEqual(tuple(re_.shape), (6, 4, 8, 8))
        before = [p.detach().clone() for p in hand.parameters()]
        train_with_replay(eye, hand, E, L, fn, epochs=1, batch=8, lr=1e-3, seed=0,
                          device=torch.device("cpu"))
        self.assertTrue(any(not torch.equal(b, p.detach()) for b, p in zip(before, hand.parameters())))


class LongStudioTests(unittest.TestCase):
    def test_stream_schedule_is_deterministic(self):
        from atelier.longstudio import CHUNKS, STREAM_STEPS, make_stream
        fake = {"train": {"photo": torch.zeros(50, 3, 64, 64),
                          "art_painting": torch.zeros(60, 3, 64, 64),
                          "cartoon": torch.zeros(70, 3, 64, 64),
                          "sketch": torch.zeros(80, 3, 64, 64)}}
        s1 = make_stream(fake, 0)
        s2 = make_stream(fake, 0)
        self.assertEqual(len(s1), STREAM_STEPS)
        doms = [d for d, _ in s1]
        expect = [d for d, n in CHUNKS for _ in range(n)]
        self.assertEqual(doms, expect)
        self.assertEqual(tuple(s1[0][1].shape), (128,))
        self.assertEqual(int(s1[0][1].max()) < 50, True)
        self.assertTrue(torch.equal(s1[100][1], s2[100][1]))


class GazeTests(unittest.TestCase):
    def test_selectors_return_unique_real_plates(self):
        from atelier.gaze import select_herding, select_kcenter, select_random
        torch.manual_seed(0)
        E = torch.randn(60, 4, 8, 8)
        L = torch.randn(60, 4, 8, 8)
        for sel in (select_herding, select_kcenter, lambda e, l, m, s: select_random(e, l, m, s)):
            pe, pl = sel(E, L, 8, 0)
            self.assertEqual(tuple(pe.shape), (8, 4, 8, 8))
            self.assertEqual(tuple(pl.shape), (8, 4, 8, 8))
            for i in range(8):
                self.assertTrue(bool(torch.any((E == pe[i]).flatten(1).all(1))))

    def test_weighted_mixup_respects_probabilities(self):
        from atelier.gaze import mixup_fn_weighted
        torch.manual_seed(0)
        dE = [torch.zeros(4, 4, 8, 8), torch.ones(4, 4, 8, 8)]
        dL = [torch.zeros(4, 4, 8, 8), torch.ones(4, 4, 8, 8)]
        fn = mixup_fn_weighted(dE, dL, lambda: torch.tensor([0.0, 1.0]))
        re_, rl_ = fn(torch.Generator().manual_seed(1), 32)
        self.assertEqual(tuple(re_.shape), (32, 4, 8, 8))
        self.assertEqual(float(re_.min()), 1.0)   # only culture 1 was ever chosen
        self.assertTrue(torch.equal(re_, rl_))


class CompressedTests(unittest.TestCase):
    def test_topk_weights_find_exact_match(self):
        from atelier.compressed import topk_weights
        db = torch.arange(1, 21, dtype=torch.float32).unsqueeze(1).repeat(1, 8)
        db[7] = 0.0
        q = torch.zeros(3, 8)
        idx, w = topk_weights(q, db, 4)
        self.assertEqual(tuple(idx.shape), (3, 4))
        self.assertTrue(bool((idx[:, 0] == 7).all()))
        self.assertTrue(bool((idx[:, 1:] != 7).all()))
        self.assertTrue(torch.allclose(w.sum(1), torch.ones(3), atol=1e-5))
        self.assertTrue(bool((w[:, 0] > w[:, 1]).all()))

    def test_build_memory_counts_and_format(self):
        from atelier.compressed import DOMS, build_memory
        torch.manual_seed(0)
        E = {d: torch.randn(40, 4, 8, 8) for d in DOMS}
        L = {d: torch.randn(40, 4, 8, 8) for d in DOMS}
        pe, pl = build_memory("kcenter", 8, E, L, seed=0)
        self.assertEqual(tuple(pe.shape), (8, 4, 8, 8))
        self.assertEqual(tuple(pl.shape), (8, 4, 8, 8))
        pe2, pl2 = build_memory("kmeans", 8, E, L, seed=0)
        self.assertTrue(4 <= pe2.shape[0] <= 8)
        self.assertEqual(pe2.shape, pl2.shape)

    def test_derived_gain_sign(self):
        from atelier.compressed import _record_old
        ev = {"photo": 0.01, "art_painting": 0.02, "cartoon": 0.03, "sketch": 9.0}
        self.assertAlmostEqual(_record_old(ev), 0.02)


class LongLifeTests(unittest.TestCase):
    def test_stream_schedule_and_determinism(self):
        from atelier.longlife import CHUNKS, STREAM_STEPS, make_stream
        fake = {"train": {"photo": torch.zeros(50, 3, 64, 64),
                          "art_painting": torch.zeros(60, 3, 64, 64),
                          "cartoon": torch.zeros(70, 3, 64, 64),
                          "sketch": torch.zeros(80, 3, 64, 64)}}
        s1 = make_stream(fake, 0)
        self.assertEqual(len(s1), STREAM_STEPS)
        self.assertEqual([d for d, _ in s1], [d for d, n in CHUNKS for _ in range(n)])
        self.assertEqual(tuple(s1[0][1].shape), (128,))

    def test_compressed_archive_lossless_roundtrip_and_tamper(self):
        import shutil
        from atelier.longlife import CompressedArchive
        tmp = Path(tempfile.mkdtemp(prefix="atelier-ll-"))
        try:
            arch = CompressedArchive(tmp / "cold", reset=True, plate_bytes=12, block_plates=4)
            rng = np.random.default_rng(0)
            plates = rng.integers(0, 256, size=(11, 12), dtype=np.uint8)
            metas = [{"period": i % 4, "label": -1, "source": "test"} for i in range(11)]
            arch.append_batch(plates[:5], metas[:5])
            arch.append_batch(plates[5:], metas[5:])
            arch.flush()
            v = arch.verify()
            self.assertTrue(v["ok"])
            self.assertEqual(v["plates"], 11)
            self.assertEqual(v["blocks"], 3)               # 4 + 4 + 3
            self.assertEqual(v["raw_bytes"], 11 * 12)
            self.assertGreater(v["compressed_bytes"], 0)
            np.testing.assert_array_equal(arch.plates(), plates)
            # tamper one compressed byte -> verify must fail (zlib error or hash mismatch)
            blob = bytearray((tmp / "cold" / "blocks.bin").read_bytes())
            blob[10] ^= 0xFF
            (tmp / "cold" / "blocks.bin").write_bytes(bytes(blob))
            self.assertFalse(arch.verify()["ok"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class FullPlateTests(unittest.TestCase):
    def test_cues_and_corruptions_at_256(self):
        from atelier.fullplate import CUES, CUE_BOXES, corrupt_plates_256, make_cue256
        x = torch.ones(2, 3, 256, 256)
        for cue in CUES:
            c = make_cue256(x, cue)
            r0, r1, c0, c1 = CUE_BOXES[cue]
            self.assertEqual(float(c[:, :, r0:r1, c0:c1].sum()), 0.0)
            self.assertEqual(float(c.sum()), float(2 * 3 * (256 * 256 - (r1 - r0) * (c1 - c0))))
        gen = torch.Generator().manual_seed(0)
        out = corrupt_plates_256(x, gen)
        self.assertEqual(out.shape, x.shape)
        zero = (out == 0).flatten(1).any(1)
        self.assertEqual(int(zero.sum()), 2)

    def test_pair_and_plate_bytes(self):
        from atelier.fullplate import ARCHIVE_BYTES, PAIR_BYTES, RAW_PLATE_BYTES
        self.assertEqual(PAIR_BYTES, 32768)
        self.assertEqual(RAW_PLATE_BYTES, 196608)
        self.assertEqual(ARCHIVE_BYTES, 7993 * 196608)


class DemoTests(unittest.TestCase):
    def test_state_roundtrip_and_image_roundtrip(self):
        import shutil
        from atelier.canvas import EyeCanvas, HandAdapter
        from atelier.demo import PAGE, from_data_url, load_state, save_state, to_data_url
        from atelier.pacs import CompletionHand64
        tmp = Path(tempfile.mkdtemp(prefix="atelier-demo-"))
        try:
            torch.manual_seed(0)
            eye, hand = EyeCanvas(), HandAdapter()
            mlp = CompletionHand64(d=256, hidden=512)
            mu, sd = torch.randn(1, 256), torch.rand(1, 256) + 0.5
            p = tmp / "state.npz"
            n = save_state(p, eye, hand, mlp, mu, sd, {"seed": 0})
            self.assertGreater(n, 100_000)
            e2, h2, m2, mu2, sd2, meta = load_state(p, torch.device("cpu"))
            self.assertEqual(meta["seed"], 0)
            x = torch.randn(2, 3, 64, 64)
            with torch.no_grad():
                self.assertTrue(torch.allclose(eye(x), e2(x), atol=2e-2, rtol=1e-2))
                z = eye(x)
                self.assertTrue(torch.allclose(hand(z), h2(z), atol=2e-2, rtol=1e-2))
                q = torch.randn(2, 256)
                self.assertTrue(torch.allclose(mlp(q), m2(q), atol=5e-2, rtol=1e-2))
            self.assertTrue(torch.allclose(mu, mu2) and torch.allclose(sd, sd2))
            img = torch.rand(3, 64, 64)
            back = from_data_url(to_data_url(img))
            self.assertEqual(tuple(back.shape), (3, 64, 64))
            self.assertLess(float((back - img).abs().max()), 0.01)
            self.assertIn("/api/complete", PAGE)
            self.assertIn('type="color"', PAGE)
            self.assertIn('id="colorpick"', PAGE)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_web_export_assets_and_color_picker(self):
        import json
        root = Path(__file__).resolve().parents[1]
        web = root / "docs" / "assets" / "demo"
        html = (root / "docs" / "demo.html").read_text()
        self.assertIn('type="color"', html)
        self.assertIn('id="colorpick"', html)
        manifest = json.loads((web / "weights.json").read_text())
        self.assertEqual(manifest["weights_bytes"], (web / "weights.bin").stat().st_size)
        params = sum(int(np.prod(t["shape"])) for k, t in manifest["tensors"].items()
                     if k not in ("mu", "sd"))
        self.assertEqual(params, 170212 + 74436 + 525568 + 1222531)
        samples = json.loads((web / "samples.json").read_text())["samples"]
        self.assertEqual(len(samples), 24)
        for s in samples:
            self.assertTrue((web / s["file"]).exists())
            for cue in ("hole16", "hole32", "half"):
                ob = s["openbook"][cue]
                self.assertTrue((web / ob["file"]).exists())
                self.assertGreater(ob["mse_open_book"], 0.0)


class LearnedBookTests(unittest.TestCase):
    def test_corrector_zero_init_and_params(self):
        from atelier.learnedbook import ResidualCorrector
        m = ResidualCorrector()
        x = torch.randn(4, 512)
        y = m(x)
        self.assertEqual(tuple(y.shape), (4, 256))
        self.assertEqual(float(y.abs().max()), 0.0)   # zero-init last layer
        self.assertEqual(sum(p.numel() for p in m.parameters()), 656640)

    def test_knn_residual_recovers_exact_memory_delta(self):
        from atelier.learnedbook import knn_residual
        torch.manual_seed(0)
        mem = torch.rand(6, 3, 64, 64)
        delta = torch.randn(6, 256).numpy().astype(np.float32)
        query = mem[:2].clone()
        corr = knn_residual(query, mem, delta, "hole32", torch.device("cpu"), k=3)
        self.assertEqual(corr.shape, (2, 256))
        self.assertTrue(np.allclose(corr[0], delta[0], atol=1e-3))
        self.assertTrue(np.allclose(corr[1], delta[1], atol=1e-3))


if __name__ == "__main__":
    unittest.main()
