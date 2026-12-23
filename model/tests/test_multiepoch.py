import unittest

import numpy as np
import torch

from model.train import batch_at, half_epoch_steps


class HalfEpochTests(unittest.TestCase):
    def test_four_checkpoints_for_two_epochs(self):
        # 100M-token corpus at 262,144 tokens/step = 381 steps/epoch,
        # so 2 epochs = 762 steps and 4 half-epoch checkpoints (190, 380, 570, 760).
        steps_per_epoch = 381
        half = half_epoch_steps(steps_per_epoch)
        self.assertEqual(half, 190)
        marks = [step for step in range(1, steps_per_epoch * 2 + 1) if step % half == 0]
        self.assertEqual(len(marks), 4)
        self.assertEqual(marks, [190, 380, 570, 760])

    def test_small_corpus_still_gets_one_step_per_half(self):
        self.assertEqual(half_epoch_steps(1), 1)
        self.assertEqual(half_epoch_steps(2), 1)
        self.assertEqual(half_epoch_steps(3), 1)
        self.assertEqual(half_epoch_steps(4), 2)


class WrapBatchTests(unittest.TestCase):
    def setUp(self):
        self.data = np.arange(40, dtype=np.uint16)
        self.micro, self.seq, self.span = 2, 4, 9  # span = micro*seq + 1

    def test_contiguous_match(self):
        a = batch_at(self.data, 0, 2, 4, "cpu", wrap_len=None)
        b = batch_at(self.data, 0, 2, 4, "cpu", wrap_len=36)
        self.assertTrue(torch.equal(a[0], b[0]))
        self.assertTrue(torch.equal(a[1], b[1]))

    def test_wrap_around_corpus_end(self):
        # wrap_len=40, offset 36 is the last valid start; indices wrap to 0,1,2,3,4.
        x, y = batch_at(self.data, 36, 2, 4, "cpu", wrap_len=40)
        self.assertEqual(x.tolist(), [[36, 37, 38, 39], [0, 1, 2, 3]])
        self.assertEqual(y.tolist(), [[37, 38, 39, 0], [1, 2, 3, 4]])

    def test_offset_modulo_epoch(self):
        x, y = batch_at(self.data, 45, 2, 4, "cpu", wrap_len=36)
        self.assertEqual(x[0, 0].item(), 45 % 36)
        self.assertEqual(y.shape, (2, 4))

    def test_second_epoch_starts_at_zero(self):
        # 3 steps x 8 tokens = 24 tokens per epoch; epoch 2 base = 24 wraps to 0.
        step_tokens = self.micro * self.seq
        wrap_len = 3 * step_tokens
        first = batch_at(self.data, 0, 2, 4, "cpu", wrap_len=wrap_len)[0]
        second = batch_at(self.data, wrap_len, 2, 4, "cpu", wrap_len=wrap_len)[0]
        self.assertTrue(torch.equal(first, second))


if __name__ == "__main__":
    unittest.main()
