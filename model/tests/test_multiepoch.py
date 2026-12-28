import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from model.data_tinystories import encode_file
from model.train import backup_checkpoint, batch_at, half_epoch_steps, link_or_copy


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


class TinyStoriesEncodingTests(unittest.TestCase):
    def test_eos_after_each_story_and_token_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "tiny.txt"
            source.write_text("Once upon a time\nA cat sat on a mat\nThe cat slept well\n",
                              encoding="utf-8")
            tok = Tokenizer.from_file(str(Path(__file__).resolve().parents[2]
                                          / "tokenizer" / "artifacts" / "tokenizer.json"))
            tok.no_truncation()
            tok.no_padding()
            array, stories, chars = encode_file(source, tok, max_tokens=1000)
            self.assertEqual(stories, 3)
            self.assertEqual(int((array == 3).sum()), 3)  # <eos> after each story
            self.assertLessEqual(array.size, 1000)
            self.assertEqual(array.dtype, np.uint16)

    def test_cap_truncates_exact_length(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "tiny.txt"
            source.write_text("Hello world\n" * 40, encoding="utf-8")
            tok = Tokenizer.from_file(str(Path(__file__).resolve().parents[2]
                                          / "tokenizer" / "artifacts" / "tokenizer.json"))
            tok.no_truncation()
            tok.no_padding()
            array, _, _ = encode_file(source, tok, max_tokens=25)
            self.assertEqual(array.size, 25)


class CheckpointBackupTests(unittest.TestCase):
    def test_link_or_copy_matches_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "half_01.pt"
            dst = Path(tmp) / "last.pt"
            src.write_bytes(b"checkpoint payload")
            link_or_copy(src, dst)
            self.assertEqual(dst.read_bytes(), src.read_bytes())

    def test_backup_writes_resume_pt(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "half_01.pt"
            backup = Path(tmp) / "drive"
            src.write_bytes(b"v1")
            backup_checkpoint(src, backup)
            self.assertEqual((backup / "resume.pt").read_bytes(), b"v1")
            src.write_bytes(b"v2")
            backup_checkpoint(src, backup)
            self.assertEqual((backup / "resume.pt").read_bytes(), b"v2")
            self.assertFalse((backup / "resume.pt.tmp").exists())


if __name__ == "__main__":
    unittest.main()
