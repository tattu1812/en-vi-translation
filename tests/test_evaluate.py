"""Tests for the shared NMT evaluation pipeline."""

import unittest
import torch
import sentencepiece as spm

from unittest.mock import patch

from src.evaluate import (
    decode_tokens,
    generate_predictions,
)
from src.data.dataloader import (
    TOKENIZER_PATH,
    PAD_ID,
    BOS_ID,
    EOS_ID,
)
from src.decoding.interface import DecodeResult
from src.evaluation.bleu import evaluate


class EvaluationTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tokenizer = spm.SentencePieceProcessor(
            model_file=str(TOKENIZER_PATH)
        )

    def test_decode_roundtrip(self):
        text = "Tôi đang học dịch máy."
        ids = self.tokenizer.encode(text)

        self.assertEqual(
            decode_tokens(self.tokenizer, ids),
            text
        )

    def test_remove_special_tokens(self):
        text = "Xin chào."
        ids = self.tokenizer.encode(text)

        tokens = [
            BOS_ID, *ids, EOS_ID, PAD_ID, PAD_ID
        ]

        self.assertEqual(
            decode_tokens(self.tokenizer, tokens),
            text
        )

    def test_stop_at_eos(self):
        text = "Xin chào."
        ids = self.tokenizer.encode(text)
        extra = self.tokenizer.encode("Dữ liệu thừa.")

        self.assertEqual(
            decode_tokens(
                self.tokenizer,
                ids + [EOS_ID] + extra
            ),
            text
        )

    def test_empty_translation(self):
        self.assertEqual(
            decode_tokens(
                self.tokenizer,
                [EOS_ID, PAD_ID]
            ),
            ""
        )

    def test_generation_pipeline(self):
        text = "Tôi đang học dịch máy."
        ids = self.tokenizer.encode(text) + [EOS_ID]

        batch = {
            "src_ids": torch.tensor([[4, EOS_ID]]),
            "src_lengths": torch.tensor([2]),
            "src_padding_mask": torch.tensor(
                [[False, False]]
            ),
        }

        decoded = DecodeResult(
            token_ids=torch.tensor([ids]),
            lengths=torch.tensor([len(ids)]),
            finished=torch.tensor([True]),
            log_scores=torch.tensor([-1.0]),
            scores=torch.tensor([-0.1]),
        )

        model = torch.nn.Identity()

        for method, decoder in (
            ("greedy", "greedy_decode"),
            ("beam", "beam_search"),
        ):
            with self.subTest(method=method):
                with patch(
                    f"src.evaluate.{decoder}",
                    return_value=decoded
                ) as mock_decoder:

                    predictions, finished = (
                        generate_predictions(
                            model=model,
                            loader=[batch],
                            tokenizer=self.tokenizer,
                            device=torch.device("cpu"),
                            method=method,
                        )
                    )

                    mock_decoder.assert_called_once()

                self.assertEqual(predictions, [text])
                self.assertEqual(finished, 1)

                result = evaluate(
                    ["I am learning machine translation."],
                    predictions,
                    [text]
                )

                self.assertAlmostEqual(
                    result["overall"]["bleu"],
                    100.0
                )

    def test_max_samples(self):
        batch = {
            "src_ids": torch.tensor([
                [4, EOS_ID],
                [5, EOS_ID]
            ]),
            "src_lengths": torch.tensor([2, 2]),
            "src_padding_mask": torch.tensor([
                [False, False],
                [False, False]
            ]),
        }

        decoded = DecodeResult(
            token_ids=torch.tensor([[EOS_ID]]),
            lengths=torch.tensor([1]),
            finished=torch.tensor([True]),
            log_scores=torch.tensor([-1.0]),
            scores=torch.tensor([-1.0]),
        )

        with patch(
            "src.evaluate.greedy_decode",
            return_value=decoded
        ) as mock_decoder:

            predictions, finished = generate_predictions(
                model=torch.nn.Identity(),
                loader=[batch, batch],
                tokenizer=self.tokenizer,
                device=torch.device("cpu"),
                method="greedy",
                max_samples=1
            )

            mock_decoder.assert_called_once()
            self.assertEqual(
                mock_decoder.call_args.args[1].shape[0],
                1
            )

        self.assertEqual(predictions, [""])
        self.assertEqual(finished, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
