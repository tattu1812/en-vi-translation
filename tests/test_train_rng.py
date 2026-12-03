"""Regression tests for CPU/CUDA RNG checkpoint restoration."""
import random
import unittest
from unittest import mock
import torch
from src.train import rng_state, set_rng_state


class RNGRestoreTests(unittest.TestCase):
    def test_cpu_torch_and_python_sequences(self):
        torch.manual_seed(482); random.seed(482)
        saved = rng_state()
        expected_torch = torch.rand(8)
        expected_python = [random.random() for _ in range(4)]
        torch.rand(11); random.random()
        set_rng_state(saved)
        torch.testing.assert_close(torch.rand(8), expected_torch, rtol=0, atol=0)
        self.assertEqual([random.random() for _ in range(4)], expected_python)

    def test_converts_cpu_and_every_cuda_state_before_restore(self):
        cpu_rng = mock.Mock(); converted_cpu = object(); cpu_rng.cpu.return_value = converted_cpu
        gpu_a = mock.Mock(); gpu_a.cpu.return_value = 'cpu_a'
        gpu_b = mock.Mock(); gpu_b.cpu.return_value = 'cpu_b'
        state = {'torch': cpu_rng, 'python': 'python_state', 'cuda': [gpu_a, gpu_b]}
        with mock.patch('src.train.torch.set_rng_state') as set_cpu, \
             mock.patch('src.train.random.setstate') as set_python, \
             mock.patch('src.train.torch.cuda.is_available', return_value=True), \
             mock.patch('src.train.torch.cuda.set_rng_state_all') as set_cuda:
            set_rng_state(state)
        set_cpu.assert_called_once_with(converted_cpu)
        set_python.assert_called_once_with('python_state')
        set_cuda.assert_called_once_with(['cpu_a', 'cpu_b'])
        gpu_a.cpu.assert_called_once_with(); gpu_b.cpu.assert_called_once_with()

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA not available')
    def test_cuda_checkpoint_loaded_on_device_restores_sequences(self):
        import io
        torch.manual_seed(92); torch.cuda.manual_seed_all(92); random.seed(92)
        saved = rng_state()
        expected_cpu = torch.rand(6)
        expected_cuda = [torch.rand(6, device=f'cuda:{i}').cpu() for i in range(torch.cuda.device_count())]
        expected_python = random.random()
        buf = io.BytesIO(); torch.save(saved, buf); buf.seek(0)
        loaded = torch.load(buf, map_location='cuda:0', weights_only=False)
        self.assertEqual(loaded['torch'].device.type, 'cuda')
        self.assertTrue(all(t.device.type == 'cuda' for t in loaded['cuda']))
        set_rng_state(loaded)
        torch.testing.assert_close(torch.rand(6), expected_cpu, rtol=0, atol=0)
        for i, expected in enumerate(expected_cuda):
            torch.testing.assert_close(torch.rand(6, device=f'cuda:{i}').cpu(), expected, rtol=0, atol=0)
        self.assertEqual(random.random(), expected_python)


if __name__ == '__main__':
    unittest.main(verbosity=2)
