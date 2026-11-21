from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.finetune.seismic_classify import (
    _restore_trainable_state,
    binary_threshold_metrics,
    classification_metrics,
    evaluate_e2_matrix,
    evaluate_seismic_classifier_checkpoint,
    jensen_shannon_divergence,
    predict_condition_records,
    robust_training_loss,
    save_prediction_artifact,
    select_binary_macro_f1_threshold,
    train_seismic_classifier,
)


class SignalDataset(Dataset):
    def __init__(self, n_samples: int = 18):
        generator = torch.Generator().manual_seed(31)
        self.signals = torch.randn(n_samples, 3, 16, generator=generator)
        self.labels = torch.arange(n_samples) % 2
        self.signals[self.labels == 1, :, 1::2] *= -2

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {
            'signal': self.signals[index],
            'label': self.labels[index],
            'meta': {
                'sample_id': f'sample:{index}',
                'group_key': f'event:{index // 2}',
            },
        }


class TinyMaskClassifier(nn.Module):
    supports_component_mask = True

    def __init__(self):
        super().__init__()
        self.classifier = nn.Linear(3 * 16, 2)
        self.last_mask = None

    def forward(self, x, component_mask):
        self.last_mask = component_mask.detach().clone()
        return self.classifier(x.flatten(start_dim=1))


class ConsistencyLossTests(unittest.TestCase):
    def test_js_is_symmetric_nonnegative_and_zero_for_equal_logits(self):
        logits_a = torch.tensor([[2.0, -1.0], [0.5, 0.1]])
        logits_b = torch.tensor([[-0.5, 1.0], [0.2, 0.8]])

        ab = jensen_shannon_divergence(logits_a, logits_b)
        ba = jensen_shannon_divergence(logits_b, logits_a)

        self.assertGreaterEqual(float(ab), 0)
        torch.testing.assert_close(ab, ba)
        torch.testing.assert_close(
            jensen_shannon_divergence(logits_a, logits_a),
            torch.tensor(0.0),
            atol=1e-7,
            rtol=0,
        )

    def test_robust_loss_uses_rotation_or_missing_view(self):
        model = TinyMaskClassifier()
        dataset = SignalDataset(4)
        raw_x = dataset.signals
        labels = dataset.labels

        rotation_loss, rotation_parts = robust_training_loss(
            model,
            raw_x,
            labels,
            training_mode='robust',
            generator=torch.Generator().manual_seed(2),
            rotation_probability=1.0,
        )
        self.assertEqual(rotation_parts['view_kind'], 'rotation')
        self.assertGreater(float(rotation_loss.detach()), 0)
        self.assertTrue(model.last_mask.all())

        missing_loss, missing_parts = robust_training_loss(
            model,
            raw_x,
            labels,
            training_mode='robust',
            generator=torch.Generator().manual_seed(2),
            rotation_probability=0.0,
        )
        self.assertEqual(missing_parts['view_kind'], 'missing')
        self.assertGreater(float(missing_loss.detach()), 0)
        self.assertFalse(model.last_mask.all())
        torch.testing.assert_close(missing_parts['js'], torch.tensor(0.0))

    def test_rotation_task_loss_can_be_isolated_from_consistency(self):
        model = TinyMaskClassifier()
        dataset = SignalDataset(4)

        loss, parts = robust_training_loss(
            model,
            dataset.signals,
            dataset.labels,
            training_mode='robust',
            generator=torch.Generator().manual_seed(2),
            rotation_probability=1.0,
            lambda_js=0.5,
            include_rotation_task_loss=False,
        )

        expected = parts['clean_ce'] + 0.5 * parts['js']
        torch.testing.assert_close(loss.detach(), expected)
        self.assertGreater(float(parts['augmented_ce']), 0.0)


class MetricTests(unittest.TestCase):
    def test_classification_metrics_for_perfect_predictions(self):
        logits = np.asarray([[5, -2], [-3, 4], [3, -1], [-2, 6]])
        labels = np.asarray([0, 1, 0, 1])

        metrics = classification_metrics(logits, labels)

        self.assertEqual(metrics['macro_f1'], 1.0)
        self.assertEqual(metrics['balanced_accuracy'], 1.0)
        self.assertEqual(metrics['macro_auroc'], 1.0)

    def test_binary_threshold_is_selected_on_validation_and_reused(self):
        logits = np.asarray([
            [3.0, 0.0],
            [2.0, 0.0],
            [1.0, 0.0],
            [0.0, -0.5],
        ])
        labels = np.asarray([0, 0, 1, 1])

        selected = select_binary_macro_f1_threshold(logits, labels)
        metrics = binary_threshold_metrics(
            logits,
            labels,
            threshold=selected['threshold'],
        )

        self.assertAlmostEqual(metrics['macro_f1'], selected['validation_macro_f1'])
        self.assertGreaterEqual(selected['n_candidates'], 2)

    def test_binary_threshold_rejects_nonbinary_logits(self):
        with self.assertRaisesRegex(ValueError, 'logits'):
            select_binary_macro_f1_threshold(
                np.zeros((4, 3)),
                np.asarray([0, 1, 0, 1]),
            )

    def test_e2_matrix_has_fixed_rotation_and_missing_summaries(self):
        model = TinyMaskClassifier().eval()
        loader = DataLoader(SignalDataset(8), batch_size=4, shuffle=False)

        metrics = evaluate_e2_matrix(
            model,
            loader,
            device='cpu',
            rotation_degrees=(0, 90),
            use_bf16=False,
        )

        self.assertEqual(set(metrics['rotated_h']['by_angle']), {'0', '90'})
        self.assertEqual(
            set(metrics['missing']),
            {'drop_n', 'drop_e', 'drop_z', 'z_only'},
        )
        self.assertIn('f1_robust', metrics['summary'])
        self.assertIn('average_absolute_drop', metrics['summary'])

    def test_prediction_artifacts_preserve_sample_and_group_alignment(self):
        model = TinyMaskClassifier().eval()
        loader = DataLoader(SignalDataset(8), batch_size=4, shuffle=False)

        output = predict_condition_records(
            model,
            loader,
            device='cpu',
            condition='clean',
            use_bf16=False,
        )

        self.assertEqual(output.sample_ids.tolist()[:2], ['sample:0', 'sample:1'])
        self.assertEqual(output.group_keys.tolist()[:3], ['event:0', 'event:0', 'event:1'])
        with TemporaryDirectory() as directory:
            path = save_prediction_artifact(
                output,
                Path(directory) / 'clean.npz',
                condition='clean',
            )
            with np.load(path, allow_pickle=False) as arrays:
                self.assertEqual(str(arrays['condition'].item()), 'clean')
                np.testing.assert_array_equal(arrays['sample_ids'], output.sample_ids)

    def test_e2_matrix_saves_each_evaluated_condition_without_extra_forward(self):
        model = TinyMaskClassifier().eval()
        loader = DataLoader(SignalDataset(8), batch_size=4, shuffle=False)

        with TemporaryDirectory() as directory:
            evaluate_e2_matrix(
                model,
                loader,
                device='cpu',
                rotation_degrees=(0, 90),
                use_bf16=False,
                prediction_dir=directory,
            )
            names = {path.name for path in Path(directory).glob('*.npz')}

        self.assertEqual(names, {
            'clean.npz',
            'rotation_000.npz',
            'rotation_090.npz',
            'drop_n.npz',
            'drop_e.npz',
            'drop_z.npz',
            'z_only.npz',
        })


class TrainingSmokeTests(unittest.TestCase):
    def test_checkpoint_restore_includes_batchnorm_buffers(self):
        model = nn.Sequential(nn.BatchNorm1d(3))
        parameter_state = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
        }
        buffer_state = {
            name: buffer.detach().clone()
            for name, buffer in model.named_buffers()
        }

        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(5)
            for buffer in model.buffers():
                buffer.add_(7)

        _restore_trainable_state(model, parameter_state, buffer_state)

        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter, parameter_state[name])
        for name, buffer in model.named_buffers():
            torch.testing.assert_close(buffer, buffer_state[name])

    def test_robust_training_runs_and_selects_clean_validation_f1(self):
        model = TinyMaskClassifier()
        loader = DataLoader(SignalDataset(18), batch_size=6, shuffle=False)

        result = train_seismic_classifier(
            model,
            loader,
            loader,
            loader,
            device='cpu',
            training_mode='robust',
            epochs=2,
            patience=2,
            warmup_steps=1,
            use_bf16=False,
            evaluate_robustness=False,
            verbose=False,
        )

        self.assertGreaterEqual(result['best_epoch'], 1)
        self.assertEqual(result['training_mode'], 'robust')
        self.assertIn('macro_f1', result['test_clean'])
        self.assertIsNone(result['test_e2'])
        observed_views = {
            view
            for epoch in result['history']
            for view, count in epoch['view_counts'].items()
            if count
        }
        self.assertIn('rotation', observed_views)
        self.assertIn('missing', observed_views)

    def test_checkpoint_can_be_restored_for_evaluation_without_refitting(self):
        loader = DataLoader(SignalDataset(8), batch_size=4, shuffle=False)
        source_model = TinyMaskClassifier()
        parameter_state = {
            name: parameter.detach().clone()
            for name, parameter in source_model.named_parameters()
            if parameter.requires_grad
        }
        buffer_state = {
            name: buffer.detach().clone()
            for name, buffer in source_model.named_buffers()
        }

        with TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / 'model.pt'
            torch.save({
                'trainable_state_dict': parameter_state,
                'buffer_state_dict': buffer_state,
                'training_mode': 'clean',
                'seed': 42,
                'best_epoch': 3,
                'best_val_macro_f1': 0.75,
            }, checkpoint_path)
            restored_model = TinyMaskClassifier()
            result = evaluate_seismic_classifier_checkpoint(
                restored_model,
                loader,
                checkpoint_path=checkpoint_path,
                device='cpu',
                use_bf16=False,
                evaluate_robustness=False,
                prediction_dir=directory,
            )

            self.assertTrue(result['evaluation_only'])
            self.assertEqual(result['best_epoch'], 3)
            self.assertEqual(result['epochs_used'], 0)
            self.assertIsNone(result['test_e2'])
            self.assertTrue((Path(directory) / 'clean.npz').exists())
            for name, parameter in restored_model.named_parameters():
                torch.testing.assert_close(parameter, parameter_state[name])

    def test_legacy_checkpoint_rejects_non_backbone_buffers(self):
        model = nn.Sequential(nn.BatchNorm1d(3))
        loader = DataLoader(SignalDataset(8), batch_size=4, shuffle=False)
        with TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / 'legacy.pt'
            torch.save({
                'trainable_state_dict': {
                    name: parameter.detach().clone()
                    for name, parameter in model.named_parameters()
                    if parameter.requires_grad
                },
                'training_mode': 'clean',
                'seed': 42,
                'best_epoch': 1,
                'best_val_macro_f1': 0.5,
            }, checkpoint_path)

            with self.assertRaisesRegex(ValueError, 'non-backbone buffers'):
                evaluate_seismic_classifier_checkpoint(
                    model,
                    loader,
                    checkpoint_path=checkpoint_path,
                    device='cpu',
                    use_bf16=False,
                    evaluate_robustness=False,
                )


    def _released_checkpoint(self, model, directory, buffers):
        checkpoint_path = Path(directory) / 'released.pt'
        torch.save({
            'trainable_state_dict': {
                name: parameter.detach().clone()
                for name, parameter in model.named_parameters()
                if parameter.requires_grad
            },
            'buffer_state_dict': buffers,
            'training_mode': 'clean',
            'seed': 42,
            'best_epoch': 1,
            'best_val_macro_f1': 0.5,
        }, checkpoint_path)
        return checkpoint_path

    def test_released_checkpoint_may_omit_frozen_backbone_buffers(self):
        class WithBase(nn.Module):
            def __init__(self):
                super().__init__()
                self.base = nn.Module()
                self.base.register_buffer('rotary_cache', torch.ones(4))
                self.head = nn.Linear(3 * 16, 2)

            def forward(self, x):
                return self.head(x.flatten(1))

        model = WithBase()
        loader = DataLoader(SignalDataset(8), batch_size=4, shuffle=False)
        with TemporaryDirectory() as directory:
            path = self._released_checkpoint(model, directory, {})
            result = evaluate_seismic_classifier_checkpoint(
                model, loader, checkpoint_path=path, device='cpu',
                use_bf16=False, evaluate_robustness=False,
            )
            self.assertTrue(result['evaluation_only'])

    def test_released_checkpoint_still_requires_head_buffers(self):
        model = nn.Sequential(nn.BatchNorm1d(3))
        loader = DataLoader(SignalDataset(8), batch_size=4, shuffle=False)
        with TemporaryDirectory() as directory:
            path = self._released_checkpoint(model, directory, {})
            with self.assertRaisesRegex(ValueError, 'buffer keys do not match'):
                evaluate_seismic_classifier_checkpoint(
                    model, loader, checkpoint_path=path, device='cpu',
                    use_bf16=False, evaluate_robustness=False,
                )


if __name__ == '__main__':
    unittest.main()
