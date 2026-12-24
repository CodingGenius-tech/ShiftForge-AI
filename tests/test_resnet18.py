
"""Tests for ShiftForge AI ResNet-18 backbone."""

import unittest

import torch
import torch.nn as nn

from src.deep_learning.backbones.resnet18 import build_resnet18


class TestResNet18(unittest.TestCase):

    def test_model_creation(self):
        model = build_resnet18()
        self.assertIsInstance(model, nn.Module)

    def test_classifier_has_seven_outputs(self):
        model = build_resnet18(num_classes=7)
        self.assertEqual(model.fc.out_features, 7)

    def test_forward_pass_shape(self):
        model = build_resnet18()
        model.eval()

        inputs = torch.randn(2, 3, 224, 224)

        with torch.no_grad():
            outputs = model(inputs)

        self.assertEqual(tuple(outputs.shape), (2, 7))

    def test_invalid_class_count(self):
        with self.assertRaises(ValueError):
            build_resnet18(num_classes=0)

        with self.assertRaises(ValueError):
            build_resnet18(num_classes=-1)

    def test_invalid_class_count_type(self):
        with self.assertRaises(TypeError):
            build_resnet18(num_classes=7.5)

        with self.assertRaises(TypeError):
            build_resnet18(num_classes=True)

    def test_no_pretrained_weights_by_default(self):
        model = build_resnet18()
        self.assertEqual(model.fc.in_features, 512)
        self.assertEqual(model.fc.out_features, 7)


if __name__ == "__main__":
    unittest.main()
