import unittest
import jax
import jax.numpy as jnp
from flax import nnx

from src.abstractstatemanager.neuralnetwork.flax.prediction import Prediction
from src.abstractstatemanager.neuralnetwork.flax.representation import Representation

jax.config.update("jax_platform_name", "cpu")


class TestRepresentation(unittest.TestCase):
    def setUp(self):
        self.rngs = nnx.Rngs(0)

    def test_uses_expected_nnx_modules(self):
        model = Representation(self.rngs)

        self.assertIsInstance(model.conv1, nnx.Conv)
        self.assertIsInstance(model.conv2, nnx.Conv)
        self.assertIsInstance(model.res1, nnx.List)
        self.assertIsInstance(model.res2, nnx.List)
        self.assertIsInstance(model.res3, nnx.List)

        self.assertEqual(len(model.res1), 2)
        self.assertEqual(len(model.res2), 3)
        self.assertEqual(len(model.res3), 3)

    def test_forward_shape(self):
        model = Representation(self.rngs)
        model.eval()
        x_aval = jax.ShapeDtypeStruct((2, 96, 96, 128), jnp.float32)

        y_aval = jax.eval_shape(model, x_aval)

        self.assertEqual(y_aval.shape, (2, 6, 6, 256))

class TestPrediction(unittest.TestCase):
    def setUp(self):
        self.rngs = nnx.Rngs(0)

    def test_uses_expected_nnx_modules(self):
        model = Prediction(self.rngs)

        self.assertIsInstance(model.conv1, nnx.Conv)
        self.assertIsInstance(model.bn1, nnx.BatchNorm)
        self.assertIsInstance(model.res, nnx.List)
        self.assertIsInstance(model.conv2, nnx.Conv)
        self.assertIsInstance(model.bn2, nnx.BatchNorm)
        self.assertIsInstance(model.conv3, nnx.Conv)
        self.assertIsInstance(model.conv4, nnx.Conv)
        self.assertIsInstance(model.bn3, nnx.BatchNorm)
        self.assertIsInstance(model.fc1, nnx.Linear)
        self.assertIsInstance(model.fc2, nnx.Linear)

        self.assertEqual(len(model.res), 15)

    def test_forward_shapes(self):
        model = Prediction(self.rngs)
        model.eval()
        x_aval = jax.ShapeDtypeStruct((2, 6, 6, 3), jnp.float32)

        policy_aval, value_aval = jax.eval_shape(model, x_aval)

        self.assertEqual(policy_aval.shape, (2, 6, 6, 1))
        self.assertEqual(value_aval.shape, (2, 1))


if __name__ == "__main__":
    unittest.main()
