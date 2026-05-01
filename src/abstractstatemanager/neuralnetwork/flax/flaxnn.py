from ..neuralnetwork import NeuralNetwork
from flax import nnx, serialization
from pathlib import Path
import jax

class FlaxNN(nnx.Module, NeuralNetwork):
    def save_params(self, path: Path):
        state = nnx.state(self)
        bytes_data = serialization.to_bytes(state.to_pure_dict())
        if path.is_dir():
            class_name = self.__class__.__name__.lower()
            path = path / f"{class_name}.params"
        with open(path, 'wb') as f:
            f.write(bytes_data)

    def load_params(self, path: Path):
        path = Path(path)
        if not path.exists():
            print(f"Warning: Path {path} does not exist. Skipping loading parameters.")
            return

        with open(path, 'rb') as f:
            bytes_data = f.read()
        state = nnx.state(self)
        pure_dict = serialization.from_bytes(state.to_pure_dict(), bytes_data)
        pure_dict = jax.tree.map(jax.numpy.array, pure_dict)
        nnx.update(self, nnx.State(pure_dict))
        print(f"Loaded parameters from {path}")