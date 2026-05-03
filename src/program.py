from __future__ import annotations

from pathlib import Path
import shutil

from .config.io import dump_yaml_dict, load_yaml_dict
from .config.training import TrainingConfig
from .config.program.model import ProgramConfig
from .rlmanager import RlManager
from .simworld.simworld import SimWorld
from .abstractstatemanager import AbstractStateManager

class Program:
    PROGRAM_FILE_NAME = "program.yaml"
    README_FILE_NAME = "README.md"
    TRAINING_HISTORY_DIR_NAME = "training_history"
    TRAINING_FILE_NAME = "training.yaml"
    WEIGHTS_OLD_DIR_NAME = "weights_before_training"
    WEIGHTS_NEW_DIR_NAME = "weights"
    PROGRAM_OLD_FILE_NAME = "program_before_training.yaml"
    PROGRAM_NEW_FILE_NAME = "program.yaml"

    def __init__(self, config: ProgramConfig):
        self.config = config

        simworld = SimWorld.load(config.metadata.simulator, config.metadata.full_action_space, config.metadata.grayscale) 
        asm = AbstractStateManager(env_type=simworld.get_env_type(), action_space_size=simworld.get_action_space_size(), grayscale=config.metadata.grayscale, nn_config=self.config.nnmanager)
        self.rlmanager = RlManager(simworld, asm)

    @classmethod
    def create_default(cls, simulator: str) -> Program:
        instance: Program = cls(ProgramConfig.default(simulator=simulator))
        return instance

    @classmethod
    def from_yaml(cls, path: str | Path) -> Program:
        return cls(ProgramConfig.from_dict(load_yaml_dict(path)))

    def to_yaml(self, path: str | Path) -> None:
        dump_yaml_dict(path, self.config.to_dict())

    def setup_instance_directory(self, directory: str | Path, training_config: TrainingConfig | None = None) -> Path:
        """Create the full program instance layout and return the created program.yaml path."""
        instance_dir = Path(directory)
        instance_dir.mkdir(parents=True, exist_ok=True)

        program_path = instance_dir / self.PROGRAM_FILE_NAME
        self.to_yaml(program_path)

        readme_path = instance_dir / self.README_FILE_NAME
        if not readme_path.exists():
            readme_path.write_text("# Notes\n\n", encoding="utf-8")

        return program_path

    def create_training_run_snapshot(self, directory: str | Path, training_config: TrainingConfig) -> Path:
        """Create training_history/<n>/ with training.yaml, weights_old/, and program_old.yaml."""
        instance_dir = Path(directory)
        history_dir = instance_dir / self.TRAINING_HISTORY_DIR_NAME
        history_dir.mkdir(parents=True, exist_ok=True)

        run_nr = self._next_training_run_nr(history_dir)
        run_dir = history_dir / str(run_nr)
        run_dir.mkdir(parents=True, exist_ok=False)
        self.run_dir = run_dir

        training_config.to_yaml(run_dir / self.TRAINING_FILE_NAME)
        self.to_yaml(run_dir / self.PROGRAM_OLD_FILE_NAME)

        weights_old_dir = run_dir / self.WEIGHTS_OLD_DIR_NAME
        weights_old_dir.mkdir(parents=True, exist_ok=True)

        weights_new_dir = run_dir / self.WEIGHTS_NEW_DIR_NAME
        weights_new_dir.mkdir(parents=True, exist_ok=True)

        return run_dir

    @staticmethod
    def _next_training_run_nr(history_dir: Path) -> int:
        max_existing = -1
        for entry in history_dir.iterdir():
            if entry.is_dir() and entry.name.isdigit():
                max_existing = max(max_existing, int(entry.name))
        return max_existing + 1

    def act(self, episodes: int, random_policy: bool, no_human_render: bool):
        """Render the game and play one episode.
        
        Args:
            episodes: number of episodes to play.
            random_policy: If True, uses a random policy instead of the trained policy.
            no_human_render: If True, disables human render mode.
        """
        self.rlmanager.act(episodes, random_policy, no_human_render)

    def register_training(self, total_frames, mean_reward):
        self.config.metadata.trained.frames += total_frames
        self.config.metadata.trained.mean_reward = mean_reward

        self.config.nnmanager.representation = (self.run_dir / self.WEIGHTS_NEW_DIR_NAME / "representation.params").absolute().as_posix()
        self.config.nnmanager.dynamics = (self.run_dir / self.WEIGHTS_NEW_DIR_NAME / "dynamics.params").absolute().as_posix()
        self.config.nnmanager.prediction = (self.run_dir / self.WEIGHTS_NEW_DIR_NAME / "prediction.params").absolute().as_posix()
        new_program_path = self.run_dir / self.PROGRAM_NEW_FILE_NAME
        self.to_yaml(new_program_path)

    def train(self, config: TrainingConfig):
        total_frames, mean_reward = self.rlmanager.train(config, self.run_dir, self.WEIGHTS_OLD_DIR_NAME, self.WEIGHTS_NEW_DIR_NAME)
        print(f"Done. [total frames: {total_frames}, mean reward: {mean_reward}]")

        self.register_training(total_frames, mean_reward)