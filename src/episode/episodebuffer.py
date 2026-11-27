from .episode import Episode
import numpy as np

class EpisodeBuffer:
    """Keeps a record of episodic data."""
    
    def __init__(self, capacity_steps: int | None = None):
        """capacity_steps: drop the oldest episodes once the buffer holds more steps than this (None = unbounded)."""
        self._buffer = []
        self.capacity_steps = capacity_steps
        self.n_steps = 0

    def __len__(self):
        return len(self._buffer)

    def append(self, episode: Episode):
        self._buffer.append(episode)
        self.n_steps += episode.length
        while self.capacity_steps is not None and self.n_steps > self.capacity_steps and len(self._buffer) > 1:
            self.n_steps -= self._buffer.pop(0).length

    def sample_episode(self) -> Episode:
        """Returns a random episode."""
        idx = np.random.randint(0, len(self._buffer))
        return self._buffer[idx]
    
    def reset(self):
        self._buffer = []
        self.n_steps = 0