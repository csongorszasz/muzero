from .episode import Episode
import numpy as np

class EpisodeBuffer:
    """Keeps a record of episodic data."""
    
    def __init__(self):
        self._buffer = []

    def append(self, episode: Episode):
        self._buffer.append(episode)

    def sample_episode(self) -> Episode:
        """Returns a random episode."""
        idx = np.random.randint(0, len(self._buffer))
        return self._buffer[idx]
    
    def reset(self):
        self._buffer = []