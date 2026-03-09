from .episode import Episode
import numpy as np

class EpisodeBuffer:
    """Keeps track of episodic data that is then used to train the composite neural network."""
    
    def __init__(self):
        self._buffer = []

    def append(self, episode: Episode):
        self._buffer.append(episode)

    def sample_chunks(self, n=1):
        """Returns list of elements like: a random chunk of a random episode in the form of a tuple (state, action, policy, value, reward)."""
        chunks = []
        for _ in range(n):
            idx = np.random.randint(0, len(self._buffer))
            episode = self._buffer[idx]
            chunk = episode.sample_chunk()
            chunks.append(chunk)
