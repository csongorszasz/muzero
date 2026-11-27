from .simworld.simworld import SimWorld
from .abstractstatemanager.abstractstatemanager import AbstractStateManager
from .abstractstatemanager import scaling
from .mcts.mcts import Mcts
from .episode.episodebuffer import EpisodeBuffer, Episode
import jax 
import jax.numpy as jnp
import numpy as np
import json
import time
from .config import TrainingConfig
from tensorboardX import SummaryWriter
import os
from pathlib import Path
from collections import deque

class RlManager:
    """Reinforcement Learning Manager.
    
    Works almost exclusively with game states except when providing u-MCTS with a root abstract state.
    """

    def __init__(self, simworld: SimWorld, asm: AbstractStateManager):
        self.simworld = simworld
        self.asm = asm

    def _new_history(self, world=None):
        world = self.simworld if world is None else world
        state_history = [None] * (self.asm.look_back+1) # None = blank state
        action_history = [None] * (self.asm.look_back+1) # None = no-op
        state_history[-1] = world.cur_state
        return state_history, action_history

    def _push_history(self, state_history, action_history, next_state, action):
        # shift history to the left
        for j in range(self.asm.look_back):
            state_history[j] = state_history[j+1]
            action_history[j] = action_history[j+1]
        # save new (state, action_to_state) pair to history
        state_history[-1] = next_state
        action_history[-1] = action

    def search_batch(self, trees, histories, n_simulations: int, max_search_depth: int, discount: float, rngkey, add_noise: bool):
        """Runs one MCTS per game, for B games in lock-step, batching the network calls across games.

        Each tree is searched exactly as a single MCTS would be (lazy expansion: one dynamics + one prediction
        evaluation per simulation); only the network evaluations of the B trees are computed together.

        Args:
            trees: B Mcts instances
            histories: B (state_history, action_history) pairs of the real games
        Returns: list of B (policy from root visits, root value, search depths). With n_simulations == 0 the
            policy is the (noised, if add_noise) prior and the value is the predicted root value.
        """
        B = len(trees)
        hidden, prior, value = self.asm.initial_inference([h[0] for h in histories], [h[1] for h in histories])
        noise_key, rollout_key = jax.random.split(rngkey)
        noise = np.asarray(jax.random.dirichlet(noise_key, jnp.full(self.asm.action_space_size, 0.3), shape=(B,))) if add_noise else None
        for i, tree in enumerate(trees):
            tree.init_root(hidden[i])
            tree.expand_with(tree.root, hidden[i], None, prior[i])
            tree.root_predicted_value = float(value[i])  # prediction-network value of the root (for logging/analysis)
            if add_noise:
                tree.add_root_noise(noise[i], epsilon=0.25)
        if n_simulations == 0:
            return [(np.array([tree.proba[(tree.root.id, a)] for a in range(self.asm.action_space_size)]), float(value[i]), [])
                    for i, tree in enumerate(trees)]

        depths = [[] for _ in trees]
        for m in range(n_simulations):
            leaves, parent_hidden, actions = [], [], []
            for tree in trees:
                leaf, depth = tree.search_leaf()
                h, a = tree.pending_transition(leaf)
                leaves.append((leaf, depth))
                parent_hidden.append(h)
                actions.append(a)
            next_hidden, reward, policy, leaf_value = self.asm.recurrent_inference(np.stack(parent_hidden), actions)
            for i, tree in enumerate(trees):
                leaf, depth = leaves[i]
                tree.expand_with(leaf, next_hidden[i], reward[i], policy[i])
                rollout_depth = max_search_depth - depth
                if rollout_depth > 0:
                    rewards = tree.rollout(leaf, rollout_depth, self.asm.do_dynamics, self.asm.do_prediction,
                                           jax.random.fold_in(rollout_key, m * B + i))
                else:
                    rewards = deque([float(leaf_value[i])])
                tree.backprop(leaf, rewards, discount)
                depths[i].append(depth)
        out = []
        for i, tree in enumerate(trees):
            policy, root_value = tree.predict()
            out.append((np.asarray(policy), float(root_value), depths[i]))
        return out

    def search(self, mcts: Mcts, state_history, action_history, n_simulations: int, max_search_depth: int, discount: float, rngkey, add_noise: bool):
        """Single-game search (see search_batch)."""
        return self.search_batch([mcts], [(state_history, action_history)], n_simulations, max_search_depth, discount, rngkey, add_noise)[0]

    @staticmethod
    def select_action(policy, temperature: float, u: float) -> int:
        """Samples an action from the visit-count policy at the given temperature (0 = argmax), by inverse CDF
        with a uniform draw u in [0, 1)."""
        policy = np.asarray(policy, dtype=np.float64)
        if temperature == 0:
            return int(np.argmax(policy))
        p = policy ** (1.0 / temperature)
        cdf = np.cumsum(p / p.sum())
        return int(min(np.searchsorted(cdf, u, side="right"), len(p) - 1))

    @staticmethod
    def temperature_at(schedule, progress: float) -> float:
        if not schedule:
            return 1.0
        for until, temperature in schedule:
            if progress < until:
                return temperature
        return schedule[-1][1]

    def _eval_worlds(self, n):
        if not hasattr(self, "_eval_world_pool"):
            self._eval_world_pool = []
        while len(self._eval_world_pool) < n:
            w = self.simworld.clone(10_000 + len(self._eval_world_pool))
            w.eval_mode(no_human_render=True)
            self._eval_world_pool.append(w)
        return self._eval_world_pool[:n]

    def evaluate(self, episodes: int, n_simulations: int, max_steps: int, max_search_depth: int, discount: float, rngkey,
                 record: bool = False):
        """Greedy evaluation: same search without exploration noise, action = most visited root edge
        (argmax of the prior if n_simulations == 0). All episodes are played in parallel on separate world copies.

        Returns the list of episode returns (and, with record=True, per-episode trajectories:
        observations, actions, rewards, search values, search policies)."""
        worlds = self._eval_worlds(episodes)
        trees = [Mcts(self.asm.action_space_size) for _ in range(episodes)]
        histories, returns, steps = [], [0.0] * episodes, [0] * episodes
        trajectories = [dict(observations=[], actions=[], rewards=[], values=[], policies=[]) for _ in range(episodes)]
        for w in worlds:
            w.generate_initial_state()
            histories.append(self._new_history(w))
        active = [i for i in range(episodes) if not worlds[i].is_final()]
        k = 0
        while active:
            results = self.search_batch([trees[i] for i in active], [histories[i] for i in active], n_simulations,
                                        max_search_depth, discount, jax.random.fold_in(rngkey, k), add_noise=False)
            k += 1
            still = []
            for i, (policy, root_value, _) in zip(active, results):
                action = int(np.argmax(policy))
                obs = worlds[i].cur_state
                next_state, reward = worlds[i].step(action)
                self._push_history(*histories[i], next_state, action)
                returns[i] += float(reward)
                steps[i] += 1
                if record:
                    t = trajectories[i]
                    t["observations"].append(obs); t["actions"].append(action); t["rewards"].append(float(reward))
                    t["values"].append(root_value); t["policies"].append(policy)
                if not worlds[i].is_final() and steps[i] < max_steps:
                    still.append(i)
            active = still
        return (returns, trajectories) if record else returns

    def train(self, config: TrainingConfig, run_dir: Path, weights_old_dir_name: str, weights_new_dir_name: str):
        """Self-play + training loop. `n_envs` games are played in lock-step with batched searches."""
        n_episodes = config.episodes
        n_steps = config.episode_steps
        N = config.n_envs
        A = self.asm.action_space_size
        eval_searches = config.eval_searches if config.eval_searches is not None else config.mcts_searches

        rngkey = jax.random.key(config.seed)
        train_key, eval_key = jax.random.split(rngkey)

        self.asm.training_start(run_dir, weights_old_dir_name)
        self.simworld.train_mode()
        worlds = [self.simworld] + [self.simworld.clone(i) for i in range(1, N)]
        for w in worlds[1:]:
            w.train_mode()
        trees = [Mcts(A) for _ in range(N)]
        eb = EpisodeBuffer(capacity_steps=config.replay_capacity_steps)

        writer = SummaryWriter(log_dir=run_dir)
        metrics_file = open(Path(run_dir) / "metrics.jsonl", "a")
        counters = dict(frames=0, episodes=0, updates=0, steps_since_train=0, reward_sum=0.0, next_eval_frames=config.eval_every_frames)

        def progress():
            p = counters["episodes"] / n_episodes
            if config.max_frames:
                p = max(p, counters["frames"] / config.max_frames)
            return p

        def finished():
            return counters["episodes"] >= n_episodes or (config.max_frames is not None and counters["frames"] >= config.max_frames)
        t_start = time.time()

        def log(record):
            metrics_file.write(json.dumps(record) + "\n")
            metrics_file.flush()

        def run_eval():
            returns = self.evaluate(config.eval_episodes, eval_searches, n_steps, config.max_search_depth, config.discount,
                                    jax.random.fold_in(eval_key, counters["episodes"]))
            writer.add_scalar("eval/return", float(np.mean(returns)), counters["frames"])
            log({"type": "eval", "episode": counters["episodes"], "frames": counters["frames"], "searches": eval_searches,
                 "returns": returns, "mean": float(np.mean(returns)), "wall": time.time() - t_start})
            print(f"Evaluation after {counters['episodes']} episodes: mean return {np.mean(returns):.3f}")

        def run_training():
            if len(eb) == 0:
                return
            if config.updates_per_round > 1:
                # all updates of the round in one compiled call (same updates as the loop below; less overhead)
                batches = [self.sample_batch(eb, config.roll_ahead, config.td_steps, config.discount, config.batch_size, config.prioritized_sampling)
                           for _ in range(config.updates_per_round)]
                round_metrics = self.asm.train_steps(batches, config.roll_ahead)
            else:
                round_metrics = [self.train_step(eb, config.roll_ahead, config.td_steps, config.discount, config.batch_size, config.prioritized_sampling)]
            for metrics in round_metrics:
                counters["updates"] += 1
                for k, v in metrics.items():
                    writer.add_scalar(k, v, counters["frames"])
                log({"type": "train", "episode": counters["episodes"], "frames": counters["frames"], "update": counters["updates"], **metrics})
                if config.checkpoint_every_updates and counters["updates"] % config.checkpoint_every_updates == 0:
                    (Path(run_dir) / "checkpoints" / str(counters["updates"])).mkdir(parents=True, exist_ok=True)
                    self.asm.training_checkpoint(run_dir, f"checkpoints/{counters['updates']}")
                    log({"type": "checkpoint", "update": counters["updates"], "episode": counters["episodes"], "frames": counters["frames"]})
            self.asm.training_checkpoint(run_dir, weights_new_dir_name)

        games = [None] * N

        def reset_game(i):
            worlds[i].generate_initial_state()
            games[i] = dict(history=self._new_history(worlds[i]), episode=Episode(), ret=0.0, steps=0,
                            actions=[0] * A, depths=[], start=time.time())

        for i in range(N):
            reset_game(i)

        try:
            if config.eval_interval or config.eval_every_frames:
                run_eval()
            batch_step = 0
            while not finished():
                temperature = self.temperature_at(config.temperature_schedule, progress())
                key = jax.random.fold_in(train_key, batch_step)
                batch_step += 1
                search_key, action_key = jax.random.split(key)
                results = self.search_batch(trees, [g["history"] for g in games], config.mcts_searches, config.max_search_depth,
                                            config.discount, search_key, add_noise=True)
                u = np.asarray(jax.random.uniform(action_key, (N,)))
                for i, (policy, root_value, depths) in enumerate(results):
                    g = games[i]
                    action = self.select_action(policy, temperature, float(u[i]))
                    cur_state = worlds[i].cur_state
                    next_state, reward = worlds[i].step(action)
                    self._push_history(*g["history"], next_state, action)
                    g["episode"].append(cur_state, action, policy, root_value, reward)
                    g["ret"] += float(reward)
                    g["steps"] += 1
                    g["actions"][action] += 1
                    g["depths"].extend(depths)
                    counters["frames"] += 1
                    counters["steps_since_train"] += 1

                    if worlds[i].is_final() or g["steps"] >= n_steps:
                        eb.append(g["episode"])
                        counters["episodes"] += 1
                        counters["reward_sum"] += g["ret"]
                        ep = counters["episodes"]
                        writer.add_scalar("episode_reward", g["ret"], counters["frames"])
                        writer.add_scalar("mean_reward", counters["reward_sum"] / ep, counters["frames"])
                        writer.add_scalar("mean_episode_length(steps)", counters["frames"] / ep, counters["frames"])
                        for a in range(A):
                            writer.add_scalar(f"action_distribution/action_{a}", g["actions"][a] / g["steps"], counters["frames"])
                        log({"type": "episode", "episode": ep - 1, "frames": counters["frames"], "return": g["ret"],
                             "length": g["steps"], "temperature": temperature, "seconds": time.time() - g["start"],
                             "action_counts": g["actions"], "mean_depth": float(np.mean(g["depths"])) if g["depths"] else 0.0,
                             "wall": time.time() - t_start})
                        print(f"Episode {ep}/{n_episodes}: return {g['ret']:.2f}, {g['steps']} steps")
                        if not config.train_every_steps and ep % config.training_interval == 0:
                            run_training()
                        if config.eval_interval and ep % config.eval_interval == 0:
                            run_eval()
                        reset_game(i)
                        if finished():
                            break
                if config.train_every_steps and counters["steps_since_train"] >= config.train_every_steps:
                    counters["steps_since_train"] = 0
                    run_training()
                if config.eval_every_frames and counters["frames"] >= counters["next_eval_frames"]:
                    counters["next_eval_frames"] += config.eval_every_frames
                    run_eval()

            if (config.eval_interval and counters["episodes"] % config.eval_interval != 0) or config.eval_every_frames:
                run_eval()

        except KeyboardInterrupt:
            print("Training interrupted by user.")

        writer.close()
        metrics_file.close()
        self.asm.training_end(run_dir, weights_new_dir_name)

        mean_reward = counters["reward_sum"] / max(1, counters["episodes"])
        return counters["frames"], mean_reward

    def sample_batch(self, eb: EpisodeBuffer, roll_ahead: int, td_steps: int, discount: float, minibatch_size: int, prioritized_sampling: bool):
        """minibatch_size training samples, as lists per field (state_hist, action_hist, future_actions, policies, values, rewards)."""
        samples = [eb.sample_episode().sample_training_data(self.asm.look_back, roll_ahead, td_steps, discount, prioritized=prioritized_sampling)
                   for _ in range(minibatch_size)]
        return tuple(list(x) for x in zip(*samples))

    def train_step(self, eb: EpisodeBuffer, roll_ahead: int, td_steps: int, discount: float, minibatch_size: int, prioritized_sampling: bool):
        print(f"Training (one batched update, batch size {minibatch_size})")
        samples = [eb.sample_episode().sample_training_data(self.asm.look_back, roll_ahead, td_steps, discount, prioritized=prioritized_sampling)
                   for _ in range(minibatch_size)]
        state_hist, action_hist, future_actions, target_policies, target_values, target_rewards = (list(x) for x in zip(*samples))
        metrics = self.asm.train_step(state_hist, action_hist, future_actions, target_policies, target_values, target_rewards, roll_ahead, prioritized_sampling)
        return {k: float(v) for k, v in metrics.items()}

    def act(self, episodes: int, random_policy: bool, no_human_render: bool):
        """Runs the episode loop in evaluation mode."""
        self.simworld.eval_mode(no_human_render=no_human_render)
        
        mean_reward = 0
        
        
        for e in range(episodes):
            jax.debug.print("Starting episode nr. {e}", e=e)
            self.simworld.generate_initial_state()
            # fresh history every episode
            state_history = [None] * (self.asm.look_back+1) # None = blank state
            action_history = [None] * (self.asm.look_back+1) # None = no-op
            state_history[-1] = self.simworld.cur_state # init history with starting state
            # jax.debug.print("Initial state: {s}", s=self.simworld.cur_state.shape)
            total_episode_reward = 0
            total_steps = 0
            start_time = time.time()
            while not self.simworld.is_final():
                action = self.simworld.policy((state_history, action_history), random=random_policy, asm=self.asm)
                
                next_state, reward = self.simworld.step(action)
                print(f"Step [{total_steps+1}] | Action: {action} | Reward: {reward}")
                # shift history to the left
                for j in range(self.asm.look_back):
                    state_history[j] = state_history[j+1]
                    action_history[j] = action_history[j+1]
                # save new (state, action_to_state) pair to history
                state_history[-1] = next_state
                action_history[-1] = action

                total_episode_reward += reward
                total_steps += 1
            end_time = time.time()
            fps = total_steps / (end_time - start_time)
            mean_reward += total_episode_reward
            jax.debug.print("Episode ended.\nTotal reward: {tr}\nTotal steps: {ts}\nFPS: {fps:.2f}", tr=total_episode_reward, ts=total_steps, fps=fps)
        
        

        mean_reward /= episodes
        jax.debug.print("Mean reward over {episodes} episodes: {mean_reward}", episodes=episodes, mean_reward=mean_reward)

        