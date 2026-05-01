import click
from src.simworld.simworld import SimWorld
from src.rlmanager import RlManager
from pathlib import Path
from datetime import datetime
from src.program import Program
from src.config import TrainingConfig
import jax

# jax.config.update("jax_debug_nans", True)
# disable jit
# jax.config.update("jax_disable_jit", True)


@click.group()
def main():
    """An implementation of MuZero."""
    pass
    
@main.command()
@click.option("-s", "--simulator", type=click.Choice(SimWorld.registry.keys()), required=True)
def create(simulator):
    """Create a new, untrained MuZero instance."""
    programs_dir = Path("programs")
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    target_dir = programs_dir / f"{simulator.lower()}-{timestamp}"

    program = Program.create_default(simulator=simulator)
    program_path = program.setup_instance_directory(target_dir, training_config=TrainingConfig.default())

    click.echo(f"Created new program: {program_path}")
    
@main.command()
@click.option("-p", "--program", type=click.Path(exists=True, dir_okay=False), help="Path to a MuZero program configuration file.", required=True)
@click.option("-t", "--trainparams", type=click.Path(exists=True, dir_okay=False), help="Path to training configuration file.", required=True)
def train(program, trainparams):
    """Train a MuZero program."""
    program_path = Path(program)
    program_obj = Program.from_yaml(program_path)
    training_config = TrainingConfig.from_yaml(trainparams)
    run_dir = program_obj.create_training_run_snapshot(program_path.parent, training_config)

    # TODO: Finish wiring this to network and simulator runtime objects.
    click.echo("Loaded configs successfully.")
    click.echo(f"Simulator: {program_obj.config.metadata.simulator}")
    click.echo(f"Training config: {training_config.to_dict()}")
    click.echo(f"Training run snapshot created: {run_dir}")

    program_obj.train(training_config)

@main.command()
@click.option("-p", "--program", type=click.Path(exists=True, dir_okay=False), help="Path to a MuZero program configuration file.", required=True)
@click.option("-e", "--episodes", type=int, default=1, help="Number of episodes to play.")
@click.option("-r", "--random", is_flag=True, help="Whether to use a random policy instead of the trained policy.")
@click.option("-h", "--no-human-render", is_flag=True, help="Whether to disable human render mode (e.g.: simulator pop-up window).")
def play(program, episodes, random, no_human_render):
    """Let a MuZero play.
    
    A window of a game simulator pops up and the agent should play by itself.
    """
    program_obj = Program.from_yaml(program)
    click.echo(f"Loaded program for simulator: {program_obj.config.metadata.simulator}")
    program_obj.act(episodes=episodes, random_policy=random, no_human_render=no_human_render)

if __name__ == "__main__":
    main()