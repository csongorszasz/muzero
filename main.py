import click
from src.simworld.simworld import SimWorld

@click.group()
def main():
    """An implementation of MuZero."""
    pass
    
@main.command()
@click.option("-s", "--simulator", type=click.Choice(SimWorld.registry.keys()), required=True)
def create(simulator):
    """Create a new, untrained MuZero instance."""
    pass

@main.command()
@click.option("-p", "--program", type=click.Path(exists=True, dir_okay=True), help="Path to a MuZero program configuration file.", required=True)
@click.option("-t", "--trainparams", help="Path to training parameters configuration file.", required=True)
def train(program, trainparams):
    """Train a MuZero."""
    pass

@main.command()
@click.option("-p", "--program", type=click.Path(exists=True, dir_okay=True), help="Path to a MuZero program configuration file.", required=True)
def play(program):
    """Let a MuZero play.
    
    A window of a game simulator pops up and the agent should play by itself.
    """
    pass

if __name__ == "__main__":
    main()