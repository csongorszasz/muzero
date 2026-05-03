from . import atari, scaling, frozenlake

def get_network_classes(env_type: str):
    if env_type == "frozenlake":
        return frozenlake.Representation, frozenlake.Dynamics, frozenlake.Prediction
    elif env_type == "atari":
        return atari.Representation, atari.Dynamics, atari.Prediction
    else:
        raise ValueError(f"Unknown environment type: {env_type}")