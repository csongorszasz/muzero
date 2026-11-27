from . import atari, scaling, frozenlake, minatar

def get_network_classes(env_type: str):
    if env_type == "frozenlake":
        return frozenlake.Representation, frozenlake.Dynamics, frozenlake.Prediction
    elif env_type == "atari":
        return atari.Representation, atari.Dynamics, atari.Prediction
    elif env_type == "minatar":
        return minatar.Representation, minatar.Dynamics, minatar.Prediction
    else:
        raise ValueError(f"Unknown environment type: {env_type}")