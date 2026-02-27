from gym.envs.registration import register


def _lazy_point_maze(**kwargs):
    """Lazy factory: imports pointmaze (and thus mujoco) only when point_maze env is used."""
    from .pointmaze import PointMazeWrapper, U_MAZE
    merged = {
        'maze_spec': U_MAZE,
        'reward_type': 'sparse',
        'reset_target': False,
        'ref_min_score': 23.85,
        'ref_max_score': 161.86,
        'dataset_url': 'http://rail.eecs.berkeley.edu/datasets/offline_rl/maze2d/maze2d-umaze-sparse-v1.hdf5',
    }
    merged.update(kwargs)
    return PointMazeWrapper(**merged)


register(
    id="pusht",
    entry_point="env.pusht.pusht_wrapper:PushTWrapper",
    max_episode_steps=300,
    reward_threshold=1.0,
)
register(
    id='point_maze',
    entry_point='env:_lazy_point_maze',
    max_episode_steps=300,
    reward_threshold=1.0,
)
register(
    id="wall",
    entry_point="env.wall.wall_env_wrapper:WallEnvWrapper",
    max_episode_steps=300,
    reward_threshold=1.0,
)

register(
    id="deformable_env",
    entry_point="env.deformable_env.FlexEnvWrapper:FlexEnvWrapper",
    max_episode_steps=300,
    reward_threshold=1.0,
)

register(
    id="libero",
    entry_point="env.libero.libero_wrapper:LiberoWrapper",
    max_episode_steps=1000,
    reward_threshold=1.0,
)