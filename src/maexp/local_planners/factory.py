"""Select local controls consistently for simulation and RL."""


def build_local_planner(config, spec, agent_count, dt, max_acceleration,
                        max_steering, collision_threshold, use_body):
    name = config['name']
    if name == 'none':
        return None
    if name == 'dwa':
        from maexp.local_planners.dwa import DWAPlanner
        planner = DWAPlanner
    else:
        raise ValueError('Unknown local planner: ' + str(name))
    return planner(config, spec, agent_count, dt, max_acceleration,
                   max_steering, collision_threshold, use_body)
