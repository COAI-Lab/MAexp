"""Build decision implementations without giving them privileged world state."""

from maexp.policies.scripted import ScriptedPolicy


def build_policy(config, agent_count, seed, vehicle_spec=None, map_geometry=None):
    if config['name'] == 'scripted':
        return ScriptedPolicy(config, agent_count)
    if config['name'] == 'voronoi':
        from maexp.policies.planning.voronoi import VoronoiPolicy
        return VoronoiPolicy(config, agent_count, seed)
    if config['name'] == 'apf':
        from maexp.policies.planning.apf import APFPolicy
        return APFPolicy(config, agent_count, seed)
    if config['name'] == 'rrt':
        from maexp.policies.planning.rrt import RRTPolicy
        return RRTPolicy(config, agent_count, seed)
    if config['name'] == 'vit_crossatt':
        from maexp.policies.learned.vit_crossatt import ViTCrossAttPolicy
        return ViTCrossAttPolicy(config, agent_count, seed, vehicle_spec, map_geometry)
    raise ValueError('Unknown policy: ' + config['name'])
