"""One reusable config per scene/policy with explicit comparison conditions."""
from pathlib import Path
import unittest

import yaml

CATALOG = Path(__file__).resolve().parents[1] / 'configs/evaluation'


class EvaluationCatalogTests(unittest.TestCase):
    def test_catalog_has_one_config_per_scene_and_policy(self):
        expected = {scene + '/' + policy + '.yaml'
                    for scene in ('maze', 'random3', 'outdoor')
                    for policy in ('voronoi', 'apf', 'rrt', 'vit_crossatt')}
        expected |= {'indoor/voronoi.yaml', 'indoor/vit_crossatt.yaml'}
        self.assertEqual({str(p.relative_to(CATALOG)) for p in CATALOG.rglob('*.yaml')}, expected)
        for relative in expected:
            data = yaml.safe_load((CATALOG / relative).read_text())
            self.assertEqual(data['environment']['scene'], Path(relative).parent.name)
            self.assertEqual(data['policy']['name'], Path(relative).stem)

    def test_every_policy_in_a_scene_shares_the_comparison_settings(self):
        for scene in ('maze', 'random3', 'indoor', 'outdoor'):
            paths = sorted((CATALOG / scene).glob('*.yaml'))
            self.assertGreaterEqual(len(paths), 2)
            protocols = []
            for path in paths:
                data = yaml.safe_load(path.read_text())
                protocols.append({key: data.get(key) for key in ('environment', 'agents', 'local_planner',
                                  'global_planner', 'evaluation', 'runtime', 'visualization')})
                protocols[-1]['seed'] = data['experiment']['seed']
                protocols[-1]['mode'] = data['experiment']['mode']
                protocols[-1]['timing'] = {key: data['policy']['params'][key]
                                          for key in ('reached_radius',)}
                expected_interval = (15 if data['policy']['name'] != 'vit_crossatt' else 20) if scene == 'maze' else (30 if scene == 'random3' else 20)
                self.assertEqual(data['policy']['params']['replan_interval'], expected_interval)
                self.assertEqual(data['agents']['sensor']['name'], 'raycast_2d')
                if data['policy']['name'] in ('voronoi', 'apf', 'rrt'):
                    self.assertIs(data['policy']['params']['async_replan'], False)
            for protocol in protocols[1:]:
                self.assertEqual(protocols[0], protocol, scene)

    def test_maze_random_budgets_and_planning_parameters_follow_original_platform(self):
        for scene, steps, interval, multi, cluster, expand in [
                ('maze', 600, 20, 4., 3., 20.), ('random3', 900, 30, 3., 10., 30.)]:
            for policy in ('voronoi', 'apf', 'rrt', 'vit_crossatt'):
                data = yaml.safe_load((CATALOG / scene / (policy + '.yaml')).read_text())
                self.assertEqual(data['experiment']['mode'], 'evaluate')
                self.assertEqual(data['environment']['max_steps'], steps)
                expected_interval = 15 if scene == 'maze' and policy != 'vit_crossatt' else interval
                self.assertEqual(data['policy']['params']['replan_interval'], expected_interval)
                self.assertEqual(data['local_planner']['params']['multi_para'], multi)
                self.assertEqual(data['local_planner']['params']['prediction_steps'], 3)
                self.assertEqual(data['global_planner']['name'], 'none')
                self.assertIsNone(data['evaluation']['max_episodes'])
                if policy == 'rrt':
                    self.assertEqual(data['policy']['params']['cluster_radius'], cluster)
                    self.assertEqual(data['policy']['params']['expand_distance'], expand)
                if policy == 'apf':
                    self.assertEqual(data['policy']['params']['clear_radius'], 0. if scene == 'maze' else 10.)
