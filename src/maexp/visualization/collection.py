"""Inspect the saved world-grid input of every agent alongside separate truth."""

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from maexp.data.collection import load_sample, load_sample_metadata


def render_sample(sample_path, output):
    sample_path, output = Path(sample_path), Path(output)
    sample = load_sample(sample_path)
    metadata = load_sample_metadata(sample_path)
    inputs, truth = sample['input'], sample['GT']
    individual = int(sample['schema_version']) == 2
    # Display the first two stored channels as occupancy; poses are the third channel.
    maps = np.where(inputs[:, 1] != 0, 2, inputs[:, 0]) if individual else inputs
    count = len(inputs)
    figure = Figure(figsize=(4.2 * (count+1), 4.7), dpi=130)
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, count+1, squeeze=False)[0]
    cmap = ListedColormap(['#cdd2da', '#e9f3d3', '#253245'])
    norm = BoundaryNorm([-.5, .5, 1.5, 2.5], 3)
    origin, resolution = sample['origin'], float(sample['resolution'])
    extent = [origin[0], origin[0]+truth.shape[0]*resolution,
              origin[1], origin[1]+truth.shape[1]*resolution]
    colors = ['#d93a3a', '#2189c9', '#a268b7', '#d7a226']
    for index, (axis, grid) in enumerate(zip(axes, [*maps, truth])):
        axis.imshow(grid.T, origin='lower', extent=extent, cmap=cmap, norm=norm, interpolation='nearest')
        if index < count:
            if 'dynamic' in sample:
                dynamic = np.ma.masked_where(~sample['dynamic'][index].T, sample['dynamic'][index].T)
                axis.imshow(dynamic, origin='lower', extent=extent, cmap=ListedColormap(['#f0a14a']),
                            vmin=0, vmax=1, interpolation='nearest')
            if individual:
                for neighbor in np.flatnonzero(sample['communication_mask'][index]):
                    state = sample['states'][neighbor]
                    axis.scatter(state[0], state[1], color=colors[neighbor % len(colors)],
                                 s=18, alpha=.65, zorder=4)
            state = sample['states'][index]
            axis.scatter(state[0], state[1], color=colors[index % len(colors)], s=25, zorder=4)
            if sample['goal_valid'][index]:
                goal = sample['goals'][index]
                axis.scatter(goal[0], goal[1], marker='*', color=colors[index % len(colors)], s=70, zorder=4)
            axis.set_title('Agent {} input | target {}'.format(index, 'kept' if sample['training_mask'][index] else 'filtered'))
        else:
            axis.set_title('GT (free + boundary only)' if individual else 'GT (legacy filled obstacles)')
            for agent, state in enumerate(sample['states']):
                axis.scatter(state[0], state[1], color=colors[agent % len(colors)], s=25, zorder=4)
        axis.set_xlabel('World x (m)')
        axis.set_ylabel('World y (m)')
        axis.set_xlim(extent[:2])
        axis.set_ylim(extent[2:])
        axis.set_aspect('equal')
    history = 'individual history / 3 channels' if individual else 'legacy shared=' + metadata['sharing']
    step_label = str(int(sample['step']))
    if 'next_step' in sample:
        step_label += ' -> ' + str(int(sample['next_step']))
    figure.suptitle('{} / {} | step {} | {} | no crop or resize'.format(
        metadata['scene'], metadata['map_name'], step_label, history))
    figure.legend(handles=[Patch(color=color, label=label) for color, label in
                           zip(cmap.colors, ['Unknown / unspecified', 'Known free', 'Boundary' if individual else 'Obstacle'])],
                  loc='lower center', ncol=3)
    figure.tight_layout(rect=(0, .16, 1, .94))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(str(output))
    figure.clear()
    return output
