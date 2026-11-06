"""Save a global exploration view without a display server."""

import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "maexp-matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "maexp-cache"))

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon


class GlobalRenderer:
    def __init__(self, config):
        self.config = dict(config)

    def render(self, scene, path):
        xmin, xmax, ymin, ymax = scene.bounds
        nx = max(1, round((xmax - xmin) / scene.resolution))
        ny = max(1, round((ymax - ymin) / scene.resolution))
        terrain = np.zeros((nx, ny), dtype=np.uint8)

        def paint(points, value):
            if len(points):
                offset = np.array([xmin + scene.resolution / 2, ymin + scene.resolution / 2])
                cells = np.rint((points[:, :2] - offset) / scene.resolution).astype(int)
                valid = (cells[:, 0] >= 0) & (cells[:, 0] < nx) & (cells[:, 1] >= 0) & (cells[:, 1] < ny)
                cells = cells[valid]
                terrain[cells[:, 0], cells[:, 1]] = value

        paint(scene.explored, 1)
        paint(scene.detected_obstacles, 2)
        colors = ["#ccd2db", "#edf7dd", "#263244"]
        figure = Figure(figsize=(self.config.get("width", 9.), self.config.get("height", 8.)),
                        dpi=self.config.get("dpi", 120), facecolor="white")
        FigureCanvasAgg(figure)
        axes = figure.add_subplot(111)
        axes.imshow(terrain.T, origin="lower", extent=scene.bounds, interpolation="nearest",
                    cmap=ListedColormap(colors), vmin=0, vmax=2)
        if self.config.get("show_ground_truth", False) and len(scene.obstacles):
            axes.scatter(scene.obstacles[:, 0], scene.obstacles[:, 1], s=1, color="#263244", alpha=.25)
        palette = ["#d94a44", "#287ac1", "#9865b5", "#dc8d20", "#159588", "#b15880"]
        handles = [Patch(color=color, label=label) for color, label in zip(colors, ["Unknown", "Explored free space", "Observed obstacle"])]
        if self.config.get('show_goals', True) and scene.global_paths:
            handles += [Line2D([0], [0], color='gray', linestyle=':', label='A* route'),
                        Line2D([0], [0], color='gray', marker='D', linestyle='', label='DWA waypoint')]
        arrow_length = max(scene.resolution, (xmax - xmin) / 55)
        for index, state in enumerate(scene.states):
            color = palette[index % len(palette)]
            center = scene.footprints[index].mean(axis=0)
            axes.add_patch(Polygon(scene.footprints[index], fill=False, edgecolor=color, linewidth=1.5))
            axes.scatter([center[0]], [center[1]], color=color, s=24, zorder=5)
            axes.arrow(center[0], center[1], arrow_length * np.cos(state[3]), arrow_length * np.sin(state[3]),
                       width=arrow_length / 12, head_width=arrow_length / 2, color=color, zorder=5,
                       length_includes_head=True)
            axes.annotate(str(index), center, xytext=(5, 5), textcoords="offset points", color=color, weight="bold")
            trail = scene.trajectories[index]
            if self.config.get("show_trajectories", True) and len(trail) > 1:
                axes.plot(trail[:, 0], trail[:, 1], color=color, linewidth=1.5, alpha=.85)
            if self.config.get("show_goals", True) and scene.goals is not None and np.isfinite(scene.goals[index]).all():
                goal = scene.goals[index]
                axes.scatter([goal[0]], [goal[1]], marker="*", s=100, color=color, zorder=4)
                axes.plot([center[0], goal[0]], [center[1], goal[1]], linestyle="--", color=color, alpha=.5)
            if self.config.get('show_goals', True) and scene.global_paths:
                path_points = scene.global_paths[index]
                if len(path_points):
                    axes.plot(path_points[:, 0], path_points[:, 1], linestyle=':', color=color, linewidth=2., alpha=.9)
                if scene.waypoints is not None and np.isfinite(scene.waypoints[index]).all():
                    waypoint = scene.waypoints[index]
                    axes.scatter([waypoint[0]], [waypoint[1]], marker='D', s=35, color=color, zorder=5)
            if scene.collisions[index]:
                axes.scatter([center[0]], [center[1]], marker="x", s=150, color="black", linewidths=2, zorder=6)
            handles.append(Patch(color=color, label="Agent {}".format(index)))
        axes.set_xlim(xmin, xmax)
        axes.set_ylim(ymin, ymax)
        axes.set_aspect("equal")
        axes.set_xlabel("World x (m)")
        axes.set_ylabel("World y (m)")
        truth = " | ground truth background" if self.config.get("show_ground_truth", False) else ""
        axes.set_title("{} | episode {} | physical step {} | decision {}\nt = {:.2f}s | coverage = {:.2%}{}".format(
            scene.map_name, scene.episode, scene.step, scene.decision_step, scene.elapsed, scene.coverage, truth))
        if scene.terminated:
            axes.text(.02, .98, "Finished: " + str(scene.termination_reason), transform=axes.transAxes,
                      va="top", bbox={"facecolor": "white", "alpha": .9}, color="#a12d28")
        axes.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.), fontsize=8)
        figure.subplots_adjust(left=.09, right=.76, bottom=.1, top=.9)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(str(path), dpi=figure.dpi)
        figure.clear()
