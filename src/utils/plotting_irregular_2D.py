import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as tri
from mpl_toolkits.axes_grid1 import ImageGrid
from typing import List, Tuple

from src.utils.cmap import orange_cmap2


SOLUTION_MAP = "rainbow"
ERROR_MAP = orange_cmap2


class IrregularContourPlotter:
    def __init__(self, fontsize: int = 7, labelsize: int = 7, axes_pad: float = 0.5):
        self.fontsize = fontsize
        self.labelsize = labelsize
        self.axes_pad = axes_pad

    def draw_contourf_irregular_2D(
        self,
        tf: np.ndarray,
        xf: np.ndarray,
        yf: np.ndarray,
        data: List[np.ndarray],
        titles: List[str],
        nrows_ncols: Tuple[int, int],
        time_steps: List[int],
        xref: float = 1.0,
        yref: float = 1.0,
        model_dirname: str = "./",
        img_width: int = 10,
        img_height: int = 10,
        ticks: int = 3,
        npts: int = 200,
    ) -> None:
        """
        Draw 2D contour plots for irregular mesh results.
        Each row (u, v, p) has independent scaling for solutions and errors.
        Uses triangular interpolation for irregular grids.

        Parameters:
        -----------
        tf : np.ndarray
            Time array - can be 1D time vector or unused for static plots
        xf : np.ndarray
            X coordinates for irregular mesh points (1D array)
        yf : np.ndarray
            Y coordinates for irregular mesh points (1D array)
        data : List[np.ndarray]
            List of data arrays. Each can be:
            - 1D array (n_points,) for static data
            - 2D array (n_time, n_points) for time-dependent data
        time_steps : List[int]
            Time step indices to plot (for 2D data arrays)
        """

        # Convert to 1D arrays for irregular mesh
        x_points = np.asarray(xf)
        y_points = np.asarray(yf)

        for time_step in time_steps:
            filename = os.path.join(model_dirname, f"tricontourf_{time_step}.pdf")
            self._create_irregular_contour_plot(
                data=data,
                nrows_ncols=nrows_ncols,
                titles=titles,
                x_points=x_points,
                y_points=y_points,
                time_step=time_step,
                filename=filename,
                img_width=img_width,
                img_height=img_height,
                ticks=ticks,
                npts=npts,
            )

    def _create_irregular_contour_plot(
        self,
        data: List[np.ndarray],
        nrows_ncols: Tuple[int, int],
        titles: List[str],
        x_points: np.ndarray,
        y_points: np.ndarray,
        time_step: int,
        filename: str,
        img_width: int,
        img_height: int,
        ticks: int,
        npts: int,
    ) -> None:
        fig = plt.figure()
        grid = ImageGrid(
            fig,
            111,
            direction="row",
            nrows_ncols=nrows_ncols,
            label_mode="1",
            axes_pad=self.axes_pad,
            share_all=False,
            cbar_mode="each",
            cbar_location="right",
            cbar_size="5%",
            cbar_pad=0.02,
        )

        n_rows, n_cols = nrows_ncols
        plots_per_row = n_cols

        xi = np.linspace(x_points.min(), x_points.max(), npts)
        yi = np.linspace(y_points.min(), y_points.max(), npts)
        Xi, Yi = np.meshgrid(xi, yi)
        triang = tri.Triangulation(x_points, y_points)

        plot_params = []
        for row in range(n_rows):
            row_start = row * plots_per_row
            row_end = row_start + plots_per_row
            row_data = data[row_start:row_end]
            row_titles = titles[row_start:row_end]

            row_solutions = []
            row_errors = []
            for d, title in zip(row_data, row_titles):
                if d.ndim == 1:
                    d_slice = d
                elif d.ndim == 2:
                    if time_step < d.shape[0]:
                        d_slice = d[time_step, :]
                    else:
                        print(
                            f"Warning: time_step {time_step} >= data time dimension {d.shape[0]}"
                        )
                        d_slice = d[-1, :]
                else:
                    d_slice = d

                d_slice = np.asarray(d_slice)

                if len(d_slice) != len(x_points):
                    print(
                        f"Warning: data size {len(d_slice)} != mesh size {len(x_points)} for {title}"
                    )
                    if len(d_slice) > len(x_points):
                        d_slice = d_slice[: len(x_points)]
                    else:
                        d_slice = np.pad(
                            d_slice, (0, len(x_points) - len(d_slice)), "constant"
                        )

                if "error" in title.lower():
                    row_errors.append(d_slice)
                else:
                    row_solutions.append(d_slice)

            solution_min = min(np.min(d) for d in row_solutions) if row_solutions else 0
            solution_max = max(np.max(d) for d in row_solutions) if row_solutions else 0

            if row_errors:
                error_min = 0.0
                error_max = max(np.max(d) for d in row_errors)
            else:
                error_min = error_max = 0

            for i, (d, title) in enumerate(zip(row_data, row_titles)):
                if "error" in title.lower():
                    cmap = ERROR_MAP
                    vmin, vmax = error_min, error_max
                else:
                    cmap = SOLUTION_MAP
                    vmin, vmax = solution_min, solution_max

                if vmin == vmax == 0:
                    vmin += -1e-16
                    vmax += 1e-6

                plot_params.append(
                    {
                        "minmax": [vmin, vmax],
                        "kwargs": {
                            "levels": np.linspace(vmin, vmax, 50),
                            "cmap": cmap,
                            "vmin": vmin,
                            "vmax": vmax,
                        },
                    }
                )

        for idx, (ax, Z, params, title) in enumerate(
            zip(grid, data, plot_params, titles)
        ):
            ax.set_aspect("equal", adjustable="box")

            if Z.ndim == 1:
                z_slice = Z
            elif Z.ndim == 2:
                if time_step < Z.shape[0]:
                    z_slice = Z[time_step, :]
                else:
                    print(
                        f"Warning: time_step {time_step} >= data time dimension {Z.shape[0]}"
                    )
                    z_slice = Z[-1, :]  # Use last time step
            else:
                z_slice = Z

            z_slice = np.asarray(z_slice)

            try:
                interpolator = tri.LinearTriInterpolator(triang, z_slice)
                zi = interpolator(Xi, Yi)

                pcf = ax.contourf(Xi, Yi, zi, **params["kwargs"])

            except Exception as e:
                print(f"Interpolation failed for {title}, using scatter plot: {e}")

                min_len = min(len(x_points), len(y_points), len(z_slice))
                x_scatter = x_points[:min_len]
                y_scatter = y_points[:min_len]
                z_scatter = z_slice[:min_len]

                pcf = ax.scatter(
                    x_scatter,
                    y_scatter,
                    c=z_scatter,
                    cmap=params["kwargs"]["cmap"],
                    vmin=params["kwargs"]["vmin"],
                    vmax=params["kwargs"]["vmax"],
                    s=1,
                )

            cb = ax.cax.colorbar(
                pcf,
                ticks=np.linspace(params["minmax"][0], params["minmax"][1], ticks),
                format="%.1e",
            )
            cb.ax.tick_params(labelsize=self.labelsize)

            for spine in ax.spines.values():
                spine.set_visible(False)

            ax.set_title(title, fontsize=self.fontsize, pad=7)
            ax.set_xlim(x_points.min(), x_points.max())
            ax.set_ylim(y_points.min(), y_points.max())

            row = idx // plots_per_row
            col = idx % plots_per_row

            if row == n_rows - 1 and col == 0:
                ax.set_xticks(np.linspace(x_points.min(), x_points.max(), 3))
                ax.set_yticks(np.linspace(y_points.min(), y_points.max(), 4))
                ax.set_xticklabels(
                    [f"{x:.1f}" for x in np.linspace(x_points.min(), x_points.max(), 3)]
                )
                ax.set_yticklabels(
                    [f"{y:.1f}" for y in np.linspace(y_points.min(), y_points.max(), 4)]
                )
                ax.set_xlabel(r"$x_1$→", fontsize=self.fontsize)
                ax.set_ylabel(r"$x_2$→", fontsize=self.fontsize)
                ax.tick_params(axis="both", which="major", labelsize=self.labelsize)
            else:
                ax.set_xticks([])
                ax.set_yticks([])

        self._finalize_figure(fig, filename, img_width, img_height)

    def _finalize_figure(
        self,
        fig: plt.Figure,
        path: str,
        img_width: int,
        img_height: int,
    ) -> None:
        """Finalize figure with consistent styling"""
        fig.set_size_inches(img_width, img_height, True)
        plt.subplots_adjust(
            left=0.05,
            right=0.95,
            bottom=0.15,
            top=0.92,
            wspace=0.5,
        )
        plt.tight_layout()
        plt.savefig(
            path, dpi=300, bbox_inches="tight", facecolor="white", edgecolor="none"
        )
        plt.show()
        plt.close("all")

    def create_animation(
        self,
        tf: np.ndarray,
        xf: np.ndarray,
        yf: np.ndarray,
        data: List[np.ndarray],
        titles: List[str],
        nrows_ncols: Tuple[int, int],
        time_steps: List[int],
        model_dirname: str = "./",
        filename: str = "animation.gif",
        fps: int = 5,
        npts: int = 200,
    ) -> None:
        """Create animation for time-dependent irregular mesh data"""
        from matplotlib.animation import FuncAnimation

        fig = plt.figure(figsize=(12, 8))
        grid = ImageGrid(
            fig,
            111,
            direction="row",
            nrows_ncols=nrows_ncols,
            label_mode="1",
            axes_pad=self.axes_pad,
            share_all=False,
            cbar_mode="each",
            cbar_location="right",
            cbar_size="5%",
            cbar_pad=0.02,
        )

        x_points = xf
        y_points = yf
        triang = tri.Triangulation(x_points, y_points)

        xi = np.linspace(x_points.min(), x_points.max(), npts)
        yi = np.linspace(y_points.min(), y_points.max(), npts)
        Xi, Yi = np.meshgrid(xi, yi)

        def animate(frame):
            for ax in grid:
                ax.clear()

            for idx, (ax, Z, title) in enumerate(zip(grid, data, titles)):
                z_slice = Z[frame] if Z.ndim == 3 else Z
                if z_slice.ndim > 1:
                    z_slice = z_slice

                interpolator = tri.LinearTriInterpolator(triang, z_slice)
                zi = interpolator(Xi, Yi)

                pcf = ax.contourf(Xi, Yi, zi, levels=50, cmap=SOLUTION_MAP)
                ax.set_aspect("equal")
                ax.set_title(f"{title} (t={frame})", fontsize=self.fontsize)

        anim = FuncAnimation(fig, animate, frames=len(time_steps), interval=1000 // fps)
        anim.save(os.path.join(model_dirname, filename), writer="pillow", fps=fps)
        plt.close()
