import os.path
import pickle
from collections import OrderedDict

import fire
import numpy as np

# import cudf.pandas

# cudf.pandas.install()/
import pandas as pd
import scipy
import seaborn as sns
import torch
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
from tabulate import tabulate
from tqdm import tqdm

from constants import (
    PLOT_MODELS,
    FIGURES_DIR,
    DATASET2PLOTTYPE,
    MODEL_CLS_DIR,
    VSS_MODELS,
    CLASSES16_IDX,
)
from output import OutputHandler
from utils_ import (
    seed_everything,
    show_values_onbarplot,
    show_values_inbarplot,
    create_seq_color_palette,
    getLowerTriangularIndices,
    error_consistency,
    get_representations,
)


class Main(object):
    """Do all automatically generating command line interface using Python Fire."""

    def __init__(
        self,
        datasets: list[str] = [
            "hval/camera_distance",
            "hval/hdri_change",
            "hval/object_rotationX",
            "hval/object_rotationY",
            "hval/object_rotationZ",
        ],
        seed: int = 1337,
    ):
        self.datasets = datasets

        self.seed = seed

        seed_everything(self.seed)
        self.outputhandler = OutputHandler()

        self.axes = [45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]

    def get_baseline(self, model_name: str = None, dataset: str = None, **kwargs):
        return self.outputhandler.query(
            **{
                "augmentation": "hval/object_rotationX" if dataset is None else dataset,
                "model_name": (
                    list(self.models.keys()) if model_name is None else model_name
                ),
                **kwargs,
            }
        )

    def _get_participants_sem_mean(self, df):
        d = df.groupby(["participantID"])["correctness"].mean() * 100
        return d.mean(), d.sem()

    def figure1_all(self, models=VSS_MODELS):
        self.models = models
        self.outputhandler.load_all_csvs(self.models)
        baseline_mean, baseline_sem_ = self._get_participants_sem_mean(
            self.get_baseline(x=360.0, y=0.0, z=0.0)
        )

        baseline = (
            self.get_baseline(x=360.0, y=0.0, z=0.0)
            .groupby("model_name")["correctness"]
            .mean()
            * 100
        )

        baseline_sem = (
            self.get_baseline(x=360.0, y=0.0, z=0.0)
            .groupby("model_name")["correctness"]
            .sem()
            * 100
        )

        results = (
            self.outputhandler.query(
                **{
                    "augmentation": self.datasets,
                    "model_name": list(self.models.keys()),
                    "x": [45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0],
                    "y": 0.0,
                    "z": 0.0,
                }
            )
            .groupby("model_name")["correctness"]
            .mean()
            * 100
        )

        results_sem = (
            self.outputhandler.query(
                **{
                    "augmentation": self.datasets,
                    "model_name": list(self.models.keys()),
                    "x": [45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0],
                    "y": 0.0,
                    "z": 0.0,
                }
            )
            .groupby("model_name")["correctness"]
            .sem()
            * 100
        )

        results_mean, results_sem_ = self._get_participants_sem_mean(
            self.outputhandler.query(
                **{
                    "augmentation": self.datasets,
                    "model_name": list(self.models.keys()),
                    "x": [45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0],
                    "y": 0.0,
                    "z": 0.0,
                }
            )
        )

        results = results.sort_values()
        results.participants = results_mean
        baseline = baseline[results.keys()]
        baseline.participants = baseline_mean
        results_sem = results_sem[results.keys()]
        results_sem.participants = results_sem_
        baseline_sem = baseline_sem[results.keys()]
        baseline_sem.participants = baseline_sem_

        model_names = []
        for model in list(results.keys()):
            model_names.append(
                VSS_MODELS[model]["name"]
                if "participants" in model
                else VSS_MODELS[model]["name"]
                + f' {VSS_MODELS[model]["dataset_size"]}M'
            )

        sns.set(font_scale=1)
        plt.figure(figsize=(12, 6), dpi=300)
        sns.set_style(
            "whitegrid",
            rc={"ytick.left": True, "axes.grid": True},
        )
        ax2 = sns.barplot(
            x=model_names,
            y=list(baseline.values),
            errorbar=None,
            order=model_names,
            palette=[
                "lightcoral" if "participants" == x else "grey"
                for x in list(results.keys())
            ],
        )

        for _, s in ax2.spines.items():
            s.set_color("black")

        x_coords = [p.get_x() + 0.5 * p.get_width() for p in ax2.patches]
        y_coords = [p.get_height() for p in ax2.patches]
        ax2.errorbar(x=x_coords, y=y_coords, yerr=list(baseline_sem), fmt="none", c="k")
        ax1 = sns.barplot(
            x=model_names,
            y=list(results.values),
            palette=[
                "red" if "participants" == x else "black" for x in list(results.keys())
            ],
            errorbar=None,
            order=model_names,
        )

        for _, s in ax1.spines.items():
            s.set_color("black")
        x_coords = [p.get_x() + 0.5 * p.get_width() for p in ax1.patches][66:]
        y_coords = [p.get_height() for p in ax1.patches][66:]
        ax1.errorbar(x=x_coords, y=y_coords, yerr=list(results_sem), fmt="none", c="k")
        ax1.axhline(y=(1 / 16) * 100, linestyle="--", color="silver")
        ax1.axhline(y=100, linestyle="--", color="silver")

        sns.despine(ax=ax1)
        sns.despine(ax=ax2)
        plt.xticks(rotation=90, ha="right")
        plt.xlabel("Models")
        plt.ylabel("Accuracy\n[16-way categorization]")
        plt.tight_layout()
        figure_dir = FIGURES_DIR.joinpath("summary_barplot")
        figure_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(figure_dir.joinpath("results_summary.png"), dpi=300)
        print(f"Figure saved to {figure_dir.joinpath('results_summary.png')}")

    def figure1_architecture(
        self,
        models=[
            "convnext_small",
            "convnext_base",
            "convnext_large",
            "deit3_small_patch16_224",
            "deit3_base_patch16_224",
            "deit3_large_patch16_224",
            "convit_small",
            "convit_base",
            "participants",
        ],
        colors=["Blues", "Greens", "Oranges", "Reds", [90, 39, 41], "Purples"],
    ):
        self.models = {model: VSS_MODELS[model] for model in models}
        self.outputhandler.load_all_csvs(models)
        baseline_mean, baseline_sem_ = self._get_participants_sem_mean(
            self.get_baseline(x=360.0, y=0.0, z=0.0)
        )

        baseline = (
            self.get_baseline(x=360.0, y=0.0, z=0.0)
            .groupby("model_name")["correctness"]
            .mean()
            * 100
        )

        baseline_sem = (
            self.get_baseline(x=360.0, y=0.0, z=0.0)
            .groupby("model_name")["correctness"]
            .sem()
            * 100
        )

        results = (
            self.outputhandler.query(
                **{
                    "augmentation": self.datasets,
                    "model_name": list(self.models.keys()),
                    "x": [45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0],
                    "y": 0.0,
                    "z": 0.0,
                }
            )
            .groupby("model_name")["correctness"]
            .mean()
            * 100
        )

        results_sem = (
            self.outputhandler.query(
                **{
                    "augmentation": self.datasets,
                    "model_name": list(self.models.keys()),
                    "x": [45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0],
                    "y": 0.0,
                    "z": 0.0,
                }
            )
            .groupby("model_name")["correctness"]
            .sem()
            * 100
        )

        results_mean, results_sem_ = self._get_participants_sem_mean(
            self.outputhandler.query(
                **{
                    "augmentation": self.datasets,
                    "model_name": list(self.models.keys()),
                    "x": [45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0],
                    "y": 0.0,
                    "z": 0.0,
                }
            )
        )

        results = results.sort_values()
        results.participants = results_mean
        baseline = baseline[results.keys()]
        baseline.participants = baseline_mean
        results_sem = results_sem[results.keys()]
        results_sem.participants = results_sem_
        baseline_sem = baseline_sem[results.keys()]
        baseline_sem.participants = baseline_sem_

        model_base_map = OrderedDict()
        for model in models:
            k = VSS_MODELS[model]["base"]
            if k in model_base_map:
                model_base_map[k].append(model)
            else:
                model_base_map[k] = [model]

        palette = OrderedDict()
        for j, (k, v) in enumerate(model_base_map.items()):
            if isinstance(colors[j], list):
                p = list(
                    create_seq_color_palette(
                        colors[j][0], colors[j][1], colors[j][2], len(v) + 1
                    )
                )
            else:
                if len(v) > 1:
                    for i, model in enumerate(v):
                        p = list(sns.color_palette(colors[j], len(v) + 1))
                else:
                    p = list(sns.color_palette(colors[j], len(v) + 3))

            if len(v) > 1:
                for i, model in enumerate(v):
                    palette[model] = p[i]
            else:
                palette[v[-1]] = p[-1]

        results = results.sort_values()

        model_names = []
        for model in list(results.keys()):
            model_names.append(self.models[model]["name"])

        sns.set(font_scale=1.75)
        plt.figure(figsize=(12, 6), dpi=300)
        sns.set_style("white")
        ax2 = sns.barplot(
            x=list(results.keys()),
            y=list(baseline.values),
            errorbar=None,
            order=list(results.keys()),
            palette=["lightgrey" for x in list(results.keys())],
        )

        
        x_coords = [p.get_x() + 0.5 * p.get_width() for p in ax2.patches]
        y_coords = [p.get_height() for p in ax2.patches]
        ax2.errorbar(x=x_coords, y=y_coords, yerr=list(baseline_sem), fmt="none", c="k")
        ax1 = sns.barplot(
            x=list(results.keys()),
            y=list(results.values),
            palette=palette,
            errorbar=None,
            order=list(results.keys()),
        )
        x_coords = [p.get_x() + 0.5 * p.get_width() for p in ax1.patches][
            len(model_names) :
        ]
        y_coords = [p.get_height() for p in ax1.patches][len(model_names) :]
        ax1.errorbar(x=x_coords, y=y_coords, yerr=list(results_sem), fmt="none", c="k")

        sns.despine(ax=ax1)
        sns.despine(ax=ax2)

        ax1.set_xticklabels([])

        legend_elements = []
        for model in palette.keys():
            ll = VSS_MODELS[model]["base"] + f' {VSS_MODELS[model]["size"]}'
            legend_elements.append(
                Patch(
                    facecolor=palette[model],
                    label=VSS_MODELS[model]["name"] if "participants" == model else ll,
                )
            )

        lgd = plt.legend(
            title=None,
            ncol=3,
            loc="lower center",
            bbox_to_anchor=(0.5, 1),
            handles=legend_elements,
            frameon=False,
        )

        plt.xticks(rotation=90, ha="right")
        plt.xlabel("Models")
        plt.ylabel("Accuracy\n[16-way categorization]")
        plt.tight_layout()
        figure_dir = FIGURES_DIR.joinpath("summary_barplot")
        figure_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(
            figure_dir.joinpath("results_summary_architecture.png"),
            dpi=300,
            bbox_extra_artists=(lgd,),
            bbox_inches="tight",
        )
        print(
            f"Figure saved to {figure_dir.joinpath('results_summary_architecture.png')}"
        )

    def figure1_visual(
        self,
        models=[
            "participants",
            "deit3_small_patch16_224",
            "deit3_small_patch16_224_in21ft1k",
            "deit3_base_patch16_224",
            "deit3_base_patch16_224_in21ft1k",
            "deit3_large_patch16_224",
            "deit3_large_patch16_224_in21ft1k",
        ],
    ):
        self.models = {model: VSS_MODELS[model] for model in models}
        self.outputhandler.load_all_csvs(models)
        baseline_mean, baseline_sem_ = self._get_participants_sem_mean(
            self.get_baseline(x=360.0, y=0.0, z=0.0)
        )

        baseline = (
            self.get_baseline(x=360.0, y=0.0, z=0.0)
            .groupby("model_name")["correctness"]
            .mean()
            * 100
        )

        baseline_sem = (
            self.get_baseline(x=360.0, y=0.0, z=0.0)
            .groupby("model_name")["correctness"]
            .sem()
            * 100
        )

        results = (
            self.outputhandler.query(
                **{
                    "augmentation": self.datasets,
                    "model_name": list(self.models.keys()),
                    "x": [45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0],
                    "y": 0.0,
                    "z": 0.0,
                }
            )
            .groupby("model_name")["correctness"]
            .mean()
            * 100
        )

        results_sem = (
            self.outputhandler.query(
                **{
                    "augmentation": self.datasets,
                    "model_name": list(self.models.keys()),
                    "x": [45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0],
                    "y": 0.0,
                    "z": 0.0,
                }
            )
            .groupby("model_name")["correctness"]
            .sem()
            * 100
        )

        results_mean, results_sem_ = self._get_participants_sem_mean(
            self.outputhandler.query(
                **{
                    "augmentation": self.datasets,
                    "model_name": list(self.models.keys()),
                    "x": [45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0],
                    "y": 0.0,
                    "z": 0.0,
                }
            )
        )

        results = results.sort_values()
        results.participants = results_mean
        baseline = baseline[results.keys()]
        baseline.participants = baseline_mean
        results_sem = results_sem[results.keys()]
        results_sem.participants = results_sem_
        baseline_sem = baseline_sem[results.keys()]
        baseline_sem.participants = baseline_sem_

        p = plt.cm.Set1(range(len(models)))
        p = np.delete(p, 3, 0)
        p_ = plt.cm.Pastel1(range(len(models)))
        p_ = np.delete(p_, 3, 0)
        palette = OrderedDict()
        j = 0
        k = 1
        for i, model in enumerate(models):
            if i == 0:
                palette[model] = p[j]
                j += 1
                continue
            if k % 2 == 0:
                palette[model] = p[j]
                k = 1
                j += 1
            else:
                palette[model] = p_[j]
                k += 1

        results = results.sort_values()

        sns.set(font_scale=1.75)
        plt.figure(figsize=(12, 6), dpi=300)
        sns.set_style("white")
        ax2 = sns.barplot(
            x=list(results.keys()),
            y=list(baseline.values),
            errorbar=None,
            order=list(results.keys()),
            palette=["lightgrey" for x in list(results.keys())],
        )
        x_coords = [p.get_x() + 0.5 * p.get_width() for p in ax2.patches]
        y_coords = [p.get_height() for p in ax2.patches]
        ax2.errorbar(x=x_coords, y=y_coords, yerr=list(baseline_sem), fmt="none", c="k")
        ax1 = sns.barplot(
            x=list(results.keys()),
            y=list(results.values),
            palette=palette,
            errorbar=None,
            order=list(results.keys()),
        )
        x_coords = [p.get_x() + 0.5 * p.get_width() for p in ax1.patches][len(models) :]
        y_coords = [p.get_height() for p in ax1.patches][len(models) :]
        ax1.errorbar(x=x_coords, y=y_coords, yerr=list(results_sem), fmt="none", c="k")

        sns.despine(ax=ax1)
        sns.despine(ax=ax2)

        model_names = []
        for model in list(results.keys()):
            ll = (
                VSS_MODELS[model]["base"]
                + f' {VSS_MODELS[model]["size"]}'
                + f' {VSS_MODELS[model]["dataset_size"]}M'
            )
            model_names.append(
                VSS_MODELS[model]["name"] if "participants" == model else ll
            )
        ax1.set_xticklabels([])

        legend_elements = []
        for model in palette.keys():
            legend_elements.append(
                Patch(
                    facecolor=palette[model],
                    label=(
                        VSS_MODELS[model]["name"]
                        if "participants" in model
                        else VSS_MODELS[model]["base"]
                        + f' {VSS_MODELS[model]["size"]}'
                        + f' {VSS_MODELS[model]["dataset_size"]}M'
                    ),
                )
            )

        lgd = plt.legend(
            title=None,
            ncol=3,
            loc="lower center",
            bbox_to_anchor=(0.5, 1),
            handles=legend_elements,
            frameon=False,
        )

        plt.xticks(rotation=90, ha="right")
        plt.xlabel("Models")
        plt.ylabel("Accuracy\n[16-way categorization]")
        plt.tight_layout()
        figure_dir = FIGURES_DIR.joinpath("summary_barplot")
        figure_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(
            figure_dir.joinpath("results_summary_visual.png"),
            dpi=300,
            bbox_extra_artists=(lgd,),
            bbox_inches="tight",
        )
        print(f"Figure saved to {figure_dir.joinpath('barplot_visual.png')}")

    def figure1_objective(
        self,
        models=[
            "vit_base_patch16_224",
            "deit3_base_patch16_224",
            "beit_base_patch16_224",
            "beitv2_base_patch16_224",
            "MoCoV3_vitB",
            "dino_vit_base_patch16_224",
            "participants",
        ],
        colors=["Greens", "Oranges", "Blues", "Reds", [90, 39, 41], "Purples"],
    ):
        self.models = {model: VSS_MODELS[model] for model in models}
        self.outputhandler.load_all_csvs(models)
        baseline_ = self.get_baseline(x=360.0, y=0.0, z=0.0)

        baseline_["learning_objective"] = "supervised"
        for i, row in baseline_.iterrows():
            baseline_.at[i, "learning_objective"] = VSS_MODELS[row.model_name][
                "learning_objective"
            ]

        baseline = baseline_.groupby("learning_objective")["correctness"].mean() * 100
        baseline_sem = (
            baseline_.groupby("learning_objective")["correctness"].sem() * 100
        )

        results_ = self.outputhandler.query(
            **{
                "augmentation": self.datasets,
                "model_name": list(self.models.keys()),
                "x": [45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0],
                "y": 0.0,
                "z": 0.0,
            }
        )

        results_["learning_objective"] = "supervised"
        for i, row in results_.iterrows():
            results_.at[i, "learning_objective"] = VSS_MODELS[row.model_name][
                "learning_objective"
            ]

        results = results_.groupby("learning_objective")["correctness"].mean() * 100
        results_sem = results_.groupby("learning_objective")["correctness"].sem() * 100

        model_base_map = OrderedDict()
        for model in models:
            k = VSS_MODELS[model]["learning_objective"]
            if k in model_base_map:
                model_base_map[k].append(model)
            else:
                model_base_map[k] = [model]

        palette = OrderedDict()
        for j, model in enumerate(model_base_map.keys()):
            p = list(sns.color_palette(colors[j], 3))
            palette[model] = p[-1]

        results = results.sort_values()

        sns.set(font_scale=1)
        plt.figure(figsize=(12, 6), dpi=300)
        sns.set_style("white")
        ax2 = sns.barplot(
            x=list(results.keys()),
            y=list(baseline.values),
            errorbar=None,
            order=list(results.keys()),
            palette=["lightgrey" for x in list(results.keys())],
        )
        x_coords = [p.get_x() + 0.5 * p.get_width() for p in ax2.patches]
        y_coords = [p.get_height() for p in ax2.patches]
        ax2.errorbar(x=x_coords, y=y_coords, yerr=list(baseline_sem), fmt="none", c="k")
        ax1 = sns.barplot(
            x=list(results.keys()),
            y=list(results.values),
            palette=palette,
            errorbar=None,
            order=list(results.keys()),
        )
        x_coords = [p.get_x() + 0.5 * p.get_width() for p in ax1.patches][
            len(ax1.patches) // 2 :
        ]
        y_coords = [p.get_height() for p in ax1.patches][len(ax1.patches) // 2 :]
        ax1.errorbar(x=x_coords, y=y_coords, yerr=list(results_sem), fmt="none", c="k")

        legend_elements = []
        for i, model in enumerate(palette.keys()):
            legend_elements.append(Patch(facecolor=palette[model], label=model.title()))

        lgd = plt.legend(
            title=None,
            ncol=4,
            loc="lower center",
            bbox_to_anchor=(0.5, 1),
            handles=legend_elements,
            frameon=False,
        )

        ax1.set_xticklabels([])
        sns.despine(ax=ax1)
        sns.despine(ax=ax2)
        plt.xticks(rotation=90, ha="right")
        plt.xlabel("Learning Objective")
        plt.ylabel("Accuracy\n[16-way categorization]")
        plt.tight_layout()
        figure_dir = FIGURES_DIR.joinpath("summary_barplot")
        figure_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(
            figure_dir.joinpath("results_summary_objective.png"),
            dpi=300,
            bbox_extra_artists=(lgd,),
            bbox_inches="tight",
        )
        print(f"Figure saved to {figure_dir.joinpath('barplot_objective.png')}")

    def figure3_class_category(self):
        self.models = VSS_MODELS

    def figure2_models(self):
        self.models = VSS_MODELS
        del self.models["participants"]
        self.outputhandler.load_all_csvs(self.models)
        baseline = (
            self.get_baseline(x=360.0, y=0.0, z=0.0)
            .groupby("model_name")["correctness"]
            .mean()
        )

        results = []
        for dataset in tqdm(self.datasets):
            if "object_rotation" in dataset:
                r = (
                    self.outputhandler.query(
                        **{
                            "augmentation": dataset,
                            "model_name": list(PLOT_MODELS.keys()),
                        }
                    )
                    .groupby("model_name")["correctness"]
                    .mean()
                    * 100
                )
                results.append(
                    [
                        dataset,
                        r.mean(),
                        r.sem(),
                    ]
                )
            else:
                r = (
                    self.outputhandler.query(
                        **{
                            "augmentation": dataset,
                            "model_name": list(PLOT_MODELS.keys()),
                        }
                    )
                    .groupby("model_name")["correctness"]
                    .mean()
                    * 100
                )
                results.append(
                    [
                        dataset,
                        r.mean(),
                        r.sem(),
                    ]
                )

        figure_dir = FIGURES_DIR.joinpath("min_max")
        figure_dir.mkdir(parents=True, exist_ok=True)
        results = sorted(results, key=lambda l: l[1], reverse=True)
        rr = [
            (
                r[0].replace("hval/", "").replace("_", " ").title()
                if "camera" not in r[0]
                else "Object Scale"
            )
            for r in results
        ]
        rr = ["Background Change" if "Hdri" in r else r for r in rr]
        rr = [
            f"Object Rotation {r[-1].title()}" if "Object Rotation" in r else r
            for r in rr
        ]
        sns.set(font_scale=1.5)
        plt.figure(figsize=(12, 6), dpi=300)
        sns.set_style("white")
        ax = sns.barplot(
            x=rr,
            y=[r[1] for r in results],
            facecolor="silver",
        )
        ax.errorbar(
            x=rr,
            y=[r[1] for r in results],
            yerr=[r[2] for r in results],
            color="black",
            ls="",
        )
        sns.despine(ax=ax)
        max_val = 100

        main_order = rr
        main_orderc = [
            r[0].replace("hval/", "").replace("_", " ").title() for r in results
        ]
        plt.ylim(0, max_val)
        # plt.title(f'All Categories')
        plt.xlabel("Transformation")
        plt.ylabel("Accuracy\n[16-way categorization]")
        plt.axhline(y=baseline.mean() * 100, linestyle="--", color="gray")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(figure_dir.joinpath("results_allaug.png"), dpi=300)
        print(f"Figure saved to {figure_dir}")

        results = self.outputhandler.query(
            **{
                "model_name": list(PLOT_MODELS.keys()),
                "augmentation": self.datasets,
            }
        )

        results["image_class"] = results["image_class"].astype(int)
        results = results.groupby("image_class")["correctness"].mean().sort_values()
        lowest_class = results.keys()[0]
        highest_class = results.keys()[-1]

        plt.figure()

        self.outputhandler._model_csv = self.outputhandler.query(
            **{
                "augmentation": self.datasets,
                "model_name": list(PLOT_MODELS.keys()),
            }
        )

        self.outputhandler._model_csv["image_class"] = self.outputhandler._model_csv[
            "image_class"
        ].astype(int)
        print("done conv")
        baseline = (
            self.get_baseline(image_class=lowest_class, x=360.0, y=0.0, z=0.0)
            .groupby("model_name")["correctness"]
            .mean()
        )

        results = []
        for dataset in tqdm(self.datasets):
            if "object_rotation" in dataset:
                r = (
                    self.outputhandler.query(
                        **{
                            "image_class": lowest_class,
                            "augmentation": dataset,
                            "model_name": list(PLOT_MODELS.keys()),
                        }
                    )
                    .groupby("model_name")["correctness"]
                    .mean()
                    * 100
                )
                results.append(
                    [
                        dataset,
                        r.mean(),
                        r.sem(),
                    ]
                )
            else:
                r = (
                    self.outputhandler.query(
                        **{
                            "image_class": lowest_class,
                            "augmentation": dataset,
                            "model_name": list(PLOT_MODELS.keys()),
                        }
                    )
                    .groupby("model_name")["correctness"]
                    .mean()
                    * 100
                )
                results.append(
                    [
                        dataset,
                        r.mean(),
                        r.sem(),
                    ]
                )

        figure_dir.mkdir(parents=True, exist_ok=True)
        results = sorted(results, key=lambda l: l[1], reverse=True)
        rr = [
            (
                r[0].replace("hval/", "").replace("_", " ").title()
                if "camera" not in r[0]
                else "Object Scale"
            )
            for r in results
        ]
        rr = ["Background Change" if "Hdri" in r else r for r in rr]
        rr = [
            f"Object Rotation {r[-1].title()}" if "Object Rotation" in r else r
            for r in rr
        ]
        sns.set(font_scale=1.5)
        plt.figure(figsize=(12, 6), dpi=300)
        sns.set_style("white")

        ax = sns.barplot(
            x=rr,
            y=[r[1] for r in results],
            facecolor="silver",
            order=main_order,
        )

        def getindx(l, r):
            return [
                x
                for x, y in enumerate(l)
                if y[0].replace("hval/", "").replace("_", " ").title() == r
            ][0]

        results = [results[getindx(results, o)] for o in main_orderc]

        ax.errorbar(
            x=rr,
            y=[r[1] for r in results],
            yerr=[r[2] for r in results],
            color="black",
            ls="",
        )
        sns.despine(ax=ax)
        plt.title(f"Category: {CLASSES16_IDX[lowest_class].title()}")
        plt.ylim(0, max_val)
        plt.xlabel("Transformation")
        plt.ylabel("Accuracy\n[16-way categorization]")
        plt.axhline(y=baseline.mean() * 100, linestyle="--", color="gray")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(figure_dir.joinpath("result_min_class.png"), dpi=300)

        plt.figure()
        baseline = (
            self.get_baseline(image_class=highest_class)
            .groupby("model_name")["correctness"]
            .mean()
        )

        results = []
        for dataset in tqdm(self.datasets):
            if "object_rotation" in dataset:
                r = (
                    self.outputhandler.query(
                        **{
                            "image_class": highest_class,
                            "augmentation": dataset,
                            "model_name": list(PLOT_MODELS.keys()),
                        }
                    )
                    .groupby("model_name")["correctness"]
                    .mean()
                    * 100
                )
                results.append(
                    [
                        dataset,
                        r.mean(),
                        r.sem(),
                    ]
                )
            else:
                r = (
                    self.outputhandler.query(
                        **{
                            "image_class": highest_class,
                            "augmentation": dataset,
                            "model_name": list(PLOT_MODELS.keys()),
                        }
                    )
                    .groupby("model_name")["correctness"]
                    .mean()
                    * 100
                )
                results.append(
                    [
                        dataset,
                        r.mean(),
                        r.sem(),
                    ]
                )

        figure_dir.mkdir(parents=True, exist_ok=True)
        results = sorted(results, key=lambda l: l[1], reverse=True)
        rr = [
            (
                r[0].replace("hval/", "").replace("_", " ").title()
                if "camera" not in r[0]
                else "Object Scale"
            )
            for r in results
        ]
        rr = ["Background Change" if "Hdri" in r else r for r in rr]
        rr = [
            f"Object Rotation {r[-1].title()}" if "Object Rotation" in r else r
            for r in rr
        ]
        sns.set(font_scale=1.5)
        plt.figure(figsize=(12, 6), dpi=300)
        sns.set_style("white")
        ax = sns.barplot(
            x=rr,
            y=[r[1] for r in results],
            facecolor="silver",
            order=main_order,
        )
        results = [results[getindx(results, o)] for o in main_orderc]
        ax.errorbar(
            x=rr,
            y=[r[1] for r in results],
            yerr=[r[2] for r in results],
            color="black",
            ls="",
        )
        sns.despine(ax=ax)
        plt.title(f"Category: {CLASSES16_IDX[highest_class].title()}")
        plt.xlabel("Transformation")
        plt.ylim(0, max_val)
        plt.ylabel("Accuracy\n[16-way categorization]")
        plt.axhline(y=baseline.mean() * 100, linestyle="--", color="gray")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(figure_dir.joinpath("results_max_class.png"), dpi=300)

    def figure2_class_performance(self):
        self.models = {"participants": VSS_MODELS["participants"]}
        self.outputhandler.load_all_csvs(self.models)
        human_baseline = (
            self.get_baseline(x=360.0, y=0.0, z=0.0)
            .groupby("image_class")
            .mean()
            .correctness
        )

        human_results = (
            self.outputhandler.query(
                **{
                    "augmentation": self.datasets,
                    "model_name": list(self.models.keys()),
                    "x": [45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0],
                    "y": 0.0,
                    "z": 0.0,
                }
            )
            .groupby("image_class")
            .mean()
            .correctness
        )

        self.models = VSS_MODELS
        self.outputhandler.load_all_csvs(self.models)

        model_baseline = self.get_baseline(x=360.0, y=0.0, z=0.0)

        model_baseline["image_class"] = model_baseline["image_class"].astype(int)

        model_baseline = model_baseline.groupby("image_class").mean().correctness

        model_results = self.outputhandler.query(
            **{
                "augmentation": self.datasets,
                "model_name": list(self.models.keys()),
                "x": [45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0],
                "y": 0.0,
                "z": 0.0,
            }
        )

        model_results["image_class"] = model_results["image_class"].astype(int)

        model_results = model_results.groupby("image_class").mean().correctness

        sns.set(font_scale=1.5)
        plt.figure(figsize=(12, 7), dpi=300)
        sns.set_style("white")

        ax = sns.scatterplot(
            x=(model_baseline - model_results) * 100,
            y=(human_baseline - human_results) * 100,
            hue=[CLASSES16_IDX[int(i)].title() for i in model_results.keys()],
            palette="rocket",
            hue_order=[
                CLASSES16_IDX[int(i)].title()
                for i in list((model_baseline - model_results).sort_values().keys())
            ],
        )

        sns.move_legend(
            ax,
            "lower center",
            bbox_to_anchor=(0.5, 1),
            ncol=6,
            title="Category",
            frameon=False,
        )

        figure_dir = FIGURES_DIR.joinpath("min_max")
        figure_dir.mkdir(parents=True, exist_ok=True)

        sns.despine(ax=ax)
        # plt.title(f'All Categories')
        plt.xlabel("Model Performance Gap \n[16-way categorization]")
        plt.ylabel("Human Performance Gap \n[16-way categorization]")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(figure_dir.joinpath("results_.png"), dpi=300)
        print(f"Figure saved to {figure_dir}")

    def figure2_humans(self):
        self.models = {"participants": VSS_MODELS["participants"]}
        self.outputhandler.load_all_csvs(self.models)
        baseline_mean, baseline_sem = self._get_participants_sem_mean(
            self.get_baseline(x=360.0, y=0.0, z=0.0)
        )

        results = self.outputhandler.query(
            **{
                "augmentation": self.datasets,
                "model_name": list(self.models.keys()),
                "x": [45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0],
                "y": 0.0,
                "z": 0.0,
            }
        )

        figure_dir = FIGURES_DIR.joinpath("min_max")
        figure_dir.mkdir(parents=True, exist_ok=True)
        results["image_class"] = results["image_class"].astype(int)

        results = (
            results.groupby("image_class")["correctness"].mean().sort_values() * 100
        )
        lowest_class = results.keys()[0]
        highest_class = results.keys()[-1]

        resultsl_mean, resultsl_sem = self._get_participants_sem_mean(
            self.outputhandler.query(
                **{
                    "augmentation": self.datasets,
                    "model_name": list(self.models.keys()),
                    "x": [45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0],
                    "y": 0.0,
                    "z": 0.0,
                    "image_class": lowest_class,
                }
            )
        )

        resultsh_mean, resultsh_sem = self._get_participants_sem_mean(
            self.outputhandler.query(
                **{
                    "augmentation": self.datasets,
                    "model_name": list(self.models.keys()),
                    "x": [45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0],
                    "y": 0.0,
                    "z": 0.0,
                    "image_class": highest_class,
                }
            )
        )

        results_mean, results_sem = self._get_participants_sem_mean(
            self.outputhandler.query(
                **{
                    "augmentation": self.datasets,
                    "model_name": list(self.models.keys()),
                    "x": [45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0],
                    "y": 0.0,
                    "z": 0.0,
                }
            )
        )

        # rr = [f'Object Rotation {r[-1].title()}' if 'Object Rotation' in r else r for r in rr]
        sns.set(font_scale=1.5)
        plt.figure(figsize=(12, 6), dpi=300)
        sns.set_style("white")

        ax = sns.barplot(
            x=[
                "All Categories",
                f"Lowest: {CLASSES16_IDX[lowest_class].title()}",
                f"Highest: {CLASSES16_IDX[highest_class].title()}",
            ],
            y=[results_mean, resultsl_mean, resultsh_mean],
            facecolor="silver",
        )
        x_coords = [p.get_x() + 0.5 * p.get_width() for p in ax.patches]
        y_coords = [p.get_height() for p in ax.patches]
        ax.errorbar(
            x=x_coords,
            y=y_coords,
            yerr=[results_sem, resultsl_sem, resultsh_sem],
            fmt="none",
            c="k",
        )

        sns.despine(ax=ax)
        plt.ylim(0, 100)
        # plt.title(f'All Categories')
        plt.xlabel("")
        plt.ylabel("Accuracy\n[16-way categorization]")
        plt.axhline(y=baseline_mean, linestyle="--", color="gray")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(figure_dir.joinpath("results_humans.png"), dpi=300)
        print(f"Figure saved to {figure_dir}")

    def figure2_humans_reaction(self):
        self.models = {"participants": VSS_MODELS["participants"]}
        self.outputhandler.load_all_csvs(self.models)

        baseline = self.get_baseline(x=360.0, y=0.0, z=0.0)
        d = baseline.groupby(["participantID"])["reaction_time"].mean()
        baseline_mean, baseline_sem = d.mean(), d.sem()

        results = self.outputhandler.query(
            **{
                "augmentation": self.datasets,
                "model_name": list(self.models.keys()),
                "x": [45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0],
                "y": 0.0,
                "z": 0.0,
            }
        )

        figure_dir = FIGURES_DIR.joinpath("min_max")
        figure_dir.mkdir(parents=True, exist_ok=True)
        results["image_class"] = results["image_class"].astype(int)

        results = results.groupby("image_class")["reaction_time"].mean().sort_values()
        lowest_class = results.keys()[0]
        highest_class = results.keys()[-1]

        results = self.outputhandler.query(
            **{
                "augmentation": self.datasets,
                "model_name": list(self.models.keys()),
                "x": [45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0],
                "y": 0.0,
                "z": 0.0,
                "image_class": lowest_class,
            }
        )

        d = results.groupby(["participantID"])["reaction_time"].mean()
        resultsl_mean, resultsl_sem = d.mean(), d.sem()

        resultsh = self.outputhandler.query(
            **{
                "augmentation": self.datasets,
                "model_name": list(self.models.keys()),
                "x": [45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0],
                "y": 0.0,
                "z": 0.0,
                "image_class": highest_class,
            }
        )

        d = resultsh.groupby(["participantID"])["reaction_time"].mean()
        resultsh_mean, resultsh_sem = d.mean(), d.sem()

        results = self.outputhandler.query(
            **{
                "augmentation": self.datasets,
                "model_name": list(self.models.keys()),
                "x": [45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0],
                "y": 0.0,
                "z": 0.0,
            }
        )

        d = results.groupby(["participantID"])["reaction_time"].mean()
        results_mean, results_sem = d.mean(), d.sem()

        sns.set(font_scale=1.5)
        plt.figure(figsize=(12, 6), dpi=300)
        sns.set_style("white")

        ax = sns.barplot(
            x=[
                "All Categories",
                f"Lowest: {CLASSES16_IDX[lowest_class].title()}",
                f"Highest: {CLASSES16_IDX[highest_class].title()}",
            ],
            y=[results_mean, resultsl_mean, resultsh_mean],
            facecolor="silver",
        )
        x_coords = [p.get_x() + 0.5 * p.get_width() for p in ax.patches]
        y_coords = [p.get_height() for p in ax.patches]
        ax.errorbar(
            x=x_coords,
            y=y_coords,
            yerr=[results_sem, resultsl_sem, resultsh_sem],
            fmt="none",
            c="k",
        )

        sns.despine()
        plt.ylim(0, 1.5)
        # plt.title(f'All Categories')
        plt.xlabel("")
        plt.ylabel("Reaction Time (s)")
        plt.axhline(y=baseline_mean, linestyle="--", color="gray")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(figure_dir.joinpath("results_humans_reaction_time.png"), dpi=300)
        print(f"Figure saved to {figure_dir}")

    def plot_rotationx_general(
        self,
        models=VSS_MODELS,
        colors=[
            "Reds",
            "light:Black",
            "dark:Black",
            "light:Black",
            [90, 39, 41],
            "Purples",
        ],
    ):
        self.models = models
        models = list(models.keys())
        self.outputhandler.load_all_csvs(models)
        df = self.outputhandler.query(
            **{
                "model_name": list(self.models.keys()),
                "augmentation": ["hval/object_rotationX"],
            }
        )

        fig, axes = plt.subplots(1, 1, sharey=True, figsize=(6, 4), dpi=300)
        plt.subplots_adjust(hspace=0.4)
        axes = [axes]
        axes_idx = 0

        dfp = (
            df.drop(df[df.model_name != "participants"].index)
            .groupby(["participantID", "model_name", "x"])
            .correctness.mean()
        )

        dfp_mean = (
            dfp.reset_index()
            .groupby(["model_name", "x"])
            .correctness.mean()
            .reset_index()
        )
        dfp_sem = (
            dfp.reset_index()
            .groupby(["model_name", "x"])
            .correctness.sem()
            .reset_index()
        )

        dfp_sem["model_name"] = "Humans"
        dfp_mean["model_name"] = "Humans"

        dfnn = df.drop(df[df.model_name == "participants"].index)
        dfg = dfnn.groupby(["model_name"]).correctness.mean().sort_values()

        lowestnn = dfg.keys()[0]
        df_low = df[df.model_name == lowestnn].groupby(["model_name", "x"])
        df_low_mean = df_low.correctness.mean().reset_index()
        df_low_sem = df_low.correctness.sem().reset_index()
        df_low_mean["model_name"] = "Worst Model"
        df_low_sem["model_name"] = "Worst Model"

        highestnn = dfg.keys()[-1]
        df_high = df[df.model_name == highestnn].groupby(["model_name", "x"])
        df_high_mean = df_high.correctness.mean().reset_index()
        df_high_sem = df_high.correctness.sem().reset_index()
        df_high_mean["model_name"] = "Best Model"
        df_high_sem["model_name"] = "Best Model"

        df_avg = (
            dfnn.groupby(["model_name", "x"])
            .correctness.mean()
            .reset_index()
            .groupby(["x"])
        )
        df_avg_mean = df_avg.correctness.mean().reset_index()
        df_avg_sem = df_avg.correctness.sem().reset_index()
        df_avg_mean["model_name"] = "Models"
        df_avg_sem["model_name"] = "Models"

        df_mean = pd.concat([dfp_mean, df_avg_mean, df_low_mean, df_high_mean])
        df_sem = pd.concat([dfp_sem, df_avg_sem])

        df_mean.loc[:, "correctness"] = df_mean.loc[:, "correctness"] * 100
        df_sem.loc[:, "correctness"] = df_sem.loc[:, "correctness"] * 100

        axes[axes_idx].axhline(y=(1 / 16) * 100, linestyle="--", color="silver")

        palette = OrderedDict()
        for i, model in enumerate(df_mean.model_name.unique()):
            color = sns.color_palette(colors[i], 10)[6]
            if model == "Models":
                color = "black"
            elif model == "Best Model":
                color = "darkgrey"
            elif model == "Worst Model":
                color = "lightgrey"
            palette[model] = color

        sns.lineplot(
            data=df_mean,
            x="x",
            y="correctness",
            hue="model_name",
            dashes=False,
            ax=axes[axes_idx],
            palette=palette,
            errorbar="se",
            legend=False,
        )
        sns.despine()
        axes[axes_idx].set_xlabel("Object Rotation Angle" + " (degrees)")
        axes[axes_idx].xaxis.set_major_locator(MultipleLocator(90))
        axes[axes_idx].xaxis.set_minor_locator(MultipleLocator(45))

        legend_elements = []
        for model in df_mean.model_name.unique():
            legend_elements.append(
                Patch(
                    facecolor=palette[model],
                    label=model,
                )
            )

        lgd = plt.legend(
            title=None,
            ncol=2,
            loc="lower center",
            bbox_to_anchor=(0.5, 1),
            handles=legend_elements,
            frameon=False,
        )

        for model in df_mean.model_name.unique():
            axes[axes_idx].fill_between(
                df_mean[df_mean.model_name == model].x,
                df_mean[df_mean.model_name == model].correctness
                - df_sem[df_sem.model_name == model].correctness,
                df_mean[df_mean.model_name == model].correctness
                + df_sem[df_sem.model_name == model].correctness,
                color=palette[model],
                alpha=0.2,
            )

        axes[0].set_ylabel("Accuracy\n[16-way categorization]")
        figure_dir = FIGURES_DIR.joinpath("transformations_figure")
        figure_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(
            figure_dir.joinpath("results_general_rotationx.png"),
            dpi=300,
            bbox_extra_artists=(lgd,),
            bbox_inches="tight",
        )
        pass

    def figure3_architecture(
        self,
        models=[
            # 'convnext_small',
            "convnext_base",
            # 'convnext_large',
            # 'deit3_small_patch16_224',
            "deit3_base_patch16_224",
            # 'deit3_large_patch16_224',
            # 'convit_small',
            "convit_base",
            "participants",
        ],
        colors=["Blues", "Greens", "Oranges", "Reds", [90, 39, 41], "Purples"],
    ):
        self.models = {model: VSS_MODELS[model] for model in models}
        self.outputhandler.load_all_csvs(models)
        fig, axes = plt.subplots(1, 4, sharey=True, figsize=(10, 4), dpi=300)
        plt.subplots_adjust(hspace=0.4)
        axes = axes.flat
        axes_idx = 0

        model_base_map = OrderedDict()
        for model in models:
            k = VSS_MODELS[model]["base"]
            if k in model_base_map:
                model_base_map[k].append(model)
            else:
                model_base_map[k] = [model]

        palette = OrderedDict()
        for j, (k, v) in enumerate(model_base_map.items()):
            if isinstance(colors[j], list):
                p = list(
                    create_seq_color_palette(
                        colors[j][0], colors[j][1], colors[j][2], len(v) + 1
                    )
                )
            else:
                if len(v) > 1:
                    for i, model in enumerate(v):
                        p = list(sns.color_palette(colors[j], len(v) + 1))
                else:
                    p = list(sns.color_palette(colors[j], len(v) + 3))

            if len(v) > 1:
                for i, model in enumerate(v):
                    palette[model] = p[i]
            else:
                palette[v[-1]] = p[-2]

        df = self.get_baseline(x=360.0, y=0.0, z=0.0)
        df.loc[:, "correctness"] = df.loc[:, "correctness"] * 100
        l = df.groupby(["model_name", "x"]).correctness.mean()
        last = []
        for m in models:
            last.append(l[m][360.0])

        min_dash = min(last)
        max_dash = max(last)
        df = self.outputhandler.query(
            **{
                "augmentation": self.datasets,
                "model_name": ["participants"],
                "y": 0,
                "z": 0,
            }
        )

        df = df.groupby(["participantID", "x"])["correctness"].mean()

        self.outputhandler._model_csv.drop(
            self.outputhandler._model_csv[
                self.outputhandler._model_csv["model_name"] == "participants"
            ].index,
            inplace=True,
        )

        for (id, aug), performance in df.items():
            self.outputhandler._model_csv = self.outputhandler._model_csv.append(
                {
                    "augmentation": "hval/object_rotationX",
                    "x": aug,
                    "y": 0.0,
                    "z": 0.0,
                    "model_name": "participants",
                    "correctness": performance,
                },
                ignore_index=True,
            )

        for dataset in tqdm(
            [
                "hval/object_rotationX",
                "hval/object_rotationY",
                "hval/object_rotationZ",
                "hval/camera_distance",
            ],
            desc="Plotting",
        ):
            d1 = dataset.replace("hval/", "").replace("_", " ").title()

            if "object_rotation" in dataset:
                d = f"Object Rotation {d1[-1].title()}"

                if "object_rotationX" in dataset:
                    df = self.outputhandler.query(
                        **{
                            "augmentation": dataset,
                            "model_name": list(VSS_MODELS.keys()),
                            "z": 0,
                            "y": 0,
                        }
                    )
                    xx = "x"
                elif "object_rotationY" in dataset:
                    df = self.outputhandler.query(
                        **{
                            "augmentation": dataset,
                            "model_name": list(VSS_MODELS.keys()),
                            "x": 0,
                            "z": 0,
                        }
                    )
                    xx = "y"
                else:
                    df = self.outputhandler.query(
                        **{
                            "augmentation": dataset,
                            "model_name": list(VSS_MODELS.keys()),
                            "x": 0,
                            "y": 0,
                        }
                    )
                    xx = "z"

                df.loc[:, "correctness"] = df.loc[:, "correctness"] * 100

                axes[axes_idx].axhline(y=(1 / 16) * 100, linestyle="--", color="silver")
                # axes[axes_idx].axhline(y=min_dash, linestyle='--', color='silver')
                # axes[axes_idx].axhline(y=max_dash, linestyle='--', color='silver')

                sns.lineplot(
                    data=df,
                    x=xx,
                    y="correctness",
                    hue="model_name",
                    dashes=False,
                    ax=axes[axes_idx],
                    palette=palette,
                    errorbar="se",
                    legend=False,
                )
                sns.despine()
                axes[axes_idx].set_xlabel(d + " (degrees)")
                axes[axes_idx].xaxis.set_major_locator(MultipleLocator(90))
                axes[axes_idx].xaxis.set_minor_locator(MultipleLocator(45))
                axes_idx += 1

            elif "hdri_change" in dataset:
                continue
            else:
                d = d1
                df = self.outputhandler.query(
                    **{
                        "augmentation": dataset,
                        "model_name": list(VSS_MODELS.keys()),
                    }
                )
                df.loc[:, "correctness"] = df.loc[:, "correctness"] * 100

                axes[axes_idx].axhline(y=(1 / 16) * 100, linestyle="--", color="silver")
                # axes[axes_idx].axhline(y=min_dash, linestyle='--', color='silver')
                # axes[axes_idx].axhline(y=max_dash, linestyle='--', color='silver')

                sns.lineplot(
                    data=df,
                    x="camera_distance",
                    y="correctness",
                    errorbar="se",
                    hue="model_name",
                    dashes=False,
                    ax=axes[axes_idx],
                    palette=palette,
                    legend=False,
                )
                sns.despine()
                axes[axes_idx].set_xlabel("Object Scale (%)")
                axes[axes_idx].xaxis.set_major_locator(MultipleLocator(50))
                axes[axes_idx].xaxis.set_minor_locator(MultipleLocator(25))
                axes_idx += 1

        legend_elements = []
        for model in palette.keys():
            ll = VSS_MODELS[model]["base"]
            legend_elements.append(
                Patch(
                    facecolor=palette[model],
                    label=VSS_MODELS[model]["name"] if "participants" == model else ll,
                )
            )

        lgd = plt.legend(
            title=None,
            ncol=4,
            loc="lower center",
            bbox_to_anchor=(-1.5, 1),
            handles=legend_elements,
            frameon=False,
        )

        axes[0].set_ylabel("Accuracy\n[16-way categorization]")
        figure_dir = FIGURES_DIR.joinpath("transformations_figure")
        figure_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(
            figure_dir.joinpath("results_points_architecture.svg"),
            dpi=300,
            bbox_extra_artists=(lgd,),
            bbox_inches="tight",
        )

    def figure4_size(
        self,
        models=[
            "convnext_small",
            "convnext_base",
            "convnext_large",
            "deit3_small_patch16_224",
            "deit3_base_patch16_224",
            "deit3_large_patch16_224",
            "convit_small",
            "convit_base",
            "participants",
        ],
        colors=["Blues", "Greens", "Oranges", "Reds", [90, 39, 41], "Purples"],
    ):
        self.models = {model: VSS_MODELS[model] for model in models}
        self.outputhandler.load_all_csvs(models)
        fig, axes = plt.subplots(1, 4, sharey=True, figsize=(10, 4), dpi=300)
        plt.subplots_adjust(hspace=0.4)
        axes = axes.flat
        axes_idx = 0

        model_base_map = OrderedDict()
        for model in models:
            k = VSS_MODELS[model]["base"]
            if k in model_base_map:
                model_base_map[k].append(model)
            else:
                model_base_map[k] = [model]

        palette = OrderedDict()
        for j, (k, v) in enumerate(model_base_map.items()):
            if isinstance(colors[j], list):
                p = list(
                    create_seq_color_palette(
                        colors[j][0], colors[j][1], colors[j][2], len(v) + 1
                    )
                )
            else:
                if len(v) > 1:
                    for i, model in enumerate(v):
                        p = list(sns.color_palette(colors[j], len(v) + 1))
                else:
                    p = list(sns.color_palette(colors[j], len(v) + 3))

            if len(v) > 1:
                for i, model in enumerate(v):
                    palette[model] = p[i]
            else:
                palette[v[-1]] = p[-1]

        df = self.get_baseline(x=360.0, y=0.0, z=0.0)
        df.loc[:, "correctness"] = df.loc[:, "correctness"] * 100
        l = df.groupby(["model_name", "x"]).correctness.mean()
        last = []
        for m in models:
            last.append(l[m][360.0])

        min_dash = min(last)
        max_dash = max(last)

        df = self.outputhandler.query(
            **{
                "augmentation": self.datasets,
                "model_name": ["participants"],
                "y": 0,
                "z": 0,
            }
        )

        df = df.groupby(["participantID", "x"])["correctness"].mean()

        self.outputhandler._model_csv.drop(
            self.outputhandler._model_csv[
                self.outputhandler._model_csv["model_name"] == "participants"
            ].index,
            inplace=True,
        )

        for (id, aug), performance in df.items():
            self.outputhandler._model_csv = self.outputhandler._model_csv.append(
                {
                    "augmentation": "hval/object_rotationX",
                    "x": aug,
                    "y": 0.0,
                    "z": 0.0,
                    "model_name": "participants",
                    "correctness": performance,
                },
                ignore_index=True,
            )

        # df2 = {'Name': 'Amy', 'Maths': 89, 'Science': 93}
        # df = df.append(df2, ignore_index = True)
        sns.set(font_scale=1.25)
        for dataset in tqdm(self.datasets, desc="Plotting"):
            d1 = dataset.replace("hval/", "").replace("_", " ").title()

            if "object_rotation" in dataset:
                d = f"Object Rotation {d1[-1].title()}"

                if "object_rotationX" in dataset:
                    df = self.outputhandler.query(
                        **{
                            "augmentation": dataset,
                            "model_name": list(VSS_MODELS.keys()),
                            "z": 0,
                            "y": 0,
                        }
                    )
                    xx = "x"
                elif "object_rotationY" in dataset:
                    df = self.outputhandler.query(
                        **{
                            "augmentation": dataset,
                            "model_name": list(VSS_MODELS.keys()),
                            "x": 0,
                            "z": 0,
                        }
                    )
                    xx = "y"
                else:
                    df = self.outputhandler.query(
                        **{
                            "augmentation": dataset,
                            "model_name": list(VSS_MODELS.keys()),
                            "x": 0,
                            "y": 0,
                        }
                    )
                    xx = "z"

                df.loc[:, "correctness"] = df.loc[:, "correctness"] * 100

                axes[axes_idx].axhline(y=(1 / 16) * 100, linestyle="--", color="silver")
                axes[axes_idx].axhline(y=min_dash, linestyle="--", color="silver")
                axes[axes_idx].axhline(y=max_dash, linestyle="--", color="silver")
                sns.set(font_scale=1.25)
                sns.lineplot(
                    data=df,
                    x=xx,
                    y="correctness",
                    hue="model_name",
                    dashes=False,
                    ax=axes[axes_idx],
                    palette=palette,
                    errorbar="se",
                    legend=False,
                )

                sns.despine(ax=axes[axes_idx])
                axes[axes_idx].set_xlabel(d + " (degrees)")
                axes[axes_idx].xaxis.set_major_locator(MultipleLocator(90))
                axes[axes_idx].xaxis.set_minor_locator(MultipleLocator(45))

                axes_idx += 1

            elif "hdri_change" in dataset:
                continue
            else:
                d = d1
                df = self.outputhandler.query(
                    **{
                        "augmentation": dataset,
                        "model_name": list(VSS_MODELS.keys()),
                    }
                )
                df.loc[:, "correctness"] = df.loc[:, "correctness"] * 100

                axes[axes_idx].axhline(y=(1 / 16) * 100, linestyle="--", color="silver")
                axes[axes_idx].axhline(y=min_dash, linestyle="--", color="silver")
                axes[axes_idx].axhline(y=max_dash, linestyle="--", color="silver")
                sns.set(font_scale=1.25)
                sns.lineplot(
                    data=df,
                    x="camera_distance",
                    y="correctness",
                    errorbar="se",
                    hue="model_name",
                    dashes=False,
                    ax=axes[axes_idx],
                    palette=palette,
                    legend=False,
                )
                sns.despine(ax=axes[axes_idx])
                axes[axes_idx].set_xlabel("Object Scale (%)")
                axes[axes_idx].xaxis.set_major_locator(MultipleLocator(50))
                axes[axes_idx].xaxis.set_minor_locator(MultipleLocator(25))

                axes_idx += 1

        legend_elements = []
        for model in palette.keys():
            ll = VSS_MODELS[model]["base"] + f' {VSS_MODELS[model]["size"]}'
            legend_elements.append(
                Patch(
                    facecolor=palette[model],
                    label=VSS_MODELS[model]["name"] if "participants" == model else ll,
                )
            )

        lgd = plt.legend(
            title=None,
            ncol=3,
            loc="lower center",
            bbox_to_anchor=(-1.5, 1),
            handles=legend_elements,
            frameon=False,
        )

        axes[0].set_ylabel("Accuracy\n[16-way categorization]")
        figure_dir = FIGURES_DIR.joinpath("transformations_figure")
        figure_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(
            figure_dir.joinpath("results_points_size.svg"),
            dpi=300,
            bbox_extra_artists=(lgd,),
            bbox_inches="tight",
        )

    def figure5_visual(
        self,
        models=[
            "participants",
            "deit3_small_patch16_224_in21ft1k",
            "deit3_small_patch16_224",
            "deit3_base_patch16_224_in21ft1k",
            "deit3_base_patch16_224",
            "deit3_large_patch16_224_in21ft1k",
            "deit3_large_patch16_224",
        ],
        colors=["Blues", "Greens", "Oranges", "Reds", [90, 39, 41], "Purples"],
    ):
        self.models = {model: VSS_MODELS[model] for model in models}
        self.outputhandler.load_all_csvs(models)
        fig, axes = plt.subplots(1, 4, sharey=True, figsize=(10, 4), dpi=300)
        plt.subplots_adjust(hspace=0.4)
        axes = axes.flat
        axes_idx = 0

        p = plt.cm.Set1(range(len(models)))
        p = np.delete(p, 3, 0)
        p_ = plt.cm.Pastel1(range(len(models)))
        p_ = np.delete(p_, 3, 0)
        palette = OrderedDict()
        j = 0
        k = 1
        for i, model in enumerate(models):
            if i == 0:
                palette[model] = p[j]
                j += 1
                continue
            if k % 2 == 0:
                palette[model] = p_[j]
                k = 1
                j += 1
            else:
                palette[model] = p[j]
                k += 1

        df = self.get_baseline(x=360.0, y=0.0, z=0.0)
        df.loc[:, "correctness"] = df.loc[:, "correctness"] * 100
        l = df.groupby(["model_name", "x"]).correctness.mean()
        last = []
        for m in models:
            last.append(l[m][360.0])

        min_dash = min(last)
        max_dash = max(last)

        df = self.outputhandler.query(
            **{
                "augmentation": self.datasets,
                "model_name": ["participants"],
                "y": 0,
                "z": 0,
            }
        )

        df = df.groupby(["participantID", "x"])["correctness"].mean()

        self.outputhandler._model_csv.drop(
            self.outputhandler._model_csv[
                self.outputhandler._model_csv["model_name"] == "participants"
            ].index,
            inplace=True,
        )

        for (id, aug), performance in df.items():
            self.outputhandler._model_csv = self.outputhandler._model_csv.append(
                {
                    "augmentation": "hval/object_rotationX",
                    "x": aug,
                    "y": 0.0,
                    "z": 0.0,
                    "model_name": "participants",
                    "correctness": performance,
                },
                ignore_index=True,
            )

        sns.set(font_scale=1.25)
        for dataset in tqdm(
            [
                "hval/object_rotationX",
                "hval/object_rotationY",
                "hval/object_rotationZ",
                "hval/camera_distance",
            ],
            desc="Plotting",
        ):
            d1 = dataset.replace("hval/", "").replace("_", " ").title()

            if "object_rotation" in dataset:
                d = f"Object Rotation {d1[-1].title()}"

                if "object_rotationX" in dataset:
                    df = self.outputhandler.query(
                        **{
                            "augmentation": dataset,
                            "model_name": list(VSS_MODELS.keys()),
                            "z": 0,
                            "y": 0,
                        }
                    )
                    xx = "x"
                elif "object_rotationY" in dataset:
                    df = self.outputhandler.query(
                        **{
                            "augmentation": dataset,
                            "model_name": list(VSS_MODELS.keys()),
                            "x": 0,
                            "z": 0,
                        }
                    )
                    xx = "y"
                else:
                    df = self.outputhandler.query(
                        **{
                            "augmentation": dataset,
                            "model_name": list(VSS_MODELS.keys()),
                            "x": 0,
                            "y": 0,
                        }
                    )
                    xx = "z"

                df.loc[:, "correctness"] = df.loc[:, "correctness"] * 100

                axes[axes_idx].axhline(y=(1 / 16) * 100, linestyle="--", color="silver")
                # axes[axes_idx].axhline(y=min_dash, linestyle='--', color='silver')
                # axes[axes_idx].axhline(y=max_dash, linestyle='--', color='silver')

                sns.lineplot(
                    data=df,
                    x=xx,
                    y="correctness",
                    hue="model_name",
                    dashes=False,
                    ax=axes[axes_idx],
                    palette=palette,
                    errorbar="se",
                    legend=False,
                )
                sns.despine()
                axes[axes_idx].set_xlabel(d + " (degrees)")
                axes[axes_idx].xaxis.set_major_locator(MultipleLocator(90))
                axes[axes_idx].xaxis.set_minor_locator(MultipleLocator(45))

                axes_idx += 1

            elif "hdri_change" in dataset:
                continue
            else:
                d = d1
                df = self.outputhandler.query(
                    **{
                        "augmentation": dataset,
                        "model_name": list(VSS_MODELS.keys()),
                    }
                )
                df.loc[:, "correctness"] = df.loc[:, "correctness"] * 100

                axes[axes_idx].axhline(y=(1 / 16) * 100, linestyle="--", color="silver")
                # axes[axes_idx].axhline(y=min_dash, linestyle='--', color='silver')
                # axes[axes_idx].axhline(y=max_dash, linestyle='--', color='silver')

                sns.lineplot(
                    data=df,
                    x="camera_distance",
                    y="correctness",
                    errorbar="se",
                    hue="model_name",
                    dashes=False,
                    ax=axes[axes_idx],
                    palette=palette,
                    legend=False,
                )
                sns.despine()
                axes[axes_idx].set_xlabel("Object Scale (%)")
                axes[axes_idx].xaxis.set_major_locator(MultipleLocator(50))
                axes[axes_idx].xaxis.set_minor_locator(MultipleLocator(25))
                axes_idx += 1

        legend_elements = []
        for model in palette.keys():
            legend_elements.append(
                Patch(
                    facecolor=palette[model],
                    label=(
                        VSS_MODELS[model]["name"]
                        if "participants" in model
                        else f' {VSS_MODELS[model]["size"]}'
                        + f' {VSS_MODELS[model]["dataset_size"]}M'
                    ),
                )
            )

        lgd = plt.legend(
            title=None,
            ncol=3,
            loc="lower center",
            bbox_to_anchor=(-1.5, 1),
            handles=legend_elements,
            frameon=False,
        )

        axes[0].set_ylabel("Accuracy\n[16-way categorization]")
        figure_dir = FIGURES_DIR.joinpath("transformations_figure")
        figure_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(
            figure_dir.joinpath("results_points_visual.svg"),
            dpi=300,
            bbox_extra_artists=(lgd,),
            bbox_inches="tight",
        )

    def figure6_objective(
        self,
        models=[
            "participants",
            "deit3_base_patch16_224",
            "deit3_large_patch16_224",
            "beitv2_base_patch16_224",
            "beitv2_large_patch16_224",
            # 'deit3_base_patch16_224_in21ft1k',
            # 'beitv2_base_patch16_224_22k',
            # 'deit3_large_patch16_224_in21ft1k',
            # 'beitv2_large_patch16_224_22k',
            "MoCoV3_vitS",
            "MoCoV3_vitB",
        ],
    ):
        self.models = {model: VSS_MODELS[model] for model in models}
        self.outputhandler.load_all_csvs(models)
        fig, axes = plt.subplots(1, 4, sharey=True, figsize=(10, 4), dpi=300)
        plt.subplots_adjust(hspace=0.4)
        axes = axes.flat
        axes_idx = 0

        p = plt.cm.Set1(range(len(models)))
        p = np.delete(p, 3, 0)
        p_ = plt.cm.Pastel1(range(len(models)))
        p_ = np.delete(p_, 3, 0)
        palette = OrderedDict()
        j = 0
        k = 1
        for i, model in enumerate(models):
            if i == 0:
                palette[model] = p[j]
                j += 1
                continue
            if k % 2 == 0:
                palette[model] = p[j]
                k = 1
                j += 1
            else:
                palette[model] = p_[j]
                k += 1

        df = self.get_baseline(x=360.0, y=0.0, z=0.0)
        df.loc[:, "correctness"] = df.loc[:, "correctness"] * 100
        l = df.groupby(["model_name", "x"]).correctness.mean()
        last = []
        for m in models:
            last.append(l[m][360.0])

        min_dash = min(last)
        max_dash = max(last)

        df = self.outputhandler.query(
            **{
                "augmentation": self.datasets,
                "model_name": ["participants"],
                "y": 0,
                "z": 0,
            }
        )

        df = df.groupby(["participantID", "x"])["correctness"].mean()

        self.outputhandler._model_csv.drop(
            self.outputhandler._model_csv[
                self.outputhandler._model_csv["model_name"] == "participants"
            ].index,
            inplace=True,
        )

        for (id, aug), performance in df.items():
            self.outputhandler._model_csv = self.outputhandler._model_csv.append(
                {
                    "augmentation": "hval/object_rotationX",
                    "x": aug,
                    "y": 0.0,
                    "z": 0.0,
                    "model_name": "participants",
                    "correctness": performance,
                },
                ignore_index=True,
            )

        sns.set(font_scale=1.25)
        for dataset in tqdm(
            [
                "hval/object_rotationX",
                "hval/object_rotationY",
                "hval/object_rotationZ",
                "hval/camera_distance",
            ],
            desc="Plotting",
        ):
            d1 = dataset.replace("hval/", "").replace("_", " ").title()

            if "object_rotation" in dataset:
                d = f"Object Rotation {d1[-1].title()}"

                if "object_rotationX" in dataset:
                    df = self.outputhandler.query(
                        **{
                            "augmentation": dataset,
                            "model_name": list(VSS_MODELS.keys()),
                            "z": 0,
                            "y": 0,
                        }
                    )
                    xx = "x"
                elif "object_rotationY" in dataset:
                    df = self.outputhandler.query(
                        **{
                            "augmentation": dataset,
                            "model_name": list(VSS_MODELS.keys()),
                            "x": 0,
                            "z": 0,
                        }
                    )
                    xx = "y"
                else:
                    df = self.outputhandler.query(
                        **{
                            "augmentation": dataset,
                            "model_name": list(VSS_MODELS.keys()),
                            "x": 0,
                            "y": 0,
                        }
                    )
                    xx = "z"

                df.loc[:, "correctness"] = df.loc[:, "correctness"] * 100

                axes[axes_idx].axhline(y=(1 / 16) * 100, linestyle="--", color="silver")
                # axes[axes_idx].axhline(y=min_dash, linestyle='--', color='silver')
                # axes[axes_idx].axhline(y=max_dash, linestyle='--', color='silver')

                sns.lineplot(
                    data=df,
                    x=xx,
                    y="correctness",
                    hue="model_name",
                    dashes=False,
                    ax=axes[axes_idx],
                    palette=palette,
                    errorbar="se",
                    legend=False,
                )
                sns.despine()
                axes[axes_idx].set_xlabel(d + " (degrees)")
                axes[axes_idx].xaxis.set_major_locator(MultipleLocator(90))
                axes[axes_idx].xaxis.set_minor_locator(MultipleLocator(45))

                axes_idx += 1

            elif "hdri_change" in dataset:
                continue
            else:
                d = d1
                df = self.outputhandler.query(
                    **{
                        "augmentation": dataset,
                        "model_name": list(VSS_MODELS.keys()),
                    }
                )
                df.loc[:, "correctness"] = df.loc[:, "correctness"] * 100

                axes[axes_idx].axhline(y=(1 / 16) * 100, linestyle="--", color="silver")
                # axes[axes_idx].axhline(y=min_dash, linestyle='--', color='silver')
                # axes[axes_idx].axhline(y=max_dash, linestyle='--', color='silver')

                sns.lineplot(
                    data=df,
                    x="camera_distance",
                    y="correctness",
                    errorbar="se",
                    hue="model_name",
                    dashes=False,
                    ax=axes[axes_idx],
                    palette=palette,
                    legend=False,
                )
                sns.despine()
                axes[axes_idx].set_xlabel("Object Scale (%)")
                axes[axes_idx].xaxis.set_major_locator(MultipleLocator(50))
                axes[axes_idx].xaxis.set_minor_locator(MultipleLocator(25))
                axes_idx += 1

        legend_elements = []
        for model in palette.keys():
            legend_elements.append(
                Patch(
                    facecolor=palette[model],
                    label=(
                        VSS_MODELS[model]["name"]
                        if "participants" in model
                        else f' {VSS_MODELS[model]["size"]}'
                        + f' {VSS_MODELS[model]["learning_objective"]}'
                    ),
                )
            )

        lgd = plt.legend(
            title=None,
            ncol=3,
            loc="lower center",
            bbox_to_anchor=(-1.5, 1),
            handles=legend_elements,
            frameon=False,
        )

        axes[0].set_ylabel("Accuracy\n[16-way categorization]")
        figure_dir = FIGURES_DIR.joinpath("transformations_figure")
        figure_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(
            figure_dir.joinpath("results_points_objectives.svg"),
            dpi=300,
            bbox_extra_artists=(lgd,),
            bbox_inches="tight",
        )

    def slide_12(self):
        self.outputhandler.load_all_csvs(list(VSS_MODELS.keys()))
        baseline = self.get_baseline().groupby("model_name")["correctness"].mean()

        results = []
        for dataset in tqdm(self.datasets):
            if "object_rotation" in dataset:
                r = (
                    self.outputhandler.query(
                        **{
                            "augmentation": dataset,
                            "model_name": list(PLOT_MODELS.keys()),
                            "x": 0,
                            "y": 0,
                        }
                    )
                    .groupby("model_name")["correctness"]
                    .mean()
                    * 100
                )
                results.append(
                    [
                        dataset + "\nin_plane",
                        r.mean(),
                        r.sem(),
                    ]
                )

                r = (
                    self.outputhandler.query(
                        **{
                            "augmentation": dataset,
                            "model_name": list(PLOT_MODELS.keys()),
                            "z": 0,
                        }
                    )
                    .groupby("model_name")["correctness"]
                    .mean()
                    * 100
                )

                results.append(
                    [
                        dataset + "\nin_depth",
                        r.mean(),
                        r.sem(),
                    ]
                )
            else:
                r = (
                    self.outputhandler.query(
                        **{
                            "augmentation": dataset,
                            "model_name": list(PLOT_MODELS.keys()),
                        }
                    )
                    .groupby("model_name")["correctness"]
                    .mean()
                    * 100
                )
                results.append(
                    [
                        dataset,
                        r.mean(),
                        r.sem(),
                    ]
                )

        figure_dir = FIGURES_DIR.joinpath("slide12")
        figure_dir.mkdir(parents=True, exist_ok=True)
        results = sorted(results, key=lambda l: l[1], reverse=True)
        ax = sns.barplot(
            x=[
                (
                    r[0].replace("hval/", "").replace("_", " ").title()
                    if "camera" not in r[0]
                    else "Object Scale"
                )
                for r in results
            ],
            y=[r[1] for r in results],
            facecolor="silver",
        )
        ax.errorbar(
            x=[
                (
                    r[0].replace("hval/", "").replace("_", " ").title()
                    if "camera" not in r[0]
                    else "Object Scale"
                )
                for r in results
            ],
            y=[r[1] for r in results],
            yerr=[r[2] for r in results],
            color="black",
            ls="",
        )
        sns.despine()
        max_val = 100

        main_order = [
            (
                r[0].replace("hval/", "").replace("_", " ").title()
                if "camera" not in r[0]
                else "Object Scale"
            )
            for r in results
        ]
        main_orderc = [
            r[0].replace("hval/", "").replace("_", " ").title() for r in results
        ]
        plt.ylim(0, max_val)
        # plt.title(f'All Categories')
        plt.xlabel("Transformation")
        plt.ylabel("Accuracy\n[16-way categorization]")
        plt.axhline(y=baseline.mean() * 100, linestyle="--", color="gray")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(figure_dir.joinpath("slide12a.png"), dpi=300)
        print(f"Figure saved to {figure_dir}")

        results = self.outputhandler.query(**{"model_name": list(PLOT_MODELS.keys())})
        results["image_class"] = results["image_class"].astype(int)
        results = results.groupby("image_class")["correctness"].mean().sort_values()
        lowest_class = results.keys()[0]
        highest_class = results.keys()[-1]

        plt.figure()
        baseline = (
            self.get_baseline(image_class=lowest_class)
            .groupby("model_name")["correctness"]
            .mean()
        )

        results = []
        for dataset in tqdm(self.datasets):
            if "object_rotation" in dataset:
                r = (
                    self.outputhandler.query(
                        **{
                            "image_class": lowest_class,
                            "augmentation": dataset,
                            "model_name": list(PLOT_MODELS.keys()),
                            "x": 0,
                            "y": 0,
                        }
                    )
                    .groupby("model_name")["correctness"]
                    .mean()
                    * 100
                )
                results.append(
                    [
                        dataset + "\nin_plane",
                        r.mean(),
                        r.sem(),
                    ]
                )
                r = (
                    self.outputhandler.query(
                        **{
                            "image_class": lowest_class,
                            "augmentation": dataset,
                            "model_name": list(PLOT_MODELS.keys()),
                            "z": 0,
                        }
                    )
                    .groupby("model_name")["correctness"]
                    .mean()
                    * 100
                )
                results.append(
                    [
                        dataset + "\nin_depth",
                        r.mean(),
                        r.sem(),
                    ]
                )
            else:
                r = (
                    self.outputhandler.query(
                        **{
                            "image_class": lowest_class,
                            "augmentation": dataset,
                            "model_name": list(PLOT_MODELS.keys()),
                        }
                    )
                    .groupby("model_name")["correctness"]
                    .mean()
                    * 100
                )
                results.append(
                    [
                        dataset,
                        r.mean(),
                        r.sem(),
                    ]
                )

        figure_dir = FIGURES_DIR.joinpath("slide12")
        figure_dir.mkdir(parents=True, exist_ok=True)
        results = sorted(results, key=lambda l: l[1], reverse=True)
        ax = sns.barplot(
            x=[
                (
                    r[0].replace("hval/", "").replace("_", " ").title()
                    if "camera" not in r[0]
                    else "Object Scale"
                )
                for r in results
            ],
            y=[r[1] for r in results],
            facecolor="silver",
            order=main_order,
        )

        def getindx(l, r):
            return [
                x
                for x, y in enumerate(l)
                if y[0].replace("hval/", "").replace("_", " ").title() == r
            ][0]

        results = [results[getindx(results, o)] for o in main_orderc]

        ax.errorbar(
            x=[
                (
                    r[0].replace("hval/", "").replace("_", " ").title()
                    if "camera" not in r[0]
                    else "Object Scale"
                )
                for r in results
            ],
            y=[r[1] for r in results],
            yerr=[r[2] for r in results],
            color="black",
            ls="",
        )
        sns.despine()
        plt.title(f"Category: {CLASSES16_IDX[lowest_class].title()}")
        plt.ylim(0, max_val)
        plt.xlabel("Transformation")
        plt.ylabel("Accuracy\n[16-way categorization]")
        plt.axhline(y=baseline.mean() * 100, linestyle="--", color="gray")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(figure_dir.joinpath("slide12b.png"), dpi=300)

        plt.figure()
        baseline = (
            self.get_baseline(image_class=highest_class)
            .groupby("model_name")["correctness"]
            .mean()
        )

        results = []
        for dataset in tqdm(self.datasets):
            if "object_rotation" in dataset:
                r = (
                    self.outputhandler.query(
                        **{
                            "image_class": highest_class,
                            "augmentation": dataset,
                            "model_name": list(PLOT_MODELS.keys()),
                            "x": 0,
                            "y": 0,
                        }
                    )
                    .groupby("model_name")["correctness"]
                    .mean()
                    * 100
                )
                results.append(
                    [
                        dataset + "\nin_plane",
                        r.mean(),
                        r.sem(),
                    ]
                )
                r = (
                    self.outputhandler.query(
                        **{
                            "image_class": highest_class,
                            "augmentation": dataset,
                            "model_name": list(PLOT_MODELS.keys()),
                            "z": 0,
                        }
                    )
                    .groupby("model_name")["correctness"]
                    .mean()
                    * 100
                )
                results.append(
                    [
                        dataset + "\nin_depth",
                        r.mean(),
                        r.sem(),
                    ]
                )
            else:
                r = (
                    self.outputhandler.query(
                        **{
                            "image_class": highest_class,
                            "augmentation": dataset,
                            "model_name": list(PLOT_MODELS.keys()),
                        }
                    )
                    .groupby("model_name")["correctness"]
                    .mean()
                    * 100
                )
                results.append(
                    [
                        dataset,
                        r.mean(),
                        r.sem(),
                    ]
                )

        figure_dir = FIGURES_DIR.joinpath("slide12")
        figure_dir.mkdir(parents=True, exist_ok=True)
        results = sorted(results, key=lambda l: l[1], reverse=True)
        ax = sns.barplot(
            x=[
                (
                    r[0].replace("hval/", "").replace("_", " ").title()
                    if "camera" not in r[0]
                    else "Object Scale"
                )
                for r in results
            ],
            y=[r[1] for r in results],
            facecolor="silver",
            order=main_order,
        )
        results = [results[getindx(results, o)] for o in main_orderc]
        ax.errorbar(
            x=[
                (
                    r[0].replace("hval/", "").replace("_", " ").title()
                    if "camera" not in r[0]
                    else "Object Scale"
                )
                for r in results
            ],
            y=[r[1] for r in results],
            yerr=[r[2] for r in results],
            color="black",
            ls="",
        )
        sns.despine()
        plt.title(f"Category: {CLASSES16_IDX[highest_class].title()}")
        plt.xlabel("Transformation")
        plt.ylim(0, max_val)
        plt.ylabel("Accuracy\n[16-way categorization]")
        plt.axhline(y=baseline.mean() * 100, linestyle="--", color="gray")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(figure_dir.joinpath("slide12c.png"), dpi=300)

    def slide13(
        self,
        models=[
            # 'convnext_small',
            "convnext_base",
            # 'convnext_base_in22ft1k',
            # 'convnext_large',
            # 'deit3_small_patch16_224',
            "deit3_base_patch16_224",
            # 'deit3_large_patch16_224',
            # 'deit3_base_patch16_224_in21ft1k',
            # 'deit3_large_patch16_224_in21ft1k',
            # 'deit3_small_patch16_224_in21ft1k',
            # 'convit_small',
            "convit_base",
        ],
        colors=["Blues", "Greens", "Oranges", "Purples", [90, 39, 41], "Reds"],
    ):
        self.outputhandler.load_all_csvs(models)
        fig, axes = plt.subplots(1, 3, sharey=True, figsize=(10, 4), dpi=300)
        plt.subplots_adjust(hspace=0.4)
        axes = axes.flat
        axes_idx = 0

        model_base_map = OrderedDict()
        for model in models:
            k = VSS_MODELS[model]["base"]
            if k in model_base_map:
                model_base_map[k].append(model)
            else:
                model_base_map[k] = [model]

        palette = OrderedDict()
        for j, (k, v) in enumerate(model_base_map.items()):
            if isinstance(colors[j], list):
                p = list(
                    create_seq_color_palette(
                        colors[j][0], colors[j][1], colors[j][2], len(v) + 1
                    )
                )
            else:
                p = list(sns.color_palette(colors[j], len(v) + 1))
            for i, model in enumerate(v):
                palette[model] = p[i]

        df = self.outputhandler.query(
            **{
                "augmentation": "hval/camera_distance",
                "model_name": list(models),
            }
        )
        df.loc[:, "correctness"] = df.loc[:, "correctness"] * 100
        l = df.groupby(["model_name", "camera_distance"]).correctness.mean()
        last = []
        for m in models:
            last.append(l[m][100.0])

        min_dash = min(last)
        max_dash = max(last)

        for dataset in tqdm(self.datasets, desc="Plotting"):
            d1 = dataset.replace("hval/", "").replace("_", " ").title()

            if "object_rotation" in dataset:
                d = d1 + "\nin_plane"
                df = self.outputhandler.query(
                    **{
                        "augmentation": dataset,
                        "model_name": list(VSS_MODELS.keys()),
                        "x": 0,
                        "y": 0,
                    }
                )

                df.loc[:, "correctness"] = df.loc[:, "correctness"] * 100

                axes[axes_idx].axhline(y=(1 / 16) * 100, linestyle="--", color="silver")
                axes[axes_idx].axhline(y=min_dash, linestyle="--", color="silver")
                axes[axes_idx].axhline(y=max_dash, linestyle="--", color="silver")

                sns.lineplot(
                    data=df,
                    x="z",
                    y="correctness",
                    hue="model_name",
                    dashes=False,
                    ax=axes[axes_idx],
                    palette=palette,
                    errorbar="se",
                    legend=False,
                )
                sns.despine()
                axes[axes_idx].set_xlabel(d + " (degrees)")

                axes_idx += 1

                d = d1 + "\nin_depth"
                dx = self.outputhandler.query(
                    **{
                        "augmentation": dataset,
                        "model_name": list(VSS_MODELS.keys()),
                        "z": 0,
                        "y": 0,
                    }
                )

                dy = self.outputhandler.query(
                    **{
                        "augmentation": dataset,
                        "model_name": list(VSS_MODELS.keys()),
                        "z": 0,
                        "x": 0,
                    }
                )

                dy["x"] = dy["y"]
                df = pd.concat([dx, dy])
                df.loc[:, "correctness"] = df.loc[:, "correctness"] * 100

                axes[axes_idx].axhline(y=(1 / 16) * 100, linestyle="--", color="silver")
                axes[axes_idx].axhline(y=min_dash, linestyle="--", color="silver")
                axes[axes_idx].axhline(y=max_dash, linestyle="--", color="silver")

                sns.lineplot(
                    data=df,
                    x="x",
                    y="correctness",
                    hue="model_name",
                    dashes=False,
                    ax=axes[axes_idx],
                    palette=palette,
                    errorbar="se",
                    legend=False,
                )
                sns.despine()
                axes[axes_idx].set_xlabel(d + " (degrees)")
            elif "hdri_change" in dataset:
                continue
            else:
                d = d1
                df = self.outputhandler.query(
                    **{
                        "augmentation": dataset,
                        "model_name": list(VSS_MODELS.keys()),
                    }
                )
                df.loc[:, "correctness"] = df.loc[:, "correctness"] * 100

                axes[axes_idx].axhline(y=(1 / 16) * 100, linestyle="--", color="silver")
                axes[axes_idx].axhline(y=min_dash, linestyle="--", color="silver")
                axes[axes_idx].axhline(y=max_dash, linestyle="--", color="silver")

                sns.lineplot(
                    data=df,
                    x="camera_distance",
                    y="correctness",
                    errorbar="se",
                    hue="model_name",
                    dashes=False,
                    ax=axes[axes_idx],
                    palette=palette,
                    legend=False,
                )
                sns.despine()
                axes[axes_idx].set_xlabel("Object Scale (%)")

            axes_idx += 1

        legend_elements = []
        for model in palette.keys():
            legend_elements.append(
                Patch(facecolor=palette[model], label=VSS_MODELS[model]["base"])
            )
        #
        lgd = plt.legend(
            title=None,
            ncol=3,
            loc="lower center",
            bbox_to_anchor=(-0.75, 1),
            handles=legend_elements,
            frameon=False,
        )

        axes[0].set_ylabel("Accuracy\n[16-way categorization]")
        # axes[6].set_ylabel('Accuracy')

        # plt.tight_layout()
        figure_dir = FIGURES_DIR.joinpath("transformations_figure")
        figure_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(
            figure_dir.joinpath("slide13.png"),
            dpi=300,
            bbox_extra_artists=(lgd,),
            bbox_inches="tight",
        )

    def slide14(
        self,
        models=[
            "convnext_small",
            "deit3_small_patch16_224",
            "convit_small",
            "convnext_base",
            "deit3_base_patch16_224",
            "convit_base",
            "convnext_large",
            "deit3_large_patch16_224",
        ],
        colors=["Blues", "Greens", "Oranges", "Purples", [90, 39, 41], "Reds"],
    ):
        self.outputhandler.load_all_csvs(models)
        fig, axes = plt.subplots(1, 3, sharey=True, figsize=(10, 4), dpi=300)
        plt.subplots_adjust(hspace=0.4)
        axes = axes.flat
        axes_idx = 0

        model_base_map = OrderedDict()
        for model in models:
            k = VSS_MODELS[model]["base"]
            if k in model_base_map:
                model_base_map[k].append(model)
            else:
                model_base_map[k] = [model]

        palette = OrderedDict()
        for j, (k, v) in enumerate(model_base_map.items()):
            if isinstance(colors[j], list):
                p = list(
                    create_seq_color_palette(
                        colors[j][0], colors[j][1], colors[j][2], len(v) + 1
                    )
                )
            else:
                p = list(sns.color_palette(colors[j], len(v) + 1))
            for i, model in enumerate(v):
                palette[model] = p[i]

        df = self.outputhandler.query(
            **{
                "augmentation": "hval/camera_distance",
                "model_name": list(models),
            }
        )
        df.loc[:, "correctness"] = df.loc[:, "correctness"] * 100
        l = df.groupby(["model_name", "camera_distance"]).correctness.mean()
        last = []
        for m in models:
            last.append(l[m][100.0])

        min_dash = min(last)
        max_dash = max(last)

        for dataset in tqdm(self.datasets, desc="Plotting"):
            d1 = dataset.replace("hval/", "").replace("_", " ").title()

            if "object_rotation" in dataset:
                d = d1 + "\nin_plane"
                df = self.outputhandler.query(
                    **{
                        "augmentation": dataset,
                        "model_name": list(VSS_MODELS.keys()),
                        "x": 0,
                        "y": 0,
                    }
                )

                df.loc[:, "correctness"] = df.loc[:, "correctness"] * 100

                axes[axes_idx].axhline(y=(1 / 16) * 100, linestyle="--", color="silver")
                axes[axes_idx].axhline(y=min_dash, linestyle="--", color="silver")
                axes[axes_idx].axhline(y=max_dash, linestyle="--", color="silver")

                sns.lineplot(
                    data=df,
                    x="z",
                    y="correctness",
                    hue="model_name",
                    dashes=False,
                    ax=axes[axes_idx],
                    palette=palette,
                    errorbar="se",
                    legend=False,
                )
                sns.despine()
                axes[axes_idx].set_xlabel(d + " (degrees)")

                axes_idx += 1

                d = d1 + "\nin_depth"
                dx = self.outputhandler.query(
                    **{
                        "augmentation": dataset,
                        "model_name": list(VSS_MODELS.keys()),
                        "z": 0,
                        "y": 0,
                    }
                )

                dy = self.outputhandler.query(
                    **{
                        "augmentation": dataset,
                        "model_name": list(VSS_MODELS.keys()),
                        "z": 0,
                        "x": 0,
                    }
                )

                dy["x"] = dy["y"]
                df = pd.concat([dx, dy])
                df.loc[:, "correctness"] = df.loc[:, "correctness"] * 100

                axes[axes_idx].axhline(y=(1 / 16) * 100, linestyle="--", color="silver")
                axes[axes_idx].axhline(y=min_dash, linestyle="--", color="silver")
                axes[axes_idx].axhline(y=max_dash, linestyle="--", color="silver")

                sns.lineplot(
                    data=df,
                    x="x",
                    y="correctness",
                    hue="model_name",
                    dashes=False,
                    ax=axes[axes_idx],
                    palette=palette,
                    errorbar="se",
                    legend=False,
                )
                sns.despine()
                axes[axes_idx].set_xlabel(d + " (degrees)")
            elif "hdri_change" in dataset:
                continue
            else:
                d = d1
                df = self.outputhandler.query(
                    **{
                        "augmentation": dataset,
                        "model_name": list(VSS_MODELS.keys()),
                    }
                )
                df.loc[:, "correctness"] = df.loc[:, "correctness"] * 100

                axes[axes_idx].axhline(y=(1 / 16) * 100, linestyle="--", color="silver")
                axes[axes_idx].axhline(y=min_dash, linestyle="--", color="silver")
                axes[axes_idx].axhline(y=max_dash, linestyle="--", color="silver")

                sns.lineplot(
                    data=df,
                    x="camera_distance",
                    y="correctness",
                    errorbar="se",
                    hue="model_name",
                    dashes=False,
                    ax=axes[axes_idx],
                    palette=palette,
                    legend=False,
                )
                sns.despine()
                axes[axes_idx].set_xlabel("Object Scale (%)")

            axes_idx += 1

        legend_elements = []
        for model in palette.keys():
            legend_elements.append(
                Patch(
                    facecolor=palette[model],
                    label=VSS_MODELS[model]["base"] + f' {VSS_MODELS[model]["size"]}',
                )
            )
        #
        lgd = plt.legend(
            title=None,
            ncol=3,
            loc="lower center",
            bbox_to_anchor=(-0.75, 1),
            handles=legend_elements,
            frameon=False,
        )

        axes[0].set_ylabel("Accuracy\n[16-way categorization]")
        # axes[6].set_ylabel('Accuracy')

        # plt.tight_layout()
        figure_dir = FIGURES_DIR.joinpath("transformations_figure")
        figure_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(
            figure_dir.joinpath("results_size.png"),
            dpi=300,
            bbox_extra_artists=(lgd,),
            bbox_inches="tight",
        )

    def slide15(
        self,
        models=[
            "deit3_small_patch16_224_in21ft1k",
            "deit3_small_patch16_224",
            "deit3_base_patch16_224_in21ft1k",
            "deit3_base_patch16_224",
            "deit3_large_patch16_224_in21ft1k",
            "deit3_large_patch16_224",
        ],
    ):
        self.outputhandler.load_all_csvs(models)
        fig, axes = plt.subplots(1, 3, sharey=True, figsize=(10, 4), dpi=300)
        plt.subplots_adjust(hspace=0.4)
        axes = axes.flat
        axes_idx = 0

        p = plt.cm.tab20(range(len(models) + 10))
        palette = OrderedDict()
        for i, model in enumerate(models):
            palette[model] = p[i + 10]

        df = self.outputhandler.query(
            **{
                "augmentation": "hval/camera_distance",
                "model_name": list(models),
            }
        )
        df.loc[:, "correctness"] = df.loc[:, "correctness"] * 100
        l = df.groupby(["model_name", "camera_distance"]).correctness.mean()
        last = []
        for m in models:
            last.append(l[m][100.0])

        min_dash = min(last)
        max_dash = max(last)

        for dataset in tqdm(self.datasets, desc="Plotting"):
            d1 = dataset.replace("hval/", "").replace("_", " ").title()

            if "object_rotation" in dataset:
                d = d1 + "\nin_plane"
                df = self.outputhandler.query(
                    **{
                        "augmentation": dataset,
                        "model_name": list(VSS_MODELS.keys()),
                        "x": 0,
                        "y": 0,
                    }
                )

                df.loc[:, "correctness"] = df.loc[:, "correctness"] * 100

                axes[axes_idx].axhline(y=(1 / 16) * 100, linestyle="--", color="silver")
                axes[axes_idx].axhline(y=min_dash, linestyle="--", color="silver")
                axes[axes_idx].axhline(y=max_dash, linestyle="--", color="silver")

                sns.lineplot(
                    data=df,
                    x="z",
                    y="correctness",
                    hue="model_name",
                    dashes=False,
                    ax=axes[axes_idx],
                    palette=palette,
                    errorbar="se",
                    legend=False,
                )
                sns.despine()
                axes[axes_idx].set_xlabel(d + " (degrees)")

                axes_idx += 1

                d = d1 + "\nin_depth"
                dx = self.outputhandler.query(
                    **{
                        "augmentation": dataset,
                        "model_name": list(VSS_MODELS.keys()),
                        "z": 0,
                        "y": 0,
                    }
                )

                dy = self.outputhandler.query(
                    **{
                        "augmentation": dataset,
                        "model_name": list(VSS_MODELS.keys()),
                        "z": 0,
                        "x": 0,
                    }
                )

                dy["x"] = dy["y"]
                df = pd.concat([dx, dy])
                df.loc[:, "correctness"] = df.loc[:, "correctness"] * 100

                axes[axes_idx].axhline(y=(1 / 16) * 100, linestyle="--", color="silver")
                axes[axes_idx].axhline(y=min_dash, linestyle="--", color="silver")
                axes[axes_idx].axhline(y=max_dash, linestyle="--", color="silver")

                sns.lineplot(
                    data=df,
                    x="x",
                    y="correctness",
                    hue="model_name",
                    dashes=False,
                    ax=axes[axes_idx],
                    palette=palette,
                    errorbar="se",
                    legend=False,
                )
                sns.despine()
                axes[axes_idx].set_xlabel(d + " (degrees)")
            elif "hdri_change" in dataset:
                continue
            else:
                d = d1
                df = self.outputhandler.query(
                    **{
                        "augmentation": dataset,
                        "model_name": list(VSS_MODELS.keys()),
                    }
                )
                df.loc[:, "correctness"] = df.loc[:, "correctness"] * 100

                axes[axes_idx].axhline(y=(1 / 16) * 100, linestyle="--", color="silver")
                axes[axes_idx].axhline(y=min_dash, linestyle="--", color="silver")
                axes[axes_idx].axhline(y=max_dash, linestyle="--", color="silver")

                sns.lineplot(
                    data=df,
                    x="camera_distance",
                    y="correctness",
                    errorbar="se",
                    hue="model_name",
                    dashes=False,
                    ax=axes[axes_idx],
                    palette=palette,
                    legend=False,
                )
                sns.despine()
                axes[axes_idx].set_xlabel("Object Scale (%)")

            axes_idx += 1

        legend_elements = []
        for model in palette.keys():
            legend_elements.append(
                Patch(
                    facecolor=palette[model],
                    label=VSS_MODELS[model]["base"]
                    + f' {VSS_MODELS[model]["size"]}'
                    + f' {VSS_MODELS[model]["dataset_size"]}M',
                )
            )
        #
        lgd = plt.legend(
            title=None,
            ncol=3,
            loc="lower center",
            bbox_to_anchor=(-0.75, 1),
            handles=legend_elements,
            frameon=False,
        )

        axes[0].set_ylabel("Accuracy\n[16-way categorization]")
        # axes[6].set_ylabel('Accuracy')

        # plt.tight_layout()
        figure_dir = FIGURES_DIR.joinpath("transformations_figure")
        figure_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(
            figure_dir.joinpath("slide15.png"),
            dpi=300,
            bbox_extra_artists=(lgd,),
            bbox_inches="tight",
        )

    def slide16(
        self,
        models=[
            "deit3_base_patch16_224",
            "beitv2_base_patch16_224",
            "deit3_large_patch16_224",
            "beitv2_large_patch16_224",
            "deit3_base_patch16_224_in21ft1k",
            "beitv2_base_patch16_224_22k",
            "deit3_large_patch16_224_in21ft1k",
            "beitv2_large_patch16_224_22k",
            "MoCoV3_vitB",
            "MoCoV3_vitS",
        ],
    ):
        self.outputhandler.load_all_csvs(models)
        fig, axes = plt.subplots(1, 3, sharey=True, figsize=(10, 4), dpi=300)
        plt.subplots_adjust(hspace=0.4)
        axes = axes.flat
        axes_idx = 0

        p = plt.cm.tab20(range(len(models)))
        palette = OrderedDict()
        for i, model in enumerate(models):
            palette[model] = p[i]

        df = self.outputhandler.query(
            **{
                "augmentation": "hval/camera_distance",
                "model_name": list(models),
            }
        )
        df.loc[:, "correctness"] = df.loc[:, "correctness"] * 100
        l = df.groupby(["model_name", "camera_distance"]).correctness.mean()
        last = []
        for m in models:
            last.append(l[m][100.0])

        min_dash = min(last)
        max_dash = max(last)

        for dataset in tqdm(self.datasets, desc="Plotting"):
            d1 = dataset.replace("hval/", "").replace("_", " ").title()

            if "object_rotation" in dataset:
                d = d1 + "\nin_plane"
                df = self.outputhandler.query(
                    **{
                        "augmentation": dataset,
                        "model_name": list(VSS_MODELS.keys()),
                        "x": 0,
                        "y": 0,
                    }
                )

                df.loc[:, "correctness"] = df.loc[:, "correctness"] * 100

                axes[axes_idx].axhline(y=(1 / 16) * 100, linestyle="--", color="silver")
                axes[axes_idx].axhline(y=min_dash, linestyle="--", color="silver")
                axes[axes_idx].axhline(y=max_dash, linestyle="--", color="silver")

                sns.lineplot(
                    data=df,
                    x="z",
                    y="correctness",
                    hue="model_name",
                    dashes=False,
                    ax=axes[axes_idx],
                    palette=palette,
                    errorbar="se",
                    legend=False,
                )
                sns.despine()
                axes[axes_idx].set_xlabel(d + " (degrees)")
                axes[axes_idx].axhline(y=(1 / 16) * 100, linestyle="--", color="gray")

                axes_idx += 1

                d = d1 + "\nin_depth"
                dx = self.outputhandler.query(
                    **{
                        "augmentation": dataset,
                        "model_name": list(VSS_MODELS.keys()),
                        "z": 0,
                        "y": 0,
                    }
                )

                dy = self.outputhandler.query(
                    **{
                        "augmentation": dataset,
                        "model_name": list(VSS_MODELS.keys()),
                        "z": 0,
                        "x": 0,
                    }
                )

                dy["x"] = dy["y"]
                df = pd.concat([dx, dy])
                df.loc[:, "correctness"] = df.loc[:, "correctness"] * 100

                axes[axes_idx].axhline(y=(1 / 16) * 100, linestyle="--", color="silver")
                axes[axes_idx].axhline(y=min_dash, linestyle="--", color="silver")
                axes[axes_idx].axhline(y=max_dash, linestyle="--", color="silver")

                sns.lineplot(
                    data=df,
                    x="x",
                    y="correctness",
                    hue="model_name",
                    dashes=False,
                    ax=axes[axes_idx],
                    palette=palette,
                    errorbar="se",
                    legend=False,
                )
                sns.despine()
                axes[axes_idx].axhline(y=(1 / 16) * 100, linestyle="--", color="gray")
                axes[axes_idx].set_xlabel(d + " (degrees)")
            elif "hdri_change" in dataset:
                continue
            else:
                d = d1
                df = self.outputhandler.query(
                    **{
                        "augmentation": dataset,
                        "model_name": list(VSS_MODELS.keys()),
                    }
                )
                df.loc[:, "correctness"] = df.loc[:, "correctness"] * 100

                axes[axes_idx].axhline(y=(1 / 16) * 100, linestyle="--", color="silver")
                axes[axes_idx].axhline(y=min_dash, linestyle="--", color="silver")
                axes[axes_idx].axhline(y=max_dash, linestyle="--", color="silver")

                sns.lineplot(
                    data=df,
                    x="camera_distance",
                    y="correctness",
                    errorbar="se",
                    hue="model_name",
                    dashes=False,
                    ax=axes[axes_idx],
                    palette=palette,
                    legend=False,
                )
                sns.despine()
                axes[axes_idx].set_xlabel("Object Scale (%)")
                axes[axes_idx].axhline(y=(1 / 16) * 100, linestyle="--", color="gray")

            axes_idx += 1

        legend_elements = []
        for model in palette.keys():
            legend_elements.append(
                Patch(
                    facecolor=palette[model],
                    label=f' {VSS_MODELS[model]["size"]}'
                    + f' {VSS_MODELS[model]["dataset_size"]}M '
                    + f' {VSS_MODELS[model]["learning_objective"]}',
                )
            )
        #
        lgd = plt.legend(
            title=None,
            ncol=len(models) // 2,
            loc="lower center",
            bbox_to_anchor=(-0.75, 1),
            handles=legend_elements,
            frameon=False,
        )

        axes[0].set_ylabel("Accuracy\n[16-way categorization]")
        # axes[6].set_ylabel('Accuracy')

        # plt.tight_layout()
        figure_dir = FIGURES_DIR.joinpath("transformations_figure")
        figure_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(
            figure_dir.joinpath("slide16.png"),
            dpi=300,
            bbox_extra_artists=(lgd,),
            bbox_inches="tight",
        )

    def slide17(
        self,
        models=[
            # 'convnext_small',
            "convnext_base",
            "convnext_base_in22ft1k",
            # 'convnext_large',
            # 'deit3_small_patch16_224',
            "deit3_base_patch16_224",
            # 'deit3_large_patch16_224',
            "deit3_base_patch16_224_in21ft1k",
            # 'deit3_large_patch16_224_in21ft1k',
            # 'deit3_small_patch16_224_in21ft1k',
            # 'convit_small',
            # 'convit_base',
        ],
        colors=["Blues", "Greens", "Oranges", "Purples", [90, 39, 41], "Reds"],
        cong={
            "outdoor": [
                "airplane",
                "bike",
                "bottle",
                "car",
                "elephant",
                "bear",
                "bird",
                "bear",
            ],
            "hybrid": ["cat", "dog", "oven", "chair"],
            "indoor": ["knife", "bottle", "keyboard", "clock"],
        },
        order=[
            "abandoned_factory_canteen_02_4k",
            "adams_place_bridge_4k",
            "small_hangar_01_4k",
            "storeroom_4k",
            "simons_town_harbour_4k",
            "stadium_01_4k",
            "stuttgart_suburbs_4k",
            "urban_street_01_4k",
        ],
    ):
        self.outputhandler.load_all_csvs(VSS_MODELS)
        fig = plt.figure(figsize=(6, 4), dpi=300)

        p = plt.cm.Dark2(range(len(list(cong.keys()))))
        palette = OrderedDict()
        for i, model in enumerate(list(cong.keys())):
            palette[model] = p[i]

        r = []
        for c, v in cong.items():
            r.append(
                self.outputhandler.query(
                    **{
                        "augmentation": "hval/hdri_change",
                        "image_class": [CLASSES16_IDX.index(i) for i in v],
                    }
                )
                .groupby(["hdri_name", "hdri_location"])["correctness"]
                .mean()
                .loc[order]
                .tolist()
            )

        sns.lineplot(
            np.array(r).transpose() * 100,
            dashes=False,
            errorbar="se",
            palette=p,
            legend=False,
        )
        sns.despine()

        legend_elements = []
        for model in palette.keys():
            legend_elements.append(Patch(facecolor=palette[model], label=model.title()))
        #
        lgd = plt.legend(
            title=None,
            ncol=3,
            loc="lower center",
            bbox_to_anchor=(0.5, 1),
            handles=legend_elements,
            frameon=False,
        )

        plt.ylabel("Accuracy\n[16-way categorization]")
        plt.ylim(top=100)
        # axes[6].set_ylabel('Accuracy')

        # plt.tight_layout()
        figure_dir = FIGURES_DIR.joinpath("transformations_figure")
        figure_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(
            figure_dir.joinpath("slide17.png"),
            dpi=300,
            bbox_extra_artists=(lgd,),
            bbox_inches="tight",
        )

    def figure1(self):
        self.outputhandler.load_all_csv()
        baseline = self.get_baseline().groupby("model_name")["correctness"].mean()
        results = []
        for dataset in tqdm(self.datasets):
            results.append(
                [
                    dataset,
                    (
                        self.outputhandler.query(
                            **{
                                "augmentation": dataset,
                                "model_name": list(PLOT_MODELS.keys()),
                            }
                        )
                        .groupby("model_name")["correctness"]
                        .mean()
                        - baseline
                    )
                    .dropna()
                    .mean()
                    * 100,
                ]
            )

        # results.append(
        #     [
        #         'imagenet',
        #         (self.outputhandler.query(
        #             **{
        #                 'augmentation': 'val/imagenet',
        #                 'model_name': list(PLOT_MODELS.keys())
        #             }
        #         ).groupby('model_name')['correctness'].mean() - baseline).dropna().mean() * 100
        #     ]
        # )
        #
        # results.append(
        #     [
        #         'objectnet',
        #         (self.outputhandler.query(
        #             **{
        #                 'augmentation': 'val/objectnet',
        #                 'model_name': list(PLOT_MODELS.keys())
        #             }
        #         ).groupby('model_name')['correctness'].mean() - baseline).dropna().mean() * 100
        #     ]
        # )

        print(
            tabulate(
                results,
                headers=["Dataset", "Average Accuracy Drop (%)"],
                tablefmt="grid",
            )
        )

        figure_dir = FIGURES_DIR.joinpath("summary_barplot")
        figure_dir.mkdir(parents=True, exist_ok=True)
        sns.barplot(
            x=[r[0] for r in results],
            y=[r[1] for r in results],
        )
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(figure_dir.joinpath("summary_barplot.png"), dpi=300)
        print(f"Figure saved to {figure_dir.joinpath('summary_barplot.png')}")

    def rename_labels(self, df):
        original = df.copy(True)
        for model in PLOT_MODELS.keys():
            df = df.replace(
                {"model_name": model},
                PLOT_MODELS[model]["name"],
            )
        return df, original

    def figure2(
        self,
    ):
        self.outputhandler.load_all_csv()
        baseline, _ = self.rename_labels(self.get_baseline())
        baseline.loc[:, "correctness"] = baseline.loc[:, "correctness"] * 100
        print("baseline computed")

        results, ori_res = self.rename_labels(
            self.outputhandler.query(
                **{
                    "augmentation": self.datasets,
                    "model_name": list(PLOT_MODELS.keys()),
                }
            )
        )
        results.loc[:, "correctness"] = results.loc[:, "correctness"] * 100
        print("results computed")

        # imagenet, _ = self.rename_labels(self.outputhandler.query(
        #     **{
        #         'augmentation': 'val/objectnet',
        #         'model_name': list(PLOT_MODELS.keys())
        #     }
        # ))
        #
        # imagenet.loc[:, 'correctness'] = imagenet.loc[:, 'correctness'] * 100
        # print('imagenet computed')

        order = (
            results.groupby("model_name")["correctness"]
            .mean()
            .reset_index()
            .sort_values("correctness")
        )
        ori_res = (
            ori_res.groupby("model_name")["correctness"]
            .mean()
            .reset_index()
            .sort_values("correctness")
        )

        model_bases_set = set()
        for k, v in PLOT_MODELS.items():
            model_bases_set.add(v["base"])
        model_bases_set = list(model_bases_set)
        model_bases_set.sort()

        cmap = sns.color_palette("tab10", len(model_bases_set))
        palette = {}
        for k, v in PLOT_MODELS.items():
            palette[v["name"]] = cmap[model_bases_set.index(v["base"])]

        plt.figure(figsize=(12, 6), dpi=300)
        ax1 = sns.barplot(
            data=baseline,
            x="model_name",
            y="correctness",
            color="grey",
            errorbar=None,
            order=order["model_name"],
        )
        ax2 = sns.barplot(
            data=results,
            x="model_name",
            y="correctness",
            errorbar=None,
            order=order["model_name"],
            palette=palette,
        )
        # ax = sns.pointplot(data=imagenet, x='model_name', y='correctness', join=False, color='xkcd:sky blue',
        #                    order=order['model_name'], errorbar=None, scale=.5)
        ax2.set(xlabel="Models", ylabel="Accuracy")
        ax2.set_ylim(0, 100)
        for item in ax2.get_xticklabels():
            item.set_rotation(90)
            item.set_fontsize(7)
        show_values_onbarplot(ax1)
        show_values_onbarplot(ax2)
        show_values_inbarplot(ax2.patches, order["model_name"].tolist(), ax2)

        legend_elements = []
        for base in model_bases_set:
            legend_elements.append(
                Patch(facecolor=cmap[model_bases_set.index(base)], label=base)
            )

        plt.legend(
            title=None,
            ncol=5,
            loc="lower center",
            bbox_to_anchor=(0.5, 1),
            handles=legend_elements,
            frameon=False,
        )
        plt.tight_layout()
        figure_dir = FIGURES_DIR.joinpath("performance_figure")
        figure_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(figure_dir.joinpath("performance.png"), dpi=300)
        print(f"Figure saved to {figure_dir.joinpath('performance.png')}")

    def write_mat(self):
        self.models = VSS_MODELS
        del self.models["participants"]
        self.outputhandler.load_all_csvs(self.models)
        res = (
            self.outputhandler.query(
                **{"augmentation": self.datasets, "model_name": list(VSS_MODELS.keys())}
            )
            .groupby("model_name")["correctness"]
            .mean()
        ).dropna()

        r = {}
        for model_name in list(res.keys()):
            r[model_name] = {"acc": res[model_name], **VSS_MODELS[model_name]}

        rr = {}
        for m in r.keys():
            rr[m[:30]] = r[m]

        figure_dir = FIGURES_DIR.joinpath("performance_figure")
        figure_dir.mkdir(parents=True, exist_ok=True)
        scipy.io.savemat(str(figure_dir.joinpath("all_aug.mat")), {"res": rr})

        for dataset in self.datasets:
            res = (
                self.outputhandler.query(
                    **{"augmentation": dataset, "model_name": list(VSS_MODELS.keys())}
                )
                .groupby("model_name")["correctness"]
                .mean()
            ).dropna()
            r = {}
            for model_name in list(res.keys()):
                r[model_name] = {"acc": res[model_name], **VSS_MODELS[model_name]}

            rr = {}
            for m in r.keys():
                rr[m[:30]] = r[m]

            scipy.io.savemat(
                figure_dir.joinpath(f'{dataset.replace("hval/", "")}.mat'), {"res": rr}
            )

    def figure3(
        self,
        arch_models=[
            "convnext_small",
            "convnext_base",
            "convnext_large",
            "tf_efficientnetv2_s",
            "tf_efficientnetv2_m",
            "tf_efficientnetv2_l",
            "convit_tiny",
            "convit_small",
            "convit_base",
            "deit3_small_patch16_224",
            "deit3_base_patch16_224",
            "deit3_large_patch16_224",
            "swinv2_tiny_window8_256",
            "swinv2_small_window8_256",
            "swinv2_base_window8_256",
            "mixer_b16_224",
            "mixer_l16_224",
        ],
        colors=["Blues", "Greens", "Oranges", "Purples", [90, 39, 41], "Reds"],
    ):
        self.outputhandler.load_all_csvs(arch_models)
        fig, axes = plt.subplots(2, 6, sharey=True, figsize=(12, 6), dpi=300)
        plt.subplots_adjust(hspace=0.4)
        axes = axes.flat
        axes_idx = 0

        model_base_map = OrderedDict()
        for model in arch_models:
            k = PLOT_MODELS[model]["base"]
            if k in model_base_map:
                model_base_map[k].append(model)
            else:
                model_base_map[k] = [model]

        palette = OrderedDict()
        for j, (k, v) in enumerate(model_base_map.items()):
            if isinstance(colors[j], list):
                p = list(
                    create_seq_color_palette(
                        colors[j][0], colors[j][1], colors[j][2], len(v) + 1
                    )
                )
            else:
                p = list(sns.color_palette(colors[j], len(v) + 1))
            for i, model in enumerate(v):
                palette[model] = p[i]

        for dataset in tqdm(self.datasets, desc="Plotting"):
            d = DATASET2PLOTTYPE[dataset]

            if d["type"] == "line":
                for variable in d["variables"]:
                    axes[axes_idx].set_title(d["title"], fontdict={"fontsize": 10})
                    if (
                        "object_rotation" in dataset
                        or "inplace_object_rotation" in dataset
                    ):
                        kwarg = {}
                        for v in d["variables"]:
                            if variable[0] != v[0]:
                                kwarg[v[0]] = 0.0

                        self.plot_lineplot(
                            axes[axes_idx],
                            dataset,
                            arch_models,
                            variable,
                            palette,
                            kwarg,
                        )
                    else:
                        self.plot_lineplot(
                            axes[axes_idx], dataset, arch_models, variable, palette
                        )
                    axes_idx += 1
            elif d["type"] == "bar":
                if "hdri_change" in dataset:
                    for variable in d["variables"]:
                        axes[axes_idx].set_title(
                            d["title"] + f' {variable[1].split(" ")[0]}',
                            fontdict={"fontsize": 10},
                        )
                        self.plot_barplot(
                            axes[axes_idx],
                            dataset,
                            arch_models,
                            palette,
                            hdri_location=variable[1].lower().split(" ")[0],
                        )
                        axes_idx += 1

                else:
                    axes[axes_idx].set_title(d["title"], fontdict={"fontsize": 10})
                    self.plot_barplot(axes[axes_idx], dataset, arch_models, palette)
                axes_idx += 1

        legend_elements = []
        for model in palette.keys():
            legend_elements.append(
                Patch(facecolor=palette[model], label=PLOT_MODELS[model]["name"])
            )
        #
        lgd = plt.legend(
            title=None,
            ncol=6,
            loc="lower center",
            bbox_to_anchor=(-2.5, 2.5),
            handles=legend_elements,
            frameon=False,
        )

        axes[0].set_ylabel("Accuracy")
        axes[6].set_ylabel("Accuracy")

        # plt.tight_layout()
        figure_dir = FIGURES_DIR.joinpath("transformations_figure")
        figure_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(
            figure_dir.joinpath("arch_transformations.png"),
            dpi=300,
            bbox_extra_artists=(lgd,),
            bbox_inches="tight",
        )
        print(f"Figure saved to {figure_dir.joinpath('arch_transformations.png')}")

    def figure4_0(
        self,
        arch_models=[
            "convnext_small_in22ft1k",
            "convnext_small",
            "convnext_base_in22ft1k",
            "convnext_base",
            "convnext_large_in22ft1k",
            "convnext_large",
            "deit3_small_patch16_224_in21ft1k",
            "deit3_small_patch16_224",
            "deit3_base_patch16_224_in21ft1k",
            "deit3_base_patch16_224",
            "deit3_large_patch16_224_in21ft1k",
            "deit3_large_patch16_224",
            "tf_efficientnetv2_s_in21ft1k",
            "tf_efficientnetv2_s",
            "tf_efficientnetv2_m_in21ft1k",
            "tf_efficientnetv2_m",
            "tf_efficientnetv2_l_in21ft1k",
            "tf_efficientnetv2_l",
        ],
    ):
        self.outputhandler.load_all_csv()
        fig, axes = plt.subplots(2, 6, sharey=True, figsize=(20, 8), dpi=300)
        plt.subplots_adjust(hspace=0.4)
        axes = axes.flat
        axes_idx = 0

        p = plt.cm.tab20(range(len(arch_models)))
        palette = OrderedDict()
        for i, model in enumerate(arch_models):
            palette[model] = p[i]

        for dataset in self.datasets:
            d = DATASET2PLOTTYPE[dataset]

            if d["type"] == "line":
                for variable in d["variables"]:
                    axes[axes_idx].set_title(d["title"], fontdict={"fontsize": 10})
                    if (
                        "object_rotation" in dataset
                        or "inplace_object_rotation" in dataset
                    ):
                        kwarg = {}
                        for v in d["variables"]:
                            if variable[0] != v[0]:
                                kwarg[v[0]] = 0.0

                        self.plot_lineplot(
                            axes[axes_idx],
                            dataset,
                            arch_models,
                            variable,
                            palette,
                            kwarg,
                        )
                    else:
                        self.plot_lineplot(
                            axes[axes_idx], dataset, arch_models, variable, palette
                        )
                    axes_idx += 1
            elif d["type"] == "bar":
                axes[axes_idx].set_title(d["title"], fontdict={"fontsize": 10})
                self.plot_barplot(axes[axes_idx], dataset, arch_models, palette)
                axes_idx += 1

        legend_elements = []
        for model in palette.keys():
            legend_elements.append(
                Patch(
                    facecolor=palette[model],
                    label=f"{PLOT_MODELS[model]['learning_objective']} ({PLOT_MODELS[model]['name']})",
                )
            )
        #
        lgd = plt.legend(
            title=None,
            ncol=9,
            loc="lower center",
            bbox_to_anchor=(-2.5, 2.5),
            handles=legend_elements,
            frameon=False,
        )

        axes[0].set_ylabel("Accuracy")
        axes[6].set_ylabel("Accuracy")

        # plt.tight_layout()
        figure_dir = FIGURES_DIR.joinpath("transformations_figure")
        figure_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(
            figure_dir.joinpath("data_transformations.png"),
            dpi=300,
            bbox_extra_artists=(lgd,),
            bbox_inches="tight",
        )

    def confusion_matricies(self):
        from sklearn.metrics import confusion_matrix

        self.models = VSS_MODELS
        models = list(self.models.keys())
        self.outputhandler.load_all_csvs(models)
        df = self.outputhandler.query(
            **{
                "model_name": list(self.models.keys()),
                "augmentation": ["hval/object_rotationX"],
            }
        )

        dfp = df[df["model_name"] == "participants"]
        dfp.image_class = dfp.image_class.apply(lambda x: CLASSES16_IDX[x])
        labels = dfp.predictions.unique()

        conv = confusion_matrix(dfp.image_class, dfp.predictions, labels=labels) / len(
            dfp.participantID.unique()
        )

        ax = sns.heatmap(
            conv,
            square=True,
            linewidths=0.5,
            cmap="Blues",
            # cbar=False
            # cbar_kws={"label": "Error Consistency"},
        )

        # ax.tick_params(labelsize=3)
        ax.axis("off")
        figure_dir = FIGURES_DIR.joinpath("confusion_matrix")
        figure_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(
            figure_dir.joinpath("human_confusion_matrix.svg"),
            dpi=300,
            bbox_inches="tight",
        )

        dfm = df[df["model_name"] != "participants"]
        dfm.image_class = dfm.image_class.apply(lambda x: CLASSES16_IDX[x[0]])
        dfm.predictions = dfm.predictions.apply(lambda x: CLASSES16_IDX[x])

        conv = confusion_matrix(dfm.image_class, dfm.predictions, labels=labels) / len(
            dfm.model_name.unique()
        )

        ax = sns.heatmap(
            conv,
            square=True,
            linewidths=0.5,
            cmap="Blues",
            cbar=False,
            # cbar_kws={"label": "Error Consistency"},
        )

        # ax.tick_params(labelsize=3)

        figure_dir = FIGURES_DIR.joinpath("confusion_matrix")
        figure_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(
            figure_dir.joinpath("models_confusion_matrix.png"),
            dpi=300,
            bbox_inches="tight",
        )

    def figure5(
        self,
        models=VSS_MODELS,
    ):
        self.models = models
        models = list(models.keys())
        self.outputhandler.load_all_csvs(models)
        df = self.outputhandler.query(
            **{
                "model_name": list(self.models.keys()),
                "augmentation": ["hval/object_rotationX"],
            }
        )

        ids = []
        par_idx = 0
        for i, row in df.iterrows():
            if row.participantID is None:
                continue
            if row.participantID not in ids:
                ids.append(row.participantID)
                par_idx += 1
            df.at[i, "model_name"] = f"Participant {ids.index(row.participantID) + 1}"

        from bioinfokit.analys import stat
        import re

        dfp = df[df["model_name"].str.contains("Participant")]
        dfp.correctness = dfp.correctness * 100
        dfp = dfp.groupby(["model_name", "x"], as_index=False).correctness.mean()
        # for i, row in dfp.iterrows():
        #     dfp.at[i, 'model_name'] = int(re.search(r'\d+', dfp.at[i, 'model_name']).group())

        res = stat()
        res.anova_stat(df=dfp, res_var="correctness", anova_model="correctness ~ C(x)")
        print(res.anova_summary)

        res = stat()
        res.tukey_hsd(
            df=dfp,
            res_var="correctness",
            xfac_var="x",
            anova_model="correctness ~ C(x)",
        )
        print(res.tukey_summary)

        models = list(df.model_name.unique())

        print("Preprocessing done...")

        def _compute_ec_mat():
            models_df = [None for _ in models]
            matrix = np.zeros([len(models), len(models)])
            for i, j in tqdm(getLowerTriangularIndices(len(models))):
                if models_df[i] is None:
                    models_df[i] = df[df["model_name"] == models[i]]

                if models_df[j] is None:
                    models_df[j] = df[df["model_name"] == models[j]]

                try:
                    matrix[i][j] = error_consistency(models_df[i], models_df[j])
                except:
                    print("error here")
                    matrix[i][j] = 0
            return matrix

        matrix = _compute_ec_mat()
        idx = np.concatenate(
            (
                np.arange(par_idx),
                np.argsort(matrix[par_idx:, :par_idx].mean(1))[::-1] + par_idx,
            )
        )
        models = np.array(models)[idx].tolist()
        matrix = _compute_ec_mat()

        for i, model in enumerate(models):
            if "Participant" in model:
                continue
            models[i] = (
                VSS_MODELS[model]["name"] + f' {VSS_MODELS[model]["dataset_size"]}M'
            )
        mask = np.triu(np.ones_like(matrix, dtype=bool))

        ax = sns.heatmap(
            matrix,
            mask=mask,
            square=True,
            linewidths=0.5,
            vmax=1,
            vmin=0,
            cmap="OrRd",
            # xticklabels=models,
            # yticklabels=models,
            cbar_kws={"label": "Error Consistency"},
        )

        # ax.tick_params(labelsize=3)
        ax.axis("off")
        ax.set(xlabel="Models", ylabel="Models")

        figure_dir = FIGURES_DIR.joinpath("error_consistency_figure")
        figure_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(
            figure_dir.joinpath("results_error_consistency.png"),
            dpi=300,
            bbox_inches="tight",
        )

    def compute_worst_3dmodels(
        self,
        # model_name='efficientnet_l2_noisy_student_475'
        model_name=None,
    ):
        figure_dir = FIGURES_DIR.joinpath("compute_worst_3dmodels")
        figure_dir.mkdir(parents=True, exist_ok=True)

        baseline = self.get_baseline(model_name=model_name)
        baseline.loc[:, "correctness"] = baseline.loc[:, "correctness"] * 100

        results = self.outputhandler.query(
            **{
                "augmentation": self.datasets,
                "model_name": (
                    list(PLOT_MODELS.keys()) if model_name is None else model_name
                ),
            }
        )
        # model3d_names = list(results.model_name3d.unique())
        results.loc[:, "correctness"] = results.loc[:, "correctness"] * 100

        order_res = (
            results.groupby(["model_name3d", "image_class"])["correctness"]
            .mean()
            .reset_index()
            .sort_values("correctness")
        )
        order_base = (
            baseline.groupby(["model_name3d", "image_class"])["correctness"]
            .mean()
            .reset_index()
            .sort_values("correctness")
        )

        plt.figure(figsize=(12, 6), dpi=300)
        ax = sns.barplot(
            data=results,
            x="model_name3d",
            y="correctness",
            order=order_res["model_name3d"],
        )
        ax.set(xlabel="3D Models", ylabel="Accuracy")
        ax.set_ylim(0, 100)
        for item in ax.get_xticklabels():
            item.set_rotation(90)
            item.set_fontsize(2)

        plt.tight_layout()
        plt.savefig(figure_dir.joinpath("performance_res.png"), dpi=300)

        plt.figure(figsize=(12, 6), dpi=300)
        ax = sns.barplot(
            data=baseline,
            x="model_name3d",
            y="correctness",
            order=order_res["model_name3d"],
        )
        ax.set(xlabel="3D Models", ylabel="Accuracy")
        ax.set_ylim(0, 100)
        for item in ax.get_xticklabels():
            item.set_rotation(90)
            item.set_fontsize(2)

        plt.tight_layout()
        plt.savefig(figure_dir.joinpath("performance_base.png"), dpi=300)
        print("Done")

    # Computing representation similarity
    def figure6(
        self,
        metric="cka",
    ):
        figure_dir = FIGURES_DIR.joinpath("representation_similarity_auglevel")
        figure_dir.mkdir(parents=True, exist_ok=True)

        models = next(os.walk(str(MODEL_CLS_DIR)))[1]
        augmentations = next(os.walk(str(MODEL_CLS_DIR.joinpath(models[0]))))[1]

        self.outputhandler.load_all_csvs(models)
        rdm = {}
        if os.path.exists(str(figure_dir.joinpath("rdm.p"))):
            rdm = pickle.load(open(str(figure_dir.joinpath("rdm.p")), "rb"))

        baseline_images = self.get_baseline(model_name=models).image_name.unique()
        baseline_images.sort()

        for a_idx, augmentation in tqdm(enumerate(augmentations)):
            for av_id, av_name in DATASET2PLOTTYPE[f"val_in/{augmentation}"][
                "variables"
            ]:
                for m_idx, model_name in enumerate(models):
                    print(augmentation, av_id, model_name)

                    if (
                        augmentation in rdm
                        and av_id in rdm[augmentation]
                        and model_name in rdm[augmentation][av_id]
                        and (rdm[augmentation][av_id][model_name] > 0).all().item()
                    ):
                        continue

                    if "hdri_change" in augmentation:
                        augmentation_csv = self.outputhandler.query(
                            **{
                                "augmentation": f"val_in/{augmentation}",
                                "model_name": [model_name],
                                "hdri_location": [av_name.split(" ")[0].lower()],
                            }
                        )
                        av_id = f"hdri_name"
                        augmentation_levels = augmentation_csv[av_id].unique()
                    elif "hdri_rotation" in augmentation:
                        augmentation_csv = self.outputhandler.query(
                            **{
                                "augmentation": f"val_in/{augmentation}",
                                "model_name": [model_name],
                                "hdri_name": ["ballroom_4k"],
                            }
                        )
                        augmentation_levels = augmentation_csv[av_id].unique()
                    elif "light_rotation" in augmentation:
                        if av_id == "sun_elevation":
                            augmentation_csv = self.outputhandler.query(
                                **{
                                    "augmentation": f"val_in/{augmentation}",
                                    "model_name": [model_name],
                                    "sun_azimuth": [0],
                                }
                            )
                        else:
                            augmentation_csv = self.outputhandler.query(
                                **{
                                    "augmentation": f"val_in/{augmentation}",
                                    "model_name": [model_name],
                                    "sun_elevation": [0],
                                }
                            )
                        augmentation_levels = augmentation_csv[av_id].unique()
                    elif "object_displacement" in augmentation:
                        if av_id == "x":
                            augmentation_csv = self.outputhandler.query(
                                **{
                                    "augmentation": f"val_in/{augmentation}",
                                    "model_name": [model_name],
                                    "y": [0.0417],
                                }
                            )
                        else:
                            augmentation_csv = self.outputhandler.query(
                                **{
                                    "augmentation": f"val_in/{augmentation}",
                                    "model_name": [model_name],
                                    "x": [0.0417],
                                }
                            )
                        augmentation_levels = augmentation_csv[av_id].unique()
                    elif "object_rotation" in augmentation:
                        if av_id == "x":
                            augmentation_csv = self.outputhandler.query(
                                **{
                                    "augmentation": f"val_in/{augmentation}",
                                    "model_name": [model_name],
                                    "y": [0.0],
                                    "z": [0.0],
                                }
                            )
                        elif av_id == "y":
                            augmentation_csv = self.outputhandler.query(
                                **{
                                    "augmentation": f"val_in/{augmentation}",
                                    "model_name": [model_name],
                                    "x": [0.0],
                                    "z": [0.0],
                                }
                            )
                        else:
                            augmentation_csv = self.outputhandler.query(
                                **{
                                    "augmentation": f"val_in/{augmentation}",
                                    "model_name": [model_name],
                                    "x": [0.0],
                                    "y": [0.0],
                                }
                            )
                        augmentation_levels = augmentation_csv[av_id].unique()
                    else:
                        augmentation_csv = self.outputhandler.query(
                            **{
                                "augmentation": f"val_in/{augmentation}",
                                "model_name": [model_name],
                            }
                        )
                        augmentation_levels = augmentation_csv[av_id].unique()
                    augmentation_levels.sort()

                    temp_rdm = get_representations(
                        model_name,
                        augmentation,
                        baseline_images,
                        augmentation_levels,
                        augmentation_csv,
                        av_id,
                        metric,
                    )

                    if "hdri_change" in augmentation:
                        av_id = f'hdri_name_{av_name.split(" ")[0].lower()}'

                    if augmentation not in rdm:
                        rdm[augmentation] = {}

                    if av_id not in rdm[augmentation]:
                        rdm[augmentation][av_id] = {}

                    if model_name not in rdm[augmentation][av_id]:
                        rdm[augmentation][av_id][model_name] = torch.zeros(
                            len(models), len(temp_rdm)
                        )

                    rdm[augmentation][av_id][model_name] = temp_rdm
                    rdm[augmentation][av_id]["augmentation_levels"] = (
                        augmentation_levels
                        if "material_change_rdm" not in augmentation
                        else list(range(1, 51))
                    )

                    pickle.dump(rdm, open(str(figure_dir.joinpath("rdm.p")), "wb"))

    def plot_rdm_figure(
        self,
    ):
        figure_dir = FIGURES_DIR.joinpath("representation_similarity_auglevel")
        figure_dir.mkdir(parents=True, exist_ok=True)

        rdm = pickle.load(open(str(figure_dir.joinpath("rdm.p")), "rb"))

        for augmentation in rdm.keys():
            for av_id in rdm[augmentation].keys():
                augmentation_heat = None
                plt.figure(figsize=(10, 10))
                for model_name in rdm[augmentation][av_id].keys():
                    if "augmentation_levels" in model_name:
                        continue
                    rep = rdm[augmentation][av_id][model_name]
                    if augmentation_heat is None:
                        augmentation_heat = rep.unsqueeze(0)
                    else:
                        augmentation_heat = torch.cat(
                            [augmentation_heat, rep.unsqueeze(0)], dim=0
                        )

                augmentation_levels = rdm[augmentation][av_id]["augmentation_levels"]
                del rdm[augmentation][av_id]["augmentation_levels"]

                ax = sns.heatmap(
                    augmentation_heat.numpy(),
                    xticklabels=augmentation_levels,
                    yticklabels=list(rdm[augmentation][av_id].keys()),
                    vmin=0,
                    vmax=1,
                )
                ax.set_title(augmentation + "_" + av_id)
                ax.tick_params(axis="x", rotation=90)
                plt.ylabel("Models")
                plt.xlabel(av_id)
                plt.tight_layout()
                plt.savefig(
                    figure_dir.joinpath(f'{augmentation + "_" + av_id}.png'), dpi=300
                )

        # Plotting
        # for idx, k in tqdm(enumerate(rdm.keys())):
        #     plt.figure(figsize=(10, 10))
        #     if 'object_rotation' in k:
        #         ax = sns.heatmap(rdm[k], xticklabels=np.linspace(0, 360, 50), yticklabels=models, vmin=0, vmax=1)
        #         xticks = np.linspace(0, 360, 50)
        #     elif 'object_displacement' in k:
        #         ax = sns.heatmap(rdm[k], xticklabels=np.linspace(-1, 1, 10), yticklabels=models, vmin=0, vmax=1)
        #         xticks = np.linspace(-1, 1, 10)
        #     elif 'camera_distance' in k:
        #         ax = sns.heatmap(rdm[k], xticklabels=np.linspace(0.3, 3, 50), yticklabels=models, vmin=0, vmax=1)
        #         xticks = np.linspace(0.3, 3, 50)
        #     elif 'light_intensity' in k:
        #         ax = sns.heatmap(rdm[k], xticklabels=np.linspace(0, 5, 50), yticklabels=models, vmin=0, vmax=1)
        #         xticks = np.linspace(0, 5, 50)
        #     else:
        #         ax = sns.heatmap(rdm[k], xticklabels=range(1, 51), yticklabels=models, vmin=0, vmax=1)
        #         xticks = list(range(1, 51))
        #
        #     fmt = lambda x: "{:.2f}".format(x)
        #     ax.set_xticklabels([fmt(i) for i in xticks], fontsize=6, rotation=90)
        #
        #     plt.ylabel('Models')
        #     plt.xlabel('Augmentation Level')
        #     plt.tight_layout()
        #     plt.savefig(figure_dir.joinpath(f'{k}.png'), dpi=300)

    def plot_barplot(
        self,
        ax,
        dataset,
        models,
        palette=None,
        hdri_location=None,
    ):
        if hdri_location is not None:
            df = self.outputhandler.query(
                augmentation=dataset,
                model_name=models,
                hdri_location=hdri_location,
            )
        else:
            df = self.outputhandler.query(
                augmentation=dataset,
                model_name=models,
            )

        df.loc[:, "correctness"] = df.loc[:, "correctness"] * 100

        order = (
            df.groupby("model_name")["correctness"]
            .mean()
            .reset_index()
            .sort_values("correctness")
        )

        a = sns.barplot(
            data=df,
            x="model_name",
            y="correctness",
            errorbar=None,
            order=order["model_name"],
            palette=palette,
            ax=ax,
        )
        a.set(xticklabels=[])
        a.set(xlabel=None)
        a.set(ylabel=None)

    def plot_lineplot(
        self,
        ax,
        dataset,
        models,
        x_variable="camera_distance",
        palette=None,
        kwarg={},
    ):
        df = self.outputhandler.query(augmentation=dataset, model_name=models)

        df.loc[:, "correctness"] = df.loc[:, "correctness"] * 100

        sns.lineplot(
            data=df,
            x=x_variable[0],
            y="correctness",
            hue="model_name",
            # marker='o',
            # markersize=3,
            dashes=False,
            ax=ax,
            palette=palette,
            legend=False,
        )
        ax.set_xlabel(x_variable[1])


if __name__ == "__main__":
    fire.Fire(Main)
