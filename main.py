import asyncio
import glob
import os
from pathlib import Path

import fire
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from matplotlib import pyplot as plt
from torch.distributions import Categorical
from torch.nn.functional import softmax, one_hot
from tqdm.auto import tqdm

from async_util import AsyncClass
from constants import GEIRHOS_MODELZOO, DATA_DIR
from output import OutputHandler
from util import (
    UnrealDataset,
    seed_everything,
    dict2list,
    TDWFolder,
    load_model,
    ImageFolderLMDB,
    ObjectNetFolder,
    MapTo16,
)


class Main(object):
    def __init__(
        self,
        set_split: str = "hval",
        dataset: str = "object_rotation_x",
        seed: int = 1337,
        num_workers=int(os.environ.get("SLURM_CPUS_PER_TASK") or 8),
        pre_download_models: bool = False,
    ):
        """Initialize Evaluator class

        Args:
            set_split (str, optional): _description_. Defaults to 'val_in'. Set split to evaluate on
            dataset (str, optional): _description_. Defaults to 'hdri_change'. Dataset to evaluate on
            seed (int, optional): _description_. Defaults to 1337. Seed for random number generator
            num_workers (_type_, optional): _description_. Defaults to int(os.environ.get("SLURM_CPUS_PER_TASK") or 40). Number of workers to use for data loading
            pre_download_models (bool, optional): _description_. Defaults to False. If True, download all models before starting the evaluation
        """

        print(f"num_workers: {num_workers}")
        self.set_split = set_split
        self.dataset = dataset

        self.seed = seed
        self.num_workers = num_workers
        self.dataset_name = "/".join([set_split, dataset])
        self.pre_download_models = pre_download_models

        seed_everything(self.seed)
        self.outputhandler = OutputHandler()
        self.dataset_path, dataset_exist = self.verify_dataset(dataset)
        # assert dataset_exist, f"Dataset {dataset} is not ready: {self.dataset_path}"

        sns.set_style("whitegrid")

    def print_table(
        self,
    ):
        self.outputhandler.print_dataframe(
            augmentation=self.dataset_name,
        )

    def delete_data(
        self,
        model_name: str = None,
    ):
        self.outputhandler.delete_rows(
            model_name=model_name, value=self.dataset_name, label="augmentation"
        )
        self.outputhandler.save_csv()

    def plot_barplot(self, groupby="model_name"):
        df = self.outputhandler.query(augmentation=self.dataset_name)

        plot = sns.barplot(
            data=df,
            x=groupby,
            y="correctness",
            order=df.groupby(groupby)["correctness"].mean().sort_values().index,
        )
        for item in plot.get_xticklabels():
            item.set_rotation(90)
        plt.tight_layout()
        plt.show()

    def plot_lineplot(self, x_variable="camera_distance", kwarg={}):
        results = pd.DataFrame(columns=["model_name", x_variable, "Accuracy"])
        x_range = list(
            self.outputhandler.query(augmentation=self.dataset_name)[
                x_variable
            ].unique()
        )
        x_range.sort()

        for x in x_range:
            if np.isnan(x):
                continue
            df = self.outputhandler.query(**{x_variable: x, **kwarg})

            grouped = df.groupby(["model_name"])["correctness"].mean()
            results = pd.concat(
                [
                    results,
                    pd.DataFrame(
                        {
                            "model_name": list(grouped.keys()),
                            x_variable: [x] * len(list(grouped.keys())),
                            "Accuracy": grouped.values * 100,
                        },
                        columns=["model_name", x_variable, "Accuracy"],
                    ),
                ]
            )
        sns.lineplot(
            data=results.reset_index(),
            x=x_variable,
            y="Accuracy",
            hue="model_name",
            marker="o",
            dashes=False,
        )
        plt.show()

    def verify_dataset(self, dataset_name):
        if "imagenet" in dataset_name:
            dataset_path = Path(os.path.join(DATA_DIR, dataset_name, "val", "data.mdb"))
            return dataset_path, dataset_path.exists()

        elif "objectnet" in dataset_name:
            dataset_path = Path(os.path.join(DATA_DIR, "objectnet", "images"))
            ext = "png"
        else:
            dataset_path = Path(
                os.path.join(DATA_DIR, "tdw", self.set_split, dataset_name)
            )
            ext = "png"
        if not dataset_path.exists():
            return dataset_path, False
        num_images = len(
            list(
                glob.glob(
                    dataset_path.joinpath(f"**/*.{ext}").__str__(), recursive=True
                )
            )
        )
        classes = next(os.walk(str(dataset_path)))[1]

        if num_images > 100 and len(classes) >= 16:
            return dataset_path, True

        return dataset_path, False

    def evaluate(
        self,
        models: list or str = "geirhos",
        device: str = "cuda",
        model_id: int = None,
        override: bool = False,
    ):
        ds = None
        if models == "geirhos":
            base_names, models = dict2list(GEIRHOS_MODELZOO)
        else:
            base_names, models = dict2list(models)
        assert len(models) > 0, "Please provide models to evaluate!"

        print("There are {} models to evaluate".format(len(models)))
        if model_id is not None:
            models = [models[model_id]]
            base_names = [base_names[model_id]]
            print("Evaluating only model {}".format(models[0]))

        if self.pre_download_models:
            for model in models:
                try:
                    model = load_model(model)
                except:
                    continue

        pbar = tqdm(zip(base_names, models), position=0, leave=True)
        for base_name, model in pbar:
            model_name = model
            pbar.set_description(f"Processing {model}")
            number_entries = self.outputhandler.check_if_computed(
                model_name=model_name, augmentation=self.dataset_name
            )
            model = load_model(model)
            if "imagenet" in self.dataset_name:
                # from datasets import load_dataset
                # transform = model.get_preprocess_transforms()
                # ds = load_dataset("mrm8488/ImageNet1K-val", split='train').map(lambda x: {'image': transform(x['image']), 'label': x['label']})
                if ds is not None:
                    ds.transform = model.get_preprocess_transforms()
                else:
                    ds = ImageFolderLMDB(
                        db_path=self.dataset_path,
                        transform=model.get_preprocess_transforms(),
                    )
            elif "pug" in self.dataset_name:
                ds = UnrealDataset(transform=model.get_preprocess_transforms())
            elif "objectnet" in self.dataset_name:
                ds = ObjectNetFolder(
                    db_path=self.dataset_path,
                    transform=model.get_preprocess_transforms(),
                )
            else:
                ds = TDWFolder(
                    db_path=self.dataset_path,
                    transform=model.get_preprocess_transforms(),
                )

            dl = torch.utils.data.DataLoader(
                ds,
                batch_size=model.get_batch_size(),
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=True,
                drop_last=False
            )

            if not override and number_entries == len(ds):
                print(f"{model_name} results are already computed, skipping...")
                continue
            elif override or number_entries > len(ds) or (0 < number_entries < len(ds)):
                print(f"Reseting results for {model_name}")
                self.outputhandler.delete_rows(
                    model_name=model_name, augmentation=self.dataset_name
                )

            if model is None:
                print(f"{model_name} does not exist in the currently supported models")
                continue

            for img, target, trans, model_name3d, image_name in tqdm(
                dl, position=1, leave=True
            ):
                img = img.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)
                with torch.no_grad():
                    logits = model.forward_batch(img).float()
                    pred = softmax(logits, dim=-1)

                if "objectnet" in self.dataset_name or "pug" in self.dataset_name:
                    correct = (
                        torch.bitwise_and(one_hot(pred.max(1)[1], 1000), target)
                        .sum(1)
                        .int()
                        .tolist()
                    )

                    _, top5 = pred.topk(5, 1, True, True)
                    correct_top5 = (
                        torch.bitwise_and(one_hot(top5, 1000).sum(1), target)
                        .sum(1)
                        .int()
                        .tolist()
                    )

                    target = target.tolist()
                elif "hval" in self.set_split:
                    pred = MapTo16()(pred)

                    correct = (pred.max(1)[1] == target).int().tolist()

                    _, top5 = pred.topk(5, 1, True, True)
                    correct_top5 = (
                        torch.bitwise_and(
                            one_hot(top5, 1000).sum(1), one_hot(target, 1000)
                        )
                        .sum(1)
                        .int()
                        .tolist()
                    )

                    target = [[x] for x in target.tolist()]

                else:
                    correct = (pred.max(1)[1] == target).int().tolist()

                    _, top5 = pred.topk(5, 1, True, True)
                    correct_top5 = (
                        torch.bitwise_and(
                            one_hot(top5, 1000).sum(1), one_hot(target, 1000)
                        )
                        .sum(1)
                        .int()
                        .tolist()
                    )

                    target = [[x] for x in target.tolist()]

                self.outputhandler.add_values(
                    model_class=[base_name] * len(target),
                    model_name=[model_name] * len(target),
                    # entropy=Categorical(probs=pred).entropy().tolist(),
                    image_class=target,
                    image_name=image_name,
                    model_name3d=model_name3d,
                    augmentation=[self.dataset_name] * len(target),
                    correctness=correct,
                    correctness_top5=correct_top5,
                    predictions=pred.max(1)[1].int().tolist(),
                    predictions_top5=top5.tolist(),
                    **trans,
                )

            self.outputhandler.save_csv(model_name)
        # self.print_table()

    async def compute_representations(
        self,
        models: list
        or str = [
            "swag_vit_l16_in1k",
            "deit3_large_patch16_224_in21ft1k",
            "beitv2_base_patch16_224",
            "beitv2_large_patch16_224",
            "beit_base_patch16_224",
            "beit_large_patch16_224",
            "convnext_large_in22ft1k",
            "efficientnet_l2_noisy_student_475",
            "MAE_vit_huge_ft1k",
            "vit_large_patch16_224_in21k",
            "vit_large_patch16_224",
        ],
        device: str = "cuda",
        model_id: int = None,
    ):
        if models == "geirhos":
            _, models = dict2list(GEIRHOS_MODELZOO)
        assert len(models) > 0, "Please provide models to evaluate!"

        print("There are {} models to evaluate".format(len(models)))
        if model_id is not None:
            models = [models[model_id]]
            print("Evaluating only model {}".format(models[0]))

        queue = AsyncClass(task_count=self.num_workers)

        assert "tdw" in str(
            self.dataset_path
        ), "Only TDW datasets are supported for representation extraction"

        pbar = tqdm(models, position=0, leave=True)
        for model in pbar:
            model_name = model
            pbar.set_description(f"Processing {model}")

            model = load_model(model)
            if model is None:
                print(f"{model_name} does not exist in the currently supported models")
                continue

            ds = TDWFolder(
                db_path=self.dataset_path, transform=model.get_preprocess_transforms()
            )

            dl = torch.utils.data.DataLoader(
                ds,
                batch_size=model.get_batch_size(),
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=True,
            )

            number_entries = self.outputhandler.check_if_computed_representations(
                model_name=model_name, augmentation=self.dataset_name
            )

            if number_entries == len(ds):
                print(f"{model_name} results are already computed, skipping...")
                continue

            for img, _, _, _, image_name in tqdm(dl, position=1, leave=True):
                img = img.to(device, non_blocking=True)
                with torch.no_grad():
                    representations = (
                        model.forward_batch(img, output="cls").detach().cpu()
                    )

                for i, rep in enumerate(representations):
                    queue.add_task(
                        self.outputhandler.add_representations(
                            model_name=model_name,
                            augmentation=self.dataset_name.replace("val_in/", ""),
                            image_name=image_name[i],
                            representation=rep,
                        )
                    )
                while queue.running_task_count > 0:
                    await asyncio.sleep(0.1)

            del model


if __name__ == "__main__":
    fire.Fire(Main)
