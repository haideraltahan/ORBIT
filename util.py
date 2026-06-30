import glob
import json
import logging
import os
import os.path
import pickle
import random
import re
from collections import OrderedDict
from pathlib import Path

import lmdb
import math
import numpy as np
import pandas as pd
import six
import timm
import torch
import torchvision.models as zoomodels
from PIL import Image
from torch.nn.functional import one_hot
from torch.utils.data import Dataset
from torchvision.datasets.folder import default_loader
from torchvision.transforms import transforms
from tqdm import tqdm

from constants import (
    DATA_DIR,
    PROJ_DIR,
    IMGNET_CLASSES_IDX,
    IMGNET_CLASSES_TDW,
    PLOT_MODELS,
    OBJECTNET_TO_IMAGENET_FILE,
    MODEL_CLS_DIR,
    CLASSES16_IDX,
    CLASS16_INTARGET,
)

logger = logging.getLogger(__name__)


def get_attributes(models, attributes):
    res = []
    for k, v in models.items():
        res.append([k] + [models[k][attribute] for attribute in attributes])

    return res


def get_dataset_path(dataset_name, set_split):
    if "imagenet" in dataset_name:
        return os.path.join(
            DATA_DIR, dataset_name, "val" if "val" in set_split else "train"
        )
    return os.path.join(DATA_DIR, "tdw", set_split, dataset_name)


def create_dataloader(dataset_path, batch_size, num_workers):
    ds = ImageFolderLMDB if "imagenet" in dataset_path else TDWFolder
    ds = ds(
        dataset_path,
        transform=transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=timm.data.constants.IMAGENET_DEFAULT_MEAN,
                    std=timm.data.constants.IMAGENET_DEFAULT_STD,
                ),
            ]
        ),
    )

    return torch.utils.data.DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def loads_data(buf):
    return pickle.loads(buf)


def show_values_onbarplot(axs, orient="v", space=0.01, fontsize="xx-small"):
    def _single(ax):
        if orient == "v":
            for p in ax.patches:
                _x = p.get_x() + p.get_width() / 2
                _y = p.get_y() + p.get_height() + (p.get_height() * 0.01)
                value = "{:.1f}".format(p.get_height())
                ax.text(
                    _x,
                    _y,
                    round(float(value)) if value != "nan" else 0,
                    ha="center",
                    fontsize=fontsize,
                )
        elif orient == "h":
            for p in ax.patches:
                _x = p.get_x() + p.get_width() + float(space)
                _y = p.get_y() + p.get_height() - (p.get_height() * 0.5)
                value = "{:.1f}".format(p.get_width())
                ax.text(
                    _x,
                    _y,
                    round(float(value)) if value != "nan" else 0,
                    ha="left",
                    fontsize=fontsize,
                )

    if isinstance(axs, np.ndarray):
        for idx, ax in np.ndenumerate(axs):
            _single(ax)
    else:
        _single(axs)


def create_seq_color_palette(r=90, g=39, b=41, n=5):
    vals = np.ones((n, 4))
    vals[:, 0] = np.linspace(r / 256, 1, n)
    vals[:, 1] = np.linspace(g / 256, 1, n)
    vals[:, 2] = np.linspace(b / 256, 1, n)
    return reversed(vals.tolist())


def show_values_inbarplot(rects, values, ax):
    xxs = []
    for rect, model in zip(rects, values):
        height = rect.get_height()
        _x = rect.get_x()
        if _x in xxs:
            continue
        else:
            xxs.append(_x)
        ax.text(
            _x + (rect.get_width() / 2.0) * 1.2,
            25 if height < 17 else 1,
            f'{PLOT_MODELS[model]["dataset_size"]}M : {PLOT_MODELS[model]["num_parameters"]}M',
            ha="center",
            va="bottom",
            rotation=90,
            color="black",
            fontsize=5,
        )


class ImageFolderLMDB(Dataset):
    def __init__(self, db_path, transform=None, target_transform=None):
        self.db_path = db_path
        self.env = lmdb.open(
            str(db_path),
            subdir=os.path.isdir(db_path),
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
        )
        with self.env.begin(write=False) as txn:
            self.length = loads_data(txn.get(b"__len__"))
            self.keys = loads_data(txn.get(b"__keys__"))

        pickle_file = Path(db_path).parent / "imagenet.pickle"

        if pickle_file.exists():
            with open(pickle_file, "rb") as handle:
                a = pickle.load(handle)
            self.files = a
        else:
            self.files = []
            for i in tqdm(range(self.length)):
                with self.env.begin(write=False) as txn:
                    byteflow = txn.get(self.keys[i])

                _, target = loads_data(byteflow)
                target = IMGNET_CLASSES_IDX[target]
                if target in IMGNET_CLASSES_TDW:
                    self.files.append(i)

            with open(pickle_file, "wb") as handle:
                pickle.dump(self.files, handle, protocol=pickle.HIGHEST_PROTOCOL)
        
        self.length = len(self.files)
        self.transform = transform
        self.target_transform = target_transform

    def __getitem__(self, index):
        env = self.env
        with env.begin(write=False) as txn:
            byteflow = txn.get(self.keys[self.files[index]])

        unpacked = loads_data(byteflow)

        # load img
        imgbuf = unpacked[0]
        buf = six.BytesIO()
        buf.write(imgbuf)
        buf.seek(0)
        img = Image.open(buf).convert("RGB")

        # load label
        target = unpacked[1]

        if self.transform is not None:
            img = self.transform(img)

        im2arr = np.array(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        # return img, target
        return im2arr, target, {}, "", ""

    def __len__(self):
        return self.length

    def __repr__(self):
        return self.__class__.__name__ + " (" + self.db_path + ")"


class TDWFolder(Dataset):
    def __init__(self, db_path, transform=None, target_transform=None):
        super(TDWFolder, self).__init__()

        self.files = OrderedDict()

        for i, file in enumerate(
            glob.glob(os.path.join(db_path, "*/*/*.png"), recursive=True)
        ):

            tmp = Path(file).parts
            transformation = pd.read_csv(Path(file).parent / "result.csv")
            model_name = ".".join(tmp[-1].split(".")[0:-1])
            transformations = transformation[transformation.id == int(model_name)].drop(
                columns=["id"]
            )
            if file not in self.files and "11" not in tmp[-2]:
                self.files[file] = {
                    "image_name": model_name,
                    "model_path": file,
                    "model_name": tmp[-2],
                    "class_idx": (
                        IMGNET_CLASSES_IDX.index(tmp[-3])
                        if "hval" not in str(db_path)
                        else CLASSES16_IDX.index(tmp[-3])
                    ),
                    "transformation": {
                        x: transformations[x].values[0] for x in transformations.columns
                    },
                }

        self.transform = transform
        self.target_transform = target_transform

    def __getitem__(self, index):
        k = list(self.files.keys())[index]
        img = default_loader(self.files[k]["model_path"])
        if self.transform is not None:
            img = self.transform(img)

        # load label
        target = self.files[k]["class_idx"]
        if self.target_transform is not None:
            target = self.target_transform(target)

        return (
            img,
            target,
            self.files[k]["transformation"],
            self.files[k]["model_name"],
            self.files[k]["image_name"],
        )

    def __len__(self):
        return len(self.files.keys())


class MapTo16:
    def __init__(self, aggregation_function=None, device="cpu"):
        self.device = device
        if aggregation_function is None or aggregation_function == "mean":
            aggregation_function = torch.mean
        elif aggregation_function == "sum":
            aggregation_function = torch.sum
        elif aggregation_function == "max":
            aggregation_function = torch.amax
        else:
            raise NotImplementedError(
                "supported functions are mean (Default), max, and sum"
            )

        self.aggregation_function = aggregation_function

    def __call__(self, modeloutput):
        mindicies = list(CLASS16_INTARGET.values())
        mapoutput = torch.empty(modeloutput.size(0), len(mindicies)).to(
            modeloutput.device
        )
        for ind, vals in enumerate(mindicies):
            mapoutput[:, ind] = self.aggregation_function(
                torch.index_select(
                    modeloutput, 1, torch.tensor(vals, device=modeloutput.device)
                ),
                1,
            )
        return mapoutput


import torch
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import os


class UnrealDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        csv_path=str(DATA_DIR / "PUG_ImageNet" / "labels_pug_imagenet.csv"),
        images_folder=str(DATA_DIR / "PUG_ImageNet"),
        transform=None,
    ):
        self.df = pd.read_csv(csv_path)
        self.df.astype(str)
        self.images_folder = images_folder
        self.transform = transform
        self.classes = list(self.df["character_label"].unique())
        self.classes.sort()
        self.classes_ = self.classes.copy()
        self.classes = [x.replace("_", " ").lower() for x in self.classes]
        import json

        # This is the file that map the PUG: ImageNet class indexes (from 0 to 151) to the real ImageNet classes (up to 1000)
        with open(PROJ_DIR / "class_to_imagenet_idx.json") as f:
            self.labels = json.load(f)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        filename = self.df["filename"][index]
        label = self.df["character_label"][index]
        image = Image.open(os.path.join(self.images_folder, filename))
        if self.transform is not None:
            image = self.transform(image)

        target = self.labels[label]
        if len(target) > 1:
            target = one_hot(torch.LongTensor(target), 1000).squeeze().sum(0)
        else:
            target = one_hot(torch.LongTensor(target), 1000).squeeze()
        return image, target, {}, "", ""


class ObjectNetFolder(Dataset):
    def __init__(self, db_path, transform=None, target_transform=None):
        super(ObjectNetFolder, self).__init__()

        with open(OBJECTNET_TO_IMAGENET_FILE) as f:
            object_to_imagenet = json.load(f)

        self.files = []
        for i, file in enumerate(
            glob.glob(os.path.join(db_path, "*/*.png"), recursive=True)
        ):
            tmp = Path(file).parts
            target = tmp[-2]
            self.files.append([file, object_to_imagenet[target][1]])

        self.transform = transform
        self.target_transform = target_transform

    def __getitem__(self, index):
        img = default_loader(self.files[index][0])
        if self.transform is not None:
            img = self.transform(img)

        # load label
        target = self.files[index][1]
        if len(target) > 1:
            target = one_hot(torch.LongTensor(target), 1000).squeeze().sum(0)
        else:
            target = one_hot(torch.LongTensor(target), 1000).squeeze()

        target = target.int()
        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target, {}, "", ""

    def __len__(self):
        return len(self.files)


def dict2list(dictionary):
    re = []
    base_names = []
    for k, val in dictionary.items():
        re += val
        base_names += [k] * len(val)
    return base_names, re


def load_model(model_name, *args):
    from models_zoo import list_models, pytorch_model_zoo

    if model_name in zoomodels.__dict__:
        model = eval("pytorch_model_zoo.model_pytorch")(model_name, *args)
    elif model_name in list_models("pytorch"):
        model = eval(f"pytorch_model_zoo.{model_name}")(model_name, *args)
    # elif model_name in timm.list_models(pretrained=True):
    #     model = timm.create_model(model_name, pretrained=True, *args)
    else:
        return None
    return model


class CudaCKA(object):
    def __init__(self, device):
        self.device = device

    def centering(self, K):
        n = K.shape[0]
        unit = torch.ones([n, n], device=self.device)
        I = torch.eye(n, device=self.device)
        H = I - unit / n
        return torch.matmul(torch.matmul(H, K), H)

    def rbf(self, X, sigma=None):
        GX = torch.matmul(X, X.T)
        KX = torch.diag(GX) - GX + (torch.diag(GX) - GX).T
        if sigma is None:
            mdist = torch.median(KX[KX != 0])
            sigma = math.sqrt(mdist)
        KX *= -0.5 / (sigma * sigma)
        KX = torch.exp(KX)
        return KX

    def kernel_HSIC(self, X, Y, sigma):
        return torch.sum(
            self.centering(self.rbf(X, sigma)) * self.centering(self.rbf(Y, sigma))
        )

    def linear_HSIC(self, X, Y):
        L_X = torch.matmul(X, X.T)
        L_Y = torch.matmul(Y, Y.T)
        return torch.sum(self.centering(L_X) * self.centering(L_Y))

    def linear_CKA(self, X, Y):
        hsic = self.linear_HSIC(X, Y)
        var1 = torch.sqrt(self.linear_HSIC(X, X))
        var2 = torch.sqrt(self.linear_HSIC(Y, Y))

        return hsic / (var1 * var2)

    def kernel_CKA(self, X, Y, sigma=None):
        hsic = self.kernel_HSIC(X, Y, sigma)
        var1 = torch.sqrt(self.kernel_HSIC(X, X, sigma))
        var2 = torch.sqrt(self.kernel_HSIC(Y, Y, sigma))
        return hsic / (var1 * var2)


def error_consistency_(expected_consistency, observed_consistency):
    """Return error consistency as measured by Cohen's kappa."""

    assert expected_consistency >= 0.0
    assert expected_consistency <= 1.0
    assert observed_consistency >= 0.0
    assert observed_consistency <= 1.0

    if observed_consistency == 1.0:
        return 1.0
    else:
        return (observed_consistency - expected_consistency) / (
            1.0 - expected_consistency
        )


def getLowerTriangularIndices(n):
    return zip(*np.tril_indices(n))


def error_consistency(model1_df, model2_df):
    """Return error consistency"""

    assert len(model1_df) == len(model2_df), print(
        f"{len(model1_df)} and {len(model2_df)}"
    )

    p1 = model1_df["correctness"].mean()
    p2 = model2_df["correctness"].mean()
    expected_consistency = p1 * p2 + (1 - p1) * (1 - p2)

    # sort such that all trials are in the same order
    df1 = model1_df.sort_values(by=["augmentation", "image_name"])
    df2 = model2_df.sort_values(by=["augmentation", "image_name"])
    df1 = df1.reset_index()
    df2 = df2.reset_index()
    assert df1["image_name"].equals(df2["image_name"]), print(f"Not Equal image names")
    observed_consistency = (df1.correctness == df2.correctness).sum() / len(df1)

    error_consistency = error_consistency_(
        expected_consistency=expected_consistency,
        observed_consistency=observed_consistency,
    )

    return error_consistency


def load_pickle(file):
    return pickle.load(open(file, "rb"))


def load_model_representation(files):
    files.sort()

    representations = None
    for file in files:
        rep = load_pickle(file)
        if representations is None:
            representations = rep.unsqueeze(0)
        else:
            if rep.shape[-1] != representations.shape[-1]:
                continue
            representations = torch.cat([representations, rep.unsqueeze(0)], dim=0)

    return representations


def get_representation_files(model, augmentation, aug_level):
    files = []
    for file in glob.glob(
        str(MODEL_CLS_DIR.joinpath(augmentation, model, "**/*.p")), recursive=True
    ):
        if aug_level in file and augmentation in file:
            files.append(file)
    return files


def list2dict(nums, axis, default_values):
    res = {}
    for num in nums:
        temp_nums = [float(x) for x in re.findall("[-+]?\d+\.\d+", num)]
        if default_values(temp_nums):
            continue
        if temp_nums[axis] not in res:
            res[temp_nums[axis]] = [num]
        else:
            res[temp_nums[axis]].append(num)
    return res


def load_representations(model_name, augmentation_name, image_names):
    representations = None
    for image_name in image_names:
        file = MODEL_CLS_DIR.joinpath(model_name, augmentation_name, image_name + ".p")
        rep = load_pickle(file)
        if representations is None:
            representations = rep.unsqueeze(0)
        else:
            if rep.shape[-1] != representations.shape[-1]:
                continue
            representations = torch.cat([representations, rep.unsqueeze(0)], dim=0)

    return representations


def get_representations(
    model_name,
    augmentation,
    baseline_images,
    augmentation_levels,
    augmentation_csv,
    augmentation_variable_id,
    metric,
):
    if metric == "cka":
        metric = CudaCKA("cuda").linear_CKA
    else:
        raise NotImplementedError(f"{metric} is not implemented")

    results = torch.ones(len(augmentation_levels))
    baseline_representations = load_representations(
        model_name, "object_rotation", baseline_images
    ).cuda()

    if "material_change_rdm" in augmentation:
        augmentation_levels = set([int(x.split("_")[-1]) for x in augmentation_levels])
        models_3d = augmentation_csv.model_name3d.unique()

    for i, aug_level in tqdm(enumerate(augmentation_levels)):
        if "material_change_rdm" in augmentation:
            aug_images = ["_".join([x, str(aug_level)]) for x in models_3d]
        else:
            aug_images = augmentation_csv.loc[
                augmentation_csv[augmentation_variable_id] == aug_level
            ].image_name.unique()
        aug_images.sort()
        aug_representations = load_representations(
            model_name, augmentation, aug_images
        ).cuda()
        results[i] = metric(baseline_representations, aug_representations)

    return results


def get_model_aug_representation_sim(
    model, augmentation, augmentation_name, aug_levels, metric, num_views
):
    sim_metric = CudaCKA("cuda")
    res = torch.ones(len(aug_levels))
    baseline_files = get_representation_files(model, augmentation, aug_levels[0])
    if "object_rotation" in augmentation_name:
        baseline_files = baseline_files[::3]
    elif "object_displacement" in augmentation_name:
        baseline_files = get_representation_files(model, augmentation, "x0.0434y0.0434")
    elif "light_rotation" in augmentation_name:
        baseline_files = get_representation_files(
            model, augmentation, "sun_elevation10.0000sun_azimuth0.0000"
        )
    baseline = load_model_representation(baseline_files).cuda()

    if len(aug_levels) > num_views:
        if "object_rotation" in augmentation_name:

            def get_all_views(axis, string):
                return float(re.findall("\d+\.\d+", string)[axis]) > 0

            res = {
                "x": torch.ones(num_views),
                "y": torch.ones(num_views),
                "z": torch.ones(num_views),
            }
        elif "object_displacement" in augmentation_name:

            def defualt_values(values):
                defau = re.findall("[-+]?\d+\.\d+", "x0.0434y0.0434")
                return values[0] == float(defau[0]) and values[1] == float(defau[1])

            res = {
                "x": torch.ones(num_views),
                "y": torch.ones(num_views),
            }
        elif "light_rotation" in augmentation_name:

            def defualt_values(values):
                defau = re.findall(
                    "[-+]?\d+\.\d+", "sun_elevation10.0000sun_azimuth0.0000"
                )
                return values[0] == float(defau[0]) and values[1] == float(defau[1])

            res = {
                "sun_elevation": torch.ones(num_views),
                "sun_azimuth": torch.ones(num_views),
            }

        for i, (k, v) in enumerate(res.items()):
            if "object_rotation" in augmentation_name:
                temp_aug_levels = list(
                    filter(lambda x: get_all_views(i, x), aug_levels)
                )
                temp_aug_levels.sort(
                    key=lambda x: float(re.findall("[-+]?\d+\.\d+", x)[i])
                )
                for idx in range(0, len(temp_aug_levels)):
                    temp_files = get_representation_files(
                        model, augmentation, temp_aug_levels[idx]
                    )
                    temp_rep = load_model_representation(temp_files).cuda()
                    res[k][idx + 1] = (
                        sim_metric.linear_CKA(baseline, temp_rep).detach().cpu().item()
                    )
            elif augmentation_name in ["object_displacement", "light_rotation"]:
                temp_aug_levels = list2dict(aug_levels, i, defualt_values)
                temp_aug_levels = dict(
                    sorted(temp_aug_levels.items(), key=lambda x: x[0])
                )
                for idx, (k2, v2) in enumerate(temp_aug_levels.items()):
                    temp_res = []
                    v2.sort(key=lambda x: float(re.findall("[-+]?\d+\.\d+", x)[i]))
                    for idx_ in range(0, len(v2)):
                        temp_files = get_representation_files(
                            model, augmentation, v2[idx_]
                        )
                        temp_rep = load_model_representation(temp_files).cuda()
                        temp_res.append(
                            sim_metric.linear_CKA(baseline, temp_rep)
                            .detach()
                            .cpu()
                            .item()
                        )
                    res[k][idx] = np.array(temp_res).mean()
    else:
        for idx in range(1, len(aug_levels)):
            temp_files = get_representation_files(model, augmentation, aug_levels[idx])
            temp_rep = load_model_representation(temp_files).cuda()
            res[idx] = sim_metric.linear_CKA(baseline, temp_rep).detach().cpu().item()
    return res


def get_representation_sim(model1, model2):
    model1_rep = load_model_representation(model1)
    model2_rep = load_model_representation(model2)
    pass
