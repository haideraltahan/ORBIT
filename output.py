import os.path
import pickle
from pathlib import Path

import aiofiles as aiofiles
import pandas as pd
from oslo_concurrency import lockutils
from tqdm import tqdm

from constants import (
    MODEL_PERFORMANCES_DIR,
    OUTPUT_STATS_SAVE,
    LOCK_FILE_DIR,
    MODEL_CLS_DIR,
)


class OutputHandler(object):
    def __init__(self, load_all_csv=False):
        self.reset_local_csv()
        if load_all_csv:
            self.load_all_csv()

    def reset_local_csv(self):
        self._local_csv = pd.DataFrame()

    def load_all_csv(self):
        self._model_csv = pd.DataFrame()
        print("Loading all csv files from: ", MODEL_PERFORMANCES_DIR)
        dfs = []
        for file in tqdm(os.listdir(MODEL_PERFORMANCES_DIR)):
            if file.endswith(".f"):
                dfs.append(pd.read_feather(MODEL_PERFORMANCES_DIR.joinpath(file)))

        self._model_csv = pd.concat(dfs).reset_index(drop=True).round(4)

    def get_participants(self):
        return pd.read_feather(MODEL_PERFORMANCES_DIR.joinpath("participants.f"))

    def load_all_csvs(self, model_names):
        self._model_csv = pd.DataFrame()
        print("Loading all csv files from: ", MODEL_PERFORMANCES_DIR)
        dfs = []
        for model_name in model_names:
            file = MODEL_PERFORMANCES_DIR.joinpath(model_name + ".f")
            if file.exists():
                dfs.append(pd.read_feather(file))

        self._model_csv = pd.concat(dfs).reset_index(drop=True).round(4)

    @lockutils.synchronized("lock", external=True, lock_path=LOCK_FILE_DIR)
    def load_csv(self, model_name):
        file_name = str(MODEL_PERFORMANCES_DIR.joinpath(model_name + ".f"))

        # Load the csv if it exists
        if os.path.exists(file_name):
            self._model_csv = pd.read_feather(file_name)
        else:
            self._model_csv = pd.DataFrame()

    def get_csv(self):
        return self._model_csv

    def add_values(self, **kwargs):
        self._local_csv = pd.concat(
            [self._local_csv, pd.DataFrame(kwargs)]
        ).reset_index(drop=True)

    def query(self, **kwargs):
        if len(kwargs) == 0 or len(self._model_csv) == 0:
            return self._model_csv

        def create_compare(k, v):
            if "not_" in k:
                newk = k.replace("not_", "")
                return (
                    newk + "!='" + v + "'"
                    if isinstance(v, str)
                    else newk + "!=" + str(v)
                )
            return k + "=='" + v + "'" if isinstance(v, str) else k + "==" + str(v)

        expr = ""
        for i, (k, v) in enumerate(kwargs.items()):
            if isinstance(v, list):
                expr += "(" + " or ".join(create_compare(k, v_) for v_ in v) + ")"
            else:
                expr += create_compare(k, v)
            if i < len(kwargs.items()) - 1:
                expr += " and "
        return self._model_csv.query(expr)

    @lockutils.synchronized("lock", external=True, lock_path=LOCK_FILE_DIR)
    def delete_rows(self, model_name, **kwargs):
        file_name = str(MODEL_PERFORMANCES_DIR.joinpath(model_name + ".f"))

        # Load the csv if it exists
        if os.path.exists(file_name):
            self._model_csv = pd.read_feather(file_name)
        else:
            pass

        self._model_csv.drop(self.query(**kwargs).index, inplace=True)
        self._model_csv = self._model_csv.reset_index(drop=True)

        Path(MODEL_PERFORMANCES_DIR).mkdir(parents=True, exist_ok=True)
        self._model_csv.to_feather(file_name)

    def print_dataframe(self, **kwargs):
        df = self.query(**kwargs)
        print(
            df.groupby(["model_name"])["correctness"].mean(),
            df.groupby(["model_name"])["entropy"].mean(),
        )

    def check_if_computed(self, model_name, **kwargs):
        self.load_csv(model_name)
        return len(self.query(**kwargs))

    def check_if_computed_representations(self, model_name, augmentation):
        folder = MODEL_CLS_DIR.joinpath(model_name).joinpath(
            augmentation.replace("val_in/", "")
        )
        return len(list(folder.glob("**/*.p")))

    @lockutils.synchronized("lock", external=True, lock_path=LOCK_FILE_DIR)
    def save_csv(self, model_name):
        file_name = str(MODEL_PERFORMANCES_DIR.joinpath(model_name + ".f"))

        # Load the csv if it exists
        if os.path.exists(file_name):
            self._model_csv = pd.read_feather(file_name)
        else:
            self._model_csv = pd.DataFrame()

        # Add the local csv to the model csv
        self._model_csv = (
            pd.concat(
                [self._model_csv, self._local_csv.reset_index(drop=True)],
                axis=0,
                ignore_index=True,
            )
            .round(4)
            .reset_index(drop=True)
        )

        # Save the model csv
        Path(MODEL_PERFORMANCES_DIR).mkdir(parents=True, exist_ok=True)
        self._model_csv.to_feather(file_name)
        self.reset_local_csv()

    async def add_representations(
        self, model_name, augmentation, image_name, representation
    ):
        folder = MODEL_CLS_DIR.joinpath(model_name).joinpath(augmentation)
        folder.mkdir(parents=True, exist_ok=True)
        file = str(folder.joinpath(image_name + ".p"))
        async with aiofiles.open(file, "wb") as f:
            await f.write(pickle.dumps(representation))
