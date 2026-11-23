import pandas as pd
import re

import itertools

class ExperimentDataManager:


    def __init__(self, filepath):
        self.df = pd.read_csv(filepath)
        self.models = self.obtain_models()
        self.datasets = self.obtain_datasets()
        self.data = self.obtain_data()



    def obtain_models(self):
        models = list(self.df.columns)[1:]

        def parse_model_key(model):
            name = str(model)


            type_match = re.match(r'^([A-Z]{3})', name)
            model_type = type_match.group(1) if type_match else name[:3]

            param_match = re.search(r'=([+-]?(?:\d+(?:\.\d+)?|\.\d+))(?=[\s,)]|$)', name)
            if param_match:
                param_val = (0, float(param_match.group(1)))
            else:

                param_val = (1, float('inf'))

            return (model_type, param_val, name)

        return sorted(models, key=parse_model_key)

    def obtain_datasets(self):

        raw_datasets = self.df['Dataset'].tolist()


        def parse_key(key):
            match = re.match(r'^(.*)_train_([0-9]+|full)_test_([0-9\.]+)$', str(key))
            if match:
                ds_name, limit_str, test_size_str = match.groups()
                limit_val = float('inf') if limit_str == 'full' else int(limit_str)
                test_size_val = float(test_size_str)
                return (ds_name, limit_val, test_size_val)

            return (str(key), 0, 0.0)


        unique_datasets = list(dict.fromkeys(raw_datasets))
        return sorted(unique_datasets, key=parse_key)

    def obtain_data(self):
        data = {(dataset, mod): [] for dataset, mod in itertools.product(self.datasets, self.models)}
        for target_dataset in self.datasets:
            for model in self.models:
                data[(target_dataset, model)] = self.df.loc[
                    self.df['Dataset'] == target_dataset, model
                ].tolist()

        return data

    def get_datasets(self):

        return self.datasets

    def get_models(self):

        return self.models

    def get_data(self):

        return self.data

    def get_data_swapped(self, models_list=None , datasets_list=None):

        first_set = set(models_list) if models_list is not None else None
        second_set = set(datasets_list) if datasets_list is not None else None

        data = {
            (mod, dataset): []
            for mod, dataset in itertools.product(self.models, self.datasets)
        }
        for (dataset, mod), data_instance in self.data.items():
            swapped_key = (mod, dataset)
            ok_first = first_set is None or mod in first_set
            ok_second = second_set is None or dataset in second_set

            if ok_first and ok_second:
                data[swapped_key] = data_instance
        return data

    def get_data(self, datasets_list=None, models_list=None):
        first_set = set(datasets_list) if datasets_list is not None else None
        second_set = set(models_list) if models_list is not None else None


        result = {}
        for key, value in self.data.items():
            first, second = key
            ok_first = first_set is None or first in first_set
            ok_second = second_set is None or second in second_set

            if ok_first and ok_second:
                result[key] = value
        return result
