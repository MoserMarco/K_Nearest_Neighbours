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

            # 1. Tipo: prime 3 lettere maiuscole
            type_match = re.match(r'^([A-Z]{3})', name)
            model_type = type_match.group(1) if type_match else name[:3]

            # 2. Valore numerico dopo '=' (prima di spazio, virgola, parentesi o fine stringa)
            param_match = re.search(r'=([+-]?(?:\d+(?:\.\d+)?|\.\d+))(?=[\s,)]|$)', name)
            if param_match:
                param_val = (0, float(param_match.group(1)))
            else:
                # Se il parametro manca o non è numerico, va dopo quelli numerici
                param_val = (1, float('inf'))

            return (model_type, param_val, name)

        return sorted(models, key=parse_model_key)

    def obtain_datasets(self):

        raw_datasets = self.df['Dataset'].tolist()


        def parse_key(key):
            match = re.match(r'^(.*)_size_([0-9]+|full)_test_([0-9\.]+)$', str(key))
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
    def get_data_swapped(self):
        data = {(mod, dataset): [] for mod, dataset in itertools.product(self.models, self.datasets)}
        for (dataset, mod) , data_istance in self.data.items():
            data[( mod, dataset)] = data_istance
        return data
