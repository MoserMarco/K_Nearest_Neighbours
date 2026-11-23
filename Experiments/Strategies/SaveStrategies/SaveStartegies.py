
import pandas as pd
from Experiments.Strategies.SaveStrategies.BaseSaveStrategy import BaseSaverStrategy
from pathlib import Path

class CSVSaverStrategy(BaseSaverStrategy):
    """
    Concrete implementation to save data in CSV format (supports automatic append).
    """



    def save(self, data: dict, output_file) -> None:
        if not data:
            print("The dictionary is empty. No data to save.")
            return
        output_file += ".csv"

        ser = pd.Series(data)
        df = ser.unstack(level=1)
        df.index.name = "Dataset"

        file_path = Path(output_file)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        file_exists = file_path.exists()

        df.to_csv(
            file_path,
            mode='a' if file_exists else 'w',
            header=not file_exists,
            index=True
        )

