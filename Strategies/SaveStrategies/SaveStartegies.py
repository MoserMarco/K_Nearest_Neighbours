import os
import pandas as pd
from Strategies.SaveStrategies.BaseSaveStrategy import BaseSaverStrategy


class CSVSaverStrategy(BaseSaverStrategy):
    """
    Concrete implementation to save data in CSV format (supports automatic append).
    """

    def __init__(self, filename: str):
        super().__init__(filename)

    def save(self, data: dict) -> None:
        if not data:
            print("The dictionary is empty. No data to save.")
            return

        # 1. Convert the dictionary into a Pandas Series and build a 2D DataFrame
        ser = pd.Series(data)
        df = ser.unstack(level=1)
        df.index.name = "Dataset"

        # 2. Check if the file already exists on disk
        file_exists = os.path.exists(self.filename)

        # 3. Save handling append mode (mode='a') or creating a new file (mode='w')
        df.to_csv(
            self.filename,
            mode='a' if file_exists else 'w',
            header=not file_exists,
            index=True
        )

        action = "updated in append mode" if file_exists else "created from scratch"
