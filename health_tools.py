import pandas as pd
import matplotlib.pyplot as plt

def load_data(path: str = "health_study_dataset.csv") -> pd.DataFrame: 
    """ Laddar hälsodatatesetat från en CSV-fill och returnerar en pandas DataFrame."""
    df = pd.read_csv(path)
    return df


class HealthAnalyzer: 
    """ En enkel kass för grundläggade anakys av hälsodatatestet."""

    def __init__(self,df: pd.DataFrame): 
        """Intierar klassen med en DataFrame."""
        self.df = df
    
    def mean_systolic_bp(self) -> float: 
        """Beräknar medelvärdet av systoliskt blodtryck."""
        return self.df["systolic_bp"].mean()
    
    def plot_systolic_hist(self,bins: int = 20) -> None: 
        """Ritar ett histogram över systoliskt blodtryck."""
        plt.figure(figsize=(8,5))
        self.df["systolic_bp"].hist(bins=bins, edgecolor="black")
        plt.xlabel("Systoliskt blodtryck (mmHg)")
        plt.ylabel("Antal personer")
        plt.title("Fördelning av systoliskt blodtryck")
        plt.tight_layout()
        plt.show()

    def regression_age_bp(self):
        """Utför linjär regression: ålder -> systolisk blodtryck"""
        from sklearn.linear_model import LinearRegression

        x = self.df[["age"]].values
        y = self.df["systolic_bp"].values

        model = LinearRegression()
        model.fit(x,y)

        return model

    
