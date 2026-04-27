from src.generate_data import *
from src import analysis, regression_model, clustering

if __name__ == '__main__':
    print("=== Step 1: Generating synthetic macroeconomic data ===")
    import src.generate_data as gd
    import importlib
    importlib.reload(gd)

    print("\n=== Step 2: Descriptive analysis ===")
    analysis.main()

    print("\n=== Step 3: Regression models ===")
    regression_model.main()

    print("\n=== Step 4: Clustering ===")
    clustering.main()

    print("\n✓ All done. Check plots/ for output charts.")
