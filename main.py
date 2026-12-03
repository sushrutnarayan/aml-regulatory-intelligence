import pandas as pd
import numpy as np
import pymupdf
import sklearn
import openpyxl

bank_name = "Sushrut Bank AG"
project_name = "AML Gap Analysis for EY"
project_version = "v0.1"

print("=" * 60)
print(project_name)
print("=" * 60)

print("Bank:", bank_name)
print("Project status: Initial setup")

print("\nInstalled Python libraries:")
print("Pandas:", pd.__version__)
print("NumPy:", np.__version__)
print("PyMuPDF:", pymupdf.__version__)
print("Scikit-learn:", sklearn.__version__)
print("Openpyxl:", openpyxl.__version__)

print("Project_version:", project_version)

print("\nProject environment is working successfully.")