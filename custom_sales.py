import pandas as pd
import numpy as np
import seaborn as sns
from sklearn.preprocessing import StandardScaler,LabelEncoder,OneHotEncoder,OrdinalEncoder
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer
import pickle
import warnings
warnings.filterwarnings('ignore')

class ModifiedLabelEncoder(LabelEncoder):
    def fit_transform(self,y,*args,**kwargs):
        return super().fit_transform(y).reshape(-1,1)

    def transform(self,y,*args,**kwargs):
        
        return super().transform(y).reshape(-1,1)

def log_transform(x):
    return np.log1p(x)
custom = FunctionTransformer(log_transform)

def same(X):
    return X
passthru = FunctionTransformer(same)
