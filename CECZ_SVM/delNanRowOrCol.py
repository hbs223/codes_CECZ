"""
Created on 2026-01-05

@author: Baoshi He


Remove samples with NaN values in the features.
"""

import numpy as np



def delete_nan_RowsOrColumns(array , axis = 1):


    if axis == 0: 

        nan_columns = np.isnan(array).any(axis = 0)

        data_cleaned = array[:, ~nan_columns]

        return data_cleaned

    elif axis == 1:

        nan_rows = np.isnan(array).any(axis = 1)

        data_cleaned = array[~nan_rows , :]

        return data_cleaned

    else:
        print("please input true axis num......")