"""
Created on 2026-01-05

@author: Baoshi He


Add row number information.
"""


import numpy as np



def create_row_idx_and_insert(array , colNum = 0):


    num_rows = array.shape[0]

    row_indices = np.arange(num_rows).reshape(-1, 1)

    data_with_indices = np.insert(array, colNum, row_indices[:,0], axis=1)

    # print("Data with row indices:\n", data_with_indices)

    return data_with_indices



