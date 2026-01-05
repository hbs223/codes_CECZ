"""
Created on 2026-01-05

@author: Baoshi He


Train the model using a support vector machine
"""



from readAndWriteGeotif import *
from delNanRowOrCol import *
from getFile import *
from insertRowIdx import *
from findRowColIdx import *
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
# from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC                        # 支持向量回归
# from sklearn.neighbors import KNeighborsClassifier # KNN
# from sklearn.tree import DecisionTreeClassifier    # 决策树
# from sklearn.naive_bayes import BernoulliNB        # 朴素贝叶斯
from sklearn.model_selection import cross_val_score , train_test_split
import joblib 
# import pandas as pd
import numpy as np
import time
import json


def all_elements_same(lst):

    return all(x == lst[0] for x in lst)


def contains_0_and_1(arr):

    unique_elements = np.unique(arr)
    
    return 0 in unique_elements and 1 in unique_elements


with open(r".\idxs.json" , "r") as f:
    needProcessIndx = json.load(f)

for idx in range(0,400):
    if idx in needProcessIndx:

        start = time.time()


        Xs_folder = [
            r".\data\Soil_moisture_block_{}.tif".format(idx),       # Soil moisture     
            r".\data\Soil_clay_block_{}.tif".format(idx),           # Soil clay content
            r".\data\Soil_sand_block_{}.tif".format(idx),           # Soil sand content
            r".\data\Soil_pH_block_{}.tif".format(idx),             # Soil pH
            r".\data\Soil_organic_carbon_block_{}.tif".format(idx), # Soil organic carbon content
            r".\data\Groundwater_depth_block_{}.tif".format(idx),   # Groundwater depth
            r".\data\DEM_block_{}.tif".format(idx),              # Elevation
            r".\data\Slope_block_{}.tif".format(idx),            # Slope
            r".\data\Terrain_relief_block_{}.tif".format(idx),   # Terrain relief
            r".\data\Temp_block_{}.tif".format(idx),      # Temperature
            r".\data\Pre_block_{}.tif".format(idx),       # Precipitation
            r".\data\Pop_block_{}.tif".format(idx),       # Population density
            r".\data\NTLI_block_{}.tif".format(idx),      # Night-time light index
            r".\data\PD_block_{}.tif".format(idx),        # Landscape density index
            r".\data\Diversity_block_{}.tif".format(idx), # Landscape diversity index
            r".\data\TET_block_{}.tif".format(idx),       # Total Evapotranspiration
            r".\data\NPP_block_{}.tif".format(idx),       # Net Primary Productivity (NPP)
            r".\data\PEL_block_{}.tif".format(idx),       # Proportion of ecological land  
            ]


        y_folder = r".\data\label_block_{}.tif".format(idx)


        # print(Xs_folder , y_folder)

        y_feature , y_nodatavalue = get_tif_information(y_folder)[-2:]
        y_feature = y_feature.astype(float)
        y_feature[y_feature == y_nodatavalue] = np.nan

        non_nan_indices = he_findNumIndex(y_feature , num = "nan")

        result = he_findValueAccordingIdx(non_nan_indices , y_feature , idx_row = 0 , idx_col = 1)

        zeros_data = result[result[:, -1] == 0]
        ones_data = result[result[:, -1] == 1]


        # sampling
        sample_zeros_data = zeros_data[np.random.choice(zeros_data.shape[0], 50000, replace=False)]
        sample_ones_data = ones_data[np.random.choice(ones_data.shape[0], 50000, replace=False)]

        sample_data = np.vstack((sample_zeros_data, sample_ones_data))
        print("sample_data.shape:" , sample_data.shape)


        shapes = []

        for tif in Xs_folder[:-1]:
            feature , x_nodatavalue = get_tif_information(tif)[-2:]

            shapes.append(feature.shape)

            feature = feature.astype(float)
            feature[feature == x_nodatavalue] = np.nan
            sample_data = he_findValueAccordingIdx(sample_data , feature , idx_row = 0 , idx_col = 1)
            # break


        if all_elements_same(lst = shapes):

            data_cleaned = delete_nan_RowsOrColumns(sample_data , axis = 1)


            # del nan row
            data_cleaned = delete_nan_RowsOrColumns(sample_data , axis = 1)

            X , y = data_cleaned[:,3:] , data_cleaned[:,2]
            print("X.shape:" , X.shape)
            print("y.shape:" , y.shape)


            # ----------------------SVM start----------------------------------------------------

            X_train , X_test , y_train , y_test  = train_test_split(X , y , test_size = 0.2 , random_state = 0 , shuffle = True , stratify = y)

            # pipeline
            pipe_svc = make_pipeline(StandardScaler(),
                                    #  PCA(n_components = 6) , 
                                    SVC())
            param_range = [0.001 , 0.01 , 0.1 , 1 , 10 , 100]  
           
            param_grid = [{"svc__C":param_range , "svc__kernel":["linear"]} , 
                        {"svc__C":param_range , "svc__gamma":param_range , "svc__kernel":["rbf"]}] 

            #
            gs_svc = GridSearchCV(estimator = pipe_svc , param_grid = param_grid , scoring = "accuracy" , cv = 5 , refit = True)  

            gs_result = gs_svc.fit(X_train , y_train)          
            # gs_result.best_params_  
            print("Best: %f, using %s" % (gs_result.best_score_ , gs_result.best_params_ )) 



            # save model

            joblib.dump(gs_svc, r'.\output_model\svm_model_nonePCA_block_{}.joblib'.format(idx))
            # grid_search = joblib.load('svm_model.joblib')

            end = time.time()

            print(f"block:{idx} takes {end - start}s  √√√√√√√√√√√√√√√√√√√√√√√√√√√√√√")

        else:
            print("The row and column numbers of the features are not aligned.")
            print(shapes)










