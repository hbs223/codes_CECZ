"""
Created on 2026-01-05

@author: Baoshi He


Get files
"""


import os


def get_file_path(floder_path , suffix = ".tif"):  
    file_list = []
    for file_path,sub_dirs1,files in os.walk(floder_path):
        # print(file_path,sub_dirs1,files)
        # print("-"*60)
        for file in files:
            # print(file)
            if file.endswith(suffix):
                tif_full_path = file_path + '\\' + file
                # tif_full_path = os.path.join(file_path , file)       
                # print(tif_full_path)
                file_list.append(tif_full_path)
    return file_list