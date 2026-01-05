"""
Created on 2026-01-05

@author: Baoshi He


Read and Write Geotiff
"""

from osgeo import gdal

def get_tif_information(file_path):
    dataset = gdal.Open(file_path) 

    if dataset is None:
        print(f'Unable to open {file_path.rsplit(".")[0]}.tif')

    im_width = dataset.RasterXSize            
    im_height = dataset.RasterYSize                   
    im_bands = dataset.RasterCount                
    im_geotrans = dataset.GetGeoTransform()    
    im_proj = dataset.GetProjection()          
    nodatavalue = dataset.GetRasterBand(1).GetNoDataValue()


    im_data = dataset.ReadAsArray()

    del dataset
        
    # print(data)
    return im_width,im_height,im_bands,im_geotrans,im_proj,im_data , nodatavalue


def array_to_tif(name , mat , im_geotrans ,im_proj):     

    dtype_name = mat.dtype.name
    if 'int8' == dtype_name:
        datatype = gdal.GDT_Byte
    elif 'int16' == dtype_name:
        datatype = gdal.GDT_UInt16
    else:
        datatype = gdal.GDT_Float32


    if len(mat.shape) == 3:
        im_bands, im_height, im_width = mat.shape
    else:
        im_bands, (im_height, im_width) = 1, mat.shape

    driver = gdal.GetDriverByName("GTiff")
    dataset = driver.Create(f"{name}.tif", im_width, im_height, im_bands, datatype)
    dataset.SetGeoTransform(im_geotrans) 
    dataset.SetProjection(im_proj) 
    if im_bands == 1:
        dataset.GetRasterBand(1).WriteArray(mat) 
    else:
        for i in range(im_bands):
            dataset.GetRasterBand(i+1).WriteArray(mat[i])
    del dataset
