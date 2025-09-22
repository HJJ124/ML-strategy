
import numpy as np
import tensorflow as tf
# from tensorflow import keras
from tensorflow.keras import optimizers,losses,metrics
from tensorflow.keras.callbacks import EarlyStopping,ModelCheckpoint
import os,sys
import xarray as xr
from NN_model import zm_model
import matplotlib.pyplot as plt
import h5py
import f90nml as fnl
import time
import matplotlib
matplotlib.use('Agg')

year="2000"
mon="01"
ndays="04"
level_start=1
# ndays=sys.argv[1]

rand_seed=10000
np.random.seed(rand_seed)
rand_seed_tf=1024*2
# rand_seed_tf=9999
tf.random.set_seed(rand_seed_tf)
date=year+"-"+mon
in_exp_name=r"CTRL_0.25_data2"
exp_name=r"Nudging_0.01_data2"
# exp_name=r"CTRL_0.25_data2"
# training_type="_C_C"
training_type=""
# exp_name=r"no_nudging"
# out_path=r"./results_Nudging_to_Nudging/"
# out_path=r"./results_CTRL_to_CTRL/"
out_path=r"./random_"+str(rand_seed_tf)+training_type+"_"+exp_name+"/results_"+date+"_days_"+ndays+"_new/"
print(out_path)
os.system("mkdir -p "+out_path)
# NN_NML_path="/public/home/llj/hjj/NN_model/nn_train.nml"
NN_NML_path="./nn_train.nml"
nml=fnl.read(NN_NML_path)["PRE_PROC_NML"]
select_num=nml["select_num"]
# select_num=512  # global select numbers

# tropical_ratio=0.5
tropical_ratio=nml["tropical_ratio"]
# subtrop_ratio=0.25
subtrop_ratio=nml["subtrop_ratio"]
# polar_ratio=1-tropical_ratio-subtrop_ratio
polar_ratio=nml["polar_ratio"]

area_split="trop_{}.subtrop_{}.polar_{}".format(tropical_ratio,subtrop_ratio,polar_ratio)
file_name_used="Resampling_selectnum_"+str(select_num)+"_randomseed_"+str(rand_seed)+"_"+str(area_split)

nml=fnl.read(NN_NML_path)["NN_NML"]
num_kernel=nml["kernel_size"]
# num_levs=nml["num_levs"]
num_levs=int(sys.argv[1])
num_batch=nml["num_batch"]
num_epochs=nml["num_epochs"]
learning_rate=nml["learning_rate"]
ntimes_input=nml["ntimes_input"]
# size_fn=nml["size_fn"]
num_filter=int(sys.argv[2])
size_fn=int(sys.argv[3])
# is_norm=True
is_norm=False
# ntimes_input=1
if is_norm:
    case_out="filters_"+str(num_filter)+"_kernels_"+str(num_kernel)+"_fns_"+str(num_levs)+"_sizes_"+str(size_fn)+"_epochs_"+str(num_epochs)+"_lr_"+str(learning_rate)+"_batch_"+str(num_batch)+"_norm_"+str(is_norm)
else:
    case_out="filters_"+str(num_filter)+"_kernels_"+str(num_kernel)+"_fns_"+str(num_levs)+"_sizes_"+str(size_fn)+"_epochs_"+str(num_epochs)+"_lr_"+str(learning_rate)+"_batch_"+str(num_batch)
print(case_out)
cp_filename="CheckPoint_"+case_out
cp_path=out_path+case_out+"/"
time_str=time.strftime("%Y_%m_%d_%H_%M_%S", time.localtime())
# os.system("mv "+cp_path+" "+cp_path+"_"+time_str)
os.system("mkdir -p "+cp_path)

data_path=r"/data/llj/hjj/training_data/"
# input_data_file=data_path+exp_name+"_"+date+"_ntimesinput_"+str(ntimes_input)+"_inputdata_"+file_name_used+"_times_"+file_times_sel+".nc"
input_data_file=data_path+in_exp_name+"_"+date+"_days_"+str(ndays)+"_ntimesinput_"+str(ntimes_input)+"_inputdata_"+file_name_used+".nc"
print(input_data_file)
# input_data_path=data_file
vert_level=26  # 26 levels
with xr.open_mfdataset(input_data_file,parallel=True,combine="nested",concat_dim="new_dim") as ds:
    print(input_data_file)
    input_data=ds["var"]
    input_min=ds["data_min"]
    input_max=ds["data_max"]
# print(input_min)
input_min=input_min.min(dim="new_dim")[level_start:,:]
input_max=input_max.max(dim="new_dim")[level_start:,:]
input_data=input_data.stack(sample=("new_dim","samples")).transpose("sample","levs","vars")[:,level_start:,:]
print(input_data)
print(input_min,flush=True)
# exit()

# output_data_file=data_path+exp_name+"_"+date+"_outputdata_"+file_name_used+"_times_"+file_times_sel+".nc"
output_data_file=data_path+exp_name+"_"+date+"_days_"+str(ndays)+"_outputdata_"+file_name_used+".nc"
print(output_data_file)
# exit()
# output_data_path=data_path+data_file
# with xr.open_dataset(output_data_file) as ds:
# with xr.open_mfdataset(output_data_file,parallel=True,concat_dim=[None,...]) as ds:
with xr.open_mfdataset(output_data_file,parallel=True,combine="nested",concat_dim="new_dim") as ds:
    output_data=ds["var"]
    output_min=ds["data_min"]
    output_max=ds["data_max"]
output_min=output_min.min(dim="new_dim")[level_start:,:]
output_max=output_max.max(dim="new_dim")[level_start:,:]
output_data=output_data.stack(sample=("new_dim","samples")).transpose("sample","levs","vars")[:input_data.shape[0],level_start:,:]
print(output_data)
print(output_min,flush=True)
# exit()
def norm(data,data_min,data_max):
    data=(data-data_min)/(data_max-data_min)*2-1
    return data

def reverse_norm(data,data_min,data_max):
    data=(data+1)/2*(data_max-data_min)+data_min
    return data


shapes=np.zeros((3),int)
shapes[:2]=input_data.shape[1:]
shapes[2]=output_data.shape[-1]
print(shapes,flush=True)
# exit()

print("split",flush=True)
def sample_split_norm(input_data,output_data,num_of_batch):
    total_size=input_data.shape[0]
    total_index=np.array(range(total_size),int)

    train_index=np.random.choice( total_index, int(total_size*0.6),replace=False )
    train_data_in=norm(input_data[train_index],input_min,input_max)
    train_data_out=norm(output_data[train_index],output_min,output_max)
    train_data=tf.data.Dataset.from_tensor_slices((train_data_in,train_data_out)).batch(num_of_batch)
    print(np.mean(train_data_in).compute(),np.std(train_data_in).compute())
    print(np.mean(train_data_out).compute(),np.std(train_data_out).compute())
    print("training data split",flush=True)


    total_index=total_index[~np.isin(total_index, train_index)]
    val_index=np.random.choice( total_index, int(total_size*0.2),replace=False )
    val_data_in=norm(input_data[val_index],input_min,input_max)
    val_data_out=norm(output_data[val_index],output_min,output_max)
    val_data=tf.data.Dataset.from_tensor_slices((val_data_in,val_data_out)).batch(num_of_batch)
    print(np.mean(val_data_in).compute(),np.std(val_data_in).compute())
    print(np.mean(val_data_out).compute(),np.std(val_data_out).compute())
    print("validating data split",flush=True)

    test_index=total_index[~np.isin(total_index, val_index)]
    test_data_in=norm(input_data[test_index],input_min,input_max)
    test_data_out=norm(output_data[test_index],output_min,output_max)
    test_data=tf.data.Dataset.from_tensor_slices((test_data_in,test_data_out)).batch(num_of_batch)
    print(np.mean(test_data_in).compute(),np.std(test_data_in).compute())
    print(np.mean(test_data_out).compute(),np.std(test_data_out).compute())
    print("testing data split",flush=True)
    # test_index=np.random.choice( total_index, int(total_size*0.2) )
    return train_data,val_data,test_data

train_data,val_data,test_data=sample_split_norm(input_data,output_data,num_batch)
# train_data=norm(train_data,input_min,input_max) 
# output_data=norm(output_data,output_min,output_max)
# exit()
print(test_data)
sample = next(iter(train_data))
print('sample:',sample[0].shape,sample[1].shape)

def build_model():
    model=zm_model(filter=num_filter,kernel_size=num_kernel,n_levs=num_levs,fn_size=size_fn,shape_def=shapes,is_norm=is_norm)
    # model.compile(optimizer=optimizers.Adam(lr=learning_rate,clipnorm=1.),
    # model.compile(optimizer=optimizers.Adam(lr=learning_rate,decay=1e-6),
    model.compile(optimizer=optimizers.Adam(lr=learning_rate),
                loss=losses.MeanSquaredError(),
                metrics=losses.MeanSquaredError())    # does all levels needed?
                # metrics=metrics.MeanSquaredError())    # does all levels needed?
    model.summary()
    return model

model=build_model()


history = model.fit( train_data , epochs=num_epochs, verbose=1, validation_data=val_data)


weights_file_name=cp_path+cp_filename+".h5"
model.save_weights(weights_file_name,overwrite=True)