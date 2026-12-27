#THE PROGRAM PIPELINE
#INPUT
#the program takes dimensions of a target image
#uses them to create a (N,2) matrix of coordinates (X,Y, number of rows=N, N=H*W)
#feeds it to the neural network
#TARGET
#to create a target, it takes an RGB image
#reshape the original (H,W,3) into (N,3), where N=H*W, and 3 columns are for RGB
#TRAINING
#INFERENCE
#use coordinates from the input and colors from the output to paint the image
#you can use another set of coordinates to pain a stretched/squeezed version of the picture

import numpy as np
import gdown
from PIL import Image

def tanh(z):
  return (np.exp(z)-np.exp(-z))/(np.exp(z)+np.exp(-z))

def tanh_d(z):
  return 1-np.square(tanh(z))

def leaky_relu(z):
  return np.where(z>0, z, z*0.01)

def leaky_relu_d(z):
  return np.where(z>0,1,0.01)

def sigmoid(z):
  return 1/(1+np.exp(-z))

def sigmoid_d(z):
  return sigmoid(z)*(1-sigmoid(z))

inference_dimensions=(1000,1000)
epochs=20000
hidden=128
lr=0.2
w1=np.random.randn(22,hidden)*np.sqrt(2/22)
b1=np.zeros((1,hidden))
w2=np.random.randn(hidden,hidden)*np.sqrt(2/hidden)
b2=np.zeros((1,hidden))
w3=np.random.randn(hidden,3)*np.sqrt(2/hidden)
b3=np.zeros((1,3))

#forming input and target
url=f"https://drive.google.com/file/d/1L6ttb5SEFvqMCcti-XQSwrtov5nL8pef/view?usp=drivesdk"
output_path="im.jpg"
gdown.download(url, output_path, quiet=False, fuzzy=True)
im=Image.open("im.jpg").convert("RGB")
im_array=np.array(im, dtype=np.float32)/255
dim=im_array.shape[:2]
N=dim[0]*dim[1]
coords=np.moveaxis(np.indices(dim),0,-1).reshape(N,2)
coords_norm=np.column_stack([coords[:,0]/dim[0], coords[:,1]/dim[1],])
freq2=2*np.pi
freq4=4*np.pi
freq8=8*np.pi
freq16=16*np.pi
freq32=32*np.pi
freq64=64*np.pi
freq128=128*np.pi
freq256=256*np.pi
coords_encoded=np.hstack([coords_norm,
                np.sin(freq2*coords_norm),
                np.cos(freq2*coords_norm),
                np.sin(freq4*coords_norm),
                np.cos(freq4*coords_norm),
                np.sin(freq8*coords_norm),
                np.cos(freq8*coords_norm),
                np.sin(freq16*coords_norm),
                np.cos(freq16*coords_norm),
                np.sin(freq32*coords_norm),
                np.cos(freq32*coords_norm),
                #np.sin(freq64*coords_norm),
                #np.cos(freq64*coords_norm),
                #np.sin(freq128*coords_norm),
                #np.cos(freq128*coords_norm),
                #np.sin(freq256*coords_norm),
                #np.cos(freq256*coords_norm)
                ])#(N,34)

target=im_array.reshape(N,3)

#forward pass
for epoch in range (epochs):
  z1=coords_encoded@w1+b1
  a1=leaky_relu(z1)
  z2=a1@w2+b2
  a2=leaky_relu(z2)
  z3=a2@w3+b3
  a3=sigmoid(z3)
  #mse
  mse=np.mean(np.square(a3-target))
  #backprop
  da3=2*(a3-target)/N
  dz3=da3*sigmoid_d(z3)
  dw3=a2.T@dz3
  db3=np.sum(dz3, axis=0, keepdims=True)
  da2=dz3@w3.T
  dz2=da2*leaky_relu_d(z2)
  da1=dz2@w2.T
  dw2=a1.T@dz2
  db2=np.sum(dz2, axis=0, keepdims=True)
  dz1=da1*leaky_relu_d(z1)
  dw1=coords_encoded.T@dz1
  db1=np.sum(dz1, axis=0, keepdims=True)
  #updates
  w1-=dw1*lr
  b1-=db1*lr
  w2-=dw2*lr
  b2-=db2*lr
  w3-=dw3*lr
  b3-=db3*lr

  if mse<0.0001: break
  if epoch%100==0:
    print ("epoch ", epoch, "mse ", mse)
#rendering an output image
output_uint8=(a3*255).reshape(dim[0], dim[1], 3).astype(np.uint8)
im_output=Image.fromarray(output_uint8)
display(im)
display(im_output)
im_output.save("im_output.jpg")

#inference with another coordinate grid
dim_test=(inference_dimensions)
N_test=dim_test[0]*dim_test[1]
print ("N_test is calculated")
coords_test=np.moveaxis(np.indices(dim_test),0,-1).reshape(N_test,2)
print ("coords_test are calculated")
coords_norm_test=np.column_stack([coords_test[:,0]/dim_test[0], coords_test[:,1]/dim_test[1],])
print ("coords_norm_test are calculated")
coords_encoded_test=coords_encoded_test=np.hstack([coords_norm_test,
                np.sin(freq2*coords_norm_test),
                np.cos(freq2*coords_norm_test),
                np.sin(freq4*coords_norm_test),
                np.cos(freq4*coords_norm_test),
                np.sin(freq8*coords_norm_test),
                np.cos(freq8*coords_norm_test),
                np.sin(freq16*coords_norm_test),
                np.cos(freq16*coords_norm_test),
                np.sin(freq32*coords_norm_test),
                np.cos(freq32*coords_norm_test),
                #np.sin(freq64*coords_norm_test),
                #np.cos(freq64*coords_norm_test),
                #np.sin(freq128*coords_norm_test),
                #np.cos(freq128*coords_norm_test),
                #np.sin(freq256*coords_norm_test),
                #np.cos(freq256*coords_norm_test)
                ])
print ("coords_encoded_test are encoded")
z1_test=coords_encoded_test@w1+b1
a1_test=leaky_relu(z1_test)
print ("layer 1 leaky relu activation is done")
z2_test=a1_test@w2+b2
a2_test=leaky_relu(z2_test)
print ("layer 2 leaky relu activation is done")
z3_test=a2_test@w3+b3
a3_test=sigmoid(z3_test)
print ("last layer sigmoid activation is done")

output_uint8_test=(a3_test*255).reshape(dim_test[0], dim_test[1], 3).astype(np.uint8)
print("matrix reshape is done")
im_output_test=Image.fromarray(output_uint8_test)
print ("image is created")
display(im_output_test)
im_output_test.save("im_output_test.jpg")