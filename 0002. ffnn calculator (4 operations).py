#2 inputs => 4 outputs for every operation
#linear activation for the last layer, because it needs to operate with probable negative numbers
#could do better with x1 and x2 for division (making these 2 numbers farther from 0,) but fuck it, I study
import numpy as np

inp=20
hid=50
x1=np.random.rand(inp,1)
x2=np.random.rand(inp,1)
x=np.hstack((x1,x2)) #(inp,2)
w1=np.random.randn(2,hid)*np.sqrt(2/(hid+inp))
b1=np.zeros((1,hid))
w2=np.random.randn(hid,4)*np.sqrt(2/(hid+inp))
b2=np.zeros((1,4))
yadd=x1+x2
ysub=x1-x2
ymul=x1*x2
ydiv=x1/x2
y=np.hstack((yadd,ysub,ymul,ydiv))
lr=0.01
epochs=10000

def leaky_relu(x, alpha=0.01):
  return np.where(x>0, x, alpha*x)
def leaky_relu_derivative(x, alpha=0.01):
  return np.where (x>0,1,alpha)

for epoch in range (epochs):
  #forward pass
  z1=x@w1+b1
  a1=leaky_relu(z1)
  z2=a1@w2+b2
  a2=z2

  mse=np.mean((a2-y)**2)
  #backprop
  da2=(2*(a2-y))/len(a2)
  dz2=da2
  da1=dz2@w2.T
  dz1=da1*leaky_relu_derivative(z1)

  dw2=a1.T@dz2
  db2=np.sum(dz2,axis=0,keepdims=True)
  dw1=x.T@dz1
  db1=np.sum(dz1, axis=0, keepdims=True)
  #updates
  w1-=lr*dw1
  b1-=lr*db1
  w2-=lr*dw2
  b2-=lr*db2

#inference
x1=np.random.rand(1,1)
x2=np.random.rand(1,1)
x=np.hstack((x1,x2))
y=np.hstack((x1+x2,x1-x2,x1*x2,x1/x2))
z1=x@w1+b1
a1=leaky_relu(z1)
z2=a1@w2+b2
a2=z2
mse=np.mean((a2-y)**2)

print ("x1: ",x1, ", x2: ", x2)
print ("target: ", y)
print ("prediction: ", a2)
print ("mse: ", mse)

#OUTPUT:
#x1:  [[0.92196566]] , x2:  [[0.53650555]]
#target:  [[1.45847122 0.38546011 0.4946397  1.71846434]]
#prediction:  [[1.44768049 0.370279   0.50466927 1.63249201]]
#mse:  0.0019596848236169287


