import numpy as np

x=np.random.rand(500,1)
y=x*2
w1=np.random.rand(1,5)
b1=np.zeros((1,5))
w2=np.random.rand(5,1)
b2=np.zeros((1,1))
lr=0.01
epochs=10000

def relu(z):
  return np.where(z>0,z,0)

def relu_derivative(z):
  return np.where(z>0,1,0)

for epoch in range(epochs):
  #forward pass and backprop
  z1=x@w1+b1
  a1=relu(z1)
  z2=a1@w2+b2
  p=relu(z2)

  mse=((p-y)**2)/len(x)
  dp=(2*(p-y))/len(x)
  dz2=dp*relu_derivative(z2)
  dw2=a1.T@dz2
  db2=np.sum(dz2,axis=0,keepdims=True)
  da1=dz2@w2.T
  dz1=da1*relu_derivative(z1)
  dw1=x.T@dz1
  db1=np.sum(dz1,axis=0,keepdims=True)

  #updates
  w2-=lr*dw2
  b2-=lr*db2
  w1-=lr*dw1
  b1-=lr*db1

  if epoch%(epochs/10)==0:
    print("EPOCH", epoch)
    print("w1", w1[0,0])
    print("w2", w2[0,0])
    print ("y", y[0,0])
    print ("p", p[0,0])
    print ("mse", mse[0,0])


#inference
x=np.random.rand(1,1)/100
z1=x@w1+b1
a1=relu(z1)
z2=a1@w2+b2
p=relu(z2)
print("INFERENCE")
print(x, "×2=", p)
y=x*2
mse=((p-y)**2)/len(x)
print("y",y)
print("p",p)
print("mse", mse)