import numpy as np

def init_params():
    w=np.random.randn()
    b=np.random.randn()
    return w,b

def predict(X,w,b):
    return w*X+b

def compute_loss(y_pred,y):
    return 0.5*np.mean((y_pred-y)**2)

def compute_gradients(X,y_pred,y):
    grad_w=np.mean((y_pred-y)*X)
    grad_b=np.mean((y_pred-y))
    return grad_w,grad_b

