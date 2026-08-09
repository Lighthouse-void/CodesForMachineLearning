import numpy as np
def make_linear_data(n_samples=100,noise=0.1,seed=42):
    np.random.seed(seed)
    X=2*np.random.rand(n_samples,1)
    true_w,true_b=3.0,4.0
    y=true_w*X+true_b+np.random.randn(n_samples,1)*noise
    return X,y,true_w,true_b
