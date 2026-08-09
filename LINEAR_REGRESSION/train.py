def train(X, y, w, b, lr, epochs):
    from model import predict,compute_loss,compute_gradients

    losses=[]
    for i in range (epochs):
        y_pred=predict(X,w,b)
        loss=compute_loss(y_pred,y)
        losses.append(loss)
        grad_w, grad_b = compute_gradients(X, y_pred, y)
        w=w-lr*grad_w
        b=b-lr*grad_b
        if (i+1) % 50 == 0:
            print(f"Epoch {i+1}: loss={loss:.6f}, w={w:.4f}, b={b:.4f}")
    return w, b, losses