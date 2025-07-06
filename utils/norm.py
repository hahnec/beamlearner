def batch_normalize(y):
    min_val = y.min(-1, keepdim=True)[0].min(-2, keepdim=True)[0]
    max_val = y.max(-1, keepdim=True)[0].max(-2, keepdim=True)[0]
    y = (y-min_val)/(max_val-min_val)
    
    return y