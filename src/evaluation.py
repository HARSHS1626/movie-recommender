from surprise import accuracy

def evaluate(model):
    # RMSE = how far off predictions are on average
    # Lower is better. Good SVD gets around 0.93
    predictions = model.model.test(model.testset)
    rmse = accuracy.rmse(predictions)
    mae  = accuracy.mae(predictions)
    return rmse, mae