import random

inputs = [1, 2, 3, 4, 5]
expected_outputs = [3, 5, 7, 9, 11]

weight = 1.0
bias = 0.0



trainingloop = 1000
def forward(x):
    return x * weight + bias
for trn in range(trainingloop):
    learning_rate = 0.01


    predictions = []

    for x in inputs:
        predictions.append(forward(x))

    print(predictions)


    loss = 0

    #mse
    for i in range(len(inputs)):
        error = predictions[i] - expected_outputs[i]
        loss += error ** 2

    mse = loss / len(inputs)

    print("MSE:", mse)


    weight_gradient = 0
    bias_gradient = 0

    n = len(inputs)

    for i in range(n):
        error = predictions[i] - expected_outputs[i]

        weight_gradient += error * inputs[i]
        bias_gradient += error

    weight_gradient *= 2 / n
    bias_gradient *= 2 / n

    print("Weight gradient:", weight_gradient)
    print("Bias gradient:", bias_gradient)

    weight -= learning_rate * weight_gradient
    bias -= learning_rate * bias_gradient

    print("Updated weight:", weight)
    print("Updated bias:", bias)


print("Prediction for 6:", forward(6))
print("Prediction for 10:", forward(10))
print("Prediction for 100:", forward(100))

