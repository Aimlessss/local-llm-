import random

inputs = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
    [1, 1, 1]
]

expected_outputs = [1, 3, 4, 5, 10]

weights = [1.0, 1.0, 1.0]
bias = 0.0
learning_rate = 0.01



trainingloop = 1000
def forward(x):
    output = 0

    for i in range(len(x)):
        output += x[i] * weights[i]

    return output + bias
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


    weight_gradients = [0.0, 0.0, 0.0]
    bias_gradient = 0.0

    n = len(inputs)

    for i in range(n):
        error = predictions[i] - expected_outputs[i]

        for j in range(len(weights)):
            weight_gradients[j] += error * inputs[i][j]

        bias_gradient += error

    for j in range(len(weights)):
        weight_gradients[j] *= 2 / n

    bias_gradient *= 2 / n

    print("Weight gradient:", weight_gradients)
    print("Bias gradient:", bias_gradient)

    for j in range(len(weights)):
        weights[j] -= learning_rate * weight_gradients[j]

    bias -= learning_rate * bias_gradient

    print("Updated weights:", weights)
    print("Updated bias:", bias)


print(forward([1, 2, 3]))  # Expected: 21
print(forward([2, 2, 2]))  # Expected: 19
print(forward([3, 4, 5]))  # Expected: 39
