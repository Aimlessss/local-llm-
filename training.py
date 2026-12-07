import random

inputs = [1, 2, 3, 4, 5]
expected_outputs = [3, 5, 7, 9, 11]

weight = random.uniform(-1, 1)
bias = 0.0

learning_rate = 0.01

def forward(x):
    return x * weight + bias

predictions = []

for x in inputs:
    predictions.append(forward(x))

print(predictions)


loss = 0

for i in range(len(inputs)):
    error = predictions[i] - expected_outputs[i]
    loss += error ** 2

mse = loss / len(inputs)

print("MSE:", mse)