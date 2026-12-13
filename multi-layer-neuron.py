hidden_weights = [
    [1.0, -1.0, 1.0],
    [-1.0, 2.0, 1.0]
]

inputs = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
    [1, 1, 1]
]
expected_outputs = [1, 3, 4, 5, 10]

hidden_bias = [0.0, 0.0]
output_weights = [
    2.0, 1.0
]
output_bias = 0.0

def relu(x):
    return max(0,x)


def neuron(inputs, weight, bias):
    output = 0.0
    for i in range(len(inputs)):
        output += weight[i] * inputs[i]
    return output + bias

def forward(x):
    hidden_outputs = []

    for i in range(len(hidden_weights)):
        z = neuron(
            x,
            hidden_weights[i],
            hidden_bias[i]
        )

        hidden_outputs.append(relu(z))

    prediction = neuron(
        hidden_outputs,
        output_weights,
        output_bias
    )
    return prediction

pred = []

for i in range(len(inputs)):
    pred.append(forward(inputs[i]))

print(pred)
loss = 0
for i in range(len(pred)):
    error = pred[i] - expected_outputs[i]
    loss += error ** 2

mse = loss / len(pred)

print(mse)