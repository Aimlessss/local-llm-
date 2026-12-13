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


for i in range(len(inputs)):
    pred = []
    pred.append(forward(inputs))

print(pred)