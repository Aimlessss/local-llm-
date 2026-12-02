def relu(z):
    return max(0, z)

inputs = [0.2, 0.5, 0.8]
weights = [0.4, -0.3, -0.6]

bias = 0
output = 0

inputLen = len(inputs)

for i in range(inputLen):
    output+=inputs[i] * weights[i]

output+=bias
output = relu(output)
print(output)