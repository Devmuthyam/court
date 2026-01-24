import onnx

# Load the model
model_path = "models/weights/tracknet.onnx"
print(f"Loading {model_path}...")
model = onnx.load(model_path)

# Print Input Names
print("\n--- INPUTS ---")
for input in model.graph.input:
    print(f"Name: '{input.name}', Shape: {[d.dim_value for d in input.type.tensor_type.shape.dim]}")

# Print Output Names (THIS IS WHAT WE NEED)
print("\n--- OUTPUTS ---")
for output in model.graph.output:
    print(f"Name: '{output.name}', Shape: {[d.dim_value for d in output.type.tensor_type.shape.dim]}")