from src import engine

print("Downloading models...")

# Get available models
available_models = engine.available_models()

print("Available models: " + str(available_models))

# Loading a model downloads it to the cache
for model in available_models:
    print("Downloading model: " + model)
    engine.load_model(model)

print("Done!")
