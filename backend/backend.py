from fastapi import FastAPI, UploadFile, File
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import io

# Import custom layers
from custom_layers.Stack import Stack
from custom_layers.GetItem import GetItem

# Initialize FastAPI app
app = FastAPI()

# Custom objects for loading model
CUSTOM_OBJECTS = {
    "Stack": Stack,
    "GetItem": GetItem
}

# Load the model
model = load_model("model/cattle_breed_model.h5", custom_objects=CUSTOM_OBJECTS)

# Define allowed image extensions
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not allowed_file(file.filename):
        return {"error": "File type not allowed. Only png, jpg, jpeg accepted."}

    # Read image bytes
    img_bytes = await file.read()
    img = image.load_img(io.BytesIO(img_bytes), target_size=(224, 224))  # adjust size to your model
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)  # batch dimension
    img_array = img_array / 255.0  # normalize if required

    # Make prediction
    preds = model.predict(img_array)
    predicted_class = np.argmax(preds, axis=1)[0]

    return {"predicted_class": int(predicted_class)}
