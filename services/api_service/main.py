"""Start the recommendation API with the configured model."""

from app.app import create_app
from app.config import API_HOST, API_PORT
from model_loader import configured_model

model_name, load_model = configured_model()
app = create_app(load_model, model_name=model_name)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=API_HOST, port=API_PORT)
