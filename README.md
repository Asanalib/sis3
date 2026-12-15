## How to run
* Install and run Docker
* Build Docker image using `docker build . -t iris_server`
* Run Docker container using `docker run --rm -it -p 80:80 iris_server`
* Go to `http://0.0.0.0:80/docs` to see all available methods of the API

## Source code
* [main.py](main.py) contains API logic
* [train.py](train.py) trains dummy model using Iris dataset
* [Dockerfile](Dockerfile) describes a Docker image that is used to run the API# Pr6
# sis3

* uvicorn main:app --reload --port 8000
* streamlit run frontend.py
* mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5050
# sis3
