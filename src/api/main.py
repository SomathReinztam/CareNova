from fastapi import FastAPI

app = FastAPI(title="CareNova")

app.include_router()