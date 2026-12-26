
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import sys
import os

# Add project root and src to Python path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from prediction import predict_interaction


# Initialize FastAPI
app = FastAPI(
    title="PPI Prediction API",
    description="Protein-Protein Interaction Prediction using Deep Learning",
    version="1.0.0"
)


# CORS configuration for frontend development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict this before production deployment
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request schema
class ProteinInput(BaseModel):

    sequence1: str = Field(
        ...,
        min_length=1,
        description="First protein amino acid sequence"
    )

    sequence2: str = Field(
        ...,
        min_length=1,
        description="Second protein amino acid sequence"
    )


# Root endpoint
@app.get("/")
def home():

    return {
        "message": "Welcome to PPI Prediction API",
        "status": "running",
        "model": "Deep Learning PPI Model"
    }


# Health check
@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "service": "PPI Prediction API"
    }


# Prediction endpoint
@app.post("/predict")
def predict(data: ProteinInput):

    try:

        result = predict_interaction(
            data.sequence1,
            data.sequence2
        )

        return {
            "success": True,
            "prediction": result,
            "message": "Prediction completed successfully"
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except FileNotFoundError as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )
