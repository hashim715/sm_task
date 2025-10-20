from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import numpy as np
import math
import uvicorn # <-- Required to start the server programmatically

# --- FastAPI Initialization ---
app = FastAPI(
    title="Satellite Lifetime Simulation API",
    description="Monte Carlo simulation for exponential distribution probabilities."
)

# --- CORS Middleware ---
# Allows the frontend (running on a different port/location) to access the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Allowing all origins for testing
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Request Body Schema ---
class SimulationParams(BaseModel):
    """Defines the input parameters for the simulation."""
    lambda_rate: float = Field(
        default=0.4, 
        ge=0.001, 
        description="The rate parameter (lambda) of the exponential distribution."
    )
    n_samples: int = Field(
        default=1_000_000, 
        ge=1000, 
        description="The number of Monte Carlo trials (samples)."
    )

# --- Simulation Logic ---
def run_monte_carlo(lambda_rate: float, n_samples: int):
    """
    Performs the Monte Carlo simulation based on the exponential distribution.
    f(x) = lambda * e^(-lambda * x)
    """
    if lambda_rate <= 0:
        raise ValueError("Lambda rate must be positive.")
        
    scale = 1.0 / lambda_rate

    # Generate N random satellite lifetimes
    lifetimes = np.random.exponential(scale=scale, size=n_samples)

    # 1. Calculate Analytical Results (for comparison)
    # S(x) = e^(-lambda * x)
    
    # P(X > 5)
    prob_a_analytical = math.exp(-lambda_rate * 5)
    
    # P(3 < X < 6) = S(3) - S(6)
    prob_b_analytical = math.exp(-lambda_rate * 3) - math.exp(-lambda_rate * 6)
    
    # 2. Estimate Simulated Results
    
    # Estimate (a): P(X > 5)
    alive_after_5 = np.sum(lifetimes > 5)
    sim_prob_a = alive_after_5 / n_samples

    # Estimate (b): P(3 < X < 6)
    dies_between_3_and_6 = np.sum((lifetimes > 3) & (lifetimes < 6))
    sim_prob_b = dies_between_3_and_6 / n_samples
    
    return {
        "lambda_rate": lambda_rate,
        "n_samples": n_samples,
        "results": {
            "P(X > 5)_analytical": prob_a_analytical,
            "P(X > 5)_simulated": sim_prob_a,
            "P(3 < X < 6)_analytical": prob_b_analytical,
            "P(3 < X < 6)_simulated": sim_prob_b
        }
    }


# --- API Endpoint ---
@app.post("/simulate")
def simulate_lifetime(params: SimulationParams):
    """
    Runs the satellite lifetime simulation with custom parameters.
    """
    try:
        results = run_monte_carlo(params.lambda_rate, params.n_samples)
        return results
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail="An error occurred during simulation.")

# --- PROGRAMMATIC SERVER START ---
if __name__ == "__main__":
    # This block tells Python to start the Uvicorn server when you run:
    # python satellite_api.py
    uvicorn.run("satellite_api:app", host="0.0.0.0", port=8000, reload=True)
