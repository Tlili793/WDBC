from pydantic import BaseModel, ConfigDict, Field


class BreastCancerFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    radius1: float = Field(..., description="Mean radius")
    texture1: float = Field(..., description="Mean texture")
    perimeter1: float = Field(..., description="Mean perimeter")
    area1: float = Field(..., description="Mean area")
    smoothness1: float = Field(..., description="Mean smoothness")
    compactness1: float = Field(..., description="Mean compactness")
    concavity1: float = Field(..., description="Mean concavity")
    concave_points1: float = Field(..., description="Mean concave points")
    symmetry1: float = Field(..., description="Mean symmetry")
    fractal_dimension1: float = Field(..., description="Mean fractal dimension")
    radius2: float = Field(..., description="Radius SE")
    texture2: float = Field(..., description="Texture SE")
    perimeter2: float = Field(..., description="Perimeter SE")
    area2: float = Field(..., description="Area SE")
    smoothness2: float = Field(..., description="Smoothness SE")
    compactness2: float = Field(..., description="Compactness SE")
    concavity2: float = Field(..., description="Concavity SE")
    concave_points2: float = Field(..., description="Concave points SE")
    symmetry2: float = Field(..., description="Symmetry SE")
    fractal_dimension2: float = Field(..., description="Fractal dimension SE")
    radius3: float = Field(..., description="Worst radius")
    texture3: float = Field(..., description="Worst texture")
    perimeter3: float = Field(..., description="Worst perimeter")
    area3: float = Field(..., description="Worst area")
    smoothness3: float = Field(..., description="Worst smoothness")
    compactness3: float = Field(..., description="Worst compactness")
    concavity3: float = Field(..., description="Worst concavity")
    concave_points3: float = Field(..., description="Worst concave points")
    symmetry3: float = Field(..., description="Worst symmetry")
    fractal_dimension3: float = Field(..., description="Worst fractal dimension")


class PredictRequest(BaseModel):
    features: BreastCancerFeatures
    model_name: str = "ann_139"


class FeatureContribution(BaseModel):
    feature: str
    value: float
    shap_value: float


class Explanation(BaseModel):
    base_value: float = Field(..., description="Baseline malignant probability")
    contributions: list[FeatureContribution]


class PredictResponse(BaseModel):
    model_name: str
    prediction: int = Field(..., description="0 = Benign, 1 = Malignant")
    label: str = Field(..., description="Benign or Malignant")
    malignant_probability: float = Field(..., ge=0.0, le=1.0)
    explanation: Explanation | None = None
