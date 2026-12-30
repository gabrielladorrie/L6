# Lab 6 – MLOps Web App: Residential Electricity Consumption Prediction

**Project type:** Regression  
**Dataset:** Electricity Consumption Dataset (Kaggle)  
**Target variable:** Residential Electricity Consumption  
**Main application:** Streamlit  
**Serving API:** FastAPI  
**Experiment tracking:** MLflow  
**Selected model:** Gradient Boosting

## 1. Project links

| Resource | Link |
| --- | --- |
| GitHub repository | [gabrielladorrie/L6](https://github.com/gabrielladorrie/L6) |
| Public Streamlit web application | [labreport6.streamlit.app](https://labreport6.streamlit.app/) |
| Local FastAPI documentation | [Swagger UI](http://127.0.0.1:8000/docs#/default) |
| Local MLflow experiment tracking | [MLflow experiment 1](http://127.0.0.1:5000/#/experiments/1/runs?workflowType=machine_learning&searchFilter=&orderByKey=attributes.start_time&orderByAsc=false&startTime=ALL&lifecycleFilter=Active&modelVersionFilter=All+Runs&datasetsFilter=W10%3D&compareRunsMode=TABLE) |

The GitHub repository and Streamlit URL are the two links required for submission. The FastAPI and MLflow links are local addresses and only work on the computer running the corresponding services.

## 2. Dataset and objective

The project aims to predict residential electricity consumption using historical population, climate, economic and geographical data. Regression is appropriate because the target is a continuous numerical variable rather than a class label.

The cleaned file, `electricity_cleaned.csv`, contains 19,584 observations and 35 columns, covering 48 US states from 1990 to 2023. The observations represent aggregate state-level information and do not contain individual personal records. The dataset exceeds the minimum requirement of 100 rows.

| Item | Description |
| --- | --- |
| Original file | `electricity_consumption_dataset.csv` |
| Cleaned dataset | `data/electricity_cleaned.csv` |
| Observations after cleaning | 19,584 |
| Columns after cleaning | 35 |
| Missing values after cleaning | 0 |
| Duplicate rows after cleaning | 0 |
| Prediction target | Residential Electricity Consumption |
| Project task | Regression |

## Step 1 — Set up the project and start the web app

The MLOps Case Studies project was opened in Visual Studio Code, and the Python virtual environment was activated. The dependencies were installed using the project requirements. The local environment used Python 3.11.9.

Run the following commands from the project directory with the virtual environment activated:

```powershell
python --version
python -m pip install -r requirements-dev.txt
streamlit run Home.py
```

The Streamlit application opened at [http://localhost:8501](http://localhost:8501). Regression Studio under **Use your own data** was selected to develop a regression model using the electricity dataset.

![Local Streamlit application](screenshots/01_local_streamlit.webp)

*Figure 1. Streamlit application running locally.*

![Local Python version](screenshots/02_local_python.png)

*Figure 2. Python version in the local VS Code terminal.*

**Interpretation:** The successful startup confirms that the local environment was ready to run the web application. The available studios support custom datasets for regression, classification and clustering. The local Python version satisfies the Python 3.11 requirement for the development environment, but it does not establish which version is used on Streamlit Community Cloud.

## Step 2 — Upload, explore and train the regression model

### 2.1 Data preparation and exploratory data analysis

The original CSV contained a row of measurement units above the actual column names, empty rows and columns, a serial-number field and numerical values formatted with thousands separators. The dataset was cleaned by correcting the header, removing blank rows and columns, dropping the serial-number identifier, standardising column names and converting formatted numerical values into appropriate numerical values. The cleaned CSV was uploaded to Regression Studio.

![Cleaned dataset summary](screenshots/03_dataset_overview.webp)

*Figure 3. Dataset overview after cleaning and uploading.*

**Interpretation:** The cleaned dataset has 19,584 rows, 35 columns, no missing values and no duplicated rows. This resolves the initial data-quality warnings caused by the incorrect header and blank entries. Unusually high or low observations were not automatically discarded, as differences between states may represent real variation in electricity use, population and climate. Such values should be assessed before excluding them.

Additional descriptive checks on the cleaned CSV show that residential electricity consumption is right-skewed: the mean is approximately 2.205 million and the median is approximately 1.629 million in the recorded dataset units. Population has a positive Pearson correlation of approximately 0.832 with residential electricity consumption, while cooling degree days have a positive correlation of approximately 0.369. These are descriptive associations, not evidence of a causal relationship.

### 2.2 Model configuration

Residential Electricity Consumption was selected as the target. The interactive experiment used ten predictors:

- Population (in thousands)
- Year
- Month
- State
- Cooling Degree Days
- GDP Percentage Change
- Average Temperature Fall
- Average Temperature Summer
- Average Temperature Spring
- Precipitation Anomaly

The test size was kept at 20%, the number of cross-validation folds at five, and maximum tree depth at zero (no limit). This corresponds to 15,667 training observations and 3,917 test observations. The number of trees was changed across three experiments while the other settings were kept constant.

The application compared Linear Regression, Decision Tree, Random Forest and Gradient Boosting against a no-learning baseline.

### 2.3 Three training runs

![First training results](screenshots/04_first_training_results.webp)

*Figure 4. Results of the first training run.*

![Experiment history after the second run](screenshots/05_two_run_history.webp)

*Figure 5. Comparison of the first two runs using 100 and 160 trees.*

![Third training configuration](screenshots/06_third_training_settings.webp)

*Figure 6. Third run with 200 trees, five cross-validation folds and a 20% test split.*

![Experiment history with three runs](screenshots/07_experiment_history.webp)

*Figure 7. Experiment history showing all three training runs.*

| Run | Number of trees | Selected model | CV RMSE | Test MAE | Test RMSE | Test R² |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 100 | Gradient Boosting | 220,958.76 | 121,727.09 | 204,060.35 | 0.9917 |
| 2 | 160 | Gradient Boosting | 210,534.35 | 111,044.05 | 190,744.05 | 0.9927 |
| 3 | 200 | Gradient Boosting | **208,077.07** | **107,405.14** | **186,204.62** | **0.9931** |

**Interpretation:** Gradient Boosting was selected in all three runs. Increasing the number of trees from 100 to 200 reduced CV RMSE by approximately 5.83%, and both test MAE and test RMSE decreased. The test R² increased from 0.9917 to 0.9931, indicating that the third run explained approximately 99.31% of the observed variation in the test target. Among the settings tested, 200 trees provided the best results. A larger number of trees is not necessarily always better because additional trees may increase training time or overfitting.

### 2.4 Final model comparison

![Final model comparison](screenshots/08_model_comparison.webp)

*Figure 8. Final regression model comparison, actual-versus-predicted values and feature importance.*

| Model | CV RMSE | Test MAE | Test RMSE | Test R² |
| --- | ---: | ---: | ---: | ---: |
| Baseline (no learning) | 2,259,325.06 | 1,547,851.78 | 2,235,310.95 | 0.0000 |
| Linear Regression | 580,164.43 | 363,453.36 | 557,081.69 | 0.9379 |
| Decision Tree | 338,776.73 | 164,184.92 | 313,384.50 | 0.9803 |
| Random Forest | 238,845.43 | 114,782.60 | 210,828.10 | 0.9911 |
| Gradient Boosting | **208,077.07** | **107,405.14** | **186,204.62** | **0.9931** |

MAE measures the average absolute prediction error, RMSE penalises larger prediction errors, and R² measures the proportion of variation explained by the model. Lower MAE and RMSE and higher R² generally indicate better performance. CV RMSE is used to compare the candidate models.

**Interpretation:** Gradient Boosting achieved the lowest CV RMSE and the best test metrics among the models compared. Its CV RMSE is approximately 90.79% lower than that of the no-learning baseline. The actual-versus-predicted plot shows that predicted and actual values are generally close to one another. The permutation importance plot identifies population as the most influential predictor in this experiment, with cooling degree days, state, month and year also contributing to prediction. Feature importance describes the model's predictive behaviour, not causation. The high R² should be interpreted with caution because repeated state observations across years may make a random train-test split easier than a future-year or unseen-state prediction task.

## Step 3 — Train from the terminal and record experiments using MLflow

Terminal-based regression training was performed in the project folder with the cleaned dataset and the target specified explicitly.

```powershell
python -m mlops_lab.train_custom regression data/electricity_cleaned.csv --target "Residential Electricity Consumption"
```

The command selected Gradient Boosting and saved the trained model to:

```text
models/custom_regression.joblib
```

The MLflow interface was started with:

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

MLflow was accessed through [http://127.0.0.1:5000](http://127.0.0.1:5000).

![Terminal training results](screenshots/09_terminal_training.png)

*Figure 9. Terminal training output showing the selected model, evaluation metrics and saved model path.*

![MLflow experiment results](screenshots/10_mlflow_experiment.webp)

*Figure 10. MLflow experiment table containing the candidate model runs.*

| Model | CV RMSE | Test MAE | Test RMSE | Test R² |
| --- | ---: | ---: | ---: | ---: |
| Baseline (no learning) | 2,259,325.06 | 1,547,851.78 | 2,235,310.95 | 0.0000 |
| Linear Regression | 418,544.27 | 276,532.68 | 417,917.05 | 0.9650 |
| Decision Tree | 347,033.49 | 172,147.72 | 315,977.73 | 0.9800 |
| Random Forest | 242,707.23 | 119,065.35 | 210,931.86 | 0.9911 |
| Gradient Boosting | **207,240.28** | **114,972.05** | **193,742.72** | **0.9925** |

**Interpretation:** MLflow recorded five candidate runs, allowing the models to be compared using the same evaluation metrics. Gradient Boosting achieved the lowest CV RMSE and was saved for API serving. The Git executable warning shown during training indicates that Git commit metadata could not be collected locally; it did not prevent model training or model saving.

The terminal/API experiment is distinct from the three interactive experiments in Step 2. The API metadata lists 34 predictors, whereas the interactive experiments used ten. Therefore, their metrics need not be identical, and their predictions should not be treated as coming from an identical model configuration. Terminal training also includes other electricity consumption variables; whether those variables would be available at real-world prediction time should be assessed to avoid potential information leakage.

## Step 4 — Start the API and test valid and invalid requests

The FastAPI service was started using the following command:

```powershell
uvicorn api.main:app --reload
```

The Swagger documentation was accessed at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs#/default). The model metadata endpoint, `GET /custom/regression`, provided the expected input names, types and available categories. The prediction endpoint used for testing was:

```text
POST /predict/custom/regression
```

![Swagger documentation](screenshots/11_api_swagger.webp)

*Figure 11. FastAPI Swagger documentation and available endpoints.*

### 4.1 Valid request

A request containing numerical values for numerical fields and valid state and climate categories was submitted.

![Valid API request](screenshots/12_valid_request.webp)

*Figure 12. Valid request submitted to the custom regression endpoint.*

![Successful prediction response](screenshots/13_valid_response.webp)

*Figure 13. API response with HTTP 200 and a numerical prediction.*

The API returned HTTP status **200 OK** and a predicted residential electricity consumption of approximately **1,832,488.82** in the dataset's recorded units.

**Interpretation:** The successful response demonstrates that the API accepted the submitted input, passed it to the saved regression model and returned the predicted value in a structured response. This confirms that the trained model can be served through the custom endpoint.

### 4.2 Invalid request

The numerical field `Population (in thousands)` was changed to a text value to test input validation.

![Invalid request](screenshots/14_invalid_request.webp)

*Figure 14. Request containing an invalid data type.*

![Input validation response](screenshots/15_invalid_response.webp)

*Figure 15. API response with HTTP 422 and a numerical-field validation error.*

The API returned HTTP status **422 Unprocessable Entity** with the message that the input should be a number.

**Interpretation:** The invalid request was rejected rather than being passed to the model for prediction. This demonstrates that input validation protects the serving process from incompatible data and helps users identify the incorrect field.

### 4.3 API health and logs

![API health check](screenshots/16_api_health.webp)

*Figure 16. Successful health endpoint response.*

![API terminal logs](screenshots/17_api_logs.png)

*Figure 17. Uvicorn logs showing the successful prediction, invalid request and health check.*

**Interpretation:** The health endpoint returned HTTP 200, indicating that the API was available. The terminal logs also show HTTP 200 for the valid prediction and HTTP 422 for the invalid request. The HTTP 404 response for the root URL is not a prediction failure because the available API routes were accessed through the documentation and prediction endpoint.

## Step 5 — Build and run the application using Docker

The assignment permits the GitHub Actions Docker job as evidence when Docker cannot be installed or run locally. The GitHub Actions workflow was used for this step.

The equivalent local Docker Compose commands specified in the assignment are:

```powershell
docker compose up --build
docker compose ps
```

The CI workflow built both images and ran:

```bash
docker compose up --detach --wait --wait-timeout 120
```

![Docker containers healthy](screenshots/18_docker_health.webp)

*Figure 18. GitHub Actions Docker job showing both containers in the Healthy state.*

| Container | Status |
| --- | --- |
| `l6-api-1` | Healthy |
| `l6-app-1` | Healthy |

**Interpretation:** Both the API and Streamlit application containers were successfully started and passed their health checks in GitHub Actions. This indicates that both services can run together in the containerised environment. The screenshot is evidence of the CI Docker execution, not Docker running on the local Windows computer.

## Step 6 — Upload the project to GitHub and verify automated tests

The project was uploaded to the GitHub repository using GitHub's web interface because the Git command-line executable was not available locally.

**Repository:** [https://github.com/gabrielladorrie/L6](https://github.com/gabrielladorrie/L6)

![Project uploaded to GitHub](screenshots/19_github_repository.webp)

*Figure 19. Project files in the GitHub repository.*

The project was also tested locally using:

```powershell
python -m pytest tests -v
```

All 53 tests listed in the supplied terminal output passed, including API tests, application tests, general data-handling tests and model-training tests. The project also includes a GitHub Actions continuous integration (CI) workflow that installs dependencies, runs Ruff and pytest, and builds and starts Docker containers after the test job succeeds.

![Lint check evidence](screenshots/20_lint_check.png)

*Figure 20. Local code-style check evidence.*

![Successful GitHub Actions workflow](screenshots/21_github_actions.webp)

*Figure 21. Successful GitHub Actions workflow with both the test and Docker jobs passing.*

**Interpretation:** The successful test and Docker jobs demonstrate that the project passed its automated software checks and container health checks. CI helps identify software errors before deployment. The automated tests verify the software behaviour covered by those tests; the custom electricity model's API behaviour was additionally checked using the manual requests in Step 4.

## Step 7 — Deploy the web app to Streamlit Community Cloud

The GitHub repository was connected to Streamlit Community Cloud. The application was deployed and made available through the public URL:

[https://labreport6.streamlit.app/](https://labreport6.streamlit.app/)

The required deployment configuration is:

| Configuration | Required value / evidence |
| --- | --- |
| Repository | `gabrielladorrie/L6` |
| Branch | `main` |
| Main file | `Home.py` (required; verify in deployment settings) |
| Python version | Python 3.11 (required; see verification note below) |
| App URL | `https://labreport6.streamlit.app/` |

![Streamlit Community Cloud settings](screenshots/22_cloud_python_settings.webp)

*Figure 22. Streamlit Community Cloud settings showing the public subdomain and Python runtime.*

**Interpretation:** The app was deployed successfully and the public interface was accessible in the supplied evidence. However, the latest cloud settings screenshot shows **Python 3.14**, not the required Python 3.11. The Python 3.11.9 screenshot from VS Code only verifies the local environment. Before final submission, set the Streamlit Cloud deployment to Python 3.11, confirm that the main file is `Home.py`, and capture the corrected cloud configuration. If the deployed app does not allow its Python version to be changed, it may need to be redeployed with Python 3.11 selected. Retest the public application after this change.

## Step 8 — Verify the public web app and obtain a prediction

The deployed app was opened in Streamlit Community Cloud. The cleaned electricity dataset was uploaded in Regression Studio, the target and predictors were selected, and the application was trained using the 200-tree configuration. The prediction page was then used to enter the input values.

![Public web application training](screenshots/23_public_training.webp)

*Figure 23. Training in the deployed Streamlit application.*

![Public prediction inputs](screenshots/24_public_prediction_inputs.webp)

*Figure 24. Example numerical and categorical input values for the public prediction.*

| Input feature | Example value |
| --- | --- |
| Population (in thousands) | 4,370 |
| Year | 2006 |
| Month | 6 |
| State | AL |
| Cooling Degree Days | 11 |
| GDP Percentage Change | 2.7 |
| Average Temperature Fall | 1.125 |
| Average Temperature Summer | 1.16 |
| Average Temperature Spring | 1.225 |
| Precipitation Anomaly | 1.21 |

![Public prediction result](screenshots/25_public_prediction.webp)

*Figure 25. Public application displaying the predicted value and a population what-if plot.*

The public application displayed a predicted residential electricity consumption of **1.907 × 10⁶**, approximately **1,907,000** in the recorded dataset units.

**Interpretation:** The public prediction demonstrates that the deployed application could accept input and generate a numerical regression result. The what-if graph indicates how the model's prediction changes as population varies while other inputs are held constant. The general increasing trend suggests that higher population is associated with higher predicted residential electricity consumption, although this does not prove causation. The public application prediction is not expected to match the separate API prediction in Step 4 because the inputs and model configurations differ. The supplied result verifies the deployment shown in the screenshot; the prediction should be repeated after correcting the Cloud Python version.

## 3. Data flow between the web app, API and model

The Streamlit web app provides the user interface for uploading the cleaned electricity dataset, exploring the variables, selecting predictors and a target, training regression models and displaying evaluation metrics. For prediction in the interactive Regression Studio, the user's inputs are processed by the trained model and the estimated residential electricity consumption is displayed in the application. Separately, terminal-based training records experiments in MLflow and saves the selected Gradient Boosting model as a Joblib artifact. FastAPI loads the saved model and receives prediction inputs through its custom regression endpoint. It validates the input data, applies the model's preprocessing and prediction pipeline, and returns the result in JSON format; incorrect input types are rejected with a validation error. In API-connected operation, a web client can send inputs to FastAPI and display the returned prediction, whereas local Streamlit operation can perform prediction without contacting an external API. In this project, the local API and deployed Streamlit prediction were demonstrated separately.

```mermaid
flowchart TD
    A[Cleaned electricity CSV] --> B[Streamlit Regression Studio]
    B --> C[Explore, select features and train]
    C --> D[Interactive Gradient Boosting model]
    D --> E[Prediction displayed in the web app]
    A --> F[Terminal training]
    F --> G[MLflow experiment records]
    F --> H[Saved Joblib model]
    I[API client prediction request] --> J[FastAPI input validation]
    J -->|Valid inputs| K[Preprocessing and model prediction]
    H --> K
    K --> L[JSON prediction response]
    J -->|Invalid inputs| M[HTTP 422 validation error]
```

## 4. Conclusion

The regression-based MLOps workflow was developed using a cleaned dataset of 19,584 observations. Three interactive training runs demonstrated improved performance as the number of trees increased, and Gradient Boosting was selected as the best model. The terminal training saved a model and recorded five candidate runs in MLflow. The FastAPI tests demonstrated both successful prediction and rejection of invalid input. GitHub Actions provided evidence that the automated tests passed and both Docker containers were healthy. The public Streamlit application also produced a residential electricity consumption prediction. The remaining configuration item to verify before submission is the required Python 3.11 runtime on Streamlit Community Cloud; the supplied settings screenshot currently shows Python 3.14.

## 5. Submission checklist

| Requirement | Status based on supplied evidence |
| --- | --- |
| Step 1: Local application startup | Demonstrated |
| Step 2: Own dataset, EDA and three training runs | Demonstrated |
| Step 3: Terminal training, MLflow and saved model | Demonstrated |
| Step 4: Valid and invalid API requests | Demonstrated |
| Step 5: Both Docker containers healthy | Demonstrated using GitHub Actions |
| Step 6: GitHub repository and passing Actions | Demonstrated |
| Step 7: Public cloud deployment with Home.py and Python 3.11 | App deployed; confirm entry file and correct cloud Python version |
| Step 8: Public prediction | Demonstrated; repeat after correcting Python version |
| Required GitHub and public app links | Included above |
| Required data-flow explanation | Included above |

The screenshots are original evidence supplied for the lab. The public links are recorded as provided and have not been independently rechecked in this document. For final submission, export the report to a single PDF named using the StudentID_Lab6 format, as required by the assignment.
