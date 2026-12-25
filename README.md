# Used Car Price Prediction

[![Tests](https://github.com/Momadopo/used-car-price-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/Momadopo/used-car-price-prediction/actions/workflows/tests.yml)

How much can you tell about a used car's price from only its **brand, mileage, fuel and number of owners**?
This project compares several machine learning models on 6,450 cars, and explains where they fail.

**Result:** the best model puts a car in the right price band (Budget, Mid-range or Premium) **63%** of the
time, against 38% for always guessing the most common band.

![Demo page: a Hyundai with 60,000 km is predicted as Mid-range, about 373,000](reports/figures/app.png)

## Results

All models use the same 4,837 training cars and 1,613 test cars. The best model is
the one with the best cross-validation score on the training cars, not the best test score.

### Predicting the price band

| Model | Cross-validation accuracy | Test accuracy | Test F1 (macro) |
| --- | --- | --- | --- |
| Baseline (most common band) | 34.4% ± 0.0% | 37.8% | 18.3% |
| Decision tree | 55.1% ± 0.8% | 57.3% | 56.1% |
| KNN (k=5) | 57.7% ± 0.8% | 58.9% | 58.0% |
| SVM (default) | 61.3% ± 1.3% | 63.2% | 62.4% |
| **SVM (tuned)** | **62.1% ± 1.4%** | **63.0%** | **62.4%** |

The two SVMs are practically tied: they differ by 4 cars out of 1,613 on the test set.

### Predicting the price

| Model | Cross-validation error (MAE) | Test error (MAE) | Test R² |
| --- | --- | --- | --- |
| Baseline (median price) | 282,465 ± 6,848 | 290,068 | -0.034 |
| Linear regression | 205,030 ± 4,261 | 202,452 | 0.580 |
| **Linear regression on log price** | **197,111 ± 6,674** | **195,102** | **0.618** |

Plain linear regression gave 15 test cars a **negative price**. Learning the logarithm of the price fixes
this and lowers the error, because prices are very uneven: most cars are cheap and a few cost millions.

## Where the model fails

![Confusion matrix of the tuned SVM](reports/figures/confusion_matrix.png)

- **Mid-range is the hardest band.** Only half of the mid-range cars are found, because they have a band on
  each side to be confused with.
- **Big mistakes are rare.** Of 597 wrong answers, 73 mix up Budget and Premium.
- **The data sets the limit, not only the model.** The file has 36 first-owner Maruti petrol cars with
  exactly 40,000 km. Their prices go from 100,000 to 765,000, across all three bands. The four inputs are
  identical, so no model can tell these cars apart. The car's age and model name are missing.
- **It is not just remembering cars.** 65% of test cars have the same four inputs as a training car.
  Accuracy on the other 35% is about the same (64%).

## How it works

1. **Clean:** remove 1,678 repeated rows, so the same record cannot be in both training and test data.
2. **Split:** 75% training, 25% test.
3. **Make the bands:** cut the training prices into three similar-sized groups. The limits are 300,000 and 550,000.
4. **Prepare the inputs:** one-hot encode the text columns and scale the mileage. This happens inside a
   scikit-learn pipeline, so it learns only from training rows.
5. **Compare** the models with 5-fold cross-validation, repeated twice.
6. **Check** the scores on the test cars, which were kept out of training.

## Run it

Python 3.12 or newer is needed.

```bash
git clone https://github.com/Momadopo/used-car-price-prediction.git
cd used-car-price-prediction
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # Linux, macOS
pip install -r requirements.txt

python -m used_car_prices.train   # train, compare and save the models (under a minute)
streamlit run app.py              # open the demo page
```

Predict one car from the terminal:

```bash
python -m used_car_prices.predict --brand Hyundai --km 60000 --fuel Petrol --owner "First Owner"
```

Run the tests:

```bash
pip install -r requirements-dev.txt
pytest
```

## Project structure

| Path | Purpose |
| --- | --- |
| `app.py` | Streamlit demo page |
| `used_car_prices/data.py` | Loading, cleaning, splitting, price bands |
| `used_car_prices/models.py` | The models that are compared |
| `used_car_prices/train.py` | Training, scoring and error analysis |
| `used_car_prices/predict.py` | Prediction for one car |
| `used_car_prices/figures.py` | Figures |
| `notebooks/` | Step-by-step work, one notebook per topic |
| `reports/` | Saved scores (`metrics.json`) and figures |
| `tests/` | Automated tests, run by GitHub Actions on every push |

### Notebooks

| Notebook | Topic |
| --- | --- |
| [01_eda](notebooks/01_eda.ipynb) | Exploring prices, mileage and categories |
| [02_preprocessing](notebooks/02_preprocessing.ipynb) | Cleaning, encoding and scaling |
| [03_decision_tree](notebooks/03_decision_tree.ipynb) | Decision tree classifier |
| [04_knn](notebooks/04_knn.ipynb) | K-nearest neighbours classifier |
| [05_svm](notebooks/05_svm.ipynb) | Support vector machine, with tuning |
| [06_linear_regression](notebooks/06_linear_regression.ipynb) | Price prediction. Uses a different split, so its R² (0.515) differs from the table above |
| [07_kmeans](notebooks/07_kmeans.ipynb) | Grouping cars by mileage and price into five clusters |

## Limits

- The data has no car age, model name, condition or sale date, so estimates are rough. Half of the price
  estimates on test cars are wrong by more than 34%.
- Bands and prices come from two separate models. They disagree on 27% of test cars, and the demo page says so.
- Rare groups are unreliable: only 55 cars use CNG, 38 use LPG, and 5 are test-drive cars.
- A few mileage values look wrong (the highest is 2,360,457 km). They are kept, and their estimates are poor.
- These are listings from one website. The scores may not hold for another country or year.

**Next step:** go back to the original file and add the car's age, model and transmission, which are not in
this version of the data.

## Data

8,128 rows from [Vehicle dataset](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho)
by Nehal Birla and collaborators on Kaggle. See [data/README.md](data/README.md) for columns and licence.

## Team

This started as a university Machine Learning course project by a team of three students.

<!-- Add your own part here before publishing, for example:
**My part:** I built ... and wrote ...
-->

## Licence

Code: [MIT](LICENSE). The data has its own licence, described in [data/README.md](data/README.md).
