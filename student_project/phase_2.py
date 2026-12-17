import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from student_project import load_data, train_gb_pipeline, RandomForest

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


df = load_data("datasets/student-mat.csv")

y = (df["G3"] < 10).astype(int)
X = df.drop(columns=["G1", "G2", "G3", "at_risk"], errors="ignore")

seeds = [10, 20, 30, 40, 42]
features = [5, 10, 15, 20, "all"]

def train_rf(X_train, y_train):
  rf = RandomForest(n_estimators=5, max_depth=4, sample_size=64, random_state=42)
  rf.fit(X_train, y_train)
  return rf

def train_models(X_train, y_train, X_test):

  gb = train_gb_pipeline(X_train, y_train)
  gb_pred = gb.predict(X_test)


  rf = train_rf(X_train, y_train)

  rf_pred = rf.predict(X_test)


  lr = LogisticRegression(max_iter=1000)
  lr.fit(X_train, y_train)
  lr_pred = lr.predict(X_test)


  predictions = pd.DataFrame({
      "GB": gb_pred,
      "RF": rf_pred,
      "LR": lr_pred
  })

  return predictions

def feature_selection():
  for k in features:
    gb_scores = []
    rf_scores = []

    for seed in seeds:
      # Split data using Phase 1 settings
      X_train, X_test, y_train, y_test = train_test_split(
          X, y, test_size=0.3, random_state=seed, stratify=y
      )


      X_train = pd.get_dummies(X_train, dtype=int)
      X_test = pd.get_dummies(X_test, dtype=int)

      # Make sure both datasets have the same columns
      X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

      # Find feature importance using Phase 1 Gradient Boosting
      model = train_gb_pipeline(X_train, y_train)
      importance = model.named_steps["classifier"].feature_importances_


      scores = pd.Series(importance, index=X_train.columns)
      scores = scores.sort_values(ascending=False)

      # Select the top k features
      if k == "all":
        columns = X_train.columns
      else:
        columns = scores.head(k).index

      X_train_new = X_train[columns]
      X_test_new = X_test[columns]


      gb = train_gb_pipeline(X_train_new, y_train)


      rf = RandomForest(
        n_estimators=5,
        max_depth=4,
        sample_size=min(64, len(X_train_new)),
        random_state=42
      )

      rf.fit(X_train_new, y_train)


      gb_pred = gb.predict(X_test_new)
      rf_pred = rf.predict(X_test_new)


      gb_scores.append(f1_score(y_test, gb_pred))
      rf_scores.append(f1_score(y_test, rf_pred))


    gb_avg = sum(gb_scores) / len(gb_scores)
    rf_avg = sum(rf_scores) / len(rf_scores)

    print("Number of features:", k)
    print("GB F1:", round(gb_avg, 3))
    print("RF F1:", round(rf_avg, 3))
    print()
    
def stacking():
  gb_scores = []
  rf_scores = []
  lr_scores = []
  stacking_scores = []

  for seed in seeds:

    X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.3, random_state=seed, stratify=y
    )


    folds = StratifiedKFold(
      n_splits=5, shuffle=True, random_state=seed
    )


    meta_train = np.zeros((len(X_train), 3))

    for train_index, val_index in folds.split(X_train, y_train):

      X_fold_train = X_train.iloc[train_index]
      y_fold_train = y_train.iloc[train_index]
      X_fold_val = X_train.iloc[val_index]


      X_fold_train = pd.get_dummies(X_fold_train, dtype=int)
      X_fold_val = pd.get_dummies(X_fold_val, dtype=int)

      X_fold_val = X_fold_val.reindex(
          columns=X_fold_train.columns, fill_value=0
      )


      predictions = train_models(
          X_fold_train, y_fold_train, X_fold_val
      )

      # Store predictions in their original positions
      meta_train[val_index] = predictions.to_numpy()


    meta_model = LogisticRegression(max_iter=1000, class_weight='balanced')
    meta_model.fit(meta_train, y_train)


    X_train = pd.get_dummies(X_train, dtype=int)
    X_test = pd.get_dummies(X_test, dtype=int)

    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)


    meta_test = train_models(X_train, y_train, X_test)


    stacking_pred = meta_model.predict(meta_test.to_numpy())

    # Calculate F1 scores
    gb_scores.append(f1_score(y_test, meta_test["GB"]))
    rf_scores.append(f1_score(y_test, meta_test["RF"]))
    lr_scores.append(f1_score(y_test, meta_test["LR"]))
    stacking_scores.append(f1_score(y_test, stacking_pred))

  # Calculate average F1 scores
  gb_avg = sum(gb_scores) / len(gb_scores)
  rf_avg = sum(rf_scores) / len(rf_scores)
  lr_avg = sum(lr_scores) / len(lr_scores)
  stacking_avg = sum(stacking_scores) / len(stacking_scores)

  print("Gradient Boosting F1:", round(gb_avg, 3))
  print("Random Forest F1:", round(rf_avg, 3))
  print("Logistic Regression F1:", round(lr_avg, 3))
  print("Stacking F1:", round(stacking_avg, 3))
  
def online_learning():
  batches = 5
  beta = 0.25
  online_seeds = list(range(30))

  fixed_scores = [0] * batches
  online_scores = [0] * batches
  fixed_regrets = [0] * batches
  online_regrets = [0] * batches
  average_regrets = [0] * batches

  for seed in online_seeds:
    rng = np.random.RandomState(seed)

    # Separate base data and incoming data
    X_base, X_new, y_base, y_new = train_test_split(
        X, y, train_size=0.3, random_state=seed, stratify=y
    )


    X_base = pd.get_dummies(X_base, dtype=int)
    X_new = pd.get_dummies(X_new, dtype=int)

    X_new = X_new.reindex(columns=X_base.columns, fill_value=0)


    gb = train_gb_pipeline(X_base, y_base)
    rf = train_rf(X_base, y_base)


    gb_weight = 0.5
    rf_weight = 0.5


    gb_mistakes = 0
    rf_mistakes = 0
    fixed_mistakes = 0
    online_mistakes = 0


    fixed_predictions = []
    online_predictions = []
    actual_labels = []

    # Divide incoming students into five batches
    indices = np.arange(len(X_new))
    batch_indices = np.array_split(indices, batches)

    for i in range(batches):
      X_batch = X_new.iloc[batch_indices[i]]
      y_batch = y_new.iloc[batch_indices[i]]


      gb_pred = gb.predict(X_batch)
      rf_pred = rf.predict(X_batch)

      for j in range(len(X_batch)):
        random_number = rng.random_sample()

        # Fixed ensemble with equal probabilities
        if random_number < 0.5:
          fixed_pred = gb_pred[j]
        else:
          fixed_pred = rf_pred[j]

        # Randomized Weighted Majority
        if random_number < gb_weight:
          online_pred = gb_pred[j]
        else:
          online_pred = rf_pred[j]


        actual = y_batch.iloc[j]

        fixed_predictions.append(fixed_pred)
        online_predictions.append(online_pred)
        actual_labels.append(actual)

        # Penalize incorrect experts
        if gb_pred[j] != actual:
          gb_weight = gb_weight * beta
          gb_mistakes += 1

        if rf_pred[j] != actual:
          rf_weight = rf_weight * beta
          rf_mistakes += 1


        if fixed_pred != actual:
          fixed_mistakes += 1

        if online_pred != actual:
          online_mistakes += 1

        # Normalize weights
        total_weight = gb_weight + rf_weight

        gb_weight = gb_weight / total_weight
        rf_weight = rf_weight / total_weight


      fixed_scores[i] += f1_score(actual_labels, fixed_predictions)
      online_scores[i] += f1_score(actual_labels, online_predictions)

      # Calculate cumulative regret
      best_expert = min(gb_mistakes, rf_mistakes)

      fixed_regret = fixed_mistakes - best_expert
      online_regret = online_mistakes - best_expert

      fixed_regrets[i] += fixed_regret
      online_regrets[i] += online_regret


      students_seen = len(actual_labels)
      average_regrets[i] += online_regret / students_seen


  for i in range(batches):
    fixed_avg = fixed_scores[i] / len(online_seeds)
    online_avg = online_scores[i] / len(online_seeds)

    fixed_regret_avg = fixed_regrets[i] / len(online_seeds)
    online_regret_avg = online_regrets[i] / len(online_seeds)
    average_regret = average_regrets[i] / len(online_seeds)

    print("After batch", i + 1)
    print("Fixed Ensemble F1:", round(fixed_avg, 3))
    print("Online Ensemble F1:", round(online_avg, 3))
    print("Fixed Regret:", round(fixed_regret_avg, 3))
    print("Online Regret:", round(online_regret_avg, 3))
    print("Average Regret:", round(average_regret, 4))
    print()

if __name__ == "__main__":
  feature_selection()
  stacking()
  online_learning()