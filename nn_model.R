library(dplyr)
library(readr)
library(keras)
library(pROC)
library(ggplot2)

INPUT <- "data/hotel_bookings.csv"
df <- read_csv(INPUT, show_col_types = FALSE)

# Target: booking_status (Canceled/Not_Canceled -> 1/0)
df$booking_status_bin <- as.integer(df$booking_status == "Canceled")

# Factorize and one-hot categorical
cat_cols <- c("type_of_meal_plan","room_type_reserved","market_segment_type","season")
for (c in intersect(cat_cols, names(df))) {
  df[[c]] <- as.factor(df[[c]])
}
df_onehot <- model.matrix(booking_status_bin ~ . - 1, data = df)
y <- df$booking_status_bin

# Train/test split
set.seed(123)
idx <- sample(1:nrow(df_onehot), size = 0.7*nrow(df_onehot))
X_train <- df_onehot[idx, ]; y_train <- y[idx]
X_test  <- df_onehot[-idx,]; y_test <- y[-idx]

# Scale numeric
X_train <- scale(X_train)
X_test <- scale(X_test)

build_model <- function(units1=50, units2=25, units3=NULL) {
  m <- keras_model_sequential()
  m %>% layer_dense(units = units1, activation = "relu", input_shape = ncol(X_train)) %>%
    { if (!is.null(units2)) layer_dense(., units = units2, activation = "relu") else . } %>%
    { if (!is.null(units3)) layer_dense(., units = units3, activation = "relu") else . } %>%
    layer_dense(units = 1, activation = "sigmoid")
  m %>% compile(
    optimizer = optimizer_rmsprop(),
    loss = "binary_crossentropy",
    metrics = c("accuracy")
  )
  m
}

models <- list(
  model1 = build_model(50,25,NULL),
  model2 = build_model(100,50,NULL),
  model3 = build_model(128,64,32)
)

histories <- list()
aucs <- c()

for (i in seq_along(models)) {
  set.seed(123+i)
  h <- models[[i]] %>% fit(
    X_train, y_train,
    validation_split = 0.2,
    epochs = 40,
    batch_size = 256,
    verbose = 0
  )
  histories[[names(models)[i]]] <- h

  pred <- as.numeric(models[[i]] %>% predict(X_test))
  roc_obj <- roc(y_test, pred)
  aucs[i] <- as.numeric(auc(roc_obj))
  cat(sprintf("%s AUC: %.4f\n", names(models)[i], aucs[i]))
}

# Choose best
best_idx <- which.max(aucs)
cat(sprintf("Best model: %s\n", names(models)[best_idx]))
