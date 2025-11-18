# ------------------------------------------------------------
# R Prediction Project
# Dataset: diabetes_data.csv
# Machine Learning Models: Logistic Regression, Random Forest, Decision Tree
# ------------------------------------------------------------

# Set Working Directory
setwd("C:/R Prediction")

# Load Required Libraries
library(ggplot2)
library(caret)
library(randomForest)
library(rpart)
library(e1071)

# ------------------------------------------------------------
# Load and Check Dataset
# ------------------------------------------------------------
data <- read.csv("diabetes_data.csv", stringsAsFactors = TRUE)

# Verify dataset loaded correctly
cat("✅ Dataset Loaded Successfully!\n")
cat("Rows:", nrow(data), "  Columns:", ncol(data), "\n\n")

# Show first few rows
print(head(data))
cat("\nColumn Names:\n")
print(names(data))

# ------------------------------------------------------------
# Clean and Prepare Data
# ------------------------------------------------------------
data <- na.omit(data)
data$readmitted <- as.factor(data$readmitted)

# Ensure target column is binary factor
levels(data$readmitted) <- c("no", "yes")

# ------------------------------------------------------------
# Split Data into Training and Testing Sets
# ------------------------------------------------------------
set.seed(123)
index <- createDataPartition(data$readmitted, p = 0.8, list = FALSE)
train <- data[index, ]
test  <- data[-index, ]

# ------------------------------------------------------------
# Logistic Regression
# ------------------------------------------------------------
log_model <- glm(readmitted ~ ., data = train, family = binomial)
log_pred <- predict(log_model, test, type = "response")
log_class <- ifelse(log_pred > 0.5, "yes", "no")
log_class <- as.factor(log_class)
log_acc <- mean(log_class == test$readmitted)

# ------------------------------------------------------------
# Random Forest
# ------------------------------------------------------------
rf_model <- randomForest(readmitted ~ ., data = train, ntree = 100)
rf_pred <- predict(rf_model, test)
rf_acc <- mean(rf_pred == test$readmitted)

# ------------------------------------------------------------
# Decision Tree
# ------------------------------------------------------------
dt_model <- rpart(readmitted ~ ., data = train, method = "class")
dt_pred <- predict(dt_model, test, type = "class")
dt_acc <- mean(dt_pred == test$readmitted)

# ------------------------------------------------------------
# Model Accuracy Comparison
# ------------------------------------------------------------
accuracy_df <- data.frame(
  Model = c("Logistic Regression", "Random Forest", "Decision Tree"),
  Accuracy = c(log_acc, rf_acc, dt_acc)
)

print(accuracy_df)

# ------------------------------------------------------------
# Visualization
# ------------------------------------------------------------
ggplot(accuracy_df, aes(x = Model, y = Accuracy, fill = Model)) +
  geom_bar(stat = "identity", width = 0.6) +
  geom_text(aes(label = round(Accuracy, 3)), vjust = -0.5, size = 5) +
  theme_minimal() +
  labs(title = "Model Accuracy Comparison",
       x = "Machine Learning Model",
       y = "Accuracy Score") +
  theme(plot.title = element_text(size = 16, face = "bold"))

# ------------------------------------------------------------
# Confusion Matrices
# ------------------------------------------------------------
cat("\nConfusion Matrix - Logistic Regression\n")
print(confusionMatrix(log_class, test$readmitted))

cat("\nConfusion Matrix - Random Forest\n")
print(confusionMatrix(rf_pred, test$readmitted))

cat("\nConfusion Matrix - Decision Tree\n")
print(confusionMatrix(dt_pred, test$readmitted))

# ------------------------------------------------------------
# End of Program
# ------------------------------------------------------------
cat("\n✅ Model training and evaluation complete! All models executed successfully.\n")
