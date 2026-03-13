####

### 1. Defining the task 

## Downloading packages

library(reticulate)
library(keras3)
library(tensorflow)
library(magick)

# Downloading mnist dataset

mnist <- dataset_mnist()

# Looking at mnist object

summary(mnist)

str(mnist)

### 2. Summary of data and creating groups 

# Creating x and y groups 

x_train <- mnist$train$x
x_test <- mnist$test$x

y_train <- mnist$train$y
y_test <- mnist$test$y

### 3. Creating mnist function

## Creating function 

plot_mnist_samples <- function(images, labels, n = 9) {
  idx <- sample(1:dim(images)[1], n)
  par(mfrow = c(3,3), mar = c(0,0,2,0))
  for (i in idx) {
    image(
      1:28, 1:28,
      t(apply(images[i,,], 2, rev)),
      col = gray((0:255)/255),
      axes = FALSE,
      main = paste("Label:", labels[i])
    )
  }
}

# Showing random images

plot_mnist_samples(x_train,y_train, 9)

### 4. Prepare data for modelling 

# Create 2 objects which contain the x groups from  training and test sets

x_train <- mnist$train$x
x_test <- mnist$test$x

# Reshaping dataset

x_train <- array_reshape(x_train, c(nrow(x_train), 784))
x_test <- array_reshape(x_test, c(nrow(x_test), 784))

# Converting 0 - 255 to 0-1

x_train <- x_train / 255
x_test <- x_test / 255

# Converting y datasets 

y_train <- mnist$train$y
y_test <- mnist$test$y

y_train <- to_categorical(y_train, 10)
y_test <- to_categorical(y_test, 10)
# Let's take a look at the first few rows of y_train
head(y_train)

### 5. Developing a simple model 
# keras_model_sequential is most basic function to generate a model 

model <- keras_model_sequential(input_shape = c(784))

summary(model) # Model currently has no layers 

model <- keras_model_sequential(input_shape = c(784)) %>%
  layer_dense(units = 256, activation = 'relu') # Adding hidden layer 

summary(model)

model <- keras_model_sequential(input_shape = c(784)) %>%
  layer_dense(units = 256, activation = 'relu') %>%
  layer_dense(units = 10, activation = 'softmax') # Adding softmax layer 

## Compiling our model 

model %>% compile(
  loss = 'categorical_crossentropy',
  optimizer = optimizer_adam(),
  metrics = c('accuracy')
)

## Training model

history <- model %>% fit(
  x_train, y_train,
  epochs = 15, batch_size = 128,
  validation_split = 0.2)

# Visualising plot 

plot(history)


### 6. Test and evluate the model 

model %>% evaluate (x_test, y_test)

### Applying to our images 

plot_mnist_predictions <- function(images, labels, model, n = 9) {
  dims <- dim(images)
  n_images <- dims[1]
  idx <- sample(1:n_images, n)
  # Convert one-hot labels to integers if needed
  if (is.matrix(labels)) {
    labels <- apply(labels, 1, which.max) - 1
  }
  # Prepare prediction input
  if (length(dims) == 3) {
    imgs <- images[idx,,]
    17
    pred_input <- keras3::array_reshape(imgs, c(n, 28*28))
  } else {
    imgs <- images[idx,]
    pred_input <- imgs
  }
  preds <- model |> predict(pred_input)
  pred_class <- apply(preds, 1, which.max) - 1
  confidence <- apply(preds, 1, max)
  par(mfrow = c(3,3), mar = c(0,0,2,0))
  for (i in 1:n) {
    # Reconstruct image
    if (length(dims) == 3) {
      img <- imgs[i,,]
    } else {
      img <- matrix(imgs[i,], 28, byrow = TRUE)
    }
    true_label <- labels[idx[i]]
    pred_label <- pred_class[i]
    correct <- pred_label == true_label
    title_color <- ifelse(correct, "black", "red")
    image(
      1:28, 1:28,
      t(apply(img, 2, rev)),
      col = gray((0:255)/255),
      axes = FALSE
    )
    title(
      main = paste0(
        "True: ", true_label,
        "\nPred: ", pred_label,
        " (", round(confidence[i], 2), ")"
      ),
      col.main = title_color,
      18
    )
  }
}

## Running this function 

plot_mnist_predictions(x_test, y_test, model, 9)

# Making a confusion matrix 

preds <- model |> predict(x_test) # Predict probabilities 

# Convert probabilities to predicted digits
predicted_labels <- apply(preds, 1, which.max) - 1
# Convert one-hot labels if necessary
if (is.matrix(y_test)) {
  true_labels <- apply(y_test, 1, which.max) - 1
} else {
  true_labels <- y_test
}
# Confusion matrix
conf_matrix <- table(
  True = true_labels,
  Predicted = predicted_labels)

# Looking at confusion matrix 

conf_matrix

