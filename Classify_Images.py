import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import matplotlib.pyplot as plt
import os, datetime
import timeit
import time
from scipy.ndimage import rotate, gaussian_filter

'''
Ethan Duarte

Final Project
Sources: https://www.kaggle.com/code/satishgunjal/neural-network-model-to-classify-images/notebook
'''

# List all files under the input directory
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# List of physical devices
tf.config.experimental.list_physical_devices()

fashion_mnist = tf.keras.datasets.fashion_mnist
(train_images, train_labels), (test_images, test_labels) = fashion_mnist.load_data()

# Creating class label array
class_names = ['T-shirt/top', 
               'Trouser', 
               'Pullover', 
               'Dress', 
               'Coat', 
               'Sandal', 
               'Shirt', 
               'Sneaker', 
               'Bag', 
               'Ankle boot']

# Shape of training and test data
# - We will use 60,000 images for training
# - 10,000 images for testing the model.
# - The images are 28 x 28 pixels -> low resolution

# why are images low resolution for training a cnn?
# - Higher resolution images require significantly more processing power and memory (especially GPU VRAM), slowing down training. 
# - Training with smaller images leads to quicker iterations and faster convergence of the model. 
# - trade-off: excessively low resolutions can lead to the loss of fine-grained details critical for accurate classification or 
#       detection, especially for small objects or subtle features.

# Shape of train_images: (60000, 28, 28)
# Shape of train_labels: (60000,)
# Shape of test_images: (10000, 28, 28)
# Shape of test_labels: (10000,)
print(f'Shape of train_images: {train_images.shape}')
print(f'Shape of train_labels: {train_labels.shape}')
print(f'Shape of test_images: {test_images.shape}')
print(f'Shape of test_labels: {test_labels.shape}')

# There are 10 labels starting from 0 to 9

# Unique train labels: [0 1 2 3 4 5 6 7 8 9]
# Unique test labels: [0 1 2 3 4 5 6 7 8 9]
print(f'Unique train labels: {np.unique(train_labels)}')
print(f'Unique test labels: {np.unique(test_labels)}')

# The images are 28x28 NumPy arrays, with pixel values ranging from 0 to 255
train_images
plt.figure()
plt.imshow(train_images[0])
plt.title("train_images[0]: Shoe")
plt.colorbar()
plt.grid(False)
plt.show()

# Images labels(classes) possible values from 0 to 9
train_labels

# Display the first 25 images from the training set and display the class name below each image.
plt.figure(figsize=(10,10))
plt.title('First 25 Images - Training Set')
for i in range(25):
    plt.subplot(5,5,i+1)
    plt.xticks([])
    plt.yticks([])
    plt.grid(False)
    plt.imshow(train_images[i], cmap=plt.cm.binary)
    plt.xlabel(class_names[train_labels[i]])
plt.show()

# Preprocessing the Data --------------------------------

# Add blurr and rotation to training images

# Scaling
# -In order to scale the input we are going to divide every value by 255
# so that final values will be in the range of 0 to 1.
#original_train_images = train_images.copy()     # keep a copy of original trained images
train_images = train_images / 255.0
test_images = test_images / 255.0
train_images = train_images.reshape((-1, 28, 28, 1))  # (60000, 28, 28, 1)
test_images = test_images.reshape((-1, 28, 28, 1))    # (10000, 28, 28, 1)

# Create ImageDataGenerator with rotation and blur (via preprocessing_function)
def blur_only(image):
    #image = rotate(image, angle=20, reshape=False)
    return gaussian_filter(image, sigma=0.5)

datagen = ImageDataGenerator(
    rotation_range=20,
    preprocessing_function=blur_only  # custom preprocessing
)

# Preview the generator's effect
images_augmented, labels_augmented = next(datagen.flow(train_images, train_labels, batch_size=25))
plt.figure(figsize=(10,10))
plt.title('Training Set - Modified')
for i in range(25):
    plt.subplot(5,5,i+1)
    plt.xticks([])
    plt.yticks([])
    plt.grid(False)
    image = images_augmented[i].squeeze()
    plt.imshow(image, cmap=plt.cm.binary)
    plt.xlabel(class_names[labels_augmented[i]])
plt.show()

# Model Building ------------------------------------------------------
# Building the neural network model requires configuring the input, hidden and output layers.

# Set up the layers
# The basic building block of the neural network is the layer. Layers extract 
# representation from the data fed into them.
# Most times we have to chain multiple layers together to solve the problem.
# 
# -The input layer do not help in any kind of learning, it only reformats the data.
# -Once we have flattened input data, we can add dense hidden layers to the network. Here we are using two dense layers.
# -The first Dense layer has 128 nodes (or neurons) and using 'relu' activation function.
# -The second (and last) layer returns a logits array with length of 10. Each node contains a 
#   score that indicates the current image belongs to one of the 10 classes. Note that here we are not using any activation function, 
#   so by default it will be linear activation function.

# Input Layer -----
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape = (28,28,1)),

    tf.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.3), # helps reduce overfitting
    tf.keras.layers.Dense(10)  # logits
])

# Compile the model ------------------------------------------------
# In this step we add all the required settings for the model training.
# Loss Function: To measure models accuracy during training.
# Optimizer: To update the model weights based on the input data and loss function output.
# Metrics: Used to monitor the training the and testing steps
# 
# The from_logits=True attribute inform the loss function that the output values generated by the model are not normalized, a.k.a. logits.
# Since softmax layer is not being added at the last layer, hence we need to have the from_logits=True to indicate the probabilities are not normalized.

model.compile(optimizer= 'adam', 
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics = ['accuracy'])

# Train the Model ------------------------------------------------
# -Feeding the training images and associated labels to the model.
# -Model learns the mapping of images and labels.
# -Then we ask model to perform predictions using test_images.
# -Verify the model predictions using test_labels.

#Feed the Model
# To start training, call the model.fit Its called fit because it "fits" the model to the training data.
# As the model trains, the loss and accuracy metrics are displayed. This model reaches an accuracy of about 0.91 (or 91%) on the training data.
start = time.perf_counter()

# To view in TensorBoard
logdir = os.path.join("logs/adam", datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
tensorboard_callback = tf.keras.callbacks.TensorBoard(logdir, histogram_freq=1)

#model.fit(train_images, train_labels, epochs= 10, callbacks = [tensorboard_callback])
model.fit(
    datagen.flow(train_images, train_labels, batch_size=64),
    epochs=10,
    validation_data=(test_images, test_labels),
    callbacks=[tensorboard_callback]
)

end = time.perf_counter()
print(f"Execution time: {end - start:.6f} seconds") # time required toexecute this cell once

# Model Accuracy ------------------
# In this step we compare the model's performance against test data
# As you can notice accuracy on the test dataset is less than the training dataset.
# This gap between accuracy represent overfitting. Overfitting happens when your models starts to decline in accuracy
# after certain amounts of epocs. Underfitting happens when it still has room to improve or grow, usually because it hasnt been trained enough.
# Preventing overfitting includes putting constraints on the complexity of a network by forcing its weights only to take small values, 
# which makes the distribution of weight values more "regular". This is called "weight regularization", and it is done by adding to 
# the loss function of the network a cost associated with having large weights. Essentially you want to make the model "Simpler".
# Other ways include droput - because individual nodes in the network cannot rely on the output of the others, each node must 
# output features that are useful on their own. Dropout, applied to a layer, consists of randomly "dropping out" (i.e. set to zero) 
# a number of output features of the layer during training.The "dropout rate" is the fraction of the features that are being zeroed-out; it is usually set between 0.2 and 0.5.
# another way is the combination f the 2 (dropout and constaints on complexity)

# what you really want is to develop models that generalize well to a testing set (or data they haven't seen before).
# meaning, they can predict. most models struggle with that and are only good with past data.
test_loss, test_acc = model.evaluate(test_images, test_labels, verbose= 2)
print(f'\nTest accuracy: {test_acc}')

# Make Predictions ---------------------------------------------------
# since our model is using the default 'linear activation function' we have to attach a softmax layer to 
# convert the logits to probabilities, which are easier to interpret.
probability_model = tf.keras.Sequential([model, tf.keras.layers.Softmax()])
predictions = probability_model.predict(test_images)

# 'predictions' will contain the prediction for each image in the training set. Lets check the first prediction
predictions[0]
# Since we have 10 nodes in the last layer(one for each class of image) we get 10 predictions for each image. Each number 
# represents the confidence score for each class of image. 
# We can choose the highest confidence score as final prediction of the model.
# gets teh highest value of the function
highest_confidence_score = np.argmax(predictions[0])
print(highest_confidence_score) # 9
# the 9th index class. class_names[9]-> ankle boot Let's cross-check with true value from test_labels
# verify
print(test_labels[0]) # 9

#Similarly to verify our predictions for other images, lets write functions that can return prediction, true label along with image.
def plot_image(i, predictions_array, true_label, img):
    """
    This method will plot the true image and also compare the prediction with true values if matching write the caption in green color else in red color.
    Format is : predicted class %confidence score (true class)
    
    Input:
        i: Index of the prediction to test
        predictions_array: Every prediction contain array of 10 number
        true_label: Correct image labels. In case of test data they are test_labels
        img: Test images. In case of test data they are test_images.
    """
    true_label, img = true_label[i], img[i]
    plt.grid(False)
    plt.xticks([])
    plt.yticks([])

    plt.imshow(img, cmap=plt.cm.binary) # For grayscale colormap

    predicted_label = np.argmax(predictions_array)
    if predicted_label == true_label:
        color = 'green'
    else:
        color = 'red'

    plt.xlabel("{} {:2.0f}% ({})".format(class_names[predicted_label],
                                100*np.max(predictions_array),
                                class_names[true_label]),
                                color=color)

plt.show()
plt.title('Plot image method')
plot_image(0, predictions[0], test_labels, test_images)

# Lets write a function that can plot a bar graph for each class prediction.
def plot_value_array(i, predictions_array, true_label):
    """
    This method will plot the percentage confidence score of each class prediction.
    
    Input:
        i: Index of the prediction to test
        predictions_array: Every prediction contain array of 10 number
        true_label: Correct image labels. In case of test data they are test_labels
    """
    true_label = true_label[i]
    plt.grid(False)
    plt.xticks(range(10))
    plt.yticks([])
    thisplot = plt.bar(range(10), predictions_array, color="#777777")
    plt.ylim([0, 1])
    predicted_label = np.argmax(predictions_array)

    thisplot[predicted_label].set_color('red')
    thisplot[true_label].set_color('green')
    
plt.show()
# Lets try with some random samaple and plot the results for verification.
i = 0
plot_value_array(i, predictions[i],  test_labels)

i = 12
plt.figure(figsize=(12,6))
plt.subplot(1,2,1)
plot_image(i, predictions[i], test_labels, test_images)
plt.subplot(1,2,2)
plot_value_array(i, predictions[i],  test_labels)
_ = plt.xticks(range(10), class_names, rotation=45)
plt.show()

'''
As you can see from above result that our prediction for test example 12 is
 Sandal with confidence score of 83%. But the true label for this 
 prediction is Sneaker. Remember that our models test accuracy is 88% means
   for 12% predictions will go wrong. In this case since Sandal and Sneaker looks a 
   lot alike, this prediction went wrong. Note that the model can be wrong even when 
   the prediction confidence score is very high!!

Now lets plot few more images and their predictions. We will use the below list for testing.
'''
test_list= [16, 17, 22, 23, 24, 25, 39, 40, 41, 42, 48, 49, 50, 51,66]
test_list[1]

# Plot the test images from 'test_list', their predicted labels, and the true labels.
# Color correct predictions in green and incorrect predictions in red.

test_list= [16, 17, 22, 23, 24, 25, 39, 40, 41, 42, 48, 49, 50, 51,66]
num_rows = 5
num_cols = 3
num_images = num_rows * num_cols
plt.figure(figsize=(2*2*num_cols, 2*num_rows))
for i in range(num_images):
  plt.subplot(num_rows, 2*num_cols, 2*i+1)
  plot_image(test_list[i], predictions[test_list[i]], test_labels, test_images)
  plt.subplot(num_rows, 2*num_cols, 2*i+2)
  plot_value_array(test_list[i], predictions[test_list[i]], test_labels)
plt.tight_layout()
plt.show()

#Using the Trained Model--------------------------------
#By default our model is optimized to make predictions on a batch, or collection of example at once.
#We can also use model to make prediction on single image
# Grab an image from the test dataset.
img = test_images[49]

print(img.shape)

# Add the image to a batch where it's the only member.
img = (np.expand_dims(img, 0))
print(img.shape)

#Now predict the correct label for above image (with shape 1, 28, 28) 
predictions_single = probability_model.predict(img)
# Remember that if we do "predictions = probability_model.predict(test_images)" then we get predictions for all test data"
print(f'Probabilty for all classes: {predictions_single}, \nBest confidence score for class: {np.argmax(predictions_single)}')

#Now lets plot prediction and value array plot for above iamge.
i = 49
plt.figure(figsize=(12,6))
plt.subplot(1,2,1)
plot_image(i, predictions_single[0], test_labels, test_images)
plt.subplot(1,2,2)
plot_value_array(i, predictions_single[0],  test_labels)
_ = plt.xticks(range(10), class_names, rotation=45)
plt.show()

