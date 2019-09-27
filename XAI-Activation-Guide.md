# XAI Activations

### What is the xai_activations.py file for? 
This file is the class for showing the activations of the intermediate layers in a Convolutional Neural Network. The image below shows the activations as a grid, with each block showing each activation of the all the filters of one intermediate layer.

### How does it work?
The whole basic idea is this: In order to show all the activations of one layer in the CNN, we make a model that can output all the activations of that one layer after receiving the image as input.

Below illustrates the model to output the activations. 
For example, if the intermediate layer selected was Conv Layer 2,

![alt text](https://github.com/chuanhao01/XVis_Tool/blob/master/content/wiki/guide/CNN_Image.png)

then the model would be of this architecture.

![alt text](https://github.com/chuanhao01/XVis_Tool/blob/master/content/wiki/guide/Activation_Model_Image.png)


Let's go through the code. What we need to get the activations of one intermediate layer are:
* The image you want to model to predict (needs to be preprocessed)
* The model itself (needs to be a keras model with an input layer)
* The desired layer you want to show the activations (needs to be a string containing the name of the layer)
* The specific activation / channel you want to display (optional, if specified, has to be an integer in the correct range, meaning in range(0, no. activations))

Since there are multiple activations per layer, we cannot use the Keras Sequential API as it only allows for one output.
We have to use the Keras Model API instead to create a model to give multiple outputs.

Let's get all the libraries we need first
```python
from keras import models
import numpy as np
```
Then we need to create a model to output the activations of the specific layer selected.
```python
layer_outputs = [keras_model.get_layer(desired_layer).output]
activation_model = models.Model(inputs = keras_model.input, outputs = layer_outputs)
```
Now that we have our model to give us the activations, get the activations! 
```python
layer_activations = activation_model.predict(image)

# This is done such that the (1, size, size, num_features) layer activations np array just becomes (size, size, num_features)
# Since there would only be one layer
layer_activations = layer_activations[0]
```
After getting the activations, we need to process each activation / channel and return a list of the activations.
```python
# List of channel_images to return
channel_image_list = []
        
# Number of features in the feature map of that one layer
num_features = layer_activations.shape[-1]
            
# Now, we need to loop through all the channels/features of that one desired layer
for channel_index in range(num_features):
    channel_image = layer_activations[:, :, channel_index]
    channel_image -= channel_image.mean() # Post-processes the feature to make it visually palatable
    channel_image /= channel_image.std()
    channel_image *= 64
    channel_image += 128
    channel_image = np.clip(channel_image, 0, 255).astype('uint8')
    channel_image_list.append(channel_image)
```
Depending if the channel to be displayed is specified, give a list of all the channels or a list of one channel
```python
# If a channel is selected to be displayed, just return a list with one channel image
if(channel_to_display or channel_to_display == 0):
    return [channel_image_list[channel_to_display]]
# Else just return the whole list
else:
    return channel_image_list
```
Now if we just string everything together, we would get this function:
```python
def visualise_intermediate_layers(self, image, keras_model, desired_layer, channel_to_display = None):
    # Creating the model based on the layer selected
    layer_outputs = [keras_model.get_layer(desired_layer).output]
    activation_model = models.Model(inputs = keras_model.input, outputs = layer_outputs)
    
    # Get all the activations from the desired layer
    layer_activations = activation_model.predict(image)
    
    # This is done such that the (1, size, size, num_features) layer activations np array just becomes (size, size, num_features)
    # Since there would only be one layer
    layer_activations = layer_activations[0]
    
    # List of channel_images to return
    channel_image_list = []
    
    # Number of features in the feature map of that one layer
    num_features = layer_activations.shape[-1]
        
    # Now, we need to loop through all the channels/features of that one desired layer
    for channel_index in range(num_features):
        channel_image = layer_activations[:, :, channel_index]
        channel_image -= channel_image.mean() # Post-processes the feature to make it visually palatable
        channel_image /= channel_image.std()
        channel_image *= 64
        channel_image += 128
        channel_image = np.clip(channel_image, 0, 255).astype('uint8')
        channel_image_list.append(channel_image)


    # If a channel is selected to be displayed, just return a list with one channel image
    if(channel_to_display or channel_to_display == 0):
        return [channel_image_list[channel_to_display]]
    # Else just return the whole list
    else:
        return channel_image_list
```
### Some things to note
For this function to work properly, two things must be set correctly:
1. The image passed in as input has to be a 4-dimensional numpy array (1, size, size, no. features) and if the model has a preprocess input function, pass the image input through the function before passing in the image to the main function.

2. The Keras Model passed in has to have a input layer. To check if your Keras Model has an input layer, just use the model.summary() function.
The very first layer should be an InputLayer. 
If not, use the Model API to build your model. 

### So, what now??
Now you have the list of channels / activations which are essentially a list of numpy arrays. 
How exactly would you see / visualise them?

By using matplotlib! 

Now we just need to iterate through the list and plot the channels / activations as a grid.

Below is an example of showing the activations / channels using a vgg16 model trained on the [MNIST dataset](https://en.wikipedia.org/wiki/MNIST_database).

First we need to get all the activations of the specified layer.
```python
desired_layer = 'block1_conv2'
output = visualise_intermediate_layers(mnist_img, mnist_model, desired_layer)
```
Next we just need to plot the channels in a grid, with 16 images of activations per row.
```python
# Number of images per row
images_per_row = 16

# Number of channels 
num_channels = len(output)

# Number of columns of the grid
num_columns = images_per_row

# Number of rows of the grid
num_rows = num_channels // num_columns

# Size of the image
size = output[0].shape[0]

grid = np.zeros((size * num_rows, size * num_columns))

for row in range(num_rows): 
for column in range(num_columns):
    channel_image = output[row * num_columns + column]
    grid[row * size : (row + 1) * size, column * size : (column + 1) * size] = channel_image

scale = 1. / size
plt.figure(figsize=(scale * grid.shape[1],
                scale * grid.shape[0]))
plt.title(desired_layer)
plt.grid(False)
plt.imshow(grid, aspect='auto', cmap='viridis')
```
The following output should look something like this:

![alt text](https://github.com/chuanhao01/XVis_Tool/blob/master/content/wiki/guide/ACTIVATIONS%20OF%20DIGIT%207%20block1conv1.png)

Congratulations! We now have successfully visualised all the activations of one intermediate layer in a CNN!

### How does visualising the activations of the intermediate layers explain the decision making of a CNN?
Every image has its own different features that allow us, humans to distinguish and classify one image from another.
For example, lets take the MNIST dataset of handwritten digits.
You would probably recognise the number 8 as a oval above and with another oval below. 

![alt text](https://github.com/chuanhao01/XVis_Tool/blob/master/content/wiki/guide/Digit_8_features.png)

As for the number 7, you might recognise a 7 when you see a horizontal line with a diagonal line attached to the right end of the horizontal line.

![alt text](https://github.com/chuanhao01/XVis_Tool/blob/master/content/wiki/guide/Digit_7_features.png)

By visualising the activations of the intermediate layers in a CNN, we are able to pry open and see what features the CNN is extracting from the image when classifying images. From there, we, humans can deduce how the CNN came to its decision for classifying a certain image. In order to demonstrate this, let's take a look at the activations from the VGG16 architecture CNN trained for the classification of MNIST dataset. Below shows what the activations look like for the first few layers when the CNN classifies the digit 8:

![alt text](https://github.com/chuanhao01/XVis_Tool/blob/master/content/wiki/guide/block1_conv1.png)

![alt text](https://github.com/chuanhao01/XVis_Tool/blob/master/content/wiki/guide/block1_conv2.png)

![alt text](https://github.com/chuanhao01/XVis_Tool/blob/master/content/wiki/guide/block2_conv1.png)

From the activations above, we can see that the CNN is looking at the low level features of the digits, such as the small edges of the digits. 

Now let's see what the activations look like for the later/deeper layers in the CNN:

![alt text](https://github.com/chuanhao01/XVis_Tool/blob/master/content/wiki/guide/block3_conv1.png)

![alt text](https://github.com/chuanhao01/XVis_Tool/blob/master/content/wiki/guide/block3_conv2.png)

From the activations above, we can see that now the CNN is extracting features that are a lot more complex, such as the 
different parts/components of the digits, like the ovals, horizontal lines, vertical lines, etc.

From the activations in the deeper layers, then we can see that classifies the digit as a 8 because the CNN sees the two loops.

As such, this would be how visualising intermediate layers give more insight into how the CNN sees and ultimately explains how it came to its decision of classifying a certain image to a certain class/category due to whatever features the CNN is seeing.