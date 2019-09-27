# Guiding Principles

What we had in mind as we developed the tool was to make the utility classes as flexible as possible. We went with the philosophy that the utility tools to create the heatmaps and activation should be able to adapt to nearly any CNN model in Keras.  

We also separated the processing of the heatmaps and activations from drawing and processing the image.  

Lastly, as we wanted the utility classes to be applied universally to any Keras model, we went with creating more wrapper classes, that utilises lower-level classes to create the final tool.  

As such some readability and code structure is compromised at the highest level.

A brief layout of the interaction between the classes:   
![Guiding Principles Layout](https://github.com/chuanhao01/XVis_Tool/blob/master/content/wiki/home/guide_layout.png)