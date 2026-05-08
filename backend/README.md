# Backend code
## Backend server: orchestration.py
Core backend server running Flask. Serves POST and GET.
### Main
Establishes server running on localhost port 5005.  
Preloads the necessary models and establishes the predictor class.  

### predict
Handles when the server receives a POST request to the /predict endpoint.
- First validates the fields in the POST request
- Then sets the internal flags based on the request flag (model target, report flag, heatmap flag)
- Processes the image
    - Converts from bytestream to grayscale PIL Image
    - Runs through preprocessing
    - Stacks into 3 identical channels for use with model that expects RGB
- Gets the prediction from the target model and formats into expected response
- If the report flag is set: generates the report (saved locally to the backend)
    - If the heatmap flag is set: includes a heatmap in the report
- Returns the prediction for printing to the command line


### get_report
Handles when the server receives a GET request to the /report/\<filename\> endpoint.  
Where \<filename\> is a specific report filename, based on the image filename.  
In theory could support direct curl requests.
- First, checks that filename ends with .pdf, if not, adds the .pdf suffix.  
This is meant to handle "/report/image" but will throw an error on "/report/image.png"
- Then checks the file exists, if not throws an error.
- Finally, returns the pdf file over HTTP

## Inference files
Core files for model inference and reporting
### gradCAM.py
Contains functions to generate and utilise Grad-CAM++ attention heatmaps
- generate_heatmap: takes a preloaded model, image tensor, gender tensor, and target layer.  
Then returns a numpy array of the attention weights
    - **IMPORTANT** The target layer is currently hardcoded in predictor.py  
    This targets a deep convolutional layer in EfficientNet-B4.  
    This must be changed if the model is changed from EffNet-B4.
- overlay_heatmap: takes a numpy array heatmap and a PIL Image or image tensor.  
Then returns a cv2 processed image with the heatmap overlaid on the input image.

### model_loader.py
Contains the load_model function to load a desired model.  
This is based on model structures defined in training/models.py.  
Model is selected based on target case, then loads weights from supplied path.  
Finally the model is set into evaluation mode and returned.  
This function is called in orchestration.py during setup.

### predictor.py
Contains the AgeGenderPredictor class to handle predictions.  
This is initialised using a dictionary of preloaded models.  
Sets models to evaluation mode again as a redundancy.  
Serves predict() function that takes target case, image tensor, gender, and heatmap flag.  
Returns a dictionary containing 'bone_age', 'gender', and optionally 'heatmap'.  
**NOTE** The test case model and processing is deprecated and intended to be replaced with a pure gender prediction model in future.  

### reporting.py
Contains functions required to generate a PDF report with prediction results.  
- pil_to_rl_image: takes a pil image and an output size. Loads this image into the IO buffer to serve as a proxy for loading a stored image (as reportlab expects to load the image).
- generate_report: takes output path, original image, prediction result, optional heatmap, and filename.  
Then generates a report containing these elements and saves the pdf to the backend server.  
This report is then fetched using the GET endpoint declared in orchestration.py.

## Model files
This folder contains the .pth files of model weights for the models to be loaded.
- EffB4_25p_25.pth: most accurate predictions, very weak gradients for Grad-CAM++
- EffB4_25p_50.pth: high error predictions, better gradients for Grad-CAM++
- OsteoVision.pth: deprecated weights for MobileNetV2 model.  

These may warrant renaming in future.

## Reports folder
Empty folder that exists to be loaded into the docker image for the backend server to serve as location for saving reports.

## Training files
These files were core to training the models used in the tool.
### Data folder
Contains the training data labels for the RSNA train, validation, and test datasets.  
These are not needed for the tool, but are valuable for future development in model training.  

### BatchTrainer.py
This messy file was coopted from prior computer vision work, it was used to train EffNetB4 models.  
However, it has only been included as an example to help future development, it likely requires modification to make run in current location.

### models.py
Contains the model definitions for each of the models used in the tool.  
These definitions inform the model loader for weight mapping.  
The MobileNetV2 model in here is deprecated and intended to be reworked into a gender prediction model in future.

### preprocessing.py
Contains the process_image function to process input images before model use.  
Contains a stub for augmentations as matching the Deeplasia paper, however this is not used.  
Applies CLAHE for contrast enhancement, then resizes image to 512x512, and normalises with mean 0 and standard deviation 0.  
These are very basic preprocessing steps, and it is strongly intended to improve this for future model training and deployment.
