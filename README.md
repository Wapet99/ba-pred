# OsteoVision:DONUTBAM - Bone Age Prediction Tool
Osteovision:DONUTBAM is a dockerised bone age prediction tool built on a RESTful service with a simple API for processing X-ray images to predict bone age in months. This tool also offers features like the ability to save predictions to a PDF report, and include model attention heatmaps using Grad-CAM++.

## Structure
```
DONUTBAM
│   .gitignore                  #Instucts git to ignore contents of backend/data
│   docker-compose.yml          #Instructions used by docker when running docker compose up
│   README.md                   #This readme
│   evaluation.py               #File used to evaluate model against RSNA test set
│   evaluation_results.csv      #Results of evaluation on RSNA test set
│
├───backend
│   │   Dockerfile              #Docker instructions for backend
│   │   orchestration.py        #Main backend API
│   │   requirements.txt        #Required python packages for backend
│   │   vis.ipynb               #Jupyter notebook to visualise image changes across pipeline
│   │   README.md               #Backend readme (describes backend files and functions)
│   │
│   ├───inference
│   │       gradCAM.py          #Contains Grad-CAM and heatmap functions
│   │       model_loader.py     #Contains functions for loading models
│   │       predictor.py        #Contains predictor class
│   │       reporting.py        #Contains report generation functions
│   │
│   ├───model
│   │       EffB4_25p_25.pth    #Model weights for EfficientNetB4: Highest accuracy
│   │       EffB4_25p_50.pth    #Model weights for EfficientNetB4: Better gradients
│   │       OsteoVision.pth     #Model weights for gender model
│   │
│   ├───reports
│   │       .gitkeep            #Ensures reports folder remains in repo structure
│   │
│   └───training
│       │   models.py           #Contains model definitions for all models used
│       │   preprocessing.py    #Contains image preprocessing functions
│       │   batchtrainer.py     #File used for model training 
│       │
│       └───data
│               .gitkeep        #Ensures data folder remains in repo structure
│
└───frontend
        cli.py                  #Main frontend CLI file
        cli_tests.py            #Tests for frontend CLI (deprecated)
        Dockerfile              #Docker instructions for frontend
        README.md               #Frontend readme (describes frontend files and functions)
        requirements.txt        #Required python packages for frontend
```


## Installation
1. Download or clone the repository.
2. Ensure docker is running.
3. Navigate to inside the main folder in a terminal window.
4. Build the service using docker (this can take a few minutes on first run):
```bash
docker compose up
```
Note, this will lock the terminal window while the app is running.  
Use **ctrl+c** (windows/unix) or **cmd+.** (mac) in this terminal window to stop the app.

## Usage
From another terminal window, the app can then be run using the command:
```bash
docker run --rm -it -v /local/image/directory:/images osteovision run -flag /images/image.png
```
- /local/image/directory is the path to the folder where the images you want processed are stored.
Try dragging the folder onto the terminal window in mac or windows to quickly enter this path.
- :/images then tells the docker container to treat your local folder as a folder called /images inside the docker image. Do not change this.
- /images/image.png should replace the image.png with the filename of the actual image you want processed.  
If the folder contains multiple images you want processed, simply enter /images/ instead.
- The -flag should be replaced with a flag from the following options:

| Flag | Alternate | Description |
| :---: | :---: | :--- |
| -s | --simple | Simple mode, loads supplied image or images, requests gender in command line, prints output to console |
| -sr | --sreport | Simple mode with report, generates a pdf report for each image after running simple mode |
| -hr | --hreport | Heatmap with report, includes an attention heatmap showing model attention overlaid on original image |
| -t | --test | Test output mode, for internal testing use |