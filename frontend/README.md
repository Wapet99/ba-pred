# Frontend code
## CLI: cli.py
Core command line handling
### Main
Parses arguments provided on the command line and passes them to the handler
Accepts the following modifier flags:
| Flag | Alternate | Description |
| :---: | :---: | :--- |
| -s | --simple | Simple mode, loads supplied image or images, requests gender in command line, prints output to console |
| -sr | --sreport | Simple mode with report, generates a pdf report for each image after running simple mode |
| -hr | --hreport | Heatmap with report, includes an attention heatmap showing model attention overlaid on original image |
| -t | --test | Test output mode, for internal testing use |

### Handler
Initial handling of input.
- First checks if supplied an individual file or directory
- Then checks supplied image has the correct filetype
    - If correct, prints a loading message to console, then passes to processing
    - If not correct, prints an error message to console

### process_image
- Opens the image
- If flag requires user-input sex, prints to console and waits for input
- Sends image as POST to /predict endpoint of backend server at port 5005
    - package includes files (the image) and data (flags, sex, filename)
- Waits for response
    - If a success response is received, prediction is taken from data, or an error message if no prediction
    - If error response, prints error code and error details
- If any of the above fails, prints an error contacting backend

## Running the frontend code
### docker build -t osteovision .
1. This is made unnecessary when generating the whole project with docker compose up in main folder

### docker run --rm -it -v /local/image/directory:/images osteovision run -flag /images/image.png
1. --rm tells docker to remove the container after running
2. -it tells docker to run in interactive mode, allowing user input to console
3. -v /local/image/directory:/images tells docker to map /local/image/directory on the PC to /images in the docker container
    - This allows the docker image to see and use this folder while running
4. OsteoVision run -flag /images/image.png tells the program to run in the flag-specified mode and use the image at /images/image.png
    - Alternatively, drop the "image.png" from the end to run on all files in the "directory" folder