import argparse
import os
import sys
import requests

def process_image(image_path, flags):
    try:
        with open(image_path, 'rb') as image_file:
            filename = os.path.basename(image_path)
            if flags in ["simple", "sreport", "hreport"]:
                sex = input(f"Please enter gender for {filename} (1 for male, 0 for female): ")
            else:
                sex = None
            # Send prediction request to backend at http://localhost:5005/predict
            response = requests.post("http://host.docker.internal:5005/predict", files={"image": image_file}, data={"flags":flags, "sex":sex, "filename":filename})
        if response.status_code == 200:
            data = response.json() #Decode json response once
            prediction = data.get("prediction", "No prediction in response") #Get prediction or alert that no prediction came
            print(f"Prediction result: {prediction}")
        else:
            print(f"Backend error: {response.status_code} - {response.text}")
    except Exception as e:
            print(f"Error contacting backend: {e}")

## Simple mode
# Take in images/directory and spit out prediction results to the command line
def handler(image_path, flags):
    if os.path.isfile(image_path) and image_path.lower().endswith(".png"):
        filename = os.path.basename(image_path)
        directory = os.path.dirname(image_path)
        print(f"Loading {filename} now")
        process_image(image_path, flags)
        if flags in ["sreport", "hreport"]:
            download_report(filename, directory)
    elif os.path.isdir(image_path):
        for root, _, files in os.walk(image_path):
            for file in files:
                if file.lower().endswith(".png"): #check that files are png images
                    full_path = os.path.join(root, file)
                    print(f"Loading {file} now")
                    process_image(full_path, flags)
                    if flags in ["sreport", "hreport"]:
                        download_report(file, root)
    else:
        print("Image unavailable, make sure to use .png")
    
    
def download_report(filename, directory):
        filename = '.'.join(filename.split('.')[:-1]) #strips the file suffix off the end, allows for names with periods
        url = f"http://host.docker.internal:5005/report/{filename}"
        response = requests.get(url)

        if response.status_code == 200:
            reports_dir = os.path.join(directory, "PredictionReports")
            os.makedirs(reports_dir, exist_ok=True) # Create PredictionReports subfolder if not already existing
            output_path = os.path.join(reports_dir, f"{filename}.pdf")
            with open(output_path, "wb") as f:
                f.write(response.content)
            print(f"Report downloaded successfully to {output_path}")
        else:
            print(f"Backend file error: {response.status_code} - {response.text}")


def main():
    parser = argparse.ArgumentParser(description="OsteoVision CLI")
    subparsers = parser.add_subparsers(dest="command")

    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("-s", "--simple", help="Simple Output Mode")
    run_parser.add_argument("-sr", "--sreport", help="Simple Output Mode with pdf report")
    run_parser.add_argument("-hr", "--hreport", help="Simple Output Mode with heatmap in report")
    run_parser.add_argument("-t", "--test", help="Test Output Mode")

    args = parser.parse_args()

    if args.command == "run" and args.simple:
        handler(args.simple, "simple")
    elif args.command == "run" and args.sreport:
        handler(args.sreport, "sreport")
    elif args.command == "run" and args.hreport:
        handler(args.hreport, "hreport")
    elif args.command == "run" and args.test:
        handler(args.test, "test")
    else:
        parser.print_help()

if __name__ == "__main__":
    main()