from flask import Flask, request, jsonify, send_from_directory, abort
from flask_cors import CORS
from training.preprocessing import preprocess_image
from inference.model_loader import load_model
from inference.predictor import AgeGenderPredictor
from inference.reporting import generate_report
from PIL import Image
import io
import os

# Initialise Flask app
app = Flask(__name__)
CORS(app)

# Model load and config
gendermodel = load_model(target="test", model_path="model/OsteoVision.pth")
testmodel = load_model(target="default", model_path="model/EffB4_25p_25.pth")
predictor = AgeGenderPredictor({"default": testmodel, "test": gendermodel}, use_cuda=False)

@app.route("/predict", methods=["POST"])
def predict():
    if 'image' not in request.files:
        return jsonify({"error": "No image part in the request"}), 400

    image = request.files['image']
    if image.filename == '':
        return jsonify({"error": "No selected file"}), 400
    
    flags = request.form.get("flags")
    if not flags:
        return jsonify({"error": "No flags given"}), 400
    match flags:
        case "simple":
            target = "default"
            heatmap_flag = False
            report_flag = False
        case "sreport":
            target = "default"
            heatmap_flag = False
            report_flag = True
        case "hreport":
            target = "default"
            heatmap_flag = True
            report_flag = True
        case "test":
            target = "test"
            heatmap_flag = False
            report_flag = False

    try:
        # Process image
        image = Image.open(io.BytesIO(image.read())).convert('L')
        processed_image = preprocess_image(image)
        processed_image = processed_image.repeat(3,1,1) #convert to 3-channel for efficientnet

        # Perform prediction on image
        male = int(request.form.get("sex", 0))
        result = predictor.predict(target, processed_image.unsqueeze(0), male=male, heatmap_flag=heatmap_flag)
        bone_age = abs(result["bone_age"]) # take absolute in case of accidental negative value
        gender = result["gender"]
        years, months = divmod(bone_age, 12) # convert bone age to years and months
        prediction = f"Bone age: {bone_age} ({int(years)} years and {months:.1f} months), Gender: {gender['label']}"
        name = '.'.join(str(request.form.get("filename")).split('.')[:-1]) #strips the file suffix off the end, allows for names with periods
        if report_flag:
            heatmap = None
            if heatmap_flag:
                heatmap = result["heatmap"]
            generate_report(f"reports/{name}.pdf", image, prediction, heatmap, name)
            

        # Return prediction
        return jsonify({"prediction": prediction}), 200
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

@app.route("/report/<filename>", methods=["GET"])
def get_report(filename):
    # Add pdf suffix if only name is used
    if not filename.endswith(".pdf"):
        filename += ".pdf"
    
    # Define reports directory
    reports_dir = os.path.join(os.getcwd(), "reports")

    # Check file exists
    file_path = os.path.join(reports_dir, filename)
    if not os.path.isfile(file_path):
        return jsonify({"error": "Report not found"}), 404
    
    try:
        #Send the file
        return send_from_directory(reports_dir, filename, as_attachment=True)
    except Exception as e:
        return jsonify({"error": f"Failed to retrieve report: {str(e)}"}), 500

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5005)