import torch
import torch.nn.functional as F
from inference.gradCAM import generate_heatmap #working directory when building docker image is actually the parent directory

class AgeGenderPredictor:
    """
    Unified predictor to support bone age and gender prediction.
    """
    def __init__(self, models: dict, use_cuda: bool = False):
        self.models = models
        self.use_cuda = use_cuda

        for model in self.models.values():
            model.eval()
            if self.use_cuda:
                model.cuda()

    def predict(self, target, image_tensor, male: 1.0, heatmap_flag: False):
        """
        Perform prediction with image and gender input.

        Returns:
            dict with 'bone_age', 'gender', and optionally 'heatmap'
        """
        with torch.no_grad():
            if self.use_cuda:
                image_tensor = image_tensor.cuda()
                sex_tensor = torch.tensor([male]).long().cuda()
            else:
                sex_tensor = torch.tensor([male]).long()
                #sex_tensor = torch.tensor(male_list, dtype=torch.long) #consider for scalability later

            age_model = self.models.get(target)
            if age_model is None:
                raise ValueError(f"Missing {target} in models dictionary")

            match target:
                case "test":
                    outputs = age_model(image_tensor, sex_tensor)
                    # Note this model outputs a male and a female logit
                    # The higher confidence logit is selected as gender.
                    if outputs['sex_logits'].numel() > 0:
                        bone_age_pred = outputs['bone_age']
                        gender_logits = outputs['sex_logits']
                        gender_probs = torch.softmax(gender_logits, dim=1)
                        if gender_probs[0, 1].item() >= gender_probs[0, 0].item():
                            gender_label = "male"
                            gender_prob = gender_probs[0, 1].item()
                        else:
                            gender_label = "female"
                            gender_prob = gender_probs[0, 0].item()
                        gender_result = {
                            "label": gender_label,
                            "confidence": round(gender_prob, 3)
                        }
                    else:
                        bone_age_pred = outputs['bone_age']
                        gender_result = None

                    result = {
                        "bone_age": round(bone_age_pred.item(), 2)
                    }
                    if gender_result:
                        result["gender"] = gender_result
                    if heatmap_flag:
                        with torch.enable_grad():
                            heatmap = generate_heatmap(age_model, image_tensor, sex_tensor, target_layer="")
                            result["heatmap"] = heatmap
                case "default":
                    output = age_model(image_tensor, sex_tensor)
                    unnormalised = output.squeeze().item() * 41.18 + 127.32
                    #raise TypeError(f"output: {output}")
                    gender = "male" if male else "female"
                    result = {
                        "bone_age": round(unnormalised, 2), #squeeze in case of non-scalar
                        "gender": {"label": gender}
                    }
                    if heatmap_flag:
                        with torch.enable_grad():
                            heatmap = generate_heatmap(age_model, image_tensor, sex_tensor, target_layer="base.features.7.1.block.3.1") #efficientnet_b4 deepest convolution block
                            result["heatmap"] = heatmap

            return result