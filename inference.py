import torch
import streamlit as st
from torchvision import transforms, models
from PIL import Image
from transformers import AutoModel, AutoTokenizer


CONFIG = {
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'class_retinopathy_grade': 6,
    'class_risk_macular_edema': 2,
    'caption_dimension': 768,
    'fusion_hidden_dimension': 512,
    'BERT_model': 'emilyalsentzer/Bio_ClinicalBERT',
    'model_pth_path': 'model/retinal_disease_classifier.pth',
    'retinopathy_grade_ref': {
        0: 'Normal',
        1: 'Mild Retinopathy',
        2: 'Moderate Retinopathy',
        3: 'Severe Retinopathy',
        4: 'Proliferative Retinopathy',
        5: 'Risk of Macular Edema'
    },
    'risk_macular_ref': {
        0: 'No Risk',
        1: 'At Risk'
    }
}


class FusionGate(torch.nn.Module):
    def __init__(self, img_dim, caption_dim, hidden_dim=CONFIG['fusion_hidden_dimension'], num_layer_gate_layer=2, residual_alpha_term=0.1):
        super().__init__()

        self.__residual_alpha_term = residual_alpha_term

        self.dim_img_change = torch.nn.Linear(in_features=img_dim, out_features=hidden_dim)
        self.dim_caption_change = torch.nn.Linear(in_features=caption_dim, out_features=hidden_dim)

        gate_layer = []
        in_dim = hidden_dim * 2

        for i in range(num_layer_gate_layer):
            gate_layer.append(torch.nn.Linear(in_features=in_dim, out_features=hidden_dim))
            gate_layer.append(torch.nn.ReLU())
            gate_layer.append(torch.nn.LayerNorm(normalized_shape=hidden_dim))

            in_dim = hidden_dim

        gate_layer.append(torch.nn.Linear(in_features=hidden_dim, out_features=hidden_dim))
        gate_layer.append(torch.nn.Sigmoid())

        self.gate_layer = torch.nn.Sequential(*gate_layer)

    def forward(self, img_features, caption_features):
        img_feat = self.dim_img_change(img_features)
        cap_feat = self.dim_caption_change(caption_features)

        fusion_feat = torch.cat([img_feat, cap_feat], dim=-1)

        gate_weight = self.gate_layer(fusion_feat)

        gated_fusion = gate_weight * img_feat + (1 - gate_weight) * cap_feat

        # Use residual safety term <-- Prevents overconfidence should gate_weight be 0 or 1
        return gated_fusion + self.__residual_alpha_term * (img_feat + cap_feat)


class Model(torch.nn.Module):
    def __init__(self, caption_proj_dim=512, gate_hidden_dim=512, num_gate_layers=2, out1=1024, out2=512, out3=256, dropout1=0.3, dropout2=0.4, dropout3=0.5, residual_alpha=0.1):
        super().__init__()

        # Image feature extractor using ResNet50
        self.extractor = models.resnet50(pretrained=True)
        in_features = self.extractor.fc.in_features # Extract only the vector feature importance
        self.extractor.fc = torch.nn.Identity()

        for p in self.extractor.parameters():
            p.requires_grad = False

        # Text Dimensionality change
        self.txt_proj = torch.nn.Linear(CONFIG['caption_dimension'], caption_proj_dim)

        self.fusion_gate_layer = FusionGate(img_dim=in_features, caption_dim=caption_proj_dim, hidden_dim=gate_hidden_dim, num_layer_gate_layer=num_gate_layers, residual_alpha_term=residual_alpha)

        # Fusion Layer
        self.fusion_mlp_layer = torch.nn.Sequential(
            torch.nn.Linear(in_features=gate_hidden_dim, out_features=out1),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout1),

            torch.nn.Linear(in_features=out1, out_features=out2),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout2),

            torch.nn.Linear(in_features=out2, out_features=out3),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout3)
        )

        # Retinopathy Grade Classifier
        self.retinopathy_grade_clas_layer = torch.nn.Linear(in_features=out3, out_features=CONFIG['class_retinopathy_grade'])

        # Macular Edema Risk Classifier
        self.macular_clas_layer = torch.nn.Linear(in_features=out3, out_features=CONFIG['class_risk_macular_edema'])

    def forward(self, img, caption):
        img_features = self.extractor(img)
        cap_features = self.txt_proj(caption)

        fusion_gate_features = self.fusion_gate_layer(img_features, cap_features)

        fusion_features = self.fusion_mlp_layer(fusion_gate_features)

        grade = self.retinopathy_grade_clas_layer(fusion_features)
        risk = self.macular_clas_layer(fusion_features)

        return grade, risk


img_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])


@st.cache_resource
def load_model():
    checkpoint = torch.load(
        CONFIG['model_pth_path'],
        map_location=CONFIG['device'],
        weights_only=False
    )

    cfg = checkpoint["config"]

    model = Model(
        caption_proj_dim=cfg["caption_proj_dim"],
        gate_hidden_dim=cfg["gate_hidden_dim"],
        num_gate_layers=cfg["num_gate_layers"],
        out1=cfg["out1"],
        out2=cfg["out2"],
        out3=cfg["out3"],
        dropout1=cfg["dropout1"],
        dropout2=cfg["dropout2"],
        dropout3=cfg["dropout3"],
        residual_alpha=cfg["residual_alpha"],
    ).to(CONFIG["device"])

    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    return model


@st.cache_resource
def load_text_encoder():
    tokenizer = AutoTokenizer.from_pretrained(CONFIG['BERT_model'])
    model = AutoModel.from_pretrained(CONFIG['BERT_model']).to(CONFIG['device'])
    model.eval()
    return tokenizer, model

def encode_caption(text: str):
    tokenizer, encoder = load_text_encoder()

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    )
    inputs = {k: v.to(CONFIG['device']) for k, v in inputs.items()}

    with torch.no_grad():
        cls = encoder(**inputs).last_hidden_state[:, 0, :]
        cls = torch.nn.functional.normalize(cls, dim=-1)

    return cls


def predict(img_input, caption_text):
    model = load_model()

    img = Image.open(img_input).convert("RGB")
    img = img_transform(img).unsqueeze(0).to(CONFIG['device'])

    caption_emb = encode_caption(caption_text)

    with torch.no_grad():
        grade_logits, risk_logits = model(img, caption_emb)
        grade_probs = torch.softmax(grade_logits, dim=1)[0]
        risk_probs = torch.softmax(risk_logits, dim=1)[0]

    grade_idx = grade_probs.argmax().item()
    risk_idx = risk_probs.argmax().item()

    return {
        "grade": CONFIG['retinopathy_grade_ref'][grade_idx],
        "grade_confidence": grade_probs[grade_idx].item() * 100,
        "risk": CONFIG['risk_macular_ref'][risk_idx],
        "risk_confidence": risk_probs[risk_idx].item() * 100
    }
