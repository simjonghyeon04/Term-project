from functools import lru_cache
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import models


@lru_cache(maxsize=1)
def _load_resnet18():
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.eval()
    preprocess = weights.transforms()
    categories = weights.meta["categories"]
    return model, preprocess, categories


def predict_cat_or_dog(image: Image.Image) -> dict:
    model, preprocess, categories = _load_resnet18()
    img_rgb = image.convert("RGB")
    input_tensor = preprocess(img_rgb).unsqueeze(0)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = F.softmax(logits, dim=1)[0]

    # ImageNet에서 고양이(151~285 중 고양잇과/고양이류)와 개(151~268) 클래스 확률 집계
    cat_indices = [
        i for i, name in enumerate(categories)
        if "cat" in name.lower() or "tabby" in name.lower() or "lynx" in name.lower() or "leopard" in name.lower() or "tiger" in name.lower() or "lion" in name.lower()
    ]
    dog_indices = [
        i for i, name in enumerate(categories)
        if any(k in name.lower() for k in [
            "terrier", "retriever", "spaniel", "hound", "shepherd", "bulldog",
            "poodle", "beagle", "husky", "malamute", "chihuahua", "pug",
            "corgi", "collie", "boxer", "dalmatian", "samoyed", "akita",
            "schnauzer", "rottweiler", "doberman", "whippet", "saluki",
            "weimaraner", "vizsla", "bloodhound", "basset", "borzoi", "affenpinscher",
        ])
    ]

    cat_score = float(probs[cat_indices].sum().item()) if cat_indices else 0.0
    dog_score = float(probs[dog_indices].sum().item()) if dog_indices else 0.0

    top_prob, top_idx = torch.max(probs, dim=0)
    top_label = categories[int(top_idx.item())]
    top_conf = float(top_prob.item())

    if cat_score >= dog_score:
        binary_label = "고양이 (Cat)"
        binary_conf = cat_score
    else:
        binary_label = "개 (Dog)"
        binary_conf = dog_score

    top3_probs, top3_indices = torch.topk(probs, k=3)
    top3 = [
        {"label": categories[int(idx.item())], "confidence": round(float(p.item()), 4)}
        for p, idx in zip(top3_probs, top3_indices)
    ]

    return {
        "binary_label": binary_label,
        "binary_confidence": round(binary_conf, 4),
        "cat_score": round(cat_score, 4),
        "dog_score": round(dog_score, 4),
        "imagenet_top1": top_label,
        "imagenet_top1_confidence": round(top_conf, 4),
        "top3": top3,
    }