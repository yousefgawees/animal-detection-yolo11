CLASSES = ["Bear", "Brown bear", "Bull", "Butterfly", "Camel", "Canary", "Caterpillar", "Cattle", "Centipede", "Cheetah", "Chicken", "Crab", "Crocodile", "Deer", "Duck", "Eagle", "Elephant", "Fish", "Fox", "Frog", "Giraffe", "Goat", "Goldfish", "Goose", "Hamster", "Harbor seal", "Hedgehog", "Hippopotamus", "Horse", "Jaguar", "Jellyfish", "Kangaroo", "Koala", "Ladybug", "Leopard", "Lion", "Lizard", "Lynx", "Magpie", "Monkey", "Moths and butterflies", "Mouse", "Mule", "Ostrich", "Otter", "Owl", "Panda", "Parrot", "Penguin", "Pig", "Polar bear", "Rabbit", "Raccoon", "Raven", "Red panda", "Rhinoceros", "Scorpion", "Sea lion", "Sea turtle", "Seahorse", "Shark", "Sheep", "Shrimp", "Snail", "Snake", "Sparrow", "Spider", "Squid", "Squirrel", "Starfish", "Swan", "Tick", "Tiger", "Tortoise", "Turkey", "Turtle", "Whale", "Woodpecker", "Worm", "Zebra"]

from pathlib import Path
from ultralytics import YOLO

WEIGHTS = Path(__file__).resolve().parent / "best.pt"
_model = None

def _get_model():
    global _model
    if _model is None:
        _model = YOLO(str(WEIGHTS))
    return _model

def detect(image_bgr, conf=0.25, device="cpu"):
    """Return detections: class name, confidence and box [x1, y1, x2, y2] in pixels."""
    res = _get_model().predict(image_bgr, conf=conf, device=device, verbose=False)[0]
    out = []
    for box in res.boxes:
        out.append({"class": CLASSES[int(box.cls)],
                    "confidence": round(float(box.conf), 4),
                    "box": [round(float(v), 1) for v in box.xyxy[0].tolist()]})
    return out
