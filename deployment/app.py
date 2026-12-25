import cv2
import gradio as gr
from detector import detect

def run(img_rgb, conf):
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    dets = detect(bgr, conf)
    vis = img_rgb.copy()
    for d in dets:
        x1, y1, x2, y2 = map(int, d["box"])
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 0), 3)
        cv2.putText(vis, d["class"] + " " + str(d["confidence"]), (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2)
    return vis, dets

demo = gr.Interface(
    fn=run,
    inputs=[gr.Image(type="numpy", label="Animal photo"),
            gr.Slider(0.05, 0.9, value=0.25, label="Confidence threshold")],
    outputs=[gr.Image(label="Detections"), gr.JSON(label="Raw output")],
    title="Animal Detection and Recognition (YOLO11s, 80 classes)")

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
