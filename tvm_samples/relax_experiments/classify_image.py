import argparse
import json
import numpy as np
import cv2
import tvm
import tvm.runtime
from tvm import relax


def load_classes(classes_file):
    with open(classes_file, "r") as f:
        content = f.read().strip()
    # synset.txt uses Python dict literal syntax (keys are ints without quotes)
    # Try JSON first, then fall back to eval for Python-style dicts
    try:
        classes = json.loads(content)
        # JSON keys are always strings, convert to int-keyed dict
        return {int(k): v for k, v in classes.items()}
    except json.JSONDecodeError:
        import ast
        return ast.literal_eval(content)


def preprocess_image(image_path, size=(224, 224)):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")
    img = cv2.resize(img, size)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 127.5 - 1.0  # normalize to -1..1
    img = np.transpose(img, (2, 0, 1))           # HWC -> CHW
    img = np.ascontiguousarray(img[::-1, :, :]) # flip channel order (RGB -> BGR)
    img = np.expand_dims(img, axis=0)            # add batch dim: (1, 3, H, W)
    return img


def main():
    parser = argparse.ArgumentParser(description="Image classification using TVM Relax VM")
    parser.add_argument("--model", required=True, help="Path to compiled TVM model (.so file)")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "opencl", "metal"],
                        help="Device to run inference on (default: cpu)")
    parser.add_argument("--classes", required=True, help="Path to JSON file with class names")
    parser.add_argument("--top", type=int, default=5, help="Number of top results to print (default: 5)")
    args = parser.parse_args()

    # Map device string to TVM device
    device_map = {
        "cpu": tvm.cpu(),
        "cuda": tvm.cuda(),
        "opencl": tvm.opencl(),
        "metal": tvm.metal(),
    }
    dev = device_map[args.device]

    # Load compiled module and create VM
    lib = tvm.runtime.load_module(args.model)
    vm = relax.VirtualMachine(lib, dev)

    # Load and preprocess image
    img = preprocess_image(args.image)
    input_tensor = tvm.runtime.tensor(img, dev)

    # Run inference
    output = vm["main"](input_tensor)
    scores = output.numpy().flatten()

    # Load class names
    classes = load_classes(args.classes)

    # Find top-N results
    top_n = min(args.top, len(scores))
    top_indices = np.argsort(scores)[::-1][:top_n]

    print(f"Top-{top_n} predictions:")
    for rank, idx in enumerate(top_indices, start=1):
        label = classes.get(idx, f"class_{idx}")
        print(f"  {rank}. [{idx}] {label}  (score: {scores[idx]:.4f})")


if __name__ == "__main__":
    main()
